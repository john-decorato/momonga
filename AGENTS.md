# `Momonga` — Architecture Invariants & Workflow

PBRT v3/v4-inspired C++20 + CUDA 13.5 wavefront GPU path tracer targeting NVIDIA Ampere (`sm_86`, RTX 3080).

## Core Invariants
1. **Right-handed PBRT math**: Use `Point3f`/`Vec3f`/`Normal3f`/`Bounds3f`/`Ray`, watertight sheared ray-triangle intersection (Woop et al. 2013), and `OffsetRayOrigin(p, pError, n, w)` via `Gamma(n)` (no magic ray-offset epsilons). Guard PDF divisions, Fresnel discriminants, and BSDF samples so no `NaN`/`Inf` reaches `FilmBuffer`.
2. **Wavefront SoA pipeline**: Keep stages separated (no mega-kernel), store wavefront queues in coalesced SoA layouts, and partition shading by `MaterialCategory`.
3. **Dual backend parity**: Keep NVIDIA OptiX and Embree-built 8-wide CWBVH8 at numerical parity across geometry, motion blur, media, and curves/spheres.
4. **Dependencies & milestone proof**:
   - Before writing a custom binary codec/container parser (WebP, BasisU, OpenUSD, Draco, OCIO, etc.), check whether a permissive pinned third-party library belongs in `scripts/fetch_deps.py`.
   - Embed verified render PNGs/diff heatmaps in a user-facing artifact when reporting a rendering milestone.

## Verification & Toolchain
- After any edit to `src/` or `tests/`, run `powershell -ExecutionPolicy Bypass -File scripts/verify.ps1`.
- **Windows paths**: Python 3.14 is `C:\Users\jd537\AppData\Local\Python\bin\python.exe` (never invoke bare `python` — hits broken WindowsApps alias); MSVC is `"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"`.
- **Session pickup**: Check `docs/ROADMAP.md` for the next pending milestone/exit criteria and `decisions.tsv` for prior choices; append one `decisions.tsv` row per milestone or architectural change.
