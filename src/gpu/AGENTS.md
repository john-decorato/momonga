# GPU Hot-Path Rules (`src/gpu/`)

Mechanical GPU rules (zero FP64/bare literals, `CUDA_CHECK`, `alignas(16)`/`static_assert`, 0B spills, no unconditional tile syncs) are enforced by `scripts/check_gpu_rules.py`. Keep these non-linted device invariants in all `.cu`/`.cuh` files:

1. **No `--use_fast_math`**: Never enable global `--use_fast_math` in NVCC; it breaks `OffsetRayOrigin` error bounds and NaN/Inf guards.
2. **Zero virtual dispatch or device heap allocation**: No `virtual`, `std::function`, `std::vector`, or device `new`/`malloc` in device code.
3. **Checked launches**: Follow every `<<<...>>>` launch with `CUDA_CHECK_LAST()`.
4. **NaN/Inf hygiene**: Guard PDF divisions, Fresnel discriminants, and BSDF samples so no `NaN` or `Inf` reaches `FilmBuffer`.
