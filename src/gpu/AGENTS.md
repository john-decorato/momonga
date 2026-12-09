# GPU Hot-Path Rules (`src/gpu/`)

All `.cu` and `.cuh` files in `src/gpu/` (and device headers under `src/accel/`, `src/materials/`, `src/lights/`, `src/sampling/`, `src/spectral/`, `src/media/`, `src/camera/`, `src/core/`) must obey these strict performance and correctness rules:

1. **Zero FP64 in Device Code**:
   - RTX 3080 (`sm_86`) FP64 throughput is 1/64th of FP32.
   - NEVER use `double` or bare floating-point literals without an `f` suffix (e.g., write `0.5f`, `1.0f`, `3.14159265f`, `sinf`, `cosf`, `sqrtf`, `fmaxf`, `fminf`).
   - Do NOT enable global `--use_fast_math` in NVCC, as it breaks `OffsetRayOrigin` error bounds and NaN/Inf guards.
2. **Zero Virtual Dispatch or Dynamic Heap Allocation**:
   - No `virtual` methods, `std::function`, `std::vector`, or device `new`/`malloc` inside `__device__` functions or `__global__` kernels.
3. **Coalesced SoA Access & Register Hygiene**:
   - Always annotate wavefront `__global__` kernels with `__launch_bounds__(...)` tuned to achieve **0 bytes local-memory spill stores/loads** in `ptxas`.
   - Shared host/device POD structs must use `alignas(16)` and explicit `static_assert(sizeof(...) == ... && alignof(...) == ...)`.
4. **Checked CUDA Calls**:
   - Wrap every CUDA runtime/interop API call in `CUDA_CHECK(...)` and every kernel launch with `CUDA_CHECK_LAST()`.
5. **NaN / Inf Hygiene**:
   - Guard all PDF divisions, Fresnel discriminants, and BSDF samples so no `NaN` or `Inf` can enter `FilmBuffer`.
