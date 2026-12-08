#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#if defined(__CUDACC__)
#define PBRT_HD __host__ __device__ __forceinline__
#define PBRT_HD_NOINLINE inline __host__ __device__ __noinline__
#define PBRT_D __device__ __forceinline__
#define PBRT_D_NOINLINE inline __device__ __noinline__
#else
#define PBRT_HD inline
#define PBRT_HD_NOINLINE inline
#define PBRT_D inline
#define PBRT_D_NOINLINE inline
#endif

namespace pbrt {

inline void CheckCudaError(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s) at %s:%d: %s\n", expr, file, line,
                     cudaGetErrorString(err));
        std::exit(EXIT_FAILURE);
    }
}

} // namespace pbrt

#define CUDA_CHECK(call) ::pbrt::CheckCudaError((call), #call, __FILE__, __LINE__)
#define CUDA_CHECK_LAST()                                                                          \
    ::pbrt::CheckCudaError(cudaGetLastError(), "cudaGetLastError()", __FILE__, __LINE__)
