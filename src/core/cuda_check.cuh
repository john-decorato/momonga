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
        std::fflush(stderr);
        std::exit(EXIT_FAILURE);
    }
}

} // namespace pbrt

#define CUDA_CHECK(call) ::pbrt::CheckCudaError((call), #call, __FILE__, __LINE__)
#define CUDA_CHECK_LAST()                                                                          \
    ::pbrt::CheckCudaError(cudaGetLastError(), "cudaGetLastError()", __FILE__, __LINE__)
#define CUDA_SYNC_CHECK()                                                                          \
    do {                                                                                           \
        ::pbrt::CheckCudaError(cudaGetLastError(), "cudaGetLastError()", __FILE__, __LINE__);      \
        ::pbrt::CheckCudaError(cudaDeviceSynchronize(), "cudaDeviceSynchronize()", __FILE__,       \
                               __LINE__);                                                          \
    } while (0)

#if defined(__CUDA_ARCH__)
#define PBRT_ASSERT(cond)                                                                          \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            printf("PBRT_ASSERT failed (%s) at %s:%d\n", #cond, __FILE__, __LINE__);               \
            __trap();                                                                              \
        }                                                                                          \
    } while (0)
#else
#define PBRT_ASSERT(cond)                                                                          \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "PBRT_ASSERT failed (%s) at %s:%d\n", #cond, __FILE__, __LINE__); \
            std::fflush(stderr);                                                                   \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)
#endif

#if defined(NDEBUG)
#define PBRT_DASSERT(cond) ((void)0)
#else
#define PBRT_DASSERT(cond) PBRT_ASSERT(cond)
#endif
