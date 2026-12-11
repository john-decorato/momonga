#pragma once

#include "accel/bvh_common.cuh"
#include "core/cuda_check.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace pbrt {

inline uint32_t DivUpU32(uint32_t n, uint32_t d) {
    return (n + d - 1u) / d;
}

void ReduceAabbBoundsFinalGPU(const float4* dBlockMin, const float4* dBlockMax, uint32_t blockCount,
                              float4* dOutMinMax, cudaStream_t stream = nullptr);

namespace kernels {

inline constexpr uint32_t kBoundsReduceBlockSize = 256u;

PBRT_D float4 Min4Dev(const float4& a, const float4& b) {
    return make_float4(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), 0.0f);
}

PBRT_D float4 Max4Dev(const float4& a, const float4& b) {
    return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), 0.0f);
}

PBRT_D float4 TriMin4Dev(const TriGeom& tg) {
    return make_float4(fminf(tg.v0.x, fminf(tg.v1.x, tg.v2.x)),
                       fminf(tg.v0.y, fminf(tg.v1.y, tg.v2.y)),
                       fminf(tg.v0.z, fminf(tg.v1.z, tg.v2.z)), 0.0f);
}

PBRT_D float4 TriMax4Dev(const TriGeom& tg) {
    return make_float4(fmaxf(tg.v0.x, fmaxf(tg.v1.x, tg.v2.x)),
                       fmaxf(tg.v0.y, fmaxf(tg.v1.y, tg.v2.y)),
                       fmaxf(tg.v0.z, fmaxf(tg.v1.z, tg.v2.z)), 0.0f);
}

template <uint32_t kBlockSize>
PBRT_D void BlockReduceMinMaxFloat4(float4 bMin, float4 bMax, float4* sMin, float4* sMax,
                                    float4* outMin, float4* outMax) {
    const uint32_t tid = threadIdx.x;
    sMin[tid] = bMin;
    sMax[tid] = bMax;
    __syncthreads();

    for (uint32_t off = kBlockSize >> 1u; off > 0u; off >>= 1u) {
        if (tid < off) {
            sMin[tid] = Min4Dev(sMin[tid], sMin[tid + off]);
            sMax[tid] = Max4Dev(sMax[tid], sMax[tid + off]);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        *outMin = sMin[0];
        *outMax = sMax[0];
    }
}

} // namespace kernels
} // namespace pbrt
