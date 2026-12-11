#pragma once

#include "accel/bvh_common.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace pbrt {

struct GpuCWBVHBuildResult {
    uint32_t nodeCount = 0u;
    uint32_t triCount = 0u;
    uint32_t leafCount = 0u;
    uint32_t maxDepth = 0u;
    Bounds3f worldBounds;
};

void BuildCWBVHParentLinksGPU(const CWBVHNode* dNodes, uint32_t nodeCount, uint32_t* dParentNodes,
                              uint32_t* dInternalChildCounts, cudaStream_t stream = nullptr);

void RefitCWBVHFlatDeviceGPU(CWBVHNode* dNodes, uint32_t nodeCount, const TriGeom* dTriGeom,
                             const uint32_t* dParentNodes, const uint32_t* dInternalChildCounts,
                             uint32_t* dArrivalCounters, float4* dNodeBMin, float4* dNodeBMax,
                             float4* dSlotBMin, float4* dSlotBMax, Bounds3f* outWorldBounds,
                             cudaStream_t stream = nullptr);

void ScatterReorderedTrianglesGPU(const TriGeom* dSrcGeom, const TriShading* dSrcShading,
                                  const TriVertexExtra* dSrcExtra, uint32_t srcTriCount,
                                  TriGeom* dDstGeom, TriShading* dDstShading,
                                  TriVertexExtra* dDstExtra, uint32_t dstTriCount,
                                  cudaStream_t stream = nullptr);

// Pure-CUDA GPU LBVH (30-bit Morton + radix sort) + PLOC local SAH merge + 8-wide CWBVH8 builder.
// Writes CWBVHNodes and reordered triangles directly into caller-provided device buffers
// (dOutNodes must have capacity >= max(1, triCount); dOutGeom/Shading[/Extra] >= triCount).
GpuCWBVHBuildResult BuildCWBVH8LBVHDeviceGPU(const TriGeom* dSrcGeom, const TriShading* dSrcShading,
                                             const TriVertexExtra* dSrcExtra, uint32_t triCount,
                                             CWBVHNode* dOutNodes, TriGeom* dOutGeom,
                                             TriShading* dOutShading, TriVertexExtra* dOutExtra,
                                             cudaStream_t stream = nullptr);

} // namespace pbrt
