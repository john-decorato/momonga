#include "test_kernels.hpp"

#include "accel/cwbvh_traversal.cuh"
#include "core/cuda_check.cuh"

namespace pbrt_test_kernels {

using namespace pbrt;

__global__ void OracleBVHKernel(const CWBVHNode* nodes, const TriGeom* tris, uint32_t triCount,
                                const Ray* rays, uint32_t rayCount, uint32_t* mismatchCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * 128];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * 128];

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rayCount) return;

    Ray r = rays[idx];
    RayHit bvhHit = IntersectCWBVHShared(nodes, tris, r, sStackBase, sStackMask, 128u);

    RayHit bruteHit;
    Ray bruteRay = r;
    for (uint32_t t = 0; t < triCount; ++t) {
        if (IntersectTriangleWatertight(bruteRay, tris[t], t, &bruteHit)) {
            bruteRay.tMax = bruteHit.t;
        }
    }

    bool match = (bvhHit.hit == bruteHit.hit);
    if (match && bvhHit.hit && fabsf(bvhHit.t - bruteHit.t) > 1e-4f) {
        match = false;
    }

    if (bvhHit.hit) {
        Ray occRay(r.o, r.d, bvhHit.t * 0.999f);
        if (OccludedCWBVHShared(nodes, tris, occRay, sStackBase, sStackMask, 128u)) {
            match = false;
        }
        Ray occRayHit(r.o, r.d, bvhHit.t * 1.001f);
        if (!OccludedCWBVHShared(nodes, tris, occRayHit, sStackBase, sStackMask, 128u)) {
            match = false;
        }
    } else if (OccludedCWBVHShared(nodes, tris, r, sStackBase, sStackMask, 128u)) {
        match = false;
    }

    if (!match) {
        atomicAdd(mismatchCount, 1u);
    }
}

void LaunchOracleBVH(const CWBVHNode* nodes, const TriGeom* tris, uint32_t triCount,
                     const Ray* rays, uint32_t rayCount, uint32_t* mismatchCount) {
    uint32_t grid = (rayCount + 127u) / 128u;
    OracleBVHKernel<<<grid, 128>>>(nodes, tris, triCount, rays, rayCount, mismatchCount);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
}

} // namespace pbrt_test_kernels
