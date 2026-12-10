#pragma once

#include "accel/bvh_common.cuh"
#include "core/math.cuh"

#include <cstdint>

namespace pbrt_test_kernels {

void LaunchOracleBVH(const pbrt::CWBVHNode* nodes, const pbrt::TriGeom* tris, uint32_t triCount,
                     const pbrt::Ray* rays, uint32_t rayCount, uint32_t* mismatchCount);

} // namespace pbrt_test_kernels
