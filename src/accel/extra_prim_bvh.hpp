#pragma once

#include "accel/extra_primitives.cuh"
#include "core/math.cuh"

#include <cstdint>
#include <vector>

namespace pbrt {

struct SceneData;

Bounds3f ComputeSpherePrimWorldBounds(const GpuSpherePrim& sp);

Bounds3f ComputeCurveWorldBounds(const GpuCurve& c, const GpuCurveExt* ext,
                                 const GpuCurveMotion* mot,
                                 const std::vector<GpuExtraPrimTransform>& xforms,
                                 const std::vector<GpuExtraPrimMotion>& motions);

Bounds3f ComputeAnalyticPrimWorldBounds(const GpuAnalyticPrim& ap,
                                        const std::vector<GpuExtraPrimTransform>& xforms,
                                        const std::vector<GpuExtraPrimMotion>& motions);

bool CurvesRequireCustomOptixIntersector(const std::vector<GpuCurve>& curves,
                                         const std::vector<GpuCurveExt>& curveExts,
                                         const std::vector<GpuCurveMotion>& curveMotion);

void BuildExtraPrimBVH(const SceneData& scene, std::vector<GpuExtraPrimBvhNode>* outNodes,
                       std::vector<uint32_t>* outRefs, Bounds3f* outWorldBounds = nullptr);

void BuildExtraPrimBVHFromArrays(const std::vector<GpuSpherePrim>& spheres,
                                 const std::vector<GpuCurve>& curves,
                                 const std::vector<GpuCurveExt>& curveExts,
                                 const std::vector<GpuCurveMotion>& curveMotion,
                                 const std::vector<GpuAnalyticPrim>& analyticPrims,
                                 const std::vector<GpuExtraPrimTransform>& transforms,
                                 const std::vector<GpuExtraPrimMotion>& motionTransforms,
                                 std::vector<GpuExtraPrimBvhNode>* outNodes,
                                 std::vector<uint32_t>* outRefs,
                                 Bounds3f* outWorldBounds = nullptr);

} // namespace pbrt
