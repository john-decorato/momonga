#pragma once

#include "accel/extra_prim_bvh.hpp"
#include "accel/extra_primitives.cuh"
#include "core/math.cuh"

#include <algorithm>
#include <cmath>
#include <vector>

namespace pbrt {

inline constexpr float kMinTriangleArea2Sq = 1e-30f;
inline constexpr double kMinTriangleArea2 = 1e-15;

inline bool ComputeTriangleGeomNormal(const Point3f& v0, const Point3f& v1, const Point3f& v2,
                                      Vec3f* outUnitNormal, float* outArea2 = nullptr) {
    Vec3f e1 = v1 - v0;
    Vec3f e2 = v2 - v0;
    Vec3f cross32 = Cross(e1, e2);
    float len2 = LengthSquared(cross32);
    if (len2 >= 1e-12f && std::isfinite(len2)) {
        float area2 = std::sqrt(len2);
        if (outUnitNormal != nullptr) {
            *outUnitNormal = cross32 / area2;
        }
        if (outArea2 != nullptr) {
            *outArea2 = area2;
        }
        return true;
    }

    double ax = static_cast<double>(v1.x) - static_cast<double>(v0.x);
    double ay = static_cast<double>(v1.y) - static_cast<double>(v0.y);
    double az = static_cast<double>(v1.z) - static_cast<double>(v0.z);
    double bx = static_cast<double>(v2.x) - static_cast<double>(v0.x);
    double by = static_cast<double>(v2.y) - static_cast<double>(v0.y);
    double bz = static_cast<double>(v2.z) - static_cast<double>(v0.z);
    double cx = ay * bz - az * by;
    double cy = az * bx - ax * bz;
    double cz = ax * by - ay * bx;
    double len2d = cx * cx + cy * cy + cz * cz;
    if (!(len2d > static_cast<double>(kMinTriangleArea2Sq)) || !std::isfinite(len2d)) {
        return false;
    }
    double area2d = std::sqrt(len2d);
    if (!(area2d > kMinTriangleArea2) || !std::isfinite(area2d)) {
        return false;
    }
    double inv = 1.0 / area2d;
    Vec3f unitN(static_cast<float>(cx * inv), static_cast<float>(cy * inv),
                static_cast<float>(cz * inv));
    if (!std::isfinite(unitN.x) || !std::isfinite(unitN.y) || !std::isfinite(unitN.z)) {
        return false;
    }
    if (outUnitNormal != nullptr) {
        *outUnitNormal = unitN;
    }
    if (outArea2 != nullptr) {
        *outArea2 = static_cast<float>(area2d);
    }
    return true;
}

inline void ExpandExtraPrimitiveBounds(const std::vector<GpuCurve>& curves,
                                       const std::vector<GpuSpherePrim>& spherePrims,
                                       Bounds3f* outBounds) {
    if (outBounds == nullptr) return;
    static const std::vector<GpuExtraPrimTransform> kEmptyXforms;
    static const std::vector<GpuExtraPrimMotion> kEmptyMotions;
    for (const GpuCurve& c : curves) {
        outBounds->Expand(
            ComputeCurveWorldBounds(c, nullptr, nullptr, kEmptyXforms, kEmptyMotions));
    }
    for (const GpuSpherePrim& sp : spherePrims) {
        outBounds->Expand(ComputeSpherePrimWorldBounds(sp));
    }
}

inline void ExpandExtraPrimitiveBounds(const std::vector<GpuCurve>& curves,
                                       const std::vector<GpuCurveExt>& curveExts,
                                       const std::vector<GpuCurveMotion>& curveMotion,
                                       const std::vector<GpuSpherePrim>& spherePrims,
                                       const std::vector<GpuAnalyticPrim>& analyticPrims,
                                       const std::vector<GpuExtraPrimTransform>& transforms,
                                       const std::vector<GpuExtraPrimMotion>& motionTransforms,
                                       Bounds3f* outBounds) {
    if (outBounds == nullptr) return;
    for (size_t i = 0; i < curves.size(); ++i) {
        const GpuCurveExt* ext = (i < curveExts.size()) ? &curveExts[i] : nullptr;
        const GpuCurveMotion* mot = (i < curveMotion.size()) ? &curveMotion[i] : nullptr;
        outBounds->Expand(
            ComputeCurveWorldBounds(curves[i], ext, mot, transforms, motionTransforms));
    }
    for (const GpuSpherePrim& sp : spherePrims) {
        outBounds->Expand(ComputeSpherePrimWorldBounds(sp));
    }
    for (const GpuAnalyticPrim& ap : analyticPrims) {
        outBounds->Expand(ComputeAnalyticPrimWorldBounds(ap, transforms, motionTransforms));
    }
}

} // namespace pbrt
