#pragma once

#include "accel/embree_bvh_builder.hpp"
#include "accel/extra_primitives.cuh"
#include "lights/light_bvh_builder.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace pbrt {

uint64_t ComputeSceneAccelFingerprint(
    const HostTriangleMesh& staticMesh, const std::vector<HostTriangleMesh>& blasMeshes,
    const std::vector<HostInstanceDesc>& instances, const std::vector<GpuAreaLight>& areaLights,
    const std::vector<TriGeomMotion>* triMotion = nullptr,
    const std::vector<Mat4f>* instanceEndTransforms = nullptr,
    const std::vector<GpuPunctualLight>* punctualLights = nullptr, float motionTimeStart = 0.0f,
    float motionTimeEnd = 1.0f, const std::vector<TriNormalMotion>* triNormalMotion = nullptr,
    const std::vector<std::vector<Vec3f>>* triKeyVerts = nullptr,
    const std::vector<std::vector<Normal3f>>* triKeyNormals = nullptr,
    const InstanceKeyframesByTime* instanceKeyTransforms = nullptr,
    const std::vector<std::vector<TriGeomMotion>>* blasTriMotion = nullptr,
    const std::vector<std::vector<TriNormalMotion>>* blasTriNormalMotion = nullptr,
    const std::vector<GpuCurve>* curves = nullptr,
    const std::vector<GpuCurveExt>* curveExts = nullptr,
    const std::vector<GpuCurveMotion>* curveMotion = nullptr,
    const std::vector<GpuSpherePrim>* spherePrims = nullptr,
    const std::vector<GpuAnalyticPrim>* analyticPrims = nullptr,
    const std::vector<GpuExtraPrimTransform>* extraPrimTransforms = nullptr,
    const std::vector<GpuExtraPrimMotion>* extraPrimMotion = nullptr);

bool SaveBVHCache(const std::string& path, uint64_t fingerprint, const CWBVHBackend& accel,
                  const LightBVHResource& lightBvh);

bool LoadBVHCache(const std::string& path, uint64_t expectedFingerprint, CWBVHBackend* accelOut,
                  LightBVHResource* lightBvhOut);

} // namespace pbrt
