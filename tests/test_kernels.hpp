#pragma once

#include "accel/bvh_common.cuh"
#include "core/math.cuh"
#include "core/transform.hpp"

#include <cstdint>

namespace pbrt_test_kernels {

struct P52DeviceMathInputs {
    pbrt::Mat4f illCondMat;
    pbrt::Mat4f tinyDetMat;
    pbrt::Mat4f singularMat;
    pbrt::Point3f testPoint;
    pbrt::Vec3f testPointErrIn;
    pbrt::Vec3f testVec;
    pbrt::Normal3f testNormal;
    pbrt::Vec3f testTangent;
    pbrt::RayDifferential testRayDiff;
    pbrt::Bounds3f testBounds;
    pbrt::Transform animStart;
    pbrt::Transform animEnd;
    float animStartTime = 0.2f;
    float animEndTime = 0.8f;
    float animEvalTime = 0.5f;
    float viewEvalTime = 0.4f;
    float viewT0 = 0.25f;
    float viewT1 = 0.75f;
};

struct P52DeviceMathOutputs {
    pbrt::Mat4f illCondInv;
    pbrt::Mat4f tinyDetInv;
    pbrt::Mat4f singularInv;
    uint32_t illCondInvertible = 0u;
    uint32_t tinyDetInvertible = 0u;
    uint32_t singularInvertible = 1u;

    pbrt::Transform composedXf;
    pbrt::Point3f ptOut;
    pbrt::Vec3f ptErrOut;
    pbrt::Point3f ptPropOut;
    pbrt::Vec3f ptPropErrOut;
    pbrt::Vec3f vecOut;
    pbrt::Normal3f normOut;
    float normTangentDot = 1.0f;
    pbrt::RayDifferential rayDiffOut;
    pbrt::Bounds3f boundsOut;
    pbrt::Point3f lookAtTargetOut;
    pbrt::Point3f orthoMidOut;
    pbrt::Point3f perspRoundTripOut;
    uint32_t transformFlagsMask = 0u;

    uint32_t fixedHasMotion = 0u;
    uint32_t fixedStaticHasMotion = 1u;
    pbrt::Point3f fixedAnimPt;
    pbrt::Vec3f fixedAnimVec;
    pbrt::Normal3f fixedAnimNorm;
    pbrt::Ray fixedAnimRay;
    pbrt::Bounds3f fixedMotionBounds;

    uint32_t viewHasMotion = 0u;
    pbrt::Point3f viewAnimPt;
    pbrt::Vec3f viewAnimVec;
    pbrt::Normal3f viewAnimNorm;
    pbrt::Ray viewAnimRay;
    pbrt::Bounds3f viewMotionBounds;

    float dopF32 = 0.0f;
    float sopF32 = 0.0f;
    double dopF64 = 0.0; // gpu-lint: allow-fp64
    double sopF64 = 0.0; // gpu-lint: allow-fp64
    pbrt::Interval ivChain;
    pbrt::Interval ivRoot0;
    pbrt::Interval ivRoot1;
    uint32_t ivQuadOk = 0u;
    pbrt::EFloat efRoot0;
    pbrt::EFloat efRoot1;
    uint32_t efQuadOk = 0u;
    pbrt::RayDifferential scaledRayDiffOut;
};

void LaunchOracleBVH(const pbrt::CWBVHNode* nodes, const pbrt::TriGeom* tris, uint32_t triCount,
                     const pbrt::Ray* rays, uint32_t rayCount, uint32_t* mismatchCount);

void LaunchP52DeviceMathVerification(const P52DeviceMathInputs* dInputs,
                                     const pbrt::GpuDecomposedTransform* dViewKeys,
                                     uint32_t viewKeyCount, P52DeviceMathOutputs* dOutputs);

} // namespace pbrt_test_kernels
