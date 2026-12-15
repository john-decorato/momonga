#pragma once

#include "accel/bvh_common.cuh"
#include "core/interval.cuh"
#include "core/math.cuh"
#include "core/transform.hpp"
#include "gpu/wavefront_closure.cuh"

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

struct ClosureStage2Params {
    pbrt::Vec3f wiLocal{0.25f, -0.30f, 0.9192388f};
    pbrt::Vec2f uSample{0.37f, 0.61f};
    float uChoice = 0.43f;
    float defaultHeroLambda = 540.0f;
    uint32_t layerSeed = 0x13579BDFu;
    uint16_t lobeMask = pbrt::kLobeMaskAll;
};

struct alignas(16) ClosureStage2Result {
    float4 specEvalF4{0.0f, 0.0f, 0.0f, 0.0f};
    float4 specSampleW4{0.0f, 0.0f, 0.0f, 0.0f};

    pbrt::Vec3f rgbEvalF{0.0f};
    float rgbEvalPdfFwd = 0.0f;

    pbrt::Vec3f rgbSampleWi{0.0f};
    float rgbEvalPdfRev = 0.0f;

    pbrt::Vec3f rgbSampleF{0.0f};
    float rgbSamplePdfFwd = 0.0f;

    pbrt::Vec3f specSampleWi{0.0f};
    float rgbSamplePdfRev = 0.0f;

    float specEvalPdfFwd = 0.0f;
    float specEvalPdfRev = 0.0f;
    float specSamplePdfFwd = 0.0f;
    float specSamplePdfRev = 0.0f;

    uint32_t rgbSampleFlags = 0u;
    uint32_t specSampleFlags = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};

PBRT_HD uint32_t PackClosureSampleFlags(const pbrt::ClosureSample& s,
                                        bool terminateSecondary = false) {
    uint32_t flags = 0u;
    if (s.valid) flags |= 1u << 0u;
    if (s.isDelta) flags |= 1u << 1u;
    if (s.isTransmission) flags |= 1u << 2u;
    if (s.isDiffuse) flags |= 1u << 3u;
    if (terminateSecondary) flags |= 1u << 4u;
    return flags;
}

void LaunchTestClosureStage2Standard(pbrt::DeviceSceneView scene, pbrt::ClosureQueue::View q,
                                     const ClosureStage2Params& params, ClosureStage2Result* dOut);

void LaunchTestClosureStage2Special(pbrt::DeviceSceneView scene, pbrt::ClosureQueues::View queues,
                                    const ClosureStage2Params& params, ClosureStage2Result* dOut);

} // namespace pbrt_test_kernels
