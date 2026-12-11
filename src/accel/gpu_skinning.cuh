#pragma once

#include "accel/bvh_common.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace pbrt {

struct alignas(16) GpuSkinVertex {
    Point3f basePos;
    uint32_t j01;
    Normal3f baseNormal;
    uint32_t j23;
    Vec4f baseTangent;
    uint32_t j45;
    uint32_t j67;
    float w0;
    float w1;
    float w2;
    float w3;
    float w4;
    float w5;
    float w6;
    float w7;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(GpuSkinVertex) == 96, "GpuSkinVertex must be 96 bytes");
static_assert(alignof(GpuSkinVertex) == 16, "GpuSkinVertex must be 16-byte aligned");

struct alignas(16) GpuJointMatrix {
    float m[12];
};
static_assert(sizeof(GpuJointMatrix) == 48, "GpuJointMatrix must be 48 bytes");
static_assert(alignof(GpuJointMatrix) == 16, "GpuJointMatrix must be 16-byte aligned");

struct alignas(16) GpuJointDualQuat {
    float qr[4];
    float qd[4];
    float scale[3];
    float hasScale;
};
static_assert(sizeof(GpuJointDualQuat) == 48, "GpuJointDualQuat must be 48 bytes");
static_assert(alignof(GpuJointDualQuat) == 16, "GpuJointDualQuat must be 16-byte aligned");

struct alignas(16) GpuMorphDelta {
    Vec3f dp;
    float pad0;
    Vec3f dn;
    float pad1;
    Vec3f dt;
    float pad2;
};
static_assert(sizeof(GpuMorphDelta) == 48, "GpuMorphDelta must be 48 bytes");
static_assert(alignof(GpuMorphDelta) == 16, "GpuMorphDelta must be 16-byte aligned");

struct GpuSkinningBindingCache {
    uint32_t vertexCount = 0u;
    uint32_t triCount = 0u;
    uint32_t triStart = 0u;
    uint32_t morphTargetCount = 0u;
    bool hasAreaLights = false;
    DeviceBuffer<GpuSkinVertex> dRestVerts;
    DeviceBuffer<GpuMorphDelta> dMorphDeltas;
    DeviceBuffer<uint32_t> dTriVertIndices;
    DeviceBuffer<float> dMorphWeights;
    DeviceBuffer<GpuJointMatrix> dJointMats;
    DeviceBuffer<GpuJointDualQuat> dJointDqs;
    std::vector<float> hMorphWeights;
    std::vector<GpuJointMatrix> hJointMats;
    std::vector<GpuJointDualQuat> hJointDqs;
    DeviceBuffer<Point3f> dOutPos;
    DeviceBuffer<Normal3f> dOutNorm;
    DeviceBuffer<Vec4f> dOutTan;
};

struct GpuSkinningState {
    bool valid = false;
    bool forOptix = false;
    uint32_t cachedTriCount = 0u;
    DeviceBuffer<uint32_t> dOrigToPerm;
    DeviceBuffer<float4> dBoundsScratchMin;
    DeviceBuffer<float4> dBoundsScratchMax;
    DeviceBuffer<float4> dBoundsOut;
    std::vector<GpuSkinningBindingCache> bindings;

    void Clear() {
        valid = false;
        forOptix = false;
        cachedTriCount = 0u;
        dOrigToPerm.Free();
        dBoundsScratchMin.Free();
        dBoundsScratchMax.Free();
        dBoundsOut.Free();
        bindings.clear();
    }
};

void BuildOrigToPermGPU(const TriGeom* dTriGeom, uint32_t triCount, uint32_t* dOrigToPerm,
                        cudaStream_t stream = nullptr);

void SkinVerticesLbsGPU(const GpuSkinVertex* dRestVerts, uint32_t vertexCount,
                        const GpuMorphDelta* dMorphDeltas, const float* dMorphWeights,
                        uint32_t morphTargetCount, const GpuJointMatrix* dJointMats,
                        uint32_t jointCount, const GpuJointMatrix& nodeWorld,
                        const GpuJointMatrix& nodeWorldInv, Point3f* dOutPos, Normal3f* dOutNorm,
                        Vec4f* dOutTan, cudaStream_t stream = nullptr);

void SkinVerticesDqsGPU(const GpuSkinVertex* dRestVerts, uint32_t vertexCount,
                        const GpuMorphDelta* dMorphDeltas, const float* dMorphWeights,
                        uint32_t morphTargetCount, const GpuJointDualQuat* dJointDqs,
                        uint32_t jointCount, const GpuJointMatrix& nodeWorld,
                        const GpuJointMatrix& nodeWorldInv, Point3f* dOutPos, Normal3f* dOutNorm,
                        Vec4f* dOutTan, cudaStream_t stream = nullptr);

void ScatterSkinnedTrianglesGPU(const Point3f* dOutPos, const Normal3f* dOutNorm,
                                const Vec4f* dOutTan, uint32_t vertexCount,
                                const uint32_t* dTriVertIndices, uint32_t triStart,
                                uint32_t triCount, const uint32_t* dOrigToPerm,
                                uint32_t totalMeshTris, TriGeom* dTriGeom, TriShading* dTriShading,
                                TriVertexExtra* dTriVertexExtra, cudaStream_t stream = nullptr);

Bounds3f ComputeTriGeomBoundsGPU(const TriGeom* dTriGeom, uint32_t triCount,
                                 DeviceBuffer<float4>& dBlockMin, DeviceBuffer<float4>& dBlockMax,
                                 DeviceBuffer<float4>& dOutMinMax, cudaStream_t stream = nullptr);

} // namespace pbrt
