#pragma once

#include "accel/bvh_common.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "core/quaternion.cuh"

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
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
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
    float pad0 = 0.0f;
    Vec3f dn;
    float pad1 = 0.0f;
    Vec3f dt;
    float pad2 = 0.0f;
};
static_assert(sizeof(GpuMorphDelta) == 48, "GpuMorphDelta must be 48 bytes");
static_assert(alignof(GpuMorphDelta) == 16, "GpuMorphDelta must be 16-byte aligned");

inline GpuJointDualQuat PackGpuJointDualQuatFrom3x4(const float m3x4[12]) {
    const GpuDecomposedTransform d = DecomposeAffine3x4ToSRT(m3x4, 0.0f);
    const Quaternion q = Quaternion::Normalize(Quaternion{d.qx, d.qy, d.qz, d.qw});
    GpuJointDualQuat dq{};
    dq.qr[0] = q.x;
    dq.qr[1] = q.y;
    dq.qr[2] = q.z;
    dq.qr[3] = q.w;
    dq.qd[0] = 0.5f * (d.tx * q.w + d.ty * q.z - d.tz * q.y);
    dq.qd[1] = 0.5f * (-d.tx * q.z + d.ty * q.w + d.tz * q.x);
    dq.qd[2] = 0.5f * (d.tx * q.y - d.ty * q.x + d.tz * q.w);
    dq.qd[3] = 0.5f * (-d.tx * q.x - d.ty * q.y - d.tz * q.z);
    dq.scale[0] = d.sx;
    dq.scale[1] = d.sy;
    dq.scale[2] = d.sz;
    dq.hasScale =
        (fabsf(d.sx - 1.0f) > 1e-4f || fabsf(d.sy - 1.0f) > 1e-4f || fabsf(d.sz - 1.0f) > 1e-4f)
            ? 1.0f
            : 0.0f;
    return dq;
}

PBRT_HD Normal3f TransformNormalCofactor3x4(const float m[12], const Normal3f& n) {
    const float c00 = m[5] * m[10] - m[6] * m[9];
    const float c01 = m[6] * m[8] - m[4] * m[10];
    const float c02 = m[4] * m[9] - m[5] * m[8];

    const float c10 = m[2] * m[9] - m[1] * m[10];
    const float c11 = m[0] * m[10] - m[2] * m[8];
    const float c12 = m[1] * m[8] - m[0] * m[9];

    const float c20 = m[1] * m[6] - m[2] * m[5];
    const float c21 = m[2] * m[4] - m[0] * m[6];
    const float c22 = m[0] * m[5] - m[1] * m[4];

    const float det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    const float sign = (det < 0.0f) ? -1.0f : 1.0f;

    Normal3f res((c00 * n.x + c01 * n.y + c02 * n.z) * sign,
                 (c10 * n.x + c11 * n.y + c12 * n.z) * sign,
                 (c20 * n.x + c21 * n.y + c22 * n.z) * sign);
    const float l2 = LengthSquared(res);
    return (l2 > 1e-18f) ? (res / sqrtf(l2)) : n;
}

PBRT_HD Vec4f OrthogonalizeTangent(const Vec3f& tIn, const Normal3f& nUnit, float wSign) {
    Vec3f nV(nUnit.x, nUnit.y, nUnit.z);
    Vec3f tProj = tIn - nV * Dot(nUnit, tIn);
    const float l2 = LengthSquared(tProj);
    if (l2 > 1e-12f) {
        tProj = tProj / sqrtf(l2);
    } else {
        Vec3f fallback =
            (fabsf(nUnit.x) < 0.9f) ? Vec3f(1.0f, 0.0f, 0.0f) : Vec3f(0.0f, 1.0f, 0.0f);
        tProj = Normalize(Cross(fallback, nV));
    }
    return Vec4f(tProj.x, tProj.y, tProj.z, (wSign < 0.0f) ? -1.0f : 1.0f);
}

template <typename Fn> PBRT_HD void ForEachSkinJoint(const GpuSkinVertex& rv, Fn&& fn) {
    fn(rv.j01 & 0xFFFFu, rv.w0);
    fn(rv.j01 >> 16u, rv.w1);
    fn(rv.j23 & 0xFFFFu, rv.w2);
    fn(rv.j23 >> 16u, rv.w3);
    fn(rv.j45 & 0xFFFFu, rv.w4);
    fn(rv.j45 >> 16u, rv.w5);
    fn(rv.j67 & 0xFFFFu, rv.w6);
    fn(rv.j67 >> 16u, rv.w7);
}

template <typename Fn>
PBRT_HD void ForEachSkinJoint(const uint16_t joints[8], const float weights[8], Fn&& fn) {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int k = 0; k < 8; ++k) {
        fn(static_cast<uint32_t>(joints[k]), weights[k]);
    }
}

struct LbsAccum {
    float m[12] = {};
    float wSum = 0.0f;

    PBRT_HD void Add(const float jm[12], float w) {
        if (w <= 0.0f) return;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int c = 0; c < 12; ++c) {
            m[c] += jm[c] * w;
        }
        wSum += w;
    }

    PBRT_HD bool Apply(const Point3f& p, const Normal3f& n, const Vec3f& tVec, float tSign,
                       Point3f& pOut, Normal3f& nOut, Vec4f& tOut) {
        if (!(wSum > 1e-6f)) return false;
        const float invW = 1.0f / wSum;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int c = 0; c < 12; ++c) {
            m[c] *= invW;
        }
        pOut = TransformPoint3x4(m, p);
        nOut = TransformNormalCofactor3x4(m, n);
        tOut = OrthogonalizeTangent(TransformVector3x4(m, tVec), nOut, tSign);
        return true;
    }
};

struct DqsAccum {
    float bR[4] = {};
    float bD[4] = {};
    Vec3f bS{0.0f, 0.0f, 0.0f};
    float wSum = 0.0f;
    bool anyScale = false;

    PBRT_HD void Add(const GpuJointDualQuat& jdq, const float qRef[4], float w) {
        if (w <= 0.0f) return;
        const float dot =
            qRef[0] * jdq.qr[0] + qRef[1] * jdq.qr[1] + qRef[2] * jdq.qr[2] + qRef[3] * jdq.qr[3];
        const float sw = (dot < 0.0f) ? -w : w;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int c = 0; c < 4; ++c) {
            bR[c] += sw * jdq.qr[c];
            bD[c] += sw * jdq.qd[c];
        }
        bS += Vec3f(jdq.scale[0], jdq.scale[1], jdq.scale[2]) * w;
        if (jdq.hasScale > 0.5f) anyScale = true;
        wSum += w;
    }

    PBRT_HD bool Apply(const Point3f& p, const Normal3f& n, const Vec3f& tVec, float tSign,
                       Point3f& pOut, Normal3f& nOut, Vec4f& tOut) const {
        if (!(wSum > 1e-6f)) return false;
        const float normR = sqrtf(bR[0] * bR[0] + bR[1] * bR[1] + bR[2] * bR[2] + bR[3] * bR[3]);
        const float invR = (normR > 1e-12f) ? (1.0f / normR) : 1.0f;
        const Quaternion qR =
            (normR > 1e-12f) ? Quaternion{bR[0] * invR, bR[1] * invR, bR[2] * invR, bR[3] * invR}
                             : Quaternion::Identity();
        float qDx = bD[0] * invR;
        float qDy = bD[1] * invR;
        float qDz = bD[2] * invR;
        float qDw = bD[3] * invR;
        const float dotRD = qR.x * qDx + qR.y * qDy + qR.z * qDz + qR.w * qDw;
        qDx -= qR.x * dotRD;
        qDy -= qR.y * dotRD;
        qDz -= qR.z * dotRD;
        qDw -= qR.w * dotRD;

        const float invW = 1.0f / wSum;
        const Vec3f sc(bS.x * invW, bS.y * invW, bS.z * invW);
        const Vec3f pScaled =
            anyScale ? Vec3f(p.x * sc.x, p.y * sc.y, p.z * sc.z) : Vec3f(p.x, p.y, p.z);
        const Vec3f tr(2.0f * (-qDw * qR.x + qDx * qR.w - qDy * qR.z + qDz * qR.y),
                       2.0f * (-qDw * qR.y + qDx * qR.z + qDy * qR.w - qDz * qR.x),
                       2.0f * (-qDw * qR.z - qDx * qR.y + qDy * qR.x + qDz * qR.w));
        const Vec3f pRot = qR.Rotate(pScaled) + tr;
        pOut = Point3f(pRot.x, pRot.y, pRot.z);

        Vec3f nScaled(n.x, n.y, n.z);
        if (anyScale) {
            const float ix = (fabsf(sc.x) > 1e-6f) ? (1.0f / sc.x) : 1.0f;
            const float iy = (fabsf(sc.y) > 1e-6f) ? (1.0f / sc.y) : 1.0f;
            const float iz = (fabsf(sc.z) > 1e-6f) ? (1.0f / sc.z) : 1.0f;
            nScaled = Vec3f(n.x * ix, n.y * iy, n.z * iz);
        }
        const Vec3f nRot = qR.Rotate(nScaled);
        const float nrl2 = LengthSquared(nRot);
        nOut = (nrl2 > 1e-12f) ? Normal3f(nRot / sqrtf(nrl2)) : n;

        const Vec3f tScaled = anyScale ? Vec3f(tVec.x * sc.x, tVec.y * sc.y, tVec.z * sc.z) : tVec;
        tOut = OrthogonalizeTangent(qR.Rotate(tScaled), nOut, tSign);
        return true;
    }
};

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
