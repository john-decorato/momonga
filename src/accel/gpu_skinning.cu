#include "accel/gpu_skinning.cuh"

#include "core/cuda_check.cuh"
#include "core/quaternion.cuh"

#include <algorithm>
#include <cstdint>

namespace pbrt {
namespace kernels {

namespace {

constexpr uint32_t kSkinBoundsBlockSize = 256u;

PBRT_D Normal3f TransformNormalCofactorDev(float m0, float m1, float m2, float m4, float m5,
                                           float m6, float m8, float m9, float m10,
                                           const Normal3f& n) {
    float c00 = m5 * m10 - m6 * m9;
    float c01 = m6 * m8 - m4 * m10;
    float c02 = m4 * m9 - m5 * m8;

    float c10 = m2 * m9 - m1 * m10;
    float c11 = m0 * m10 - m2 * m8;
    float c12 = m1 * m8 - m0 * m9;

    float c20 = m1 * m6 - m2 * m5;
    float c21 = m2 * m4 - m0 * m6;
    float c22 = m0 * m5 - m1 * m4;

    float det = m0 * c00 + m1 * c01 + m2 * c02;
    float sign = (det < 0.0f) ? -1.0f : 1.0f;

    Vec3f res((c00 * n.x + c01 * n.y + c02 * n.z) * sign,
              (c10 * n.x + c11 * n.y + c12 * n.z) * sign,
              (c20 * n.x + c21 * n.y + c22 * n.z) * sign);
    float l2 = LengthSquared(res);
    return (l2 > 1e-18f) ? (res / sqrtf(l2)) : n;
}

PBRT_D Vec4f OrthogonalizeTangentDev(const Vec3f& tIn, const Normal3f& nUnit, float wSign) {
    Vec3f nV(nUnit.x, nUnit.y, nUnit.z);
    Vec3f tProj = tIn - nV * Dot(nUnit, tIn);
    float l2 = LengthSquared(tProj);
    if (l2 > 1e-12f) {
        tProj = tProj / sqrtf(l2);
    } else {
        Vec3f fallback =
            (fabsf(nUnit.x) < 0.9f) ? Vec3f(1.0f, 0.0f, 0.0f) : Vec3f(0.0f, 1.0f, 0.0f);
        tProj = Normalize(Cross(fallback, nV));
    }
    return Vec4f(tProj.x, tProj.y, tProj.z, (wSign < 0.0f) ? -1.0f : 1.0f);
}

PBRT_D void AccumJointLbsDev(uint32_t jIdx, float w, const GpuJointMatrix* __restrict__ dJointMats,
                             uint32_t jointCount, float& m0, float& m1, float& m2, float& m3,
                             float& m4, float& m5, float& m6, float& m7, float& m8, float& m9,
                             float& m10, float& m11, float& wSum) {
    if (w <= 0.0f || jIdx >= jointCount) return;
    const GpuJointMatrix jm = dJointMats[jIdx];
    m0 += jm.m[0] * w;
    m1 += jm.m[1] * w;
    m2 += jm.m[2] * w;
    m3 += jm.m[3] * w;
    m4 += jm.m[4] * w;
    m5 += jm.m[5] * w;
    m6 += jm.m[6] * w;
    m7 += jm.m[7] * w;
    m8 += jm.m[8] * w;
    m9 += jm.m[9] * w;
    m10 += jm.m[10] * w;
    m11 += jm.m[11] * w;
    wSum += w;
}

PBRT_D void PickDomJointDev(uint32_t jIdx, float w, uint32_t jointCount, uint32_t& domJ,
                            float& domW) {
    if (w > domW && jIdx < jointCount) {
        domW = w;
        domJ = jIdx;
    }
}

PBRT_D void AccumJointDqsDev(uint32_t jIdx, float w, const GpuJointDualQuat* __restrict__ dJointDqs,
                             uint32_t jointCount, float qRefX, float qRefY, float qRefZ,
                             float qRefW, float& bRx, float& bRy, float& bRz, float& bRw,
                             float& bDx, float& bDy, float& bDz, float& bDw, float& bSx, float& bSy,
                             float& bSz, float& wSum, bool& anyScale) {
    if (w <= 0.0f || jIdx >= jointCount) return;
    const GpuJointDualQuat jdq = dJointDqs[jIdx];
    float dot = qRefX * jdq.qr[0] + qRefY * jdq.qr[1] + qRefZ * jdq.qr[2] + qRefW * jdq.qr[3];
    float sw = (dot < 0.0f) ? -w : w;
    bRx += sw * jdq.qr[0];
    bRy += sw * jdq.qr[1];
    bRz += sw * jdq.qr[2];
    bRw += sw * jdq.qr[3];
    bDx += sw * jdq.qd[0];
    bDy += sw * jdq.qd[1];
    bDz += sw * jdq.qd[2];
    bDw += sw * jdq.qd[3];
    bSx += w * jdq.scale[0];
    bSy += w * jdq.scale[1];
    bSz += w * jdq.scale[2];
    if (jdq.hasScale > 0.5f) anyScale = true;
    wSum += w;
}

PBRT_D float4 Min4Dev(const float4& a, const float4& b) {
    return make_float4(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), 0.0f);
}

PBRT_D float4 Max4Dev(const float4& a, const float4& b) {
    return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), 0.0f);
}

} // namespace

__global__ __launch_bounds__(256,
                             4) void BuildOrigToPermGpuKernel(const TriGeom* __restrict__ dTriGeom,
                                                              uint32_t triCount,
                                                              uint32_t* __restrict__ dOrigToPerm) {
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= triCount) return;
    uint32_t orig = dTriGeom[k].origTriIdx;
    if (orig < triCount) {
        dOrigToPerm[orig] = k;
    }
}

__global__ __launch_bounds__(128, 4) void SkinVerticesLbsGpuKernel(
    const GpuSkinVertex* __restrict__ dRestVerts, uint32_t vertexCount,
    const GpuMorphDelta* __restrict__ dMorphDeltas, const float* __restrict__ dMorphWeights,
    uint32_t morphTargetCount, const GpuJointMatrix* __restrict__ dJointMats, uint32_t jointCount,
    GpuJointMatrix nodeWorld, GpuJointMatrix nodeWorldInv, Point3f* __restrict__ dOutPos,
    Normal3f* __restrict__ dOutNorm, Vec4f* __restrict__ dOutTan) {
    uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (vi >= vertexCount) return;

    const GpuSkinVertex rv = dRestVerts[vi];
    Point3f p = rv.basePos;
    Vec3f nVec(rv.baseNormal.x, rv.baseNormal.y, rv.baseNormal.z);
    Vec3f tVec(rv.baseTangent.x, rv.baseTangent.y, rv.baseTangent.z);
    float tSign = (rv.baseTangent.w < 0.0f) ? -1.0f : 1.0f;

    if (morphTargetCount > 0u && dMorphDeltas != nullptr && dMorphWeights != nullptr) {
        for (uint32_t mt = 0u; mt < morphTargetCount; ++mt) {
            float mw = dMorphWeights[mt];
            if (fabsf(mw) > 1e-6f) {
                const GpuMorphDelta md =
                    dMorphDeltas[static_cast<size_t>(mt) * static_cast<size_t>(vertexCount) + vi];
                p += md.dp * mw;
                nVec += md.dn * mw;
                tVec += md.dt * mw;
            }
        }
    }
    float nl2 = LengthSquared(nVec);
    Normal3f n = (nl2 > 1e-12f) ? (nVec / sqrtf(nl2)) : rv.baseNormal;

    Point3f pOut;
    Normal3f nOut;
    Vec4f tOut;

    if (jointCount > 0u && dJointMats != nullptr) {
        float m0 = 0.0f;
        float m1 = 0.0f;
        float m2 = 0.0f;
        float m3 = 0.0f;
        float m4 = 0.0f;
        float m5 = 0.0f;
        float m6 = 0.0f;
        float m7 = 0.0f;
        float m8 = 0.0f;
        float m9 = 0.0f;
        float m10 = 0.0f;
        float m11 = 0.0f;
        float wSum = 0.0f;

        AccumJointLbsDev(rv.j01 & 0xFFFFu, rv.w0, dJointMats, jointCount, m0, m1, m2, m3, m4, m5,
                         m6, m7, m8, m9, m10, m11, wSum);
        AccumJointLbsDev(rv.j01 >> 16u, rv.w1, dJointMats, jointCount, m0, m1, m2, m3, m4, m5, m6,
                         m7, m8, m9, m10, m11, wSum);
        AccumJointLbsDev(rv.j23 & 0xFFFFu, rv.w2, dJointMats, jointCount, m0, m1, m2, m3, m4, m5,
                         m6, m7, m8, m9, m10, m11, wSum);
        AccumJointLbsDev(rv.j23 >> 16u, rv.w3, dJointMats, jointCount, m0, m1, m2, m3, m4, m5, m6,
                         m7, m8, m9, m10, m11, wSum);
        AccumJointLbsDev(rv.j45 & 0xFFFFu, rv.w4, dJointMats, jointCount, m0, m1, m2, m3, m4, m5,
                         m6, m7, m8, m9, m10, m11, wSum);
        AccumJointLbsDev(rv.j45 >> 16u, rv.w5, dJointMats, jointCount, m0, m1, m2, m3, m4, m5, m6,
                         m7, m8, m9, m10, m11, wSum);
        AccumJointLbsDev(rv.j67 & 0xFFFFu, rv.w6, dJointMats, jointCount, m0, m1, m2, m3, m4, m5,
                         m6, m7, m8, m9, m10, m11, wSum);
        AccumJointLbsDev(rv.j67 >> 16u, rv.w7, dJointMats, jointCount, m0, m1, m2, m3, m4, m5, m6,
                         m7, m8, m9, m10, m11, wSum);

        if (wSum > 1e-6f) {
            float invW = 1.0f / wSum;
            m0 *= invW;
            m1 *= invW;
            m2 *= invW;
            m3 *= invW;
            m4 *= invW;
            m5 *= invW;
            m6 *= invW;
            m7 *= invW;
            m8 *= invW;
            m9 *= invW;
            m10 *= invW;
            m11 *= invW;

            pOut = Point3f(m0 * p.x + m1 * p.y + m2 * p.z + m3, m4 * p.x + m5 * p.y + m6 * p.z + m7,
                           m8 * p.x + m9 * p.y + m10 * p.z + m11);
            nOut = TransformNormalCofactorDev(m0, m1, m2, m4, m5, m6, m8, m9, m10, n);
            Vec3f tSkinned(m0 * tVec.x + m1 * tVec.y + m2 * tVec.z,
                           m4 * tVec.x + m5 * tVec.y + m6 * tVec.z,
                           m8 * tVec.x + m9 * tVec.y + m10 * tVec.z);
            tOut = OrthogonalizeTangentDev(tSkinned, nOut, tSign);
        } else {
            pOut = TransformPoint3x4(nodeWorld.m, p);
            nOut = TransformNormalInvT3x4(nodeWorldInv.m, n);
            tOut = OrthogonalizeTangentDev(TransformVector3x4(nodeWorld.m, tVec), nOut, tSign);
        }
    } else {
        pOut = TransformPoint3x4(nodeWorld.m, p);
        nOut = TransformNormalInvT3x4(nodeWorldInv.m, n);
        tOut = OrthogonalizeTangentDev(TransformVector3x4(nodeWorld.m, tVec), nOut, tSign);
    }

    dOutPos[vi] = pOut;
    dOutNorm[vi] = nOut;
    dOutTan[vi] = tOut;
}

__global__ __launch_bounds__(128, 4) void SkinVerticesDqsGpuKernel(
    const GpuSkinVertex* __restrict__ dRestVerts, uint32_t vertexCount,
    const GpuMorphDelta* __restrict__ dMorphDeltas, const float* __restrict__ dMorphWeights,
    uint32_t morphTargetCount, const GpuJointDualQuat* __restrict__ dJointDqs, uint32_t jointCount,
    GpuJointMatrix nodeWorld, GpuJointMatrix nodeWorldInv, Point3f* __restrict__ dOutPos,
    Normal3f* __restrict__ dOutNorm, Vec4f* __restrict__ dOutTan) {
    uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (vi >= vertexCount) return;

    const GpuSkinVertex rv = dRestVerts[vi];
    Point3f p = rv.basePos;
    Vec3f nVec(rv.baseNormal.x, rv.baseNormal.y, rv.baseNormal.z);
    Vec3f tVec(rv.baseTangent.x, rv.baseTangent.y, rv.baseTangent.z);
    float tSign = (rv.baseTangent.w < 0.0f) ? -1.0f : 1.0f;

    if (morphTargetCount > 0u && dMorphDeltas != nullptr && dMorphWeights != nullptr) {
        for (uint32_t mt = 0u; mt < morphTargetCount; ++mt) {
            float mw = dMorphWeights[mt];
            if (fabsf(mw) > 1e-6f) {
                const GpuMorphDelta md =
                    dMorphDeltas[static_cast<size_t>(mt) * static_cast<size_t>(vertexCount) + vi];
                p += md.dp * mw;
                nVec += md.dn * mw;
                tVec += md.dt * mw;
            }
        }
    }
    float nl2 = LengthSquared(nVec);
    Normal3f n = (nl2 > 1e-12f) ? (nVec / sqrtf(nl2)) : rv.baseNormal;

    Point3f pOut;
    Normal3f nOut;
    Vec4f tOut;

    bool skinned = false;
    if (jointCount > 0u && dJointDqs != nullptr) {
        uint32_t domJ = 0u;
        float domW = 0.0f;
        PickDomJointDev(rv.j01 & 0xFFFFu, rv.w0, jointCount, domJ, domW);
        PickDomJointDev(rv.j01 >> 16u, rv.w1, jointCount, domJ, domW);
        PickDomJointDev(rv.j23 & 0xFFFFu, rv.w2, jointCount, domJ, domW);
        PickDomJointDev(rv.j23 >> 16u, rv.w3, jointCount, domJ, domW);
        PickDomJointDev(rv.j45 & 0xFFFFu, rv.w4, jointCount, domJ, domW);
        PickDomJointDev(rv.j45 >> 16u, rv.w5, jointCount, domJ, domW);
        PickDomJointDev(rv.j67 & 0xFFFFu, rv.w6, jointCount, domJ, domW);
        PickDomJointDev(rv.j67 >> 16u, rv.w7, jointCount, domJ, domW);

        if (domW > 1e-6f) {
            const GpuJointDualQuat refDq = dJointDqs[domJ];
            float qRefX = refDq.qr[0];
            float qRefY = refDq.qr[1];
            float qRefZ = refDq.qr[2];
            float qRefW = refDq.qr[3];

            float bRx = 0.0f;
            float bRy = 0.0f;
            float bRz = 0.0f;
            float bRw = 0.0f;
            float bDx = 0.0f;
            float bDy = 0.0f;
            float bDz = 0.0f;
            float bDw = 0.0f;
            float bSx = 0.0f;
            float bSy = 0.0f;
            float bSz = 0.0f;
            float wSum = 0.0f;
            bool anyScale = false;

            AccumJointDqsDev(rv.j01 & 0xFFFFu, rv.w0, dJointDqs, jointCount, qRefX, qRefY, qRefZ,
                             qRefW, bRx, bRy, bRz, bRw, bDx, bDy, bDz, bDw, bSx, bSy, bSz, wSum,
                             anyScale);
            AccumJointDqsDev(rv.j01 >> 16u, rv.w1, dJointDqs, jointCount, qRefX, qRefY, qRefZ,
                             qRefW, bRx, bRy, bRz, bRw, bDx, bDy, bDz, bDw, bSx, bSy, bSz, wSum,
                             anyScale);
            AccumJointDqsDev(rv.j23 & 0xFFFFu, rv.w2, dJointDqs, jointCount, qRefX, qRefY, qRefZ,
                             qRefW, bRx, bRy, bRz, bRw, bDx, bDy, bDz, bDw, bSx, bSy, bSz, wSum,
                             anyScale);
            AccumJointDqsDev(rv.j23 >> 16u, rv.w3, dJointDqs, jointCount, qRefX, qRefY, qRefZ,
                             qRefW, bRx, bRy, bRz, bRw, bDx, bDy, bDz, bDw, bSx, bSy, bSz, wSum,
                             anyScale);
            AccumJointDqsDev(rv.j45 & 0xFFFFu, rv.w4, dJointDqs, jointCount, qRefX, qRefY, qRefZ,
                             qRefW, bRx, bRy, bRz, bRw, bDx, bDy, bDz, bDw, bSx, bSy, bSz, wSum,
                             anyScale);
            AccumJointDqsDev(rv.j45 >> 16u, rv.w5, dJointDqs, jointCount, qRefX, qRefY, qRefZ,
                             qRefW, bRx, bRy, bRz, bRw, bDx, bDy, bDz, bDw, bSx, bSy, bSz, wSum,
                             anyScale);
            AccumJointDqsDev(rv.j67 & 0xFFFFu, rv.w6, dJointDqs, jointCount, qRefX, qRefY, qRefZ,
                             qRefW, bRx, bRy, bRz, bRw, bDx, bDy, bDz, bDw, bSx, bSy, bSz, wSum,
                             anyScale);
            AccumJointDqsDev(rv.j67 >> 16u, rv.w7, dJointDqs, jointCount, qRefX, qRefY, qRefZ,
                             qRefW, bRx, bRy, bRz, bRw, bDx, bDy, bDz, bDw, bSx, bSy, bSz, wSum,
                             anyScale);

            if (wSum > 1e-6f) {
                float normR = sqrtf(bRx * bRx + bRy * bRy + bRz * bRz + bRw * bRw);
                float invR = (normR > 1e-12f) ? (1.0f / normR) : 1.0f;
                Quaternion qR = (normR > 1e-12f)
                                    ? Quaternion{bRx * invR, bRy * invR, bRz * invR, bRw * invR}
                                    : Quaternion::Identity();
                float qDx = bDx * invR;
                float qDy = bDy * invR;
                float qDz = bDz * invR;
                float qDw = bDw * invR;
                float dotRD = qR.x * qDx + qR.y * qDy + qR.z * qDz + qR.w * qDw;
                qDx -= qR.x * dotRD;
                qDy -= qR.y * dotRD;
                qDz -= qR.z * dotRD;
                qDw -= qR.w * dotRD;

                float invW = 1.0f / wSum;
                Vec3f sc(bSx * invW, bSy * invW, bSz * invW);
                Vec3f pScaled =
                    anyScale ? Vec3f(p.x * sc.x, p.y * sc.y, p.z * sc.z) : Vec3f(p.x, p.y, p.z);
                Vec3f tr(2.0f * (-qDw * qR.x + qDx * qR.w - qDy * qR.z + qDz * qR.y),
                         2.0f * (-qDw * qR.y + qDx * qR.z + qDy * qR.w - qDz * qR.x),
                         2.0f * (-qDw * qR.z - qDx * qR.y + qDy * qR.x + qDz * qR.w));
                Vec3f pRot = qR.Rotate(pScaled) + tr;
                pOut = Point3f(pRot.x, pRot.y, pRot.z);

                Vec3f nScaled(n.x, n.y, n.z);
                if (anyScale) {
                    float ix = (fabsf(sc.x) > 1e-6f) ? (1.0f / sc.x) : 1.0f;
                    float iy = (fabsf(sc.y) > 1e-6f) ? (1.0f / sc.y) : 1.0f;
                    float iz = (fabsf(sc.z) > 1e-6f) ? (1.0f / sc.z) : 1.0f;
                    nScaled = Vec3f(n.x * ix, n.y * iy, n.z * iz);
                }
                Vec3f nRot = qR.Rotate(nScaled);
                float nrl2 = LengthSquared(nRot);
                nOut = (nrl2 > 1e-12f) ? (nRot / sqrtf(nrl2)) : n;

                Vec3f tScaled =
                    anyScale ? Vec3f(tVec.x * sc.x, tVec.y * sc.y, tVec.z * sc.z) : tVec;
                tOut = OrthogonalizeTangentDev(qR.Rotate(tScaled), nOut, tSign);
                skinned = true;
            }
        }
    }

    if (!skinned) {
        pOut = TransformPoint3x4(nodeWorld.m, p);
        nOut = TransformNormalInvT3x4(nodeWorldInv.m, n);
        tOut = OrthogonalizeTangentDev(TransformVector3x4(nodeWorld.m, tVec), nOut, tSign);
    }

    dOutPos[vi] = pOut;
    dOutNorm[vi] = nOut;
    dOutTan[vi] = tOut;
}

__global__ __launch_bounds__(256, 4) void ScatterSkinnedTrianglesGpuKernel(
    const Point3f* __restrict__ dOutPos, const Normal3f* __restrict__ dOutNorm,
    const Vec4f* __restrict__ dOutTan, uint32_t vertexCount,
    const uint32_t* __restrict__ dTriVertIndices, uint32_t triStart, uint32_t triCount,
    const uint32_t* __restrict__ dOrigToPerm, uint32_t totalMeshTris,
    TriGeom* __restrict__ dTriGeom, TriShading* __restrict__ dTriShading,
    TriVertexExtra* __restrict__ dTriVertexExtra) {
    uint32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
    if (ti >= triCount) return;

    uint32_t origTri = triStart + ti;
    if (origTri >= totalMeshTris) return;
    uint32_t permTri = (dOrigToPerm != nullptr) ? dOrigToPerm[origTri] : origTri;
    if (permTri >= totalMeshTris) return;

    uint32_t i0 = dTriVertIndices[static_cast<size_t>(ti) * 3u + 0u];
    uint32_t i1 = dTriVertIndices[static_cast<size_t>(ti) * 3u + 1u];
    uint32_t i2 = dTriVertIndices[static_cast<size_t>(ti) * 3u + 2u];
    if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount) return;

    Point3f p0 = dOutPos[i0];
    Point3f p1 = dOutPos[i1];
    Point3f p2 = dOutPos[i2];

    TriGeom tg = dTriGeom[permTri];
    tg.v0 = p0;
    tg.v1 = p1;
    tg.v2 = p2;
    dTriGeom[permTri] = tg;

    if (dTriShading != nullptr) {
        TriShading ts = dTriShading[permTri];
        ts.n0 = dOutNorm[i0];
        ts.n1 = dOutNorm[i1];
        ts.n2 = dOutNorm[i2];
        Vec3f gn = Cross(p1 - p0, p2 - p0);
        float gl2 = LengthSquared(gn);
        if (gl2 > 1e-24f) {
            ts.geomNormal = gn / sqrtf(gl2);
        }
        dTriShading[permTri] = ts;
    }

    if (dTriVertexExtra != nullptr && dOutTan != nullptr) {
        TriVertexExtra ve = dTriVertexExtra[permTri];
        ve.tangent0 = dOutTan[i0];
        ve.tangent1 = dOutTan[i1];
        ve.tangent2 = dOutTan[i2];
        ve.extraFlags |= kTriExtraTangents;
        dTriVertexExtra[permTri] = ve;
    }
}

__global__ __launch_bounds__(256, 4) void ComputeTriGeomBoundsBlockGpuKernel(
    const TriGeom* __restrict__ dTriGeom, uint32_t triCount, float4* __restrict__ blockMin,
    float4* __restrict__ blockMax) {
    __shared__ float4 sMin[kSkinBoundsBlockSize];
    __shared__ float4 sMax[kSkinBoundsBlockSize];

    uint32_t tid = threadIdx.x;
    uint32_t i = blockIdx.x * blockDim.x + tid;
    float4 bMin = make_float4(kInfinity, kInfinity, kInfinity, 0.0f);
    float4 bMax = make_float4(-kInfinity, -kInfinity, -kInfinity, 0.0f);

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = i; idx < triCount; idx += stride) {
        const TriGeom tg = dTriGeom[idx];
        float4 tMin = make_float4(fminf(tg.v0.x, fminf(tg.v1.x, tg.v2.x)),
                                  fminf(tg.v0.y, fminf(tg.v1.y, tg.v2.y)),
                                  fminf(tg.v0.z, fminf(tg.v1.z, tg.v2.z)), 0.0f);
        float4 tMax = make_float4(fmaxf(tg.v0.x, fmaxf(tg.v1.x, tg.v2.x)),
                                  fmaxf(tg.v0.y, fmaxf(tg.v1.y, tg.v2.y)),
                                  fmaxf(tg.v0.z, fmaxf(tg.v1.z, tg.v2.z)), 0.0f);
        bMin = Min4Dev(bMin, tMin);
        bMax = Max4Dev(bMax, tMax);
    }
    sMin[tid] = bMin;
    sMax[tid] = bMax;
    __syncthreads();

    for (uint32_t off = kSkinBoundsBlockSize >> 1u; off > 0u; off >>= 1u) {
        if (tid < off) {
            sMin[tid] = Min4Dev(sMin[tid], sMin[tid + off]);
            sMax[tid] = Max4Dev(sMax[tid], sMax[tid + off]);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        blockMin[blockIdx.x] = sMin[0];
        blockMax[blockIdx.x] = sMax[0];
    }
}

__global__ __launch_bounds__(256, 1) void ReduceTriGeomBoundsFinalGpuKernel(
    const float4* __restrict__ blockMin, const float4* __restrict__ blockMax, uint32_t count,
    float4* __restrict__ outMinMax) {
    __shared__ float4 sMin[kSkinBoundsBlockSize];
    __shared__ float4 sMax[kSkinBoundsBlockSize];

    uint32_t tid = threadIdx.x;
    float4 bMin = make_float4(kInfinity, kInfinity, kInfinity, 0.0f);
    float4 bMax = make_float4(-kInfinity, -kInfinity, -kInfinity, 0.0f);
    for (uint32_t idx = tid; idx < count; idx += blockDim.x) {
        bMin = Min4Dev(bMin, blockMin[idx]);
        bMax = Max4Dev(bMax, blockMax[idx]);
    }
    sMin[tid] = bMin;
    sMax[tid] = bMax;
    __syncthreads();

    for (uint32_t off = kSkinBoundsBlockSize >> 1u; off > 0u; off >>= 1u) {
        if (tid < off) {
            sMin[tid] = Min4Dev(sMin[tid], sMin[tid + off]);
            sMax[tid] = Max4Dev(sMax[tid], sMax[tid + off]);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        outMinMax[0] = sMin[0];
        outMinMax[1] = sMax[0];
    }
}

} // namespace kernels

namespace {

uint32_t SkinDivUp(uint32_t n, uint32_t d) {
    return (n + d - 1u) / d;
}

} // namespace

void BuildOrigToPermGPU(const TriGeom* dTriGeom, uint32_t triCount, uint32_t* dOrigToPerm,
                        cudaStream_t stream) {
    if (dTriGeom == nullptr || dOrigToPerm == nullptr || triCount == 0u) return;
    uint32_t grid = SkinDivUp(triCount, 256u);
    kernels::BuildOrigToPermGpuKernel<<<grid, 256u, 0, stream>>>(dTriGeom, triCount, dOrigToPerm);
    CUDA_CHECK_LAST();
}

void SkinVerticesLbsGPU(const GpuSkinVertex* dRestVerts, uint32_t vertexCount,
                        const GpuMorphDelta* dMorphDeltas, const float* dMorphWeights,
                        uint32_t morphTargetCount, const GpuJointMatrix* dJointMats,
                        uint32_t jointCount, const GpuJointMatrix& nodeWorld,
                        const GpuJointMatrix& nodeWorldInv, Point3f* dOutPos, Normal3f* dOutNorm,
                        Vec4f* dOutTan, cudaStream_t stream) {
    if (dRestVerts == nullptr || dOutPos == nullptr || dOutNorm == nullptr || dOutTan == nullptr ||
        vertexCount == 0u) {
        return;
    }
    uint32_t grid = SkinDivUp(vertexCount, 128u);
    kernels::SkinVerticesLbsGpuKernel<<<grid, 128u, 0, stream>>>(
        dRestVerts, vertexCount, dMorphDeltas, dMorphWeights, morphTargetCount, dJointMats,
        jointCount, nodeWorld, nodeWorldInv, dOutPos, dOutNorm, dOutTan);
    CUDA_CHECK_LAST();
}

void SkinVerticesDqsGPU(const GpuSkinVertex* dRestVerts, uint32_t vertexCount,
                        const GpuMorphDelta* dMorphDeltas, const float* dMorphWeights,
                        uint32_t morphTargetCount, const GpuJointDualQuat* dJointDqs,
                        uint32_t jointCount, const GpuJointMatrix& nodeWorld,
                        const GpuJointMatrix& nodeWorldInv, Point3f* dOutPos, Normal3f* dOutNorm,
                        Vec4f* dOutTan, cudaStream_t stream) {
    if (dRestVerts == nullptr || dOutPos == nullptr || dOutNorm == nullptr || dOutTan == nullptr ||
        vertexCount == 0u) {
        return;
    }
    uint32_t grid = SkinDivUp(vertexCount, 128u);
    kernels::SkinVerticesDqsGpuKernel<<<grid, 128u, 0, stream>>>(
        dRestVerts, vertexCount, dMorphDeltas, dMorphWeights, morphTargetCount, dJointDqs,
        jointCount, nodeWorld, nodeWorldInv, dOutPos, dOutNorm, dOutTan);
    CUDA_CHECK_LAST();
}

void ScatterSkinnedTrianglesGPU(const Point3f* dOutPos, const Normal3f* dOutNorm,
                                const Vec4f* dOutTan, uint32_t vertexCount,
                                const uint32_t* dTriVertIndices, uint32_t triStart,
                                uint32_t triCount, const uint32_t* dOrigToPerm,
                                uint32_t totalMeshTris, TriGeom* dTriGeom, TriShading* dTriShading,
                                TriVertexExtra* dTriVertexExtra, cudaStream_t stream) {
    if (dOutPos == nullptr || dOutNorm == nullptr || dTriVertIndices == nullptr ||
        dTriGeom == nullptr || triCount == 0u || vertexCount == 0u) {
        return;
    }
    uint32_t grid = SkinDivUp(triCount, 256u);
    kernels::ScatterSkinnedTrianglesGpuKernel<<<grid, 256u, 0, stream>>>(
        dOutPos, dOutNorm, dOutTan, vertexCount, dTriVertIndices, triStart, triCount, dOrigToPerm,
        totalMeshTris, dTriGeom, dTriShading, dTriVertexExtra);
    CUDA_CHECK_LAST();
}

Bounds3f ComputeTriGeomBoundsGPU(const TriGeom* dTriGeom, uint32_t triCount,
                                 DeviceBuffer<float4>& dBlockMin, DeviceBuffer<float4>& dBlockMax,
                                 DeviceBuffer<float4>& dOutMinMax, cudaStream_t stream) {
    Bounds3f wb;
    if (dTriGeom == nullptr || triCount == 0u) return wb;
    constexpr uint32_t kBlock = 256u;
    uint32_t blocks = std::min<uint32_t>(SkinDivUp(triCount, kBlock), 256u);
    if (dBlockMin.Size() < blocks) dBlockMin.Resize(blocks);
    if (dBlockMax.Size() < blocks) dBlockMax.Resize(blocks);
    if (dOutMinMax.Size() < 2u) dOutMinMax.Resize(2u);

    kernels::ComputeTriGeomBoundsBlockGpuKernel<<<blocks, kBlock, 0, stream>>>(
        dTriGeom, triCount, dBlockMin.Data(), dBlockMax.Data());
    CUDA_CHECK_LAST();
    kernels::ReduceTriGeomBoundsFinalGpuKernel<<<1u, kBlock, 0, stream>>>(
        dBlockMin.Data(), dBlockMax.Data(), blocks, dOutMinMax.Data());
    CUDA_CHECK_LAST();

    float4 hostOut[2]{};
    CUDA_CHECK(cudaMemcpyAsync(hostOut, dOutMinMax.Data(), sizeof(hostOut), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    wb = Bounds3f(Point3f(hostOut[0].x, hostOut[0].y, hostOut[0].z),
                  Point3f(hostOut[1].x, hostOut[1].y, hostOut[1].z));
    return wb;
}

} // namespace pbrt
