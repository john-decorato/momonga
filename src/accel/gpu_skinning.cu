#include "accel/gpu_skinning.cuh"

#include "accel/gpu_reduce.cuh"
#include "core/cuda_check.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace pbrt {
namespace kernels {

namespace {

constexpr uint32_t kSkinBoundsBlockSize = kBoundsReduceBlockSize;

PBRT_D void EvalMorphTargetsDev(const GpuSkinVertex& rv, uint32_t vi, uint32_t vertexCount,
                                const GpuMorphDelta* __restrict__ dMorphDeltas,
                                const float* __restrict__ dMorphWeights, uint32_t morphTargetCount,
                                Point3f& outPos, Normal3f& outNorm, Vec3f& outTan,
                                float& outTanSign) {
    outPos = rv.basePos;
    Vec3f nVec(rv.baseNormal.x, rv.baseNormal.y, rv.baseNormal.z);
    outTan = Vec3f(rv.baseTangent.x, rv.baseTangent.y, rv.baseTangent.z);
    outTanSign = (rv.baseTangent.w < 0.0f) ? -1.0f : 1.0f;

    if (morphTargetCount > 0u && dMorphDeltas != nullptr && dMorphWeights != nullptr) {
        for (uint32_t mt = 0u; mt < morphTargetCount; ++mt) {
            float mw = dMorphWeights[mt];
            if (fabsf(mw) > 1e-6f) {
                const GpuMorphDelta md =
                    dMorphDeltas[static_cast<size_t>(mt) * static_cast<size_t>(vertexCount) + vi];
                outPos += md.dp * mw;
                nVec += md.dn * mw;
                outTan += md.dt * mw;
            }
        }
    }
    float nl2 = LengthSquared(nVec);
    outNorm = (nl2 > 1e-12f) ? Normal3f(nVec / sqrtf(nl2)) : rv.baseNormal;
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

template <bool kUseDqs>
__global__ __launch_bounds__(128, 4) void SkinVerticesGpuKernel(
    const GpuSkinVertex* __restrict__ dRestVerts, uint32_t vertexCount,
    const GpuMorphDelta* __restrict__ dMorphDeltas, const float* __restrict__ dMorphWeights,
    uint32_t morphTargetCount,
    const std::conditional_t<kUseDqs, GpuJointDualQuat, GpuJointMatrix>* __restrict__ dJoints,
    uint32_t jointCount, GpuJointMatrix nodeWorld, GpuJointMatrix nodeWorldInv,
    Point3f* __restrict__ dOutPos, Normal3f* __restrict__ dOutNorm, Vec4f* __restrict__ dOutTan) {
    uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (vi >= vertexCount) return;

    const GpuSkinVertex& rv = dRestVerts[vi];
    Point3f p;
    Normal3f n;
    Vec3f tVec;
    float tSign = 1.0f;
    EvalMorphTargetsDev(rv, vi, vertexCount, dMorphDeltas, dMorphWeights, morphTargetCount, p, n,
                        tVec, tSign);

    Point3f pOut;
    Normal3f nOut;
    Vec4f tOut;

    bool skinned = false;
    if (jointCount > 0u && dJoints != nullptr) {
        if constexpr (kUseDqs) {
            uint32_t domJ = 0u;
            float domW = 0.0f;
            ForEachSkinJoint(rv, [&](uint32_t jIdx, float w) {
                if (w > domW && jIdx < jointCount) {
                    domW = w;
                    domJ = jIdx;
                }
            });
            if (domW > 1e-6f) {
                const GpuJointDualQuat refDq = dJoints[domJ];
                DqsAccum acc;
                ForEachSkinJoint(rv, [&](uint32_t jIdx, float w) {
                    if (w > 0.0f && jIdx < jointCount) {
                        const GpuJointDualQuat jdq = dJoints[jIdx];
                        acc.Add(jdq, refDq.qr, w);
                    }
                });
                skinned = acc.Apply(p, n, tVec, tSign, pOut, nOut, tOut);
            }
        } else {
            LbsAccum acc;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
            for (int k = 0; k < 4; ++k) {
                uint32_t jp =
                    (k == 0) ? rv.j01 : ((k == 1) ? rv.j23 : ((k == 2) ? rv.j45 : rv.j67));
                float w0 = (k == 0) ? rv.w0 : ((k == 1) ? rv.w2 : ((k == 2) ? rv.w4 : rv.w6));
                float w1 = (k == 0) ? rv.w1 : ((k == 1) ? rv.w3 : ((k == 2) ? rv.w5 : rv.w7));
                uint32_t j0 = jp & 0xFFFFu;
                if (w0 > 0.0f && j0 < jointCount) {
                    acc.Add(dJoints[j0].m, w0);
                }
                uint32_t j1 = jp >> 16u;
                if (w1 > 0.0f && j1 < jointCount) {
                    acc.Add(dJoints[j1].m, w1);
                }
            }
            skinned = acc.Apply(p, n, tVec, tSign, pOut, nOut, tOut);
        }
    }
    if (!skinned) {
        pOut = TransformPoint3x4(nodeWorld.m, p);
        nOut = TransformNormalInvT3x4(nodeWorldInv.m, n);
        tOut = OrthogonalizeTangent(TransformVector3x4(nodeWorld.m, tVec), nOut, tSign);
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
            ts.geomNormal = Normal3f(gn / sqrtf(gl2));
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
        bMin = Min4Dev(bMin, TriMin4Dev(tg));
        bMax = Max4Dev(bMax, TriMax4Dev(tg));
    }
    BlockReduceMinMaxFloat4<kSkinBoundsBlockSize>(bMin, bMax, sMin, sMax, &blockMin[blockIdx.x],
                                                  &blockMax[blockIdx.x]);
}

} // namespace kernels

void BuildOrigToPermGPU(const TriGeom* dTriGeom, uint32_t triCount, uint32_t* dOrigToPerm,
                        cudaStream_t stream) {
    if (dTriGeom == nullptr || dOrigToPerm == nullptr || triCount == 0u) return;
    uint32_t grid = DivUpU32(triCount, 256u);
    kernels::BuildOrigToPermGpuKernel<<<grid, 256u, 0, stream>>>(dTriGeom, triCount, dOrigToPerm);
    CUDA_CHECK_LAST();
}

namespace {

template <bool kUseDqs>
void LaunchSkinVerticesGPU(
    const GpuSkinVertex* dRestVerts, uint32_t vertexCount, const GpuMorphDelta* dMorphDeltas,
    const float* dMorphWeights, uint32_t morphTargetCount,
    const std::conditional_t<kUseDqs, GpuJointDualQuat, GpuJointMatrix>* dJoints,
    uint32_t jointCount, const GpuJointMatrix& nodeWorld, const GpuJointMatrix& nodeWorldInv,
    Point3f* dOutPos, Normal3f* dOutNorm, Vec4f* dOutTan, cudaStream_t stream) {
    if (dRestVerts == nullptr || dOutPos == nullptr || dOutNorm == nullptr || dOutTan == nullptr ||
        vertexCount == 0u) {
        return;
    }
    const uint32_t grid = DivUpU32(vertexCount, 128u);
    kernels::SkinVerticesGpuKernel<kUseDqs><<<grid, 128u, 0, stream>>>(
        dRestVerts, vertexCount, dMorphDeltas, dMorphWeights, morphTargetCount, dJoints, jointCount,
        nodeWorld, nodeWorldInv, dOutPos, dOutNorm, dOutTan);
    CUDA_CHECK_LAST();
}

} // namespace

void SkinVerticesLbsGPU(const GpuSkinVertex* dRestVerts, uint32_t vertexCount,
                        const GpuMorphDelta* dMorphDeltas, const float* dMorphWeights,
                        uint32_t morphTargetCount, const GpuJointMatrix* dJointMats,
                        uint32_t jointCount, const GpuJointMatrix& nodeWorld,
                        const GpuJointMatrix& nodeWorldInv, Point3f* dOutPos, Normal3f* dOutNorm,
                        Vec4f* dOutTan, cudaStream_t stream) {
    LaunchSkinVerticesGPU<false>(dRestVerts, vertexCount, dMorphDeltas, dMorphWeights,
                                 morphTargetCount, dJointMats, jointCount, nodeWorld, nodeWorldInv,
                                 dOutPos, dOutNorm, dOutTan, stream);
}

void SkinVerticesDqsGPU(const GpuSkinVertex* dRestVerts, uint32_t vertexCount,
                        const GpuMorphDelta* dMorphDeltas, const float* dMorphWeights,
                        uint32_t morphTargetCount, const GpuJointDualQuat* dJointDqs,
                        uint32_t jointCount, const GpuJointMatrix& nodeWorld,
                        const GpuJointMatrix& nodeWorldInv, Point3f* dOutPos, Normal3f* dOutNorm,
                        Vec4f* dOutTan, cudaStream_t stream) {
    LaunchSkinVerticesGPU<true>(dRestVerts, vertexCount, dMorphDeltas, dMorphWeights,
                                morphTargetCount, dJointDqs, jointCount, nodeWorld, nodeWorldInv,
                                dOutPos, dOutNorm, dOutTan, stream);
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
    uint32_t grid = DivUpU32(triCount, 256u);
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
    constexpr uint32_t kBlock = kernels::kBoundsReduceBlockSize;
    uint32_t blocks = std::min<uint32_t>(DivUpU32(triCount, kBlock), 256u);
    if (dBlockMin.Size() < blocks) dBlockMin.Resize(blocks);
    if (dBlockMax.Size() < blocks) dBlockMax.Resize(blocks);
    if (dOutMinMax.Size() < 2u) dOutMinMax.Resize(2u);

    kernels::ComputeTriGeomBoundsBlockGpuKernel<<<blocks, kBlock, 0, stream>>>(
        dTriGeom, triCount, dBlockMin.Data(), dBlockMax.Data());
    CUDA_CHECK_LAST();
    ReduceAabbBoundsFinalGPU(dBlockMin.Data(), dBlockMax.Data(), blocks, dOutMinMax.Data(), stream);

    float4 hostOut[2]{};
    CUDA_CHECK(cudaMemcpyAsync(hostOut, dOutMinMax.Data(), sizeof(hostOut), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    wb = Bounds3f(Point3f(hostOut[0].x, hostOut[0].y, hostOut[0].z),
                  Point3f(hostOut[1].x, hostOut[1].y, hostOut[1].z));
    return wb;
}

} // namespace pbrt
