#include "accel/gpu_bvh.cuh"

#include "accel/embree_bvh_builder.hpp"
#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

namespace pbrt {
namespace kernels {

namespace {

constexpr uint32_t kGpuBvhBlockSize = 256u;
constexpr uint32_t kCollapseBlockSize = 128u;
constexpr int kPlocSearchRadius = 8;

PBRT_D uint8_t ComputeAxisQuantExponentDev(float pMin, float pMax) {
    float extent = pMax - pMin;
    if (!(extent > 0.0f)) return 0u;
    int exp = static_cast<int>(ceilf(log2f(extent * (1.0f / 255.0f))));
    if (exp < -126) exp = -126;
    if (exp > 127) exp = 127;
    while (exp < 127) {
        uint32_t bits = static_cast<uint32_t>(exp + 127) << 23u;
        float scale = __uint_as_float(bits);
        if (pMin + 255.0f * scale >= pMax) break;
        ++exp;
    }
    return static_cast<uint8_t>(exp + 127);
}

PBRT_D void QuantizeChildBoundsDev(float parentMin, uint8_t biasedExp, float childMin,
                                   float childMax, uint8_t* qloOut, uint8_t* qhiOut) {
    if (biasedExp == 0u) {
        *qloOut = 0u;
        *qhiOut = 0u;
        return;
    }
    float scale = __uint_as_float(static_cast<uint32_t>(biasedExp) << 23u);
    float invScale = 1.0f / scale;
    int qlo = static_cast<int>(floorf((childMin - parentMin) * invScale));
    int qhi = static_cast<int>(ceilf((childMax - parentMin) * invScale));
    if (qlo < 0) qlo = 0;
    if (qlo > 255) qlo = 255;
    if (qhi < 0) qhi = 0;
    if (qhi > 255) qhi = 255;
    while (qlo > 0 && parentMin + static_cast<float>(qlo) * scale > childMin) {
        --qlo;
    }
    while (qhi < 255 && parentMin + static_cast<float>(qhi) * scale < childMax) {
        ++qhi;
    }
    *qloOut = static_cast<uint8_t>(qlo);
    *qhiOut = static_cast<uint8_t>(qhi);
}

PBRT_D uint32_t ExpandBits10Dev(uint32_t v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

PBRT_D float AabbSurfaceAreaDev(const float4& bMin, const float4& bMax) {
    float dx = fmaxf(0.0f, bMax.x - bMin.x);
    float dy = fmaxf(0.0f, bMax.y - bMin.y);
    float dz = fmaxf(0.0f, bMax.z - bMin.z);
    return 2.0f * (dx * dy + dy * dz + dz * dx);
}

PBRT_D float4 UnionMin4(const float4& a, const float4& b) {
    return make_float4(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), 0.0f);
}

PBRT_D float4 UnionMax4(const float4& a, const float4& b) {
    return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), 0.0f);
}

PBRT_D float4 TriMin4(const TriGeom& tg) {
    return make_float4(fminf(tg.v0.x, fminf(tg.v1.x, tg.v2.x)),
                       fminf(tg.v0.y, fminf(tg.v1.y, tg.v2.y)),
                       fminf(tg.v0.z, fminf(tg.v1.z, tg.v2.z)), 0.0f);
}

PBRT_D float4 TriMax4(const TriGeom& tg) {
    return make_float4(fmaxf(tg.v0.x, fmaxf(tg.v1.x, tg.v2.x)),
                       fmaxf(tg.v0.y, fmaxf(tg.v1.y, tg.v2.y)),
                       fmaxf(tg.v0.z, fmaxf(tg.v1.z, tg.v2.z)), 0.0f);
}

} // namespace

__global__ __launch_bounds__(256, 4) void BuildCWBVHParentLinksKernel(
    const CWBVHNode* __restrict__ nodes, uint32_t nodeCount, uint32_t* __restrict__ parentNodes,
    uint32_t* __restrict__ internalChildCounts) {
    uint32_t ni = blockIdx.x * blockDim.x + threadIdx.x;
    if (ni >= nodeCount) return;
    const CWBVHNode& node = nodes[ni];
    uint32_t cnt = static_cast<uint32_t>(__popc(static_cast<uint32_t>(node.imask)));
    internalChildCounts[ni] = cnt;
    uint32_t base = node.childBaseIdx;
    for (uint32_t c = 0u; c < cnt; ++c) {
        if (base + c < nodeCount) {
            parentNodes[base + c] = ni;
        }
    }
}

__global__ __launch_bounds__(256, 4) void ScatterReorderedTrianglesKernel(
    const TriGeom* __restrict__ srcGeom, const TriShading* __restrict__ srcShading,
    const TriVertexExtra* __restrict__ srcExtra, uint32_t srcTriCount,
    TriGeom* __restrict__ dstGeom, TriShading* __restrict__ dstShading,
    TriVertexExtra* __restrict__ dstExtra, uint32_t dstTriCount) {
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= dstTriCount) return;
    uint32_t origIdx = dstGeom[k].origTriIdx;
    if (origIdx < srcTriCount) {
        TriGeom tg = srcGeom[origIdx];
        tg.origTriIdx = origIdx;
        dstGeom[k] = tg;
        if (srcShading != nullptr && dstShading != nullptr) {
            dstShading[k] = srcShading[origIdx];
        }
        if (srcExtra != nullptr && dstExtra != nullptr) {
            dstExtra[k] = srcExtra[origIdx];
        }
    }
}

__global__ __launch_bounds__(256, 4) void ComputeCWBVHLeafBoundsKernel(
    const CWBVHNode* __restrict__ nodes, uint32_t nodeCount, const TriGeom* __restrict__ triGeom,
    uint32_t* __restrict__ arrivalCounters, float4* __restrict__ slotBMin,
    float4* __restrict__ slotBMax) {
    uint32_t ni = blockIdx.x * blockDim.x + threadIdx.x;
    if (ni >= nodeCount) return;
    arrivalCounters[ni] = 0u;
    const CWBVHNode node = nodes[ni];
    uint32_t triBase = node.triBaseIdx;
    uint8_t imask = node.imask;

#pragma unroll
    for (int s = 0; s < 8; ++s) {
        uint8_t m = node.meta[s];
        if (m == 0u || (((imask >> s) & 1u) != 0u)) continue;
        uint32_t unary = static_cast<uint32_t>(m >> 5u);
        uint32_t off = static_cast<uint32_t>(m & 0x1Fu);
        uint32_t mask = unary << off;
        float4 bMin = make_float4(kInfinity, kInfinity, kInfinity, 0.0f);
        float4 bMax = make_float4(-kInfinity, -kInfinity, -kInfinity, 0.0f);
        while (mask != 0u) {
            uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
            mask &= ~(1u << bit);
            const TriGeom tg = triGeom[triBase + bit];
            bMin = UnionMin4(bMin, TriMin4(tg));
            bMax = UnionMax4(bMax, TriMax4(tg));
        }
        slotBMin[static_cast<size_t>(ni) * 8u + static_cast<size_t>(s)] = bMin;
        slotBMax[static_cast<size_t>(ni) * 8u + static_cast<size_t>(s)] = bMax;
    }
}

__global__ __launch_bounds__(256, 2) void RefitCWBVHBottomUpKernel(
    CWBVHNode* __restrict__ nodes, uint32_t nodeCount, const uint32_t* __restrict__ parentNodes,
    const uint32_t* __restrict__ internalChildCounts, uint32_t* __restrict__ arrivalCounters,
    float4* __restrict__ nodeBMin, float4* __restrict__ nodeBMax,
    const float4* __restrict__ slotBMin, const float4* __restrict__ slotBMax) {
    uint32_t ni = blockIdx.x * blockDim.x + threadIdx.x;
    if (ni >= nodeCount || internalChildCounts[ni] != 0u) return;

    uint32_t cur = ni;
    while (cur != 0xFFFFFFFFu && cur < nodeCount) {
        CWBVHNode node = nodes[cur];
        uint8_t imask = node.imask;
        uint32_t childBase = node.childBaseIdx;
        float4 pMin = make_float4(kInfinity, kInfinity, kInfinity, 0.0f);
        float4 pMax = make_float4(-kInfinity, -kInfinity, -kInfinity, 0.0f);

        uint32_t intRank = 0u;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint8_t m = node.meta[s];
            if (m == 0u) continue;
            float4 sMin;
            float4 sMax;
            if (((imask >> s) & 1u) != 0u) {
                uint32_t childIdx = childBase + intRank;
                sMin = __ldcg(&nodeBMin[childIdx]);
                sMax = __ldcg(&nodeBMax[childIdx]);
                ++intRank;
            } else {
                size_t slotIdx = static_cast<size_t>(cur) * 8u + static_cast<size_t>(s);
                sMin = slotBMin[slotIdx];
                sMax = slotBMax[slotIdx];
            }
            pMin = UnionMin4(pMin, sMin);
            pMax = UnionMax4(pMax, sMax);
        }

        node.pMin[0] = pMin.x;
        node.pMin[1] = pMin.y;
        node.pMin[2] = pMin.z;
        node.e[0] = ComputeAxisQuantExponentDev(pMin.x, pMax.x);
        node.e[1] = ComputeAxisQuantExponentDev(pMin.y, pMax.y);
        node.e[2] = ComputeAxisQuantExponentDev(pMin.z, pMax.z);

        intRank = 0u;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint8_t m = node.meta[s];
            if (m == 0u) continue;
            float4 sMin;
            float4 sMax;
            if (((imask >> s) & 1u) != 0u) {
                uint32_t childIdx = childBase + intRank;
                sMin = __ldcg(&nodeBMin[childIdx]);
                sMax = __ldcg(&nodeBMax[childIdx]);
                ++intRank;
            } else {
                size_t slotIdx = static_cast<size_t>(cur) * 8u + static_cast<size_t>(s);
                sMin = slotBMin[slotIdx];
                sMax = slotBMax[slotIdx];
            }
            QuantizeChildBoundsDev(node.pMin[0], node.e[0], sMin.x, sMax.x, &node.qloX[s],
                                   &node.qhiX[s]);
            QuantizeChildBoundsDev(node.pMin[1], node.e[1], sMin.y, sMax.y, &node.qloY[s],
                                   &node.qhiY[s]);
            QuantizeChildBoundsDev(node.pMin[2], node.e[2], sMin.z, sMax.z, &node.qloZ[s],
                                   &node.qhiZ[s]);
        }

        nodes[cur] = node;
        __stcg(&nodeBMin[cur], pMin);
        __stcg(&nodeBMax[cur], pMax);
        __threadfence();

        uint32_t parent = parentNodes[cur];
        if (parent == 0xFFFFFFFFu) break;
        uint32_t arrived = atomicAdd(&arrivalCounters[parent], 1u) + 1u;
        if (arrived < internalChildCounts[parent]) break;
        cur = parent;
    }
}

__global__ __launch_bounds__(256, 4) void ComputeCentroidBoundsBlockKernel(
    const TriGeom* __restrict__ triGeom, uint32_t triCount, float4* __restrict__ blockMin,
    float4* __restrict__ blockMax) {
    __shared__ float4 sMin[kGpuBvhBlockSize];
    __shared__ float4 sMax[kGpuBvhBlockSize];

    uint32_t tid = threadIdx.x;
    uint32_t i = blockIdx.x * blockDim.x + tid;
    float4 bMin = make_float4(kInfinity, kInfinity, kInfinity, 0.0f);
    float4 bMax = make_float4(-kInfinity, -kInfinity, -kInfinity, 0.0f);

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = i; idx < triCount; idx += stride) {
        const TriGeom tg = triGeom[idx];
        float cx = (tg.v0.x + tg.v1.x + tg.v2.x) * (1.0f / 3.0f);
        float cy = (tg.v0.y + tg.v1.y + tg.v2.y) * (1.0f / 3.0f);
        float cz = (tg.v0.z + tg.v1.z + tg.v2.z) * (1.0f / 3.0f);
        float4 c = make_float4(cx, cy, cz, 0.0f);
        bMin = UnionMin4(bMin, c);
        bMax = UnionMax4(bMax, c);
    }
    sMin[tid] = bMin;
    sMax[tid] = bMax;
    __syncthreads();

    for (uint32_t off = kGpuBvhBlockSize >> 1u; off > 0u; off >>= 1u) {
        if (tid < off) {
            sMin[tid] = UnionMin4(sMin[tid], sMin[tid + off]);
            sMax[tid] = UnionMax4(sMax[tid], sMax[tid + off]);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        blockMin[blockIdx.x] = sMin[0];
        blockMax[blockIdx.x] = sMax[0];
    }
}

__global__ __launch_bounds__(256,
                             1) void ReduceBoundsFinalKernel(const float4* __restrict__ blockMin,
                                                             const float4* __restrict__ blockMax,
                                                             uint32_t count,
                                                             float4* __restrict__ outMinMax) {
    __shared__ float4 sMin[kGpuBvhBlockSize];
    __shared__ float4 sMax[kGpuBvhBlockSize];

    uint32_t tid = threadIdx.x;
    float4 bMin = make_float4(kInfinity, kInfinity, kInfinity, 0.0f);
    float4 bMax = make_float4(-kInfinity, -kInfinity, -kInfinity, 0.0f);
    for (uint32_t idx = tid; idx < count; idx += blockDim.x) {
        bMin = UnionMin4(bMin, blockMin[idx]);
        bMax = UnionMax4(bMax, blockMax[idx]);
    }
    sMin[tid] = bMin;
    sMax[tid] = bMax;
    __syncthreads();

    for (uint32_t off = kGpuBvhBlockSize >> 1u; off > 0u; off >>= 1u) {
        if (tid < off) {
            sMin[tid] = UnionMin4(sMin[tid], sMin[tid + off]);
            sMax[tid] = UnionMax4(sMax[tid], sMax[tid + off]);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        outMinMax[0] = sMin[0];
        outMinMax[1] = sMax[0];
    }
}

__global__ __launch_bounds__(256, 4) void ComputeMortonCodesKernel(
    const TriGeom* __restrict__ triGeom, uint32_t triCount, const float4* __restrict__ sceneMinMax,
    uint32_t* __restrict__ mortonCodes, uint32_t* __restrict__ triIndices) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= triCount) return;

    float4 bMin = sceneMinMax[0];
    float4 bMax = sceneMinMax[1];
    float invX = 1.0f / fmaxf(1e-6f, bMax.x - bMin.x);
    float invY = 1.0f / fmaxf(1e-6f, bMax.y - bMin.y);
    float invZ = 1.0f / fmaxf(1e-6f, bMax.z - bMin.z);

    const TriGeom tg = triGeom[i];
    float cx = (tg.v0.x + tg.v1.x + tg.v2.x) * (1.0f / 3.0f);
    float cy = (tg.v0.y + tg.v1.y + tg.v2.y) * (1.0f / 3.0f);
    float cz = (tg.v0.z + tg.v1.z + tg.v2.z) * (1.0f / 3.0f);

    float ux = Clamp((cx - bMin.x) * invX, 0.0f, 1.0f);
    float uy = Clamp((cy - bMin.y) * invY, 0.0f, 1.0f);
    float uz = Clamp((cz - bMin.z) * invZ, 0.0f, 1.0f);

    uint32_t qx = static_cast<uint32_t>(fminf(fmaxf(ux * 1024.0f, 0.0f), 1023.0f));
    uint32_t qy = static_cast<uint32_t>(fminf(fmaxf(uy * 1024.0f, 0.0f), 1023.0f));
    uint32_t qz = static_cast<uint32_t>(fminf(fmaxf(uz * 1024.0f, 0.0f), 1023.0f));

    mortonCodes[i] =
        (ExpandBits10Dev(qx) << 2u) | (ExpandBits10Dev(qy) << 1u) | ExpandBits10Dev(qz);
    triIndices[i] = i;
}

__global__ __launch_bounds__(256, 4) void RadixCountKernel(const uint32_t* __restrict__ keysIn,
                                                           uint32_t count, uint32_t shift,
                                                           uint32_t numBlocks,
                                                           uint32_t* __restrict__ blockHists) {
    __shared__ uint32_t sHist[16];
    if (threadIdx.x < 16u) sHist[threadIdx.x] = 0u;
    __syncthreads();

    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        uint32_t b = (keysIn[i] >> shift) & 0xFu;
        atomicAdd(&sHist[b], 1u);
    }
    __syncthreads();

    if (threadIdx.x < 16u) {
        blockHists[threadIdx.x * numBlocks + blockIdx.x] = sHist[threadIdx.x];
    }
}

__global__ __launch_bounds__(256, 4) void ScanBlockKernel(uint32_t* __restrict__ data,
                                                          uint32_t count,
                                                          uint32_t* __restrict__ blockSums) {
    __shared__ uint32_t sWarpSums[8];
    uint32_t tid = threadIdx.x;
    uint32_t idx = blockIdx.x * blockDim.x + tid;
    uint32_t val = (idx < count) ? data[idx] : 0u;

    uint32_t lane = tid & 31u;
    uint32_t warpId = tid >> 5u;
    uint32_t inc = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, static_cast<unsigned int>(off));
        if (lane >= static_cast<uint32_t>(off)) inc += n;
    }
    if (lane == 31u) {
        sWarpSums[warpId] = inc;
    }
    __syncthreads();

    if (warpId == 0u) {
        uint32_t wOrig = (lane < 8u) ? sWarpSums[lane] : 0u;
        uint32_t w = wOrig;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w, static_cast<unsigned int>(off));
            if (lane >= static_cast<uint32_t>(off)) w += n;
        }
        if (lane < 8u) sWarpSums[lane] = w - wOrig;
        if (lane == 7u && blockSums != nullptr) {
            blockSums[blockIdx.x] = w;
        }
    }
    __syncthreads();

    if (idx < count) {
        data[idx] = (inc - val) + sWarpSums[warpId];
    }
}

__global__ __launch_bounds__(256,
                             4) void AddBlockSumsKernel(uint32_t* __restrict__ data, uint32_t count,
                                                        const uint32_t* __restrict__ blockSums) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        data[idx] += blockSums[blockIdx.x];
    }
}

__global__ __launch_bounds__(256, 4) void RadixScatterKernel(
    const uint32_t* __restrict__ keysIn, const uint32_t* __restrict__ valsIn, uint32_t count,
    uint32_t shift, uint32_t numBlocks, const uint32_t* __restrict__ blockOffsets,
    uint32_t* __restrict__ keysOut, uint32_t* __restrict__ valsOut) {
    __shared__ uint32_t sBase[16];
    __shared__ uint32_t sWarpCounts[8];

    uint32_t tid = threadIdx.x;
    if (tid < 16u) {
        sBase[tid] = blockOffsets[tid * numBlocks + blockIdx.x];
    }
    __syncthreads();

    uint32_t i = blockIdx.x * blockDim.x + tid;
    bool valid = (i < count);
    uint32_t key = valid ? keysIn[i] : 0u;
    uint32_t val = valid ? valsIn[i] : 0u;
    uint32_t myBucket = valid ? ((key >> shift) & 0xFu) : 16u;

    uint32_t lane = tid & 31u;
    uint32_t warpId = tid >> 5u;

#pragma unroll
    for (uint32_t b = 0u; b < 16u; ++b) {
        uint32_t warpMask = __ballot_sync(0xFFFFFFFFu, myBucket == b);
        uint32_t laneRank = static_cast<uint32_t>(__popc(warpMask & ((1u << lane) - 1u)));
        if (lane == 0u) {
            sWarpCounts[warpId] = static_cast<uint32_t>(__popc(warpMask));
        }
        __syncthreads();

        if (myBucket == b) {
            uint32_t warpPrefix = 0u;
            for (uint32_t w = 0u; w < warpId; ++w) {
                warpPrefix += sWarpCounts[w];
            }
            uint32_t dst = sBase[b] + warpPrefix + laneRank;
            keysOut[dst] = key;
            valsOut[dst] = val;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 4) void PlocInitClustersKernel(
    const TriGeom* __restrict__ srcGeom, const uint32_t* __restrict__ sortedTriIdx,
    uint32_t triCount, uint32_t* __restrict__ binLeft, uint32_t* __restrict__ binRight,
    uint32_t* __restrict__ binSubtreeTris, float4* __restrict__ binBMin,
    float4* __restrict__ binBMax, uint32_t* __restrict__ activeClusters) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= triCount) return;
    uint32_t origTri = sortedTriIdx[i];
    const TriGeom tg = srcGeom[origTri];
    binLeft[i] = origTri;
    binRight[i] = 0xFFFFFFFFu;
    binSubtreeTris[i] = 1u;
    binBMin[i] = TriMin4(tg);
    binBMax[i] = TriMax4(tg);
    activeClusters[i] = i;
}

__global__ __launch_bounds__(256, 4) void PlocFindNearestNeighborKernel(
    const uint32_t* __restrict__ activeClusters, uint32_t activeCount,
    const float4* __restrict__ binBMin, const float4* __restrict__ binBMax,
    uint32_t* __restrict__ nearestNeighbor) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= activeCount) return;

    uint32_t nodeI = activeClusters[i];
    float4 minI = binBMin[nodeI];
    float4 maxI = binBMax[nodeI];

    int iSigned = static_cast<int>(i);
    int loJ = (iSigned > kPlocSearchRadius) ? (iSigned - kPlocSearchRadius) : 0;
    int hiJ = (iSigned + kPlocSearchRadius < static_cast<int>(activeCount))
                  ? (iSigned + kPlocSearchRadius)
                  : static_cast<int>(activeCount - 1u);

    float bestSa = kInfinity;
    uint32_t bestLo = 0xFFFFFFFFu;
    uint32_t bestHi = 0xFFFFFFFFu;
    uint32_t bestJ = 0xFFFFFFFFu;

    for (int jSigned = loJ; jSigned <= hiJ; ++jSigned) {
        if (jSigned == iSigned) continue;
        uint32_t j = static_cast<uint32_t>(jSigned);
        uint32_t nodeJ = activeClusters[j];
        float4 uMin = UnionMin4(minI, binBMin[nodeJ]);
        float4 uMax = UnionMax4(maxI, binBMax[nodeJ]);
        float sa = AabbSurfaceAreaDev(uMin, uMax);
        if (!isfinite(sa)) sa = 3.4e38f;
        uint32_t pLo = (i < j) ? i : j;
        uint32_t pHi = (i < j) ? j : i;
        if (sa < bestSa || (sa == bestSa && (pLo < bestLo || (pLo == bestLo && pHi < bestHi)))) {
            bestSa = sa;
            bestLo = pLo;
            bestHi = pHi;
            bestJ = j;
        }
    }
    nearestNeighbor[i] = bestJ;
}

__global__ __launch_bounds__(256, 4) void PlocMergeNeighborsKernel(
    uint32_t* __restrict__ activeClusters, const uint32_t* __restrict__ nearestNeighbor,
    uint32_t activeCount, uint32_t* __restrict__ nextBinNode, uint32_t* __restrict__ binLeft,
    uint32_t* __restrict__ binRight, uint32_t* __restrict__ binSubtreeTris,
    float4* __restrict__ binBMin, float4* __restrict__ binBMax, uint32_t* __restrict__ validFlags) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= activeCount) return;

    uint32_t j = nearestNeighbor[i];
    if (j < activeCount && nearestNeighbor[j] == i) {
        if (i < j) {
            uint32_t leftNode = activeClusters[i];
            uint32_t rightNode = activeClusters[j];
            uint32_t newNode = atomicAdd(nextBinNode, 1u);
            binLeft[newNode] = leftNode;
            binRight[newNode] = rightNode;
            binSubtreeTris[newNode] = binSubtreeTris[leftNode] + binSubtreeTris[rightNode];
            binBMin[newNode] = UnionMin4(binBMin[leftNode], binBMin[rightNode]);
            binBMax[newNode] = UnionMax4(binBMax[leftNode], binBMax[rightNode]);
            activeClusters[i] = newNode;
            validFlags[i] = 1u;
        } else {
            validFlags[i] = 0u;
        }
    } else {
        validFlags[i] = 1u;
    }
}

__global__ __launch_bounds__(256, 4) void PlocCompactClustersKernel(
    const uint32_t* __restrict__ activeIn, const uint32_t* __restrict__ validFlags,
    const uint32_t* __restrict__ validOffsets, uint32_t activeCount,
    uint32_t* __restrict__ activeOut, uint32_t* __restrict__ outCount) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= activeCount) return;
    uint32_t keep = validFlags[i];
    uint32_t dst = validOffsets[i];
    if (keep != 0u) {
        activeOut[dst] = activeIn[i];
    }
    if (i == activeCount - 1u) {
        *outCount = dst + keep;
    }
}

__global__ __launch_bounds__(128, 4) void CollapseCWBVH8LevelKernel(
    const uint2* __restrict__ curFrontier, uint32_t frontierCount, uint32_t triCount,
    const uint32_t* __restrict__ binLeft, const uint32_t* __restrict__ binRight,
    const uint32_t* __restrict__ binSubtreeTris, const float4* __restrict__ binBMin,
    const float4* __restrict__ binBMax, const TriGeom* __restrict__ srcGeom,
    const TriShading* __restrict__ srcShading, const TriVertexExtra* __restrict__ srcExtra,
    CWBVHNode* __restrict__ outNodes, TriGeom* __restrict__ outGeom,
    TriShading* __restrict__ outShading, TriVertexExtra* __restrict__ outExtra,
    uint2* __restrict__ nextFrontier, uint32_t* __restrict__ nextFrontierCount,
    uint32_t* __restrict__ nextNodeIdx, uint32_t* __restrict__ nextTriIdx,
    uint32_t* __restrict__ leafSlotCounter) {
    __shared__ uint32_t sChBin[kCollapseBlockSize * 8u];
    __shared__ int sSlotToCh[kCollapseBlockSize * 8u];
    __shared__ uint32_t sGatherStack[kCollapseBlockSize * 4u];

    uint32_t f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= frontierCount) return;

    uint32_t tid = threadIdx.x;
    uint32_t* chBin = sChBin + tid * 8u;
    int* slotToCh = sSlotToCh + tid * 8u;
    uint32_t* gatherStack = sGatherStack + tid * 4u;

    uint2 item = curFrontier[f];
    uint32_t cwbvhIdx = item.x;
    uint32_t binNode = item.y;

    int chCount = 0;
    if (binSubtreeTris[binNode] <= 3u) {
        chBin[0] = binNode;
        chCount = 1;
    } else {
        chBin[0] = binLeft[binNode];
        chBin[1] = binRight[binNode];
        chCount = 2;
        while (chCount < 8) {
            int bestIdx = -1;
            float bestSa = -1.0f;
            for (int c = 0; c < chCount; ++c) {
                uint32_t cn = chBin[c];
                if (binSubtreeTris[cn] > 3u) {
                    float sa = AabbSurfaceAreaDev(binBMin[cn], binBMax[cn]);
                    if (sa > bestSa) {
                        bestSa = sa;
                        bestIdx = c;
                    }
                }
            }
            if (bestIdx < 0) break;
            uint32_t splitNode = chBin[bestIdx];
            chBin[bestIdx] = binLeft[splitNode];
            chBin[chCount] = binRight[splitNode];
            ++chCount;
        }
    }

    float4 nodeMin = make_float4(kInfinity, kInfinity, kInfinity, 0.0f);
    float4 nodeMax = make_float4(-kInfinity, -kInfinity, -kInfinity, 0.0f);
    for (int c = 0; c < chCount; ++c) {
        uint32_t cn = chBin[c];
        nodeMin = UnionMin4(nodeMin, binBMin[cn]);
        nodeMax = UnionMax4(nodeMax, binBMax[cn]);
    }

    float3 parentCenter =
        make_float3(0.5f * (nodeMin.x + nodeMax.x), 0.5f * (nodeMin.y + nodeMax.y),
                    0.5f * (nodeMin.z + nodeMax.z));

    for (int s = 0; s < 8; ++s) {
        slotToCh[s] = -1;
    }
    uint32_t usedSlots = 0u;
    for (int c = 0; c < chCount; ++c) {
        uint32_t cn = chBin[c];
        float4 cMin = binBMin[cn];
        float4 cMax = binBMax[cn];
        float dx = 0.5f * (cMin.x + cMax.x) - parentCenter.x;
        float dy = 0.5f * (cMin.y + cMax.y) - parentCenter.y;
        float dz = 0.5f * (cMin.z + cMax.z) - parentCenter.z;

        int bestSlot = -1;
        float bestScore = -kInfinity;
        for (int o = 0; o < 8; ++o) {
            if ((usedSlots & (1u << o)) != 0u) continue;
            float sx = ((o & 1) != 0) ? 1.0f : -1.0f;
            float sy = ((o & 2) != 0) ? 1.0f : -1.0f;
            float sz = ((o & 4) != 0) ? 1.0f : -1.0f;
            float score = dx * sx + dy * sy + dz * sz;
            if (score > bestScore) {
                bestScore = score;
                bestSlot = o;
            }
        }
        if (bestSlot >= 0) {
            slotToCh[bestSlot] = c;
            usedSlots |= (1u << bestSlot);
        }
    }

    uint32_t internalCount = 0u;
    uint32_t leafTriCount = 0u;
    uint32_t leafSlotCount = 0u;
    uint8_t imask = 0u;
    for (int s = 0; s < 8; ++s) {
        int c = slotToCh[s];
        if (c < 0) continue;
        uint32_t cn = chBin[c];
        uint32_t subTris = binSubtreeTris[cn];
        if (subTris > 3u) {
            ++internalCount;
            imask |= static_cast<uint8_t>(1u << s);
        } else {
            leafTriCount += subTris;
            ++leafSlotCount;
        }
    }

    uint32_t childBase = (internalCount > 0u) ? atomicAdd(nextNodeIdx, internalCount) : 0u;
    uint32_t triBase = (leafTriCount > 0u) ? atomicAdd(nextTriIdx, leafTriCount) : 0u;
    if (leafSlotCount > 0u) {
        atomicAdd(leafSlotCounter, leafSlotCount);
    }

    CWBVHNode node{};
    node.pMin[0] = nodeMin.x;
    node.pMin[1] = nodeMin.y;
    node.pMin[2] = nodeMin.z;
    node.e[0] = ComputeAxisQuantExponentDev(nodeMin.x, nodeMax.x);
    node.e[1] = ComputeAxisQuantExponentDev(nodeMin.y, nodeMax.y);
    node.e[2] = ComputeAxisQuantExponentDev(nodeMin.z, nodeMax.z);
    node.imask = imask;
    node.childBaseIdx = childBase;
    node.triBaseIdx = triBase;

    uint32_t nextInt = 0u;
    uint32_t primOff = 0u;

#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int c = slotToCh[s];
        if (c < 0) {
            node.meta[s] = 0u;
            node.qloX[s] = 0u;
            node.qloY[s] = 0u;
            node.qloZ[s] = 0u;
            node.qhiX[s] = 0u;
            node.qhiY[s] = 0u;
            node.qhiZ[s] = 0u;
            continue;
        }
        uint32_t cn = chBin[c];
        float4 cMin = binBMin[cn];
        float4 cMax = binBMax[cn];
        QuantizeChildBoundsDev(node.pMin[0], node.e[0], cMin.x, cMax.x, &node.qloX[s],
                               &node.qhiX[s]);
        QuantizeChildBoundsDev(node.pMin[1], node.e[1], cMin.y, cMax.y, &node.qloY[s],
                               &node.qhiY[s]);
        QuantizeChildBoundsDev(node.pMin[2], node.e[2], cMin.z, cMax.z, &node.qloZ[s],
                               &node.qhiZ[s]);

        if (binSubtreeTris[cn] <= 3u) {
            uint32_t slotOff = primOff;
            uint32_t emitted = 0u;
            int sp = 0;
            gatherStack[sp++] = cn;
            while (sp > 0) {
                uint32_t u = gatherStack[--sp];
                if (u < triCount) {
                    uint32_t origTri = binLeft[u];
                    uint32_t dstTri = triBase + primOff;
                    TriGeom tg = srcGeom[origTri];
                    tg.origTriIdx = origTri;
                    outGeom[dstTri] = tg;
                    if (srcShading != nullptr && outShading != nullptr) {
                        outShading[dstTri] = srcShading[origTri];
                    }
                    if (srcExtra != nullptr && outExtra != nullptr) {
                        outExtra[dstTri] = srcExtra[origTri];
                    }
                    ++primOff;
                    ++emitted;
                } else {
                    gatherStack[sp++] = binRight[u];
                    gatherStack[sp++] = binLeft[u];
                }
            }
            uint32_t unary = (emitted > 0u) ? ((1u << emitted) - 1u) : 0u;
            node.meta[s] = static_cast<uint8_t>((unary << 5u) | (slotOff & 0x1Fu));
        } else {
            node.meta[s] = static_cast<uint8_t>(0x20u | (24u + nextInt));
            uint32_t nfIdx = atomicAdd(nextFrontierCount, 1u);
            nextFrontier[nfIdx] = make_uint2(childBase + nextInt, cn);
            ++nextInt;
        }
    }

    outNodes[cwbvhIdx] = node;
}

} // namespace kernels

namespace {

uint32_t DivUp(uint32_t n, uint32_t d) {
    return (n + d - 1u) / d;
}

void GpuExclusiveScan(uint32_t* dData, uint32_t count, cudaStream_t stream) {
    if (count == 0u) return;
    constexpr uint32_t kBlock = 256u;
    uint32_t numBlocks = DivUp(count, kBlock);
    if (numBlocks == 1u) {
        kernels::ScanBlockKernel<<<1u, kBlock, 0, stream>>>(dData, count, nullptr);
        CUDA_CHECK_LAST();
        return;
    }
    DeviceBuffer<uint32_t> dBlockSums(numBlocks);
    kernels::ScanBlockKernel<<<numBlocks, kBlock, 0, stream>>>(dData, count, dBlockSums.Data());
    CUDA_CHECK_LAST();
    GpuExclusiveScan(dBlockSums.Data(), numBlocks, stream);
    kernels::AddBlockSumsKernel<<<numBlocks, kBlock, 0, stream>>>(dData, count, dBlockSums.Data());
    CUDA_CHECK_LAST();
}

} // namespace

void BuildCWBVHParentLinksGPU(const CWBVHNode* dNodes, uint32_t nodeCount, uint32_t* dParentNodes,
                              uint32_t* dInternalChildCounts, cudaStream_t stream) {
    if (dNodes == nullptr || nodeCount == 0u) return;
    CUDA_CHECK(cudaMemsetAsync(dParentNodes, 0xFF,
                               static_cast<size_t>(nodeCount) * sizeof(uint32_t), stream));
    uint32_t grid = DivUp(nodeCount, 256u);
    kernels::BuildCWBVHParentLinksKernel<<<grid, 256u, 0, stream>>>(dNodes, nodeCount, dParentNodes,
                                                                    dInternalChildCounts);
    CUDA_CHECK_LAST();
}

void ScatterReorderedTrianglesGPU(const TriGeom* dSrcGeom, const TriShading* dSrcShading,
                                  const TriVertexExtra* dSrcExtra, uint32_t srcTriCount,
                                  TriGeom* dDstGeom, TriShading* dDstShading,
                                  TriVertexExtra* dDstExtra, uint32_t dstTriCount,
                                  cudaStream_t stream) {
    if (dSrcGeom == nullptr || dDstGeom == nullptr || dstTriCount == 0u) return;
    uint32_t grid = DivUp(dstTriCount, 256u);
    kernels::ScatterReorderedTrianglesKernel<<<grid, 256u, 0, stream>>>(
        dSrcGeom, dSrcShading, dSrcExtra, srcTriCount, dDstGeom, dDstShading, dDstExtra,
        dstTriCount);
    CUDA_CHECK_LAST();
}

void RefitCWBVHFlatDeviceGPU(CWBVHNode* dNodes, uint32_t nodeCount, const TriGeom* dTriGeom,
                             const uint32_t* dParentNodes, const uint32_t* dInternalChildCounts,
                             uint32_t* dArrivalCounters, float4* dNodeBMin, float4* dNodeBMax,
                             float4* dSlotBMin, float4* dSlotBMax, Bounds3f* outWorldBounds,
                             cudaStream_t stream) {
    if (dNodes == nullptr || dTriGeom == nullptr || nodeCount == 0u) return;
    uint32_t grid = DivUp(nodeCount, 256u);
    kernels::ComputeCWBVHLeafBoundsKernel<<<grid, 256u, 0, stream>>>(
        dNodes, nodeCount, dTriGeom, dArrivalCounters, dSlotBMin, dSlotBMax);
    CUDA_CHECK_LAST();
    kernels::RefitCWBVHBottomUpKernel<<<grid, 256u, 0, stream>>>(
        dNodes, nodeCount, dParentNodes, dInternalChildCounts, dArrivalCounters, dNodeBMin,
        dNodeBMax, dSlotBMin, dSlotBMax);
    CUDA_CHECK_LAST();
    if (outWorldBounds != nullptr) {
        float4 rootMin{};
        float4 rootMax{};
        constexpr size_t kF4 = sizeof(float4);
        CUDA_CHECK(cudaMemcpyAsync(&rootMin, dNodeBMin, kF4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&rootMax, dNodeBMax, kF4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        *outWorldBounds = Bounds3f(Point3f(rootMin.x, rootMin.y, rootMin.z),
                                   Point3f(rootMax.x, rootMax.y, rootMax.z));
    }
}

GpuCWBVHBuildResult BuildCWBVH8LBVHDeviceGPU(const TriGeom* dSrcGeom, const TriShading* dSrcShading,
                                             const TriVertexExtra* dSrcExtra, uint32_t triCount,
                                             CWBVHNode* dOutNodes, TriGeom* dOutGeom,
                                             TriShading* dOutShading, TriVertexExtra* dOutExtra,
                                             cudaStream_t stream) {
    GpuCWBVHBuildResult res{};
    if (dSrcGeom == nullptr || dOutNodes == nullptr || dOutGeom == nullptr || triCount == 0u) {
        return res;
    }

    constexpr uint32_t kBlock = 256u;
    uint32_t reduceBlocks = std::min<uint32_t>(DivUp(triCount, kBlock), 256u);
    DeviceBuffer<float4> dBlockMin(reduceBlocks);
    DeviceBuffer<float4> dBlockMax(reduceBlocks);
    DeviceBuffer<float4> dSceneMinMax(2u);
    kernels::ComputeCentroidBoundsBlockKernel<<<reduceBlocks, kBlock, 0, stream>>>(
        dSrcGeom, triCount, dBlockMin.Data(), dBlockMax.Data());
    CUDA_CHECK_LAST();
    kernels::ReduceBoundsFinalKernel<<<1u, kBlock, 0, stream>>>(dBlockMin.Data(), dBlockMax.Data(),
                                                                reduceBlocks, dSceneMinMax.Data());
    CUDA_CHECK_LAST();

    DeviceBuffer<uint32_t> dKeysA(triCount);
    DeviceBuffer<uint32_t> dKeysB(triCount);
    DeviceBuffer<uint32_t> dValsA(triCount);
    DeviceBuffer<uint32_t> dValsB(triCount);
    uint32_t triBlocks = DivUp(triCount, kBlock);
    kernels::ComputeMortonCodesKernel<<<triBlocks, kBlock, 0, stream>>>(
        dSrcGeom, triCount, dSceneMinMax.Data(), dKeysA.Data(), dValsA.Data());
    CUDA_CHECK_LAST();

    uint32_t* keysIn = dKeysA.Data();
    uint32_t* keysOut = dKeysB.Data();
    uint32_t* valsIn = dValsA.Data();
    uint32_t* valsOut = dValsB.Data();
    if (triCount > 1u) {
        DeviceBuffer<uint32_t> dBlockHists(16u * triBlocks);
        for (uint32_t shift = 0u; shift < 32u; shift += 4u) {
            kernels::RadixCountKernel<<<triBlocks, kBlock, 0, stream>>>(
                keysIn, triCount, shift, triBlocks, dBlockHists.Data());
            CUDA_CHECK_LAST();
            GpuExclusiveScan(dBlockHists.Data(), 16u * triBlocks, stream);
            kernels::RadixScatterKernel<<<triBlocks, kBlock, 0, stream>>>(
                keysIn, valsIn, triCount, shift, triBlocks, dBlockHists.Data(), keysOut, valsOut);
            CUDA_CHECK_LAST();
            std::swap(keysIn, keysOut);
            std::swap(valsIn, valsOut);
        }
    }

    const uint32_t maxBinNodes = (triCount > 1u) ? (2u * triCount - 1u) : 1u;
    DeviceBuffer<uint32_t> dBinLeft(maxBinNodes);
    DeviceBuffer<uint32_t> dBinRight(maxBinNodes);
    DeviceBuffer<uint32_t> dBinSubtreeTris(maxBinNodes);
    DeviceBuffer<float4> dBinBMin(maxBinNodes);
    DeviceBuffer<float4> dBinBMax(maxBinNodes);
    DeviceBuffer<uint32_t> dActiveA(triCount);
    DeviceBuffer<uint32_t> dActiveB(triCount);

    kernels::PlocInitClustersKernel<<<triBlocks, kBlock, 0, stream>>>(
        dSrcGeom, valsIn, triCount, dBinLeft.Data(), dBinRight.Data(), dBinSubtreeTris.Data(),
        dBinBMin.Data(), dBinBMax.Data(), dActiveA.Data());
    CUDA_CHECK_LAST();

    uint32_t* dActiveCur = dActiveA.Data();
    uint32_t* dActiveNext = dActiveB.Data();
    uint32_t activeCount = triCount;

    if (activeCount > 1u) {
        DeviceBuffer<uint32_t> dNn(triCount);
        DeviceBuffer<uint32_t> dValidFlags(triCount);
        DeviceBuffer<uint32_t> dValidOffsets(triCount);
        DeviceBuffer<uint32_t> dNextBinNode(1u);
        DeviceBuffer<uint32_t> dNextActiveCount(1u);
        CUDA_CHECK(cudaMemcpyAsync(dNextBinNode.Data(), &triCount, sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, stream));

        while (activeCount > 1u) {
            uint32_t aBlocks = DivUp(activeCount, kBlock);
            kernels::PlocFindNearestNeighborKernel<<<aBlocks, kBlock, 0, stream>>>(
                dActiveCur, activeCount, dBinBMin.Data(), dBinBMax.Data(), dNn.Data());
            CUDA_CHECK_LAST();
            kernels::PlocMergeNeighborsKernel<<<aBlocks, kBlock, 0, stream>>>(
                dActiveCur, dNn.Data(), activeCount, dNextBinNode.Data(), dBinLeft.Data(),
                dBinRight.Data(), dBinSubtreeTris.Data(), dBinBMin.Data(), dBinBMax.Data(),
                dValidFlags.Data());
            CUDA_CHECK_LAST();
            CUDA_CHECK(cudaMemcpyAsync(dValidOffsets.Data(), dValidFlags.Data(),
                                       static_cast<size_t>(activeCount) * sizeof(uint32_t),
                                       cudaMemcpyDeviceToDevice, stream));
            GpuExclusiveScan(dValidOffsets.Data(), activeCount, stream);
            kernels::PlocCompactClustersKernel<<<aBlocks, kBlock, 0, stream>>>(
                dActiveCur, dValidFlags.Data(), dValidOffsets.Data(), activeCount, dActiveNext,
                dNextActiveCount.Data());
            CUDA_CHECK_LAST();
            CUDA_CHECK(cudaMemcpyAsync(&activeCount, dNextActiveCount.Data(), sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::swap(dActiveCur, dActiveNext);
        }
    }

    uint32_t binRoot = 0u;
    constexpr size_t kU32 = sizeof(uint32_t);
    CUDA_CHECK(cudaMemcpyAsync(&binRoot, dActiveCur, kU32, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    float4 rootMin{};
    float4 rootMax{};
    CUDA_CHECK(cudaMemcpyAsync(&rootMin, dBinBMin.Data() + binRoot, sizeof(float4),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&rootMax, dBinBMax.Data() + binRoot, sizeof(float4),
                               cudaMemcpyDeviceToHost, stream));

    const uint32_t maxNodes = std::max<uint32_t>(1u, triCount);
    DeviceBuffer<uint2> dFrontierA(maxNodes);
    DeviceBuffer<uint2> dFrontierB(maxNodes);
    DeviceBuffer<uint32_t> dNextFrontierCount(1u);
    DeviceBuffer<uint32_t> dNextNodeIdx(1u);
    DeviceBuffer<uint32_t> dNextTriIdx(1u);
    DeviceBuffer<uint32_t> dLeafSlotCounter(1u);

    uint2 rootItem = make_uint2(0u, binRoot);
    uint32_t initOne = 1u;
    uint32_t initZero = 0u;
    CUDA_CHECK(cudaMemcpyAsync(dFrontierA.Data(), &rootItem, sizeof(uint2), cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(dNextNodeIdx.Data(), &initOne, sizeof(uint32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dNextTriIdx.Data(), &initZero, sizeof(uint32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dLeafSlotCounter.Data(), &initZero, sizeof(uint32_t),
                               cudaMemcpyHostToDevice, stream));

    uint2* curFront = dFrontierA.Data();
    uint2* nextFront = dFrontierB.Data();
    uint32_t frontCount = 1u;
    uint32_t depth = 0u;

    while (frontCount > 0u) {
        CUDA_CHECK(cudaMemsetAsync(dNextFrontierCount.Data(), 0, sizeof(uint32_t), stream));
        uint32_t fBlocks = DivUp(frontCount, 128u);
        kernels::CollapseCWBVH8LevelKernel<<<fBlocks, 128u, 0, stream>>>(
            curFront, frontCount, triCount, dBinLeft.Data(), dBinRight.Data(),
            dBinSubtreeTris.Data(), dBinBMin.Data(), dBinBMax.Data(), dSrcGeom, dSrcShading,
            dSrcExtra, dOutNodes, dOutGeom, dOutShading, dOutExtra, nextFront,
            dNextFrontierCount.Data(), dNextNodeIdx.Data(), dNextTriIdx.Data(),
            dLeafSlotCounter.Data());
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaMemcpyAsync(&frontCount, dNextFrontierCount.Data(), sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::swap(curFront, nextFront);
        ++depth;
    }

    uint32_t outNodeCount = 0u;
    uint32_t outTriCount = 0u;
    uint32_t outLeafCount = 0u;
    CUDA_CHECK(cudaMemcpyAsync(&outNodeCount, dNextNodeIdx.Data(), sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&outTriCount, dNextTriIdx.Data(), sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&outLeafCount, dLeafSlotCounter.Data(), sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    res.nodeCount = outNodeCount;
    res.triCount = outTriCount;
    res.leafCount = outLeafCount;
    res.maxDepth = depth;
    res.worldBounds = Bounds3f(Point3f(rootMin.x, rootMin.y, rootMin.z),
                               Point3f(rootMax.x, rootMax.y, rootMax.z));
    return res;
}

void CWBVHBackend::RefitFlatDevice(cudaStream_t stream) {
    const uint32_t nodeCount = static_cast<uint32_t>(dNodes_.Size());
    if (isTwoLevel_ || nodeCount == 0u || dTriGeom_.Size() == 0u) return;

    if (!refitLinksValid_ || dRefitParentNodes_.Size() < nodeCount) {
        dRefitParentNodes_.Resize(nodeCount);
        dRefitChildCounts_.Resize(nodeCount);
        dRefitArrival_.Resize(nodeCount);
        dRefitNodeBMin_.Resize(nodeCount);
        dRefitNodeBMax_.Resize(nodeCount);
        dRefitSlotBMin_.Resize(static_cast<size_t>(nodeCount) * 8u);
        dRefitSlotBMax_.Resize(static_cast<size_t>(nodeCount) * 8u);
        BuildCWBVHParentLinksGPU(dNodes_.Data(), nodeCount, dRefitParentNodes_.Data(),
                                 dRefitChildCounts_.Data(), stream);
        refitLinksValid_ = true;
    }

    Bounds3f wb;
    RefitCWBVHFlatDeviceGPU(dNodes_.Data(), nodeCount, dTriGeom_.Data(), dRefitParentNodes_.Data(),
                            dRefitChildCounts_.Data(), dRefitArrival_.Data(),
                            dRefitNodeBMin_.Data(), dRefitNodeBMax_.Data(), dRefitSlotBMin_.Data(),
                            dRefitSlotBMax_.Data(), &wb, stream);
    worldBounds_ = wb;
    hostData_.worldBounds = wb;
    hostData_.temporalBinCount = 1u;
    for (uint32_t& r : hostData_.temporalRootNodes) {
        r = 0u;
    }
    dTriMotion_.Free();
    dTriNormalMotion_.Free();
}

void CWBVHBackend::RefitFlatGPU(const HostTriangleMesh& mesh, cudaStream_t stream) {
    const uint32_t nodeCount = static_cast<uint32_t>(dNodes_.Size());
    const uint32_t dstTriCount = static_cast<uint32_t>(dTriGeom_.Size());
    if (isTwoLevel_ || nodeCount == 0u || dstTriCount == 0u || mesh.geom.empty()) return;

    DeviceBuffer<TriGeom> dSrcGeom;
    DeviceBuffer<TriShading> dSrcShading;
    DeviceBuffer<TriVertexExtra> dSrcExtra;
    dSrcGeom.Upload(mesh.geom);
    if (mesh.shading.size() == mesh.geom.size()) {
        dSrcShading.Upload(mesh.shading);
    }
    const bool hasExtra =
        (dTriVertexExtra_.Size() == dstTriCount && mesh.vertexExtra.size() == mesh.geom.size());
    if (hasExtra) {
        dSrcExtra.Upload(mesh.vertexExtra);
    }

    ScatterReorderedTrianglesGPU(
        dSrcGeom.Data(), dSrcShading.Data(), hasExtra ? dSrcExtra.Data() : nullptr,
        static_cast<uint32_t>(mesh.geom.size()), dTriGeom_.Data(), dTriShading_.Data(),
        hasExtra ? dTriVertexExtra_.Data() : nullptr, dstTriCount, stream);

    RefitFlatDevice(stream);
}

void CWBVHBackend::BuildFlatLBVHDevice(const TriGeom* dSrcGeom, const TriShading* dSrcShading,
                                       const TriVertexExtra* dSrcExtra, uint32_t triCount,
                                       cudaStream_t stream) {
    Clear();
    if (dSrcGeom == nullptr || triCount == 0u) return;

    auto t0 = std::chrono::high_resolution_clock::now();
    const uint32_t maxNodes = std::max<uint32_t>(1u, triCount);
    DeviceBuffer<CWBVHNode> dScratchNodes(maxNodes);
    dTriGeom_.Resize(triCount);
    if (dSrcShading != nullptr) {
        dTriShading_.Resize(triCount);
    }
    if (dSrcExtra != nullptr) {
        dTriVertexExtra_.Resize(triCount);
    }

    GpuCWBVHBuildResult res = BuildCWBVH8LBVHDeviceGPU(
        dSrcGeom, dSrcShading, dSrcExtra, triCount, dScratchNodes.Data(), dTriGeom_.Data(),
        dSrcShading != nullptr ? dTriShading_.Data() : nullptr,
        dSrcExtra != nullptr ? dTriVertexExtra_.Data() : nullptr, stream);
    dNodes_.Resize(res.nodeCount);
    if (res.nodeCount > 0u) {
        const size_t nodeBytes = static_cast<size_t>(res.nodeCount) * sizeof(CWBVHNode);
        CUDA_CHECK(cudaMemcpyAsync(dNodes_.Data(), dScratchNodes.Data(), nodeBytes,
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    isTwoLevel_ = false;
    refitLinksValid_ = false;
    stats_.nodeCount = res.nodeCount;
    stats_.triCount = res.triCount;
    stats_.leafCount = res.leafCount;
    stats_.maxDepth = res.maxDepth;
    stats_.buildTimeMs = std::chrono::duration<float, std::milli>(t1 - t0).count();
    tlasMaxDepth_ = 0u;
    blasMaxDepth_ = res.maxDepth;
    uniqueTriCount_ = triCount;
    instanceCount_ = 0u;
    worldBounds_ = res.worldBounds;
    hostData_.origTriCount = triCount;
    hostData_.temporalBinCount = 1u;
    for (uint32_t& r : hostData_.temporalRootNodes) {
        r = 0u;
    }
    hostData_.worldBounds = res.worldBounds;
    hostData_.stats = stats_;
}

void CWBVHBackend::BuildFlatLBVHGPU(const HostTriangleMesh& mesh, cudaStream_t stream) {
    if (mesh.geom.empty()) {
        Clear();
        return;
    }
    DeviceBuffer<TriGeom> dSrcGeom;
    DeviceBuffer<TriShading> dSrcShading;
    DeviceBuffer<TriVertexExtra> dSrcExtra;
    dSrcGeom.Upload(mesh.geom);
    const bool hasShading = (mesh.shading.size() == mesh.geom.size());
    if (hasShading) {
        dSrcShading.Upload(mesh.shading);
    }
    const bool hasExtra =
        (!mesh.vertexExtra.empty() && mesh.vertexExtra.size() == mesh.geom.size());
    if (hasExtra) {
        dSrcExtra.Upload(mesh.vertexExtra);
    }
    BuildFlatLBVHDevice(dSrcGeom.Data(), hasShading ? dSrcShading.Data() : nullptr,
                        hasExtra ? dSrcExtra.Data() : nullptr,
                        static_cast<uint32_t>(mesh.geom.size()), stream);
}

} // namespace pbrt
