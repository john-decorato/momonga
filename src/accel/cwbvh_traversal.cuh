#pragma once

#include "accel/bvh_common.cuh"
#include "core/math.cuh"
#include "materials/material.cuh"

#if defined(__CUDA_ARCH__)
#include <cuda_fp16.h>
#endif

#include <cstring>

namespace pbrt {

inline constexpr int kCWBVHSharedStackDepth = 24;
inline constexpr int kCWBVHMaxStackDepth = 64;
inline constexpr int kCWBVHOverflowDepth = kCWBVHMaxStackDepth - kCWBVHSharedStackDepth;

struct WatertightRay {
    int kx = 0;
    int ky = 1;
    int kz = 2;
    float sx = 0.0f;
    float sy = 0.0f;
    float sz = 1.0f;
};

PBRT_HD WatertightRay MakeWatertightRay(const Vec3f& rayDir) {
    WatertightRay w;
    w.kz = MaxDimension(Abs(rayDir));
    w.kx = (w.kz + 1) % 3;
    w.ky = (w.kx + 1) % 3;
    Vec3f d = Permute(rayDir, w.kx, w.ky, w.kz);
    float invDz = 1.0f / d.z;
    w.sx = -d.x * invDz;
    w.sy = -d.y * invDz;
    w.sz = invDz;
    return w;
}

struct AlphaTestData {
    const TriShading* triShading = nullptr;
    const GpuMaterial* materials = nullptr;
    const cudaTextureObject_t* textures = nullptr;
    uint32_t textureCount = 0u;
};

PBRT_D bool PassesAlphaMaskTest(uint32_t tIdx, float b1, float b2, const AlphaTestData& alphaTest,
                                uint32_t alphaHash = 0u) {
    if (alphaTest.triShading == nullptr || alphaTest.materials == nullptr) return true;
    const TriShading& ts = alphaTest.triShading[tIdx];
    const GpuMaterial& mat = alphaTest.materials[ts.matId];
    bool isMask = (mat.flags & kMatFlagAlphaMask) != 0u;
    bool isBlend = (mat.flags & kMatFlagAlphaBlend) != 0u;
    if (!isMask && !isBlend) return true;
    float alpha = mat.opacity;
#if defined(__CUDA_ARCH__)
    if (mat.albedoTexId >= 0 && static_cast<uint32_t>(mat.albedoTexId) < alphaTest.textureCount &&
        alphaTest.textures != nullptr) {
        float b0 = 1.0f - b1 - b2;
        Vec2f uv = b0 * ts.uv0 + b1 * ts.uv1 + b2 * ts.uv2;
        alpha *= tex2D<float4>(alphaTest.textures[mat.albedoTexId], uv.x, uv.y).w;
    }
#else
    (void)b1;
    (void)b2;
#endif
    if (isBlend) {
        if (alpha >= 0.999f) return true;
        if (alpha <= 1e-4f) return false;
        uint32_t h = alphaHash ^ (tIdx * 0x9E3779B9u + 0x85EBCA6Bu);
        h ^= (h >> 16);
        h *= 0x7FEB352Du;
        h ^= (h >> 15);
        h *= 0x846CA68Bu;
        h ^= (h >> 16);
        float threshold = static_cast<float>(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
        return threshold < alpha;
    }
    (void)alphaHash;
    return alpha >= mat.alphaCutoff;
}

#if defined(__CUDA_ARCH__)
PBRT_D void LoadTriGeomLdg(const TriGeom* __restrict__ triGeom, uint32_t triIdx, Vec3f& v0,
                           Vec3f& v1, Vec3f& v2, uint32_t& triFlags) {
    const float4* ptr = reinterpret_cast<const float4*>(triGeom + triIdx);
    float4 f0 = __ldg(ptr + 0);
    float4 f1 = __ldg(ptr + 1);
    float4 f2 = __ldg(ptr + 2);
    v0 = Vec3f(f0.x, f0.y, f0.z);
    v1 = Vec3f(f1.x, f1.y, f1.z);
    v2 = Vec3f(f2.x, f2.y, f2.z);
    triFlags = __float_as_uint(f1.w);
}

PBRT_D CWBVHNode LoadCWBVHNodeLdg(const CWBVHNode* __restrict__ nodes, uint32_t nodeIdx) {
    const uint4* ptr = reinterpret_cast<const uint4*>(nodes + nodeIdx);
    uint4 raw[5];
    raw[0] = __ldg(ptr + 0);
    raw[1] = __ldg(ptr + 1);
    raw[2] = __ldg(ptr + 2);
    raw[3] = __ldg(ptr + 3);
    raw[4] = __ldg(ptr + 4);
    CWBVHNode out;
    std::memcpy(&out, raw, sizeof(CWBVHNode));
    return out;
}

PBRT_D GpuInstance LoadGpuInstanceLdg(const GpuInstance* __restrict__ instances, uint32_t idx) {
    const float4* ptr = reinterpret_cast<const float4*>(instances + idx);
    float4 raw[7];
#pragma unroll
    for (int k = 0; k < 7; ++k) {
        raw[k] = __ldg(ptr + k);
    }
    GpuInstance out;
    std::memcpy(&out, raw, sizeof(GpuInstance));
    return out;
}
#endif

// PBRT v3 watertight ray-triangle intersection (Woop et al. 2013) with precomputed ray shear
PBRT_HD bool IntersectTriangleWatertightPrecomputed(const Ray& ray, const WatertightRay& wray,
                                                    const Vec3f& v0, const Vec3f& v1,
                                                    const Vec3f& v2, uint32_t triIdx, RayHit* hit) {
    Vec3f p0t = Permute(v0 - ray.o, wray.kx, wray.ky, wray.kz);
    Vec3f p1t = Permute(v1 - ray.o, wray.kx, wray.ky, wray.kz);
    Vec3f p2t = Permute(v2 - ray.o, wray.kx, wray.ky, wray.kz);

    p0t.x += wray.sx * p0t.z;
    p0t.y += wray.sy * p0t.z;
    p1t.x += wray.sx * p1t.z;
    p1t.y += wray.sy * p1t.z;
    p2t.x += wray.sx * p2t.z;
    p2t.y += wray.sy * p2t.z;

    float e0 = p1t.x * p2t.y - p1t.y * p2t.x;
    float e1 = p2t.x * p0t.y - p2t.y * p0t.x;
    float e2 = p0t.x * p1t.y - p0t.y * p1t.x;

    if ((e0 < 0.0f || e1 < 0.0f || e2 < 0.0f) && (e0 > 0.0f || e1 > 0.0f || e2 > 0.0f)) {
        return false;
    }
    float det = e0 + e1 + e2;
    if (det == 0.0f) {
        return false;
    }

    p0t.z *= wray.sz;
    p1t.z *= wray.sz;
    p2t.z *= wray.sz;

    float tScaled = e0 * p0t.z + e1 * p1t.z + e2 * p2t.z;
    if (det < 0.0f && (tScaled >= 0.0f || tScaled < ray.tMax * det)) {
        return false;
    }
    if (det > 0.0f && (tScaled <= 0.0f || tScaled > ray.tMax * det)) {
        return false;
    }

    float invDet = 1.0f / det;
    float b0 = e0 * invDet;
    float b1 = e1 * invDet;
    float b2 = e2 * invDet;
    float t = tScaled * invDet;

    // Conservative floating-point error check on t (PBRT v3 Section 3.6.2)
    float maxZt = MaxComponent(Abs(Vec3f(p0t.z, p1t.z, p2t.z)));
    float deltaZ = Gamma(3) * maxZt;
    float maxXt = MaxComponent(Abs(Vec3f(p0t.x, p1t.x, p2t.x)));
    float maxYt = MaxComponent(Abs(Vec3f(p0t.y, p1t.y, p2t.y)));
    float deltaX = Gamma(5) * (maxXt + maxZt);
    float deltaY = Gamma(5) * (maxYt + maxZt);
    float deltaE = 2.0f * (Gamma(2) * maxXt * maxYt + deltaY * maxXt + deltaX * maxYt);
    float maxE = MaxComponent(Abs(Vec3f(e0, e1, e2)));
    float deltaT =
        3.0f * (Gamma(3) * maxE * maxZt + deltaE * maxZt + deltaZ * maxE) * fabsf(invDet);
    if (t <= deltaT) {
        return false;
    }

    if (hit != nullptr) {
        Vec3f xAbsSum = Abs(b0 * v0) + Abs(b1 * v1) + Abs(b2 * v2);
        hit->t = t;
        hit->u = b1;
        hit->v = b2;
        hit->triIdx = triIdx;
        hit->pError = Gamma(7) * xAbsSum;
        hit->hit = true;
    }
    return true;
}

PBRT_HD bool IntersectTriangleWatertight(const Ray& ray, const TriGeom& tri, uint32_t triIdx,
                                         RayHit* hit) {
    WatertightRay wray = MakeWatertightRay(ray.d);
    return IntersectTriangleWatertightPrecomputed(ray, wray, tri.v0, tri.v1, tri.v2, triIdx, hit);
}

PBRT_D float DecodeCWBVHScale(uint8_t biasedExp) {
    return (biasedExp == 0) ? 0.0f : __uint_as_float(static_cast<uint32_t>(biasedExp) << 23);
}

PBRT_D float IntersectCWBVHSlotTMin(const CWBVHNode& node, int slot, const Vec3f& adjOrig,
                                    const Vec3f& adjScale, bool negX, bool negY, bool negZ,
                                    float rayTMax) {
    float nearX = static_cast<float>(negX ? node.qhiX[slot] : node.qloX[slot]);
    float farX = static_cast<float>(negX ? node.qloX[slot] : node.qhiX[slot]);
    float nearY = static_cast<float>(negY ? node.qhiY[slot] : node.qloY[slot]);
    float farY = static_cast<float>(negY ? node.qloY[slot] : node.qhiY[slot]);
    float nearZ = static_cast<float>(negZ ? node.qhiZ[slot] : node.qloZ[slot]);
    float farZ = static_cast<float>(negZ ? node.qloZ[slot] : node.qhiZ[slot]);

    float t0x = fmaf(nearX, adjScale.x, adjOrig.x);
    float t1x = fmaf(farX, adjScale.x, adjOrig.x);
    float t0y = fmaf(nearY, adjScale.y, adjOrig.y);
    float t1y = fmaf(farY, adjScale.y, adjOrig.y);
    float t0z = fmaf(nearZ, adjScale.z, adjOrig.z);
    float t1z = fmaf(farZ, adjScale.z, adjOrig.z);

    float tmin = fmaxf(fmaxf(fmaxf(t0x, t0y), t0z), 0.0f);
    float tmax = fminf(fminf(fminf(t1x, t1y), t1z), rayTMax);
    return (tmin <= tmax * (1.0f + 2.0f * Gamma(3))) ? tmin : kInfinity;
}

PBRT_D uint16_t EncodeConservativeTMin(float t) {
#if defined(__CUDA_ARCH__)
    float clamped = fminf(fmaxf(t, 0.0f), 65504.0f);
    return __half_as_ushort(__float2half_rd(clamped));
#else
    (void)t;
    return 0u;
#endif
}

PBRT_D float DecodeConservativeTMin(uint16_t h) {
#if defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(h));
#else
    (void)h;
    return 0.0f;
#endif
}

PBRT_D void PushCWBVHStack(int& stackPtr, uint32_t base, uint32_t maskWord, float minT,
                           uint32_t* __restrict__ sStackBase, uint16_t* __restrict__ sStackMask,
                           uint16_t* __restrict__ sStackTMin, uint32_t stackStride,
                           uint32_t* __restrict__ gOverflowBase,
                           uint16_t* __restrict__ gOverflowMask, uint32_t globalThreadIdx,
                           uint32_t globalThreadStride) {
    int maxStack = (gOverflowBase != nullptr && gOverflowMask != nullptr && globalThreadStride > 0u)
                       ? kCWBVHMaxStackDepth
                       : kCWBVHSharedStackDepth;
    if (stackPtr >= maxStack) return;
    if (stackPtr < kCWBVHSharedStackDepth) {
        sStackBase[stackPtr * stackStride + threadIdx.x] = base;
        sStackMask[stackPtr * stackStride + threadIdx.x] = static_cast<uint16_t>(maskWord);
        if (sStackTMin != nullptr) {
            sStackTMin[stackPtr * stackStride + threadIdx.x] = EncodeConservativeTMin(minT);
        }
    } else {
        uint32_t ov = static_cast<uint32_t>(stackPtr - kCWBVHSharedStackDepth);
        gOverflowBase[ov * globalThreadStride + globalThreadIdx] = base;
        gOverflowMask[ov * globalThreadStride + globalThreadIdx] = static_cast<uint16_t>(maskWord);
    }
    ++stackPtr;
}

PBRT_D bool PopCWBVHStack(int& stackPtr, uint32_t oct, float rayTMax, uint32_t& nodeIdx,
                          uint32_t* __restrict__ sStackBase, uint16_t* __restrict__ sStackMask,
                          uint16_t* __restrict__ sStackTMin, uint32_t stackStride,
                          uint32_t* __restrict__ gOverflowBase,
                          uint16_t* __restrict__ gOverflowMask, uint32_t globalThreadIdx,
                          uint32_t globalThreadStride) {
    --stackPtr;
    uint32_t base = 0u;
    uint32_t maskWord = 0u;
    if (stackPtr < kCWBVHSharedStackDepth) {
        if (sStackTMin != nullptr) {
            float minT = DecodeConservativeTMin(sStackTMin[stackPtr * stackStride + threadIdx.x]);
            if (minT > rayTMax * (1.0f + 4.0f * Gamma(3))) {
                return false;
            }
        }
        base = sStackBase[stackPtr * stackStride + threadIdx.x];
        maskWord = static_cast<uint32_t>(sStackMask[stackPtr * stackStride + threadIdx.x]);
    } else {
        uint32_t ov = static_cast<uint32_t>(stackPtr - kCWBVHSharedStackDepth);
        base = gOverflowBase[ov * globalThreadStride + globalThreadIdx];
        maskWord = static_cast<uint32_t>(gOverflowMask[ov * globalThreadStride + globalThreadIdx]);
    }
    uint32_t orderMask = maskWord & 0xFFu;
    uint32_t b = static_cast<uint32_t>(__ffs(static_cast<int>(orderMask)) - 1);
    maskWord &= ~(1u << b);
    if ((maskWord & 0xFFu) != 0u) {
        if (stackPtr < kCWBVHSharedStackDepth) {
            sStackMask[stackPtr * stackStride + threadIdx.x] = static_cast<uint16_t>(maskWord);
        } else {
            uint32_t ov = static_cast<uint32_t>(stackPtr - kCWBVHSharedStackDepth);
            gOverflowMask[ov * globalThreadStride + globalThreadIdx] =
                static_cast<uint16_t>(maskWord);
        }
        ++stackPtr;
    }
    uint32_t slot = b ^ oct;
    uint32_t parentImask = (maskWord >> 8) & 0xFFu;
    uint32_t rank = static_cast<uint32_t>(__popc(parentImask & ((1u << slot) - 1u)));
    nodeIdx = base + rank;
    return true;
}

PBRT_D RayHit IntersectCWBVHShared(
    const CWBVHNode* __restrict__ nodes, const TriGeom* __restrict__ triGeom, Ray ray,
    uint32_t* __restrict__ sStackBase, uint16_t* __restrict__ sStackMask, uint32_t stackStride,
    uint32_t* __restrict__ gOverflowBase = nullptr, uint16_t* __restrict__ gOverflowMask = nullptr,
    uint32_t globalThreadIdx = 0u, uint32_t globalThreadStride = 0u, AlphaTestData alphaTest = {},
    uint32_t alphaHash = 0u, uint16_t* __restrict__ sStackTMin = nullptr,
    const TriGeomMotion* __restrict__ triMotion = nullptr, float rayTime = 0.0f) {
    RayHit best;
    best.t = ray.tMax;
    if (nodes == nullptr) return best;

    auto safeInv = [](float v) { return 1.0f / (fabsf(v) > 1e-18f ? v : copysignf(1e-18f, v)); };
    Vec3f invDir(safeInv(ray.d.x), safeInv(ray.d.y), safeInv(ray.d.z));
    bool negX = (invDir.x < 0.0f);
    bool negY = (invDir.y < 0.0f);
    bool negZ = (invDir.z < 0.0f);
    uint32_t oct = (negX ? 1u : 0u) | (negY ? 2u : 0u) | (negZ ? 4u : 0u);
    WatertightRay wray = MakeWatertightRay(ray.d);

    int stackPtr = 0;
    uint32_t nodeIdx = 0u;
    bool haveNode = true;

    while (haveNode || stackPtr > 0) {
        if (!haveNode) {
            if (!PopCWBVHStack(stackPtr, oct, ray.tMax, nodeIdx, sStackBase, sStackMask, sStackTMin,
                               stackStride, gOverflowBase, gOverflowMask, globalThreadIdx,
                               globalThreadStride)) {
                continue;
            }
            haveNode = true;
        }

        while (haveNode) {
#if defined(__CUDA_ARCH__)
            const CWBVHNode node = LoadCWBVHNodeLdg(nodes, nodeIdx);
#else
            const CWBVHNode node = nodes[nodeIdx];
#endif
            Vec3f scale(DecodeCWBVHScale(node.e[0]), DecodeCWBVHScale(node.e[1]),
                        DecodeCWBVHScale(node.e[2]));
            Vec3f adjOrig((node.pMin[0] - ray.o.x) * invDir.x, (node.pMin[1] - ray.o.y) * invDir.y,
                          (node.pMin[2] - ray.o.z) * invDir.z);
            Vec3f adjScale = scale * invDir;

            uint32_t internalOrderMask = 0u;
            uint32_t bestOrderBit = 0xFFFFFFFFu;
            float bestChildTMin = kInfinity;
            float secondChildTMin = kInfinity;
            uint32_t triBits = 0u;

#pragma unroll
            for (int slot = 0; slot < 8; ++slot) {
                uint8_t m = node.meta[slot];
                if (m == 0) continue;

                float slotTMin = IntersectCWBVHSlotTMin(node, slot, adjOrig, adjScale, negX, negY,
                                                        negZ, ray.tMax);
                if (slotTMin == kInfinity) continue;

                if ((node.imask >> slot) & 1u) {
                    uint32_t orderBit = static_cast<uint32_t>(slot) ^ oct;
                    internalOrderMask |= (1u << orderBit);
                    if (slotTMin < bestChildTMin) {
                        secondChildTMin = bestChildTMin;
                        bestChildTMin = slotTMin;
                        bestOrderBit = orderBit;
                    } else if (slotTMin < secondChildTMin) {
                        secondChildTMin = slotTMin;
                    }
                } else {
                    uint32_t unary = static_cast<uint32_t>(m >> 5);
                    uint32_t off = static_cast<uint32_t>(m & 0x1Fu);
                    triBits |= (unary << off);
                }
            }

            uint32_t triBase = node.triBaseIdx;
            uint32_t childBase = node.childBaseIdx;
            uint8_t imask = node.imask;

            while (triBits != 0u) {
                uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(triBits)) - 1);
                triBits &= ~(1u << bit);
                uint32_t tIdx = triBase + bit;
                Vec3f v0;
                Vec3f v1;
                Vec3f v2;
                uint32_t triFlags = kTriFlagNone;
#if defined(__CUDA_ARCH__)
                LoadTriGeomLdg(triGeom, tIdx, v0, v1, v2, triFlags);
#else
                v0 = triGeom[tIdx].v0;
                v1 = triGeom[tIdx].v1;
                v2 = triGeom[tIdx].v2;
                triFlags = triGeom[tIdx].flags;
#endif
                if (triMotion != nullptr && rayTime > 0.0f) {
                    const TriGeomMotion& tm = triMotion[tIdx];
                    v0 += tm.dv0 * rayTime;
                    v1 += tm.dv1 * rayTime;
                    v2 += tm.dv2 * rayTime;
                }
                if ((triFlags & kTriFlagAlphaMask) == 0u) {
                    if (IntersectTriangleWatertightPrecomputed(ray, wray, v0, v1, v2, tIdx,
                                                               &best)) {
                        ray.tMax = best.t;
                    }
                } else {
                    RayHit cand;
                    if (IntersectTriangleWatertightPrecomputed(ray, wray, v0, v1, v2, tIdx,
                                                               &cand) &&
                        PassesAlphaMaskTest(tIdx, cand.u, cand.v, alphaTest, alphaHash)) {
                        best = cand;
                        ray.tMax = cand.t;
                    }
                }
            }

            float tLimit = ray.tMax * (1.0f + 4.0f * Gamma(3));
            if (internalOrderMask != 0u && bestChildTMin <= tLimit) {
                internalOrderMask &= ~(1u << bestOrderBit);
                if (internalOrderMask != 0u && secondChildTMin <= tLimit) {
                    PushCWBVHStack(stackPtr, childBase,
                                   (static_cast<uint32_t>(imask) << 8) | internalOrderMask,
                                   secondChildTMin, sStackBase, sStackMask, sStackTMin, stackStride,
                                   gOverflowBase, gOverflowMask, globalThreadIdx,
                                   globalThreadStride);
                }
                uint32_t slot = bestOrderBit ^ oct;
                uint32_t rank = static_cast<uint32_t>(__popc(imask & ((1u << slot) - 1u)));
                nodeIdx = childBase + rank;
                haveNode = true;
            } else {
                haveNode = false;
            }
        }
    }

    return best;
}

PBRT_D bool
OccludedCWBVHShared(const CWBVHNode* __restrict__ nodes, const TriGeom* __restrict__ triGeom,
                    Ray ray, uint32_t* __restrict__ sStackBase, uint16_t* __restrict__ sStackMask,
                    uint32_t stackStride, uint32_t* __restrict__ gOverflowBase = nullptr,
                    uint16_t* __restrict__ gOverflowMask = nullptr, uint32_t globalThreadIdx = 0u,
                    uint32_t globalThreadStride = 0u, AlphaTestData alphaTest = {},
                    uint32_t alphaHash = 0u, const TriGeomMotion* __restrict__ triMotion = nullptr,
                    float rayTime = 0.0f) {
    if (nodes == nullptr) return false;

    auto safeInv = [](float v) { return 1.0f / (fabsf(v) > 1e-18f ? v : copysignf(1e-18f, v)); };
    Vec3f invDir(safeInv(ray.d.x), safeInv(ray.d.y), safeInv(ray.d.z));
    bool negX = (invDir.x < 0.0f);
    bool negY = (invDir.y < 0.0f);
    bool negZ = (invDir.z < 0.0f);
    uint32_t oct = (negX ? 1u : 0u) | (negY ? 2u : 0u) | (negZ ? 4u : 0u);
    WatertightRay wray = MakeWatertightRay(ray.d);

    int stackPtr = 0;
    uint32_t nodeIdx = 0u;
    bool haveNode = true;

    while (haveNode || stackPtr > 0) {
        if (!haveNode) {
            if (!PopCWBVHStack(stackPtr, oct, ray.tMax, nodeIdx, sStackBase, sStackMask, nullptr,
                               stackStride, gOverflowBase, gOverflowMask, globalThreadIdx,
                               globalThreadStride)) {
                continue;
            }
            haveNode = true;
        }

        while (haveNode) {
#if defined(__CUDA_ARCH__)
            const CWBVHNode node = LoadCWBVHNodeLdg(nodes, nodeIdx);
#else
            const CWBVHNode node = nodes[nodeIdx];
#endif
            Vec3f scale(DecodeCWBVHScale(node.e[0]), DecodeCWBVHScale(node.e[1]),
                        DecodeCWBVHScale(node.e[2]));
            Vec3f adjOrig((node.pMin[0] - ray.o.x) * invDir.x, (node.pMin[1] - ray.o.y) * invDir.y,
                          (node.pMin[2] - ray.o.z) * invDir.z);
            Vec3f adjScale = scale * invDir;

            uint32_t internalOrderMask = 0u;
            uint32_t triBits = 0u;

#pragma unroll
            for (int slot = 0; slot < 8; ++slot) {
                uint8_t m = node.meta[slot];
                if (m == 0) continue;

                float slotTMin = IntersectCWBVHSlotTMin(node, slot, adjOrig, adjScale, negX, negY,
                                                        negZ, ray.tMax);
                if (slotTMin == kInfinity) continue;

                if ((node.imask >> slot) & 1u) {
                    internalOrderMask |= (1u << (static_cast<uint32_t>(slot) ^ oct));
                } else {
                    uint32_t unary = static_cast<uint32_t>(m >> 5);
                    uint32_t off = static_cast<uint32_t>(m & 0x1Fu);
                    triBits |= (unary << off);
                }
            }

            uint32_t triBase = node.triBaseIdx;
            while (triBits != 0u) {
                uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(triBits)) - 1);
                triBits &= ~(1u << bit);
                uint32_t tIdx = triBase + bit;
                Vec3f v0;
                Vec3f v1;
                Vec3f v2;
                uint32_t triFlags = kTriFlagNone;
#if defined(__CUDA_ARCH__)
                LoadTriGeomLdg(triGeom, tIdx, v0, v1, v2, triFlags);
#else
                v0 = triGeom[tIdx].v0;
                v1 = triGeom[tIdx].v1;
                v2 = triGeom[tIdx].v2;
                triFlags = triGeom[tIdx].flags;
#endif
                if (triMotion != nullptr && rayTime > 0.0f) {
                    const TriGeomMotion& tm = triMotion[tIdx];
                    v0 += tm.dv0 * rayTime;
                    v1 += tm.dv1 * rayTime;
                    v2 += tm.dv2 * rayTime;
                }
                if ((triFlags & kTriFlagAlphaMask) == 0u) {
                    if (IntersectTriangleWatertightPrecomputed(ray, wray, v0, v1, v2, tIdx,
                                                               nullptr)) {
                        return true;
                    }
                } else {
                    RayHit cand;
                    if (IntersectTriangleWatertightPrecomputed(ray, wray, v0, v1, v2, tIdx,
                                                               &cand) &&
                        PassesAlphaMaskTest(tIdx, cand.u, cand.v, alphaTest, alphaHash)) {
                        return true;
                    }
                }
            }

            if (internalOrderMask != 0u) {
                uint32_t b = static_cast<uint32_t>(__ffs(static_cast<int>(internalOrderMask)) - 1);
                internalOrderMask &= ~(1u << b);
                if (internalOrderMask != 0u) {
                    PushCWBVHStack(stackPtr, node.childBaseIdx,
                                   (static_cast<uint32_t>(node.imask) << 8) | internalOrderMask,
                                   0.0f, sStackBase, sStackMask, nullptr, stackStride,
                                   gOverflowBase, gOverflowMask, globalThreadIdx,
                                   globalThreadStride);
                }
                uint32_t slot = b ^ oct;
                uint32_t rank = static_cast<uint32_t>(__popc(node.imask & ((1u << slot) - 1u)));
                nodeIdx = node.childBaseIdx + rank;
                haveNode = true;
            } else {
                haveNode = false;
            }
        }
    }

    return false;
}

// Unified single-loop two-level TLAS + BLAS traversal (zero __noinline__ call ABI spills)
PBRT_D RayHit IntersectTLASShared(
    const CWBVHNode* __restrict__ tlasNodes, const GpuInstance* __restrict__ instances,
    const CWBVHNode* __restrict__ blasNodes, const TriGeom* __restrict__ triGeom, Ray ray,
    uint32_t* __restrict__ sStackBase, uint16_t* __restrict__ sStackMask, uint32_t stackStride,
    uint32_t* __restrict__ gOverflowBase = nullptr, uint16_t* __restrict__ gOverflowMask = nullptr,
    uint32_t globalThreadIdx = 0u, uint32_t globalThreadStride = 0u, AlphaTestData alphaTest = {},
    uint32_t alphaHash = 0u, uint16_t* __restrict__ sStackTMin = nullptr,
    const GpuInstanceMotion* __restrict__ instMotion = nullptr, float rayTime = 0.0f) {
    RayHit best;
    best.t = ray.tMax;
    if (tlasNodes == nullptr || instances == nullptr || blasNodes == nullptr) return best;

    auto safeInv = [](float v) { return 1.0f / (fabsf(v) > 1e-18f ? v : copysignf(1e-18f, v)); };

    Ray worldRay = ray;
    Vec3f worldInvDir(safeInv(worldRay.d.x), safeInv(worldRay.d.y), safeInv(worldRay.d.z));
    uint32_t worldOct = (worldInvDir.x < 0.0f ? 1u : 0u) | (worldInvDir.y < 0.0f ? 2u : 0u) |
                        (worldInvDir.z < 0.0f ? 4u : 0u);

    Ray activeRay = worldRay;
    Vec3f activeInvDir = worldInvDir;
    uint32_t activeOct = worldOct;
    WatertightRay wray{};

    bool inBlas = false;
    int blasBase = 0;
    int stackPtr = 0;
    uint32_t curInstIdx = 0xFFFFFFFFu;
    uint32_t pendingInstBits = 0u;
    uint32_t pendingInstBase = 0u;
    uint32_t nodeIdx = 0u;
    bool haveNode = true;

    auto enterNextInstance = [&]() {
        uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(pendingInstBits)) - 1);
        pendingInstBits &= ~(1u << bit);
        uint32_t instIdx = pendingInstBase + bit;
#if defined(__CUDA_ARCH__)
        const GpuInstance inst = LoadGpuInstanceLdg(instances, instIdx);
#else
        const GpuInstance inst = instances[instIdx];
#endif
        float worldToObjMat[12];
        if (instMotion != nullptr && rayTime > 0.0f) {
            LerpMatrix3x4(inst.worldToObj, instMotion[instIdx].worldToObjEnd, rayTime,
                          worldToObjMat);
        } else {
            for (int k = 0; k < 12; ++k)
                worldToObjMat[k] = inst.worldToObj[k];
        }
        activeRay = Ray(TransformPoint3x4(worldToObjMat, worldRay.o),
                        TransformVector3x4(worldToObjMat, worldRay.d), worldRay.tMax);
        activeInvDir =
            Vec3f(safeInv(activeRay.d.x), safeInv(activeRay.d.y), safeInv(activeRay.d.z));
        activeOct = (activeInvDir.x < 0.0f ? 1u : 0u) | (activeInvDir.y < 0.0f ? 2u : 0u) |
                    (activeInvDir.z < 0.0f ? 4u : 0u);
        wray = MakeWatertightRay(activeRay.d);
        inBlas = true;
        blasBase = stackPtr;
        curInstIdx = instIdx;
        nodeIdx = inst.blasNodeOffset;
        haveNode = true;
    };

    while (haveNode || stackPtr > (inBlas ? blasBase : 0) || pendingInstBits != 0u) {
        if (!haveNode) {
            int base = inBlas ? blasBase : 0;
            if (stackPtr > base) {
                if (!PopCWBVHStack(stackPtr, activeOct, activeRay.tMax, nodeIdx, sStackBase,
                                   sStackMask, sStackTMin, stackStride, gOverflowBase,
                                   gOverflowMask, globalThreadIdx, globalThreadStride)) {
                    continue;
                }
                haveNode = true;
            } else if (inBlas) {
                inBlas = false;
                if (pendingInstBits != 0u) {
                    enterNextInstance();
                } else {
                    activeRay = worldRay;
                    activeInvDir = worldInvDir;
                    activeOct = worldOct;
                    continue;
                }
            } else if (pendingInstBits != 0u) {
                enterNextInstance();
            } else {
                break;
            }
        }

        while (haveNode) {
            const CWBVHNode* treeNodes = inBlas ? blasNodes : tlasNodes;
#if defined(__CUDA_ARCH__)
            const CWBVHNode node = LoadCWBVHNodeLdg(treeNodes, nodeIdx);
#else
            const CWBVHNode node = treeNodes[nodeIdx];
#endif
            bool negX = (activeOct & 1u) != 0u;
            bool negY = (activeOct & 2u) != 0u;
            bool negZ = (activeOct & 4u) != 0u;

            Vec3f scale(DecodeCWBVHScale(node.e[0]), DecodeCWBVHScale(node.e[1]),
                        DecodeCWBVHScale(node.e[2]));
            Vec3f adjOrig((node.pMin[0] - activeRay.o.x) * activeInvDir.x,
                          (node.pMin[1] - activeRay.o.y) * activeInvDir.y,
                          (node.pMin[2] - activeRay.o.z) * activeInvDir.z);
            Vec3f adjScale = scale * activeInvDir;

            uint32_t internalOrderMask = 0u;
            uint32_t bestOrderBit = 0xFFFFFFFFu;
            float bestChildTMin = kInfinity;
            float secondChildTMin = kInfinity;
            uint32_t leafBits = 0u;

#pragma unroll
            for (int slot = 0; slot < 8; ++slot) {
                uint8_t m = node.meta[slot];
                if (m == 0) continue;

                float slotTMin = IntersectCWBVHSlotTMin(node, slot, adjOrig, adjScale, negX, negY,
                                                        negZ, activeRay.tMax);
                if (slotTMin == kInfinity) continue;

                if ((node.imask >> slot) & 1u) {
                    uint32_t orderBit = static_cast<uint32_t>(slot) ^ activeOct;
                    internalOrderMask |= (1u << orderBit);
                    if (slotTMin < bestChildTMin) {
                        secondChildTMin = bestChildTMin;
                        bestChildTMin = slotTMin;
                        bestOrderBit = orderBit;
                    } else if (slotTMin < secondChildTMin) {
                        secondChildTMin = slotTMin;
                    }
                } else {
                    uint32_t unary = static_cast<uint32_t>(m >> 5);
                    uint32_t off = static_cast<uint32_t>(m & 0x1Fu);
                    leafBits |= (unary << off);
                }
            }

            uint32_t leafBase = node.triBaseIdx;
            uint32_t childBase = node.childBaseIdx;
            uint8_t imask = node.imask;

            if (inBlas) {
                while (leafBits != 0u) {
                    uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(leafBits)) - 1);
                    leafBits &= ~(1u << bit);
                    uint32_t tIdx = leafBase + bit;
                    Vec3f v0;
                    Vec3f v1;
                    Vec3f v2;
                    uint32_t triFlags = kTriFlagNone;
#if defined(__CUDA_ARCH__)
                    LoadTriGeomLdg(triGeom, tIdx, v0, v1, v2, triFlags);
#else
                    v0 = triGeom[tIdx].v0;
                    v1 = triGeom[tIdx].v1;
                    v2 = triGeom[tIdx].v2;
                    triFlags = triGeom[tIdx].flags;
#endif
                    if ((triFlags & kTriFlagAlphaMask) == 0u) {
                        if (IntersectTriangleWatertightPrecomputed(activeRay, wray, v0, v1, v2,
                                                                   tIdx, &best)) {
                            best.instIdx = curInstIdx;
                            activeRay.tMax = best.t;
                            worldRay.tMax = best.t;
                        }
                    } else {
                        RayHit cand;
                        if (IntersectTriangleWatertightPrecomputed(activeRay, wray, v0, v1, v2,
                                                                   tIdx, &cand) &&
                            PassesAlphaMaskTest(tIdx, cand.u, cand.v, alphaTest, alphaHash)) {
                            best = cand;
                            best.instIdx = curInstIdx;
                            activeRay.tMax = cand.t;
                            worldRay.tMax = cand.t;
                        }
                    }
                }

                float tLimit = activeRay.tMax * (1.0f + 4.0f * Gamma(3));
                if (internalOrderMask != 0u && bestChildTMin <= tLimit) {
                    internalOrderMask &= ~(1u << bestOrderBit);
                    if (internalOrderMask != 0u && secondChildTMin <= tLimit) {
                        PushCWBVHStack(stackPtr, childBase,
                                       (static_cast<uint32_t>(imask) << 8) | internalOrderMask,
                                       secondChildTMin, sStackBase, sStackMask, sStackTMin,
                                       stackStride, gOverflowBase, gOverflowMask, globalThreadIdx,
                                       globalThreadStride);
                    }
                    uint32_t slot = bestOrderBit ^ activeOct;
                    uint32_t rank = static_cast<uint32_t>(__popc(imask & ((1u << slot) - 1u)));
                    nodeIdx = childBase + rank;
                    haveNode = true;
                } else {
                    haveNode = false;
                }
            } else {
                if (leafBits != 0u) {
                    if (internalOrderMask != 0u) {
                        PushCWBVHStack(stackPtr, childBase,
                                       (static_cast<uint32_t>(imask) << 8) | internalOrderMask,
                                       bestChildTMin, sStackBase, sStackMask, sStackTMin,
                                       stackStride, gOverflowBase, gOverflowMask, globalThreadIdx,
                                       globalThreadStride);
                    }
                    pendingInstBits = leafBits;
                    pendingInstBase = leafBase;
                    enterNextInstance();
                } else if (internalOrderMask != 0u &&
                           bestChildTMin <= worldRay.tMax * (1.0f + 4.0f * Gamma(3))) {
                    internalOrderMask &= ~(1u << bestOrderBit);
                    if (internalOrderMask != 0u &&
                        secondChildTMin <= worldRay.tMax * (1.0f + 4.0f * Gamma(3))) {
                        PushCWBVHStack(stackPtr, childBase,
                                       (static_cast<uint32_t>(imask) << 8) | internalOrderMask,
                                       secondChildTMin, sStackBase, sStackMask, sStackTMin,
                                       stackStride, gOverflowBase, gOverflowMask, globalThreadIdx,
                                       globalThreadStride);
                    }
                    uint32_t slot = bestOrderBit ^ worldOct;
                    uint32_t rank = static_cast<uint32_t>(__popc(imask & ((1u << slot) - 1u)));
                    nodeIdx = childBase + rank;
                    haveNode = true;
                } else {
                    haveNode = false;
                }
            }
        }
    }

    return best;
}

PBRT_D bool OccludedTLASShared(
    const CWBVHNode* __restrict__ tlasNodes, const GpuInstance* __restrict__ instances,
    const CWBVHNode* __restrict__ blasNodes, const TriGeom* __restrict__ triGeom, Ray ray,
    uint32_t* __restrict__ sStackBase, uint16_t* __restrict__ sStackMask, uint32_t stackStride,
    uint32_t* __restrict__ gOverflowBase = nullptr, uint16_t* __restrict__ gOverflowMask = nullptr,
    uint32_t globalThreadIdx = 0u, uint32_t globalThreadStride = 0u, AlphaTestData alphaTest = {},
    uint32_t alphaHash = 0u, const GpuInstanceMotion* __restrict__ instMotion = nullptr,
    float rayTime = 0.0f) {
    if (tlasNodes == nullptr || instances == nullptr || blasNodes == nullptr) return false;

    auto safeInv = [](float v) { return 1.0f / (fabsf(v) > 1e-18f ? v : copysignf(1e-18f, v)); };

    Ray worldRay = ray;
    Vec3f worldInvDir(safeInv(worldRay.d.x), safeInv(worldRay.d.y), safeInv(worldRay.d.z));
    uint32_t worldOct = (worldInvDir.x < 0.0f ? 1u : 0u) | (worldInvDir.y < 0.0f ? 2u : 0u) |
                        (worldInvDir.z < 0.0f ? 4u : 0u);

    Ray activeRay = worldRay;
    Vec3f activeInvDir = worldInvDir;
    uint32_t activeOct = worldOct;
    WatertightRay wray{};

    bool inBlas = false;
    int blasBase = 0;
    int stackPtr = 0;
    uint32_t pendingInstBits = 0u;
    uint32_t pendingInstBase = 0u;
    uint32_t nodeIdx = 0u;
    bool haveNode = true;

    auto enterNextInstance = [&]() {
        uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(pendingInstBits)) - 1);
        pendingInstBits &= ~(1u << bit);
        uint32_t instIdx = pendingInstBase + bit;
#if defined(__CUDA_ARCH__)
        const GpuInstance inst = LoadGpuInstanceLdg(instances, instIdx);
#else
        const GpuInstance inst = instances[instIdx];
#endif
        float worldToObjMat[12];
        if (instMotion != nullptr && rayTime > 0.0f) {
            LerpMatrix3x4(inst.worldToObj, instMotion[instIdx].worldToObjEnd, rayTime,
                          worldToObjMat);
        } else {
            for (int k = 0; k < 12; ++k)
                worldToObjMat[k] = inst.worldToObj[k];
        }
        activeRay = Ray(TransformPoint3x4(worldToObjMat, worldRay.o),
                        TransformVector3x4(worldToObjMat, worldRay.d), worldRay.tMax);
        activeInvDir =
            Vec3f(safeInv(activeRay.d.x), safeInv(activeRay.d.y), safeInv(activeRay.d.z));
        activeOct = (activeInvDir.x < 0.0f ? 1u : 0u) | (activeInvDir.y < 0.0f ? 2u : 0u) |
                    (activeInvDir.z < 0.0f ? 4u : 0u);
        wray = MakeWatertightRay(activeRay.d);
        inBlas = true;
        blasBase = stackPtr;
        nodeIdx = inst.blasNodeOffset;
        haveNode = true;
    };

    while (haveNode || stackPtr > (inBlas ? blasBase : 0) || pendingInstBits != 0u) {
        if (!haveNode) {
            int base = inBlas ? blasBase : 0;
            if (stackPtr > base) {
                if (!PopCWBVHStack(stackPtr, activeOct, activeRay.tMax, nodeIdx, sStackBase,
                                   sStackMask, nullptr, stackStride, gOverflowBase, gOverflowMask,
                                   globalThreadIdx, globalThreadStride)) {
                    continue;
                }
                haveNode = true;
            } else if (inBlas) {
                inBlas = false;
                if (pendingInstBits != 0u) {
                    enterNextInstance();
                } else {
                    activeRay = worldRay;
                    activeInvDir = worldInvDir;
                    activeOct = worldOct;
                    continue;
                }
            } else if (pendingInstBits != 0u) {
                enterNextInstance();
            } else {
                break;
            }
        }

        while (haveNode) {
            const CWBVHNode* treeNodes = inBlas ? blasNodes : tlasNodes;
#if defined(__CUDA_ARCH__)
            const CWBVHNode node = LoadCWBVHNodeLdg(treeNodes, nodeIdx);
#else
            const CWBVHNode node = treeNodes[nodeIdx];
#endif
            bool negX = (activeOct & 1u) != 0u;
            bool negY = (activeOct & 2u) != 0u;
            bool negZ = (activeOct & 4u) != 0u;

            Vec3f scale(DecodeCWBVHScale(node.e[0]), DecodeCWBVHScale(node.e[1]),
                        DecodeCWBVHScale(node.e[2]));
            Vec3f adjOrig((node.pMin[0] - activeRay.o.x) * activeInvDir.x,
                          (node.pMin[1] - activeRay.o.y) * activeInvDir.y,
                          (node.pMin[2] - activeRay.o.z) * activeInvDir.z);
            Vec3f adjScale = scale * activeInvDir;

            uint32_t internalOrderMask = 0u;
            uint32_t leafBits = 0u;

#pragma unroll
            for (int slot = 0; slot < 8; ++slot) {
                uint8_t m = node.meta[slot];
                if (m == 0) continue;

                float slotTMin = IntersectCWBVHSlotTMin(node, slot, adjOrig, adjScale, negX, negY,
                                                        negZ, activeRay.tMax);
                if (slotTMin == kInfinity) continue;

                if ((node.imask >> slot) & 1u) {
                    internalOrderMask |= (1u << (static_cast<uint32_t>(slot) ^ activeOct));
                } else {
                    uint32_t unary = static_cast<uint32_t>(m >> 5);
                    uint32_t off = static_cast<uint32_t>(m & 0x1Fu);
                    leafBits |= (unary << off);
                }
            }

            uint32_t leafBase = node.triBaseIdx;
            if (inBlas) {
                while (leafBits != 0u) {
                    uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(leafBits)) - 1);
                    leafBits &= ~(1u << bit);
                    uint32_t tIdx = leafBase + bit;
                    Vec3f v0;
                    Vec3f v1;
                    Vec3f v2;
                    uint32_t triFlags = kTriFlagNone;
#if defined(__CUDA_ARCH__)
                    LoadTriGeomLdg(triGeom, tIdx, v0, v1, v2, triFlags);
#else
                    v0 = triGeom[tIdx].v0;
                    v1 = triGeom[tIdx].v1;
                    v2 = triGeom[tIdx].v2;
                    triFlags = triGeom[tIdx].flags;
#endif
                    if ((triFlags & kTriFlagAlphaMask) == 0u) {
                        if (IntersectTriangleWatertightPrecomputed(activeRay, wray, v0, v1, v2,
                                                                   tIdx, nullptr)) {
                            return true;
                        }
                    } else {
                        RayHit cand;
                        if (IntersectTriangleWatertightPrecomputed(activeRay, wray, v0, v1, v2,
                                                                   tIdx, &cand) &&
                            PassesAlphaMaskTest(tIdx, cand.u, cand.v, alphaTest, alphaHash)) {
                            return true;
                        }
                    }
                }

                if (internalOrderMask != 0u) {
                    uint32_t b =
                        static_cast<uint32_t>(__ffs(static_cast<int>(internalOrderMask)) - 1);
                    internalOrderMask &= ~(1u << b);
                    if (internalOrderMask != 0u) {
                        PushCWBVHStack(stackPtr, node.childBaseIdx,
                                       (static_cast<uint32_t>(node.imask) << 8) | internalOrderMask,
                                       0.0f, sStackBase, sStackMask, nullptr, stackStride,
                                       gOverflowBase, gOverflowMask, globalThreadIdx,
                                       globalThreadStride);
                    }
                    uint32_t slot = b ^ activeOct;
                    uint32_t rank = static_cast<uint32_t>(__popc(node.imask & ((1u << slot) - 1u)));
                    nodeIdx = node.childBaseIdx + rank;
                    haveNode = true;
                } else {
                    haveNode = false;
                }
            } else {
                if (leafBits != 0u) {
                    if (internalOrderMask != 0u) {
                        PushCWBVHStack(stackPtr, node.childBaseIdx,
                                       (static_cast<uint32_t>(node.imask) << 8) | internalOrderMask,
                                       0.0f, sStackBase, sStackMask, nullptr, stackStride,
                                       gOverflowBase, gOverflowMask, globalThreadIdx,
                                       globalThreadStride);
                    }
                    pendingInstBits = leafBits;
                    pendingInstBase = leafBase;
                    enterNextInstance();
                } else if (internalOrderMask != 0u) {
                    uint32_t b =
                        static_cast<uint32_t>(__ffs(static_cast<int>(internalOrderMask)) - 1);
                    internalOrderMask &= ~(1u << b);
                    if (internalOrderMask != 0u) {
                        PushCWBVHStack(stackPtr, node.childBaseIdx,
                                       (static_cast<uint32_t>(node.imask) << 8) | internalOrderMask,
                                       0.0f, sStackBase, sStackMask, nullptr, stackStride,
                                       gOverflowBase, gOverflowMask, globalThreadIdx,
                                       globalThreadStride);
                    }
                    uint32_t slot = b ^ worldOct;
                    uint32_t rank = static_cast<uint32_t>(__popc(node.imask & ((1u << slot) - 1u)));
                    nodeIdx = node.childBaseIdx + rank;
                    haveNode = true;
                } else {
                    haveNode = false;
                }
            }
        }
    }

    return false;
}

// Local-stack fallback variants for arbitrary block dimensions
PBRT_D RayHit IntersectCWBVH(const CWBVHNode* __restrict__ nodes,
                             const TriGeom* __restrict__ triGeom, Ray ray) {
    RayHit best;
    if (nodes == nullptr) return best;

    auto safeInv = [](float v) { return 1.0f / (fabsf(v) > 1e-18f ? v : copysignf(1e-18f, v)); };
    Vec3f invDir(safeInv(ray.d.x), safeInv(ray.d.y), safeInv(ray.d.z));
    bool negX = (invDir.x < 0.0f);
    bool negY = (invDir.y < 0.0f);
    bool negZ = (invDir.z < 0.0f);
    uint32_t oct = (negX ? 1u : 0u) | (negY ? 2u : 0u) | (negZ ? 4u : 0u);
    WatertightRay wray = MakeWatertightRay(ray.d);

    uint2 stack[kCWBVHMaxStackDepth];
    int stackPtr = 0;
    uint32_t nodeIdx = 0;
    bool haveNode = true;

    while (haveNode || stackPtr > 0) {
        if (!haveNode) {
            uint2 top = stack[--stackPtr];
            uint32_t orderMask = top.y & 0xFFu;
            uint32_t b = static_cast<uint32_t>(__ffs(static_cast<int>(orderMask)) - 1);
            top.y &= ~(1u << b);
            if ((top.y & 0xFFu) != 0u) stack[stackPtr++] = top;
            uint32_t slot = b ^ oct;
            uint32_t parentImask = (top.y >> 8) & 0xFFu;
            uint32_t rank = static_cast<uint32_t>(__popc(parentImask & ((1u << slot) - 1u)));
            nodeIdx = top.x + rank;
            haveNode = true;
        }
        while (haveNode) {
            const CWBVHNode node = nodes[nodeIdx];
            Vec3f scale(DecodeCWBVHScale(node.e[0]), DecodeCWBVHScale(node.e[1]),
                        DecodeCWBVHScale(node.e[2]));
            Vec3f adjOrig((node.pMin[0] - ray.o.x) * invDir.x, (node.pMin[1] - ray.o.y) * invDir.y,
                          (node.pMin[2] - ray.o.z) * invDir.z);
            Vec3f adjScale = scale * invDir;

            uint32_t internalOrderMask = 0u;
            uint32_t triBits = 0u;
#pragma unroll
            for (int slot = 0; slot < 8; ++slot) {
                uint8_t m = node.meta[slot];
                if (m == 0) continue;
                if (IntersectCWBVHSlotTMin(node, slot, adjOrig, adjScale, negX, negY, negZ,
                                           ray.tMax) == kInfinity) {
                    continue;
                }
                if ((node.imask >> slot) & 1u) {
                    internalOrderMask |= (1u << (static_cast<uint32_t>(slot) ^ oct));
                } else {
                    triBits |= (static_cast<uint32_t>(m >> 5) << static_cast<uint32_t>(m & 0x1Fu));
                }
            }
            uint32_t triBase = node.triBaseIdx;
            if (internalOrderMask != 0u) {
                uint32_t b = static_cast<uint32_t>(__ffs(static_cast<int>(internalOrderMask)) - 1);
                internalOrderMask &= ~(1u << b);
                if (internalOrderMask != 0u && stackPtr < kCWBVHMaxStackDepth) {
                    stack[stackPtr++] =
                        make_uint2(node.childBaseIdx,
                                   (static_cast<uint32_t>(node.imask) << 8) | internalOrderMask);
                }
                uint32_t slot = b ^ oct;
                uint32_t rank = static_cast<uint32_t>(__popc(node.imask & ((1u << slot) - 1u)));
                nodeIdx = node.childBaseIdx + rank;
                haveNode = true;
            } else {
                haveNode = false;
            }
            while (triBits != 0u) {
                uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(triBits)) - 1);
                triBits &= ~(1u << bit);
                uint32_t tIdx = triBase + bit;
                if (IntersectTriangleWatertightPrecomputed(ray, wray, triGeom[tIdx].v0,
                                                           triGeom[tIdx].v1, triGeom[tIdx].v2, tIdx,
                                                           &best)) {
                    ray.tMax = best.t;
                }
            }
            if (!haveNode && stackPtr > 0) break;
        }
    }
    return best;
}

PBRT_D bool OccludedCWBVH(const CWBVHNode* __restrict__ nodes, const TriGeom* __restrict__ triGeom,
                          Ray ray) {
    if (nodes == nullptr) return false;

    auto safeInv = [](float v) { return 1.0f / (fabsf(v) > 1e-18f ? v : copysignf(1e-18f, v)); };
    Vec3f invDir(safeInv(ray.d.x), safeInv(ray.d.y), safeInv(ray.d.z));
    bool negX = (invDir.x < 0.0f);
    bool negY = (invDir.y < 0.0f);
    bool negZ = (invDir.z < 0.0f);
    uint32_t oct = (negX ? 1u : 0u) | (negY ? 2u : 0u) | (negZ ? 4u : 0u);
    WatertightRay wray = MakeWatertightRay(ray.d);

    uint2 stack[kCWBVHMaxStackDepth];
    int stackPtr = 0;
    uint32_t nodeIdx = 0;
    bool haveNode = true;

    while (haveNode || stackPtr > 0) {
        if (!haveNode) {
            uint2 top = stack[--stackPtr];
            uint32_t orderMask = top.y & 0xFFu;
            uint32_t b = static_cast<uint32_t>(__ffs(static_cast<int>(orderMask)) - 1);
            top.y &= ~(1u << b);
            if ((top.y & 0xFFu) != 0u) stack[stackPtr++] = top;
            uint32_t slot = b ^ oct;
            uint32_t parentImask = (top.y >> 8) & 0xFFu;
            uint32_t rank = static_cast<uint32_t>(__popc(parentImask & ((1u << slot) - 1u)));
            nodeIdx = top.x + rank;
            haveNode = true;
        }
        while (haveNode) {
            const CWBVHNode node = nodes[nodeIdx];
            Vec3f scale(DecodeCWBVHScale(node.e[0]), DecodeCWBVHScale(node.e[1]),
                        DecodeCWBVHScale(node.e[2]));
            Vec3f adjOrig((node.pMin[0] - ray.o.x) * invDir.x, (node.pMin[1] - ray.o.y) * invDir.y,
                          (node.pMin[2] - ray.o.z) * invDir.z);
            Vec3f adjScale = scale * invDir;

            uint32_t internalOrderMask = 0u;
            uint32_t triBits = 0u;
#pragma unroll
            for (int slot = 0; slot < 8; ++slot) {
                uint8_t m = node.meta[slot];
                if (m == 0) continue;
                if (IntersectCWBVHSlotTMin(node, slot, adjOrig, adjScale, negX, negY, negZ,
                                           ray.tMax) == kInfinity) {
                    continue;
                }
                if ((node.imask >> slot) & 1u) {
                    internalOrderMask |= (1u << (static_cast<uint32_t>(slot) ^ oct));
                } else {
                    triBits |= (static_cast<uint32_t>(m >> 5) << static_cast<uint32_t>(m & 0x1Fu));
                }
            }
            uint32_t triBase = node.triBaseIdx;
            while (triBits != 0u) {
                uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(triBits)) - 1);
                triBits &= ~(1u << bit);
                uint32_t tIdx = triBase + bit;
                if (IntersectTriangleWatertightPrecomputed(ray, wray, triGeom[tIdx].v0,
                                                           triGeom[tIdx].v1, triGeom[tIdx].v2, tIdx,
                                                           nullptr)) {
                    return true;
                }
            }
            if (internalOrderMask != 0u) {
                uint32_t b = static_cast<uint32_t>(__ffs(static_cast<int>(internalOrderMask)) - 1);
                internalOrderMask &= ~(1u << b);
                if (internalOrderMask != 0u && stackPtr < kCWBVHMaxStackDepth) {
                    stack[stackPtr++] =
                        make_uint2(node.childBaseIdx,
                                   (static_cast<uint32_t>(node.imask) << 8) | internalOrderMask);
                }
                uint32_t slot = b ^ oct;
                uint32_t rank = static_cast<uint32_t>(__popc(node.imask & ((1u << slot) - 1u)));
                nodeIdx = node.childBaseIdx + rank;
                haveNode = true;
            } else {
                haveNode = false;
            }
        }
    }
    return false;
}

} // namespace pbrt
