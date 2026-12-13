#pragma once

#include "accel/bvh_common.cuh"
#include "core/math.cuh"
#include "gpu/pass_resources.cuh"
#include "materials/material.cuh"
#include "scene/procedural_shader.cuh"
#include "scene/texture.hpp"

#if defined(__CUDA_ARCH__)
#include <cuda_fp16.h>
#endif

#include <cstring>
#include <type_traits>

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
    const GpuInstanceExtResources* instExtRes = nullptr;
    const GpuTextureExtResources* texExtRes = nullptr;
    const GpuProceduralResources* procRes = nullptr;
    const GpuPassResources* passRes = nullptr;
};

PBRT_D_NOINLINE float EvalAlphaTestProceduralDev(
    const TriShading* triShading, const TriGeom* triGeom, const GpuProceduralResources* procRes,
    const cudaTextureObject_t* textures, uint32_t textureCount,
    const GpuTextureExtResources* texExtRes, const GpuInstance* instances,
    const GpuMotionResources* motionRes, float rayTime, uint32_t instIdx, uint32_t tIdx,
    uint32_t matId, float b1, float b2, uint32_t threadSlot, float fallbackOpacity) {
    const TriShading& ts = triShading[tIdx];
    const Point3f v0 = triGeom[tIdx].v0;
    const Point3f v1 = triGeom[tIdx].v1;
    const Point3f v2 = triGeom[tIdx].v2;
    const Normal3f objNg = ts.geomNormal;
    float b0 = 1.0f - b1 - b2;
    Point3f pref = b0 * v0 + b1 * v1 + b2 * v2;
    Point3f worldPos = pref;
    Normal3f worldNg = objNg;
    bool hasInst = false;
    float w2o[12]{};
    if (instIdx != 0xFFFFFFFFu && instances != nullptr) {
        hasInst = true;
        uint32_t cid = instances[instIdx].instanceId;
        float o2w[12];
        if (InstanceHasMotionKeys(motionRes, cid)) {
            EvalInstanceMotionMats(motionRes, cid, rayTime, o2w, w2o);
        } else {
            for (int k = 0; k < 12; ++k) {
                o2w[k] = instances[instIdx].objToWorld[k];
                w2o[k] = instances[instIdx].worldToObj[k];
            }
        }
        worldPos = TransformPoint3x4(o2w, pref);
        worldNg = TransformNormalInvT3x4(w2o, worldNg);
    }
    Vec2f uv = b0 * ts.uv0 + b1 * ts.uv1 + b2 * ts.uv2;
    Vec2f uv1Interp = uv;
    if (procRes != nullptr && procRes->triVertexExtra != nullptr) {
        const TriVertexExtra& ve = procRes->triVertexExtra[tIdx];
        if ((ve.extraFlags & kTriExtraUv1) != 0u) {
            uv1Interp = b0 * ve.uv1_0 + b1 * ve.uv1_1 + b2 * ve.uv1_2;
        }
    }
    return EvalProceduralOpacityDev(procRes, matId, pref, worldPos, worldNg, objNg,
                                    hasInst ? w2o : nullptr, uv, uv1Interp, textures, textureCount,
                                    texExtRes, threadSlot, fallbackOpacity);
}

template <bool kProceduralOpacity = true, bool kCheckObjectVis = true, bool kShadowLink = false>
PBRT_D bool PassesAlphaMaskTest(uint32_t tIdx, float b1, float b2, const AlphaTestData& alphaTest,
                                uint32_t alphaHash = 0u, uint32_t canonicalInstId = 0xFFFFFFFFu,
                                const TriGeom* triGeom = nullptr, uint32_t instIdx = 0xFFFFFFFFu,
                                const GpuInstance* instances = nullptr,
                                const GpuMotionResources* motionRes = nullptr, float rayTime = 0.0f,
                                uint8_t rayVisMask = kVisAll,
                                uint64_t shadowLinkMask = kDefaultLinkMask) {
    if (alphaTest.triShading == nullptr || alphaTest.materials == nullptr) return true;
    const TriShading& ts = alphaTest.triShading[tIdx];
    if constexpr (kCheckObjectVis) {
        if (canonicalInstId == 0xFFFFFFFFu && alphaTest.passRes != nullptr &&
            (alphaTest.passRes->passFlags & kPassFlagHasObjectVis) != 0u) {
            uint32_t objId = (ts.objectId != 0u) ? ts.objectId : (ts.matId + 1u);
            if (!IsObjectVisible(alphaTest.passRes, objId, rayVisMask)) return false;
        }
    } else {
        (void)rayVisMask;
    }
    if constexpr (kShadowLink) {
        if (alphaTest.passRes != nullptr &&
            (alphaTest.passRes->passFlags & kPassFlagHasShadowLinks) != 0u) {
            uint32_t hitObjId = ResolveInstanceObjectId(ts, canonicalInstId, alphaTest.instExtRes);
            if (!IsObjectShadowLinked(alphaTest.passRes, hitObjId, shadowLinkMask)) {
                return false;
            }
        }
    } else {
        (void)shadowLinkMask;
    }
    uint32_t matId = ResolveInstanceMatId(ts.matId, canonicalInstId, alphaTest.instExtRes);
    const GpuMaterial& mat = alphaTest.materials[matId];
    bool isMask = (mat.flags & kMatFlagAlphaMask) != 0u;
    bool isBlend = (mat.flags & kMatFlagAlphaBlend) != 0u;
    if (!isMask && !isBlend) return true;
    float alpha = mat.opacity;
#if defined(__CUDA_ARCH__)
    if (mat.albedoTexId >= 0 && static_cast<uint32_t>(mat.albedoTexId) < alphaTest.textureCount &&
        alphaTest.textures != nullptr) {
        float b0 = 1.0f - b1 - b2;
        Vec2f uv = b0 * ts.uv0 + b1 * ts.uv1 + b2 * ts.uv2;
        int32_t texId = mat.albedoTexId;
        if (alphaTest.texExtRes != nullptr && alphaTest.texExtRes->hasUdim != 0u) {
            UdimSampleCoord uc = ResolveUdimTexIdDev(alphaTest.texExtRes, texId, uv.x, uv.y);
            texId = uc.texId;
            uv.x = uc.u;
            uv.y = uc.v;
        }
        if (texId >= 0 && static_cast<uint32_t>(texId) < alphaTest.textureCount) {
            alpha *= tex2D<float4>(alphaTest.textures[texId], uv.x, uv.y).w;
        } else {
            alpha = 0.0f;
        }
    }
    if constexpr (kProceduralOpacity) {
        if ((mat.flags & kMatFlagProcedural) != 0u && alphaTest.procRes != nullptr &&
            triGeom != nullptr) {
#if defined(PBRT_OPTIX_IR)
            uint32_t threadSlot = optixGetLaunchIndex().x;
#else
            uint32_t threadSlot = blockIdx.x * blockDim.x + threadIdx.x;
#endif
            alpha = EvalAlphaTestProceduralDev(alphaTest.triShading, triGeom, alphaTest.procRes,
                                               alphaTest.textures, alphaTest.textureCount,
                                               alphaTest.texExtRes, instances, motionRes, rayTime,
                                               instIdx, tIdx, matId, b1, b2, threadSlot, alpha);
        }
    } else {
        (void)instIdx;
        (void)instances;
        (void)motionRes;
        (void)rayTime;
    }
#else
    (void)b1;
    (void)b2;
    (void)triGeom;
    (void)instIdx;
    (void)instances;
    (void)motionRes;
    (void)rayTime;
#endif
    if (isBlend) {
        if (alpha >= 0.999f) return true;
        if (alpha <= 1e-4f) return false;
        uint32_t h = HashCombine(alphaHash, tIdx);
        float threshold = static_cast<float>(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
        return threshold < alpha;
    }
    (void)alphaHash;
    return alpha >= mat.alphaCutoff;
}

#if defined(__CUDA_ARCH__)
PBRT_D void LoadTriGeomLdg(const TriGeom* __restrict__ triGeom, uint32_t triIdx, Point3f& v0,
                           Point3f& v1, Point3f& v2, uint32_t& triFlags) {
    const float4* ptr = reinterpret_cast<const float4*>(triGeom + triIdx);
    float4 f0 = __ldg(ptr + 0);
    float4 f1 = __ldg(ptr + 1);
    float4 f2 = __ldg(ptr + 2);
    v0 = Point3f(f0.x, f0.y, f0.z);
    v1 = Point3f(f1.x, f1.y, f1.z);
    v2 = Point3f(f2.x, f2.y, f2.z);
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
PBRT_HD_NOINLINE void WatertightEdgeTieDouble(const Vec3f& p0t, const Vec3f& p1t, const Vec3f& p2t,
                                              float& e0, float& e1, float& e2) {
    using f64_t = double; // gpu-lint: allow-fp64
    f64_t p2txp1ty = static_cast<f64_t>(p2t.x) * static_cast<f64_t>(p1t.y);
    f64_t p2typ1tx = static_cast<f64_t>(p2t.y) * static_cast<f64_t>(p1t.x);
    e0 = static_cast<float>(p2typ1tx - p2txp1ty);
    f64_t p0txp2ty = static_cast<f64_t>(p0t.x) * static_cast<f64_t>(p2t.y);
    f64_t p0typ2tx = static_cast<f64_t>(p0t.y) * static_cast<f64_t>(p2t.x);
    e1 = static_cast<float>(p0typ2tx - p0txp2ty);
    f64_t p1txp0ty = static_cast<f64_t>(p1t.x) * static_cast<f64_t>(p0t.y);
    f64_t p1typ0tx = static_cast<f64_t>(p1t.y) * static_cast<f64_t>(p0t.x);
    e2 = static_cast<float>(p1typ0tx - p1txp0ty);
}

PBRT_HD bool IntersectTriangleWatertightPrecomputed(const Ray& ray, const WatertightRay& wray,
                                                    const Point3f& v0, const Point3f& v1,
                                                    const Point3f& v2, uint32_t triIdx,
                                                    RayHit* hit) {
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

    if (e0 == 0.0f || e1 == 0.0f || e2 == 0.0f) {
        WatertightEdgeTieDouble(p0t, p1t, p2t, e0, e1, e2);
    }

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
        Vec3f xAbsSum = Vec3f(Abs(b0 * v0)) + Vec3f(Abs(b1 * v1)) + Vec3f(Abs(b2 * v2));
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

#if defined(__CUDACC__)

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
                           uint32_t* __restrict__ gOverflowMaskTMin, uint32_t globalThreadIdx,
                           uint32_t globalThreadStride,
                           uint32_t* __restrict__ gOverflowCount = nullptr) {
    int maxStack =
        (gOverflowBase != nullptr && gOverflowMaskTMin != nullptr && globalThreadStride > 0u)
            ? kCWBVHMaxStackDepth
            : kCWBVHSharedStackDepth;
    if (stackPtr >= maxStack) {
#if defined(__CUDA_ARCH__)
        if (gOverflowCount != nullptr) {
            atomicAdd(gOverflowCount, 1u);
        }
#else
        (void)gOverflowCount;
#endif
        return;
    }
    if (stackPtr < kCWBVHSharedStackDepth) {
        sStackBase[stackPtr * stackStride + threadIdx.x] = base;
        sStackMask[stackPtr * stackStride + threadIdx.x] = static_cast<uint16_t>(maskWord);
        if (sStackTMin != nullptr) {
            sStackTMin[stackPtr * stackStride + threadIdx.x] = EncodeConservativeTMin(minT);
        }
    } else {
        uint32_t ov = static_cast<uint32_t>(stackPtr - kCWBVHSharedStackDepth);
        gOverflowBase[ov * globalThreadStride + globalThreadIdx] = base;
        gOverflowMaskTMin[ov * globalThreadStride + globalThreadIdx] =
            (static_cast<uint32_t>(EncodeConservativeTMin(minT)) << 16) | (maskWord & 0xFFFFu);
    }
    ++stackPtr;
}

PBRT_D bool PopCWBVHStack(int& stackPtr, uint32_t oct, float rayTMax, uint32_t& nodeIdx,
                          uint32_t* __restrict__ sStackBase, uint16_t* __restrict__ sStackMask,
                          uint16_t* __restrict__ sStackTMin, uint32_t stackStride,
                          uint32_t* __restrict__ gOverflowBase,
                          uint32_t* __restrict__ gOverflowMaskTMin, uint32_t globalThreadIdx,
                          uint32_t globalThreadStride) {
    --stackPtr;
    uint32_t base = 0u;
    uint32_t maskWord = 0u;
    uint32_t overflowPacked = 0u;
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
        overflowPacked = gOverflowMaskTMin[ov * globalThreadStride + globalThreadIdx];
        if (sStackTMin != nullptr) {
            float minT = DecodeConservativeTMin(static_cast<uint16_t>(overflowPacked >> 16));
            if (minT > rayTMax * (1.0f + 4.0f * Gamma(3))) {
                return false;
            }
        }
        base = gOverflowBase[ov * globalThreadStride + globalThreadIdx];
        maskWord = overflowPacked & 0xFFFFu;
    }
    uint32_t orderMask = maskWord & 0xFFu;
    uint32_t b = static_cast<uint32_t>(__ffs(static_cast<int>(orderMask)) - 1);
    maskWord &= ~(1u << b);
    if ((maskWord & 0xFFu) != 0u) {
        if (stackPtr < kCWBVHSharedStackDepth) {
            sStackMask[stackPtr * stackStride + threadIdx.x] = static_cast<uint16_t>(maskWord);
        } else {
            uint32_t ov = static_cast<uint32_t>(stackPtr - kCWBVHSharedStackDepth);
            gOverflowMaskTMin[ov * globalThreadStride + globalThreadIdx] =
                (overflowPacked & 0xFFFF0000u) | (maskWord & 0xFFFFu);
        }
        ++stackPtr;
    }
    uint32_t slot = b ^ oct;
    uint32_t parentImask = (maskWord >> 8) & 0xFFu;
    uint32_t rank = static_cast<uint32_t>(__popc(parentImask & ((1u << slot) - 1u)));
    nodeIdx = base + rank;
    return true;
}

PBRT_D Vec3f SafeInvRayDir(const Vec3f& d) {
    auto safeInv = [](float v) { return 1.0f / (fabsf(v) > 1e-18f ? v : copysignf(1e-18f, v)); };
    return Vec3f(safeInv(d.x), safeInv(d.y), safeInv(d.z));
}

PBRT_D uint32_t ComputeRayOctant(const Vec3f& invDir) {
    return (invDir.x < 0.0f ? 1u : 0u) | (invDir.y < 0.0f ? 2u : 0u) | (invDir.z < 0.0f ? 4u : 0u);
}

template <bool kAnyHit> struct CWBVHSlotResult {
    uint32_t internalOrderMask = 0u;
    uint32_t leafBits = 0u;
};

template <> struct CWBVHSlotResult<false> {
    uint32_t internalOrderMask = 0u;
    uint32_t leafBits = 0u;
    uint32_t bestOrderBit = 0xFFFFFFFFu;
    float bestChildTMin = kInfinity;
    float secondChildTMin = kInfinity;
};

template <bool kTwoLevel> struct CWBVHTlasState {};

template <> struct CWBVHTlasState<true> {
    Ray worldRay;
    Vec3f worldInvDir;
    uint32_t worldOct = 0u;
    int blasBase = -1;
    uint32_t curInstMeta = 0u;
    uint32_t pendingInstBits = 0u;
    uint32_t pendingInstBase = 0u;

    PBRT_D bool InBlas() const { return blasBase >= 0; }
};

struct CWBVHEmptyHit {};

template <bool kAnyHit>
PBRT_D CWBVHSlotResult<kAnyHit> IntersectCWBVHNodeSlots(const CWBVHNode& node, const Ray& ray,
                                                        const Vec3f& invDir, uint32_t oct) {
    bool negX = (oct & 1u) != 0u;
    bool negY = (oct & 2u) != 0u;
    bool negZ = (oct & 4u) != 0u;

    Vec3f scale(DecodeCWBVHScale(node.e[0]), DecodeCWBVHScale(node.e[1]),
                DecodeCWBVHScale(node.e[2]));
    Vec3f adjOrig((node.pMin[0] - ray.o.x) * invDir.x, (node.pMin[1] - ray.o.y) * invDir.y,
                  (node.pMin[2] - ray.o.z) * invDir.z);
    Vec3f adjScale = scale * invDir;

    CWBVHSlotResult<kAnyHit> res;
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        uint8_t m = node.meta[slot];
        if (m == 0) continue;

        float slotTMin =
            IntersectCWBVHSlotTMin(node, slot, adjOrig, adjScale, negX, negY, negZ, ray.tMax);
        if (slotTMin == kInfinity) continue;

        if ((node.imask >> slot) & 1u) {
            uint32_t orderBit = static_cast<uint32_t>(slot) ^ oct;
            res.internalOrderMask |= (1u << orderBit);
            if constexpr (!kAnyHit) {
                if (slotTMin < res.bestChildTMin) {
                    res.secondChildTMin = res.bestChildTMin;
                    res.bestChildTMin = slotTMin;
                    res.bestOrderBit = orderBit;
                } else if (slotTMin < res.secondChildTMin) {
                    res.secondChildTMin = slotTMin;
                }
            }
        } else {
            uint32_t unary = static_cast<uint32_t>(m >> 5);
            uint32_t off = static_cast<uint32_t>(m & 0x1Fu);
            res.leafBits |= (unary << off);
        }
    }
    return res;
}

template <bool kAnyHit>
PBRT_D bool DescendCWBVHInternalNode(
    CWBVHSlotResult<kAnyHit>& sr, uint32_t childBase, uint8_t imask, uint32_t oct, float rayTMax,
    int& stackPtr, uint32_t& nodeIdx, uint32_t* __restrict__ sStackBase,
    uint16_t* __restrict__ sStackMask, uint16_t* __restrict__ sStackTMin, uint32_t stackStride,
    uint32_t* __restrict__ gOverflowBase, uint32_t* __restrict__ gOverflowMaskTMin,
    uint32_t globalThreadIdx, uint32_t globalThreadStride, uint32_t* __restrict__ gOverflowCount) {
    if constexpr (kAnyHit) {
        (void)rayTMax;
        (void)sStackTMin;
        if (sr.internalOrderMask == 0u) return false;
        uint32_t b = static_cast<uint32_t>(__ffs(static_cast<int>(sr.internalOrderMask)) - 1);
        sr.internalOrderMask &= ~(1u << b);
        if (sr.internalOrderMask != 0u) {
            PushCWBVHStack(stackPtr, childBase,
                           (static_cast<uint32_t>(imask) << 8) | sr.internalOrderMask, 0.0f,
                           sStackBase, sStackMask, nullptr, stackStride, gOverflowBase,
                           gOverflowMaskTMin, globalThreadIdx, globalThreadStride, gOverflowCount);
        }
        uint32_t slot = b ^ oct;
        uint32_t rank = static_cast<uint32_t>(__popc(imask & ((1u << slot) - 1u)));
        nodeIdx = childBase + rank;
        return true;
    } else {
        float tLimit = rayTMax * (1.0f + 4.0f * Gamma(3));
        if (sr.internalOrderMask == 0u || sr.bestChildTMin > tLimit) return false;
        sr.internalOrderMask &= ~(1u << sr.bestOrderBit);
        if (sr.internalOrderMask != 0u && sr.secondChildTMin <= tLimit) {
            PushCWBVHStack(
                stackPtr, childBase, (static_cast<uint32_t>(imask) << 8) | sr.internalOrderMask,
                sr.secondChildTMin, sStackBase, sStackMask, sStackTMin, stackStride, gOverflowBase,
                gOverflowMaskTMin, globalThreadIdx, globalThreadStride, gOverflowCount);
        }
        uint32_t slot = sr.bestOrderBit ^ oct;
        uint32_t rank = static_cast<uint32_t>(__popc(imask & ((1u << slot) - 1u)));
        nodeIdx = childBase + rank;
        return true;
    }
}

template <bool kTwoLevel>
PBRT_D void LoadTriVertsWithMotion(const TriGeom* __restrict__ triGeom,
                                   const TriGeomMotion* __restrict__ triMotion,
                                   const GpuMotionResources* __restrict__ motionRes, uint32_t tIdx,
                                   float rayTime, Point3f& v0, Point3f& v1, Point3f& v2,
                                   uint32_t& triFlags) {
#if defined(__CUDA_ARCH__)
    LoadTriGeomLdg(triGeom, tIdx, v0, v1, v2, triFlags);
#else
    v0 = triGeom[tIdx].v0;
    v1 = triGeom[tIdx].v1;
    v2 = triGeom[tIdx].v2;
    triFlags = triGeom[tIdx].flags;
#endif
    bool hasMotion = false;
    if constexpr (kTwoLevel) {
        hasMotion = (motionRes != nullptr && motionRes->hasBlasTriMotion != 0u);
    } else {
        hasMotion = (motionRes != nullptr && motionRes->GetTriMotionMode() != TriMotionMode::kNone);
    }
    if (hasMotion) {
        TriVerts mv = EvalMotionTriVerts(triGeom, triMotion, motionRes, tIdx, rayTime);
        v0 = mv.v0;
        v1 = mv.v1;
        v2 = mv.v2;
    }
}

template <bool kTwoLevel, bool kAnyHit, bool kFilterObjId = false, bool kProceduralOpacity = false,
          bool kShadowLink = false>
PBRT_D std::conditional_t<kAnyHit, bool, RayHit> TraverseCWBVHCore(
    const CWBVHNode* __restrict__ tlasNodes, const GpuInstance* __restrict__ instances,
    const CWBVHNode* __restrict__ blasNodes, const TriGeom* __restrict__ triGeom, Ray ray,
    uint32_t* __restrict__ sStackBase, uint16_t* __restrict__ sStackMask, uint32_t stackStride,
    uint32_t* __restrict__ gOverflowBase, uint32_t* __restrict__ gOverflowMaskTMin,
    uint32_t globalThreadIdx, uint32_t globalThreadStride, AlphaTestData alphaTest,
    uint32_t alphaHash, uint16_t* __restrict__ sStackTMin,
    const TriGeomMotion* __restrict__ triMotion, const GpuMotionResources* __restrict__ motionRes,
    float rayTime, uint32_t* __restrict__ gOverflowCount, uint32_t filterObjId, uint32_t rayVisMask,
    uint64_t shadowLinkMask = kDefaultLinkMask) {
    std::conditional_t<kAnyHit, CWBVHEmptyHit, RayHit> best{};
    if constexpr (!kAnyHit) {
        best.t = ray.tMax;
    }

    if constexpr (kTwoLevel) {
        if (tlasNodes == nullptr || instances == nullptr || blasNodes == nullptr) {
            if constexpr (kAnyHit) {
                return false;
            } else {
                return best;
            }
        }
    } else {
        (void)tlasNodes;
        (void)instances;
        if (blasNodes == nullptr) {
            if constexpr (kAnyHit) {
                return false;
            } else {
                return best;
            }
        }
    }

    Ray activeRay = ray;
    Vec3f activeInvDir = SafeInvRayDir(activeRay.d);
    uint32_t activeOct = ComputeRayOctant(activeInvDir);
    WatertightRay wray{};
    CWBVHTlasState<kTwoLevel> tlas{};
    if constexpr (kTwoLevel) {
        tlas.worldRay = activeRay;
        tlas.worldInvDir = activeInvDir;
        tlas.worldOct = activeOct;
    } else {
        wray = MakeWatertightRay(activeRay.d);
    }

    int stackPtr = 0;
    uint32_t nodeIdx = SelectTemporalRoot(motionRes, rayTime);
    bool haveNode = true;

    auto enterNextInstance = [&]() {
        if constexpr (kTwoLevel) {
            uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(tlas.pendingInstBits)) - 1);
            tlas.pendingInstBits &= ~(1u << bit);
            uint32_t instIdx = tlas.pendingInstBase + bit;
#if defined(__CUDA_ARCH__)
            const GpuInstance inst = LoadGpuInstanceLdg(instances, instIdx);
#else
            const GpuInstance inst = instances[instIdx];
#endif
            if (InstanceHasMotionKeys(motionRes, inst.instanceId)) {
                TransformedRayPair tr = TransformRayToMotionInstanceObj(
                    motionRes, inst.instanceId, rayTime, tlas.worldRay.o, tlas.worldRay.d);
                activeRay = Ray(tr.o, tr.d, tlas.worldRay.tMax);
            } else {
                activeRay =
                    Ray(TransformPoint3x4(inst.worldToObj, tlas.worldRay.o),
                        TransformVector3x4(inst.worldToObj, tlas.worldRay.d), tlas.worldRay.tMax);
            }
            activeInvDir = SafeInvRayDir(activeRay.d);
            activeOct = ComputeRayOctant(activeInvDir);
            wray = MakeWatertightRay(activeRay.d);
            tlas.blasBase = stackPtr;
            uint32_t forceAlphaBit =
                ((inst.flags & kInstFlagForceAlphaTest) != 0u) ? 0x80000000u : 0u;
            uint32_t staticMeshBit = ((inst.flags & kInstFlagStaticMesh) != 0u) ? 0x40000000u : 0u;
            if constexpr (kAnyHit && !kProceduralOpacity) {
                tlas.curInstMeta = (inst.instanceId & 0x3FFFFFFFu) | forceAlphaBit | staticMeshBit;
            } else {
                tlas.curInstMeta = (instIdx & 0x3FFFFFFFu) | forceAlphaBit | staticMeshBit;
            }
            nodeIdx = inst.blasNodeOffset;
            haveNode = true;
        }
    };

    auto hasRemainingWork = [&]() -> bool {
        if constexpr (kTwoLevel) {
            return haveNode || stackPtr > (tlas.InBlas() ? tlas.blasBase : 0) ||
                   tlas.pendingInstBits != 0u;
        } else {
            return haveNode || stackPtr > 0;
        }
    };

    while (hasRemainingWork()) {
        if (!haveNode) {
            if constexpr (kTwoLevel) {
                int base = tlas.InBlas() ? tlas.blasBase : 0;
                if (stackPtr > base) {
                    if (!PopCWBVHStack(stackPtr, activeOct, activeRay.tMax, nodeIdx, sStackBase,
                                       sStackMask, kAnyHit ? nullptr : sStackTMin, stackStride,
                                       gOverflowBase, gOverflowMaskTMin, globalThreadIdx,
                                       globalThreadStride)) {
                        continue;
                    }
                    haveNode = true;
                } else if (tlas.InBlas()) {
                    tlas.blasBase = -1;
                    if (tlas.pendingInstBits != 0u) {
                        enterNextInstance();
                    } else {
                        activeRay = tlas.worldRay;
                        activeInvDir = tlas.worldInvDir;
                        activeOct = tlas.worldOct;
                        continue;
                    }
                } else if (tlas.pendingInstBits != 0u) {
                    enterNextInstance();
                } else {
                    break;
                }
            } else {
                if (!PopCWBVHStack(stackPtr, activeOct, activeRay.tMax, nodeIdx, sStackBase,
                                   sStackMask, kAnyHit ? nullptr : sStackTMin, stackStride,
                                   gOverflowBase, gOverflowMaskTMin, globalThreadIdx,
                                   globalThreadStride)) {
                    continue;
                }
                haveNode = true;
            }
        }

        while (haveNode) {
            const CWBVHNode* treeNodes = blasNodes;
            if constexpr (kTwoLevel) {
                treeNodes = tlas.InBlas() ? blasNodes : tlasNodes;
            }
#if defined(__CUDA_ARCH__)
            const CWBVHNode node = LoadCWBVHNodeLdg(treeNodes, nodeIdx);
#else
            const CWBVHNode node = treeNodes[nodeIdx];
#endif
            CWBVHSlotResult<kAnyHit> sr =
                IntersectCWBVHNodeSlots<kAnyHit>(node, activeRay, activeInvDir, activeOct);
            uint32_t leafBase = node.triBaseIdx;
            uint32_t childBase = node.childBaseIdx;
            uint8_t imask = node.imask;

            bool isTlasLevel = false;
            if constexpr (kTwoLevel) {
                isTlasLevel = !tlas.InBlas();
            }

            if (!isTlasLevel) {
                while (sr.leafBits != 0u) {
                    uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(sr.leafBits)) - 1);
                    sr.leafBits &= ~(1u << bit);
                    uint32_t tIdx = leafBase + bit;
                    if constexpr (!kAnyHit && kFilterObjId) {
                        bool checkTriObj = true;
                        if constexpr (kTwoLevel) {
                            checkTriObj = (tlas.curInstMeta & 0x40000000u) != 0u;
                        }
                        if (checkTriObj) {
                            const TriShading& ts = alphaTest.triShading[tIdx];
                            uint32_t hitObjId = (ts.objectId != 0u) ? ts.objectId : (ts.matId + 1u);
                            if (hitObjId != filterObjId) continue;
                        }
                    }
                    Point3f v0;
                    Point3f v1;
                    Point3f v2;
                    uint32_t triFlags = kTriFlagNone;
                    LoadTriVertsWithMotion<kTwoLevel>(triGeom, triMotion, motionRes, tIdx, rayTime,
                                                      v0, v1, v2, triFlags);
                    bool forceAlpha = false;
                    if constexpr (kTwoLevel) {
                        forceAlpha = (tlas.curInstMeta & 0x80000000u) != 0u;
                    }
                    if (((triFlags & kTriFlagAlphaMask) == 0u) && !forceAlpha) {
                        if constexpr (kAnyHit) {
                            if (IntersectTriangleWatertightPrecomputed(activeRay, wray, v0, v1, v2,
                                                                       tIdx, nullptr)) {
                                return true;
                            }
                        } else {
                            if (IntersectTriangleWatertightPrecomputed(activeRay, wray, v0, v1, v2,
                                                                       tIdx, &best)) {
                                if constexpr (kTwoLevel) {
                                    best.instIdx = tlas.curInstMeta & 0x3FFFFFFFu;
                                    tlas.worldRay.tMax = best.t;
                                }
                                activeRay.tMax = best.t;
                            }
                        }
                    } else {
                        RayHit cand;
                        if (IntersectTriangleWatertightPrecomputed(activeRay, wray, v0, v1, v2,
                                                                   tIdx, &cand)) {
                            uint32_t canonicalInstId = 0xFFFFFFFFu;
                            uint32_t hitInstIdx = 0xFFFFFFFFu;
                            if constexpr (kTwoLevel) {
                                uint32_t rawMeta = tlas.curInstMeta & 0x3FFFFFFFu;
                                if ((tlas.curInstMeta & 0x40000000u) == 0u) {
                                    if constexpr (kAnyHit && !kProceduralOpacity) {
                                        canonicalInstId = rawMeta;
                                    } else {
                                        hitInstIdx = rawMeta;
                                        canonicalInstId = instances[rawMeta].instanceId;
                                    }
                                }
                            }
                            if (PassesAlphaMaskTest<kProceduralOpacity, true, kShadowLink>(
                                    tIdx, cand.u, cand.v, alphaTest, alphaHash, canonicalInstId,
                                    triGeom, hitInstIdx, instances, motionRes, rayTime,
                                    static_cast<uint8_t>(rayVisMask), shadowLinkMask)) {
                                if constexpr (kAnyHit) {
                                    return true;
                                } else {
                                    best = cand;
                                    if constexpr (kTwoLevel) {
                                        best.instIdx = tlas.curInstMeta & 0x3FFFFFFFu;
                                        tlas.worldRay.tMax = cand.t;
                                    }
                                    activeRay.tMax = cand.t;
                                }
                            }
                        }
                    }
                }

                haveNode = DescendCWBVHInternalNode<kAnyHit>(
                    sr, childBase, imask, activeOct, activeRay.tMax, stackPtr, nodeIdx, sStackBase,
                    sStackMask, sStackTMin, stackStride, gOverflowBase, gOverflowMaskTMin,
                    globalThreadIdx, globalThreadStride, gOverflowCount);
            } else {
                if constexpr (kTwoLevel) {
                    if (sr.leafBits != 0u) {
                        uint32_t filteredBits = 0u;
                        uint32_t tmpBits = sr.leafBits;
                        while (tmpBits != 0u) {
                            uint32_t b =
                                static_cast<uint32_t>(__ffs(static_cast<int>(tmpBits)) - 1);
                            tmpBits &= ~(1u << b);
                            const GpuInstance& leafInst = instances[leafBase + b];
                            if ((GetInstanceVisMask(leafInst.flags) & rayVisMask) == 0u) {
                                continue;
                            }
                            if constexpr (kShadowLink) {
                                if ((leafInst.flags & kInstFlagStaticMesh) == 0u &&
                                    alphaTest.passRes != nullptr &&
                                    (alphaTest.passRes->passFlags & kPassFlagHasShadowLinks) !=
                                        0u) {
                                    uint32_t cid = leafInst.instanceId;
                                    uint32_t instObjId =
                                        (alphaTest.instExtRes != nullptr &&
                                         alphaTest.instExtRes->objectIdOverrides != nullptr &&
                                         cid < alphaTest.instExtRes->count &&
                                         alphaTest.instExtRes->objectIdOverrides[cid] !=
                                             0xFFFFFFFFu)
                                            ? alphaTest.instExtRes->objectIdOverrides[cid]
                                            : (cid + 1u);
                                    if (!IsObjectShadowLinked(alphaTest.passRes, instObjId,
                                                              shadowLinkMask)) {
                                        continue;
                                    }
                                }
                            }
                            if constexpr (!kAnyHit && kFilterObjId) {
                                if ((leafInst.flags & kInstFlagStaticMesh) == 0u) {
                                    uint32_t cid = leafInst.instanceId;
                                    uint32_t instObjId =
                                        (alphaTest.instExtRes != nullptr &&
                                         alphaTest.instExtRes->objectIdOverrides != nullptr &&
                                         cid < alphaTest.instExtRes->count &&
                                         alphaTest.instExtRes->objectIdOverrides[cid] !=
                                             0xFFFFFFFFu)
                                            ? alphaTest.instExtRes->objectIdOverrides[cid]
                                            : (cid + 1u);
                                    if (instObjId != filterObjId) continue;
                                }
                            }
                            filteredBits |= (1u << b);
                        }
                        sr.leafBits = filteredBits;
                    }
                    if (sr.leafBits != 0u) {
                        if (sr.internalOrderMask != 0u) {
                            float pushTMin = 0.0f;
                            if constexpr (!kAnyHit) {
                                pushTMin = sr.bestChildTMin;
                            }
                            PushCWBVHStack(
                                stackPtr, childBase,
                                (static_cast<uint32_t>(imask) << 8) | sr.internalOrderMask,
                                pushTMin, sStackBase, sStackMask, kAnyHit ? nullptr : sStackTMin,
                                stackStride, gOverflowBase, gOverflowMaskTMin, globalThreadIdx,
                                globalThreadStride, gOverflowCount);
                        }
                        tlas.pendingInstBits = sr.leafBits;
                        tlas.pendingInstBase = leafBase;
                        enterNextInstance();
                    } else {
                        haveNode = DescendCWBVHInternalNode<kAnyHit>(
                            sr, childBase, imask, tlas.worldOct, tlas.worldRay.tMax, stackPtr,
                            nodeIdx, sStackBase, sStackMask, sStackTMin, stackStride, gOverflowBase,
                            gOverflowMaskTMin, globalThreadIdx, globalThreadStride, gOverflowCount);
                    }
                }
            }
        }
    }

    if constexpr (kAnyHit) {
        (void)filterObjId;
        return false;
    } else {
        if constexpr (!kFilterObjId) {
            (void)filterObjId;
        }
        return best;
    }
}

template <bool kFilterObjId = false, bool kProceduralOpacity = false, bool kShadowLink = false>
PBRT_D RayHit IntersectCWBVHShared(
    const CWBVHNode* __restrict__ nodes, const TriGeom* __restrict__ triGeom, Ray ray,
    uint32_t* __restrict__ sStackBase, uint16_t* __restrict__ sStackMask, uint32_t stackStride,
    uint32_t* __restrict__ gOverflowBase = nullptr,
    uint32_t* __restrict__ gOverflowMaskTMin = nullptr, uint32_t globalThreadIdx = 0u,
    uint32_t globalThreadStride = 0u, AlphaTestData alphaTest = {}, uint32_t alphaHash = 0u,
    uint16_t* __restrict__ sStackTMin = nullptr,
    const TriGeomMotion* __restrict__ triMotion = nullptr, float rayTime = 0.0f,
    uint32_t* __restrict__ gOverflowCount = nullptr, uint32_t filterObjId = 0u,
    const GpuMotionResources* __restrict__ motionRes = nullptr, uint32_t rayVisMask = kVisAll,
    uint64_t shadowLinkMask = kDefaultLinkMask) {
    return TraverseCWBVHCore<false, false, kFilterObjId, kProceduralOpacity, kShadowLink>(
        nullptr, nullptr, nodes, triGeom, ray, sStackBase, sStackMask, stackStride, gOverflowBase,
        gOverflowMaskTMin, globalThreadIdx, globalThreadStride, alphaTest, alphaHash, sStackTMin,
        triMotion, motionRes, rayTime, gOverflowCount, filterObjId, rayVisMask, shadowLinkMask);
}

template <bool kProceduralOpacity = false, bool kShadowLink = false>
PBRT_D bool
OccludedCWBVHShared(const CWBVHNode* __restrict__ nodes, const TriGeom* __restrict__ triGeom,
                    Ray ray, uint32_t* __restrict__ sStackBase, uint16_t* __restrict__ sStackMask,
                    uint32_t stackStride, uint32_t* __restrict__ gOverflowBase = nullptr,
                    uint32_t* __restrict__ gOverflowMaskTMin = nullptr,
                    uint32_t globalThreadIdx = 0u, uint32_t globalThreadStride = 0u,
                    AlphaTestData alphaTest = {}, uint32_t alphaHash = 0u,
                    const TriGeomMotion* __restrict__ triMotion = nullptr, float rayTime = 0.0f,
                    uint32_t* __restrict__ gOverflowCount = nullptr,
                    const GpuMotionResources* __restrict__ motionRes = nullptr,
                    uint32_t rayVisMask = kVisShadow, uint64_t shadowLinkMask = kDefaultLinkMask) {
    return TraverseCWBVHCore<false, true, false, kProceduralOpacity, kShadowLink>(
        nullptr, nullptr, nodes, triGeom, ray, sStackBase, sStackMask, stackStride, gOverflowBase,
        gOverflowMaskTMin, globalThreadIdx, globalThreadStride, alphaTest, alphaHash, nullptr,
        triMotion, motionRes, rayTime, gOverflowCount, 0u, rayVisMask, shadowLinkMask);
}

template <bool kFilterObjId = false, bool kProceduralOpacity = false, bool kShadowLink = false>
PBRT_D RayHit IntersectTLASShared(
    const CWBVHNode* __restrict__ tlasNodes, const GpuInstance* __restrict__ instances,
    const CWBVHNode* __restrict__ blasNodes, const TriGeom* __restrict__ triGeom, Ray ray,
    uint32_t* __restrict__ sStackBase, uint16_t* __restrict__ sStackMask, uint32_t stackStride,
    uint32_t* __restrict__ gOverflowBase = nullptr,
    uint32_t* __restrict__ gOverflowMaskTMin = nullptr, uint32_t globalThreadIdx = 0u,
    uint32_t globalThreadStride = 0u, AlphaTestData alphaTest = {}, uint32_t alphaHash = 0u,
    uint16_t* __restrict__ sStackTMin = nullptr,
    const TriGeomMotion* __restrict__ triMotion = nullptr,
    const GpuMotionResources* __restrict__ motionRes = nullptr, float rayTime = 0.0f,
    uint32_t* __restrict__ gOverflowCount = nullptr, uint32_t filterObjId = 0u,
    uint32_t rayVisMask = kVisAll, uint64_t shadowLinkMask = kDefaultLinkMask) {
    return TraverseCWBVHCore<true, false, kFilterObjId, kProceduralOpacity, kShadowLink>(
        tlasNodes, instances, blasNodes, triGeom, ray, sStackBase, sStackMask, stackStride,
        gOverflowBase, gOverflowMaskTMin, globalThreadIdx, globalThreadStride, alphaTest, alphaHash,
        sStackTMin, triMotion, motionRes, rayTime, gOverflowCount, filterObjId, rayVisMask,
        shadowLinkMask);
}

template <bool kProceduralOpacity = false, bool kShadowLink = false>
PBRT_D bool OccludedTLASShared(
    const CWBVHNode* __restrict__ tlasNodes, const GpuInstance* __restrict__ instances,
    const CWBVHNode* __restrict__ blasNodes, const TriGeom* __restrict__ triGeom, Ray ray,
    uint32_t* __restrict__ sStackBase, uint16_t* __restrict__ sStackMask, uint32_t stackStride,
    uint32_t* __restrict__ gOverflowBase = nullptr,
    uint32_t* __restrict__ gOverflowMaskTMin = nullptr, uint32_t globalThreadIdx = 0u,
    uint32_t globalThreadStride = 0u, AlphaTestData alphaTest = {}, uint32_t alphaHash = 0u,
    const TriGeomMotion* __restrict__ triMotion = nullptr,
    const GpuMotionResources* __restrict__ motionRes = nullptr, float rayTime = 0.0f,
    uint32_t* __restrict__ gOverflowCount = nullptr, uint32_t rayVisMask = kVisAll,
    uint64_t shadowLinkMask = kDefaultLinkMask) {
    return TraverseCWBVHCore<true, true, false, kProceduralOpacity, kShadowLink>(
        tlasNodes, instances, blasNodes, triGeom, ray, sStackBase, sStackMask, stackStride,
        gOverflowBase, gOverflowMaskTMin, globalThreadIdx, globalThreadStride, alphaTest, alphaHash,
        nullptr, triMotion, motionRes, rayTime, gOverflowCount, 0u, rayVisMask, shadowLinkMask);
}

#endif // defined(__CUDACC__)

} // namespace pbrt
