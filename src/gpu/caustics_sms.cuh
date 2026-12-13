#pragma once

#include "accel/bvh_common.cuh"
#include "accel/cwbvh_traversal.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "lights/light_eval.cuh"
#include "materials/bsdf_eval.cuh"
#include "materials/material.cuh"
#include "materials/medium_stack.cuh"
#include "sampling/sampler.cuh"
#include "scene/scene.hpp"
#include "spectral/spectral_bsdf.cuh"

#include <cstdint>

namespace pbrt {

// SoA queue for pending two-segment SMS caustic visibility verification
struct SmsCausticBuffer {
    DeviceBuffer<float> radR, radG, radB, radW;
    DeviceBuffer<float> heroLambda;
    DeviceBuffer<float> rayTime;
    DeviceBuffer<uint32_t> pixelIdx;
    DeviceBuffer<uint32_t> seg1Slot;
    DeviceBuffer<uint32_t> seg2Slot;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0u;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        radR.Resize(cap);
        radG.Resize(cap);
        radB.Resize(cap);
        radW.Resize(cap);
        heroLambda.Resize(cap);
        rayTime.Resize(cap);
        pixelIdx.Resize(cap);
        seg1Slot.Resize(cap);
        seg2Slot.Resize(cap);
        count.Resize(1);
    }

    struct View {
        float* radR;
        float* radG;
        float* radB;
        float* radW;
        float* heroLambda;
        float* rayTime;
        uint32_t* pixelIdx;
        uint32_t* seg1Slot;
        uint32_t* seg2Slot;
        uint32_t* count;
        uint32_t capacity;
    };

    View GetView() {
        return {radR.Data(),       radG.Data(),    radB.Data(),     radW.Data(),
                heroLambda.Data(), rayTime.Data(), pixelIdx.Data(), seg1Slot.Data(),
                seg2Slot.Data(),   count.Data(),   capacity};
    }
};

struct SmsCausticResult {
    float4 ld4{0.0f, 0.0f, 0.0f, 0.0f};
    Ray seg1;
    Ray seg2;
    float pad0 = 0.0f;
    float pad1 = 0.0f;
};

PBRT_HD Vec3f ComputeManifoldHalfVecRaw(const Point3f& xDiff, const Point3f& xLight,
                                        bool isDirectional, const Vec3f& lightDir,
                                        const Point3f& xSpec, const Normal3f& nSpec, float etaGlass,
                                        bool isMirror, float* outEtaI = nullptr,
                                        float* outEtaO = nullptr) {
    Vec3f wo = Normalize(xDiff - xSpec);
    Vec3f wi = isDirectional ? lightDir : Normalize(xLight - xSpec);
    float etaI = 1.0f;
    float etaO = 1.0f;
    Vec3f h;
    if (isMirror) {
        h = wi + wo;
    } else {
        float gEta = fmaxf(1.01f, etaGlass);
        etaI = (Dot(nSpec, wi) > 0.0f) ? 1.0f : gEta;
        etaO = (Dot(nSpec, wo) > 0.0f) ? 1.0f : gEta;
        h = etaI * wi + etaO * wo;
    }
    if (outEtaI != nullptr) *outEtaI = etaI;
    if (outEtaO != nullptr) *outEtaO = etaO;
    return h;
}

PBRT_HD bool EvalManifoldHalfVector(const Point3f& xDiff, const Point3f& xLight, bool isDirectional,
                                    const Vec3f& lightDir, const Point3f& xSpec,
                                    const Normal3f& nSpec, float etaGlass, bool isMirror,
                                    Vec3f* outHUnit, float* outHNorm, float* outEtaI,
                                    float* outEtaO) {
    Vec3f h = ComputeManifoldHalfVecRaw(xDiff, xLight, isDirectional, lightDir, xSpec, nSpec,
                                        etaGlass, isMirror, outEtaI, outEtaO);
    if (!isMirror && Dot(nSpec, h) < 0.0f) h = -h;
    float len2 = LengthSquared(h);
    if (len2 < 1e-12f) return false;
    float len = sqrtf(len2);
    *outHUnit = h / len;
    if (outHNorm != nullptr) *outHNorm = len;
    return true;
}

// Tangent-plane component of unnormalized generalized half-vector H (C^inf smooth during Newton)
PBRT_HD Vec3f EvalManifoldRawResidual(const Point3f& xDiff, const Point3f& xLight,
                                      bool isDirectional, const Vec3f& lightDir,
                                      const Point3f& xSpec, const Normal3f& nSpec, float etaGlass,
                                      bool isMirror) {
    Vec3f h = ComputeManifoldHalfVecRaw(xDiff, xLight, isDirectional, lightDir, xSpec, nSpec,
                                        etaGlass, isMirror);
    return h - Dot(nSpec, h) * Vec3f(nSpec);
}

// Half-vector residual in tangent plane (Zeltner et al. 2020)
PBRT_HD Vec2f EvalManifoldConstraint(const Point3f& xDiff, const Point3f& xLight,
                                     const Point3f& xSpec, const Normal3f& nSpec, float etaGlass,
                                     bool isMirror) {
    Vec3f hUnit(0.0f);
    if (!EvalManifoldHalfVector(xDiff, xLight, false, Vec3f(0.0f, 1.0f, 0.0f), xSpec, nSpec,
                                etaGlass, isMirror, &hUnit, nullptr, nullptr, nullptr)) {
        return Vec2f(10.0f, 10.0f);
    }
    Frame f = Frame::FromZ(nSpec);
    Vec3f hLoc = f.ToLocal(hUnit);
    return Vec2f(hLoc.x, hLoc.y);
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    bool
    SolveSpecularManifoldTriangle(const TriGeom& tg, const TriShading& ts,
                                  const GpuMaterial& specMat, const Point3f& xDiff,
                                  const Point3f& xLight, Point3f* outSpecPos, Normal3f* outSpecNorm,
                                  float* outDetST, bool isDirectional = false,
                                  const Vec3f& lightDir = Vec3f(0.0f, 1.0f, 0.0f),
                                  bool forceReflection = false) {
    bool isMirror =
        forceReflection || (static_cast<MaterialType>(specMat.type) == MaterialType::kMirror);
    float u = 1.0f / 3.0f;
    float v = 1.0f / 3.0f;

    constexpr int kMaxIters = 10;
    constexpr float kEps = 1e-3f;
    bool converged = false;
    Vec2f lastC(10.0f);

    for (int it = 0; it < kMaxIters; ++it) {
        float w = 1.0f - u - v;
        Point3f p = w * tg.v0 + u * tg.v1 + v * tg.v2;
        Normal3f n = Normalize(w * ts.n0 + u * ts.n1 + v * ts.n2);
        Vec3f r0 = EvalManifoldRawResidual(xDiff, xLight, isDirectional, lightDir, p, n,
                                           specMat.eta, isMirror);
        Frame f0 = Frame::FromZ(n);
        Vec2f c(Dot(f0.x, r0), Dot(f0.y, r0));
        lastC = c;
        if (fabsf(c.x) < 5e-4f && fabsf(c.y) < 5e-4f) {
            converged = true;
            break;
        }

        float wU = 1.0f - (u + kEps) - v;
        Point3f pU = wU * tg.v0 + (u + kEps) * tg.v1 + v * tg.v2;
        Normal3f nU = Normalize(wU * ts.n0 + (u + kEps) * ts.n1 + v * ts.n2);
        Vec3f rU = EvalManifoldRawResidual(xDiff, xLight, isDirectional, lightDir, pU, nU,
                                           specMat.eta, isMirror);
        Vec2f cU(Dot(f0.x, rU), Dot(f0.y, rU));

        float wV = 1.0f - u - (v + kEps);
        Point3f pV = wV * tg.v0 + u * tg.v1 + (v + kEps) * tg.v2;
        Normal3f nV = Normalize(wV * ts.n0 + u * ts.n1 + (v + kEps) * ts.n2);
        Vec3f rV = EvalManifoldRawResidual(xDiff, xLight, isDirectional, lightDir, pV, nV,
                                           specMat.eta, isMirror);
        Vec2f cV(Dot(f0.x, rV), Dot(f0.y, rV));

        float j00 = (cU.x - c.x) * (1.0f / kEps);
        float j10 = (cU.y - c.y) * (1.0f / kEps);
        float j01 = (cV.x - c.x) * (1.0f / kEps);
        float j11 = (cV.y - c.y) * (1.0f / kEps);
        float det = j00 * j11 - j01 * j10;
        if (fabsf(det) < 1e-10f) break;

        float du = (-j11 * c.x + j01 * c.y) / det;
        float dv = (j10 * c.x - j00 * c.y) / det;
        float stepMag = sqrtf(du * du + dv * dv);
        float damp = (stepMag > 0.35f) ? (0.35f / stepMag) : 1.0f;
        u += du * damp;
        v += dv * damp;
        if (u < -0.5f || u > 1.5f || v < -0.5f || v > 1.5f) break;
    }

    if (!converged && (fabsf(lastC.x) >= 2e-3f || fabsf(lastC.y) >= 2e-3f)) {
        return false;
    }
    if (u < 0.0f || v < 0.0f || (u + v) > 1.0f) return false;

    float w = 1.0f - u - v;
    Point3f p = w * tg.v0 + u * tg.v1 + v * tg.v2;
    Normal3f n = Normalize(w * ts.n0 + u * ts.n1 + v * ts.n2);

    Vec3f wo = Normalize(xDiff - p);
    Vec3f wi = isDirectional ? lightDir : Normalize(xLight - p);
    float cosSide = Dot(n, wo) * Dot(n, wi);
    if (isMirror) {
        if (cosSide <= 1e-6f) return false;
    } else {
        if (cosSide >= -1e-6f) return false;
    }

    Vec3f hUnit(0.0f);
    if (!EvalManifoldHalfVector(xDiff, xLight, isDirectional, lightDir, p, n, specMat.eta, isMirror,
                                &hUnit, nullptr, nullptr, nullptr)) {
        return false;
    }
    Frame f0 = Frame::FromZ(n);
    Vec2f c(Dot(f0.x, hUnit), Dot(f0.y, hUnit));
    if (fabsf(c.x) >= 2e-3f || fabsf(c.y) >= 2e-3f) return false;

    float wU = 1.0f - (u + kEps) - v;
    Point3f pU = wU * tg.v0 + (u + kEps) * tg.v1 + v * tg.v2;
    Normal3f nU = Normalize(wU * ts.n0 + (u + kEps) * ts.n1 + v * ts.n2);
    Vec3f hU(0.0f);
    if (!EvalManifoldHalfVector(xDiff, xLight, isDirectional, lightDir, pU, nU, specMat.eta,
                                isMirror, &hU, nullptr, nullptr, nullptr)) {
        return false;
    }
    Vec3f dU = hU - Vec3f(nU);

    float wV = 1.0f - u - (v + kEps);
    Point3f pV = wV * tg.v0 + u * tg.v1 + (v + kEps) * tg.v2;
    Normal3f nV = Normalize(wV * ts.n0 + u * ts.n1 + (v + kEps) * ts.n2);
    Vec3f hV(0.0f);
    if (!EvalManifoldHalfVector(xDiff, xLight, isDirectional, lightDir, pV, nV, specMat.eta,
                                isMirror, &hV, nullptr, nullptr, nullptr)) {
        return false;
    }
    Vec3f dV = hV - Vec3f(nV);

    float j00 = (Dot(f0.x, dU) - c.x) * (1.0f / kEps);
    float j10 = (Dot(f0.y, dU) - c.y) * (1.0f / kEps);
    float j01 = (Dot(f0.x, dV) - c.x) * (1.0f / kEps);
    float j11 = (Dot(f0.y, dV) - c.y) * (1.0f / kEps);
    float detUV = fabsf(j00 * j11 - j01 * j10);
    float twoArea = Length(Cross(tg.v1 - tg.v0, tg.v2 - tg.v0));
    if (twoArea <= 1e-10f || detUV <= 1e-7f * twoArea) return false;

    *outSpecPos = p;
    *outSpecNorm = n;
    *outDetST = detUV / twoArea;
    return true;
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    bool
    SolveSpecularManifoldSphere(const GpuSpherePrim& sp, const GpuMaterial& specMat,
                                const Point3f& xDiff, const Point3f& xLight, Point3f* outSpecPos,
                                Normal3f* outSpecNorm, float* outDetST, bool isDirectional = false,
                                const Vec3f& lightDir = Vec3f(0.0f, 1.0f, 0.0f),
                                bool forceReflection = false) {
    float r = fmaxf(1e-5f, sp.radius);
    bool isMirror =
        forceReflection || (static_cast<MaterialType>(specMat.type) == MaterialType::kMirror);

    Vec3f toDiff = xDiff - sp.center;
    if (LengthSquared(toDiff) < 1e-12f) return false;
    Vec3f dirDiff = Normalize(toDiff);
    Vec3f dirLight = isDirectional ? lightDir : (xLight - sp.center);
    if (!isDirectional) {
        if (LengthSquared(dirLight) < 1e-12f) return false;
        dirLight = Normalize(dirLight);
    }

    int maxSeeds = isMirror ? 1 : 2;
    constexpr int kMaxIters = 10;
    constexpr float kEps = 1e-3f;

    for (int seedIdx = 0; seedIdx < maxSeeds; ++seedIdx) {
        Normal3f n(0.0f, 1.0f, 0.0f);
        if (isMirror) {
            Vec3f sum = dirDiff + dirLight;
            n = Normal3f((LengthSquared(sum) > 1e-10f) ? Normalize(sum) : dirDiff);
        } else {
            n = Normal3f((seedIdx == 0) ? dirDiff : dirLight);
        }

        bool converged = false;
        Vec2f lastC(10.0f);

        for (int it = 0; it < kMaxIters; ++it) {
            Point3f p = sp.center + r * Vec3f(n);
            Vec3f r0 = EvalManifoldRawResidual(xDiff, xLight, isDirectional, lightDir, p, n,
                                               specMat.eta, isMirror);
            Frame f = Frame::FromZ(n);
            Vec2f c(Dot(f.x, r0), Dot(f.y, r0));
            lastC = c;
            if (fabsf(c.x) < 5e-4f && fabsf(c.y) < 5e-4f) {
                converged = true;
                break;
            }

            Normal3f nU = Normalize(n + Normal3f(kEps * f.x));
            Point3f pU = sp.center + r * Vec3f(nU);
            Vec3f rU = EvalManifoldRawResidual(xDiff, xLight, isDirectional, lightDir, pU, nU,
                                               specMat.eta, isMirror);

            Normal3f nV = Normalize(n + Normal3f(kEps * f.y));
            Point3f pV = sp.center + r * Vec3f(nV);
            Vec3f rV = EvalManifoldRawResidual(xDiff, xLight, isDirectional, lightDir, pV, nV,
                                               specMat.eta, isMirror);

            float ds = r * kEps;
            float j00 = (Dot(f.x, rU) - c.x) / ds;
            float j10 = (Dot(f.y, rU) - c.y) / ds;
            float j01 = (Dot(f.x, rV) - c.x) / ds;
            float j11 = (Dot(f.y, rV) - c.y) / ds;
            float det = j00 * j11 - j01 * j10;
            if (fabsf(det) < 1e-10f) break;

            float duM = (-j11 * c.x + j01 * c.y) / det;
            float dvM = (j10 * c.x - j00 * c.y) / det;
            float stepAng = sqrtf(duM * duM + dvM * dvM) / r;
            float damp = (stepAng > 0.35f) ? (0.35f / stepAng) : 1.0f;
            float angU = (duM / r) * damp;
            float angV = (dvM / r) * damp;
            n = Normalize(n + Normal3f(angU * f.x + angV * f.y));
        }

        if (!converged && (fabsf(lastC.x) >= 2e-3f || fabsf(lastC.y) >= 2e-3f)) continue;

        Point3f p = sp.center + r * Vec3f(n);
        Vec3f wo = Normalize(xDiff - p);
        Vec3f wi = isDirectional ? lightDir : Normalize(xLight - p);
        float cosSide = Dot(n, wo) * Dot(n, wi);
        if (isMirror ? (cosSide <= 1e-6f) : (cosSide >= -1e-6f)) continue;

        Vec3f hUnit(0.0f);
        if (!EvalManifoldHalfVector(xDiff, xLight, isDirectional, lightDir, p, n, specMat.eta,
                                    isMirror, &hUnit, nullptr, nullptr, nullptr)) {
            continue;
        }
        Frame f = Frame::FromZ(n);
        Vec2f c(Dot(f.x, hUnit), Dot(f.y, hUnit));
        if (fabsf(c.x) >= 2e-3f || fabsf(c.y) >= 2e-3f) continue;

        Normal3f nU = Normalize(n + Normal3f(kEps * f.x));
        Point3f pU = sp.center + r * Vec3f(nU);
        Vec3f hU(0.0f);
        if (!EvalManifoldHalfVector(xDiff, xLight, isDirectional, lightDir, pU, nU, specMat.eta,
                                    isMirror, &hU, nullptr, nullptr, nullptr)) {
            continue;
        }
        Vec3f dU = hU - Vec3f(nU);

        Normal3f nV = Normalize(n + Normal3f(kEps * f.y));
        Point3f pV = sp.center + r * Vec3f(nV);
        Vec3f hV(0.0f);
        if (!EvalManifoldHalfVector(xDiff, xLight, isDirectional, lightDir, pV, nV, specMat.eta,
                                    isMirror, &hV, nullptr, nullptr, nullptr)) {
            continue;
        }
        Vec3f dV = hV - Vec3f(nV);

        float ds = r * kEps;
        float j00 = (Dot(f.x, dU) - c.x) / ds;
        float j10 = (Dot(f.y, dU) - c.y) / ds;
        float j01 = (Dot(f.x, dV) - c.x) / ds;
        float j11 = (Dot(f.y, dV) - c.y) / ds;
        float detST = fabsf(j00 * j11 - j01 * j10);
        if (detST <= 1e-7f) continue;

        *outSpecPos = p;
        *outSpecNorm = n;
        *outDetST = detST;
        return true;
    }
    return false;
}

template <BsdfCategoryMode kCategoryMode>
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    bool
    TrySolveSmsCaustic(const DeviceSceneView& scene, const Point3f& pDiff, float errDistDiff,
                       const Normal3f& ngDiff, const Normal3f& nsDiff, const GpuMaterial& matDiff,
                       uint32_t matIdDiff, const Vec3f& woDiff, uint32_t sampleIdx, uint32_t seed,
                       float rayTime, float heroLambda, uint64_t packedMedIds,
                       SmsCausticResult* outRes) {
    outRes->ld4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (scene.specularPrims == nullptr || scene.specularPrimCount == 0u) return false;
    bool hasBvh =
        (scene.lightNodeCount > 0u && scene.lightNodes != nullptr && scene.probLightBvh > 0.0f);
    bool hasDir = (scene.directionalCount > 0u && scene.directionalIndices != nullptr &&
                   scene.directionalCdf != nullptr && scene.directionalPmf != nullptr &&
                   scene.probDirectional > 0.0f);
    if (!hasBvh && !hasDir) return false;

    // 1. Area-importance sample a smooth specular primitive via CDF binary search
    float uSpec = SobolSample1D(sampleIdx, 19u, HashCombine(seed, 0xD15EA5E5u));
    uint32_t lo = 0u;
    uint32_t hi = scene.specularPrimCount - 1u;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1u);
        if (scene.specularPrims[mid].areaCdf < uSpec) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    const GpuSpecularPrim sp = scene.specularPrims[lo];
    if (sp.pmf <= 1e-9f) return false;
    float specInvPdf = 1.0f / sp.pmf;

    bool isSpherePrim = (sp.primIdx & kSpecPrimSphereFlag) != 0u;
    uint32_t rawPrimIdx = sp.primIdx & kSpecPrimIdxMask;

    TriGeom tg{};
    TriShading ts{};
    GpuSpherePrim sph{};
    uint32_t specMatId = 0u;
    Point3f pSpecApprox(0.0f, 0.0f, 0.0f);

    if (isSpherePrim) {
        sph = scene.spherePrims[rawPrimIdx];
        specMatId = sph.matId;
        pSpecApprox = sph.center;
    } else {
        tg = scene.triGeom[rawPrimIdx];
        ts = scene.triShading[rawPrimIdx];
        specMatId = ts.matId;
        if (TriMotionHasVertexDeform(scene.motionRes)) {
            MotionTriGeomNormals mgn =
                EvalMotionTriGeomNormals(scene.triGeom, scene.triShading, scene.triMotion,
                                         scene.motionRes, rawPrimIdx, rayTime);
            tg.v0 = mgn.verts.v0;
            tg.v1 = mgn.verts.v1;
            tg.v2 = mgn.verts.v2;
            ts.n0 = mgn.normals.n0;
            ts.n1 = mgn.normals.n1;
            ts.n2 = mgn.normals.n2;
        }
        if (sp.instIdx != 0xFFFFFFFFu && scene.instances != nullptr) {
            const GpuInstance inst = scene.instances[sp.instIdx];
            specMatId = ResolveInstanceMatId(ts.matId, inst.instanceId, scene.instExtRes);
            float o2w[12];
            float w2o[12];
            if (InstanceHasMotionKeys(scene.motionRes, inst.instanceId)) {
                EvalInstanceMotionMats(scene.motionRes, inst.instanceId, rayTime, o2w, w2o);
            } else {
                for (int k = 0; k < 12; ++k) {
                    o2w[k] = inst.objToWorld[k];
                    w2o[k] = inst.worldToObj[k];
                }
            }
            tg.v0 = TransformPoint3x4(o2w, tg.v0);
            tg.v1 = TransformPoint3x4(o2w, tg.v1);
            tg.v2 = TransformPoint3x4(o2w, tg.v2);
            ts.n0 = TransformNormalInvT3x4(w2o, ts.n0);
            ts.n1 = TransformNormalInvT3x4(w2o, ts.n1);
            ts.n2 = TransformNormalInvT3x4(w2o, ts.n2);
        }
        pSpecApprox = (tg.v0 + tg.v1 + tg.v2) * (1.0f / 3.0f);
    }

    GpuMaterial specMat = scene.materials[specMatId];
    auto specType = static_cast<MaterialType>(specMat.type);
    bool isGlass = (specType == MaterialType::kGlass);
    bool forceReflection = !isGlass;
    float branchWeight = 1.0f;
    if (isGlass) {
        float uMode = SobolSample1D(sampleIdx, 22u, HashCombine(seed, 0x9E3779B9u));
        forceReflection = (uMode < 0.5f);
        branchWeight = 2.0f;
    }

    // 2. Sample Light BVH (area + finite punctual/analytic) or power-weighted directional light
    float pSum = (hasBvh ? scene.probLightBvh : 0.0f) + (hasDir ? scene.probDirectional : 0.0f);
    if (pSum <= 0.0f) return false;
    float pSelBvh = hasBvh ? (scene.probLightBvh / pSum) : 0.0f;
    float pSelDir = hasDir ? (scene.probDirectional / pSum) : 0.0f;
    bool useDir = false;
    if (hasBvh && hasDir) {
        float uCat = SobolSample1D(sampleIdx, 23u, HashCombine(seed, 0xA24BAED4u));
        useDir = (uCat >= pSelBvh);
    } else {
        useDir = hasDir;
    }

    Point3f xLight(0.0f, 0.0f, 0.0f);
    Vec3f lightRad(0.0f);
    Vec3f lightTexScale(1.0f);
    int32_t lightSpdId = -1;
    bool isDirectional = false;
    Vec3f dirToLight(0.0f, 1.0f, 0.0f);
    float lightInvPdf = 1.0f;
    uint32_t chosenLightIdx = 0u;
    bool chosenIsPunctual = false;
    PunctualLightType chosenPunctType = PunctualLightType::kPoint;
    Normal3f analyticNormal(0.0f, 1.0f, 0.0f);
    float analyticArea = 0.0f;
    bool analyticDoubleSided = false;

    if (useDir) {
        float uP = SobolSample1D(sampleIdx, 20u, seed);
        uint32_t loDir = SampleDirectionalIndex(scene.directionalCdf, scene.directionalCount, uP);
        uint32_t pIdx = scene.directionalIndices[loDir];
        float dirPmf = scene.directionalPmf[loDir];
        if (pIdx >= scene.punctualLightCount || scene.punctualLights == nullptr) return false;
        chosenIsPunctual = true;
        chosenLightIdx = pIdx;
        const GpuPunctualLight& pl = scene.punctualLights[pIdx];
        chosenPunctType = static_cast<PunctualLightType>(pl.type);
        isDirectional = true;
        dirToLight = -Normalize(pl.direction);
        lightRad = pl.colorIntensity;
        lightSpdId = pl.spdId;
        lightInvPdf = 1.0f / fmaxf(1e-10f, pSelDir * dirPmf);
    } else {
        Vec2f uL = SobolSample2D(sampleIdx, 11u, seed);
        float uPick = SobolSample1D(sampleIdx, 21u, seed);
        LightSampleResult ls = SampleLightBVH(
            scene.lightNodes, scene.lights, scene.punctualLights, scene.lightAliasEntries,
            scene.lightAliasDescs, scene.textures, scene.textureCount, scene.lightNodeCount,
            pSpecApprox, 0.0f, Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f), false, uPick,
            uL);
        if (ls.pmf <= 1e-6f) return false;
        if (ls.isPunctual) {
            if (ls.lightIdx >= scene.punctualLightCount || scene.punctualLights == nullptr) {
                return false;
            }
            chosenIsPunctual = true;
            chosenLightIdx = ls.lightIdx;
            const GpuPunctualLight& pl = scene.punctualLights[ls.lightIdx];
            chosenPunctType = static_cast<PunctualLightType>(pl.type);
            lightRad = pl.colorIntensity;
            lightSpdId = pl.spdId;
            lightInvPdf = 1.0f / fmaxf(1e-10f, pSelBvh * ls.pmf);
            analyticDoubleSided = ((pl.flags & kPunctualFlagDoubleSided) != 0u);
            if (chosenPunctType == PunctualLightType::kPoint ||
                chosenPunctType == PunctualLightType::kSpot) {
                xLight = pl.position;
            } else if (chosenPunctType == PunctualLightType::kSphere) {
                if (pl.radius <= 1e-5f) return false;
                Vec3f sphDir = Normalize(SampleUniformSphere(uL));
                analyticNormal = Normal3f(sphDir);
                xLight = pl.position + pl.radius * sphDir;
                analyticArea = 4.0f * kPi * pl.radius * pl.radius;
                analyticDoubleSided = false;
            } else if (chosenPunctType == PunctualLightType::kDisk) {
                if (pl.radius <= 1e-5f) return false;
                analyticNormal = (LengthSquared(pl.direction) > 1e-12f)
                                     ? Normal3f(Normalize(pl.direction))
                                     : Normal3f(0.0f, 1.0f, 0.0f);
                Frame df = Frame::FromZ(analyticNormal);
                Vec2f d = SampleConcentricDisk(uL) * pl.radius;
                xLight = pl.position + d.x * df.x + d.y * df.y;
                analyticArea = kPi * pl.radius * pl.radius;
            } else if (chosenPunctType == PunctualLightType::kQuad) {
                Vec3f cProd = Cross(pl.edgeU, pl.edgeV);
                analyticArea = Length(cProd);
                if (analyticArea <= 1e-8f) return false;
                analyticNormal = QuadLightNormal(pl);
                xLight = pl.position + uL.x * pl.edgeU + uL.y * pl.edgeV;
            } else {
                return false;
            }
        } else {
            if (!ls.valid) return false;
            chosenLightIdx = ls.lightIdx;
            xLight = ls.lightPoint;
            lightRad = ls.radiance;
            if (ls.emissiveTexId >= 0 &&
                static_cast<uint32_t>(ls.emissiveTexId) < scene.textureCount) {
#if defined(__CUDA_ARCH__)
                int32_t emId = ls.emissiveTexId;
                float emU = ls.uv.x;
                float emV = ls.uv.y;
                if (scene.texExtRes != nullptr && scene.texExtRes->hasUdim != 0u) {
                    UdimSampleCoord uc = ResolveUdimTexIdDev(scene.texExtRes, emId, emU, emV);
                    emId = uc.texId;
                    emU = uc.u;
                    emV = uc.v;
                }
                if (emId >= 0 && static_cast<uint32_t>(emId) < scene.textureCount) {
                    float4 emTex = tex2DLod<float4>(scene.textures[emId], emU, emV, 0.0f);
                    lightTexScale = Vec3f(emTex.x, emTex.y, emTex.z);
                } else {
                    lightTexScale = Vec3f(0.0f);
                }
                if (scene.lights[ls.lightIdx].spdId < 0) lightRad *= lightTexScale;
#endif
            }
            lightSpdId = scene.lights[ls.lightIdx].spdId;
            lightInvPdf = 1.0f / fmaxf(1e-10f, pSelBvh * ls.pmf * ls.texPdf);
        }
    }

    // 3. Spectral dispersion IOR update on specular primitive
    bool isSpecDispersive = false;
    if (heroLambda != 0.0f) {
        float lam0 = fabsf(heroLambda);
        isSpecDispersive = IsMaterialDispersive(specMat, scene.materialSpectral,
                                                scene.materialSpectralCount, specMatId);
        specMat.eta = EvalDielectricEtaAtLambda(
            specMat, scene.spectralCurves, scene.spectralCurveCount, scene.spdSamples,
            scene.materialSpectral, scene.materialSpectralCount, specMatId, lam0);
    }

    // 4. Solve manifold constraint on triangle or analytic sphere
    Point3f xSpec(0.0f, 0.0f, 0.0f);
    Normal3f nSpec(0.0f, 1.0f, 0.0f);
    float detST = 1.0f;
    bool solved =
        isSpherePrim
            ? SolveSpecularManifoldSphere(sph, specMat, pDiff, xLight, &xSpec, &nSpec, &detST,
                                          isDirectional, dirToLight, forceReflection)
            : SolveSpecularManifoldTriangle(tg, ts, specMat, pDiff, xLight, &xSpec, &nSpec, &detST,
                                            isDirectional, dirToLight, forceReflection);
    if (!solved || detST <= 1e-8f) return false;

    Vec3f toSpec = xSpec - pDiff;
    float dSpec = Length(toSpec);
    if (dSpec < 1e-4f) return false;
    Vec3f wiDiff = toSpec / dSpec;
    Vec3f woSpec = -wiDiff;

    float cosDiff = fmaxf(0.0f, Dot(nsDiff, wiDiff));
    if (cosDiff <= 1e-4f) return false;

    Vec3f wiLight = dirToLight;
    float dLight = 1.0f;
    if (!isDirectional) {
        Vec3f toLight = xLight - xSpec;
        dLight = Length(toLight);
        if (dLight < 1e-4f) return false;
        wiLight = toLight / dLight;
    }

    // Apply punctual spotlight / range / IES profile attenuation or area/analytic cosLight factor
    float areaCosWeight = 1.0f;
    if (chosenIsPunctual) {
        const GpuPunctualLight& pl = scene.punctualLights[chosenLightIdx];
        if (chosenPunctType == PunctualLightType::kSphere ||
            chosenPunctType == PunctualLightType::kDisk ||
            chosenPunctType == PunctualLightType::kQuad) {
            float dotLight = Dot(analyticNormal, -wiLight);
            float cosLight = analyticDoubleSided ? fabsf(dotLight) : dotLight;
            if (cosLight <= 1e-5f) return false;
            areaCosWeight = analyticArea * cosLight;
            if ((chosenPunctType == PunctualLightType::kSphere ||
                 chosenPunctType == PunctualLightType::kDisk) &&
                pl.ProfileTexId() >= 0) {
                Vec3f prof =
                    EvalPhotometricProfile(pl, -wiLight, scene.textures, scene.textureCount);
                lightRad *= prof;
                lightTexScale *= prof;
            } else if (chosenPunctType == PunctualLightType::kQuad && pl.ProfileTexId() >= 0) {
                Vec3f prof = EvalQuadProfileTex(pl, xLight, scene.textures, scene.textureCount);
                lightRad *= prof;
                lightTexScale *= prof;
            }
        } else {
            float falloff = (isDirectional ? 1.0f : EvalPunctualRangeFalloff(dLight, pl.range)) *
                            EvalSpotConeFalloff(pl, -wiLight);
            lightRad *= falloff;
            lightTexScale *= falloff;
            if (chosenPunctType == PunctualLightType::kPoint ||
                chosenPunctType == PunctualLightType::kSpot) {
                Vec3f prof =
                    EvalPhotometricProfile(pl, -wiLight, scene.textures, scene.textureCount);
                lightRad *= prof;
                lightTexScale *= prof;
            }
        }
    } else {
        const GpuAreaLight& light = scene.lights[chosenLightIdx];
        float dotLight = Dot(light.normal, -wiLight);
        float cosLight = light.IsDoubleSided() ? fabsf(dotLight) : dotLight;
        if (cosLight <= 1e-5f) return false;
        areaCosWeight = light.area * cosLight;
    }

    // 5. Generalized SMS path-space Jacobian geometry term G_SMS
    Vec3f hUnit(0.0f);
    float hNorm = 0.0f;
    float etaI = 1.0f;
    float etaO = 1.0f;
    if (!EvalManifoldHalfVector(pDiff, xLight, isDirectional, dirToLight, xSpec, nSpec, specMat.eta,
                                forceReflection, &hUnit, &hNorm, &etaI, &etaO)) {
        return false;
    }
    if (hNorm <= 1e-6f) return false;

    float cosSpecO = fabsf(Dot(nSpec, woSpec));
    float cosSpecI = fabsf(Dot(nSpec, wiLight));
    float denomLight = isDirectional ? 1.0f : (dLight * dLight);
    float gSms = (cosSpecO / fmaxf(1e-6f, dSpec * dSpec)) *
                 ((etaO * etaO * cosSpecI) / fmaxf(1e-8f, denomLight * hNorm * hNorm)) /
                 fmaxf(1e-7f, detST);
    if (!isfinite(gSms) || gSms <= 0.0f) return false;
    float maxG = isDirectional ? 1e3f : (1e3f / fmaxf(1e-4f, (dSpec + dLight) * (dSpec + dLight)));
    gSms = fminf(gSms, maxG);

    float specThru = 1.0f;
    if (isGlass) {
        float F = FresnelDielectric(cosSpecI, etaI, etaO);
        specThru = forceReflection ? F : (1.0f - F);
    }
    if (specThru <= 1e-6f) return false;

    float scalarScale =
        cosDiff * specThru * branchWeight * gSms * specInvPdf * lightInvPdf * areaCosWeight;
    if (!isfinite(scalarScale) || scalarScale <= 0.0f) return false;

    // 6. Build BOTH visibility segments (pDiff -> xSpec and xSpec -> xLight)
    Vec3f pErrSpec = Gamma(7) * Max(Vec3f(Abs(xSpec)), Vec3f(1.0f));
    Point3f orig1 = OffsetRayOriginDist(pDiff, errDistDiff, ngDiff, wiDiff);
    Point3f target1 = OffsetRayOrigin(xSpec, pErrSpec, nSpec, -wiDiff);
    Vec3f seg1Vec = target1 - orig1;
    float seg1Dist = Length(seg1Vec);
    if (seg1Dist < 1e-4f) return false;

    Point3f orig2 = OffsetRayOrigin(xSpec, pErrSpec, nSpec, wiLight);
    float seg2Dist = kInfinity;
    if (!isDirectional) {
        float rawD2 = Length(xLight - orig2);
        if (rawD2 < 1e-4f) return false;
        seg2Dist = rawD2 * 0.999f;
    }

    // 7. Receiver BSDF evaluation (no duplicate matDiff.albedo) + spectral 4-lambda support
    Frame fDiff = Frame::FromZ(nsDiff);
    Vec3f woLocal = fDiff.ToLocal(woDiff);
    Vec3f wiLocal = fDiff.ToLocal(wiDiff);
    Vec3f specColor = forceReflection ? specMat.specular : specMat.albedo;

    if (heroLambda != 0.0f) {
        float dummyPdf = 0.0f;
        float4 f4 = EvalMaterialBsdfSpectral4<kCategoryMode>(
            scene, matDiff, matIdDiff, woLocal, wiLocal, heroLambda, 0u, 1.0f, matDiff.eta,
            packedMedIds, true, &dummyPdf);
        GpuMaterialSpectral sMs = LookupMaterialSpectral(scene, specMatId);
        int32_t sSpdId = forceReflection ? -1 : sMs.albedoSpdId;
        float4 specCol4 = EvalRgbOrSpd4(scene, specColor, sSpdId, heroLambda);
        float4 light4 = EvalRgbOrSpd4(scene, lightRad, lightSpdId, heroLambda);
        if (lightSpdId >= 0) {
            light4 = Mul4(light4, EvalRgbOrSpd4(scene, lightTexScale, -1, heroLambda));
        }
        float4 contrib4 = Scale4(Mul4(Mul4(f4, specCol4), light4), scalarScale);
        if (isSpecDispersive && isGlass && !forceReflection) {
            contrib4 = TerminateSecondary4(contrib4);
        }
        if (!IsFinite4(contrib4) || MeanActive4(contrib4, heroLambda) <= 1e-6f) return false;
        outRes->seg1 = Ray(orig1, seg1Vec / seg1Dist, seg1Dist);
        outRes->seg2 = Ray(orig2, wiLight, seg2Dist);
        outRes->ld4 = contrib4;
        return true;
    }

    float dummyPdf = 0.0f;
    Vec3f fVal = (kCategoryMode == BsdfCategoryMode::kMatte)
                     ? EvalMatteBSDF(matDiff, woLocal, wiLocal, &dummyPdf)
                     : EvalGlossyBSDF(matDiff, woLocal, wiLocal, &dummyPdf);
    Vec3f contrib = fVal * specColor * lightRad * scalarScale;
    if (!IsFinite(contrib) || Luminance(contrib) <= 1e-6f) return false;

    outRes->seg1 = Ray(orig1, seg1Vec / seg1Dist, seg1Dist);
    outRes->seg2 = Ray(orig2, wiLight, seg2Dist);
    outRes->ld4 = make_float4(contrib.x, contrib.y, contrib.z, 0.0f);
    return true;
}

} // namespace pbrt
