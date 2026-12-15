#pragma once

#include "accel/bvh_common.cuh"
#include "accel/cwbvh_traversal.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "lights/light_eval.cuh"
#include "materials/bsdf_eval.cuh"
#include "materials/closure.cuh"
#include "materials/material.cuh"
#include "materials/medium_stack.cuh"
#include "sampling/sampler.cuh"
#include "scene/device_scene_view.cuh"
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
        ResizeBuffers(cap, radR, radG, radB, radW, heroLambda, rayTime, pixelIdx, seg1Slot,
                      seg2Slot);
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

PBRT_HD float EvalManifoldDet2x2(const Vec2f& c, const Vec2f& cU, const Vec2f& cV, float invStep) {
    return ((cU.x - c.x) * (cV.y - c.y) - (cV.x - c.x) * (cU.y - c.y)) * (invStep * invStep);
}

PBRT_HD bool SolveManifoldNewtonStep2x2(const Vec2f& c, const Vec2f& cU, const Vec2f& cV,
                                        float invStep, float* duOut, float* dvOut) {
    float j00 = (cU.x - c.x) * invStep;
    float j10 = (cU.y - c.y) * invStep;
    float j01 = (cV.x - c.x) * invStep;
    float j11 = (cV.y - c.y) * invStep;
    float det = j00 * j11 - j01 * j10;
    if (fabsf(det) < 1e-10f) return false;
    *duOut = (-j11 * c.x + j01 * c.y) / det;
    *dvOut = (j10 * c.x - j00 * c.y) / det;
    return true;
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

        float du = 0.0f;
        float dv = 0.0f;
        if (!SolveManifoldNewtonStep2x2(c, cU, cV, 1.0f / kEps, &du, &dv)) break;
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

    float detUV = fabsf(EvalManifoldDet2x2(c, Vec2f(Dot(f0.x, dU), Dot(f0.y, dU)),
                                           Vec2f(Dot(f0.x, dV), Dot(f0.y, dV)), 1.0f / kEps));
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

            float duM = 0.0f;
            float dvM = 0.0f;
            if (!SolveManifoldNewtonStep2x2(c, Vec2f(Dot(f.x, rU), Dot(f.y, rU)),
                                            Vec2f(Dot(f.x, rV), Dot(f.y, rV)), 1.0f / (r * kEps),
                                            &duM, &dvM)) {
                break;
            }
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

        float detST =
            fabsf(EvalManifoldDet2x2(c, Vec2f(Dot(f.x, dU), Dot(f.y, dU)),
                                     Vec2f(Dot(f.x, dV), Dot(f.y, dV)), 1.0f / (r * kEps)));
        if (detST <= 1e-7f) continue;

        *outSpecPos = p;
        *outSpecNorm = n;
        *outDetST = detST;
        return true;
    }
    return false;
}

struct SmsSolvedGeometry {
    Ray seg1;
    Ray seg2;
    Vec3f wiDiff;
    Vec3f lightRad;
    Vec3f lightTexScale;
    Vec3f specColor;
    float scalarScale = 0.0f;
    int32_t lightSpdId = -1;
    uint32_t specMatId = 0u;
    bool isSpecDispersive = false;
    bool isGlass = false;
    bool forceReflection = false;
};

struct SmsLightEndpoint {
    Point3f xLight{0.0f, 0.0f, 0.0f};
    Vec3f lightRad{0.0f};
    Vec3f lightTexScale{1.0f};
    Vec3f dirToLight{0.0f, 1.0f, 0.0f};
    Normal3f analyticNormal{0.0f, 1.0f, 0.0f};
    float lightInvPdf = 1.0f;
    float analyticArea = 0.0f;
    int32_t lightSpdId = -1;
    uint32_t chosenLightIdx = 0u;
    PunctualLightType chosenPunctType = PunctualLightType::kPoint;
    bool isDirectional = false;
    bool chosenIsPunctual = false;
    bool analyticDoubleSided = false;
};

PBRT_HD bool SampleSmsLightEndpoint(const DeviceSceneView& scene, const Point3f& pSpecApprox,
                                    bool hasBvh, bool hasDir, uint32_t sampleIdx, uint32_t seed,
                                    SmsLightEndpoint* __restrict__ ep) {
    float pSum = (hasBvh ? scene.probLightBvh : 0.0f) + (hasDir ? scene.probDirectional : 0.0f);
    if (pSum <= 0.0f) return false;
    float pSelBvh = hasBvh ? (scene.probLightBvh / pSum) : 0.0f;
    float pSelDir = hasDir ? (scene.probDirectional / pSum) : 0.0f;
    bool useDir = hasDir;
    if (hasBvh && hasDir) {
        float uCat =
            SobolSample1D(sampleIdx, QmcSmsDims::kLightCategory, HashCombine(seed, 0xA24BAED4u));
        useDir = (uCat >= pSelBvh);
    }

    if (useDir) {
        float uP = SobolSample1D(sampleIdx, QmcSmsDims::kDirLightPick, seed);
        uint32_t loDir = SampleDirectionalIndex(scene.directionalCdf, scene.directionalCount, uP);
        uint32_t pIdx = scene.directionalIndices[loDir];
        float dirPmf = scene.directionalPmf[loDir];
        if (pIdx >= scene.punctualLightCount || scene.punctualLights == nullptr) return false;
        const GpuPunctualLight& pl = scene.punctualLights[pIdx];
        ep->chosenIsPunctual = true;
        ep->chosenLightIdx = pIdx;
        ep->chosenPunctType = static_cast<PunctualLightType>(pl.type);
        ep->isDirectional = true;
        ep->dirToLight = -Normalize(pl.direction);
        ep->lightRad = pl.colorIntensity;
        ep->lightSpdId = pl.spdId;
        ep->lightInvPdf = 1.0f / fmaxf(1e-10f, pSelDir * dirPmf);
        return true;
    }

    Vec2f uL = SobolSample2D(sampleIdx, QmcSmsDims::kLightPos, seed);
    float uPick = SobolSample1D(sampleIdx, QmcSmsDims::kBvhLightPick, seed);
    LightSampleResult ls =
        SampleLightBVH(scene.lightNodes, scene.lights, scene.punctualLights,
                       scene.lightAliasEntries, scene.lightAliasDescs, scene.textures,
                       scene.textureCount, scene.lightNodeCount, pSpecApprox, 0.0f,
                       Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f), false, uPick, uL);
    if (ls.pmf <= 1e-6f) return false;

    if (ls.isPunctual) {
        if (ls.lightIdx >= scene.punctualLightCount || scene.punctualLights == nullptr) {
            return false;
        }
        const GpuPunctualLight& pl = scene.punctualLights[ls.lightIdx];
        ep->chosenIsPunctual = true;
        ep->chosenLightIdx = ls.lightIdx;
        ep->chosenPunctType = static_cast<PunctualLightType>(pl.type);
        ep->lightRad = pl.colorIntensity;
        ep->lightSpdId = pl.spdId;
        ep->lightInvPdf = 1.0f / fmaxf(1e-10f, pSelBvh * ls.pmf);
        ep->analyticDoubleSided = ((pl.flags & kPunctualFlagDoubleSided) != 0u);
        if (ep->chosenPunctType == PunctualLightType::kPoint ||
            ep->chosenPunctType == PunctualLightType::kSpot) {
            ep->xLight = pl.position;
        } else if (ep->chosenPunctType == PunctualLightType::kSphere) {
            if (pl.radius <= 1e-5f) return false;
            Vec3f sphDir = Normalize(SampleUniformSphere(uL));
            ep->analyticNormal = Normal3f(sphDir);
            ep->xLight = pl.position + pl.radius * sphDir;
            ep->analyticArea = 4.0f * kPi * pl.radius * pl.radius;
            ep->analyticDoubleSided = false;
        } else if (ep->chosenPunctType == PunctualLightType::kDisk) {
            if (pl.radius <= 1e-5f) return false;
            ep->analyticNormal = (LengthSquared(pl.direction) > 1e-12f)
                                     ? Normal3f(Normalize(pl.direction))
                                     : Normal3f(0.0f, 1.0f, 0.0f);
            Frame df = Frame::FromZ(ep->analyticNormal);
            Vec2f d = SampleConcentricDisk(uL) * pl.radius;
            ep->xLight = pl.position + d.x * df.x + d.y * df.y;
            ep->analyticArea = kPi * pl.radius * pl.radius;
        } else if (ep->chosenPunctType == PunctualLightType::kQuad) {
            Vec3f cProd = Cross(pl.edgeU, pl.edgeV);
            ep->analyticArea = Length(cProd);
            if (ep->analyticArea <= 1e-8f) return false;
            ep->analyticNormal = QuadLightNormal(pl);
            ep->xLight = pl.position + uL.x * pl.edgeU + uL.y * pl.edgeV;
        } else {
            return false;
        }
        return true;
    }

    if (!ls.valid) return false;
    ep->chosenLightIdx = ls.lightIdx;
    ep->xLight = ls.lightPoint;
    ep->lightRad = ls.radiance;
    if (ls.emissiveTexId >= 0 && static_cast<uint32_t>(ls.emissiveTexId) < scene.textureCount) {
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
            ep->lightTexScale = Vec3f(emTex.x, emTex.y, emTex.z);
        } else {
            ep->lightTexScale = Vec3f(0.0f);
        }
        if (scene.lights[ls.lightIdx].spdId < 0) ep->lightRad *= ep->lightTexScale;
#endif
    }
    ep->lightSpdId = scene.lights[ls.lightIdx].spdId;
    ep->lightInvPdf = 1.0f / fmaxf(1e-10f, pSelBvh * ls.pmf * ls.texPdf);
    return true;
}

PBRT_HD bool EvalSmsLightAreaCosWeight(const DeviceSceneView& scene, SmsLightEndpoint* ep,
                                       const Vec3f& wiLight, float dLight, float* outWeight) {
    float areaCosWeight = 1.0f;
    if (ep->chosenIsPunctual) {
        const GpuPunctualLight& pl = scene.punctualLights[ep->chosenLightIdx];
        if (ep->chosenPunctType == PunctualLightType::kSphere ||
            ep->chosenPunctType == PunctualLightType::kDisk ||
            ep->chosenPunctType == PunctualLightType::kQuad) {
            float dotLight = Dot(ep->analyticNormal, -wiLight);
            float cosLight = ep->analyticDoubleSided ? fabsf(dotLight) : dotLight;
            if (cosLight <= 1e-5f) return false;
            areaCosWeight = ep->analyticArea * cosLight;
            if ((ep->chosenPunctType == PunctualLightType::kSphere ||
                 ep->chosenPunctType == PunctualLightType::kDisk) &&
                pl.ProfileTexId() >= 0) {
                Vec3f prof =
                    EvalPhotometricProfile(pl, -wiLight, scene.textures, scene.textureCount);
                ep->lightRad *= prof;
                ep->lightTexScale *= prof;
            } else if (ep->chosenPunctType == PunctualLightType::kQuad && pl.ProfileTexId() >= 0) {
                Vec3f prof = EvalQuadProfileTex(pl, ep->xLight, scene.textures, scene.textureCount);
                ep->lightRad *= prof;
                ep->lightTexScale *= prof;
            }
        } else {
            float falloff =
                (ep->isDirectional ? 1.0f : EvalPunctualRangeFalloff(dLight, pl.range)) *
                EvalSpotConeFalloff(pl, -wiLight);
            ep->lightRad *= falloff;
            ep->lightTexScale *= falloff;
            if (ep->chosenPunctType == PunctualLightType::kPoint ||
                ep->chosenPunctType == PunctualLightType::kSpot) {
                Vec3f prof =
                    EvalPhotometricProfile(pl, -wiLight, scene.textures, scene.textureCount);
                ep->lightRad *= prof;
                ep->lightTexScale *= prof;
            }
        }
    } else {
        const GpuAreaLight& light = scene.lights[ep->chosenLightIdx];
        float dotLight = Dot(light.normal, -wiLight);
        float cosLight = light.IsDoubleSided() ? fabsf(dotLight) : dotLight;
        if (cosLight <= 1e-5f) return false;
        areaCosWeight = light.area * cosLight;
    }
    *outWeight = areaCosWeight;
    return true;
}

template <bool kSpectral>
PBRT_HD_NOINLINE bool
SolveSmsCausticGeometry(const DeviceSceneView& scene, const Point3f& pDiff, float errDistDiff,
                        const Normal3f& ngDiff, const Normal3f& nsDiff, uint32_t sampleIdx,
                        uint32_t seed, float rayTime, float heroLambda, SmsSolvedGeometry* outGeo) {
    if (scene.specularPrims == nullptr || scene.specularPrimCount == 0u) return false;
    bool hasBvh =
        (scene.lightNodeCount > 0u && scene.lightNodes != nullptr && scene.probLightBvh > 0.0f);
    bool hasDir = (scene.directionalCount > 0u && scene.directionalIndices != nullptr &&
                   scene.directionalCdf != nullptr && scene.directionalPmf != nullptr &&
                   scene.probDirectional > 0.0f);
    if (!hasBvh && !hasDir) return false;

    float uSpec = SobolSample1D(sampleIdx, QmcSmsDims::kSpecPrim, HashCombine(seed, 0xD15EA5E5u));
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
            float o2w[12];
            float w2o[12];
            uint32_t cid = kInvalidIndex;
            LoadInstanceMats(inst, scene.motionRes, rayTime, o2w, w2o, &cid);
            specMatId = ResolveInstanceMatId(ts.matId, cid, scene.instExtRes);
            tg.v0 = TransformPoint3x4(o2w, tg.v0);
            tg.v1 = TransformPoint3x4(o2w, tg.v1);
            tg.v2 = TransformPoint3x4(o2w, tg.v2);
            ts.n0 = TransformNormalInvT3x4(w2o, ts.n0);
            ts.n1 = TransformNormalInvT3x4(w2o, ts.n1);
            ts.n2 = TransformNormalInvT3x4(w2o, ts.n2);
        }
        pSpecApprox = (tg.v0 + tg.v1 + tg.v2) * (1.0f / 3.0f);
    }

    std::conditional_t<kSpectral, GpuMaterial, uint8_t> specMatStorage{};
    const GpuMaterial* specMatPtr = &scene.materials[specMatId];
    auto specType = static_cast<MaterialType>(specMatPtr->type);
    bool isGlass = (specType == MaterialType::kGlass);
    bool forceReflection = !isGlass;
    float branchWeight = 1.0f;
    if (isGlass) {
        float uMode =
            SobolSample1D(sampleIdx, QmcSmsDims::kGlassMode, HashCombine(seed, 0x9E3779B9u));
        forceReflection = (uMode < 0.5f);
        branchWeight = 2.0f;
    }

    SmsLightEndpoint ep{};
    if (!SampleSmsLightEndpoint(scene, pSpecApprox, hasBvh, hasDir, sampleIdx, seed, &ep)) {
        return false;
    }

    bool isSpecDispersive = false;
    if constexpr (kSpectral) {
        if (heroLambda != 0.0f) {
            float lam0 = fabsf(heroLambda);
            specMatStorage = *specMatPtr;
            isSpecDispersive = IsMaterialDispersive(specMatStorage, scene.materialSpectral,
                                                    scene.materialSpectralCount, specMatId);
            specMatStorage.eta = EvalDielectricEtaAtLambda(
                specMatStorage, scene.spectralCurves, scene.spectralCurveCount, scene.spdSamples,
                scene.materialSpectral, scene.materialSpectralCount, specMatId, lam0);
            specMatPtr = &specMatStorage;
        }
    } else {
        (void)heroLambda;
        (void)specMatStorage;
    }

    Point3f xSpec(0.0f, 0.0f, 0.0f);
    Normal3f nSpec(0.0f, 1.0f, 0.0f);
    float detST = 1.0f;
    bool solved =
        isSpherePrim
            ? SolveSpecularManifoldSphere(sph, *specMatPtr, pDiff, ep.xLight, &xSpec, &nSpec,
                                          &detST, ep.isDirectional, ep.dirToLight, forceReflection)
            : SolveSpecularManifoldTriangle(tg, ts, *specMatPtr, pDiff, ep.xLight, &xSpec, &nSpec,
                                            &detST, ep.isDirectional, ep.dirToLight,
                                            forceReflection);
    if (!solved || detST <= 1e-8f) return false;

    Vec3f toSpec = xSpec - pDiff;
    float dSpec = Length(toSpec);
    if (dSpec < 1e-4f) return false;
    Vec3f wiDiff = toSpec / dSpec;
    Vec3f woSpec = -wiDiff;

    float cosDiff = fmaxf(0.0f, Dot(nsDiff, wiDiff));
    if (cosDiff <= 1e-4f) return false;

    Vec3f wiLight = ep.dirToLight;
    float dLight = 1.0f;
    if (!ep.isDirectional) {
        Vec3f toLight = ep.xLight - xSpec;
        dLight = Length(toLight);
        if (dLight < 1e-4f) return false;
        wiLight = toLight / dLight;
    }

    float areaCosWeight = 1.0f;
    if (!EvalSmsLightAreaCosWeight(scene, &ep, wiLight, dLight, &areaCosWeight)) return false;

    Vec3f hUnit(0.0f);
    float hNorm = 0.0f;
    float etaI = 1.0f;
    float etaO = 1.0f;
    if (!EvalManifoldHalfVector(pDiff, ep.xLight, ep.isDirectional, ep.dirToLight, xSpec, nSpec,
                                specMatPtr->eta, forceReflection, &hUnit, &hNorm, &etaI, &etaO)) {
        return false;
    }
    if (hNorm <= 1e-6f) return false;

    float cosSpecO = fabsf(Dot(nSpec, woSpec));
    float cosSpecI = fabsf(Dot(nSpec, wiLight));
    float denomLight = ep.isDirectional ? 1.0f : (dLight * dLight);
    float gSms = (cosSpecO / fmaxf(1e-6f, dSpec * dSpec)) *
                 ((etaO * etaO * cosSpecI) / fmaxf(1e-8f, denomLight * hNorm * hNorm)) /
                 fmaxf(1e-7f, detST);
    if (!isfinite(gSms) || gSms <= 0.0f) return false;
    float maxG =
        ep.isDirectional ? 1e3f : (1e3f / fmaxf(1e-4f, (dSpec + dLight) * (dSpec + dLight)));
    gSms = fminf(gSms, maxG);

    float specThru = 1.0f;
    if (isGlass) {
        float F = FresnelDielectric(cosSpecI, etaI, etaO);
        specThru = forceReflection ? F : (1.0f - F);
    }
    if (specThru <= 1e-6f) return false;

    float scalarScale =
        cosDiff * specThru * branchWeight * gSms * specInvPdf * ep.lightInvPdf * areaCosWeight;
    if (!isfinite(scalarScale) || scalarScale <= 0.0f) return false;

    Vec3f pErrSpec = Gamma(7) * Max(Vec3f(Abs(xSpec)), Vec3f(1.0f));
    Point3f orig1 = OffsetRayOriginDist(pDiff, errDistDiff, ngDiff, wiDiff);
    Point3f target1 = OffsetRayOrigin(xSpec, pErrSpec, nSpec, -wiDiff);
    Vec3f seg1Vec = target1 - orig1;
    float seg1Dist = Length(seg1Vec);
    if (seg1Dist < 1e-4f) return false;

    Point3f orig2 = OffsetRayOrigin(xSpec, pErrSpec, nSpec, wiLight);
    float seg2Dist = kInfinity;
    if (!ep.isDirectional) {
        float rawD2 = Length(ep.xLight - orig2);
        if (rawD2 < 1e-4f) return false;
        seg2Dist = rawD2 * 0.999f;
    }

    outGeo->seg1 = Ray(orig1, seg1Vec / seg1Dist, seg1Dist);
    outGeo->seg2 = Ray(orig2, wiLight, seg2Dist);
    outGeo->wiDiff = wiDiff;
    outGeo->lightRad = ep.lightRad;
    outGeo->lightTexScale = ep.lightTexScale;
    outGeo->specColor = forceReflection ? specMatPtr->specular : specMatPtr->albedo;
    outGeo->scalarScale = scalarScale;
    outGeo->lightSpdId = ep.lightSpdId;
    outGeo->specMatId = specMatId;
    outGeo->isSpecDispersive = isSpecDispersive;
    outGeo->isGlass = isGlass;
    outGeo->forceReflection = forceReflection;
    return true;
}

template <bool kSpectral>
PBRT_HD bool EvalSmsCausticClosureDiff(const DeviceSceneView& scene, const SmsSolvedGeometry& geo,
                                       const Normal3f& nsDiff, bool hasTangent, uint32_t dpduOct,
                                       const SurfaceClosure& cDiff, const Vec3f& woDiff,
                                       float heroLambda, uint32_t topMedMatId,
                                       SmsCausticResult* outRes) {
    Frame fDiff = (hasTangent && ClosureIsAnisotropic(cDiff))
                      ? Frame::FromZAndTangent(nsDiff, DecodeOctUnit(dpduOct))
                      : Frame::FromZ(nsDiff);
    Vec3f woLocal = fDiff.ToLocal(woDiff);
    Vec3f wiLocal = fDiff.ToLocal(geo.wiDiff);

    if constexpr (kSpectral) {
        if (heroLambda == 0.0f) return false;
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLambda, &sw);
        ClosureSpectralContext sctx = MakeClosureSpectralContext(scene, topMedMatId);
        ClosureSpectralEvalResult ev =
            EvalClosureStandardSpectral4Fwd(cDiff, woLocal, wiLocal, sw, sctx);
        GpuMaterialSpectral sMs = LookupMaterialSpectral(scene, geo.specMatId);
        int32_t sSpdId = geo.forceReflection ? -1 : sMs.albedoSpdId;
        float4 specCol4 = EvalRgbOrSpd4(scene, geo.specColor, sSpdId, heroLambda);
        float4 light4 = EvalRgbOrSpd4(scene, geo.lightRad, geo.lightSpdId, heroLambda);
        if (geo.lightSpdId >= 0) {
            light4 = Mul4(light4, EvalRgbOrSpd4(scene, geo.lightTexScale, -1, heroLambda));
        }
        float4 contrib4 = Scale4(Mul4(Mul4(ev.f4, specCol4), light4), geo.scalarScale);
        if (geo.isSpecDispersive && geo.isGlass && !geo.forceReflection) {
            contrib4 = TerminateSecondary4(contrib4);
        }
        if (!IsFinite4(contrib4) || MeanActive4(contrib4, heroLambda) <= 1e-6f) return false;
        outRes->seg1 = geo.seg1;
        outRes->seg2 = geo.seg2;
        outRes->ld4 = contrib4;
        return true;
    } else {
        (void)topMedMatId;
        (void)heroLambda;
        ClosureEvalContext evalCtx{};
        evalCtx.dielectricELut = scene.dielectricELut;
        evalCtx.dielectricEAvgLut = scene.dielectricEAvgLut;
        evalCtx.sheenLtcLut = scene.sheenLtcLut;
        ClosureEvalResult ev = EvalClosureStandardFwd(cDiff, woLocal, wiLocal, evalCtx);
        Vec3f contrib = ev.f * geo.specColor * geo.lightRad * geo.scalarScale;
        if (!IsFinite(contrib) || Luminance(contrib) <= 1e-6f) return false;

        outRes->seg1 = geo.seg1;
        outRes->seg2 = geo.seg2;
        outRes->ld4 = make_float4(contrib.x, contrib.y, contrib.z, 0.0f);
        return true;
    }
}

template <bool kSpectral>
PBRT_HD bool
TrySolveSmsCausticClosure(const DeviceSceneView& scene, const Point3f& pDiff, float errDistDiff,
                          const Normal3f& ngDiff, const Normal3f& nsDiff, bool hasTangent,
                          uint32_t dpduOct, const SurfaceClosure& cDiff, const Vec3f& woDiff,
                          uint32_t sampleIdx, uint32_t seed, float rayTime, float heroLambda,
                          uint32_t topMedMatId, SmsCausticResult* outRes) {
    outRes->ld4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    SmsSolvedGeometry geo{};
    if (!SolveSmsCausticGeometry<kSpectral>(scene, pDiff, errDistDiff, ngDiff, nsDiff, sampleIdx,
                                            seed, rayTime, heroLambda, &geo)) {
        return false;
    }
    return EvalSmsCausticClosureDiff<kSpectral>(scene, geo, nsDiff, hasTangent, dpduOct, cDiff,
                                                woDiff, heroLambda, topMedMatId, outRes);
}

} // namespace pbrt
