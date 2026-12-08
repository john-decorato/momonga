#pragma once

#include "accel/bvh_common.cuh"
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

// Specular Manifold Sampling (Zeltner et al. 2020) half-vector residual in tangent plane
PBRT_HD Vec2f EvalManifoldConstraint(const Point3f& xDiff, const Point3f& xLight,
                                     const Point3f& xSpec, const Normal3f& nSpec, float etaGlass,
                                     bool isMirror) {
    Vec3f wo = Normalize(xDiff - xSpec);
    Vec3f wi = Normalize(xLight - xSpec);
    Vec3f h;
    if (isMirror) {
        h = wi + wo;
    } else {
        // Glass refraction half-vector pointing toward higher-IOR interior or flipped normal
        float eta =
            (Dot(nSpec, wi) > 0.0f) ? (1.0f / fmaxf(1.01f, etaGlass)) : fmaxf(1.01f, etaGlass);
        h = wi + eta * wo;
        if (Dot(nSpec, h) < 0.0f) h = -h;
    }
    float len2 = LengthSquared(h);
    if (len2 < 1e-12f) return Vec2f(10.0f, 10.0f);
    h = h / sqrtf(len2);
    Frame f = Frame::FromZ(nSpec);
    Vec3f hLoc = f.ToLocal(h);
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
                                  float* outJacobianFactor) {
    bool isMirror = (static_cast<MaterialType>(specMat.type) == MaterialType::kMirror);
    float u = 1.0f / 3.0f;
    float v = 1.0f / 3.0f;

    constexpr int kMaxIters = 8;
    bool converged = false;
    Vec2f lastC(0.0f);
    for (int it = 0; it < kMaxIters; ++it) {
        float w = 1.0f - u - v;
        Point3f p = w * tg.v0 + u * tg.v1 + v * tg.v2;
        Normal3f n = Normalize(w * ts.n0 + u * ts.n1 + v * ts.n2);
        Vec2f c = EvalManifoldConstraint(xDiff, xLight, p, n, specMat.eta, isMirror);
        lastC = c;
        if (fabsf(c.x) < 1e-3f && fabsf(c.y) < 1e-3f) {
            converged = true;
            break;
        }

        constexpr float kEps = 1e-3f;
        float wU = 1.0f - (u + kEps) - v;
        Point3f pU = wU * tg.v0 + (u + kEps) * tg.v1 + v * tg.v2;
        Normal3f nU = Normalize(wU * ts.n0 + (u + kEps) * ts.n1 + v * ts.n2);
        Vec2f cU = EvalManifoldConstraint(xDiff, xLight, pU, nU, specMat.eta, isMirror);

        float wV = 1.0f - u - (v + kEps);
        Point3f pV = wV * tg.v0 + u * tg.v1 + (v + kEps) * tg.v2;
        Normal3f nV = Normalize(wV * ts.n0 + u * ts.n1 + (v + kEps) * ts.n2);
        Vec2f cV = EvalManifoldConstraint(xDiff, xLight, pV, nV, specMat.eta, isMirror);

        float j00 = (cU.x - c.x) * (1.0f / kEps);
        float j10 = (cU.y - c.y) * (1.0f / kEps);
        float j01 = (cV.x - c.x) * (1.0f / kEps);
        float j11 = (cV.y - c.y) * (1.0f / kEps);
        float det = j00 * j11 - j01 * j10;
        if (fabsf(det) < 1e-8f) break;

        float du = (-j11 * c.x + j01 * c.y) / det;
        float dv = (j10 * c.x - j00 * c.y) / det;
        float stepMag = sqrtf(du * du + dv * dv);
        float damp = (stepMag > 0.25f) ? (0.25f / stepMag) : 1.0f;
        u += du * damp;
        v += dv * damp;
        if (u < -0.5f || u > 1.5f || v < -0.5f || v > 1.5f) break;
    }

    if (!converged && (fabsf(lastC.x) >= 5e-3f || fabsf(lastC.y) >= 5e-3f)) {
        return false;
    }
    if (u < 0.0f || v < 0.0f || (u + v) > 1.0f) return false;

    float w = 1.0f - u - v;
    *outSpecPos = w * tg.v0 + u * tg.v1 + v * tg.v2;
    *outSpecNorm = Normalize(w * ts.n0 + u * ts.n1 + v * ts.n2);
    Vec3f areaVec = Cross(tg.v1 - tg.v0, tg.v2 - tg.v0);
    *outJacobianFactor = Clamp(0.5f * Length(areaVec), 1e-4f, 10.0f);
    return true;
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    bool
    TrySmsCausticShadowRay(const DeviceSceneView& scene, const Point3f& pDiff,
                           const Normal3f& ngDiff, const Normal3f& nsDiff,
                           const GpuMaterial& matDiff, const Vec3f& woDiff, uint32_t sampleIdx,
                           uint32_t seed, Ray* outShadowRay, Vec3f* outRad, float heroLambda = 0.0f,
                           float4* outRad4 = nullptr) {
    if (outRad4 != nullptr) *outRad4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (scene.specularTris == nullptr || scene.specularTriCount == 0u) return false;
    if (scene.lightCount == 0u && scene.punctualLightCount == 0u) return false;

    float uSpec = SobolSample1D(sampleIdx, 19u, HashCombine(seed, 0xD15EA5E5u));
    uint32_t sIdx = static_cast<uint32_t>(uSpec * static_cast<float>(scene.specularTriCount));
    if (sIdx >= scene.specularTriCount) sIdx = scene.specularTriCount - 1u;
    uint32_t triIdx = scene.specularTris[sIdx];

    Point3f xLight(0.0f, 0.0f, 0.0f);
    Vec3f lightRad(0.0f);
    int32_t lightSpdId = -1;
    float lightAreaScale = 1.0f;
    float lightInvPdf = 0.0f;
    if (scene.punctualLightCount > 0u) {
        float uP = SobolSample1D(sampleIdx, 20u, seed);
        uint32_t pIdx = static_cast<uint32_t>(uP * static_cast<float>(scene.punctualLightCount));
        if (pIdx >= scene.punctualLightCount) pIdx = scene.punctualLightCount - 1u;
        const GpuPunctualLight& pl = scene.punctualLights[pIdx];
        if (static_cast<PunctualLightType>(pl.type) == PunctualLightType::kDirectional) {
            return false;
        }
        xLight = pl.position;
        lightRad = pl.colorIntensity;
        lightSpdId = pl.spdId;
        lightInvPdf = static_cast<float>(scene.punctualLightCount);
    } else {
        Vec2f uL = SobolSample2D(sampleIdx, 11u, seed);
        float uPick = SobolSample1D(sampleIdx, 21u, seed);
        LightSampleResult ls = SampleLightBVH(scene.lightNodes, scene.lights, scene.lightNodeCount,
                                              pDiff, nsDiff, true, uPick, uL);
        if (!ls.valid || ls.pmf <= 1e-6f) return false;
        xLight = ls.lightPoint;
        lightAreaScale = scene.lights[ls.lightIdx].area;
        lightRad = ls.radiance * lightAreaScale;
        lightSpdId = scene.lights[ls.lightIdx].spdId;
        lightInvPdf = 1.0f / ls.pmf;
    }

    const TriGeom& tg = scene.triGeom[triIdx];
    const TriShading& ts = scene.triShading[triIdx];
    GpuMaterial specMat = scene.materials[ts.matId];
    bool isSpecDispersive = false;
    if (heroLambda != 0.0f) {
        float lam0 = fabsf(heroLambda);
        uint16_t smId = static_cast<uint16_t>(ts.matId & 0xFFFFu);
        isSpecDispersive = IsMaterialDispersive(specMat, scene.materialSpectral,
                                                scene.materialSpectralCount, smId);
        specMat.eta = EvalDielectricEtaAtLambda(
            specMat, scene.spectralCurves, scene.spectralCurveCount, scene.spdSamples,
            scene.materialSpectral, scene.materialSpectralCount, smId, lam0);
    }
    Point3f xSpec(0.0f, 0.0f, 0.0f);
    Normal3f nSpec(0.0f, 1.0f, 0.0f);
    float areaScale = 1.0f;
    if (!SolveSpecularManifoldTriangle(tg, ts, specMat, pDiff, xLight, &xSpec, &nSpec,
                                       &areaScale)) {
        return false;
    }

    Vec3f toSpec = xSpec - pDiff;
    float dSpec = Length(toSpec);
    Vec3f toLight = xLight - xSpec;
    float dLight = Length(toLight);
    if (dSpec < 1e-4f || dLight < 1e-4f) return false;
    Vec3f wiDiff = toSpec / dSpec;
    Vec3f wiLight = toLight / dLight;
    float cosDiff = fmaxf(0.0f, Dot(nsDiff, wiDiff));
    if (cosDiff <= 1e-4f) return false;

    Frame fDiff = Frame::FromZ(nsDiff);
    float dummyPdf = 0.0f;
    Vec3f fVal = EvalMatteBSDF(matDiff, fDiff.ToLocal(woDiff), fDiff.ToLocal(wiDiff), &dummyPdf);
    float F = FresnelDielectric(fabsf(Dot(nSpec, wiLight)), 1.0f, specMat.eta);
    float specThru =
        (static_cast<MaterialType>(specMat.type) == MaterialType::kMirror) ? 1.0f : (1.0f - F);
    float geomTerm =
        fmaxf(0.0f, fabsf(Dot(nSpec, wiDiff))) / fmaxf(1e-3f, dSpec * dSpec + dLight * dLight);
    float scalarScale = cosDiff * specThru * geomTerm * areaScale *
                        static_cast<float>(scene.specularTriCount) * lightInvPdf * 0.05f;

    if (heroLambda != 0.0f) {
        SampledWavelengths sw = ReconstructHeroWavelengths(heroLambda);
        float4 f4 = EvalRgbOrSpd4Sw(scene, fVal * matDiff.albedo, -1, sw);
        GpuMaterialSpectral sMs = LookupMaterialSpectral(scene, ts.matId);
        float4 specAlb4 = EvalRgbOrSpd4Sw(scene, specMat.albedo, sMs.albedoSpdId, sw);
        Vec3f baseLightRad = (lightSpdId >= 0) ? Vec3f(lightAreaScale) : lightRad;
        float4 light4 = EvalRgbOrSpd4Sw(scene, baseLightRad, lightSpdId, sw);
        if (lightSpdId >= 0) light4 = Scale4(light4, lightAreaScale);
        float4 contrib4 = Scale4(Mul4(Mul4(f4, specAlb4), light4), scalarScale);
        if (isSpecDispersive && static_cast<MaterialType>(specMat.type) != MaterialType::kMirror) {
            contrib4 = TerminateSecondary4(contrib4);
        }
        if (!IsFinite4(contrib4) || MeanActive4(contrib4, heroLambda) <= 1e-5f) return false;
        *outShadowRay =
            Ray(OffsetRayOrigin(xSpec, Vec3f(1e-4f), nSpec, wiLight), wiLight, dLight * 0.999f);
        *outRad = BetaVec3(contrib4);
        if (outRad4 != nullptr) *outRad4 = contrib4;
        (void)ngDiff;
        return true;
    }

    Vec3f contrib = fVal * matDiff.albedo * specMat.albedo * lightRad * scalarScale;
    if (!IsFinite(contrib) || Luminance(contrib) <= 1e-5f) return false;

    *outShadowRay =
        Ray(OffsetRayOrigin(xSpec, Vec3f(1e-4f), nSpec, wiLight), wiLight, dLight * 0.999f);
    *outRad = contrib;
    if (outRad4 != nullptr) *outRad4 = make_float4(contrib.x, contrib.y, contrib.z, 0.0f);
    (void)ngDiff;
    return true;
}

} // namespace pbrt
