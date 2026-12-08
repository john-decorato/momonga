#pragma once

#include "core/math.cuh"
#include "materials/bsdf_eval.cuh"
#include "materials/material.cuh"
#include "materials/microfacet.cuh"

namespace pbrt {

// PBRT v4-style Stochastic 2-Layer BSDF (dielectric coat over arbitrary base material)
PBRT_HD Vec3f EvalLayeredBSDFWithBottom(const GpuMaterial& topMat, const GpuMaterial& botMat,
                                        const Vec3f& wo, const Vec3f& wi, uint32_t seed,
                                        float* pdfOut = nullptr) {
    if (pdfOut != nullptr) *pdfOut = 0.0f;
    if (wo.z <= 1e-5f || wi.z <= 1e-5f) return Vec3f(0.0f);

    float ax = RoughnessToAlpha(topMat.roughness);
    float ay = RoughnessToAlpha(topMat.roughnessV);
    Vec3f wh = Normalize(wo + wi);
    float woDotWh = fmaxf(1e-5f, Dot(wo, wh));
    float Ftop = FresnelDielectric(woDotWh, 1.0f, topMat.eta);
    float D = GGX_D(wh, ax, ay);
    float G = GGX_G(wo, wi, ax, ay);
    float topPdf = PdfGGXVNDF(wo, wh, ax, ay) / fmaxf(1e-6f, 4.0f * woDotWh);
    Vec3f fTop = Vec3f(Ftop * D * G / (4.0f * wo.z * wi.z));

    // Refract wo and wi into layer and evaluate internal bounce through bottom BSDF
    float etaI = 1.0f;
    float etaT = fmaxf(1.01f, topMat.eta);
    float fO = FresnelDielectric(wo.z, etaI, etaT);
    float fI = FresnelDielectric(wi.z, etaI, etaT);
    float thickness = fmaxf(0.0f, topMat.layerThickness);
    float pathLen = thickness * (1.0f / fmaxf(0.15f, wo.z) + 1.0f / fmaxf(0.15f, wi.z));
    Vec3f att(expf(-topMat.attenuationSigma.x * pathLen),
              expf(-topMat.attenuationSigma.y * pathLen),
              expf(-topMat.attenuationSigma.z * pathLen));

    float botPdf = 0.0f;
    Vec3f fBot = EvalBSDF(botMat, wo, wi, &botPdf);
    // Account for 1-bounce internal Fresnel recycling factor 1 / (1 - R_int * albedo_bot)
    Vec3f rInt = Vec3f(0.4f) * ClampVec(botMat.albedo, 0.0f, 0.9f);
    Vec3f recycle = Vec3f(1.0f) / Max(Vec3f(0.1f), Vec3f(1.0f) - rInt);
    Vec3f fThrough = (1.0f - fO) * (1.0f - fI) * att * fBot * recycle;

    (void)seed;
    if (pdfOut != nullptr) {
        float pTop = Clamp(fO, 0.1f, 0.9f);
        *pdfOut = Lerp(pTop, botPdf, topPdf);
    }
    return fTop + fThrough;
}

PBRT_HD Vec3f EvalLayeredBSDF(const GpuMaterial& topMat, const GpuMaterial* allMaterials,
                              const Vec3f& wo, const Vec3f& wi, uint32_t seed,
                              float* pdfOut = nullptr) {
    GpuMaterial botMat = (allMaterials != nullptr && topMat.layerBottomMatId != 0xFFFFFFFFu)
                             ? allMaterials[topMat.layerBottomMatId]
                             : MakeMatteMaterial(topMat.albedo);
    return EvalLayeredBSDFWithBottom(topMat, botMat, wo, wi, seed, pdfOut);
}

PBRT_HD BSDFSample SampleLayeredBSDF(const GpuMaterial& topMat, const GpuMaterial* allMaterials,
                                     const Vec3f& wo, const Vec2f& u, float uChoice,
                                     uint32_t seed) {
    BSDFSample s;
    if (wo.z <= 1e-5f) return s;
    GpuMaterial botMat = (allMaterials != nullptr && topMat.layerBottomMatId != 0xFFFFFFFFu)
                             ? allMaterials[topMat.layerBottomMatId]
                             : MakeMatteMaterial(topMat.albedo);

    float pTop = Clamp(FresnelDielectric(wo.z, 1.0f, topMat.eta), 0.1f, 0.9f);
    if (uChoice < pTop) {
        float ax = RoughnessToAlpha(topMat.roughness);
        float ay = RoughnessToAlpha(topMat.roughnessV);
        Vec3f wh = SampleGGXVNDF(wo, ax, ay, u);
        s.wiLocal = Reflect(wo, wh);
        if (s.wiLocal.z <= 1e-5f) return s;
    } else {
        float uRem = (uChoice - pTop) / fmaxf(1e-5f, 1.0f - pTop);
        BSDFSample bsBot = SampleBSDF(botMat, wo, u, uRem);
        if (!bsBot.valid || bsBot.wiLocal.z <= 1e-5f) return s;
        s.wiLocal = bsBot.wiLocal;
    }
    s.f = EvalLayeredBSDF(topMat, allMaterials, wo, s.wiLocal, seed, &s.pdf);
    s.valid = (s.pdf > 1e-6f && IsFinite(s.f));
    return s;
}

} // namespace pbrt
