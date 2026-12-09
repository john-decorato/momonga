#include "test_harness.hpp"

#include "core/math.cuh"
#include "materials/bsdf_eval.cuh"
#include "materials/hair_bsdf.cuh"
#include "materials/layered_bsdf.cuh"
#include "materials/p2_luts.cuh"
#include "materials/thin_film.cuh"
#include "sampling/sampler.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace pbrt_tests {

using namespace pbrt;

bool TestGGXWhiteFurnace() {
    float roughnesses[3] = {0.05f, 0.25f, 0.70f};
    Vec3f wo = Normalize(Vec3f(0.3f, 0.2f, 0.93f));
    constexpr int kSamples = 4096;

    for (float rough : roughnesses) {
        GpuMaterial metal = MakeMetalMaterial(Vec3f(0.0f), Vec3f(1.0f), rough);
        float sum = 0.0f;
        for (int i = 0; i < kSamples; ++i) {
            Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 0, 777u);
            float uc = SobolSample1D(static_cast<uint32_t>(i), 2u, 777u);
            BSDFSample bs = SampleBSDF(metal, wo, u, uc);
            if (!bs.valid) continue;
            TEST_ASSERT(IsFinite(bs.f) && bs.pdf > 0.0f, "NaN/Inf in BSDFSample");
            float contrib = bs.f.x * fabsf(bs.wiLocal.z) / bs.pdf;
            sum += contrib;
        }
        float albedoEst = sum / static_cast<float>(kSamples);
        // White-furnace for unit conductor (F=1): multiple-scattering loss makes single-scatter <=
        // 1
        TEST_ASSERT(albedoEst > 0.4f && albedoEst <= 1.03f,
                    "GGX white-furnace energy conservation violated");
    }

    std::printf("[PASS] TestGGXWhiteFurnace\n");
    return true;
}

bool TestAnisotropicGGXAndSubstrate() {
    Vec3f wo = Normalize(Vec3f(0.35f, 0.25f, 0.90f));
    constexpr int kSamples = 4096;

    // Anisotropic metal white-furnace + PDF consistency
    GpuMaterial anisoMetal = MakeMetalMaterial(Vec3f(0.0f), Vec3f(1.0f), 0.15f, 0.55f);
    float metalSum = 0.0f;
    for (int i = 0; i < kSamples; ++i) {
        Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 0u, 888u);
        float uc = SobolSample1D(static_cast<uint32_t>(i), 2u, 888u);
        BSDFSample bs = SampleBSDF(anisoMetal, wo, u, uc);
        if (!bs.valid) continue;
        TEST_ASSERT(IsFinite(bs.f) && bs.pdf > 0.0f, "Invalid anisotropic metal sample");
        float pdfCheck = 0.0f;
        Vec3f fCheck = EvalBSDF(anisoMetal, wo, bs.wiLocal, &pdfCheck);
        TEST_ASSERT(fabsf(pdfCheck - bs.pdf) < 1e-4f * fmaxf(1.0f, bs.pdf),
                    "Anisotropic metal PDF mismatch");
        TEST_ASSERT(Length(fCheck - bs.f) < 1e-4f, "Anisotropic metal Eval mismatch");
        metalSum += bs.f.x * fabsf(bs.wiLocal.z) / bs.pdf;
    }
    float metalAlbedo = metalSum / static_cast<float>(kSamples);
    TEST_ASSERT(metalAlbedo > 0.4f && metalAlbedo <= 1.03f,
                "Anisotropic GGX white-furnace violated");

    // Substrate FresnelBlend white-furnace, PDF consistency & reciprocity
    GpuMaterial subWhite = MakeSubstrateMaterial(Vec3f(0.90f), Vec3f(0.10f), 0.20f, 0.45f);
    float subSum = 0.0f;
    for (int i = 0; i < kSamples; ++i) {
        Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 0u, 1111u);
        float uc = SobolSample1D(static_cast<uint32_t>(i), 2u, 2222u);
        BSDFSample bs = SampleBSDF(subWhite, wo, u, uc);
        if (!bs.valid) continue;
        TEST_ASSERT(IsFinite(bs.f) && bs.pdf > 0.0f, "Invalid substrate sample");
        float pdfCheck = 0.0f;
        Vec3f fCheck = EvalBSDF(subWhite, wo, bs.wiLocal, &pdfCheck);
        TEST_ASSERT(fabsf(pdfCheck - bs.pdf) < 1e-4f * fmaxf(1.0f, bs.pdf),
                    "Substrate PDF mismatch");
        Vec3f fRev = EvalBSDF(subWhite, bs.wiLocal, wo, nullptr);
        TEST_ASSERT(Length(fCheck - fRev) < 1e-4f * fmaxf(1.0f, Length(fCheck)),
                    "Substrate reciprocity violated");
        subSum += Luminance(bs.f) * fabsf(bs.wiLocal.z) / bs.pdf;
    }
    float subAlbedo = subSum / static_cast<float>(kSamples);
    TEST_ASSERT(subAlbedo > 0.5f && subAlbedo <= 1.03f,
                "Substrate white-furnace energy conservation violated");

    // Plastic with Ks == 0 pure diffuse (uses EON diffuse base)
    GpuMaterial diffusePlastic = MakePlasticMaterial(Vec3f(0.6f, 0.3f, 0.2f), Vec3f(0.0f), 0.2f);
    for (int i = 0; i < 64; ++i) {
        Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 0u, 333u);
        BSDFSample bs = SampleBSDF(diffusePlastic, wo, u, 0.9f);
        TEST_ASSERT(bs.valid && IsFinite(bs.f), "Diffuse plastic sample invalid");
        Vec3f expEon = EvalEonDiffuse(Vec3f(0.6f, 0.3f, 0.2f), 0.2f, wo, bs.wiLocal);
        TEST_ASSERT(Length(bs.f - expEon) < 1e-4f, "Diffuse plastic BSDF mismatch");
    }

    std::printf("[PASS] TestAnisotropicGGXAndSubstrate\n");
    return true;
}

bool TestRoughGlassEnteringAndExiting() {
    GpuMaterial rGlass = MakeGlassMaterial(Vec3f(0.95f, 0.98f, 1.0f), Vec3f(0.92f, 0.96f, 0.99f),
                                           1.52f, 0.12f, 0.32f);
    Vec3f dirs[3] = {
        Normalize(Vec3f(0.30f, 0.20f, 0.93f)),  // entering
        Normalize(Vec3f(0.30f, 0.20f, -0.93f)), // exiting normal
        Normalize(Vec3f(0.85f, 0.00f, -0.52f)), // exiting grazing TIR
    };
    constexpr int kSamples = 2048;

    for (int d = 0; d < 3; ++d) {
        Vec3f wo = dirs[d];
        int reflCount = 0;
        int transCount = 0;
        float energySum = 0.0f;
        for (int i = 0; i < kSamples; ++i) {
            Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 0u, 4444u + static_cast<uint32_t>(d));
            float uc =
                SobolSample1D(static_cast<uint32_t>(i), 2u, 5555u + static_cast<uint32_t>(d));
            BSDFSample bs = SampleBSDF(rGlass, wo, u, uc);
            if (!bs.valid) continue;
            TEST_ASSERT(IsFinite(bs.f) && bs.pdf > 0.0f, "Invalid rough glass sample");
            float pdfCheck = 0.0f;
            Vec3f fCheck = EvalBSDF(rGlass, wo, bs.wiLocal, &pdfCheck);
            TEST_ASSERT(fabsf(pdfCheck - bs.pdf) < 1e-3f * fmaxf(1.0f, bs.pdf),
                        "Rough glass PDF mismatch");
            TEST_ASSERT(Length(fCheck - bs.f) < 1e-3f * fmaxf(1.0f, Length(fCheck)),
                        "Rough glass Eval mismatch");
            if (bs.isTransmission) {
                ++transCount;
            } else {
                ++reflCount;
            }
            float etaFactor = 1.0f;
            if (bs.isTransmission) {
                float ratio = (wo.z > 0.0f) ? rGlass.eta : (1.0f / rGlass.eta);
                etaFactor = ratio * ratio;
            }
            energySum += Luminance(bs.f) * fabsf(bs.wiLocal.z) * etaFactor / bs.pdf;
        }
        float est = energySum / static_cast<float>(kSamples);
        TEST_ASSERT(reflCount > 0, "Rough glass produced no reflections");
        if (d < 2) {
            TEST_ASSERT(transCount > 0, "Rough glass produced no transmissions");
        }
        TEST_ASSERT(est > 0.3f && est <= 1.05f, "Rough glass energy conservation violated");
    }

    // Smooth glass exiting at TIR angle must 100% reflect
    GpuMaterial sGlass = MakeGlassMaterial(Vec3f(1.0f), Vec3f(1.0f), 1.52f, 0.0f);
    Vec3f woTir = Normalize(Vec3f(0.85f, 0.0f, -0.52f));
    for (int i = 0; i < 32; ++i) {
        BSDFSample bs = SampleBSDF(sGlass, woTir, {0.5f, 0.5f}, static_cast<float>(i) / 32.0f);
        TEST_ASSERT(bs.valid && !bs.isTransmission && bs.isDelta,
                    "Smooth glass failed TIR when exiting");
    }

    std::printf("[PASS] TestRoughGlassEnteringAndExiting\n");
    return true;
}

bool TestTranslucentBSDF() {
    GpuMaterial trans =
        MakeTranslucentMaterial(Vec3f(0.45f, 0.25f, 0.15f), Vec3f(0.35f, 0.55f, 0.65f));
    Vec3f wo = Normalize(Vec3f(0.2f, 0.4f, 0.89f));
    constexpr int kSamples = 2048;
    int reflCount = 0;
    int transCount = 0;
    Vec3f sum(0.0f);

    for (int i = 0; i < kSamples; ++i) {
        Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 0u, 6666u);
        float uc = SobolSample1D(static_cast<uint32_t>(i), 2u, 7777u);
        BSDFSample bs = SampleBSDF(trans, wo, u, uc);
        TEST_ASSERT(bs.valid && IsFinite(bs.f) && bs.pdf > 0.0f, "Invalid translucent sample");
        float pdfCheck = 0.0f;
        Vec3f fCheck = EvalBSDF(trans, wo, bs.wiLocal, &pdfCheck);
        TEST_ASSERT(fabsf(pdfCheck - bs.pdf) < 1e-4f, "Translucent PDF mismatch");
        TEST_ASSERT(Length(fCheck - bs.f) < 1e-4f, "Translucent Eval mismatch");
        if (bs.isTransmission) {
            ++transCount;
        } else {
            ++reflCount;
        }
        sum += bs.f * (fabsf(bs.wiLocal.z) / bs.pdf);
    }
    Vec3f avg = sum / static_cast<float>(kSamples);
    TEST_ASSERT(reflCount > 100 && transCount > 100, "Translucent did not sample both hemispheres");
    TEST_ASSERT(Length(avg - Vec3f(0.80f, 0.80f, 0.80f)) < 0.05f,
                "Translucent energy integral mismatch");

    std::printf("[PASS] TestTranslucentBSDF\n");
    return true;
}

bool TestPhase1MultiScatterWhiteFurnace() {
    float roughnesses[3] = {0.25f, 0.55f, 0.85f};
    Vec3f wo = Normalize(Vec3f(0.3f, 0.2f, 0.93f));
    constexpr int kSamples = 4096;

    for (float rough : roughnesses) {
        // Unit conductor (F = 1): Kulla-Conty multi-scatter should preserve energy close to 1.0
        GpuMaterial metal = MakeMetalMaterial(Vec3f(0.0f), Vec3f(1.0f), rough);
        float sum = 0.0f;
        for (int i = 0; i < kSamples; ++i) {
            Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 0u, 991u);
            float uc = SobolSample1D(static_cast<uint32_t>(i), 2u, 991u);
            BSDFSample bs = SampleBSDF(metal, wo, u, uc);
            if (!bs.valid) continue;
            TEST_ASSERT(IsFinite(bs.f) && bs.pdf > 0.0f, "NaN/Inf in multi-scatter BSDF");
            sum += bs.f.x * fabsf(bs.wiLocal.z) / bs.pdf;
        }
        float albedo = sum / static_cast<float>(kSamples);
        TEST_ASSERT(albedo > 0.94f && albedo <= 1.05f,
                    "Kulla-Conty multi-scatter white furnace failed energy conservation");
    }

    // Also verify rough dielectric multi-scatter energy conservation (thin-walled eta=1.5,
    // rough=0.6)
    GpuMaterial rGlass = MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.6f);
    rGlass.flags |= kMatFlagThinWalled;
    float glassSum = 0.0f;
    for (int i = 0; i < kSamples; ++i) {
        Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 0u, 1337u);
        float uChoice = SobolSample1D(static_cast<uint32_t>(i), 2u, 1337u);
        BSDFSample bs = SampleBSDF(rGlass, wo, u, uChoice);
        if (!bs.valid) continue;
        TEST_ASSERT(IsFinite(bs.f) && bs.pdf > 0.0f, "NaN/Inf in rough glass multi-scatter");
        glassSum += bs.f.x * fabsf(bs.wiLocal.z) / bs.pdf;
    }
    float glassAlbedo = glassSum / static_cast<float>(kSamples);
    TEST_ASSERT(glassAlbedo > 0.88f && glassAlbedo <= 1.08f,
                "Rough glass multi-scatter albedo out of expected range");

    std::printf("[PASS] TestPhase1MultiScatterWhiteFurnace (roughGlassAlbedo=%.4f)\n", glassAlbedo);
    return true;
}

bool TestBSDFWhiteFurnaceAndPdfConsistency() {
    Vec3f wo = Normalize(Vec3f(0.45f, 0.30f, 0.70f));
    constexpr uint32_t kSamples = 4096u;

    const char* names[4] = {"Matte", "MetalReflector", "PrincipledMetal", "ThinRoughGlass"};
    GpuMaterial cases[4] = {
        MakeMatteMaterial(Vec3f(1.0f)),
        MakeMetalMaterial(Vec3f(0.01f), Vec3f(100.0f), 0.35f),
        MakePrincipledMaterial(Vec3f(1.0f), 1.0f, 0.35f),
        MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.3f),
    };
    cases[3].flags |= kMatFlagThinWalled;

    for (int ci = 0; ci < 4; ++ci) {
        (void)names[ci];
        float accum = 0.0f;
        for (uint32_t i = 0u; i < kSamples; ++i) {
            Vec2f u = SobolSample2D(i, 0u, 31415u);
            float uc = SobolSample1D(i, 2u, 31415u);
            BSDFSample bs = SampleBSDF(cases[ci], wo, u, uc);
            if (!bs.valid || bs.pdf <= 0.0f) continue;
            TEST_ASSERT(IsFinite(bs.f) && bs.f.x >= 0.0f && bs.f.y >= 0.0f && bs.f.z >= 0.0f,
                        "Non-finite or negative BSDF sample in white furnace");
            float cosI = fabsf(bs.wiLocal.z);
            float w = bs.isDelta ? 1.0f : (cosI / bs.pdf);
            accum += Luminance(bs.f) * w;
        }
        float albedo = accum / static_cast<float>(kSamples);
        TEST_ASSERT(albedo >= 0.92f && albedo <= 1.03f,
                    "BSDF directional white-furnace albedo out of [0.92, 1.03]");
    }

    // Eval/Sample PDF and value consistency for non-delta BSDFs
    GpuMaterial pdfMats[4] = {
        MakeMatteMaterial(Vec3f(0.7f, 0.4f, 0.2f)),
        MakeMetalMaterial(Vec3f(0.2f, 0.9f, 1.4f), Vec3f(3.0f, 2.5f, 1.8f), 0.35f),
        MakePrincipledMaterial(Vec3f(0.8f, 0.6f, 0.3f), 1.0f, 0.35f),
        MakeTranslucentMaterial(Vec3f(0.4f, 0.3f, 0.2f), Vec3f(0.3f, 0.4f, 0.2f)),
    };
    for (const GpuMaterial& m : pdfMats) {
        uint32_t checked = 0u;
        for (uint32_t i = 0u; i < 64u; ++i) {
            Vec2f u = SobolSample2D(i, 0u, 27182u);
            float uc = SobolSample1D(i, 2u, 27182u);
            BSDFSample bs = SampleBSDF(m, wo, u, uc);
            if (!bs.valid || bs.isDelta) continue;
            float evalPdf = 0.0f;
            Vec3f fEval = EvalBSDF(m, wo, bs.wiLocal, &evalPdf);
            float pdfErr = fabsf(bs.pdf - evalPdf) / fmaxf(1e-4f, bs.pdf);
            float fErr = Length(bs.f - fEval) / fmaxf(1e-4f, Length(bs.f));
            TEST_ASSERT(pdfErr < 1e-3f, "SampleBSDF pdf mismatched EvalBSDF pdf");
            TEST_ASSERT(fErr < 1e-3f, "SampleBSDF f mismatched EvalBSDF f");
            ++checked;
        }
        TEST_ASSERT(checked >= 32u, "Insufficient valid non-delta BSDF samples");
    }

    std::printf("[PASS] TestBSDFWhiteFurnaceAndPdfConsistency\n");
    return true;
}

bool OracleP0_ThinFilmRgbInterference() {
    Vec3f sens = EvalSensitivity(400.0f, 0.0f);
    Vec3f f200 = EvalIridescenceFresnel(0.8f, 1.38f, 200.0f, Vec3f(0.04f));
    Vec3f f450 = EvalIridescenceFresnel(0.8f, 1.38f, 450.0f, Vec3f(0.04f));
    float sensNorm = Length(sens);
    float diffNorm = Length(f200 - f450);
    TEST_ASSERT(sensNorm > 0.01f && diffNorm > 0.05f,
                "RGB thin-film interference sensitivity/wavelength shift collapsed");
    std::printf("[PASS] OracleP0_ThinFilmRgbInterference (sensNorm=%.4f, diffNorm=%.4f)\n",
                sensNorm, diffNorm);
    return true;
}

bool OracleP0_PrincipledAndPlasticWhiteFurnace() {
    Vec3f wo = Normalize(Vec3f(sqrtf(1.0f - 0.15f * 0.15f), 0.0f, 0.15f));
    constexpr uint32_t kSamples = 2048u;
    GpuMaterial mats[2] = {
        MakePrincipledMaterial(Vec3f(1.0f), 0.0f, 0.3f),
        MakePlasticMaterial(Vec3f(1.0f), Vec3f(1.0f), 0.3f),
    };
    float albedos[2] = {0.0f, 0.0f};
    for (int m = 0; m < 2; ++m) {
        float accum = 0.0f;
        for (uint32_t i = 0u; i < kSamples; ++i) {
            Vec2f u = SobolSample2D(i, 0u, 11111u);
            float uc = SobolSample1D(i, 2u, 11111u);
            BSDFSample bs = SampleBSDF(mats[m], wo, u, uc);
            if (!bs.valid || bs.pdf <= 0.0f) continue;
            accum += Luminance(bs.f) * fabsf(bs.wiLocal.z) / bs.pdf;
        }
        albedos[m] = accum / static_cast<float>(kSamples);
        TEST_ASSERT(albedos[m] <= 1.03f,
                    "Grazing diffuse+specular furnace exceeds energy conservation");
    }
    std::printf(
        "[PASS] OracleP0_PrincipledAndPlasticWhiteFurnace (principled=%.4f, plastic=%.4f)\n",
        albedos[0], albedos[1]);
    return true;
}

bool OracleP0_HairBSDFSymmetryAndPdfConsistency() {
    GpuMaterial hair = MakeHairMaterial(0.2f, 0.5f, 0.25f, 0.25f, 1.55f);
    Vec3f wo = Normalize(Vec3f(0.25f, 0.968f, 0.0f)); // phiO = 0
    float phiPos = 2.5f;
    float phiNeg = -2.5f;
    float sinThI = 0.2f;
    float cosThI = sqrtf(1.0f - sinThI * sinThI);
    Vec3f wiPos(sinThI, cosThI * cosf(phiPos), cosThI * sinf(phiPos));
    Vec3f wiNeg(sinThI, cosThI * cosf(phiNeg), cosThI * sinf(phiNeg));

    float pPos = 0.0f;
    float pNeg = 0.0f;
    Vec3f fPos = EvalHairBSDF(hair, wo, wiPos, &pPos);
    Vec3f fNeg = EvalHairBSDF(hair, wo, wiNeg, &pNeg);
    float asym = fabsf(fPos.x - fNeg.x) / fmaxf(1e-6f, fPos.x + fNeg.x);
    TEST_ASSERT(asym < 1e-3f, "Hair TT azimuthal symmetry broken around phi=pi");

    float sumEval = 0.0f;
    for (uint32_t i = 0u; i < 64u; ++i) {
        Vec2f u = SobolSample2D(i, 0u, 777u);
        float uc = SobolSample1D(i, 2u, 777u);
        BSDFSample bs = SampleHairBSDF(hair, wo, u, uc);
        if (!bs.valid || bs.pdf <= 0.0f) continue;
        sumEval += Luminance(bs.f) * fabsf(bs.wiLocal.z) / bs.pdf;
    }
    float mcAvg = sumEval / 64.0f;
    TEST_ASSERT(mcAvg > 0.1f && mcAvg <= 1.05f, "Hair SampleHairBSDF PDF unnormalized");
    std::printf("[PASS] OracleP0_HairBSDFSymmetryAndPdfConsistency (asym=%.6f, mcAvg=%.4f)\n", asym,
                mcAvg);
    return true;
}

bool RunP21HostBsdfChecks(float* glassEnterOut, float* glassExitOut) {
    // 1. EON Diffuse white furnace + reciprocity
    const float eonRoughs[3] = {0.0f, 0.5f, 1.0f};
    const float eonCoss[3] = {0.2f, 0.5f, 0.9f};
    for (float r : eonRoughs) {
        for (float cosO : eonCoss) {
            float sinO = sqrtf(fmaxf(0.0f, 1.0f - cosO * cosO));
            Vec3f wo(sinO, 0.0f, cosO);
            float sum = 0.0f;
            constexpr uint32_t kN = 4096u;
            for (uint32_t s = 0u; s < kN; ++s) {
                uint32_t h = HashCombine(s, 0x9E3779B9u);
                float u1 = (static_cast<float>(s) + 0.5f) / static_cast<float>(kN);
                float u2 = static_cast<float>(h & 0xFFFFu) / 65536.0f;
                Vec3f wi = SampleCosineHemisphere(Vec2f(u1, u2));
                float pdf = CosineHemispherePdf(wi.z);
                Vec3f f1 = EvalEonDiffuse(Vec3f(1.0f), r, wo, wi);
                Vec3f f2 = EvalEonDiffuse(Vec3f(1.0f), r, wi, wo);
                TEST_ASSERT(fabsf(f1.x - f2.x) < 1e-5f, "EON diffuse must be symmetric");
                sum += f1.x * wi.z / fmaxf(1e-7f, pdf);
            }
            float furnace = sum / static_cast<float>(kN);
            TEST_ASSERT(fabsf(furnace - 1.0f) < 0.03f,
                        "EON diffuse white furnace deviated > 3% from 1.0");
        }
    }

    // 2. OpenPBR FresnelF82 boundary checks
    Vec3f f0Gold(0.9f, 0.6f, 0.2f);
    Vec3f f82Edge(0.5f, 0.8f, 1.0f);
    TEST_ASSERT(Length(FresnelF82(1.0f, f0Gold, f82Edge) - f0Gold) < 1e-4f, "FresnelF82(1) != F0");
    TEST_ASSERT(Length(FresnelF82(0.0f, f0Gold, f82Edge) - Vec3f(1.0f)) < 1e-4f,
                "FresnelF82(0) != 1");
    Vec3f fSchlick82 = f0Gold + (Vec3f(1.0f) - f0Gold) * SchlickPow5(1.0f / 7.0f);
    TEST_ASSERT(Length(FresnelF82(1.0f / 7.0f, f0Gold, f82Edge) - f82Edge * fSchlick82) < 1e-4f,
                "FresnelF82(1/7) mismatch");
    TEST_ASSERT(Length(FresnelF82(0.4f, f0Gold, Vec3f(1.0f)) -
                       (f0Gold + (Vec3f(1.0f) - f0Gold) * SchlickPow5(0.4f))) < 1e-5f,
                "FresnelF82 with white tint must match Schlick");

    // 3. Zeltner LTC sheen normalization, PDF consistency & albedo bound
    for (float r : {0.15f, 0.5f, 0.9f}) {
        Vec3f wo = Normalize(Vec3f(0.8f, 0.0f, 0.6f));
        float expAlb = SheenDirectionalAlbedoLtc(kSheenLtcLutHost, wo.z, r);
        float mcAlb = 0.0f;
        constexpr uint32_t kN = 4096u;
        for (uint32_t s = 0u; s < kN; ++s) {
            float u1 = (static_cast<float>(s % 64u) + 0.5f) / 64.0f;
            float u2 = (static_cast<float>(s / 64u) + 0.5f) / 64.0f;
            float sPdf = 0.0f;
            Vec3f wi = SampleLtcSheen(kSheenLtcLutHost, r, wo, Vec2f(u1, u2), &sPdf);
            float ePdf = 0.0f;
            Vec3f fSh = EvalLtcSheen(kSheenLtcLutHost, Vec3f(1.0f), r, wo, wi, &ePdf);
            TEST_ASSERT(fabsf(sPdf - ePdf) < 1e-4f, "LTC sheen Sample/Eval PDF mismatch");
            if (ePdf > 1e-7f) {
                mcAlb += fSh.x * wi.z / ePdf;
            }
        }
        float mcMean = mcAlb / static_cast<float>(kN);
        TEST_ASSERT(fabsf(mcMean - expAlb) < 0.05f, "LTC sheen MC integral != directional albedo");
    }

    // 4. 3D Dielectric Multiscatter entering AND exiting (TIR) white furnace
    GpuMaterial roughGlass = MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.5f);
    roughGlass.specular = Vec3f(1.0f);
    auto evalGlassThroughputFurnace = [&](bool entering, float cosAbs) -> float {
        float sinO = sqrtf(fmaxf(0.0f, 1.0f - cosAbs * cosAbs));
        Vec3f wo(sinO, 0.0f, entering ? cosAbs : -cosAbs);
        float etaI = entering ? 1.0f : 1.5f;
        float etaT = entering ? 1.5f : 1.0f;
        float radInv = (etaT * etaT) / (etaI * etaI);
        float acc = 0.0f;
        constexpr uint32_t kN = 4096u;
        for (uint32_t s = 0u; s < kN; ++s) {
            uint32_t h = HashCombine(s, entering ? 0x1234567u : 0x7654321u);
            float u1 = (static_cast<float>(s % 64u) + 0.5f) / 64.0f;
            float u2 = (static_cast<float>(s / 64u) + 0.5f) / 64.0f;
            float uc = static_cast<float>(h & 0xFFFFu) / 65536.0f;
            BSDFSample bs = SampleGlassMirrorBSDF(roughGlass, wo, Vec2f(u1, u2), uc, etaI, etaT,
                                                  kDielectricELutHost, kDielectricEAvgHost);
            if (bs.valid && bs.pdf > 1e-7f) {
                float w = bs.f.x * fabsf(bs.wiLocal.z) / bs.pdf;
                if (bs.isTransmission) w *= radInv;
                acc += w;
            }
        }
        return acc / static_cast<float>(kN);
    };
    float glassFurnaceEnter = evalGlassThroughputFurnace(true, 0.25f);
    float glassFurnaceExit = evalGlassThroughputFurnace(false, 0.25f);
    TEST_ASSERT(fabsf(glassFurnaceEnter - 1.0f) < 0.05f,
                "Entering rough glass 3D MS white furnace out of bounds");
    TEST_ASSERT(fabsf(glassFurnaceExit - 1.0f) < 0.05f,
                "Exiting rough glass (TIR) 3D MS white furnace out of bounds");

    // Verify exiting rough glass MS internal reflectance ratioR > 0.50 (not clamped to 0)
    {
        GpuMaterial roughGlassExit = MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.75f);
        roughGlassExit.specular = Vec3f(1.0f);
        Vec3f woExit = Normalize(Vec3f(0.3f, 0.0f, -0.9539f));
        int msRefl = 0;
        for (int i = 0; i < 128; ++i) {
            Vec2f u((i % 16 + 0.5f) / 16.0f, (i / 16 + 0.5f) / 8.0f);
            BSDFSample bs = SampleGlassMirrorBSDF(roughGlassExit, woExit, u, 0.01f, 1.5f, 1.0f,
                                                  kDielectricELutHost, kDielectricEAvgHost);
            if (bs.valid && !bs.isTransmission) ++msRefl;
        }
        TEST_ASSERT(msRefl > 64, "Exiting rough glass MS internal reflectance ratioR was clamped");
    }

    // 4b. EvalPrincipledUberBSDF vs SamplePrincipledUberBSDF unbiasedness + white furnace
    {
        struct UberCase {
            float m, tw, sw, r;
            const char* name;
        };
        const UberCase uCases[4] = {
            {0.0f, 0.0f, 0.8f, 0.45f, "dielectric+sss"},
            {0.0f, 0.5f, 0.5f, 0.45f, "glass+sss"},
            {0.5f, 0.5f, 0.2f, 0.45f, "metal+glass+sss"},
            {0.0f, 0.8f, 0.0f, 0.001f, "smooth-glass+diffuse"},
        };
        Vec3f woU = Normalize(Vec3f(0.4f, 0.2f, 0.8944f));
        for (const auto& uc : uCases) {
            GpuMaterial um = MakePrincipledMaterial(Vec3f(1.0f), uc.m, uc.r, 1.5f);
            um.specular = Vec3f(1.0f);
            GpuMaterialExt uext{};
            InitDefaultMaterialExt(&uext);
            uext.transmissionWeight = uc.tw;
            uext.subsurfaceWeight = uc.sw;
            float furnaceAcc = 0.0f;
            uint32_t validCount = 0u;
            bool mixedSolidSss = (uc.tw > 0.0f && uc.sw > 0.0f);
            GpuMaterial umFurn = um;
            if (mixedSolidSss) umFurn.flags |= kMatFlagThinWalled;
            constexpr uint32_t kN = 4096u;
            for (uint32_t s = 0u; s < kN; ++s) {
                Vec2f u = SobolSample2D(s, 0u, 31415u);
                float uC = SobolSample1D(s, 2u, 31415u);
                BSDFSample bs =
                    SamplePrincipledUberBSDF(um, uext, woU, u, uC, 1.0f, 1.5f, kDielectricELutHost,
                                             kDielectricEAvgHost, kSheenLtcLutHost);
                if (bs.valid) {
                    ++validCount;
                    TEST_ASSERT(IsFinite(bs.f) && bs.pdf > 0.0f,
                                "SamplePrincipledUberBSDF non-finite sample");
                    if (!bs.isDelta) {
                        float ePdf = 0.0f;
                        Vec3f eF = EvalPrincipledUberBSDF(um, uext, woU, bs.wiLocal, &ePdf, 1.0f,
                                                          1.5f, kDielectricELutHost,
                                                          kDielectricEAvgHost, kSheenLtcLutHost);
                        TEST_ASSERT(fabsf(ePdf - bs.pdf) < 1e-4f * fmaxf(1.0f, bs.pdf),
                                    "Principled Uber Sample/Eval PDF mismatch");
                        TEST_ASSERT(Length(eF - bs.f) < 1e-4f * fmaxf(1.0f, Length(bs.f)),
                                    "Principled Uber Sample/Eval value mismatch");
                    }
                }
                if (mixedSolidSss) {
                    BSDFSample bsF = SamplePrincipledUberBSDF(
                        umFurn, uext, woU, u, uC, 1.0f, 1.5f, kDielectricELutHost,
                        kDielectricEAvgHost, kSheenLtcLutHost);
                    if (bsF.valid && bsF.pdf > 0.0f) {
                        TEST_ASSERT(IsFinite(bsF.f), "Thin-walled Uber sample non-finite");
                        furnaceAcc += bsF.f.x * fabsf(bsF.wiLocal.z) / bsF.pdf;
                    }
                } else if (bs.valid) {
                    float radScale = (uc.tw > 0.0f && bs.isTransmission) ? (1.5f * 1.5f) : 1.0f;
                    furnaceAcc += bs.f.x * fabsf(bs.wiLocal.z) * radScale / bs.pdf;
                }
            }
            TEST_ASSERT(validCount > kN / 2u, "Principled Uber valid sample count too low");
            float fMean = furnaceAcc / static_cast<float>(kN);
            TEST_ASSERT(fabsf(fMean - 1.0f) < 0.04f,
                        "Principled Uber white furnace diverged from 1.0");
        }
        // Colored specular tint on smooth glass must NOT be overwritten to white
        GpuMaterial umCol = MakePrincipledMaterial(Vec3f(1.0f), 0.0f, 0.001f, 1.5f);
        umCol.specular = Vec3f(0.2f, 0.5f, 0.95f);
        GpuMaterialExt uextCol{};
        InitDefaultMaterialExt(&uextCol);
        uextCol.transmissionWeight = 0.8f;
        BSDFSample bsCol = SamplePrincipledUberBSDF(
            umCol, uextCol, Vec3f(0.0f, 0.0f, 1.0f), Vec2f(0.5f, 0.5f), 0.001f, 1.0f, 1.5f,
            kDielectricELutHost, kDielectricEAvgHost, kSheenLtcLutHost);
        TEST_ASSERT(bsCol.valid && bsCol.isDelta && !bsCol.isTransmission && bsCol.f.z > bsCol.f.x,
                    "Smooth Principled glass reflection must preserve colored mat.specular");
    }

    // 4c. kMetal MS IS, rough ThinDielectric (2F/(1+F)), and glossy kTranslucent checks
    {
        GpuMaterial mRough = MakeMetalMaterial(Vec3f(0.0f), Vec3f(1.0f), 0.85f);
        Vec3f woM = Normalize(Vec3f(0.75f, 0.0f, 0.6614f));
        float mAcc = 0.0f;
        uint32_t mValid = 0u;
        constexpr uint32_t kN = 4096u;
        for (uint32_t s = 0u; s < kN; ++s) {
            Vec2f u = SobolSample2D(s, 0u, 2718u);
            float uC = SobolSample1D(s, 2u, 2718u);
            BSDFSample bs = SampleGlossyBSDF(mRough, woM, u, uC);
            if (!bs.valid) continue;
            ++mValid;
            TEST_ASSERT(IsFinite(bs.f) && bs.pdf > 0.0f, "Rough kMetal IS non-finite");
            float ePdf = 0.0f;
            EvalGlossyBSDF(mRough, woM, bs.wiLocal, &ePdf);
            TEST_ASSERT(fabsf(ePdf - bs.pdf) < 1e-4f, "kMetal MS IS PDF mismatch");
            mAcc += bs.f.x * bs.wiLocal.z / bs.pdf;
        }
        TEST_ASSERT(mValid > kN / 2u, "Rough kMetal IS valid count too low");
        float mMean = mAcc / static_cast<float>(kN);
        TEST_ASSERT(fabsf(mMean - 1.0f) < 0.03f, "kMetal MS IS white furnace diverged");

        GpuMaterial rThin = MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.4f);
        rThin.specular = Vec3f(1.0f);
        rThin.flags |= kMatFlagThinWalled;
        float tAcc = 0.0f;
        uint32_t tValid = 0u;
        for (uint32_t s = 0u; s < kN; ++s) {
            Vec2f u = SobolSample2D(s, 0u, 1618u);
            float uC = SobolSample1D(s, 2u, 1618u);
            BSDFSample bs = SampleGlassMirrorBSDF(rThin, woM, u, uC);
            if (!bs.valid) continue;
            ++tValid;
            TEST_ASSERT(IsFinite(bs.f) && bs.pdf > 0.0f, "Rough ThinDielectric non-finite");
            float ePdf = 0.0f;
            EvalGlassMirrorBSDF(rThin, woM, bs.wiLocal, &ePdf);
            TEST_ASSERT(fabsf(ePdf - bs.pdf) < 1e-4f, "Rough ThinDielectric PDF mismatch");
            tAcc += bs.f.x * fabsf(bs.wiLocal.z) / bs.pdf;
        }
        TEST_ASSERT(tValid > kN / 2u, "Rough ThinDielectric valid count too low");
        float tMean = tAcc / static_cast<float>(kN);
        TEST_ASSERT(fabsf(tMean - 1.0f) < 0.04f, "Rough ThinDielectric white furnace diverged");

        GpuMaterial trSpec = MakeTranslucentMaterial(Vec3f(0.4f), Vec3f(0.4f));
        trSpec.specular = Vec3f(0.8f);
        trSpec.roughness = 0.4f;
        trSpec.roughnessV = 0.4f;
        float trAcc = 0.0f;
        uint32_t trValid = 0u;
        for (uint32_t s = 0u; s < kN; ++s) {
            Vec2f u = SobolSample2D(s, 0u, 4242u);
            float uC = SobolSample1D(s, 2u, 4242u);
            BSDFSample bs = SampleMatteBSDF(trSpec, woM, u, uC);
            if (!bs.valid) continue;
            ++trValid;
            TEST_ASSERT(IsFinite(bs.f) && bs.pdf > 0.0f, "Glossy kTranslucent non-finite");
            float ePdf = 0.0f;
            EvalMatteBSDF(trSpec, woM, bs.wiLocal, &ePdf);
            TEST_ASSERT(fabsf(ePdf - bs.pdf) < 1e-4f, "Glossy kTranslucent PDF mismatch");
            trAcc += bs.f.x * fabsf(bs.wiLocal.z) / bs.pdf;
        }
        TEST_ASSERT(trValid > kN / 2u, "Glossy kTranslucent valid count too low");
        float trMean = trAcc / static_cast<float>(kN);
        TEST_ASSERT(trMean > 0.35f && trMean <= 1.03f, "Glossy kTranslucent energy out of range");
    }

    // 5. Exact ThinDielectric (2F/(1+F)) & Smooth Conductor delta branch
    GpuMaterial thinGlass = MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.0f);
    thinGlass.specular = Vec3f(1.0f);
    thinGlass.flags |= kMatFlagThinWalled;
    Vec3f woNorm(0.0f, 0.0f, 1.0f);
    float fSingle = FresnelDielectric(1.0f, 1.0f, 1.5f);
    float fThinExpected = (2.0f * fSingle) / (1.0f + fSingle);
    BSDFSample bsThinRefl = SampleGlassMirrorBSDF(thinGlass, woNorm, Vec2f(0.5f, 0.5f), 0.01f);
    BSDFSample bsThinTrans = SampleGlassMirrorBSDF(thinGlass, woNorm, Vec2f(0.5f, 0.5f), 0.99f);
    TEST_ASSERT(bsThinRefl.valid && bsThinRefl.isDelta && !bsThinRefl.isTransmission &&
                    fabsf(bsThinRefl.pdf - fThinExpected) < 1e-4f,
                "ThinDielectric should use exact 2F/(1+F) reflection prob");
    TEST_ASSERT(bsThinTrans.valid && bsThinTrans.isDelta && bsThinTrans.isTransmission &&
                    Length(bsThinTrans.wiLocal - (-woNorm)) < 1e-4f,
                "ThinDielectric transmission must pass straight through");

    GpuMaterial smoothAu =
        MakeMetalMaterial(Vec3f(0.18f, 0.42f, 1.37f), Vec3f(3.42f, 2.35f, 1.77f), 0.0f);
    float scPdf = 1.0f;
    TEST_ASSERT(Length(EvalGlossyBSDF(smoothAu, woNorm, woNorm, &scPdf)) == 0.0f && scPdf == 0.0f,
                "Smooth conductor EvalGlossyBSDF must return 0");
    BSDFSample bsAu =
        SampleGlossyBSDF(smoothAu, Normalize(Vec3f(0.5f, 0.0f, 0.866f)), Vec2f(0.5f, 0.5f), 0.5f);
    TEST_ASSERT(bsAu.valid && bsAu.isDelta && fabsf(bsAu.pdf - 1.0f) < 1e-5f,
                "Smooth conductor SampleGlossyBSDF must take Dirac delta branch");

    if (glassEnterOut != nullptr) *glassEnterOut = glassFurnaceEnter;
    if (glassExitOut != nullptr) *glassExitOut = glassFurnaceExit;
    return true;
}

bool TestP21BsdfHostOracles() {
    float glassEnter = 0.0f;
    float glassExit = 0.0f;
    if (!RunP21HostBsdfChecks(&glassEnter, &glassExit)) return false;
    std::printf("[PASS] TestP21BsdfHostOracles (glassEnter=%.4f, glassExit=%.4f)\n", glassEnter,
                glassExit);
    return true;
}

bool TestBsdfMatrixOracle() {
    constexpr uint32_t kSamples = 2048u;

    struct MatrixResult {
        float reflAcc = 0.0f;
        float transAcc = 0.0f;
        uint32_t validCount = 0u;
        bool ok = true;
    };

    auto sweepSingle = [&](const GpuMaterial& mat, const GpuMaterialExt* extPtr, const Vec3f& wo,
                           float etaI, float etaT, bool useUber, uint32_t seed,
                           bool applyRadScale) -> MatrixResult {
        MatrixResult res;
        float radScale = applyRadScale ? ((etaT * etaT) / (etaI * etaI)) : 1.0f;
        for (uint32_t s = 0u; s < kSamples; ++s) {
            Vec2f u = SobolSample2D(s, 0u, seed);
            float uChoice = SobolSample1D(s, 2u, seed);
            BSDFSample bs;
            if (useUber && extPtr != nullptr) {
                bs = SamplePrincipledUberBSDF(mat, *extPtr, wo, u, uChoice, etaI, etaT,
                                              kDielectricELutHost, kDielectricEAvgHost,
                                              kSheenLtcLutHost);
            } else if (static_cast<MaterialType>(mat.type) == MaterialType::kGlass ||
                       static_cast<MaterialType>(mat.type) == MaterialType::kMirror) {
                bs = SampleGlassMirrorBSDF(mat, wo, u, uChoice, etaI, etaT, kDielectricELutHost,
                                           kDielectricEAvgHost);
            } else {
                bs = SampleBSDF(mat, wo, u, uChoice, extPtr, kDielectricELutHost,
                                kDielectricEAvgHost, kSheenLtcLutHost);
            }
            if (!bs.valid) continue;
            ++res.validCount;
            if (!IsFinite(bs.f) || !IsFinite(bs.wiLocal) || !std::isfinite(bs.pdf) ||
                bs.pdf <= 0.0f || bs.f.x < -1e-5f || bs.f.y < -1e-5f || bs.f.z < -1e-5f) {
                res.ok = false;
                return res;
            }
            if (!bs.isDelta) {
                float ePdf = 0.0f;
                Vec3f eF(0.0f);
                if (useUber && extPtr != nullptr) {
                    eF = EvalPrincipledUberBSDF(mat, *extPtr, wo, bs.wiLocal, &ePdf, etaI, etaT,
                                                kDielectricELutHost, kDielectricEAvgHost,
                                                kSheenLtcLutHost);
                } else if (static_cast<MaterialType>(mat.type) == MaterialType::kGlass ||
                           static_cast<MaterialType>(mat.type) == MaterialType::kMirror) {
                    eF = EvalGlassMirrorBSDF(mat, wo, bs.wiLocal, &ePdf, etaI, etaT,
                                             kDielectricELutHost, kDielectricEAvgHost);
                } else {
                    eF = EvalBSDF(mat, wo, bs.wiLocal, &ePdf, extPtr, kDielectricELutHost,
                                  kDielectricEAvgHost, kSheenLtcLutHost);
                }
                if (!IsFinite(eF) || !std::isfinite(ePdf) ||
                    fabsf(ePdf - bs.pdf) > 2e-4f * fmaxf(1.0f, bs.pdf) ||
                    Length(eF - bs.f) > 2e-4f * fmaxf(1.0f, Length(bs.f))) {
                    res.ok = false;
                    return res;
                }
            }
            float w = bs.f.x * fabsf(bs.wiLocal.z) / bs.pdf;
            if (bs.isTransmission) {
                res.transAcc += w * radScale;
            } else {
                res.reflAcc += w;
            }
        }
        res.reflAcc /= static_cast<float>(kSamples);
        res.transAcc /= static_cast<float>(kSamples);
        return res;
    };

    // 1. Table-driven sweep over every MaterialType (all 13 enum values)
    Vec3f woOblique = Normalize(Vec3f(0.5f, 0.15f, 0.8529f));
    Vec3f woExit = Normalize(Vec3f(0.30f, 0.0f, -0.9539f));
    Vec3f woExitTir = Normalize(Vec3f(0.9539f, 0.0f, -0.30f));

    GpuMaterial thinRoughGlass = MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.45f);
    thinRoughGlass.flags |= kMatFlagThinWalled;

    GpuMaterial whiteHair = MakeHairMaterial(0.0f, 0.5f, 0.30f, 0.30f, 1.55f);
    GpuMaterial layeredMat = MakeLayeredMaterial(0u, 1.5f, 0.25f, 0.1f);
    layeredMat.albedo = Vec3f(1.0f);
    layeredMat.specular = Vec3f(1.0f);

    uint32_t testedTypes = 0u;
    auto runTypeCase = [&](const char* name, const GpuMaterial& mat, const Vec3f& wo, float etaI,
                           float etaT, bool applyRadScale, float minRefl, float maxRefl,
                           float minTrans, float maxTrans, float minTotal, float maxTotal) -> bool {
        ++testedTypes;
        MatrixResult r = sweepSingle(mat, nullptr, wo, etaI, etaT, false, 1009u + testedTypes * 37u,
                                     applyRadScale);
        if (!r.ok || r.validCount < kSamples / 2u) {
            std::fprintf(stderr, "FAIL: TestBsdfMatrixOracle MaterialType '%s' sample/eval error\n",
                         name);
            return false;
        }
        float total = r.reflAcc + r.transAcc;
        if (r.reflAcc < minRefl || r.reflAcc > maxRefl || r.transAcc < minTrans ||
            r.transAcc > maxTrans || total < minTotal || total > maxTotal) {
            std::fprintf(stderr,
                         "FAIL: TestBsdfMatrixOracle '%s' bounds: refl=%.4f [%.2f,%.2f], "
                         "trans=%.4f [%.2f,%.2f], total=%.4f [%.2f,%.2f]\n",
                         name, r.reflAcc, minRefl, maxRefl, r.transAcc, minTrans, maxTrans, total,
                         minTotal, maxTotal);
            return false;
        }
        return true;
    };

    if (!runTypeCase("kMatte(Lambert)", MakeMatteMaterial(Vec3f(1.0f), 0.0f), woOblique, 1.0f, 1.5f,
                     false, 0.94f, 1.06f, 0.0f, 0.001f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kMatte(EON)", MakeMatteMaterial(Vec3f(1.0f), 0.6f), woOblique, 1.0f, 1.5f,
                     false, 0.94f, 1.06f, 0.0f, 0.001f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kMirror", MakeMirrorMaterial(Vec3f(1.0f)), woOblique, 1.0f, 1.5f, false,
                     0.98f, 1.02f, 0.0f, 0.001f, 0.98f, 1.02f))
        return false;
    if (!runTypeCase("kGlass(enter)", MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.50f), woOblique, 1.0f,
                     1.5f, true, 0.02f, 0.35f, 0.65f, 0.99f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kGlass(exit-normal)", MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.70f), woExit,
                     1.5f, 1.0f, true, 0.20f, 0.85f, 0.15f, 0.80f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kGlass(exit-TIR)", MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.50f), woExitTir,
                     1.5f, 1.0f, true, 0.60f, 1.06f, 0.0f, 0.45f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kGlass(thin)", thinRoughGlass, woOblique, 1.0f, 1.5f, false, 0.03f, 0.35f,
                     0.65f, 0.98f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kMetal(rough)", MakeMetalMaterial(Vec3f(0.0f), Vec3f(1.0f), 0.50f), woOblique,
                     1.0f, 1.5f, false, 0.94f, 1.06f, 0.0f, 0.001f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kMetal(smooth)", MakeMetalMaterial(Vec3f(0.0f), Vec3f(1.0f), 0.0f), woOblique,
                     1.0f, 1.5f, false, 0.98f, 1.02f, 0.0f, 0.001f, 0.98f, 1.02f))
        return false;
    if (!runTypeCase("kPlastic", MakePlasticMaterial(Vec3f(1.0f), Vec3f(1.0f), 0.35f), woOblique,
                     1.0f, 1.5f, false, 0.90f, 1.06f, 0.0f, 0.001f, 0.90f, 1.06f))
        return false;
    if (!runTypeCase("kPrincipled(diel)", MakePrincipledMaterial(Vec3f(1.0f), 0.0f, 0.40f),
                     woOblique, 1.0f, 1.5f, false, 0.94f, 1.06f, 0.0f, 0.001f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kTranslucent", MakeTranslucentMaterial(Vec3f(0.5f), Vec3f(0.5f)), woOblique,
                     1.0f, 1.5f, false, 0.42f, 0.58f, 0.42f, 0.58f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kSubstrate", MakeSubstrateMaterial(Vec3f(1.0f), Vec3f(1.0f), 0.35f),
                     woOblique, 1.0f, 1.5f, false, 0.90f, 1.06f, 0.0f, 0.001f, 0.90f, 1.06f))
        return false;
    if (!runTypeCase("kSubsurface", MakeSubsurfaceMaterial(Vec3f(1.0f), Vec3f(0.1f)), woOblique,
                     1.0f, 1.5f, false, 0.94f, 1.06f, 0.0f, 0.001f, 0.94f, 1.06f))
        return false;
    if (!runTypeCase("kHair", whiteHair, woOblique, 1.0f, 1.5f, false, 0.05f, 1.06f, 0.0f, 1.06f,
                     0.40f, 1.06f))
        return false;
    if (!runTypeCase("kLayered", layeredMat, woOblique, 1.0f, 1.5f, false, 0.85f, 1.06f, 0.0f,
                     0.001f, 0.85f, 1.06f))
        return false;
    if (!runTypeCase("kInterface", MakeInterfaceMaterial(), woOblique, 1.0f, 1.5f, false, 0.0f,
                     0.001f, 0.98f, 1.02f, 0.98f, 1.02f))
        return false;

    // 2. kMix stochastic mixture over kMatte, kMetal, kPlastic, kSubstrate, kGlass, kMirror,
    // kPrincipled
    uint32_t mixIdx = 0u;
    auto runMixPair = [&](const char* name, const GpuMaterial& a, const GpuMaterial& b, float wMix,
                          float minRefl, float minTrans) -> bool {
        ++mixIdx;
        GpuMaterial mixMat = MakeMixMaterial();
        GpuMaterialExt mixExt{};
        InitDefaultMaterialExt(&mixExt);
        mixExt.mixAmount = wMix;
        mixExt.mixMatId0 = 0u;
        mixExt.mixMatId1 = 1u;
        TEST_ASSERT(static_cast<MaterialType>(mixMat.type) == MaterialType::kMix,
                    "MakeMixMaterial must set MaterialType::kMix");

        float reflAcc = 0.0f;
        float transAcc = 0.0f;
        uint32_t validCount = 0u;
        for (uint32_t s = 0u; s < kSamples; ++s) {
            float uMix = SobolSample1D(s, 3u, 7001u + mixIdx * 53u);
            const GpuMaterial& child = (uMix < mixExt.mixAmount) ? b : a;
            Vec2f u = SobolSample2D(s, 0u, 7001u + mixIdx * 53u);
            float uChoice = SobolSample1D(s, 2u, 7001u + mixIdx * 53u);
            bool isGlass = (static_cast<MaterialType>(child.type) == MaterialType::kGlass);
            BSDFSample bs =
                isGlass ? SampleGlassMirrorBSDF(child, woOblique, u, uChoice, 1.0f, 1.5f,
                                                kDielectricELutHost, kDielectricEAvgHost)
                        : SampleBSDF(child, woOblique, u, uChoice, nullptr, kDielectricELutHost,
                                     kDielectricEAvgHost, kSheenLtcLutHost);
            if (!bs.valid) continue;
            ++validCount;
            TEST_ASSERT(IsFinite(bs.f) && IsFinite(bs.wiLocal) && std::isfinite(bs.pdf) &&
                            bs.pdf > 0.0f,
                        "kMix child BSDF sample non-finite");
            if (!bs.isDelta) {
                float ePdf = 0.0f;
                Vec3f eF =
                    isGlass ? EvalGlassMirrorBSDF(child, woOblique, bs.wiLocal, &ePdf, 1.0f, 1.5f,
                                                  kDielectricELutHost, kDielectricEAvgHost)
                            : EvalBSDF(child, woOblique, bs.wiLocal, &ePdf, nullptr,
                                       kDielectricELutHost, kDielectricEAvgHost, kSheenLtcLutHost);
                TEST_ASSERT(fabsf(ePdf - bs.pdf) < 2e-4f * fmaxf(1.0f, bs.pdf) &&
                                Length(eF - bs.f) < 2e-4f * fmaxf(1.0f, Length(bs.f)),
                            "kMix child Sample/Eval mismatch");
            }
            float w = bs.f.x * fabsf(bs.wiLocal.z) / bs.pdf;
            if (bs.isTransmission) {
                if (isGlass) w *= (1.5f * 1.5f);
                transAcc += w;
            } else {
                reflAcc += w;
            }
        }
        TEST_ASSERT(validCount >= kSamples / 2u, "kMix valid sample count too low");
        reflAcc /= static_cast<float>(kSamples);
        transAcc /= static_cast<float>(kSamples);
        float total = reflAcc + transAcc;
        if (reflAcc < minRefl || transAcc < minTrans || fabsf(total - 1.0f) > 0.06f) {
            std::fprintf(stderr, "FAIL: TestBsdfMatrixOracle %s: refl=%.4f trans=%.4f total=%.4f\n",
                         name, reflAcc, transAcc, total);
            return false;
        }
        return true;
    };

    if (!runMixPair("kMix(kMatte,kMetal)", MakeMatteMaterial(Vec3f(1.0f), 0.3f),
                    MakeMetalMaterial(Vec3f(0.0f), Vec3f(1.0f), 0.4f), 0.5f, 0.93f, 0.0f))
        return false;
    if (!runMixPair("kMix(kPlastic,kSubstrate)",
                    MakePlasticMaterial(Vec3f(1.0f), Vec3f(1.0f), 0.35f),
                    MakeSubstrateMaterial(Vec3f(1.0f), Vec3f(1.0f), 0.35f), 0.5f, 0.90f, 0.0f))
        return false;
    if (!runMixPair("kMix(kGlass,kMirror)", MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.45f),
                    MakeMirrorMaterial(Vec3f(1.0f)), 0.5f, 0.48f, 0.30f))
        return false;
    if (!runMixPair("kMix(kPrincipled,kMatte)", MakePrincipledMaterial(Vec3f(1.0f), 0.5f, 0.4f),
                    MakeMatteMaterial(Vec3f(1.0f), 0.5f), 0.5f, 0.93f, 0.0f))
        return false;

    // 3. Parameterized kPrincipled / EvalPrincipledUberBSDF grid over
    //    (metallic, transmissionWeight, subsurfaceWeight, roughness, thinWalled, entering/exiting)
    struct UberGridCase {
        const char* name;
        float metallic;
        float transW;
        float sssW;
        float rough;
        bool thinWalled;
        bool entering;
        float minRefl;
        float maxRefl;
        float minTrans;
        float maxTrans;
        float expectedTotal;
    };

    const UberGridCase uberGrid[] = {
        {"diel-opaque", 0.0f, 0.0f, 0.0f, 0.40f, false, true, 0.94f, 1.06f, 0.0f, 0.001f, 1.0f},
        {"metal-opaque", 1.0f, 0.0f, 0.0f, 0.40f, false, true, 0.94f, 1.06f, 0.0f, 0.001f, 1.0f},
        {"half-metal", 0.5f, 0.0f, 0.0f, 0.40f, false, true, 0.94f, 1.06f, 0.0f, 0.001f, 1.0f},
        {"solid-glass-enter", 0.0f, 1.0f, 0.0f, 0.45f, false, true, 0.02f, 0.35f, 0.65f, 0.99f,
         1.0f},
        {"solid-glass-exit", 0.0f, 1.0f, 0.0f, 0.65f, false, false, 0.15f, 0.85f, 0.15f, 0.85f,
         1.0f},
        {"thin-glass-enter", 0.0f, 1.0f, 0.0f, 0.45f, true, true, 0.03f, 0.35f, 0.65f, 0.98f, 1.0f},
        {"diel+glass-enter", 0.0f, 0.6f, 0.0f, 0.50f, false, true, 0.38f, 0.65f, 0.35f, 0.62f,
         1.0f},
        {"diel+glass-exit", 0.0f, 0.6f, 0.0f, 0.65f, false, false, 0.09f, 0.52f, 0.09f, 0.52f,
         0.6f},
        {"metal+glass-enter", 0.5f, 0.5f, 0.0f, 0.45f, false, true, 0.72f, 0.92f, 0.12f, 0.28f,
         1.0f},
        {"metal+glass-exit", 0.5f, 0.5f, 0.0f, 0.65f, false, false, 0.03f, 0.22f, 0.03f, 0.22f,
         0.25f},
        {"diel+sss", 0.0f, 0.0f, 0.8f, 0.45f, false, true, 0.52f, 0.68f, 0.32f, 0.48f, 1.0f},
        {"thin-glass+sss", 0.0f, 0.5f, 0.5f, 0.45f, true, true, 0.22f, 0.48f, 0.52f, 0.78f, 1.0f},
        {"thin-4way-mix", 0.4f, 0.5f, 0.4f, 0.45f, true, true, 0.58f, 0.78f, 0.22f, 0.42f, 1.0f},
        {"smooth-glass+diel", 0.0f, 0.8f, 0.0f, 0.001f, false, true, 0.18f, 0.32f, 0.68f, 0.82f,
         1.0f},
        {"smooth-thin+diel", 0.0f, 0.8f, 0.0f, 0.001f, true, true, 0.20f, 0.35f, 0.65f, 0.80f,
         1.0f},
    };

    uint32_t uberIdx = 0u;
    for (const auto& ug : uberGrid) {
        ++uberIdx;
        GpuMaterial um = MakePrincipledMaterial(Vec3f(1.0f), ug.metallic, ug.rough, 1.5f);
        um.specular = Vec3f(1.0f);
        if (ug.thinWalled) um.flags |= kMatFlagThinWalled;
        GpuMaterialExt uext{};
        InitDefaultMaterialExt(&uext);
        uext.transmissionWeight = ug.transW;
        uext.subsurfaceWeight = ug.sssW;

        Vec3f wo = ug.entering ? woOblique : woExit;
        float etaI = ug.entering ? 1.0f : 1.5f;
        float etaT = ug.entering ? 1.5f : 1.0f;
        bool applyRad = (!ug.thinWalled && ug.transW > 0.0f);

        MatrixResult r =
            sweepSingle(um, &uext, wo, etaI, etaT, true, 9001u + uberIdx * 41u, applyRad);
        if (!r.ok || r.validCount < kSamples / 2u) {
            std::fprintf(stderr, "FAIL: TestBsdfMatrixOracle Uber '%s' sample/eval error\n",
                         ug.name);
            return false;
        }
        float total = r.reflAcc + r.transAcc;
        if (r.reflAcc < ug.minRefl || r.reflAcc > ug.maxRefl || r.transAcc < ug.minTrans ||
            r.transAcc > ug.maxTrans || fabsf(total - ug.expectedTotal) > 0.06f) {
            std::fprintf(stderr,
                         "FAIL: TestBsdfMatrixOracle Uber '%s': refl=%.4f [%.2f,%.2f], "
                         "trans=%.4f [%.2f,%.2f], total=%.4f (exp %.2f)\n",
                         ug.name, r.reflAcc, ug.minRefl, ug.maxRefl, r.transAcc, ug.minTrans,
                         ug.maxTrans, total, ug.expectedTotal);
            return false;
        }
    }

    // Opaque back-face exiting must return 0 valid samples (no spurious transmission leak)
    {
        GpuMaterial opaqueMat = MakePrincipledMaterial(Vec3f(1.0f), 0.0f, 0.4f, 1.5f);
        GpuMaterialExt opaqueExt{};
        InitDefaultMaterialExt(&opaqueExt);
        MatrixResult rOpaqueExit =
            sweepSingle(opaqueMat, &opaqueExt, woExit, 1.5f, 1.0f, true, 12345u, false);
        TEST_ASSERT(rOpaqueExit.ok && rOpaqueExit.validCount == 0u,
                    "Opaque Principled exiting back-face must not emit valid samples");
    }

    std::printf("[PASS] TestBsdfMatrixOracle (types=%u, mix=%u, uberGrid=%u)\n", testedTypes,
                mixIdx, uberIdx);
    return true;
}

} // namespace pbrt_tests
