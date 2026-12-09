#pragma once

#include "core/math.cuh"
#include "materials/microfacet.cuh"
#include "materials/p2_luts.cuh"
#include "sampling/distributions.cuh"

namespace pbrt {

#if defined(__CUDA_ARCH__)
#define PBRT_THINFILM_NOINLINE __device__ __noinline__
#else
#define PBRT_THINFILM_NOINLINE inline
#endif

// Conty Estevez & Kulla (2017) Charlie Microfiber Sheen NDF & Shadowing
PBRT_HD float CharlieL(float x, float r) {
    float rClamp = Clamp(r, 0.01f, 1.0f);
    float invR2 = (1.0f - rClamp) * (1.0f - rClamp);
    float a = Lerp(invR2, 21.5473f, 25.3245f);
    float b = Lerp(invR2, 3.82987f, 3.32435f);
    float c = Lerp(invR2, 0.19823f, 0.16801f);
    float d = Lerp(invR2, -1.97760f, -1.27393f);
    float e = Lerp(invR2, -4.32054f, -4.85967f);
    return a / (1.0f + b * powf(fmaxf(1e-4f, x), c)) + d * x + e;
}

PBRT_HD float CharlieLambda(float cosTheta, float r) {
    float c = Clamp(cosTheta, 1e-4f, 1.0f);
    return (c < 0.5f) ? expf(CharlieL(c, r))
                      : expf(2.0f * CharlieL(0.5f, r) - CharlieL(1.0f - c, r));
}

PBRT_HD float CharlieG(float cosO, float cosI, float r) {
    return 1.0f / (1.0f + CharlieLambda(cosO, r) + CharlieLambda(cosI, r));
}

PBRT_THINFILM_NOINLINE Vec3f EvalCharlieSheen(const Vec3f& sheenColor, float sheenRough,
                                              const Vec3f& wo, const Vec3f& wi) {
    if (wo.z <= 1e-4f || wi.z <= 1e-4f) return Vec3f(0.0f);
    Vec3f wh = wo + wi;
    float len2 = LengthSquared(wh);
    if (len2 <= 1e-12f) return Vec3f(0.0f);
    wh = wh / sqrtf(len2);

    float r = Clamp(sheenRough, 0.02f, 1.0f);
    float invR = 1.0f / r;
    float sin2 = fmaxf(0.0f, 1.0f - wh.z * wh.z);
    float ndf = (2.0f + invR) * powf(fmaxf(1e-6f, sin2), 0.5f * invR) / (2.0f * kPi);
    float G = CharlieG(wo.z, wi.z, r);
    return sheenColor * (ndf * G / (4.0f * wo.z * wi.z));
}

PBRT_THINFILM_NOINLINE float SheenDirectionalAlbedo(float cosTheta, float r) {
    // Smooth analytical fit for Charlie hemispherical directional albedo
    float c = 1.0f - Clamp(cosTheta, 0.0f, 1.0f);
    float c2 = c * c;
    float base = 0.08f + 0.35f * r;
    return Clamp(base + (1.0f - base) * (c2 * c), 0.0f, 0.98f);
}

// Belcour & Barla (2017) "A Practical Extension to Microfacet Theory for the Modeling of Varying
// Iridescence"
PBRT_HD Vec3f EvalSensitivity(float opdNm, float shift) {
    float phase = 2.0f * kPi * opdNm * 1e-9f; // opd in meters (Belcour & Barla 2017)
    const Vec3f val(5.4856e-13f, 4.4201e-13f, 5.2481e-13f);
    const Vec3f pos(1.6810e+06f, 1.7953e+06f, 2.2084e+06f);
    const Vec3f var(4.3278e+09f, 9.3046e+09f, 6.6121e+09f);

    Vec3f xyz(val.x * sqrtf(2.0f * kPi * var.x) * cosf(pos.x * phase + shift) *
                  expf(-var.x * phase * phase),
              val.y * sqrtf(2.0f * kPi * var.y) * cosf(pos.y * phase + shift) *
                  expf(-var.y * phase * phase),
              val.z * sqrtf(2.0f * kPi * var.z) * cosf(pos.z * phase + shift) *
                  expf(-var.z * phase * phase));
    xyz.x += 9.7470e-14f * sqrtf(2.0f * kPi * 4.5282e+09f) * cosf(2.2399e+06f * phase + shift) *
             expf(-4.5282e+09f * phase * phase);
    xyz = xyz * (1.0f / 1.0685e-7f);

    // XYZ -> Linear sRGB
    return Vec3f(3.2404542f * xyz.x - 1.5371385f * xyz.y - 0.4985314f * xyz.z,
                 -0.9692660f * xyz.x + 1.8760108f * xyz.y + 0.0415560f * xyz.z,
                 0.0556434f * xyz.x - 0.2040259f * xyz.y + 1.0572252f * xyz.z);
}

PBRT_THINFILM_NOINLINE Vec3f EvalIridescenceFresnel(float cosTheta, float filmIor,
                                                    float thicknessNm, Vec3f baseF0,
                                                    float baseIor = 1.5f) {
    float n2 = fmaxf(1.01f, filmIor);
    float cosTheta1 = Clamp(cosTheta, 0.0f, 1.0f);
    float sinTheta2Sq = (1.0f - cosTheta1 * cosTheta1) / (n2 * n2);
    if (sinTheta2Sq >= 1.0f) return Vec3f(1.0f);
    float cosTheta2 = sqrtf(fmaxf(0.0f, 1.0f - sinTheta2Sq));

    // Optical path difference in nm
    float opd = 2.0f * n2 * thicknessNm * cosTheta2;

    // Air -> Film interface
    float r12 = sqrtf(FresnelDielectric(cosTheta1, 1.0f, n2));
    float t121 = 1.0f - r12 * r12;
    float phi12 = (n2 < 1.0f) ? kPi : 0.0f;
    float phi21 = kPi - phi12;

    // Film -> Base interface (approximate phase shift 0 for dielectrics, pi for conductor-like high
    // F0)
    float r23 = sqrtf(Clamp(MaxComponent(baseF0), 0.0f, 0.999f));
    Vec3f r23v(sqrtf(Clamp(baseF0.x, 0.0f, 0.999f)), sqrtf(Clamp(baseF0.y, 0.0f, 0.999f)),
               sqrtf(Clamp(baseF0.z, 0.0f, 0.999f)));
    (void)r23;
    Vec3f rStar = (t121 * r23v) / Max(Vec3f(1e-4f), Vec3f(1.0f) - r12 * r23v);
    float phi23 = (n2 < baseIor) ? kPi : 0.0f;
    float phiShift = phi21 + phi23;

    Vec3f R = Vec3f(r12 * r12) + rStar * rStar;
    Vec3f c1 = 2.0f * r12 * rStar;
    Vec3f s0 = EvalSensitivity(opd, phiShift);
    Vec3f s1 = EvalSensitivity(2.0f * opd, 2.0f * phiShift);
    // Order m = 1, 2 Airy summation
    Vec3f I = R + c1 * s0 + (rStar * rStar * (r12 * r12)) * s1;
    return ClampVec(I, 0.0f, 1.0f);
}

PBRT_HD float SheenDirectionalAlbedoLtc(const float* sheenLtcLut, float cosTheta, float roughness) {
    if (sheenLtcLut != nullptr) {
        return LookupSheenLtc(sheenLtcLut, cosTheta, roughness).z;
    }
    return SheenDirectionalAlbedo(cosTheta, roughness);
}

PBRT_HD float EvalLtcSheenPdf(const float* sheenLtcLut, float sheenRoughness, const Vec3f& wo,
                              const Vec3f& wi, float* outAlbedo = nullptr,
                              float* outCosFreeRatio = nullptr) {
    if (wo.z <= 1e-5f || wi.z <= 1e-5f) {
        if (outAlbedo != nullptr) *outAlbedo = 0.0f;
        if (outCosFreeRatio != nullptr) *outCosFreeRatio = 0.0f;
        return 0.0f;
    }
    Vec3f p = (sheenLtcLut != nullptr)
                  ? LookupSheenLtc(sheenLtcLut, wo.z, sheenRoughness)
                  : Vec3f(1.0f, 0.0f, SheenDirectionalAlbedo(wo.z, sheenRoughness));
    float aInv = p.x;
    float bInv = p.y;
    if (outAlbedo != nullptr) *outAlbedo = p.z;
    float lenXY2 = wo.x * wo.x + wo.y * wo.y;
    Vec3f T1 = (lenXY2 > 1e-10f) ? Normalize(Vec3f(wo.x, wo.y, 0.0f)) : Vec3f(1.0f, 0.0f, 0.0f);
    Vec3f T2(-T1.y, T1.x, 0.0f);
    float wiX = Dot(wi, T1);
    float wiY = Dot(wi, T2);
    float wiZ = wi.z;
    float tx = aInv * wiX + bInv * wiZ;
    float ty = aInv * wiY;
    float tz = wiZ;
    float l2 = tx * tx + ty * ty + tz * tz;
    if (l2 <= 1e-12f) {
        if (outCosFreeRatio != nullptr) *outCosFreeRatio = 0.0f;
        return 0.0f;
    }
    float ratio = (aInv * aInv) / (kPi * l2 * l2);
    if (outCosFreeRatio != nullptr) *outCosFreeRatio = ratio;
    return ratio * tz;
}

PBRT_HD Vec3f EvalLtcSheen(const float* sheenLtcLut, const Vec3f& sheenColor, float sheenRoughness,
                           const Vec3f& wo, const Vec3f& wi, float* pdfOut = nullptr) {
    float albedo = 0.0f;
    float ratio = 0.0f;
    float pdf = EvalLtcSheenPdf(sheenLtcLut, sheenRoughness, wo, wi, &albedo, &ratio);
    if (pdfOut != nullptr) *pdfOut = pdf;
    if (pdf <= 0.0f) return Vec3f(0.0f);
    return sheenColor * (albedo * ratio);
}

PBRT_THINFILM_NOINLINE Vec3f SampleLtcSheen(const float* sheenLtcLut, float sheenRoughness,
                                            const Vec3f& wo, const Vec2f& u,
                                            float* pdfOut = nullptr) {
    if (pdfOut != nullptr) *pdfOut = 0.0f;
    if (wo.z <= 1e-5f) return Vec3f(0.0f, 0.0f, 1.0f);
    Vec3f p = (sheenLtcLut != nullptr)
                  ? LookupSheenLtc(sheenLtcLut, wo.z, sheenRoughness)
                  : Vec3f(1.0f, 0.0f, SheenDirectionalAlbedo(wo.z, sheenRoughness));
    float aInv = fmaxf(1e-4f, p.x);
    float bInv = p.y;
    Vec3f L = SampleCosineHemisphere(u);
    Vec3f wRot = Normalize(Vec3f((L.x - bInv * L.z) / aInv, L.y / aInv, L.z));
    if (wRot.z <= 1e-5f) return Vec3f(0.0f, 0.0f, 1.0f);
    float lenXY2 = wo.x * wo.x + wo.y * wo.y;
    Vec3f T1 = (lenXY2 > 1e-10f) ? Normalize(Vec3f(wo.x, wo.y, 0.0f)) : Vec3f(1.0f, 0.0f, 0.0f);
    Vec3f T2(-T1.y, T1.x, 0.0f);
    Vec3f wi = Normalize(T1 * wRot.x + T2 * wRot.y + Vec3f(0.0f, 0.0f, wRot.z));
    if (pdfOut != nullptr) {
        *pdfOut = EvalLtcSheenPdf(sheenLtcLut, sheenRoughness, wo, wi, nullptr);
    }
    return wi;
}

#undef PBRT_THINFILM_NOINLINE

} // namespace pbrt
