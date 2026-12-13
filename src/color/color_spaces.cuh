#pragma once

#include "core/math.cuh"

#include <cmath>
#include <cstdint>

namespace pbrt {

enum class ColorSpace : uint32_t {
    kLinearSRGB = 0u,
    kACEScg = 1u,
    kRec2020 = 2u,
    kDisplayP3 = 3u,
};

enum class AgXLook : uint32_t {
    kNone = 0u,
    kPunchy = 1u,
    kGolden = 2u,
};

enum class LutShaperMode : uint32_t {
    kLinear = 0u,
    kLog2Ev = 1u,
};

enum class LutStage : uint32_t {
    kNone = 0u,
    kSceneToDisplayOcio = 1u,
    kPostTonemapDisplayLut = 2u,
};

struct ColorSpaceChromaticities {
    float rX = 0.6400f;
    float rY = 0.3300f;
    float gX = 0.3000f;
    float gY = 0.6000f;
    float bX = 0.1500f;
    float bY = 0.0600f;
    float wX = 0.3127f;
    float wY = 0.3290f;
};

struct Mat3f {
    float m[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
};

PBRT_HD constexpr Mat3f IdentityMat3f() {
    return Mat3f{{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f}};
}

PBRT_HD Vec3f MulMat3f(const Mat3f& a, Vec3f v) {
    return Vec3f(a.m[0] * v.x + a.m[1] * v.y + a.m[2] * v.z,
                 a.m[3] * v.x + a.m[4] * v.y + a.m[5] * v.z,
                 a.m[6] * v.x + a.m[7] * v.y + a.m[8] * v.z);
}

PBRT_HD Mat3f MulMat3f(const Mat3f& a, const Mat3f& b) {
    Mat3f out{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out.m[r * 3 + c] = a.m[r * 3 + 0] * b.m[0 * 3 + c] + a.m[r * 3 + 1] * b.m[1 * 3 + c] +
                               a.m[r * 3 + 2] * b.m[2 * 3 + c];
        }
    }
    return out;
}

PBRT_HD Mat3f InvertMat3f(const Mat3f& a) {
    float c00 = a.m[4] * a.m[8] - a.m[5] * a.m[7];
    float c01 = a.m[5] * a.m[6] - a.m[3] * a.m[8];
    float c02 = a.m[3] * a.m[7] - a.m[4] * a.m[6];
    float det = a.m[0] * c00 + a.m[1] * c01 + a.m[2] * c02;
    if (fabsf(det) < 1e-12f || !isfinite(det)) {
        return IdentityMat3f();
    }
    float invDet = 1.0f / det;
    Mat3f inv{};
    inv.m[0] = c00 * invDet;
    inv.m[1] = (a.m[2] * a.m[7] - a.m[1] * a.m[8]) * invDet;
    inv.m[2] = (a.m[1] * a.m[5] - a.m[2] * a.m[4]) * invDet;
    inv.m[3] = c01 * invDet;
    inv.m[4] = (a.m[0] * a.m[8] - a.m[2] * a.m[6]) * invDet;
    inv.m[5] = (a.m[2] * a.m[3] - a.m[0] * a.m[5]) * invDet;
    inv.m[6] = c02 * invDet;
    inv.m[7] = (a.m[1] * a.m[6] - a.m[0] * a.m[7]) * invDet;
    inv.m[8] = (a.m[0] * a.m[4] - a.m[1] * a.m[3]) * invDet;
    return inv;
}

PBRT_HD constexpr ColorSpaceChromaticities GetColorSpaceChromaticities(ColorSpace space) {
    switch (space) {
    case ColorSpace::kACEScg:
        return {0.7130f, 0.2930f, 0.1650f, 0.8300f, 0.1280f, 0.0440f, 0.32168f, 0.33767f};
    case ColorSpace::kRec2020:
        return {0.7080f, 0.2920f, 0.1700f, 0.7970f, 0.1310f, 0.0460f, 0.3127f, 0.3290f};
    case ColorSpace::kDisplayP3:
        return {0.6800f, 0.3200f, 0.2650f, 0.6900f, 0.1500f, 0.0600f, 0.3127f, 0.3290f};
    case ColorSpace::kLinearSRGB:
    default:
        return {0.6400f, 0.3300f, 0.3000f, 0.6000f, 0.1500f, 0.0600f, 0.3127f, 0.3290f};
    }
}

inline constexpr Mat3f kLinearSRGBToACEScgBradford{{0.61309740f, 0.33952315f, 0.04737945f,
                                                    0.07019372f, 0.91635388f, 0.01345240f,
                                                    0.02061559f, 0.10956977f, 0.86981463f}};
inline constexpr Mat3f kLinearSRGBToRec2020{{0.62740390f, 0.32928304f, 0.04331307f, 0.06909729f,
                                             0.91954040f, 0.01136232f, 0.01639144f, 0.08801331f,
                                             0.89559525f}};
inline constexpr Mat3f kLinearSRGBToDisplayP3{{0.82246197f, 0.17753803f, 0.00000000f, 0.03319420f,
                                               0.96680580f, 0.00000000f, 0.01708263f, 0.07239744f,
                                               0.91051993f}};
inline constexpr Mat3f kACEScgToLinearSRGBBradford{{1.70505099f, -0.62179212f, -0.08325887f,
                                                    -0.13025642f, 1.14080474f, -0.01054832f,
                                                    -0.02400336f, -0.12896898f, 1.15297233f}};
inline constexpr Mat3f kRec2020ToLinearSRGB{{1.66049100f, -0.58764114f, -0.07284986f, -0.12455047f,
                                             1.13289990f, -0.00834942f, -0.01815076f, -0.10057890f,
                                             1.11872966f}};
inline constexpr Mat3f kDisplayP3ToLinearSRGB{{1.22494018f, -0.22494018f, 0.00000000f, -0.04205695f,
                                               1.04205695f, 0.00000000f, -0.01963755f, -0.07863605f,
                                               1.09827360f}};

PBRT_HD constexpr Mat3f GetLinearSRGBToSpaceMatrix(ColorSpace space) {
    switch (space) {
    case ColorSpace::kACEScg:
        return kLinearSRGBToACEScgBradford;
    case ColorSpace::kRec2020:
        return kLinearSRGBToRec2020;
    case ColorSpace::kDisplayP3:
        return kLinearSRGBToDisplayP3;
    case ColorSpace::kLinearSRGB:
    default:
        return IdentityMat3f();
    }
}

PBRT_HD constexpr Mat3f GetSpaceToLinearSRGBMatrix(ColorSpace space) {
    switch (space) {
    case ColorSpace::kACEScg:
        return kACEScgToLinearSRGBBradford;
    case ColorSpace::kRec2020:
        return kRec2020ToLinearSRGB;
    case ColorSpace::kDisplayP3:
        return kDisplayP3ToLinearSRGB;
    case ColorSpace::kLinearSRGB:
    default:
        return IdentityMat3f();
    }
}

PBRT_HD float LinearToRec2020(float c) {
    c = Clamp(c, 0.0f, 1.0f);
    constexpr float kAlpha = 1.09929683f;
    constexpr float kBeta = 0.01805397f;
    return (c < kBeta) ? (4.5f * c) : (kAlpha * powf(c, 0.45f) - (kAlpha - 1.0f));
}

PBRT_HD Vec3f LinearToDisplayTransfer(Vec3f c, ColorSpace displaySpace) {
    if (displaySpace == ColorSpace::kRec2020) {
        return Vec3f(LinearToRec2020(c.x), LinearToRec2020(c.y), LinearToRec2020(c.z));
    }
    return Vec3f(LinearToSRGB(c.x), LinearToSRGB(c.y), LinearToSRGB(c.z));
}

PBRT_HD Vec3f EvalACESFitted(Vec3f x) {
    x = Max(x, Vec3f(0.0f));
    Vec3f a = x * (x + Vec3f(0.0245786f)) - Vec3f(0.000090537f);
    Vec3f b = x * (0.983729f * x + Vec3f(0.4329510f)) + Vec3f(0.238081f);
    return ClampVec(a / b, 0.0f, 1.0f);
}

PBRT_HD Vec3f AgxDefaultContrastApprox(Vec3f x) {
    Vec3f x2 = x * x;
    Vec3f x4 = x2 * x2;
    return 15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4 - 6.868f * x2 * x + 0.4298f * x2 +
           0.1191f * x - Vec3f(0.00232f);
}

PBRT_HD Vec3f ApplyAgXLook(Vec3f sig, AgXLook look) {
    if (look == AgXLook::kNone) {
        return sig;
    }
    Vec3f slope(1.0f, 1.0f, 1.0f);
    Vec3f power(1.0f, 1.0f, 1.0f);
    float sat = 1.0f;
    if (look == AgXLook::kPunchy) {
        power = Vec3f(1.35f, 1.35f, 1.35f);
        sat = 1.4f;
    } else if (look == AgXLook::kGolden) {
        slope = Vec3f(1.0f, 0.9f, 0.5f);
        power = Vec3f(0.8f, 0.8f, 0.8f);
        sat = 0.8f;
    }
    Vec3f v = Max(sig * slope, Vec3f(0.0f));
    v = Vec3f(powf(v.x, power.x), powf(v.y, power.y), powf(v.z, power.z));
    float luma = 0.2126f * v.x + 0.7152f * v.y + 0.0722f * v.z;
    return Vec3f(luma) + sat * (v - Vec3f(luma));
}

PBRT_HD Vec3f EvalAgXTonemap(Vec3f c, AgXLook look = AgXLook::kNone) {
    Vec3f v = Max(c, Vec3f(0.0f));
    Vec3f inset(0.84247906f * v.x + 0.07843360f * v.y + 0.07922375f * v.z,
                0.04232824f * v.x + 0.87846864f * v.y + 0.07916613f * v.z,
                0.04237565f * v.x + 0.07843360f * v.y + 0.87914297f * v.z);
    constexpr float kMinEv = -12.47393f;
    constexpr float kMaxEv = 4.026069f;
    Vec3f logV(Clamp((log2f(fmaxf(1e-10f, inset.x)) - kMinEv) / (kMaxEv - kMinEv), 0.0f, 1.0f),
               Clamp((log2f(fmaxf(1e-10f, inset.y)) - kMinEv) / (kMaxEv - kMinEv), 0.0f, 1.0f),
               Clamp((log2f(fmaxf(1e-10f, inset.z)) - kMinEv) / (kMaxEv - kMinEv), 0.0f, 1.0f));
    Vec3f sig = AgxDefaultContrastApprox(logV);
    sig = ApplyAgXLook(sig, look);
    Vec3f outset(1.19687900f * sig.x - 0.09802088f * sig.y - 0.09902974f * sig.z,
                 -0.05289685f * sig.x + 1.15190313f * sig.y - 0.09896118f * sig.z,
                 -0.05297164f * sig.x - 0.09804345f * sig.y + 1.15107367f * sig.z);
    outset = ClampVec(outset, 0.0f, 1.0f);
    return Vec3f(powf(outset.x, 2.2f), powf(outset.y, 2.2f), powf(outset.z, 2.2f));
}

PBRT_HD Vec3f EvalPBRNeutralTonemap(Vec3f col) {
    col = Max(col, Vec3f(0.0f));
    constexpr float kStartComp = 0.76f;
    constexpr float kDesat = 0.15f;
    float x = fminf(col.x, fminf(col.y, col.z));
    float offset = (x < 0.08f) ? (x - 6.25f * x * x) : 0.04f;
    col -= Vec3f(offset);
    float peak = fmaxf(col.x, fmaxf(col.y, col.z));
    if (peak >= kStartComp) {
        constexpr float d = 1.0f - kStartComp;
        float newPeak = 1.0f - (d * d) / (peak + d - kStartComp);
        col *= newPeak / fmaxf(1e-6f, peak);
        float g = 1.0f - 1.0f / (kDesat * (peak - newPeak) + 1.0f);
        col = Lerp(g, col, Vec3f(newPeak));
    }
    return ClampVec(col, 0.0f, 1.0f);
}

namespace color_detail {

PBRT_HD Vec2f PlanckianTempToCieXY(float tempK) {
    float t = Clamp(tempK, 2000.0f, 15000.0f);
    float invT = 1000.0f / t;
    float invT2 = invT * invT;
    float invT3 = invT2 * invT;
    float x = 0.0f;
    if (t <= 4000.0f) {
        x = -0.2661239f * invT3 - 0.2343589f * invT2 + 0.8776956f * invT + 0.179910f;
    } else {
        x = -3.0258469f * invT3 + 2.1070379f * invT2 + 0.2226347f * invT + 0.240390f;
    }
    float x2 = x * x;
    float x3 = x2 * x;
    float y = 0.0f;
    if (t <= 2222.0f) {
        y = -1.1063814f * x3 - 1.34811020f * x2 + 2.18555832f * x - 0.20219683f;
    } else if (t <= 4000.0f) {
        y = -0.9549476f * x3 - 1.37418593f * x2 + 2.09137015f * x - 0.16748867f;
    } else {
        y = 3.0817580f * x3 - 5.87338670f * x2 + 3.75112997f * x - 0.37001483f;
    }
    return Vec2f(x, y);
}

PBRT_HD Vec2f CieXYToUCS1960UV(Vec2f xy) {
    float denom = fmaxf(1e-6f, -2.0f * xy.x + 12.0f * xy.y + 3.0f);
    return Vec2f((4.0f * xy.x) / denom, (6.0f * xy.y) / denom);
}

PBRT_HD Vec2f UCS1960UVToCieXY(Vec2f uv) {
    float denom = fmaxf(1e-6f, 2.0f * uv.x - 8.0f * uv.y + 4.0f);
    return Vec2f((3.0f * uv.x) / denom, (2.0f * uv.y) / denom);
}

PBRT_HD Vec3f CieXYToXYZ(Vec2f xy) {
    float ySafe = fmaxf(1e-4f, xy.y);
    return Vec3f(xy.x / ySafe, 1.0f, (1.0f - xy.x - xy.y) / ySafe);
}

PBRT_HD Vec2f TempTintToCieXY(float tempK, float tint) {
    float t = Clamp(tempK, 2000.0f, 15000.0f);
    Vec2f baseXY = PlanckianTempToCieXY(t);
    if (fabsf(tint) < 1e-5f) {
        return baseXY;
    }
    float t0 = fmaxf(2000.0f, t - 50.0f);
    float t1 = fminf(15000.0f, t + 50.0f);
    Vec2f uv0 = CieXYToUCS1960UV(PlanckianTempToCieXY(t0));
    Vec2f uv1 = CieXYToUCS1960UV(PlanckianTempToCieXY(t1));
    float du = uv1.x - uv0.x;
    float dv = uv1.y - uv0.y;
    float nx = dv;
    float ny = -du;
    float nLen = sqrtf(fmaxf(1e-12f, nx * nx + ny * ny));
    nx /= nLen;
    ny /= nLen;
    if (ny < 0.0f) {
        nx = -nx;
        ny = -ny;
    }
    Vec2f uv = CieXYToUCS1960UV(baseXY);
    float duv = Clamp(tint, -1.0f, 1.0f) * 0.02f;
    Vec2f shifted = UCS1960UVToCieXY(Vec2f(uv.x + nx * duv, uv.y + ny * duv));
    shifted.x = Clamp(shifted.x, 0.05f, 0.75f);
    shifted.y = Clamp(shifted.y, 0.05f, 0.85f);
    if (shifted.x + shifted.y > 0.96f) {
        float scale = 0.96f / (shifted.x + shifted.y);
        shifted.x *= scale;
        shifted.y *= scale;
    }
    return shifted;
}

} // namespace color_detail

struct RGBColorSpace {
    Vec2f r;
    Vec2f g;
    Vec2f b;
    Vec2f w;
    Mat3f toXYZ;
    Mat3f fromXYZ;

    PBRT_HD static RGBColorSpace FromChromaticities(Vec2f rXY, Vec2f gXY, Vec2f bXY, Vec2f wXY) {
        RGBColorSpace cs{};
        cs.r = rXY;
        cs.g = gXY;
        cs.b = bXY;
        cs.w = wXY;

        Vec3f rXYZ = color_detail::CieXYToXYZ(rXY);
        Vec3f gXYZ = color_detail::CieXYToXYZ(gXY);
        Vec3f bXYZ = color_detail::CieXYToXYZ(bXY);
        Vec3f wXYZ = color_detail::CieXYToXYZ(wXY);

        Mat3f primaries{{rXYZ.x, gXYZ.x, bXYZ.x, rXYZ.y, gXYZ.y, bXYZ.y, rXYZ.z, gXYZ.z, bXYZ.z}};
        Mat3f invPrimaries = InvertMat3f(primaries);
        Vec3f s = MulMat3f(invPrimaries, wXYZ);

        cs.toXYZ = Mat3f{{s.x * rXYZ.x, s.y * gXYZ.x, s.z * bXYZ.x, s.x * rXYZ.y, s.y * gXYZ.y,
                          s.z * bXYZ.y, s.x * rXYZ.z, s.y * gXYZ.z, s.z * bXYZ.z}};
        cs.fromXYZ = InvertMat3f(cs.toXYZ);
        return cs;
    }

    PBRT_HD static RGBColorSpace FromEnum(ColorSpace space) {
        ColorSpaceChromaticities c = GetColorSpaceChromaticities(space);
        return FromChromaticities(Vec2f(c.rX, c.rY), Vec2f(c.gX, c.gY), Vec2f(c.bX, c.bY),
                                  Vec2f(c.wX, c.wY));
    }

    PBRT_HD static RGBColorSpace sRGB() { return FromEnum(ColorSpace::kLinearSRGB); }
    PBRT_HD static RGBColorSpace ACEScg() { return FromEnum(ColorSpace::kACEScg); }
    PBRT_HD static RGBColorSpace Rec2020() { return FromEnum(ColorSpace::kRec2020); }
    PBRT_HD static RGBColorSpace DisplayP3() { return FromEnum(ColorSpace::kDisplayP3); }

    PBRT_HD Vec3f ToXYZ(Vec3f rgb) const { return MulMat3f(toXYZ, rgb); }
    PBRT_HD Vec3f FromXYZ(Vec3f xyz) const { return MulMat3f(fromXYZ, xyz); }

    PBRT_HD float Luminance(Vec3f rgb) const {
        return toXYZ.m[3] * rgb.x + toXYZ.m[4] * rgb.y + toXYZ.m[5] * rgb.z;
    }

    PBRT_HD Vec3f ConvertRGBTo(Vec3f rgb, const RGBColorSpace& dst) const {
        Vec3f xyz = ToXYZ(rgb);
        if (fabsf(w.x - dst.w.x) > 1e-6f || fabsf(w.y - dst.w.y) > 1e-6f) {
            constexpr Mat3f kBradford{{0.89510000f, 0.26640000f, -0.16140000f, -0.75020000f,
                                       1.71350000f, 0.03670000f, 0.03890000f, -0.06850000f,
                                       1.02960000f}};
            constexpr Mat3f kBradfordInv{{0.98699291f, -0.14705426f, 0.15996265f, 0.43230527f,
                                          0.51836027f, 0.04929123f, -0.00852866f, 0.04004282f,
                                          0.96848670f}};
            Vec3f lmsSrc = MulMat3f(kBradford, color_detail::CieXYToXYZ(w));
            Vec3f lmsDst = MulMat3f(kBradford, color_detail::CieXYToXYZ(dst.w));
            Vec3f lms = MulMat3f(kBradford, xyz);
            lms.x *= lmsDst.x / fmaxf(1e-6f, lmsSrc.x);
            lms.y *= lmsDst.y / fmaxf(1e-6f, lmsSrc.y);
            lms.z *= lmsDst.z / fmaxf(1e-6f, lmsSrc.z);
            xyz = MulMat3f(kBradfordInv, lms);
        }
        return dst.FromXYZ(xyz);
    }
};

// Photography camera white-balance matrix in linear sRGB using Bradford von Kries adaptation.
// Setting tempK > 6500K assumes a cooler illuminant and warms the image (higher R/B);
// setting tempK < 6500K assumes a warmer illuminant and cools the image (lower R/B).
// Positive tint shifts toward magenta (lower G relative to R/B); negative tint shifts toward green.
PBRT_HD Mat3f BuildWhiteBalanceMatrix(float tempK, float tint) {
    if (fabsf(tempK - 6500.0f) < 1e-3f && fabsf(tint) < 1e-5f) {
        return IdentityMat3f();
    }

    constexpr Mat3f kSRGBToXYZ{{0.41239080f, 0.35758434f, 0.18048079f, 0.21263901f, 0.71516868f,
                                0.07219232f, 0.01933082f, 0.11919478f, 0.95053215f}};
    constexpr Mat3f kXYZToSRGB{{3.24096994f, -1.53738318f, -0.49861076f, -0.96924364f, 1.87596750f,
                                0.04155506f, 0.05563008f, -0.20397696f, 1.05697151f}};
    constexpr Mat3f kBradford{{0.89510000f, 0.26640000f, -0.16140000f, -0.75020000f, 1.71350000f,
                               0.03670000f, 0.03890000f, -0.06850000f, 1.02960000f}};
    constexpr Mat3f kBradfordInv{{0.98699291f, -0.14705426f, 0.15996265f, 0.43230527f, 0.51836027f,
                                  0.04929123f, -0.00852866f, 0.04004282f, 0.96848670f}};

    Vec3f refXYZ = color_detail::CieXYToXYZ(color_detail::PlanckianTempToCieXY(6500.0f));
    Vec3f srcXYZ = color_detail::CieXYToXYZ(color_detail::TempTintToCieXY(tempK, tint));
    Vec3f lmsRef = MulMat3f(kBradford, refXYZ);
    Vec3f lmsSrc = MulMat3f(kBradford, srcXYZ);

    float sx = Clamp(lmsRef.x / fmaxf(0.05f, lmsSrc.x), 0.1f, 10.0f);
    float sy = Clamp(lmsRef.y / fmaxf(0.05f, lmsSrc.y), 0.1f, 10.0f);
    float sz = Clamp(lmsRef.z / fmaxf(0.05f, lmsSrc.z), 0.1f, 10.0f);
    Mat3f diag{{sx, 0.0f, 0.0f, 0.0f, sy, 0.0f, 0.0f, 0.0f, sz}};

    Mat3f adaptXYZ = MulMat3f(kBradfordInv, MulMat3f(diag, kBradford));
    return MulMat3f(kXYZToSRGB, MulMat3f(adaptXYZ, kSRGBToXYZ));
}

PBRT_HD Vec3f ApplyColorGrading(Vec3f c, const Mat3f& wbMat, bool applyWb, float contrast,
                                float saturation, Vec3f lift, Vec3f gamma, Vec3f gain,
                                float hueShiftDeg) {
    if (!IsFinite(c)) {
        c = Vec3f(isfinite(c.x) ? c.x : 0.0f, isfinite(c.y) ? c.y : 0.0f,
                  isfinite(c.z) ? c.z : 0.0f);
    }
    if (applyWb) {
        c = MulMat3f(wbMat, c);
    }

    c = c * gain + lift;

    bool applyGamma = (fabsf(gamma.x - 1.0f) > 1e-5f) || (fabsf(gamma.y - 1.0f) > 1e-5f) ||
                      (fabsf(gamma.z - 1.0f) > 1e-5f);
    if (applyGamma) {
        Vec3f safeC = Max(c, Vec3f(0.0f));
        float invGx = 1.0f / Clamp(gamma.x, 0.05f, 10.0f);
        float invGy = 1.0f / Clamp(gamma.y, 0.05f, 10.0f);
        float invGz = 1.0f / Clamp(gamma.z, 0.05f, 10.0f);
        c = Vec3f(powf(safeC.x, invGx), powf(safeC.y, invGy), powf(safeC.z, invGz));
    }

    if (fabsf(contrast - 1.0f) > 1e-5f) {
        constexpr float kPivot = 0.18f;
        float safeContrast = Clamp(contrast, 0.05f, 10.0f);
        Vec3f safeC = Max(c, Vec3f(0.0f));
        c = Vec3f(kPivot * powf(safeC.x / kPivot, safeContrast),
                  kPivot * powf(safeC.y / kPivot, safeContrast),
                  kPivot * powf(safeC.z / kPivot, safeContrast));
    }

    if (fabsf(hueShiftDeg) > 1e-5f) {
        float rad = Radians(hueShiftDeg);
        float cosA = cosf(rad);
        float sinA = sinf(rad);
        constexpr float kInvSqrt3 = 0.57735027f;
        Vec3f k(kInvSqrt3, kInvSqrt3, kInvSqrt3);
        c = c * cosA + Cross(k, c) * sinA + k * (Dot(k, c) * (1.0f - cosA));
    }

    if (fabsf(saturation - 1.0f) > 1e-5f) {
        float luma = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
        c = Vec3f(luma) + saturation * (c - Vec3f(luma));
    }

    if (!IsFinite(c)) {
        c = Vec3f(isfinite(c.x) ? c.x : 0.0f, isfinite(c.y) ? c.y : 0.0f,
                  isfinite(c.z) ? c.z : 0.0f);
    }
    return Max(c, Vec3f(0.0f));
}

PBRT_HD float EncodeLutCoordinate(float v, float domainMin, float domainMax, LutShaperMode mode) {
    float invSpan = 1.0f / fmaxf(1e-6f, domainMax - domainMin);
    if (mode == LutShaperMode::kLog2Ev) {
        float ev = log2f(fmaxf(v, 1e-10f));
        return Clamp((ev - domainMin) * invSpan, 0.0f, 1.0f);
    }
    return Clamp((v - domainMin) * invSpan, 0.0f, 1.0f);
}

PBRT_HD float DecodeLutCoordinate(float u, float domainMin, float domainMax, LutShaperMode mode) {
    float x = domainMin + Clamp(u, 0.0f, 1.0f) * (domainMax - domainMin);
    if (mode == LutShaperMode::kLog2Ev) {
        return exp2f(x);
    }
    return x;
}

PBRT_HD float LutCoordToTex3DCoord(float u, uint32_t size) {
    if (size <= 1u) return 0.5f;
    float n = static_cast<float>(size);
    return (Clamp(u, 0.0f, 1.0f) * (n - 1.0f) + 0.5f) / n;
}

PBRT_HD Vec3f FetchLut3DTexel(const float* rgbaData, uint32_t size, uint32_t r, uint32_t g,
                              uint32_t b) {
    size_t idx = ((static_cast<size_t>(b) * size + g) * size + r) * 4u;
    return Vec3f(rgbaData[idx + 0u], rgbaData[idx + 1u], rgbaData[idx + 2u]);
}

PBRT_HD Vec3f SampleLut3DHost(const float* rgbaData, uint32_t size, Vec3f rgb, float domainMin,
                              float domainMax, LutShaperMode mode) {
    if (rgbaData == nullptr || size < 2u) {
        return rgb;
    }
    float uR = EncodeLutCoordinate(rgb.x, domainMin, domainMax, mode);
    float uG = EncodeLutCoordinate(rgb.y, domainMin, domainMax, mode);
    float uB = EncodeLutCoordinate(rgb.z, domainMin, domainMax, mode);

    float maxIdx = static_cast<float>(size - 1u);
    float fR = uR * maxIdx;
    float fG = uG * maxIdx;
    float fB = uB * maxIdx;

    uint32_t r0 = static_cast<uint32_t>(floorf(fR));
    uint32_t g0 = static_cast<uint32_t>(floorf(fG));
    uint32_t b0 = static_cast<uint32_t>(floorf(fB));
    uint32_t r1 = (r0 + 1u < size) ? (r0 + 1u) : (size - 1u);
    uint32_t g1 = (g0 + 1u < size) ? (g0 + 1u) : (size - 1u);
    uint32_t b1 = (b0 + 1u < size) ? (b0 + 1u) : (size - 1u);

    float tR = fR - static_cast<float>(r0);
    float tG = fG - static_cast<float>(g0);
    float tB = fB - static_cast<float>(b0);

    Vec3f c000 = FetchLut3DTexel(rgbaData, size, r0, g0, b0);
    Vec3f c100 = FetchLut3DTexel(rgbaData, size, r1, g0, b0);
    Vec3f c010 = FetchLut3DTexel(rgbaData, size, r0, g1, b0);
    Vec3f c110 = FetchLut3DTexel(rgbaData, size, r1, g1, b0);
    Vec3f c001 = FetchLut3DTexel(rgbaData, size, r0, g0, b1);
    Vec3f c101 = FetchLut3DTexel(rgbaData, size, r1, g0, b1);
    Vec3f c011 = FetchLut3DTexel(rgbaData, size, r0, g1, b1);
    Vec3f c111 = FetchLut3DTexel(rgbaData, size, r1, g1, b1);

    Vec3f c00 = Lerp(tR, c000, c100);
    Vec3f c10 = Lerp(tR, c010, c110);
    Vec3f c01 = Lerp(tR, c001, c101);
    Vec3f c11 = Lerp(tR, c011, c111);

    Vec3f c0 = Lerp(tG, c00, c10);
    Vec3f c1 = Lerp(tG, c01, c11);
    return Lerp(tB, c0, c1);
}

} // namespace pbrt
