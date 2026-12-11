#pragma once

#include "core/cuda_check.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

namespace pbrt {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kInvPi = 0.31830988618379067154f;
inline constexpr float kInv2Pi = 0.15915494309189533577f;
inline constexpr float kInv4Pi = 0.07957747154594766788f;
inline constexpr float kPiOver2 = 1.57079632679489661923f;
inline constexpr float kPiOver4 = 0.78539816339744830961f;
inline constexpr float kInfinity = 1e30f;
inline constexpr float kMachineEpsilon = 0.5f * 1.1920929e-7f;

PBRT_HD float Clamp(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}
PBRT_HD float Lerp(float t, float a, float b) {
    return (1.0f - t) * a + t * b;
}
PBRT_HD float Radians(float deg) {
    return deg * (kPi / 180.0f);
}
PBRT_HD float SafeSqrt(float x) {
    return sqrtf(fmaxf(0.0f, x));
}

PBRT_HD float Gamma(int n) {
    float nf = static_cast<float>(n);
    return (nf * kMachineEpsilon) / (1.0f - nf * kMachineEpsilon);
}

PBRT_HD uint32_t FloatToBits(float f) {
    uint32_t ui = 0;
    std::memcpy(&ui, &f, sizeof(float));
    return ui;
}

PBRT_HD float BitsToFloat(uint32_t ui) {
    float f = 0.0f;
    std::memcpy(&f, &ui, sizeof(uint32_t));
    return f;
}

PBRT_HD float NextFloatUp(float v) {
    if (isinf(v) && v > 0.0f) return v;
    if (v == -0.0f) v = 0.0f;
    uint32_t ui = FloatToBits(v);
    if (v >= 0.0f) {
        ++ui;
    } else {
        --ui;
    }
    return BitsToFloat(ui);
}

PBRT_HD float NextFloatDown(float v) {
    if (isinf(v) && v < 0.0f) return v;
    if (v == 0.0f) v = -0.0f;
    uint32_t ui = FloatToBits(v);
    if (v > 0.0f) {
        --ui;
    } else {
        ++ui;
    }
    return BitsToFloat(ui);
}

struct Vec2f {
    float x = 0.0f;
    float y = 0.0f;

    Vec2f() = default;
    PBRT_HD constexpr Vec2f(float xx, float yy) : x(xx), y(yy) {}
    PBRT_HD explicit constexpr Vec2f(float v) : x(v), y(v) {}

    PBRT_HD Vec2f operator+(const Vec2f& o) const { return {x + o.x, y + o.y}; }
    PBRT_HD Vec2f operator-(const Vec2f& o) const { return {x - o.x, y - o.y}; }
    PBRT_HD Vec2f operator*(float s) const { return {x * s, y * s}; }
};
PBRT_HD Vec2f operator*(float s, const Vec2f& v) {
    return v * s;
}

struct Vec3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    Vec3f() = default;
    PBRT_HD constexpr Vec3f(float xx, float yy, float zz) : x(xx), y(yy), z(zz) {}
    PBRT_HD explicit constexpr Vec3f(float v) : x(v), y(v), z(v) {}

    PBRT_HD float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    PBRT_HD float& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }

    PBRT_HD Vec3f operator-() const { return {-x, -y, -z}; }
    PBRT_HD Vec3f operator+(const Vec3f& o) const { return {x + o.x, y + o.y, z + o.z}; }
    PBRT_HD Vec3f operator-(const Vec3f& o) const { return {x - o.x, y - o.y, z - o.z}; }
    PBRT_HD Vec3f operator*(const Vec3f& o) const { return {x * o.x, y * o.y, z * o.z}; }
    PBRT_HD Vec3f operator/(const Vec3f& o) const { return {x / o.x, y / o.y, z / o.z}; }
    PBRT_HD Vec3f operator*(float s) const { return {x * s, y * s, z * s}; }
    PBRT_HD Vec3f operator/(float s) const {
        float inv = 1.0f / s;
        return {x * inv, y * inv, z * inv};
    }

    PBRT_HD Vec3f& operator+=(const Vec3f& o) {
        x += o.x;
        y += o.y;
        z += o.z;
        return *this;
    }
    PBRT_HD Vec3f& operator-=(const Vec3f& o) {
        x -= o.x;
        y -= o.y;
        z -= o.z;
        return *this;
    }
    PBRT_HD Vec3f& operator*=(const Vec3f& o) {
        x *= o.x;
        y *= o.y;
        z *= o.z;
        return *this;
    }
    PBRT_HD Vec3f& operator*=(float s) {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }
};

PBRT_HD Vec3f operator*(float s, const Vec3f& v) {
    return v * s;
}

using Point3f = Vec3f;
using Normal3f = Vec3f;

struct Vec4f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;

    Vec4f() = default;
    PBRT_HD constexpr Vec4f(float xx, float yy, float zz, float ww) : x(xx), y(yy), z(zz), w(ww) {}
};

PBRT_HD float Dot(const Vec3f& a, const Vec3f& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
PBRT_HD float AbsDot(const Vec3f& a, const Vec3f& b) {
    return fabsf(Dot(a, b));
}

PBRT_HD Vec3f Cross(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

PBRT_HD float LengthSquared(const Vec3f& v) {
    return Dot(v, v);
}
PBRT_HD float Length(const Vec3f& v) {
    return sqrtf(LengthSquared(v));
}

PBRT_HD Vec3f Normalize(const Vec3f& v) {
    float len = Length(v);
    return len > 0.0f ? (v / len) : Vec3f(0.0f, 0.0f, 0.0f);
}

PBRT_HD Vec3f Abs(const Vec3f& v) {
    return {fabsf(v.x), fabsf(v.y), fabsf(v.z)};
}
PBRT_HD Vec3f Min(const Vec3f& a, const Vec3f& b) {
    return {fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)};
}
PBRT_HD Vec3f Max(const Vec3f& a, const Vec3f& b) {
    return {fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)};
}
PBRT_HD float MaxComponent(const Vec3f& v) {
    return fmaxf(v.x, fmaxf(v.y, v.z));
}

PBRT_HD int MaxDimension(const Vec3f& v) {
    return (v.x > v.y) ? ((v.x > v.z) ? 0 : 2) : ((v.y > v.z) ? 1 : 2);
}

PBRT_HD Vec3f Permute(const Vec3f& v, int x, int y, int z) {
    return {v[x], v[y], v[z]};
}

PBRT_HD Vec3f FaceForward(const Normal3f& n, const Vec3f& v) {
    return (Dot(n, v) < 0.0f) ? -n : n;
}

PBRT_HD bool HasNaN(const Vec3f& v) {
    return isnan(v.x) || isnan(v.y) || isnan(v.z);
}
PBRT_HD bool IsFinite(const Vec3f& v) {
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
}

PBRT_HD Vec3f ClampVec(const Vec3f& v, float lo, float hi) {
    return {Clamp(v.x, lo, hi), Clamp(v.y, lo, hi), Clamp(v.z, lo, hi)};
}

PBRT_HD Vec3f Lerp(float t, const Vec3f& a, const Vec3f& b) {
    return (1.0f - t) * a + t * b;
}

PBRT_HD float Luminance(const Vec3f& c) {
    return 0.212671f * c.x + 0.715160f * c.y + 0.072169f * c.z;
}

struct Bounds3f {
    Point3f pMin;
    Point3f pMax;

    PBRT_HD Bounds3f()
        : pMin(kInfinity, kInfinity, kInfinity), pMax(-kInfinity, -kInfinity, -kInfinity) {}
    PBRT_HD Bounds3f(const Point3f& p) : pMin(p), pMax(p) {}
    PBRT_HD Bounds3f(const Point3f& a, const Point3f& b) : pMin(Min(a, b)), pMax(Max(a, b)) {}

    PBRT_HD Vec3f Diagonal() const { return pMax - pMin; }
    PBRT_HD Point3f Centroid() const { return 0.5f * (pMin + pMax); }

    PBRT_HD float SurfaceArea() const {
        Vec3f d = Diagonal();
        if (d.x < 0.0f || d.y < 0.0f || d.z < 0.0f) return 0.0f;
        return 2.0f * (d.x * d.y + d.x * d.z + d.y * d.z);
    }

    PBRT_HD void Expand(const Point3f& p) {
        pMin = Min(pMin, p);
        pMax = Max(pMax, p);
    }

    PBRT_HD void Expand(const Bounds3f& b) {
        pMin = Min(pMin, b.pMin);
        pMax = Max(pMax, b.pMax);
    }
};

PBRT_HD Bounds3f Union(const Bounds3f& a, const Bounds3f& b) {
    return {Min(a.pMin, b.pMin), Max(a.pMax, b.pMax)};
}

PBRT_HD Bounds3f Union(const Bounds3f& b, const Point3f& p) {
    return {Min(b.pMin, p), Max(b.pMax, p)};
}

struct Ray {
    Point3f o;
    Vec3f d;
    float tMax = kInfinity;

    Ray() = default;
    PBRT_HD Ray(const Point3f& orig, const Vec3f& dir, float tmax = kInfinity)
        : o(orig), d(dir), tMax(tmax) {}

    PBRT_HD Point3f At(float t) const { return o + d * t; }
};

// PBRT v3 robust floating-point error ray origin offset
PBRT_HD Point3f OffsetRayOriginDist(const Point3f& p, float d, const Normal3f& n, const Vec3f& w) {
    Vec3f offset = d * n;
    if (Dot(w, n) < 0.0f) {
        offset = -offset;
    }
    Point3f po = p + offset;
    for (int i = 0; i < 3; ++i) {
        if (offset[i] > 0.0f) {
            po[i] = NextFloatUp(po[i]);
        } else if (offset[i] < 0.0f) {
            po[i] = NextFloatDown(po[i]);
        }
    }
    return po;
}

PBRT_HD Point3f OffsetRayOrigin(const Point3f& p, const Vec3f& pError, const Normal3f& n,
                                const Vec3f& w) {
    float d = Dot(Abs(n), pError);
    return OffsetRayOriginDist(p, d, n, w);
}

// Octahedral unit-vector 32-bit encoding (2x int16 quantized in [-1, 1])
PBRT_HD uint32_t EncodeOctUnit(const Vec3f& vIn) {
    float len2 = LengthSquared(vIn);
    if (!(len2 > 1e-20f)) {
        // Fallback unit +Z -> (0, 0)
        return 0u;
    }
#if defined(__CUDA_ARCH__)
    Vec3f v = vIn * rsqrtf(len2);
#else
    Vec3f v = vIn * (1.0f / sqrtf(len2));
#endif
    float l1 = fabsf(v.x) + fabsf(v.y) + fabsf(v.z);
    float invL1 = (l1 > 0.0f) ? (1.0f / l1) : 1.0f;
    float ox = v.x * invL1;
    float oy = v.y * invL1;
    if (v.z < 0.0f) {
        float nx = (1.0f - fabsf(oy)) * ((ox >= 0.0f) ? 1.0f : -1.0f);
        float ny = (1.0f - fabsf(ox)) * ((oy >= 0.0f) ? 1.0f : -1.0f);
        ox = nx;
        oy = ny;
    }
    int ix = static_cast<int>(rintf(Clamp(ox, -1.0f, 1.0f) * 32767.0f));
    int iy = static_cast<int>(rintf(Clamp(oy, -1.0f, 1.0f) * 32767.0f));
    uint32_t ux = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(ix)));
    uint32_t uy = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(iy)));
    return ux | (uy << 16u);
}

PBRT_HD Vec3f DecodeOctUnit(uint32_t packed) {
    int16_t ix = static_cast<int16_t>(packed & 0xFFFFu);
    int16_t iy = static_cast<int16_t>((packed >> 16u) & 0xFFFFu);
    float ox = Clamp(static_cast<float>(ix) * (1.0f / 32767.0f), -1.0f, 1.0f);
    float oy = Clamp(static_cast<float>(iy) * (1.0f / 32767.0f), -1.0f, 1.0f);
    float oz = 1.0f - fabsf(ox) - fabsf(oy);
    if (oz < 0.0f) {
        float nx = (1.0f - fabsf(oy)) * ((ox >= 0.0f) ? 1.0f : -1.0f);
        float ny = (1.0f - fabsf(ox)) * ((oy >= 0.0f) ? 1.0f : -1.0f);
        ox = nx;
        oy = ny;
    }
#if defined(__CUDA_ARCH__)
    Vec3f v(ox, oy, oz);
    return v * rsqrtf(fmaxf(LengthSquared(v), 1e-20f));
#else
    return Normalize(Vec3f(ox, oy, oz));
#endif
}

// Duff et al. 2017 branchless orthonormal basis frame (PBRT v3/v4)
struct Frame {
    Vec3f x;
    Vec3f y;
    Vec3f z;

    PBRT_HD Frame() : x(1.0f, 0.0f, 0.0f), y(0.0f, 1.0f, 0.0f), z(0.0f, 0.0f, 1.0f) {}
    PBRT_HD Frame(const Vec3f& xx, const Vec3f& yy, const Vec3f& zz) : x(xx), y(yy), z(zz) {}

    PBRT_HD static Frame FromZ(const Vec3f& n) {
        Vec3f zAxis = Normalize(n);
        float sign = copysignf(1.0f, zAxis.z);
        float a = -1.0f / (sign + zAxis.z);
        float b = zAxis.x * zAxis.y * a;
        Vec3f xAxis(1.0f + sign * zAxis.x * zAxis.x * a, sign * b, -sign * zAxis.x);
        Vec3f yAxis(b, sign + zAxis.y * zAxis.y * a, -zAxis.y);
        return {xAxis, yAxis, zAxis};
    }

    PBRT_HD static Frame FromZAndTangent(const Vec3f& n, const Vec3f& tangentHint) {
        Vec3f zAxis = Normalize(n);
        Vec3f proj = tangentHint - Dot(tangentHint, zAxis) * zAxis;
        if (LengthSquared(proj) > 1e-8f) {
            Vec3f xAxis = Normalize(proj);
            Vec3f yAxis = Cross(zAxis, xAxis);
            return {xAxis, yAxis, zAxis};
        }
        return FromZ(zAxis);
    }

    PBRT_HD Vec3f ToLocal(const Vec3f& v) const { return {Dot(v, x), Dot(v, y), Dot(v, z)}; }
    PBRT_HD Vec3f ToWorld(const Vec3f& v) const { return x * v.x + y * v.y + z * v.z; }
};

// Local shading coordinate utilities (z is normal)
PBRT_HD float CosTheta(const Vec3f& w) {
    return w.z;
}
PBRT_HD float Cos2Theta(const Vec3f& w) {
    return w.z * w.z;
}
PBRT_HD float AbsCosTheta(const Vec3f& w) {
    return fabsf(w.z);
}
PBRT_HD float Sin2Theta(const Vec3f& w) {
    return fmaxf(0.0f, 1.0f - Cos2Theta(w));
}
PBRT_HD float SinTheta(const Vec3f& w) {
    return sqrtf(Sin2Theta(w));
}
PBRT_HD float TanTheta(const Vec3f& w) {
    return SinTheta(w) / w.z;
}
PBRT_HD float Tan2Theta(const Vec3f& w) {
    return Sin2Theta(w) / Cos2Theta(w);
}

PBRT_HD float CosPhi(const Vec3f& w) {
    float sinTheta = SinTheta(w);
    return (sinTheta == 0.0f) ? 1.0f : Clamp(w.x / sinTheta, -1.0f, 1.0f);
}

PBRT_HD float SinPhi(const Vec3f& w) {
    float sinTheta = SinTheta(w);
    return (sinTheta == 0.0f) ? 0.0f : Clamp(w.y / sinTheta, -1.0f, 1.0f);
}

PBRT_HD bool SameHemisphere(const Vec3f& w, const Vec3f& wp) {
    return w.z * wp.z > 0.0f;
}

PBRT_HD Vec3f Reflect(const Vec3f& wo, const Vec3f& n) {
    return -wo + 2.0f * Dot(wo, n) * n;
}

PBRT_HD bool Refract(const Vec3f& wi, const Normal3f& n, float eta, Vec3f* wt) {
    float cosThetaI = Dot(n, wi);
    float sin2ThetaI = fmaxf(0.0f, 1.0f - cosThetaI * cosThetaI);
    float sin2ThetaT = eta * eta * sin2ThetaI;
    if (sin2ThetaT >= 1.0f) return false;
    float cosThetaT = sqrtf(1.0f - sin2ThetaT);
    *wt = eta * -wi + (eta * cosThetaI - cosThetaT) * n;
    return true;
}

PBRT_HD float SRGBToLinear(float c) {
    if (c <= 0.04045f) {
        return c / 12.92f;
    }
    return powf((c + 0.055f) / 1.055f, 2.4f);
}

PBRT_HD float LinearToSRGB(float c) {
    c = Clamp(c, 0.0f, 1.0f);
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * powf(c, 1.0f / 2.4f) - 0.055f);
}

PBRT_HD float HalfToFloat(uint16_t h) {
#if defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(h));
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t fBits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            fBits = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                --exp;
            }
            mant &= 0x03FFu;
            fBits = sign | (exp << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        fBits = sign | 0x7F800000u | (mant << 13u);
    } else {
        fBits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &fBits, sizeof(float));
    return out;
#endif
}

PBRT_HD uint16_t FloatToHalf(float f) {
#if defined(__CUDA_ARCH__)
    return __half_as_ushort(__float2half_rn(f));
#else
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16u) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t roundBit = 1u << (shift - 1u);
        uint32_t hMant = (mant + roundBit + ((mant >> shift) & 1u) - 1u) >> shift;
        return static_cast<uint16_t>(sign | hMant);
    }
    if (exp >= 31) {
        if (exp == 128 + 15 && mant != 0u) {
            return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13u));
        }
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    uint32_t round = mant + 0x00000FFFu + ((mant >> 13u) & 1u);
    if ((round & 0x00800000u) != 0u) {
        round = 0u;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (round >> 13u));
#endif
}

PBRT_HD uint32_t HashU32(uint32_t x) {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

PBRT_HD uint32_t HashCombine(uint32_t a, uint32_t b) {
    return HashU32(a ^ (b * 0x9E3779B9u + 0x85EBCA6Bu));
}

} // namespace pbrt
