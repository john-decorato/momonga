#pragma once

#include "core/cuda_check.cuh"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

namespace pbrt {

#if !defined(__CUDA_ARCH__)
using std::isfinite;
using std::isinf;
using std::isnan;
#endif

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

PBRT_HD float DifferenceOfProducts(float a, float b, float c, float d) {
    float cd = c * d;
    float diffOfProducts = fmaf(a, b, -cd);
    float err = fmaf(-c, d, cd);
    return diffOfProducts + err;
}

PBRT_HD float SumOfProducts(float a, float b, float c, float d) {
    float cd = c * d;
    float sumOfProducts = fmaf(a, b, cd);
    float err = fmaf(c, d, -cd);
    return sumOfProducts + err;
}

PBRT_HD double DifferenceOfProducts(double a, double b,   // gpu-lint: allow-fp64
                                    double c, double d) { // gpu-lint: allow-fp64
    double cd = c * d;                                    // gpu-lint: allow-fp64
    double diffOfProducts = fma(a, b, -cd);               // gpu-lint: allow-fp64
    double err = fma(-c, d, cd);                          // gpu-lint: allow-fp64
    return diffOfProducts + err;
}

PBRT_HD double SumOfProducts(double a, double b, double c, double d) { // gpu-lint: allow-fp64
    double cd = c * d;                                                 // gpu-lint: allow-fp64
    double sumOfProducts = fma(a, b, cd);                              // gpu-lint: allow-fp64
    double err = fma(c, d, -cd);                                       // gpu-lint: allow-fp64
    return sumOfProducts + err;
}

PBRT_HD uint32_t FloatToBits(float f) {
    uint32_t ui = 0;
    std::memcpy(&ui, &f, sizeof(float));
    return ui;
}

PBRT_HD float BitsToFloat(uint32_t ui) {
    float f = 0.0f;
    std::memcpy(&f, &ui, sizeof(float));
    return f;
}

PBRT_HD float NextFloatUp(float v) {
    if (isnan(v)) return v;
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
    if (isnan(v)) return v;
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

struct Vec2i {
    int x = 0;
    int y = 0;

    Vec2i() = default;
    PBRT_HD constexpr Vec2i(int xx, int yy) : x(xx), y(yy) {}
    PBRT_HD explicit constexpr Vec2i(int v) : x(v), y(v) {}

    PBRT_HD int operator[](int i) const { return i == 0 ? x : y; }
    PBRT_HD int& operator[](int i) { return i == 0 ? x : y; }

    PBRT_HD constexpr Vec2i operator-() const { return {-x, -y}; }
    PBRT_HD constexpr Vec2i operator+(const Vec2i& o) const { return {x + o.x, y + o.y}; }
    PBRT_HD constexpr Vec2i operator-(const Vec2i& o) const { return {x - o.x, y - o.y}; }
    PBRT_HD constexpr Vec2i operator*(const Vec2i& o) const { return {x * o.x, y * o.y}; }
    PBRT_HD constexpr Vec2i operator/(const Vec2i& o) const { return {x / o.x, y / o.y}; }
    PBRT_HD constexpr Vec2i operator*(int s) const { return {x * s, y * s}; }
    PBRT_HD constexpr Vec2i operator/(int s) const { return {x / s, y / s}; }

    PBRT_HD Vec2i& operator+=(const Vec2i& o) {
        x += o.x;
        y += o.y;
        return *this;
    }
    PBRT_HD Vec2i& operator-=(const Vec2i& o) {
        x -= o.x;
        y -= o.y;
        return *this;
    }
    PBRT_HD Vec2i& operator*=(const Vec2i& o) {
        x *= o.x;
        y *= o.y;
        return *this;
    }
    PBRT_HD Vec2i& operator*=(int s) {
        x *= s;
        y *= s;
        return *this;
    }
    PBRT_HD Vec2i& operator/=(const Vec2i& o) {
        x /= o.x;
        y /= o.y;
        return *this;
    }
    PBRT_HD Vec2i& operator/=(int s) {
        x /= s;
        y /= s;
        return *this;
    }

    PBRT_HD constexpr bool operator==(const Vec2i& o) const { return x == o.x && y == o.y; }
    PBRT_HD constexpr bool operator!=(const Vec2i& o) const { return !(*this == o); }
};
static_assert(sizeof(Vec2i) == 8, "Vec2i must be 8 bytes");
static_assert(std::is_trivially_copyable_v<Vec2i> && std::is_standard_layout_v<Vec2i>,
              "Vec2i must be trivially copyable and standard layout");

PBRT_HD constexpr Vec2i operator*(int s, const Vec2i& v) {
    return v * s;
}

PBRT_HD constexpr int Dot(const Vec2i& a, const Vec2i& b) {
    return a.x * b.x + a.y * b.y;
}
PBRT_HD constexpr int LengthSquared(const Vec2i& v) {
    return Dot(v, v);
}
PBRT_HD constexpr Vec2i Abs(const Vec2i& v) {
    return {v.x < 0 ? -v.x : v.x, v.y < 0 ? -v.y : v.y};
}
PBRT_HD constexpr Vec2i Min(const Vec2i& a, const Vec2i& b) {
    return {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y};
}
PBRT_HD constexpr Vec2i Max(const Vec2i& a, const Vec2i& b) {
    return {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y};
}
PBRT_HD constexpr int MinComponent(const Vec2i& v) {
    return v.x < v.y ? v.x : v.y;
}
PBRT_HD constexpr int MaxComponent(const Vec2i& v) {
    return v.x > v.y ? v.x : v.y;
}

struct Vec3i {
    int x = 0;
    int y = 0;
    int z = 0;

    Vec3i() = default;
    PBRT_HD constexpr Vec3i(int xx, int yy, int zz) : x(xx), y(yy), z(zz) {}
    PBRT_HD explicit constexpr Vec3i(int v) : x(v), y(v), z(v) {}

    PBRT_HD int operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    PBRT_HD int& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }

    PBRT_HD constexpr Vec3i operator-() const { return {-x, -y, -z}; }
    PBRT_HD constexpr Vec3i operator+(const Vec3i& o) const { return {x + o.x, y + o.y, z + o.z}; }
    PBRT_HD constexpr Vec3i operator-(const Vec3i& o) const { return {x - o.x, y - o.y, z - o.z}; }
    PBRT_HD constexpr Vec3i operator*(const Vec3i& o) const { return {x * o.x, y * o.y, z * o.z}; }
    PBRT_HD constexpr Vec3i operator/(const Vec3i& o) const { return {x / o.x, y / o.y, z / o.z}; }
    PBRT_HD constexpr Vec3i operator*(int s) const { return {x * s, y * s, z * s}; }
    PBRT_HD constexpr Vec3i operator/(int s) const { return {x / s, y / s, z / s}; }

    PBRT_HD Vec3i& operator+=(const Vec3i& o) {
        x += o.x;
        y += o.y;
        z += o.z;
        return *this;
    }
    PBRT_HD Vec3i& operator-=(const Vec3i& o) {
        x -= o.x;
        y -= o.y;
        z -= o.z;
        return *this;
    }
    PBRT_HD Vec3i& operator*=(const Vec3i& o) {
        x *= o.x;
        y *= o.y;
        z *= o.z;
        return *this;
    }
    PBRT_HD Vec3i& operator*=(int s) {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }
    PBRT_HD Vec3i& operator/=(const Vec3i& o) {
        x /= o.x;
        y /= o.y;
        z /= o.z;
        return *this;
    }
    PBRT_HD Vec3i& operator/=(int s) {
        x /= s;
        y /= s;
        z /= s;
        return *this;
    }

    PBRT_HD constexpr bool operator==(const Vec3i& o) const {
        return x == o.x && y == o.y && z == o.z;
    }
    PBRT_HD constexpr bool operator!=(const Vec3i& o) const { return !(*this == o); }
};
static_assert(sizeof(Vec3i) == 12, "Vec3i must be 12 bytes");
static_assert(std::is_trivially_copyable_v<Vec3i> && std::is_standard_layout_v<Vec3i>,
              "Vec3i must be trivially copyable and standard layout");

PBRT_HD constexpr Vec3i operator*(int s, const Vec3i& v) {
    return v * s;
}

PBRT_HD constexpr int Dot(const Vec3i& a, const Vec3i& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
PBRT_HD constexpr int LengthSquared(const Vec3i& v) {
    return Dot(v, v);
}
PBRT_HD constexpr Vec3i Abs(const Vec3i& v) {
    return {v.x < 0 ? -v.x : v.x, v.y < 0 ? -v.y : v.y, v.z < 0 ? -v.z : v.z};
}
PBRT_HD constexpr Vec3i Min(const Vec3i& a, const Vec3i& b) {
    return {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z};
}
PBRT_HD constexpr Vec3i Max(const Vec3i& a, const Vec3i& b) {
    return {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z};
}
PBRT_HD constexpr int MinComponent(const Vec3i& v) {
    int m = v.x < v.y ? v.x : v.y;
    return m < v.z ? m : v.z;
}
PBRT_HD constexpr int MaxComponent(const Vec3i& v) {
    int m = v.x > v.y ? v.x : v.y;
    return m > v.z ? m : v.z;
}

struct Vec2f {
    float x = 0.0f;
    float y = 0.0f;

    Vec2f() = default;
    PBRT_HD constexpr Vec2f(float xx, float yy) : x(xx), y(yy) {}
    PBRT_HD explicit constexpr Vec2f(float v) : x(v), y(v) {}

    PBRT_HD float operator[](int i) const { return i == 0 ? x : y; }
    PBRT_HD float& operator[](int i) { return i == 0 ? x : y; }

    PBRT_HD Vec2f operator-() const { return {-x, -y}; }
    PBRT_HD Vec2f operator+(const Vec2f& o) const { return {x + o.x, y + o.y}; }
    PBRT_HD Vec2f operator-(const Vec2f& o) const { return {x - o.x, y - o.y}; }
    PBRT_HD Vec2f operator*(const Vec2f& o) const { return {x * o.x, y * o.y}; }
    PBRT_HD Vec2f operator/(const Vec2f& o) const { return {x / o.x, y / o.y}; }
    PBRT_HD Vec2f operator*(float s) const { return {x * s, y * s}; }
    PBRT_HD Vec2f operator/(float s) const {
        float inv = 1.0f / s;
        return {x * inv, y * inv};
    }

    PBRT_HD Vec2f& operator+=(const Vec2f& o) {
        x += o.x;
        y += o.y;
        return *this;
    }
    PBRT_HD Vec2f& operator-=(const Vec2f& o) {
        x -= o.x;
        y -= o.y;
        return *this;
    }
    PBRT_HD Vec2f& operator*=(const Vec2f& o) {
        x *= o.x;
        y *= o.y;
        return *this;
    }
    PBRT_HD Vec2f& operator*=(float s) {
        x *= s;
        y *= s;
        return *this;
    }
    PBRT_HD Vec2f& operator/=(const Vec2f& o) {
        x /= o.x;
        y /= o.y;
        return *this;
    }
    PBRT_HD Vec2f& operator/=(float s) {
        float inv = 1.0f / s;
        x *= inv;
        y *= inv;
        return *this;
    }

    PBRT_HD constexpr bool operator==(const Vec2f& o) const { return x == o.x && y == o.y; }
    PBRT_HD constexpr bool operator!=(const Vec2f& o) const { return !(*this == o); }
};
static_assert(sizeof(Vec2f) == 8, "Vec2f must be 8 bytes");
static_assert(std::is_trivially_copyable_v<Vec2f> && std::is_standard_layout_v<Vec2f>,
              "Vec2f must be trivially copyable and standard layout");

PBRT_HD Vec2f operator*(float s, const Vec2f& v) {
    return v * s;
}

PBRT_HD float Dot(const Vec2f& a, const Vec2f& b) {
    return a.x * b.x + a.y * b.y;
}
PBRT_HD float LengthSquared(const Vec2f& v) {
    return Dot(v, v);
}
PBRT_HD float Length(const Vec2f& v) {
    return sqrtf(LengthSquared(v));
}
PBRT_HD Vec2f Normalize(const Vec2f& v) {
    float len = Length(v);
    return len > 0.0f ? (v / len) : Vec2f(0.0f, 0.0f);
}
PBRT_HD Vec2f Abs(const Vec2f& v) {
    return {fabsf(v.x), fabsf(v.y)};
}
PBRT_HD Vec2f Min(const Vec2f& a, const Vec2f& b) {
    return {fminf(a.x, b.x), fminf(a.y, b.y)};
}
PBRT_HD Vec2f Max(const Vec2f& a, const Vec2f& b) {
    return {fmaxf(a.x, b.x), fmaxf(a.y, b.y)};
}
PBRT_HD float MinComponent(const Vec2f& v) {
    return fminf(v.x, v.y);
}
PBRT_HD float MaxComponent(const Vec2f& v) {
    return fmaxf(v.x, v.y);
}
PBRT_HD int MinDimension(const Vec2f& v) {
    return (v.x < v.y) ? 0 : 1;
}
PBRT_HD int MaxDimension(const Vec2f& v) {
    return (v.x > v.y) ? 0 : 1;
}
PBRT_HD Vec2f Floor(const Vec2f& v) {
    return {floorf(v.x), floorf(v.y)};
}
PBRT_HD Vec2f Ceil(const Vec2f& v) {
    return {ceilf(v.x), ceilf(v.y)};
}
PBRT_HD Vec2f ClampVec(const Vec2f& v, float lo, float hi) {
    return {Clamp(v.x, lo, hi), Clamp(v.y, lo, hi)};
}
PBRT_HD Vec2f Lerp(float t, const Vec2f& a, const Vec2f& b) {
    return (1.0f - t) * a + t * b;
}
PBRT_HD bool HasNaN(const Vec2f& v) {
    return isnan(v.x) || isnan(v.y);
}
PBRT_HD bool IsFinite(const Vec2f& v) {
    return isfinite(v.x) && isfinite(v.y);
}

struct Point3f;
struct Normal3f;

struct Vec3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    Vec3f() = default;
    PBRT_HD constexpr Vec3f(float xx, float yy, float zz) : x(xx), y(yy), z(zz) {}
    PBRT_HD explicit constexpr Vec3f(float v) : x(v), y(v), z(v) {}
    PBRT_HD explicit constexpr Vec3f(const Point3f& p);
    PBRT_HD explicit constexpr Vec3f(const Normal3f& n);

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
    PBRT_HD Vec3f& operator/=(const Vec3f& o) {
        x /= o.x;
        y /= o.y;
        z /= o.z;
        return *this;
    }
    PBRT_HD Vec3f& operator/=(float s) {
        float inv = 1.0f / s;
        x *= inv;
        y *= inv;
        z *= inv;
        return *this;
    }

    PBRT_HD constexpr bool operator==(const Vec3f& o) const {
        return x == o.x && y == o.y && z == o.z;
    }
    PBRT_HD constexpr bool operator!=(const Vec3f& o) const { return !(*this == o); }
};

struct Point3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    Point3f() = default;
    PBRT_HD constexpr Point3f(float xx, float yy, float zz) : x(xx), y(yy), z(zz) {}
    PBRT_HD explicit constexpr Point3f(float v) : x(v), y(v), z(v) {}
    PBRT_HD explicit constexpr Point3f(const Vec3f& v) : x(v.x), y(v.y), z(v.z) {}

    PBRT_HD float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    PBRT_HD float& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }

    PBRT_HD Point3f operator-() const { return {-x, -y, -z}; }
    PBRT_HD Point3f operator+(const Vec3f& v) const { return {x + v.x, y + v.y, z + v.z}; }
    PBRT_HD Point3f operator-(const Vec3f& v) const { return {x - v.x, y - v.y, z - v.z}; }
    PBRT_HD Vec3f operator-(const Point3f& o) const { return {x - o.x, y - o.y, z - o.z}; }
    PBRT_HD Point3f operator+(const Point3f& o) const { return {x + o.x, y + o.y, z + o.z}; }
    PBRT_HD Point3f operator*(float s) const { return {x * s, y * s, z * s}; }
    PBRT_HD Point3f operator/(float s) const {
        float inv = 1.0f / s;
        return {x * inv, y * inv, z * inv};
    }

    PBRT_HD Point3f& operator+=(const Vec3f& v) {
        x += v.x;
        y += v.y;
        z += v.z;
        return *this;
    }
    PBRT_HD Point3f& operator-=(const Vec3f& v) {
        x -= v.x;
        y -= v.y;
        z -= v.z;
        return *this;
    }
    PBRT_HD Point3f& operator+=(const Point3f& o) {
        x += o.x;
        y += o.y;
        z += o.z;
        return *this;
    }
    PBRT_HD Point3f& operator*=(float s) {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }
    PBRT_HD Point3f& operator/=(float s) {
        float inv = 1.0f / s;
        x *= inv;
        y *= inv;
        z *= inv;
        return *this;
    }

    PBRT_HD constexpr bool operator==(const Point3f& o) const {
        return x == o.x && y == o.y && z == o.z;
    }
    PBRT_HD constexpr bool operator!=(const Point3f& o) const { return !(*this == o); }
};

struct Normal3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    Normal3f() = default;
    PBRT_HD constexpr Normal3f(float xx, float yy, float zz) : x(xx), y(yy), z(zz) {}
    PBRT_HD explicit constexpr Normal3f(float v) : x(v), y(v), z(v) {}
    PBRT_HD explicit constexpr Normal3f(const Vec3f& v) : x(v.x), y(v.y), z(v.z) {}

    PBRT_HD float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    PBRT_HD float& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }

    PBRT_HD Normal3f operator-() const { return {-x, -y, -z}; }
    PBRT_HD Normal3f operator+(const Normal3f& o) const { return {x + o.x, y + o.y, z + o.z}; }
    PBRT_HD Normal3f operator-(const Normal3f& o) const { return {x - o.x, y - o.y, z - o.z}; }
    PBRT_HD Normal3f operator*(float s) const { return {x * s, y * s, z * s}; }
    PBRT_HD Normal3f operator/(float s) const {
        float inv = 1.0f / s;
        return {x * inv, y * inv, z * inv};
    }

    PBRT_HD Normal3f& operator+=(const Normal3f& o) {
        x += o.x;
        y += o.y;
        z += o.z;
        return *this;
    }
    PBRT_HD Normal3f& operator-=(const Normal3f& o) {
        x -= o.x;
        y -= o.y;
        z -= o.z;
        return *this;
    }
    PBRT_HD Normal3f& operator*=(float s) {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }
    PBRT_HD Normal3f& operator/=(float s) {
        float inv = 1.0f / s;
        x *= inv;
        y *= inv;
        z *= inv;
        return *this;
    }

    PBRT_HD constexpr bool operator==(const Normal3f& o) const {
        return x == o.x && y == o.y && z == o.z;
    }
    PBRT_HD constexpr bool operator!=(const Normal3f& o) const { return !(*this == o); }
};

PBRT_HD constexpr Vec3f::Vec3f(const Point3f& p) : x(p.x), y(p.y), z(p.z) {}
PBRT_HD constexpr Vec3f::Vec3f(const Normal3f& n) : x(n.x), y(n.y), z(n.z) {}

static_assert(sizeof(Vec3f) == 12, "Vec3f must be 12 bytes");
static_assert(sizeof(Point3f) == 12, "Point3f must be 12 bytes");
static_assert(sizeof(Normal3f) == 12, "Normal3f must be 12 bytes");
static_assert(std::is_trivially_copyable_v<Vec3f> && std::is_standard_layout_v<Vec3f>,
              "Vec3f must be trivially copyable and standard layout");
static_assert(std::is_trivially_copyable_v<Point3f> && std::is_standard_layout_v<Point3f>,
              "Point3f must be trivially copyable and standard layout");
static_assert(std::is_trivially_copyable_v<Normal3f> && std::is_standard_layout_v<Normal3f>,
              "Normal3f must be trivially copyable and standard layout");

static_assert(!std::is_same_v<Point3f, Vec3f> && !std::is_convertible_v<Point3f, Vec3f>,
              "Point3f must be distinct from and not implicitly convertible to Vec3f");
static_assert(!std::is_same_v<Vec3f, Point3f> && !std::is_convertible_v<Vec3f, Point3f>,
              "Vec3f must be distinct from and not implicitly convertible to Point3f");
static_assert(!std::is_same_v<Point3f, Normal3f> && !std::is_convertible_v<Point3f, Normal3f>,
              "Point3f must be distinct from and not implicitly convertible to Normal3f");
static_assert(!std::is_same_v<Normal3f, Point3f> && !std::is_convertible_v<Normal3f, Point3f>,
              "Normal3f must be distinct from and not implicitly convertible to Point3f");
static_assert(!std::is_same_v<Vec3f, Normal3f> && !std::is_convertible_v<Vec3f, Normal3f>,
              "Vec3f must be distinct from and not implicitly convertible to Normal3f");
static_assert(!std::is_same_v<Normal3f, Vec3f> && !std::is_convertible_v<Normal3f, Vec3f>,
              "Normal3f must be distinct from and not implicitly convertible to Vec3f");
static_assert(!std::is_constructible_v<Point3f, Normal3f> &&
                  !std::is_constructible_v<Normal3f, Point3f>,
              "Direct Point3f <-> Normal3f conversion is forbidden");

PBRT_HD Vec3f operator*(float s, const Vec3f& v) {
    return v * s;
}
PBRT_HD Point3f operator*(float s, const Point3f& p) {
    return p * s;
}
PBRT_HD Normal3f operator*(float s, const Normal3f& n) {
    return n * s;
}

struct Vec4f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;

    Vec4f() = default;
    PBRT_HD constexpr Vec4f(float xx, float yy, float zz, float ww) : x(xx), y(yy), z(zz), w(ww) {}
    PBRT_HD explicit constexpr Vec4f(float v) : x(v), y(v), z(v), w(v) {}
    PBRT_HD constexpr Vec4f(const Vec3f& v, float ww) : x(v.x), y(v.y), z(v.z), w(ww) {}

    PBRT_HD constexpr Vec3f XYZ() const { return {x, y, z}; }

    PBRT_HD float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : (i == 2 ? z : w)); }
    PBRT_HD float& operator[](int i) { return i == 0 ? x : (i == 1 ? y : (i == 2 ? z : w)); }

    PBRT_HD Vec4f operator-() const { return {-x, -y, -z, -w}; }
    PBRT_HD Vec4f operator+(const Vec4f& o) const { return {x + o.x, y + o.y, z + o.z, w + o.w}; }
    PBRT_HD Vec4f operator-(const Vec4f& o) const { return {x - o.x, y - o.y, z - o.z, w - o.w}; }
    PBRT_HD Vec4f operator*(const Vec4f& o) const { return {x * o.x, y * o.y, z * o.z, w * o.w}; }
    PBRT_HD Vec4f operator/(const Vec4f& o) const { return {x / o.x, y / o.y, z / o.z, w / o.w}; }
    PBRT_HD Vec4f operator*(float s) const { return {x * s, y * s, z * s, w * s}; }
    PBRT_HD Vec4f operator/(float s) const {
        float inv = 1.0f / s;
        return {x * inv, y * inv, z * inv, w * inv};
    }

    PBRT_HD Vec4f& operator+=(const Vec4f& o) {
        x += o.x;
        y += o.y;
        z += o.z;
        w += o.w;
        return *this;
    }
    PBRT_HD Vec4f& operator-=(const Vec4f& o) {
        x -= o.x;
        y -= o.y;
        z -= o.z;
        w -= o.w;
        return *this;
    }
    PBRT_HD Vec4f& operator*=(const Vec4f& o) {
        x *= o.x;
        y *= o.y;
        z *= o.z;
        w *= o.w;
        return *this;
    }
    PBRT_HD Vec4f& operator*=(float s) {
        x *= s;
        y *= s;
        z *= s;
        w *= s;
        return *this;
    }
    PBRT_HD Vec4f& operator/=(const Vec4f& o) {
        x /= o.x;
        y /= o.y;
        z /= o.z;
        w /= o.w;
        return *this;
    }
    PBRT_HD Vec4f& operator/=(float s) {
        float inv = 1.0f / s;
        x *= inv;
        y *= inv;
        z *= inv;
        w *= inv;
        return *this;
    }

    PBRT_HD constexpr bool operator==(const Vec4f& o) const {
        return x == o.x && y == o.y && z == o.z && w == o.w;
    }
    PBRT_HD constexpr bool operator!=(const Vec4f& o) const { return !(*this == o); }
};
static_assert(sizeof(Vec4f) == 16, "Vec4f must be 16 bytes");
static_assert(std::is_trivially_copyable_v<Vec4f> && std::is_standard_layout_v<Vec4f>,
              "Vec4f must be trivially copyable and standard layout");

PBRT_HD Vec4f operator*(float s, const Vec4f& v) {
    return v * s;
}

PBRT_HD float Dot(const Vec4f& a, const Vec4f& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}
PBRT_HD float LengthSquared(const Vec4f& v) {
    return Dot(v, v);
}
PBRT_HD float Length(const Vec4f& v) {
    return sqrtf(LengthSquared(v));
}
PBRT_HD Vec4f Normalize(const Vec4f& v) {
    float len = Length(v);
    return len > 0.0f ? (v / len) : Vec4f(0.0f, 0.0f, 0.0f, 0.0f);
}
PBRT_HD Vec4f Abs(const Vec4f& v) {
    return {fabsf(v.x), fabsf(v.y), fabsf(v.z), fabsf(v.w)};
}
PBRT_HD Vec4f Min(const Vec4f& a, const Vec4f& b) {
    return {fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), fminf(a.w, b.w)};
}
PBRT_HD Vec4f Max(const Vec4f& a, const Vec4f& b) {
    return {fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w)};
}
PBRT_HD Vec4f Lerp(float t, const Vec4f& a, const Vec4f& b) {
    return (1.0f - t) * a + t * b;
}
PBRT_HD bool HasNaN(const Vec4f& v) {
    return isnan(v.x) || isnan(v.y) || isnan(v.z) || isnan(v.w);
}
PBRT_HD bool IsFinite(const Vec4f& v) {
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w);
}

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

PBRT_HD Vec3f SafeNormalize(const Vec3f& v, const Vec3f& fallback = Vec3f(0.0f, 1.0f, 0.0f)) {
    const float l2 = LengthSquared(v);
    if (l2 > 1e-16f && isfinite(l2)) {
        return v / sqrtf(l2);
    }
    return fallback;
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
PBRT_HD float MinComponent(const Vec3f& v) {
    return fminf(v.x, fminf(v.y, v.z));
}
PBRT_HD float MaxComponent(const Vec3f& v) {
    return fmaxf(v.x, fmaxf(v.y, v.z));
}

PBRT_HD int MinDimension(const Vec3f& v) {
    return (v.x < v.y) ? ((v.x < v.z) ? 0 : 2) : ((v.y < v.z) ? 1 : 2);
}
PBRT_HD int MaxDimension(const Vec3f& v) {
    return (v.x > v.y) ? ((v.x > v.z) ? 0 : 2) : ((v.y > v.z) ? 1 : 2);
}

PBRT_HD Vec3f Floor(const Vec3f& v) {
    return {floorf(v.x), floorf(v.y), floorf(v.z)};
}
PBRT_HD Vec3f Ceil(const Vec3f& v) {
    return {ceilf(v.x), ceilf(v.y), ceilf(v.z)};
}

PBRT_HD Vec3f Permute(const Vec3f& v, int x, int y, int z) {
    return {v[x], v[y], v[z]};
}

PBRT_HD Vec3f GramSchmidt(const Vec3f& v, const Vec3f& w) {
    return v - Dot(v, w) * w;
}

PBRT_HD void CoordinateSystem(const Vec3f& v1, Vec3f* v2, Vec3f* v3) {
    Vec3f n = Normalize(v1);
    float sign = copysignf(1.0f, n.z);
    float a = -1.0f / (sign + n.z);
    float b = n.x * n.y * a;
    *v2 = Vec3f(1.0f + sign * n.x * n.x * a, sign * b, -sign * n.x);
    *v3 = Vec3f(b, sign + n.y * n.y * a, -n.y);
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

PBRT_HD float DistanceSquared(const Point3f& a, const Point3f& b) {
    return LengthSquared(a - b);
}
PBRT_HD float Distance(const Point3f& a, const Point3f& b) {
    return Length(a - b);
}
PBRT_HD Point3f Lerp(float t, const Point3f& a, const Point3f& b) {
    return (1.0f - t) * a + t * b;
}
PBRT_HD Point3f Min(const Point3f& a, const Point3f& b) {
    return {fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)};
}
PBRT_HD Point3f Max(const Point3f& a, const Point3f& b) {
    return {fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)};
}
PBRT_HD Point3f Abs(const Point3f& p) {
    return {fabsf(p.x), fabsf(p.y), fabsf(p.z)};
}
PBRT_HD Point3f Floor(const Point3f& p) {
    return {floorf(p.x), floorf(p.y), floorf(p.z)};
}
PBRT_HD Point3f Ceil(const Point3f& p) {
    return {ceilf(p.x), ceilf(p.y), ceilf(p.z)};
}
PBRT_HD Point3f Permute(const Point3f& p, int x, int y, int z) {
    return {p[x], p[y], p[z]};
}
PBRT_HD Point3f ClampVec(const Point3f& p, float lo, float hi) {
    return {Clamp(p.x, lo, hi), Clamp(p.y, lo, hi), Clamp(p.z, lo, hi)};
}
PBRT_HD bool HasNaN(const Point3f& p) {
    return isnan(p.x) || isnan(p.y) || isnan(p.z);
}
PBRT_HD bool IsFinite(const Point3f& p) {
    return isfinite(p.x) && isfinite(p.y) && isfinite(p.z);
}

PBRT_HD float Dot(const Normal3f& a, const Normal3f& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
PBRT_HD float Dot(const Normal3f& n, const Vec3f& v) {
    return n.x * v.x + n.y * v.y + n.z * v.z;
}
PBRT_HD float Dot(const Vec3f& v, const Normal3f& n) {
    return v.x * n.x + v.y * n.y + v.z * n.z;
}
PBRT_HD float AbsDot(const Normal3f& a, const Normal3f& b) {
    return fabsf(Dot(a, b));
}
PBRT_HD float AbsDot(const Normal3f& n, const Vec3f& v) {
    return fabsf(Dot(n, v));
}
PBRT_HD float AbsDot(const Vec3f& v, const Normal3f& n) {
    return fabsf(Dot(v, n));
}
PBRT_HD Vec3f Cross(const Normal3f& n, const Vec3f& v) {
    return {n.y * v.z - n.z * v.y, n.z * v.x - n.x * v.z, n.x * v.y - n.y * v.x};
}
PBRT_HD Vec3f Cross(const Vec3f& v, const Normal3f& n) {
    return {v.y * n.z - v.z * n.y, v.z * n.x - v.x * n.z, v.x * n.y - v.y * n.x};
}
PBRT_HD Vec3f Cross(const Normal3f& a, const Normal3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

PBRT_HD float LengthSquared(const Normal3f& n) {
    return Dot(n, n);
}
PBRT_HD float Length(const Normal3f& n) {
    return sqrtf(LengthSquared(n));
}
PBRT_HD Normal3f Normalize(const Normal3f& n) {
    float len = Length(n);
    return len > 0.0f ? (n / len) : Normal3f(0.0f, 0.0f, 0.0f);
}
PBRT_HD Normal3f SafeNormalize(const Normal3f& n,
                               const Normal3f& fallback = Normal3f(0.0f, 1.0f, 0.0f)) {
    const float l2 = LengthSquared(n);
    if (l2 > 1e-16f && isfinite(l2)) {
        return n / sqrtf(l2);
    }
    return fallback;
}
PBRT_HD Normal3f Abs(const Normal3f& n) {
    return {fabsf(n.x), fabsf(n.y), fabsf(n.z)};
}
PBRT_HD Normal3f Permute(const Normal3f& n, int x, int y, int z) {
    return {n[x], n[y], n[z]};
}
PBRT_HD Normal3f Lerp(float t, const Normal3f& a, const Normal3f& b) {
    return (1.0f - t) * a + t * b;
}
PBRT_HD bool HasNaN(const Normal3f& n) {
    return isnan(n.x) || isnan(n.y) || isnan(n.z);
}
PBRT_HD bool IsFinite(const Normal3f& n) {
    return isfinite(n.x) && isfinite(n.y) && isfinite(n.z);
}

PBRT_HD Normal3f FaceForward(const Normal3f& n, const Vec3f& v) {
    return (Dot(n, v) < 0.0f) ? -n : n;
}
PBRT_HD Normal3f FaceForward(const Normal3f& n, const Normal3f& n2) {
    return (Dot(n, n2) < 0.0f) ? -n : n;
}
PBRT_HD Vec3f FaceForward(const Vec3f& v, const Normal3f& n) {
    return (Dot(v, n) < 0.0f) ? -v : v;
}
PBRT_HD Vec3f FaceForward(const Vec3f& v, const Vec3f& v2) {
    return (Dot(v, v2) < 0.0f) ? -v : v;
}

template <typename T> struct Bounds2 {
    using Scalar = decltype(T::x);
    T pMin;
    T pMax;

    PBRT_HD Bounds2() {
        if constexpr (std::is_integral_v<Scalar>) {
            pMin = T(INT_MAX, INT_MAX);
            pMax = T(INT_MIN, INT_MIN);
        } else {
            pMin = T(kInfinity, kInfinity);
            pMax = T(-kInfinity, -kInfinity);
        }
    }
    PBRT_HD Bounds2(const T& p) : pMin(p), pMax(p) {}
    PBRT_HD Bounds2(const T& a, const T& b) : pMin(Min(a, b)), pMax(Max(a, b)) {}

    PBRT_HD const T& operator[](int i) const { return (i == 0) ? pMin : pMax; }
    PBRT_HD T& operator[](int i) { return (i == 0) ? pMin : pMax; }

    PBRT_HD T Corner(int corner) const {
        return T((*this)[corner & 1].x, (*this)[(corner & 2) ? 1 : 0].y);
    }
    PBRT_HD T Diagonal() const { return pMax - pMin; }
    PBRT_HD bool Empty() const { return pMin.x >= pMax.x || pMin.y >= pMax.y; }
    PBRT_HD bool Degenerate() const { return pMin.x > pMax.x || pMin.y > pMax.y; }

    PBRT_HD Scalar Area() const {
        if (Empty()) return Scalar(0);
        T d = Diagonal();
        return d.x * d.y;
    }

    PBRT_HD void Expand(const T& p) {
        pMin = Min(pMin, p);
        pMax = Max(pMax, p);
    }
    PBRT_HD void Expand(const Bounds2& b) {
        pMin = Min(pMin, b.pMin);
        pMax = Max(pMax, b.pMax);
    }
    PBRT_HD void Expand(Scalar delta) {
        pMin -= T(delta, delta);
        pMax += T(delta, delta);
    }

    PBRT_HD Vec2f Lerp(const Vec2f& t) const {
        return Vec2f(::pbrt::Lerp(t.x, static_cast<float>(pMin.x), static_cast<float>(pMax.x)),
                     ::pbrt::Lerp(t.y, static_cast<float>(pMin.y), static_cast<float>(pMax.y)));
    }

    PBRT_HD Vec2f Offset(const T& p) const {
        Vec2f o(static_cast<float>(p.x - pMin.x), static_cast<float>(p.y - pMin.y));
        if (pMax.x > pMin.x) o.x /= static_cast<float>(pMax.x - pMin.x);
        if (pMax.y > pMin.y) o.y /= static_cast<float>(pMax.y - pMin.y);
        return o;
    }

    PBRT_HD constexpr bool operator==(const Bounds2& b) const {
        return pMin == b.pMin && pMax == b.pMax;
    }
    PBRT_HD constexpr bool operator!=(const Bounds2& b) const { return !(*this == b); }
};

using Bounds2f = Bounds2<Vec2f>;
using Bounds2i = Bounds2<Vec2i>;

template <typename T> PBRT_HD Bounds2<T> Union(const Bounds2<T>& b, const T& p) {
    Bounds2<T> r;
    r.pMin = Min(b.pMin, p);
    r.pMax = Max(b.pMax, p);
    return r;
}

template <typename T> PBRT_HD Bounds2<T> Union(const Bounds2<T>& b1, const Bounds2<T>& b2) {
    Bounds2<T> r;
    r.pMin = Min(b1.pMin, b2.pMin);
    r.pMax = Max(b1.pMax, b2.pMax);
    return r;
}

template <typename T> PBRT_HD Bounds2<T> Intersect(const Bounds2<T>& b1, const Bounds2<T>& b2) {
    Bounds2<T> r;
    r.pMin = Max(b1.pMin, b2.pMin);
    r.pMax = Min(b1.pMax, b2.pMax);
    return r;
}

template <typename T> PBRT_HD bool Overlaps(const Bounds2<T>& b1, const Bounds2<T>& b2) {
    bool x = (b1.pMax.x >= b2.pMin.x) && (b1.pMin.x <= b2.pMax.x);
    bool y = (b1.pMax.y >= b2.pMin.y) && (b1.pMin.y <= b2.pMax.y);
    return x && y;
}

template <typename T> PBRT_HD bool Inside(const T& p, const Bounds2<T>& b) {
    return p.x >= b.pMin.x && p.x <= b.pMax.x && p.y >= b.pMin.y && p.y <= b.pMax.y;
}

template <typename T> PBRT_HD bool InsideExclusive(const T& p, const Bounds2<T>& b) {
    return p.x >= b.pMin.x && p.x < b.pMax.x && p.y >= b.pMin.y && p.y < b.pMax.y;
}

template <typename T>
PBRT_HD Bounds2<T> Expand(const Bounds2<T>& b, typename Bounds2<T>::Scalar delta) {
    Bounds2<T> r;
    r.pMin = b.pMin - T(delta, delta);
    r.pMax = b.pMax + T(delta, delta);
    return r;
}

struct Ray;

struct Bounds3f {
    Point3f pMin;
    Point3f pMax;

    PBRT_HD Bounds3f()
        : pMin(kInfinity, kInfinity, kInfinity), pMax(-kInfinity, -kInfinity, -kInfinity) {}
    PBRT_HD Bounds3f(const Point3f& p) : pMin(p), pMax(p) {}
    PBRT_HD Bounds3f(const Point3f& a, const Point3f& b) : pMin(Min(a, b)), pMax(Max(a, b)) {}

    PBRT_HD const Point3f& operator[](int i) const { return (i == 0) ? pMin : pMax; }
    PBRT_HD Point3f& operator[](int i) { return (i == 0) ? pMin : pMax; }

    PBRT_HD Point3f Corner(int corner) const {
        return Point3f((*this)[corner & 1].x, (*this)[(corner & 2) ? 1 : 0].y,
                       (*this)[(corner & 4) ? 1 : 0].z);
    }

    PBRT_HD Vec3f Diagonal() const { return pMax - pMin; }
    PBRT_HD Point3f Centroid() const { return 0.5f * (pMin + pMax); }

    PBRT_HD bool Empty() const { return pMin.x >= pMax.x || pMin.y >= pMax.y || pMin.z >= pMax.z; }
    PBRT_HD bool Degenerate() const {
        return pMin.x > pMax.x || pMin.y > pMax.y || pMin.z > pMax.z;
    }

    PBRT_HD float SurfaceArea() const {
        Vec3f d = Diagonal();
        if (d.x < 0.0f || d.y < 0.0f || d.z < 0.0f) return 0.0f;
        return 2.0f * (d.x * d.y + d.x * d.z + d.y * d.z);
    }

    PBRT_HD float Volume() const {
        if (Empty()) return 0.0f;
        Vec3f d = Diagonal();
        return d.x * d.y * d.z;
    }

    PBRT_HD int MaximumExtent() const {
        Vec3f d = Diagonal();
        if (d.x > d.y && d.x > d.z) return 0;
        if (d.y > d.z) return 1;
        return 2;
    }

    PBRT_HD Point3f Lerp(const Vec3f& t) const {
        return Point3f(::pbrt::Lerp(t.x, pMin.x, pMax.x), ::pbrt::Lerp(t.y, pMin.y, pMax.y),
                       ::pbrt::Lerp(t.z, pMin.z, pMax.z));
    }

    PBRT_HD Vec3f Offset(const Point3f& p) const {
        Vec3f o = p - pMin;
        if (pMax.x > pMin.x) o.x /= (pMax.x - pMin.x);
        if (pMax.y > pMin.y) o.y /= (pMax.y - pMin.y);
        if (pMax.z > pMin.z) o.z /= (pMax.z - pMin.z);
        return o;
    }

    PBRT_HD void BoundingSphere(Point3f* center, float* radius) const {
        if (Degenerate()) {
            *center = Point3f(0.0f, 0.0f, 0.0f);
            *radius = 0.0f;
            return;
        }
        *center = Centroid();
        *radius = Distance(*center, pMax);
    }

    PBRT_HD void Expand(const Point3f& p) {
        pMin = Min(pMin, p);
        pMax = Max(pMax, p);
    }

    PBRT_HD void Expand(const Bounds3f& b) {
        pMin = Min(pMin, b.pMin);
        pMax = Max(pMax, b.pMax);
    }

    PBRT_HD void Expand(float delta) {
        Vec3f d(delta);
        pMin -= d;
        pMax += d;
    }

    PBRT_HD float DistanceSquared(const Point3f& p) const {
        float dx = fmaxf(0.0f, fmaxf(pMin.x - p.x, p.x - pMax.x));
        float dy = fmaxf(0.0f, fmaxf(pMin.y - p.y, p.y - pMax.y));
        float dz = fmaxf(0.0f, fmaxf(pMin.z - p.z, p.z - pMax.z));
        return dx * dx + dy * dy + dz * dz;
    }

    PBRT_HD bool IntersectP(const Ray& ray, float* hitt0 = nullptr, float* hitt1 = nullptr) const;

    PBRT_HD constexpr bool operator==(const Bounds3f& b) const {
        return pMin == b.pMin && pMax == b.pMax;
    }
    PBRT_HD constexpr bool operator!=(const Bounds3f& b) const { return !(*this == b); }
};

PBRT_HD Bounds3f Union(const Bounds3f& a, const Bounds3f& b) {
    Bounds3f r;
    r.pMin = Min(a.pMin, b.pMin);
    r.pMax = Max(a.pMax, b.pMax);
    return r;
}

PBRT_HD Bounds3f Union(const Bounds3f& b, const Point3f& p) {
    Bounds3f r;
    r.pMin = Min(b.pMin, p);
    r.pMax = Max(b.pMax, p);
    return r;
}

PBRT_HD Bounds3f Intersect(const Bounds3f& a, const Bounds3f& b) {
    Bounds3f r;
    r.pMin = Max(a.pMin, b.pMin);
    r.pMax = Min(a.pMax, b.pMax);
    return r;
}

PBRT_HD bool Overlaps(const Bounds3f& a, const Bounds3f& b) {
    bool x = (a.pMax.x >= b.pMin.x) && (a.pMin.x <= b.pMax.x);
    bool y = (a.pMax.y >= b.pMin.y) && (a.pMin.y <= b.pMax.y);
    bool z = (a.pMax.z >= b.pMin.z) && (a.pMin.z <= b.pMax.z);
    return x && y && z;
}

PBRT_HD bool Inside(const Point3f& p, const Bounds3f& b) {
    return p.x >= b.pMin.x && p.x <= b.pMax.x && p.y >= b.pMin.y && p.y <= b.pMax.y &&
           p.z >= b.pMin.z && p.z <= b.pMax.z;
}

PBRT_HD bool InsideExclusive(const Point3f& p, const Bounds3f& b) {
    return p.x >= b.pMin.x && p.x < b.pMax.x && p.y >= b.pMin.y && p.y < b.pMax.y &&
           p.z >= b.pMin.z && p.z < b.pMax.z;
}

PBRT_HD Bounds3f Expand(const Bounds3f& b, float delta) {
    Bounds3f r;
    Vec3f d(delta);
    r.pMin = b.pMin - d;
    r.pMax = b.pMax + d;
    return r;
}

PBRT_HD float DistanceSquared(const Point3f& p, const Bounds3f& b) {
    return b.DistanceSquared(p);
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

PBRT_HD bool Bounds3f::IntersectP(const Ray& ray, float* hitt0, float* hitt1) const {
    if (Degenerate() || !IsFinite(ray.o) || !IsFinite(ray.d) || !isfinite(ray.tMax) ||
        ray.tMax < 0.0f) {
        return false;
    }
    float t0 = 0.0f;
    float t1 = ray.tMax;
    for (int i = 0; i < 3; ++i) {
        float d = ray.d[i];
        if (d == 0.0f) {
            if (ray.o[i] < pMin[i] || ray.o[i] > pMax[i]) return false;
            continue;
        }
        float invRayDir = 1.0f / d;
        float tNear = (pMin[i] - ray.o[i]) * invRayDir;
        float tFar = (pMax[i] - ray.o[i]) * invRayDir;
        if (tNear > tFar) {
            float tmp = tNear;
            tNear = tFar;
            tFar = tmp;
        }
        tFar *= 1.0f + 2.0f * Gamma(3);
        t0 = (tNear > t0) ? tNear : t0;
        t1 = (tFar < t1) ? tFar : t1;
        if (t0 > t1) return false;
    }
    if (hitt0 != nullptr) *hitt0 = t0;
    if (hitt1 != nullptr) *hitt1 = t1;
    return true;
}

// PBRT v3 robust floating-point error ray origin offset
PBRT_HD Point3f OffsetRayOriginDist(const Point3f& p, float d, const Normal3f& n, const Vec3f& w) {
    Vec3f offset = d * Vec3f(n);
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

PBRT_HD float2 OctProjectUnit(const Vec3f& v) {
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
    return make_float2(Clamp(ox, -1.0f, 1.0f), Clamp(oy, -1.0f, 1.0f));
}

PBRT_HD float2 EncodeOctUnitFloat2(const Vec3f& vIn) {
    float len2 = LengthSquared(vIn);
    if (!(len2 > 1e-20f)) {
        return make_float2(0.0f, 0.0f);
    }
#if defined(__CUDA_ARCH__)
    Vec3f v = vIn * rsqrtf(len2);
#else
    Vec3f v = vIn * (1.0f / sqrtf(len2));
#endif
    return OctProjectUnit(v);
}

PBRT_HD Vec3f DecodeOctUnitFloat2(float2 enc) {
    float ox = Clamp(enc.x, -1.0f, 1.0f);
    float oy = Clamp(enc.y, -1.0f, 1.0f);
    float oz = 1.0f - fabsf(ox) - fabsf(oy);
    if (oz < 0.0f) {
        float nx = (1.0f - fabsf(oy)) * ((ox >= 0.0f) ? 1.0f : -1.0f);
        float ny = (1.0f - fabsf(ox)) * ((oy >= 0.0f) ? 1.0f : -1.0f);
        ox = nx;
        oy = ny;
    }
    Vec3f v(ox, oy, oz);
#if defined(__CUDA_ARCH__)
    return v * rsqrtf(fmaxf(LengthSquared(v), 1e-20f));
#else
    return Normalize(v);
#endif
}

PBRT_HD uint32_t EncodeOctUnit(const Vec3f& vIn) {
    float len2 = LengthSquared(vIn);
    if (!(len2 > 1e-20f)) {
        return 0u;
    }
#if defined(__CUDA_ARCH__)
    Vec3f v = vIn * rsqrtf(len2);
#else
    Vec3f v = vIn * (1.0f / sqrtf(len2));
#endif
    float2 enc = OctProjectUnit(v);
    int ix = static_cast<int>(rintf(enc.x * 32767.0f));
    int iy = static_cast<int>(rintf(enc.y * 32767.0f));
    uint32_t ux = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(ix)));
    uint32_t uy = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(iy)));
    return ux | (uy << 16u);
}

PBRT_HD uint32_t EncodeOctUnit(const Normal3f& nIn) {
    return EncodeOctUnit(Vec3f(nIn));
}

PBRT_HD Vec3f DecodeOctUnit(uint32_t packed) {
    int16_t ix = static_cast<int16_t>(packed & 0xFFFFu);
    int16_t iy = static_cast<int16_t>((packed >> 16u) & 0xFFFFu);
    return DecodeOctUnitFloat2(make_float2(static_cast<float>(ix) * (1.0f / 32767.0f),
                                           static_cast<float>(iy) * (1.0f / 32767.0f)));
}

PBRT_HD Normal3f DecodeOctNormal(uint32_t packed) {
    return Normal3f(DecodeOctUnit(packed));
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

    PBRT_HD static Frame FromZ(const Normal3f& n) { return FromZ(Vec3f(n)); }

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

    PBRT_HD static Frame FromZAndTangent(const Normal3f& n, const Vec3f& tangentHint) {
        return FromZAndTangent(Vec3f(n), tangentHint);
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
    if (!(LengthSquared(w) > 0.0f)) return 0.0f;
    float sin2 = Sin2Theta(w);
    if (!(sin2 > 0.0f)) return 0.0f;
    float denom = copysignf(fmaxf(fabsf(w.z), 1e-12f), w.z);
    return sqrtf(sin2) / denom;
}
PBRT_HD float Tan2Theta(const Vec3f& w) {
    if (!(LengthSquared(w) > 0.0f)) return 0.0f;
    float sin2 = Sin2Theta(w);
    if (!(sin2 > 0.0f)) return 0.0f;
    return sin2 / fmaxf(Cos2Theta(w), 1e-24f);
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

PBRT_HD Vec3f Reflect(const Vec3f& wo, const Normal3f& n) {
    return -wo + 2.0f * Dot(wo, n) * Vec3f(n);
}

PBRT_HD bool Refract(const Vec3f& wi, const Normal3f& n, float eta, Vec3f* wt) {
    float cosThetaI = Dot(n, wi);
    float sin2ThetaI = fmaxf(0.0f, 1.0f - cosThetaI * cosThetaI);
    float sin2ThetaT = eta * eta * sin2ThetaI;
    if (sin2ThetaT >= 1.0f) return false;
    float cosThetaT = sqrtf(1.0f - sin2ThetaT);
    *wt = eta * -wi + (eta * cosThetaI - cosThetaT) * Vec3f(n);
    return true;
}

PBRT_HD bool Refract(const Vec3f& wi, const Vec3f& n, float eta, Vec3f* wt) {
    return Refract(wi, Normal3f(n), eta, wt);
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

#include "core/interval.cuh"
