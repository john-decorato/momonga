#pragma once

#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

struct alignas(16) Quaternion {
    float x;
    float y;
    float z;
    float w;

    PBRT_HD static Quaternion Identity() { return {0.0f, 0.0f, 0.0f, 1.0f}; }

    PBRT_HD static float Dot(const Quaternion& a, const Quaternion& b) {
        return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }

    PBRT_HD static Quaternion Normalize(const Quaternion& q) {
        float len2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        if (len2 > 1e-12f) {
            float inv = 1.0f / sqrtf(len2);
            return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
        }
        return Identity();
    }

    PBRT_HD Quaternion Normalized() const { return Normalize(*this); }

    PBRT_HD Quaternion Conjugate() const { return {-x, -y, -z, w}; }

    PBRT_HD Quaternion Inverse() const {
        float len2 = x * x + y * y + z * z + w * w;
        if (len2 > 1e-20f) {
            float inv = 1.0f / len2;
            return {-x * inv, -y * inv, -z * inv, w * inv};
        }
        return Identity();
    }

    PBRT_HD Quaternion operator-() const { return {-x, -y, -z, -w}; }
    PBRT_HD Quaternion operator+(const Quaternion& o) const {
        return {x + o.x, y + o.y, z + o.z, w + o.w};
    }
    PBRT_HD Quaternion operator-(const Quaternion& o) const {
        return {x - o.x, y - o.y, z - o.z, w - o.w};
    }
    PBRT_HD Quaternion operator*(float s) const { return {x * s, y * s, z * s, w * s}; }
    PBRT_HD Quaternion operator*(const Quaternion& o) const { return Mul(*this, o); }
    PBRT_HD Quaternion operator/(float s) const {
        float inv = 1.0f / s;
        return {x * inv, y * inv, z * inv, w * inv};
    }

    PBRT_HD Quaternion& operator+=(const Quaternion& o) {
        x += o.x;
        y += o.y;
        z += o.z;
        w += o.w;
        return *this;
    }
    PBRT_HD Quaternion& operator-=(const Quaternion& o) {
        x -= o.x;
        y -= o.y;
        z -= o.z;
        w -= o.w;
        return *this;
    }
    PBRT_HD Quaternion& operator*=(float s) {
        x *= s;
        y *= s;
        z *= s;
        w *= s;
        return *this;
    }
    PBRT_HD Quaternion& operator*=(const Quaternion& o) {
        *this = Mul(*this, o);
        return *this;
    }
    PBRT_HD Quaternion& operator/=(float s) {
        float inv = 1.0f / s;
        x *= inv;
        y *= inv;
        z *= inv;
        w *= inv;
        return *this;
    }

    PBRT_HD constexpr bool operator==(const Quaternion& o) const {
        return x == o.x && y == o.y && z == o.z && w == o.w;
    }
    PBRT_HD constexpr bool operator!=(const Quaternion& o) const { return !(*this == o); }

    PBRT_HD static Quaternion Mul(const Quaternion& a, const Quaternion& b) {
        return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
                a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
    }

    PBRT_HD static Quaternion FromAxisAngle(const Vec3f& axis, float rad) {
        float len2 = LengthSquared(axis);
        Vec3f a = (len2 > 1e-12f) ? (axis / sqrtf(len2)) : Vec3f(0.0f, 0.0f, 1.0f);
        float half = 0.5f * rad;
        float s = sinf(half);
        float c = cosf(half);
        return Normalize({a.x * s, a.y * s, a.z * s, c});
    }

    PBRT_HD static Quaternion FromMat3x3(const float m[9]) {
        float tr = m[0] + m[4] + m[8];
        Quaternion q{};
        if (tr > 0.0f) {
            float s = sqrtf(fmaxf(1e-12f, tr + 1.0f)) * 2.0f;
            float invS = 1.0f / s;
            q.w = 0.25f * s;
            q.x = (m[7] - m[5]) * invS;
            q.y = (m[2] - m[6]) * invS;
            q.z = (m[3] - m[1]) * invS;
        } else if (m[0] >= m[4] && m[0] >= m[8]) {
            float s = sqrtf(fmaxf(1e-12f, 1.0f + m[0] - m[4] - m[8])) * 2.0f;
            float invS = 1.0f / s;
            q.w = (m[7] - m[5]) * invS;
            q.x = 0.25f * s;
            q.y = (m[1] + m[3]) * invS;
            q.z = (m[2] + m[6]) * invS;
        } else if (m[4] >= m[8]) {
            float s = sqrtf(fmaxf(1e-12f, 1.0f + m[4] - m[0] - m[8])) * 2.0f;
            float invS = 1.0f / s;
            q.w = (m[2] - m[6]) * invS;
            q.x = (m[1] + m[3]) * invS;
            q.y = 0.25f * s;
            q.z = (m[5] + m[7]) * invS;
        } else {
            float s = sqrtf(fmaxf(1e-12f, 1.0f + m[8] - m[0] - m[4])) * 2.0f;
            float invS = 1.0f / s;
            q.w = (m[3] - m[1]) * invS;
            q.x = (m[2] + m[6]) * invS;
            q.y = (m[5] + m[7]) * invS;
            q.z = 0.25f * s;
        }
        return Normalize(q);
    }

    PBRT_HD void ToMat3x3(float out[9]) const {
        float xx = x * x;
        float yy = y * y;
        float zz = z * z;
        float xy = x * y;
        float xz = x * z;
        float yz = y * z;
        float xw = x * w;
        float yw = y * w;
        float zw = z * w;

        out[0] = 1.0f - 2.0f * (yy + zz);
        out[1] = 2.0f * (xy - zw);
        out[2] = 2.0f * (xz + yw);
        out[3] = 2.0f * (xy + zw);
        out[4] = 1.0f - 2.0f * (xx + zz);
        out[5] = 2.0f * (yz - xw);
        out[6] = 2.0f * (xz - yw);
        out[7] = 2.0f * (yz + xw);
        out[8] = 1.0f - 2.0f * (xx + yy);
    }

    PBRT_HD Vec3f Rotate(const Vec3f& v) const {
        Vec3f qv(x, y, z);
        Vec3f t = 2.0f * Cross(qv, v);
        return v + w * t + Cross(qv, t);
    }

    PBRT_HD static Quaternion Slerp(const Quaternion& q0, const Quaternion& q1In, float t) {
        Quaternion q1 = q1In;
        float dot = Dot(q0, q1);
        if (dot < 0.0f) {
            dot = -dot;
            q1 = {-q1.x, -q1.y, -q1.z, -q1.w};
        }
        if (dot > 0.9995f) {
            return Normalize({q0.x + t * (q1.x - q0.x), q0.y + t * (q1.y - q0.y),
                              q0.z + t * (q1.z - q0.z), q0.w + t * (q1.w - q0.w)});
        }
        float theta0 = acosf(Clamp(dot, -1.0f, 1.0f));
        float theta = theta0 * t;
        float sinTheta = sinf(theta);
        float sinTheta0 = sinf(theta0);
        float s0 = cosf(theta) - dot * (sinTheta / sinTheta0);
        float s1 = sinTheta / sinTheta0;
        return Normalize({s0 * q0.x + s1 * q1.x, s0 * q0.y + s1 * q1.y, s0 * q0.z + s1 * q1.z,
                          s0 * q0.w + s1 * q1.w});
    }

    PBRT_HD static float AngleBetween(const Quaternion& a, const Quaternion& b) {
        float d = fabsf(Dot(a, b));
        return 2.0f * acosf(Clamp(d, 0.0f, 1.0f));
    }
};
static_assert(sizeof(Quaternion) == 16, "Quaternion must be 16 bytes");
static_assert(alignof(Quaternion) == 16, "Quaternion must be 16-byte aligned");

PBRT_HD Quaternion operator*(float s, const Quaternion& q) {
    return q * s;
}

PBRT_HD Quaternion CameraBasisToQuaternion(const Vec3f& rightUnflipped, const Vec3f& up,
                                           const Vec3f& forward) {
    Vec3f negFwd = -forward;
    float rot[9] = {
        rightUnflipped.x, up.x, negFwd.x, //
        rightUnflipped.y, up.y, negFwd.y, //
        rightUnflipped.z, up.z, negFwd.z, //
    };
    return Quaternion::FromMat3x3(rot);
}

struct alignas(16) GpuDecomposedTransform {
    float tx;
    float ty;
    float tz;
    float time;
    float qx;
    float qy;
    float qz;
    float qw;
    float sx;
    float a;
    float b;
    float sy;
    float c;
    float sz;
    float pad0 = 0.0f;
    float pad1 = 0.0f;
};
static_assert(sizeof(GpuDecomposedTransform) == 64, "GpuDecomposedTransform must be 64 bytes");
static_assert(alignof(GpuDecomposedTransform) == 16,
              "GpuDecomposedTransform must be 16-byte aligned");

PBRT_HD GpuDecomposedTransform DecomposeAffine3x4ToSRT(const float m[12], float time = 0.0f) {
    GpuDecomposedTransform d{};
    d.tx = m[3];
    d.ty = m[7];
    d.tz = m[11];
    d.time = time;

    Vec3f c0(m[0], m[4], m[8]);
    Vec3f c1(m[1], m[5], m[9]);
    Vec3f c2(m[2], m[6], m[10]);

    float sx = Length(c0);
    Vec3f r0 = (sx > 1e-12f) ? (c0 / sx) : Vec3f(1.0f, 0.0f, 0.0f);
    if (sx <= 1e-12f) sx = 0.0f;

    float a = Dot(r0, c1);
    Vec3f u1 = c1 - a * r0;
    float sy = Length(u1);
    Vec3f r1;
    if (sy > 1e-12f) {
        r1 = u1 / sy;
    } else {
        sy = 0.0f;
        Vec3f fallback = (fabsf(r0.x) < 0.9f) ? Vec3f(1.0f, 0.0f, 0.0f) : Vec3f(0.0f, 1.0f, 0.0f);
        r1 = Normalize(Cross(r0, fallback));
    }

    Vec3f r2 = Normalize(Cross(r0, r1));
    float b = Dot(r0, c2);
    float c = Dot(r1, c2);
    float sz = Dot(r2, c2);

    float rot[9] = {
        r0.x, r1.x, r2.x, //
        r0.y, r1.y, r2.y, //
        r0.z, r1.z, r2.z, //
    };
    Quaternion q = Quaternion::FromMat3x3(rot);
    d.qx = q.x;
    d.qy = q.y;
    d.qz = q.z;
    d.qw = q.w;
    d.sx = sx;
    d.a = a;
    d.b = b;
    d.sy = sy;
    d.c = c;
    d.sz = sz;
    d.pad0 = 0.0f;
    d.pad1 = 0.0f;
    return d;
}

PBRT_HD void ComposeSRTToAffine3x4(const GpuDecomposedTransform& d, float out[12]) {
    float rot[9];
    Quaternion{d.qx, d.qy, d.qz, d.qw}.ToMat3x3(rot);

    out[0] = rot[0] * d.sx;
    out[1] = rot[0] * d.a + rot[1] * d.sy;
    out[2] = rot[0] * d.b + rot[1] * d.c + rot[2] * d.sz;
    out[3] = d.tx;

    out[4] = rot[3] * d.sx;
    out[5] = rot[3] * d.a + rot[4] * d.sy;
    out[6] = rot[3] * d.b + rot[4] * d.c + rot[5] * d.sz;
    out[7] = d.ty;

    out[8] = rot[6] * d.sx;
    out[9] = rot[6] * d.a + rot[7] * d.sy;
    out[10] = rot[6] * d.b + rot[7] * d.c + rot[8] * d.sz;
    out[11] = d.tz;
}

PBRT_HD GpuDecomposedTransform InterpolateSRTDecomposed(const GpuDecomposedTransform& d0,
                                                        const GpuDecomposedTransform& d1, float u) {
    GpuDecomposedTransform r{};
    r.tx = d0.tx + u * (d1.tx - d0.tx);
    r.ty = d0.ty + u * (d1.ty - d0.ty);
    r.tz = d0.tz + u * (d1.tz - d0.tz);
    r.time = d0.time + u * (d1.time - d0.time);

    Quaternion q = Quaternion::Slerp({d0.qx, d0.qy, d0.qz, d0.qw}, {d1.qx, d1.qy, d1.qz, d1.qw}, u);
    r.qx = q.x;
    r.qy = q.y;
    r.qz = q.z;
    r.qw = q.w;

    r.sx = d0.sx + u * (d1.sx - d0.sx);
    r.a = d0.a + u * (d1.a - d0.a);
    r.b = d0.b + u * (d1.b - d0.b);
    r.sy = d0.sy + u * (d1.sy - d0.sy);
    r.c = d0.c + u * (d1.c - d0.c);
    r.sz = d0.sz + u * (d1.sz - d0.sz);
    r.pad0 = 0.0f;
    r.pad1 = 0.0f;
    return r;
}

PBRT_HD void InterpolateSRT(const GpuDecomposedTransform& d0, const GpuDecomposedTransform& d1,
                            float u, float out[12]) {
    GpuDecomposedTransform interp = InterpolateSRTDecomposed(d0, d1, u);
    ComposeSRTToAffine3x4(interp, out);
}

PBRT_HD GpuDecomposedTransform EvaluateTransformKeysDecomposedAtTime(
    const GpuDecomposedTransform* keys, uint32_t count, float rayTime) {
    if (keys == nullptr || count == 0u) {
        GpuDecomposedTransform id{};
        id.time = rayTime;
        id.qw = 1.0f;
        id.sx = 1.0f;
        id.sy = 1.0f;
        id.sz = 1.0f;
        return id;
    }
    if (count == 1u || rayTime <= keys[0].time) {
        return keys[0];
    }
    if (rayTime >= keys[count - 1u].time) {
        return keys[count - 1u];
    }
    uint32_t lo = 0u;
    uint32_t hi = count - 1u;
    while (lo + 1u < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1u);
        if (keys[mid].time <= rayTime) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    float dt = fmaxf(1e-8f, keys[lo + 1u].time - keys[lo].time);
    float u = Clamp((rayTime - keys[lo].time) / dt, 0.0f, 1.0f);
    return InterpolateSRTDecomposed(keys[lo], keys[lo + 1u], u);
}

PBRT_HD void EvaluateTransformKeysAtTime(const GpuDecomposedTransform* keys, uint32_t count,
                                         float rayTime, float out[12]) {
    if (keys == nullptr || count == 0u) {
        for (int i = 0; i < 12; ++i) {
            out[i] = (i == 0 || i == 5 || i == 10) ? 1.0f : 0.0f;
        }
        return;
    }
    ComposeSRTToAffine3x4(EvaluateTransformKeysDecomposedAtTime(keys, count, rayTime), out);
}

} // namespace pbrt
