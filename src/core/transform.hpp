#pragma once

#include "core/math.cuh"
#include "core/quaternion.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace pbrt {

// Row-major 4x4 transformation matrix for host scene/PBRT/glTF parsing.
struct Mat4f {
    std::array<float, 16> m{
        1.0f, 0.0f, 0.0f, 0.0f, //
        0.0f, 1.0f, 0.0f, 0.0f, //
        0.0f, 0.0f, 1.0f, 0.0f, //
        0.0f, 0.0f, 0.0f, 1.0f,
    };

    float& operator()(int r, int c) { return m[static_cast<size_t>(r) * 4 + c]; }
    float operator()(int r, int c) const { return m[static_cast<size_t>(r) * 4 + c]; }

    static Mat4f Identity() { return Mat4f{}; }

    static Mat4f Translate(const Vec3f& t) {
        Mat4f r;
        r(0, 3) = t.x;
        r(1, 3) = t.y;
        r(2, 3) = t.z;
        return r;
    }

    static Mat4f Scale(const Vec3f& s) {
        Mat4f r;
        r(0, 0) = s.x;
        r(1, 1) = s.y;
        r(2, 2) = s.z;
        return r;
    }

    static Mat4f Rotate(float angleDeg, const Vec3f& axis) {
        Vec3f a = Normalize(axis);
        float rad = Radians(angleDeg);
        float s = sinf(rad);
        float c = cosf(rad);
        float omc = 1.0f - c;

        Mat4f r;
        r(0, 0) = a.x * a.x + (1.0f - a.x * a.x) * c;
        r(0, 1) = a.x * a.y * omc - a.z * s;
        r(0, 2) = a.x * a.z * omc + a.y * s;

        r(1, 0) = a.x * a.y * omc + a.z * s;
        r(1, 1) = a.y * a.y + (1.0f - a.y * a.y) * c;
        r(1, 2) = a.y * a.z * omc - a.x * s;

        r(2, 0) = a.x * a.z * omc - a.y * s;
        r(2, 1) = a.y * a.z * omc + a.x * s;
        r(2, 2) = a.z * a.z + (1.0f - a.z * a.z) * c;
        return r;
    }

    static Mat4f FromColMajor(const float* colMajor16) {
        Mat4f r;
        for (int c = 0; c < 4; ++c) {
            for (int row = 0; row < 4; ++row) {
                r(row, c) = colMajor16[c * 4 + row];
            }
        }
        return r;
    }

    static Mat4f FromEulerZYX(const Vec3f& eulerDeg) {
        return Rotate(eulerDeg.z, Vec3f(0.0f, 0.0f, 1.0f)) *
               Rotate(eulerDeg.y, Vec3f(0.0f, 1.0f, 0.0f)) *
               Rotate(eulerDeg.x, Vec3f(1.0f, 0.0f, 0.0f));
    }

    static Mat4f FromTRS(const Vec3f& t, const Quaternion& q, const Vec3f& s) {
        Quaternion qn = Quaternion::Normalize(q);
        float rot[9];
        qn.ToMat3x3(rot);

        Mat4f r;
        r(0, 0) = rot[0] * s.x;
        r(0, 1) = rot[1] * s.y;
        r(0, 2) = rot[2] * s.z;
        r(0, 3) = t.x;

        r(1, 0) = rot[3] * s.x;
        r(1, 1) = rot[4] * s.y;
        r(1, 2) = rot[5] * s.z;
        r(1, 3) = t.y;

        r(2, 0) = rot[6] * s.x;
        r(2, 1) = rot[7] * s.y;
        r(2, 2) = rot[8] * s.z;
        r(2, 3) = t.z;
        return r;
    }

    static Mat4f FromTRS(const Vec3f& t, const float q[4], const Vec3f& s) {
        return FromTRS(t, Quaternion{q[0], q[1], q[2], q[3]}, s);
    }

    float Determinant3x3() const {
        return m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) +
               m[2] * (m[4] * m[9] - m[5] * m[8]);
    }

    static Mat4f Multiply(const Mat4f& a, const Mat4f& b) {
        Mat4f r;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    sum += a(i, k) * b(k, j);
                }
                r(i, j) = sum;
            }
        }
        return r;
    }

    Mat4f operator*(const Mat4f& rhs) const { return Multiply(*this, rhs); }

    Mat4f Inverse() const {
        float inv[16]{};
        inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] +
                 m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
        inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] -
                 m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
        inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] +
                 m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
        inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] -
                  m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];

        inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] -
                 m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
        inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] +
                 m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
        inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] -
                 m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
        inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] +
                  m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];

        inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] +
                 m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
        inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] -
                 m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
        inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] +
                  m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
        inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] -
                  m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];

        inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] -
                 m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
        inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] +
                 m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
        inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] -
                  m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
        inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] +
                  m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];

        float det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
        if (fabsf(det) < 1e-12f) {
            return Identity();
        }
        float invDet = 1.0f / det;
        Mat4f out;
        for (int i = 0; i < 16; ++i) {
            out.m[static_cast<size_t>(i)] = inv[i] * invDet;
        }
        return out;
    }

    Point3f TransformPoint(const Point3f& p) const {
        float x = m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3];
        float y = m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7];
        float z = m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11];
        float w = m[12] * p.x + m[13] * p.y + m[14] * p.z + m[15];
        if (w != 1.0f && fabsf(w) > 1e-12f) {
            float invW = 1.0f / w;
            return {x * invW, y * invW, z * invW};
        }
        return {x, y, z};
    }

    Vec3f TransformVector(const Vec3f& v) const {
        return {
            m[0] * v.x + m[1] * v.y + m[2] * v.z,
            m[4] * v.x + m[5] * v.y + m[6] * v.z,
            m[8] * v.x + m[9] * v.y + m[10] * v.z,
        };
    }

    Normal3f TransformNormal(const Normal3f& n, const Mat4f& inv) const {
        // Inverse-transpose multiply: M^-T * n
        Vec3f res(inv(0, 0) * n.x + inv(1, 0) * n.y + inv(2, 0) * n.z,
                  inv(0, 1) * n.x + inv(1, 1) * n.y + inv(2, 1) * n.z,
                  inv(0, 2) * n.x + inv(1, 2) * n.y + inv(2, 2) * n.z);
        return Normalize(res);
    }
};

using InstanceTransformsAtKey = std::vector<Mat4f>;
using InstanceKeyframesByTime = std::vector<InstanceTransformsAtKey>;

// Row-major 3x4 affine transformation matrix (implicit bottom row [0, 0, 0, 1]).
struct Affine3x4 {
    std::array<float, 12> m{
        1.0f, 0.0f, 0.0f, 0.0f, //
        0.0f, 1.0f, 0.0f, 0.0f, //
        0.0f, 0.0f, 1.0f, 0.0f,
    };

    float& operator()(int r, int c) {
        return m[static_cast<size_t>(r) * 4u + static_cast<size_t>(c)];
    }
    float operator()(int r, int c) const {
        return m[static_cast<size_t>(r) * 4u + static_cast<size_t>(c)];
    }

    float* Data() { return m.data(); }
    const float* Data() const { return m.data(); }

    static Affine3x4 Identity() { return Affine3x4{}; }

    static Affine3x4 FromRowMajor(const float src[12]) {
        Affine3x4 out;
        for (size_t i = 0; i < 12u; ++i) {
            out.m[i] = src[i];
        }
        return out;
    }

    static Affine3x4 FromMat4f(const Mat4f& src) {
        Affine3x4 out;
        for (size_t i = 0; i < 12u; ++i) {
            out.m[i] = src.m[i];
        }
        return out;
    }

    Mat4f ToMat4f() const {
        Mat4f out = Mat4f::Identity();
        for (size_t i = 0; i < 12u; ++i) {
            out.m[i] = m[i];
        }
        return out;
    }

    void CopyTo(float dst[12]) const {
        for (size_t i = 0; i < 12u; ++i) {
            dst[i] = m[i];
        }
    }

    Point3f TransformPoint(const Point3f& p) const {
        return {
            m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
            m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
            m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11],
        };
    }

    Vec3f TransformVector(const Vec3f& v) const {
        return {
            m[0] * v.x + m[1] * v.y + m[2] * v.z,
            m[4] * v.x + m[5] * v.y + m[6] * v.z,
            m[8] * v.x + m[9] * v.y + m[10] * v.z,
        };
    }
};
static_assert(sizeof(Affine3x4) == 48, "Affine3x4 must be 48 bytes (12 floats)");
static_assert(alignof(Affine3x4) == alignof(float), "Affine3x4 must have float alignment");

inline Bounds3f TransformBounds(const Mat4f& m, const Bounds3f& b) {
    Bounds3f out;
    for (int mask = 0; mask < 8; ++mask) {
        Point3f c((mask & 1) ? b.pMax.x : b.pMin.x, (mask & 2) ? b.pMax.y : b.pMin.y,
                  (mask & 4) ? b.pMax.z : b.pMin.z);
        out.Expand(m.TransformPoint(c));
    }
    return out;
}

inline Bounds3f TransformBounds(const Affine3x4& o2w, const Bounds3f& local) {
    Bounds3f world;
    for (int mask = 0; mask < 8; ++mask) {
        Point3f c((mask & 1) ? local.pMax.x : local.pMin.x,
                  (mask & 2) ? local.pMax.y : local.pMin.y,
                  (mask & 4) ? local.pMax.z : local.pMin.z);
        world.Expand(o2w.TransformPoint(c));
    }
    return world;
}

inline Bounds3f MotionBoundsForKeys(const GpuDecomposedTransform* keys, size_t count,
                                    const Bounds3f& localBounds, float t0, float t1) {
    Bounds3f out;
    if (keys == nullptr || count == 0u) return localBounds;
    if (t1 < t0) std::swap(t0, t1);

    auto expandAtTime = [&](float t) {
        Affine3x4 m3x4;
        EvaluateTransformKeysAtTime(keys, static_cast<uint32_t>(count), t, m3x4.Data());
        out.Expand(TransformBounds(m3x4, localBounds));
    };

    if (count == 1u || t1 - t0 <= 1e-8f) {
        expandAtTime(t0);
        return out;
    }

    float totalRotRad = 0.0f;
    for (size_t i = 0; i + 1u < count; ++i) {
        Quaternion q0{keys[i].qx, keys[i].qy, keys[i].qz, keys[i].qw};
        Quaternion q1{keys[i + 1u].qx, keys[i + 1u].qy, keys[i + 1u].qz, keys[i + 1u].qw};
        totalRotRad += Quaternion::AngleBetween(q0, q1);
    }
    int steps = std::max(16, static_cast<int>(std::ceil(totalRotRad / 0.08f)));
    steps = std::min(steps, 256);

    for (int s = 0; s <= steps; ++s) {
        float u = static_cast<float>(s) / static_cast<float>(steps);
        expandAtTime(t0 + u * (t1 - t0));
    }
    for (size_t i = 0; i < count; ++i) {
        if (keys[i].time > t0 && keys[i].time < t1) {
            expandAtTime(keys[i].time);
        }
    }

    if (totalRotRad > 1e-4f) {
        float maxStepAngle = totalRotRad / static_cast<float>(steps);
        float sagittaFactor = 1.0f - cosf(0.5f * std::min(maxStepAngle, kPi));
        float maxCornerR = 0.0f;
        for (int mask = 0; mask < 8; ++mask) {
            Point3f c((mask & 1) ? localBounds.pMax.x : localBounds.pMin.x,
                      (mask & 2) ? localBounds.pMax.y : localBounds.pMin.y,
                      (mask & 4) ? localBounds.pMax.z : localBounds.pMin.z);
            maxCornerR = std::max(maxCornerR, Length(Vec3f(c.x, c.y, c.z)));
        }
        float maxScale = 1.0f;
        for (size_t i = 0; i < count; ++i) {
            const GpuDecomposedTransform& k = keys[i];
            float sc = std::max(std::max(fabsf(k.sx), fabsf(k.sy)), fabsf(k.sz)) + fabsf(k.a) +
                       fabsf(k.b) + fabsf(k.c);
            maxScale = std::max(maxScale, sc);
        }
        float pad = maxCornerR * maxScale * sagittaFactor * 1.5f;
        if (pad > 0.0f) {
            out.pMin -= Vec3f(pad);
            out.pMax += Vec3f(pad);
        }
    }
    return out;
}

struct AnimatedTransform {
    std::vector<GpuDecomposedTransform> keys;

    static AnimatedTransform FromMatrices(const std::vector<Mat4f>& mats, float tStart = 0.0f,
                                          float tEnd = 1.0f) {
        AnimatedTransform at;
        if (mats.empty()) return at;
        at.keys.reserve(mats.size());
        const size_t n = mats.size();
        for (size_t i = 0; i < n; ++i) {
            float u = (n > 1u) ? (static_cast<float>(i) / static_cast<float>(n - 1u)) : 0.0f;
            float t = tStart + u * (tEnd - tStart);
            GpuDecomposedTransform d = DecomposeAffine3x4ToSRT(mats[i].m.data(), t);
            if (!at.keys.empty()) {
                const GpuDecomposedTransform& prev = at.keys.back();
                float dot = prev.qx * d.qx + prev.qy * d.qy + prev.qz * d.qz + prev.qw * d.qw;
                if (dot < 0.0f) {
                    d.qx = -d.qx;
                    d.qy = -d.qy;
                    d.qz = -d.qz;
                    d.qw = -d.qw;
                }
            }
            at.keys.push_back(d);
        }
        return at;
    }

    bool HasMotion() const {
        if (keys.size() < 2u) return false;
        const GpuDecomposedTransform& k0 = keys[0];
        for (size_t i = 1; i < keys.size(); ++i) {
            const GpuDecomposedTransform& ki = keys[i];
            if (fabsf(ki.tx - k0.tx) > 1e-6f || fabsf(ki.ty - k0.ty) > 1e-6f ||
                fabsf(ki.tz - k0.tz) > 1e-6f || fabsf(ki.sx - k0.sx) > 1e-6f ||
                fabsf(ki.sy - k0.sy) > 1e-6f || fabsf(ki.sz - k0.sz) > 1e-6f ||
                fabsf(ki.a - k0.a) > 1e-6f || fabsf(ki.b - k0.b) > 1e-6f ||
                fabsf(ki.c - k0.c) > 1e-6f) {
                return true;
            }
            float qdot = fabsf(ki.qx * k0.qx + ki.qy * k0.qy + ki.qz * k0.qz + ki.qw * k0.qw);
            if (qdot < 0.999999f) return true;
        }
        return false;
    }

    GpuDecomposedTransform EvaluateDecomposed(float t) const {
        return EvaluateTransformKeysDecomposedAtTime(keys.data(),
                                                     static_cast<uint32_t>(keys.size()), t);
    }

    Mat4f Evaluate(float t) const {
        Affine3x4 m3x4;
        EvaluateTransformKeysAtTime(keys.data(), static_cast<uint32_t>(keys.size()), t,
                                    m3x4.Data());
        return m3x4.ToMat4f();
    }

    Bounds3f MotionBounds(const Bounds3f& localBounds, float t0, float t1) const {
        return MotionBoundsForKeys(keys.data(), keys.size(), localBounds, t0, t1);
    }
};

} // namespace pbrt
