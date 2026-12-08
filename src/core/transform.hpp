#pragma once

#include "core/math.cuh"

#include <array>
#include <cmath>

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

    static Mat4f FromTRS(const Vec3f& t, const float q[4], const Vec3f& s) {
        float x = q[0];
        float y = q[1];
        float z = q[2];
        float w = q[3];
        float len2 = x * x + y * y + z * z + w * w;
        if (len2 > 1e-12f) {
            float invLen = 1.0f / sqrtf(len2);
            x *= invLen;
            y *= invLen;
            z *= invLen;
            w *= invLen;
        } else {
            x = 0.0f;
            y = 0.0f;
            z = 0.0f;
            w = 1.0f;
        }

        float xx = x * x;
        float yy = y * y;
        float zz = z * z;
        float xy = x * y;
        float xz = x * z;
        float yz = y * z;
        float xw = x * w;
        float yw = y * w;
        float zw = z * w;

        Mat4f r;
        r(0, 0) = (1.0f - 2.0f * (yy + zz)) * s.x;
        r(0, 1) = 2.0f * (xy - zw) * s.y;
        r(0, 2) = 2.0f * (xz + yw) * s.z;
        r(0, 3) = t.x;

        r(1, 0) = 2.0f * (xy + zw) * s.x;
        r(1, 1) = (1.0f - 2.0f * (xx + zz)) * s.y;
        r(1, 2) = 2.0f * (yz - xw) * s.z;
        r(1, 3) = t.y;

        r(2, 0) = 2.0f * (xz - yw) * s.x;
        r(2, 1) = 2.0f * (yz + xw) * s.y;
        r(2, 2) = (1.0f - 2.0f * (xx + yy)) * s.z;
        r(2, 3) = t.z;
        return r;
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

} // namespace pbrt
