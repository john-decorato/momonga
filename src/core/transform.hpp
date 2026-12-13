#pragma once

#include "core/math.cuh"
#include "core/quaternion.cuh"
#include "core/ray_differential.cuh"

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace pbrt {

struct Mat4f {
    float m[16] = {
        1.0f, 0.0f, 0.0f, 0.0f, //
        0.0f, 1.0f, 0.0f, 0.0f, //
        0.0f, 0.0f, 1.0f, 0.0f, //
        0.0f, 0.0f, 0.0f, 1.0f,
    };

    PBRT_HD float& operator()(int r, int c) { return m[r * 4 + c]; }
    PBRT_HD float operator()(int r, int c) const { return m[r * 4 + c]; }

    PBRT_HD float* Data() { return m; }
    PBRT_HD const float* Data() const { return m; }

    PBRT_HD static Mat4f Identity() { return Mat4f{}; }

    PBRT_HD static Mat4f Translate(const Vec3f& t) {
        Mat4f r;
        r(0, 3) = t.x;
        r(1, 3) = t.y;
        r(2, 3) = t.z;
        return r;
    }

    PBRT_HD static Mat4f Scale(float x, float y, float z) {
        Mat4f r;
        r(0, 0) = x;
        r(1, 1) = y;
        r(2, 2) = z;
        return r;
    }

    PBRT_HD static Mat4f Scale(const Vec3f& s) { return Scale(s.x, s.y, s.z); }

    PBRT_HD static Mat4f RotateX(float angleDeg) {
        float rad = Radians(angleDeg);
        float s = sinf(rad);
        float c = cosf(rad);
        Mat4f r;
        r(1, 1) = c;
        r(1, 2) = -s;
        r(2, 1) = s;
        r(2, 2) = c;
        return r;
    }

    PBRT_HD static Mat4f RotateY(float angleDeg) {
        float rad = Radians(angleDeg);
        float s = sinf(rad);
        float c = cosf(rad);
        Mat4f r;
        r(0, 0) = c;
        r(0, 2) = s;
        r(2, 0) = -s;
        r(2, 2) = c;
        return r;
    }

    PBRT_HD static Mat4f RotateZ(float angleDeg) {
        float rad = Radians(angleDeg);
        float s = sinf(rad);
        float c = cosf(rad);
        Mat4f r;
        r(0, 0) = c;
        r(0, 1) = -s;
        r(1, 0) = s;
        r(1, 1) = c;
        return r;
    }

    PBRT_HD static Mat4f Rotate(float angleDeg, const Vec3f& axis) {
        if (LengthSquared(axis) <= 1e-20f) return Identity();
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

    PBRT_HD static Mat4f FromColMajor(const float* colMajor16) {
        Mat4f r;
        for (int c = 0; c < 4; ++c) {
            for (int row = 0; row < 4; ++row) {
                r(row, c) = colMajor16[c * 4 + row];
            }
        }
        return r;
    }

    PBRT_HD static Mat4f FromEulerZYX(const Vec3f& eulerDeg) {
        return RotateZ(eulerDeg.z) * RotateY(eulerDeg.y) * RotateX(eulerDeg.x);
    }

    PBRT_HD static Mat4f FromTRS(const Vec3f& t, const Quaternion& q, const Vec3f& s) {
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

    PBRT_HD static Mat4f FromTRS(const Vec3f& t, const float q[4], const Vec3f& s) {
        return FromTRS(t, Quaternion{q[0], q[1], q[2], q[3]}, s);
    }

    PBRT_HD float Determinant3x3() const {
        float c0 = DifferenceOfProducts(m[5], m[10], m[6], m[9]);
        float c1 = DifferenceOfProducts(m[4], m[10], m[6], m[8]);
        float c2 = DifferenceOfProducts(m[4], m[9], m[5], m[8]);
        return DifferenceOfProducts(m[0], c0, m[1], c1) + m[2] * c2;
    }

    PBRT_HD float Determinant() const {
        float s0 = DifferenceOfProducts(m[0], m[5], m[1], m[4]);
        float s1 = DifferenceOfProducts(m[0], m[6], m[2], m[4]);
        float s2 = DifferenceOfProducts(m[0], m[7], m[3], m[4]);
        float s3 = DifferenceOfProducts(m[1], m[6], m[2], m[5]);
        float s4 = DifferenceOfProducts(m[1], m[7], m[3], m[5]);
        float s5 = DifferenceOfProducts(m[2], m[7], m[3], m[6]);

        float c5 = DifferenceOfProducts(m[10], m[15], m[11], m[14]);
        float c4 = DifferenceOfProducts(m[9], m[15], m[11], m[13]);
        float c3 = DifferenceOfProducts(m[9], m[14], m[10], m[13]);
        float c2 = DifferenceOfProducts(m[8], m[15], m[11], m[12]);
        float c1 = DifferenceOfProducts(m[8], m[14], m[10], m[12]);
        float c0 = DifferenceOfProducts(m[8], m[13], m[9], m[12]);

        return DifferenceOfProducts(s0, c5, s1, c4) + DifferenceOfProducts(s2, c3, -s3, c2) +
               DifferenceOfProducts(s5, c0, s4, c1);
    }

    PBRT_HD Mat4f Transpose() const {
        Mat4f r;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                r(i, j) = (*this)(j, i);
            }
        }
        return r;
    }

    PBRT_HD static Mat4f Multiply(const Mat4f& a, const Mat4f& b) {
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

    PBRT_HD Mat4f operator*(const Mat4f& rhs) const { return Multiply(*this, rhs); }

    PBRT_HD bool operator==(const Mat4f& rhs) const {
        for (int i = 0; i < 16; ++i) {
            if (m[i] != rhs.m[i]) return false;
        }
        return true;
    }

    PBRT_HD bool operator!=(const Mat4f& rhs) const { return !(*this == rhs); }

    PBRT_HD Mat4f Inverse(bool* invertible = nullptr) const {
        int indxc[4] = {0, 0, 0, 0};
        int indxr[4] = {0, 0, 0, 0};
        int ipiv[4] = {0, 0, 0, 0};
        double minv[4][4]; // gpu-lint: allow-fp64
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                float entry = m[r * 4 + c];
                if (!isfinite(entry)) {
                    if (invertible != nullptr) *invertible = false;
                    return Identity();
                }
                minv[r][c] = static_cast<double>(entry); // gpu-lint: allow-fp64
            }
        }

        for (int i = 0; i < 4; ++i) {
            int irow = 0;
            int icol = 0;
            double big = 0.0; // gpu-lint: allow-fp64
            for (int j = 0; j < 4; ++j) {
                if (ipiv[j] != 1) {
                    for (int k = 0; k < 4; ++k) {
                        if (ipiv[k] == 0) {
                            double v = fabs(minv[j][k]); // gpu-lint: allow-fp64
                            if (v >= big) {
                                big = v;
                                irow = j;
                                icol = k;
                            }
                        } else if (ipiv[k] > 1) {
                            if (invertible != nullptr) *invertible = false;
                            return Identity();
                        }
                    }
                }
            }
            ++ipiv[icol];
            if (irow != icol) {
                for (int k = 0; k < 4; ++k) {
                    double tmp = minv[irow][k]; // gpu-lint: allow-fp64
                    minv[irow][k] = minv[icol][k];
                    minv[icol][k] = tmp;
                }
            }
            indxr[i] = irow;
            indxc[i] = icol;
            double pivot = minv[icol][icol];                // gpu-lint: allow-fp64
            if (!(fabs(pivot) > 0.0) || !isfinite(pivot)) { // gpu-lint: allow-fp64
                if (invertible != nullptr) *invertible = false;
                return Identity();
            }

            double pivinv = 1.0 / pivot; // gpu-lint: allow-fp64
            minv[icol][icol] = 1.0;      // gpu-lint: allow-fp64
            for (int j = 0; j < 4; ++j) {
                minv[icol][j] *= pivinv;
            }

            for (int j = 0; j < 4; ++j) {
                if (j != icol) {
                    double save = minv[j][icol]; // gpu-lint: allow-fp64
                    minv[j][icol] = 0.0;         // gpu-lint: allow-fp64
                    for (int k = 0; k < 4; ++k) {
                        minv[j][k] -= minv[icol][k] * save;
                    }
                }
            }
        }

        for (int j = 3; j >= 0; --j) {
            if (indxr[j] != indxc[j]) {
                for (int k = 0; k < 4; ++k) {
                    double tmp = minv[k][indxr[j]]; // gpu-lint: allow-fp64
                    minv[k][indxr[j]] = minv[k][indxc[j]];
                    minv[k][indxc[j]] = tmp;
                }
            }
        }

        double maxResidual = 0.0; // gpu-lint: allow-fp64
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                double prod = 0.0; // gpu-lint: allow-fp64
                for (int k = 0; k < 4; ++k) {
                    prod += static_cast<double>(m[r * 4 + k]) * minv[k][c]; // gpu-lint: allow-fp64
                }
                double expected = (r == c) ? 1.0 : 0.0; // gpu-lint: allow-fp64
                double err = fabs(prod - expected);     // gpu-lint: allow-fp64
                if (!isfinite(err) || err > maxResidual) {
                    maxResidual = err;
                }
            }
        }
        if (!(maxResidual <= 1e-3)) { // gpu-lint: allow-fp64
            if (invertible != nullptr) *invertible = false;
            return Identity();
        }

        Mat4f out;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                float val = static_cast<float>(minv[r][c]);
                if (!isfinite(val)) {
                    if (invertible != nullptr) *invertible = false;
                    return Identity();
                }
                out.m[r * 4 + c] = val;
            }
        }
        if (invertible != nullptr) *invertible = true;
        return out;
    }

    PBRT_HD Point3f TransformPoint(const Point3f& p) const {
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

    PBRT_HD Vec3f TransformVector(const Vec3f& v) const {
        return {
            m[0] * v.x + m[1] * v.y + m[2] * v.z,
            m[4] * v.x + m[5] * v.y + m[6] * v.z,
            m[8] * v.x + m[9] * v.y + m[10] * v.z,
        };
    }

    PBRT_HD Normal3f TransformNormal(const Normal3f& n, const Mat4f& inv) const {
        // Inverse-transpose multiply: M^-T * n
        Normal3f res(inv(0, 0) * n.x + inv(1, 0) * n.y + inv(2, 0) * n.z,
                     inv(0, 1) * n.x + inv(1, 1) * n.y + inv(2, 1) * n.z,
                     inv(0, 2) * n.x + inv(1, 2) * n.y + inv(2, 2) * n.z);
        return Normalize(res);
    }
};
static_assert(sizeof(Mat4f) == 64, "Mat4f must be 64 bytes (16 floats)");
static_assert(std::is_trivially_copyable_v<Mat4f> && std::is_standard_layout_v<Mat4f>,
              "Mat4f must be trivially copyable and standard layout");

using InstanceTransformsAtKey = std::vector<Mat4f>;
using InstanceKeyframesByTime = std::vector<InstanceTransformsAtKey>;

// Row-major 3x4 affine transformation matrix (implicit bottom row [0, 0, 0, 1]).
struct Affine3x4 {
    float m[12] = {
        1.0f, 0.0f, 0.0f, 0.0f, //
        0.0f, 1.0f, 0.0f, 0.0f, //
        0.0f, 0.0f, 1.0f, 0.0f,
    };

    PBRT_HD float& operator()(int r, int c) { return m[r * 4 + c]; }
    PBRT_HD float operator()(int r, int c) const { return m[r * 4 + c]; }

    PBRT_HD float* Data() { return m; }
    PBRT_HD const float* Data() const { return m; }

    PBRT_HD static Affine3x4 Identity() { return Affine3x4{}; }

    PBRT_HD static Affine3x4 FromRowMajor(const float src[12]) {
        Affine3x4 out;
        for (int i = 0; i < 12; ++i) {
            out.m[i] = src[i];
        }
        return out;
    }

    PBRT_HD static Affine3x4 FromMat4f(const Mat4f& src) {
        Affine3x4 out;
        for (int i = 0; i < 12; ++i) {
            out.m[i] = src.m[i];
        }
        return out;
    }

    PBRT_HD Mat4f ToMat4f() const {
        Mat4f out = Mat4f::Identity();
        for (int i = 0; i < 12; ++i) {
            out.m[i] = m[i];
        }
        return out;
    }

    PBRT_HD void CopyTo(float dst[12]) const {
        for (int i = 0; i < 12; ++i) {
            dst[i] = m[i];
        }
    }

    PBRT_HD Point3f TransformPoint(const Point3f& p) const {
        return {
            m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
            m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
            m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11],
        };
    }

    PBRT_HD Vec3f TransformVector(const Vec3f& v) const {
        return {
            m[0] * v.x + m[1] * v.y + m[2] * v.z,
            m[4] * v.x + m[5] * v.y + m[6] * v.z,
            m[8] * v.x + m[9] * v.y + m[10] * v.z,
        };
    }

    PBRT_HD bool operator==(const Affine3x4& rhs) const {
        for (int i = 0; i < 12; ++i) {
            if (m[i] != rhs.m[i]) return false;
        }
        return true;
    }

    PBRT_HD bool operator!=(const Affine3x4& rhs) const { return !(*this == rhs); }
};
static_assert(sizeof(Affine3x4) == 48, "Affine3x4 must be 48 bytes (12 floats)");
static_assert(alignof(Affine3x4) == alignof(float), "Affine3x4 must have float alignment");
static_assert(std::is_trivially_copyable_v<Affine3x4> && std::is_standard_layout_v<Affine3x4>,
              "Affine3x4 must be trivially copyable and standard layout");

PBRT_HD Bounds3f TransformBounds(const Mat4f& m, const Bounds3f& b) {
    if (b.Degenerate()) return Bounds3f{};
    Bounds3f out;
    for (int mask = 0; mask < 8; ++mask) {
        Point3f c((mask & 1) ? b.pMax.x : b.pMin.x, (mask & 2) ? b.pMax.y : b.pMin.y,
                  (mask & 4) ? b.pMax.z : b.pMin.z);
        out.Expand(m.TransformPoint(c));
    }
    return out;
}

PBRT_HD Bounds3f TransformBounds(const Affine3x4& o2w, const Bounds3f& local) {
    if (local.Degenerate()) return Bounds3f{};
    Bounds3f world;
    for (int mask = 0; mask < 8; ++mask) {
        Point3f c((mask & 1) ? local.pMax.x : local.pMin.x,
                  (mask & 2) ? local.pMax.y : local.pMin.y,
                  (mask & 4) ? local.pMax.z : local.pMin.z);
        world.Expand(o2w.TransformPoint(c));
    }
    return world;
}

struct Transform {
    Mat4f m;
    Mat4f mInv;

    Transform() = default;
    PBRT_HD explicit Transform(const Mat4f& mat) : m(mat), mInv(mat.Inverse()) {}
    PBRT_HD Transform(const Mat4f& mat, const Mat4f& inv) : m(mat), mInv(inv) {}

    PBRT_HD static Transform Identity() { return Transform{}; }

    PBRT_HD static Transform Translate(const Vec3f& delta) {
        return Transform(Mat4f::Translate(delta), Mat4f::Translate(-delta));
    }

    PBRT_HD static Transform Scale(float x, float y, float z) {
        Mat4f mat = Mat4f::Scale(x, y, z);
        if (x == 0.0f || y == 0.0f || z == 0.0f) {
            return Transform(mat, Mat4f::Identity());
        }
        return Transform(mat, Mat4f::Scale(1.0f / x, 1.0f / y, 1.0f / z));
    }

    PBRT_HD static Transform Scale(const Vec3f& s) { return Scale(s.x, s.y, s.z); }

    PBRT_HD static Transform RotateX(float angleDeg) {
        Mat4f r = Mat4f::RotateX(angleDeg);
        return Transform(r, r.Transpose());
    }

    PBRT_HD static Transform RotateY(float angleDeg) {
        Mat4f r = Mat4f::RotateY(angleDeg);
        return Transform(r, r.Transpose());
    }

    PBRT_HD static Transform RotateZ(float angleDeg) {
        Mat4f r = Mat4f::RotateZ(angleDeg);
        return Transform(r, r.Transpose());
    }

    PBRT_HD static Transform Rotate(float angleDeg, const Vec3f& axis) {
        Mat4f r = Mat4f::Rotate(angleDeg, axis);
        return Transform(r, r.Transpose());
    }

    // Right-handed PBRT LookAt (world-to-camera; camera +Z faces look, det = +1).
    PBRT_HD static Transform LookAt(const Point3f& pos, const Point3f& look, const Vec3f& up) {
        Vec3f rawDir = look - pos;
        if (LengthSquared(rawDir) <= 1e-20f) {
            return Identity();
        }
        Vec3f dir = Normalize(rawDir);
        Vec3f upNorm = (LengthSquared(up) > 1e-20f) ? Normalize(up) : Vec3f(0.0f, 1.0f, 0.0f);
        Vec3f rawRight = Cross(upNorm, dir);
        if (LengthSquared(rawRight) <= 1e-12f) {
            Vec3f fallback =
                (fabsf(dir.y) > 0.9f) ? Vec3f(0.0f, 0.0f, 1.0f) : Vec3f(0.0f, 1.0f, 0.0f);
            rawRight = Cross(fallback, dir);
        }
        Vec3f right = Normalize(rawRight);
        Vec3f newUp = Normalize(Cross(dir, right));

        Mat4f camToWorld;
        camToWorld(0, 0) = right.x;
        camToWorld(1, 0) = right.y;
        camToWorld(2, 0) = right.z;
        camToWorld(0, 1) = newUp.x;
        camToWorld(1, 1) = newUp.y;
        camToWorld(2, 1) = newUp.z;
        camToWorld(0, 2) = dir.x;
        camToWorld(1, 2) = dir.y;
        camToWorld(2, 2) = dir.z;
        camToWorld(0, 3) = pos.x;
        camToWorld(1, 3) = pos.y;
        camToWorld(2, 3) = pos.z;

        Vec3f posVec(pos);
        Mat4f worldToCam;
        worldToCam(0, 0) = right.x;
        worldToCam(0, 1) = right.y;
        worldToCam(0, 2) = right.z;
        worldToCam(0, 3) = -Dot(right, posVec);
        worldToCam(1, 0) = newUp.x;
        worldToCam(1, 1) = newUp.y;
        worldToCam(1, 2) = newUp.z;
        worldToCam(1, 3) = -Dot(newUp, posVec);
        worldToCam(2, 0) = dir.x;
        worldToCam(2, 1) = dir.y;
        worldToCam(2, 2) = dir.z;
        worldToCam(2, 3) = -Dot(dir, posVec);

        return Transform(worldToCam, camToWorld);
    }

    PBRT_HD static Transform Orthographic(float zNear, float zFar) {
        if (fabsf(zFar - zNear) <= 1e-12f) {
            return Identity();
        }
        return Scale(1.0f, 1.0f, 1.0f / (zFar - zNear)) * Translate(Vec3f(0.0f, 0.0f, -zNear));
    }

    PBRT_HD static Transform Perspective(float fovDeg, float zNear, float zFar) {
        if (fabsf(zFar - zNear) <= 1e-12f || fovDeg <= 0.0f || fovDeg >= 180.0f) {
            return Identity();
        }
        Mat4f persp;
        persp(2, 2) = zFar / (zFar - zNear);
        persp(2, 3) = -zFar * zNear / (zFar - zNear);
        persp(3, 2) = 1.0f;
        persp(3, 3) = 0.0f;
        float invTanAng = 1.0f / tanf(Radians(fovDeg) * 0.5f);
        return Scale(invTanAng, invTanAng, 1.0f) * Transform(persp);
    }

    PBRT_HD static Transform FromQuaternion(const Quaternion& q) {
        Quaternion qn = Quaternion::Normalize(q);
        float rot[9];
        qn.ToMat3x3(rot);
        Mat4f r;
        r(0, 0) = rot[0];
        r(0, 1) = rot[1];
        r(0, 2) = rot[2];
        r(1, 0) = rot[3];
        r(1, 1) = rot[4];
        r(1, 2) = rot[5];
        r(2, 0) = rot[6];
        r(2, 1) = rot[7];
        r(2, 2) = rot[8];
        return Transform(r, r.Transpose());
    }

    PBRT_HD static Transform FromTRS(const Vec3f& t, const Quaternion& q, const Vec3f& s) {
        return Translate(t) * FromQuaternion(q) * Scale(s);
    }

    PBRT_HD Transform Inverse() const { return Transform(mInv, m); }
    PBRT_HD Transform Transpose() const { return Transform(m.Transpose(), mInv.Transpose()); }
    PBRT_HD Transform operator*(const Transform& rhs) const {
        return Transform(m * rhs.m, rhs.mInv * mInv);
    }

    PBRT_HD bool operator==(const Transform& rhs) const { return m == rhs.m && mInv == rhs.mInv; }
    PBRT_HD bool operator!=(const Transform& rhs) const { return !(*this == rhs); }

    PBRT_HD bool IsIdentity() const {
        return m.m[0] == 1.0f && m.m[1] == 0.0f && m.m[2] == 0.0f && m.m[3] == 0.0f &&
               m.m[4] == 0.0f && m.m[5] == 1.0f && m.m[6] == 0.0f && m.m[7] == 0.0f &&
               m.m[8] == 0.0f && m.m[9] == 0.0f && m.m[10] == 1.0f && m.m[11] == 0.0f &&
               m.m[12] == 0.0f && m.m[13] == 0.0f && m.m[14] == 0.0f && m.m[15] == 1.0f;
    }

    PBRT_HD bool HasScale(float tolerance = 1e-3f) const {
        float la2 = LengthSquared((*this)(Vec3f(1.0f, 0.0f, 0.0f)));
        float lb2 = LengthSquared((*this)(Vec3f(0.0f, 1.0f, 0.0f)));
        float lc2 = LengthSquared((*this)(Vec3f(0.0f, 0.0f, 1.0f)));
        return fabsf(la2 - 1.0f) > tolerance || fabsf(lb2 - 1.0f) > tolerance ||
               fabsf(lc2 - 1.0f) > tolerance;
    }

    PBRT_HD bool SwapsHandedness() const { return m.Determinant3x3() < 0.0f; }

    PBRT_HD Point3f operator()(const Point3f& p) const { return m.TransformPoint(p); }

    PBRT_HD Point3f ApplyPoint(const Point3f& p, Vec3f* pError) const {
        float x = m.m[0] * p.x + m.m[1] * p.y + m.m[2] * p.z + m.m[3];
        float y = m.m[4] * p.x + m.m[5] * p.y + m.m[6] * p.z + m.m[7];
        float z = m.m[8] * p.x + m.m[9] * p.y + m.m[10] * p.z + m.m[11];
        float w = m.m[12] * p.x + m.m[13] * p.y + m.m[14] * p.z + m.m[15];

        float xAbsSum =
            fabsf(m.m[0] * p.x) + fabsf(m.m[1] * p.y) + fabsf(m.m[2] * p.z) + fabsf(m.m[3]);
        float yAbsSum =
            fabsf(m.m[4] * p.x) + fabsf(m.m[5] * p.y) + fabsf(m.m[6] * p.z) + fabsf(m.m[7]);
        float zAbsSum =
            fabsf(m.m[8] * p.x) + fabsf(m.m[9] * p.y) + fabsf(m.m[10] * p.z) + fabsf(m.m[11]);

        if (w != 1.0f && fabsf(w) > 1e-12f) {
            float invW = 1.0f / w;
            Point3f res(x * invW, y * invW, z * invW);
            if (pError != nullptr) {
                float wAbsSum = fabsf(m.m[12] * p.x) + fabsf(m.m[13] * p.y) + fabsf(m.m[14] * p.z) +
                                fabsf(m.m[15]);
                float absInvW = fabsf(invW);
                float g = Gamma(4);
                *pError = Vec3f(g * (xAbsSum * absInvW + fabsf(res.x) * wAbsSum * absInvW),
                                g * (yAbsSum * absInvW + fabsf(res.y) * wAbsSum * absInvW),
                                g * (zAbsSum * absInvW + fabsf(res.z) * wAbsSum * absInvW));
            }
            return res;
        }
        if (pError != nullptr) {
            *pError = Gamma(3) * Vec3f(xAbsSum, yAbsSum, zAbsSum);
        }
        return Point3f(x, y, z);
    }

    PBRT_HD Point3f ApplyPoint(const Point3f& p, const Vec3f& pErrorIn, Vec3f* pErrorOut) const {
        float x = m.m[0] * p.x + m.m[1] * p.y + m.m[2] * p.z + m.m[3];
        float y = m.m[4] * p.x + m.m[5] * p.y + m.m[6] * p.z + m.m[7];
        float z = m.m[8] * p.x + m.m[9] * p.y + m.m[10] * p.z + m.m[11];
        float w = m.m[12] * p.x + m.m[13] * p.y + m.m[14] * p.z + m.m[15];

        float g3 = Gamma(3);
        float g3p1 = g3 + 1.0f;
        float xErr =
            g3p1 * (fabsf(m.m[0]) * pErrorIn.x + fabsf(m.m[1]) * pErrorIn.y +
                    fabsf(m.m[2]) * pErrorIn.z) +
            g3 * (fabsf(m.m[0] * p.x) + fabsf(m.m[1] * p.y) + fabsf(m.m[2] * p.z) + fabsf(m.m[3]));
        float yErr =
            g3p1 * (fabsf(m.m[4]) * pErrorIn.x + fabsf(m.m[5]) * pErrorIn.y +
                    fabsf(m.m[6]) * pErrorIn.z) +
            g3 * (fabsf(m.m[4] * p.x) + fabsf(m.m[5] * p.y) + fabsf(m.m[6] * p.z) + fabsf(m.m[7]));
        float zErr = g3p1 * (fabsf(m.m[8]) * pErrorIn.x + fabsf(m.m[9]) * pErrorIn.y +
                             fabsf(m.m[10]) * pErrorIn.z) +
                     g3 * (fabsf(m.m[8] * p.x) + fabsf(m.m[9] * p.y) + fabsf(m.m[10] * p.z) +
                           fabsf(m.m[11]));

        if (w != 1.0f && fabsf(w) > 1e-12f) {
            float invW = 1.0f / w;
            Point3f res(x * invW, y * invW, z * invW);
            if (pErrorOut != nullptr) {
                float wErr = g3p1 * (fabsf(m.m[12]) * pErrorIn.x + fabsf(m.m[13]) * pErrorIn.y +
                                     fabsf(m.m[14]) * pErrorIn.z) +
                             g3 * (fabsf(m.m[12] * p.x) + fabsf(m.m[13] * p.y) +
                                   fabsf(m.m[14] * p.z) + fabsf(m.m[15]));
                float absInvW = fabsf(invW);
                float g1 = Gamma(1);
                *pErrorOut =
                    Vec3f((1.0f + g1) * (xErr + fabsf(res.x) * wErr) * absInvW + g1 * fabsf(res.x),
                          (1.0f + g1) * (yErr + fabsf(res.y) * wErr) * absInvW + g1 * fabsf(res.y),
                          (1.0f + g1) * (zErr + fabsf(res.z) * wErr) * absInvW + g1 * fabsf(res.z));
            }
            return res;
        }
        if (pErrorOut != nullptr) {
            *pErrorOut = Vec3f(xErr, yErr, zErr);
        }
        return Point3f(x, y, z);
    }

    PBRT_HD Vec3f operator()(const Vec3f& v) const { return m.TransformVector(v); }

    PBRT_HD Normal3f operator()(const Normal3f& n) const {
        return Normal3f(mInv.m[0] * n.x + mInv.m[4] * n.y + mInv.m[8] * n.z,
                        mInv.m[1] * n.x + mInv.m[5] * n.y + mInv.m[9] * n.z,
                        mInv.m[2] * n.x + mInv.m[6] * n.y + mInv.m[10] * n.z);
    }

    PBRT_HD Ray operator()(const Ray& r) const {
        Vec3f oError;
        Point3f o = ApplyPoint(r.o, &oError);
        Vec3f d = (*this)(r.d);
        float tMax = r.tMax;
        float lengthSquared = LengthSquared(d);
        if (lengthSquared > 0.0f) {
            float dt = Dot(Abs(d), oError) / lengthSquared;
            o += d * dt;
            if (tMax < kInfinity) {
                tMax = fmaxf(0.0f, tMax - dt);
            }
        }
        return Ray(o, d, tMax);
    }

    PBRT_HD RayDifferential operator()(const RayDifferential& r) const {
        Ray tr = (*this)(static_cast<const Ray&>(r));
        RayDifferential ret(tr);
        ret.hasDifferentials = r.hasDifferentials;
        if (r.hasDifferentials) {
            ret.rxOrigin = (*this)(r.rxOrigin);
            ret.ryOrigin = (*this)(r.ryOrigin);
            ret.rxDirection = (*this)(r.rxDirection);
            ret.ryDirection = (*this)(r.ryDirection);
        }
        return ret;
    }

    PBRT_HD Bounds3f operator()(const Bounds3f& b) const { return TransformBounds(m, b); }
};
static_assert(sizeof(Transform) == 128, "Transform must be 128 bytes (2x Mat4f)");
static_assert(std::is_trivially_copyable_v<Transform> && std::is_standard_layout_v<Transform>,
              "Transform must be trivially copyable and standard layout");

namespace transform_detail {

PBRT_HD void ExpandMotionBoundsAtTime(const GpuDecomposedTransform* keys, uint32_t count, float t,
                                      const Bounds3f& localBounds, Bounds3f* out) {
    Affine3x4 m3x4;
    EvaluateTransformKeysAtTime(keys, count, t, m3x4.Data());
    out->Expand(TransformBounds(m3x4, localBounds));
}

} // namespace transform_detail

PBRT_HD Bounds3f MotionBoundsForKeys(const GpuDecomposedTransform* keys, size_t count,
                                     const Bounds3f& localBounds, float t0, float t1) {
    if (localBounds.Degenerate()) return Bounds3f{};
    if (keys == nullptr || count == 0u) return localBounds;
    if (t1 < t0) {
        float tmp = t0;
        t0 = t1;
        t1 = tmp;
    }

    const uint32_t countU32 = static_cast<uint32_t>(count);
    Bounds3f out;
    if (count == 1u || t1 - t0 <= 1e-8f) {
        transform_detail::ExpandMotionBoundsAtTime(keys, countU32, t0, localBounds, &out);
        return out;
    }

    float totalRotRad = 0.0f;
    for (size_t i = 0; i + 1u < count; ++i) {
        Quaternion q0{keys[i].qx, keys[i].qy, keys[i].qz, keys[i].qw};
        Quaternion q1{keys[i + 1u].qx, keys[i + 1u].qy, keys[i + 1u].qz, keys[i + 1u].qw};
        totalRotRad += Quaternion::AngleBetween(q0, q1);
    }
    int steps = static_cast<int>(ceilf(totalRotRad / 0.08f));
    if (steps < 16) steps = 16;
    if (steps > 256) steps = 256;

    for (int s = 0; s <= steps; ++s) {
        float u = static_cast<float>(s) / static_cast<float>(steps);
        transform_detail::ExpandMotionBoundsAtTime(keys, countU32, t0 + u * (t1 - t0), localBounds,
                                                   &out);
    }
    for (size_t i = 0; i < count; ++i) {
        if (keys[i].time > t0 && keys[i].time < t1) {
            transform_detail::ExpandMotionBoundsAtTime(keys, countU32, keys[i].time, localBounds,
                                                       &out);
        }
    }

    if (totalRotRad > 1e-4f) {
        float maxStepAngle = totalRotRad / static_cast<float>(steps);
        float sagittaFactor = 1.0f - cosf(0.5f * fminf(maxStepAngle, kPi));
        float maxCornerR = 0.0f;
        for (int mask = 0; mask < 8; ++mask) {
            Point3f c((mask & 1) ? localBounds.pMax.x : localBounds.pMin.x,
                      (mask & 2) ? localBounds.pMax.y : localBounds.pMin.y,
                      (mask & 4) ? localBounds.pMax.z : localBounds.pMin.z);
            maxCornerR = fmaxf(maxCornerR, Length(Vec3f(c.x, c.y, c.z)));
        }
        float maxScale = 1.0f;
        for (size_t i = 0; i < count; ++i) {
            const GpuDecomposedTransform& k = keys[i];
            float sc = fmaxf(fmaxf(fabsf(k.sx), fabsf(k.sy)), fabsf(k.sz)) + fabsf(k.a) +
                       fabsf(k.b) + fabsf(k.c);
            maxScale = fmaxf(maxScale, sc);
        }
        float pad = maxCornerR * maxScale * sagittaFactor * 1.5f;
        if (pad > 0.0f) {
            out.pMin -= Vec3f(pad);
            out.pMax += Vec3f(pad);
        }
    }
    return out;
}

struct AnimatedTransformView {
    const GpuDecomposedTransform* keys = nullptr;
    uint32_t count = 0u;

    PBRT_HD bool HasMotion() const {
        if (keys == nullptr || count < 2u) return false;
        const GpuDecomposedTransform& k0 = keys[0];
        for (uint32_t i = 1u; i < count; ++i) {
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

    PBRT_HD GpuDecomposedTransform EvaluateDecomposed(float t) const {
        return EvaluateTransformKeysDecomposedAtTime(keys, count, t);
    }

    PBRT_HD Mat4f EvaluateMat4f(float t) const {
        Affine3x4 m3x4;
        EvaluateTransformKeysAtTime(keys, count, t, m3x4.Data());
        return m3x4.ToMat4f();
    }

    PBRT_HD Transform EvaluateTransform(float t) const { return Transform(EvaluateMat4f(t)); }

    PBRT_HD Point3f operator()(float t, const Point3f& p) const {
        return EvaluateMat4f(t).TransformPoint(p);
    }

    PBRT_HD Vec3f operator()(float t, const Vec3f& v) const {
        return EvaluateMat4f(t).TransformVector(v);
    }

    PBRT_HD Normal3f operator()(float t, const Normal3f& n) const {
        return EvaluateTransform(t)(n);
    }

    PBRT_HD Ray operator()(float t, const Ray& r) const {
        return Transform(EvaluateMat4f(t), Mat4f::Identity())(r);
    }

    PBRT_HD RayDifferential operator()(float t, const RayDifferential& r) const {
        return Transform(EvaluateMat4f(t), Mat4f::Identity())(r);
    }

    PBRT_HD Bounds3f MotionBounds(const Bounds3f& localBounds, float t0, float t1) const {
        return MotionBoundsForKeys(keys, count, localBounds, t0, t1);
    }
};

struct FixedAnimatedTransform {
    GpuDecomposedTransform keys[2];

    PBRT_HD FixedAnimatedTransform() {
        keys[0] = DecomposeAffine3x4ToSRT(Affine3x4::Identity().Data(), 0.0f);
        keys[1] = DecomposeAffine3x4ToSRT(Affine3x4::Identity().Data(), 1.0f);
    }

    PBRT_HD FixedAnimatedTransform(const Mat4f& start, float startTime, const Mat4f& end,
                                   float endTime) {
        if (endTime < startTime) {
            keys[0] = DecomposeAffine3x4ToSRT(end.Data(), endTime);
            keys[1] = DecomposeAffine3x4ToSRT(start.Data(), startTime);
        } else {
            keys[0] = DecomposeAffine3x4ToSRT(start.Data(), startTime);
            keys[1] = DecomposeAffine3x4ToSRT(end.Data(), endTime);
        }
        float dot = keys[0].qx * keys[1].qx + keys[0].qy * keys[1].qy + keys[0].qz * keys[1].qz +
                    keys[0].qw * keys[1].qw;
        if (dot < 0.0f) {
            keys[1].qx = -keys[1].qx;
            keys[1].qy = -keys[1].qy;
            keys[1].qz = -keys[1].qz;
            keys[1].qw = -keys[1].qw;
        }
    }

    PBRT_HD FixedAnimatedTransform(const Transform& start, float startTime, const Transform& end,
                                   float endTime)
        : FixedAnimatedTransform(start.m, startTime, end.m, endTime) {}

    PBRT_HD FixedAnimatedTransform(const GpuDecomposedTransform& startKey,
                                   const GpuDecomposedTransform& endKey) {
        if (endKey.time < startKey.time) {
            keys[0] = endKey;
            keys[1] = startKey;
        } else {
            keys[0] = startKey;
            keys[1] = endKey;
        }
        float dot = keys[0].qx * keys[1].qx + keys[0].qy * keys[1].qy + keys[0].qz * keys[1].qz +
                    keys[0].qw * keys[1].qw;
        if (dot < 0.0f) {
            keys[1].qx = -keys[1].qx;
            keys[1].qy = -keys[1].qy;
            keys[1].qz = -keys[1].qz;
            keys[1].qw = -keys[1].qw;
        }
    }

    PBRT_HD AnimatedTransformView View() const { return AnimatedTransformView{keys, 2u}; }
    PBRT_HD bool HasMotion() const { return View().HasMotion(); }
    PBRT_HD GpuDecomposedTransform EvaluateDecomposed(float t) const {
        return View().EvaluateDecomposed(t);
    }
    PBRT_HD Mat4f EvaluateMat4f(float t) const { return View().EvaluateMat4f(t); }
    PBRT_HD Transform Evaluate(float t) const { return View().EvaluateTransform(t); }
    PBRT_HD Point3f operator()(float t, const Point3f& p) const { return View()(t, p); }
    PBRT_HD Vec3f operator()(float t, const Vec3f& v) const { return View()(t, v); }
    PBRT_HD Normal3f operator()(float t, const Normal3f& n) const { return View()(t, n); }
    PBRT_HD Ray operator()(float t, const Ray& r) const { return View()(t, r); }
    PBRT_HD RayDifferential operator()(float t, const RayDifferential& r) const {
        return View()(t, r);
    }
    PBRT_HD Bounds3f MotionBounds(const Bounds3f& localBounds, float t0, float t1) const {
        return View().MotionBounds(localBounds, t0, t1);
    }
};
static_assert(sizeof(FixedAnimatedTransform) == 128, "FixedAnimatedTransform must be 128 bytes");
static_assert(alignof(FixedAnimatedTransform) == 16,
              "FixedAnimatedTransform must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<FixedAnimatedTransform>,
              "FixedAnimatedTransform must be trivially copyable");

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
            GpuDecomposedTransform d = DecomposeAffine3x4ToSRT(mats[i].Data(), t);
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

    static AnimatedTransform FromTransforms(const std::vector<Transform>& xforms,
                                            float tStart = 0.0f, float tEnd = 1.0f) {
        std::vector<Mat4f> mats;
        mats.reserve(xforms.size());
        for (const Transform& xf : xforms) {
            mats.push_back(xf.m);
        }
        return FromMatrices(mats, tStart, tEnd);
    }

    AnimatedTransformView View() const {
        return AnimatedTransformView{keys.data(), static_cast<uint32_t>(keys.size())};
    }

    bool HasMotion() const { return View().HasMotion(); }
    GpuDecomposedTransform EvaluateDecomposed(float t) const {
        return View().EvaluateDecomposed(t);
    }
    Mat4f Evaluate(float t) const { return View().EvaluateMat4f(t); }
    Transform EvaluateTransform(float t) const { return View().EvaluateTransform(t); }
    Point3f operator()(float t, const Point3f& p) const { return View()(t, p); }
    Vec3f operator()(float t, const Vec3f& v) const { return View()(t, v); }
    Normal3f operator()(float t, const Normal3f& n) const { return View()(t, n); }
    Ray operator()(float t, const Ray& r) const { return View()(t, r); }
    RayDifferential operator()(float t, const RayDifferential& r) const { return View()(t, r); }
    Bounds3f MotionBounds(const Bounds3f& localBounds, float t0, float t1) const {
        return View().MotionBounds(localBounds, t0, t1);
    }
};

} // namespace pbrt
