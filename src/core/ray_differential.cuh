#pragma once

#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

inline constexpr float kMaxUvGrad = 4.0f;

struct alignas(16) GpuRayDiff {
    float4 rxO;
    float4 rxD;
    float4 ryO;
    float4 ryD;

    PBRT_HD bool IsValid() const { return rxO.w > 0.5f; }

    PBRT_HD static GpuRayDiff Invalid() {
        GpuRayDiff d{};
        d.rxO = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        d.rxD = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        d.ryO = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        d.ryD = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return d;
    }
};
static_assert(sizeof(GpuRayDiff) == 64, "GpuRayDiff must be 64 bytes");
static_assert(alignof(GpuRayDiff) == 16, "GpuRayDiff must be 16-byte aligned");

PBRT_HD GpuRayDiff MakeRayDiff(const Point3f& rxO, const Vec3f& rxD, const Point3f& ryO,
                               const Vec3f& ryD) {
    GpuRayDiff d{};
    d.rxO = make_float4(rxO.x, rxO.y, rxO.z, 1.0f);
    d.rxD = make_float4(rxD.x, rxD.y, rxD.z, 0.0f);
    d.ryO = make_float4(ryO.x, ryO.y, ryO.z, 0.0f);
    d.ryD = make_float4(ryD.x, ryD.y, ryD.z, 0.0f);
    return d;
}

struct RayDifferential : public Ray {
    bool hasDifferentials = false;
    Point3f rxOrigin;
    Point3f ryOrigin;
    Vec3f rxDirection;
    Vec3f ryDirection;

    RayDifferential() = default;
    PBRT_HD RayDifferential(const Point3f& orig, const Vec3f& dir, float tmax = kInfinity)
        : Ray(orig, dir, tmax), hasDifferentials(false) {}
    PBRT_HD explicit RayDifferential(const Ray& ray) : Ray(ray), hasDifferentials(false) {}

    PBRT_HD void ScaleDifferentials(float s) {
        rxOrigin = o + (rxOrigin - o) * s;
        ryOrigin = o + (ryOrigin - o) * s;
        rxDirection = d + (rxDirection - d) * s;
        ryDirection = d + (ryDirection - d) * s;
    }

    PBRT_HD GpuRayDiff ToGpuRayDiff() const {
        if (!hasDifferentials) {
            return GpuRayDiff::Invalid();
        }
        return MakeRayDiff(rxOrigin, rxDirection, ryOrigin, ryDirection);
    }

    PBRT_HD static RayDifferential FromRayAndGpuDiff(const Ray& ray, const GpuRayDiff& diff) {
        RayDifferential rd(ray);
        if (diff.IsValid()) {
            rd.hasDifferentials = true;
            rd.rxOrigin = Point3f(diff.rxO.x, diff.rxO.y, diff.rxO.z);
            rd.rxDirection = Vec3f(diff.rxD.x, diff.rxD.y, diff.rxD.z);
            rd.ryOrigin = Point3f(diff.ryO.x, diff.ryO.y, diff.ryO.z);
            rd.ryDirection = Vec3f(diff.ryD.x, diff.ryD.y, diff.ryD.z);
        }
        return rd;
    }
};

PBRT_HD float4 MakeIsoUvGrad(float footprint) {
    float f = (isfinite(footprint) && footprint > 0.0f) ? fminf(footprint, kMaxUvGrad) : 0.0f;
    return make_float4(f, 0.0f, 0.0f, f);
}

PBRT_HD bool ComputeTriangleSurfacePartials(const Point3f& v0, const Point3f& v1, const Point3f& v2,
                                            const Vec2f& uv0, const Vec2f& uv1, const Vec2f& uv2,
                                            Vec3f* dpdu, Vec3f* dpdv) {
    Vec2f duv02 = uv0 - uv2;
    Vec2f duv12 = uv1 - uv2;
    float det = duv02.x * duv12.y - duv02.y * duv12.x;
    if (fabsf(det) <= 1e-12f || !isfinite(det)) {
        return false;
    }
    float invDet = 1.0f / det;
    Vec3f dp02 = v0 - v2;
    Vec3f dp12 = v1 - v2;
    Vec3f pu = (duv12.y * dp02 - duv02.y * dp12) * invDet;
    Vec3f pv = (-duv12.x * dp02 + duv02.x * dp12) * invDet;
    if (!IsFinite(pu) || !IsFinite(pv) || LengthSquared(pu) <= 1e-20f ||
        LengthSquared(pv) <= 1e-20f) {
        return false;
    }
    *dpdu = pu;
    *dpdv = pv;
    return true;
}

PBRT_HD bool IntersectRayDiffPlane(const Point3f& p, const Normal3f& n, const GpuRayDiff& diff,
                                   float minDenom, Point3f* pxOut, Point3f* pyOut) {
    Point3f rxO(diff.rxO.x, diff.rxO.y, diff.rxO.z);
    Vec3f rxD(diff.rxD.x, diff.rxD.y, diff.rxD.z);
    Point3f ryO(diff.ryO.x, diff.ryO.y, diff.ryO.z);
    Vec3f ryD(diff.ryD.x, diff.ryD.y, diff.ryD.z);

    float denomX = Dot(n, rxD);
    float denomY = Dot(n, ryD);
    if (fabsf(denomX) < minDenom || fabsf(denomY) < minDenom) {
        return false;
    }
    float tx = Dot(n, p - rxO) / denomX;
    float ty = Dot(n, p - ryO) / denomY;
    if (!isfinite(tx) || !isfinite(ty) || tx < -1e-5f || ty < -1e-5f) {
        return false;
    }
    *pxOut = rxO + tx * rxD;
    *pyOut = ryO + ty * ryD;
    return true;
}

PBRT_HD float4 ComputeSurfaceUvGrad(const Point3f& p, const Normal3f& ng, const Vec3f& dpdu,
                                    const Vec3f& dpdv, const GpuRayDiff& diff,
                                    float fallbackFootprint) {
    if (!diff.IsValid()) {
        return MakeIsoUvGrad(fallbackFootprint);
    }
    Point3f px;
    Point3f py;
    if (!IntersectRayDiffPlane(p, ng, diff, 1e-7f, &px, &py)) {
        return MakeIsoUvGrad(fallbackFootprint);
    }

    Vec3f dpdx = px - p;
    Vec3f dpdy = py - p;

    int dim0 = 0;
    int dim1 = 1;
    float ax = fabsf(ng.x);
    float ay = fabsf(ng.y);
    float az = fabsf(ng.z);
    if (ax > ay && ax > az) {
        dim0 = 1;
        dim1 = 2;
    } else if (ay > az) {
        dim0 = 0;
        dim1 = 2;
    }

    float a00 = dpdu[dim0];
    float a01 = dpdv[dim0];
    float a10 = dpdu[dim1];
    float a11 = dpdv[dim1];
    float det = a00 * a11 - a01 * a10;
    if (fabsf(det) < 1e-12f || !isfinite(det)) {
        return MakeIsoUvGrad(fallbackFootprint);
    }

    float invDet = 1.0f / det;
    float dudx = (a11 * dpdx[dim0] - a01 * dpdx[dim1]) * invDet;
    float dvdx = (a00 * dpdx[dim1] - a10 * dpdx[dim0]) * invDet;
    float dudy = (a11 * dpdy[dim0] - a01 * dpdy[dim1]) * invDet;
    float dvdy = (a00 * dpdy[dim1] - a10 * dpdy[dim0]) * invDet;
    if (!isfinite(dudx) || !isfinite(dvdx) || !isfinite(dudy) || !isfinite(dvdy)) {
        return MakeIsoUvGrad(fallbackFootprint);
    }

    float lenX2 = dudx * dudx + dvdx * dvdx;
    if (lenX2 > kMaxUvGrad * kMaxUvGrad) {
        float s = kMaxUvGrad / sqrtf(lenX2);
        dudx *= s;
        dvdx *= s;
    }
    float lenY2 = dudy * dudy + dvdy * dvdy;
    if (lenY2 > kMaxUvGrad * kMaxUvGrad) {
        float s = kMaxUvGrad / sqrtf(lenY2);
        dudy *= s;
        dvdy *= s;
    }
    return make_float4(dudx, dvdx, dudy, dvdy);
}

PBRT_HD GpuRayDiff MakeConeRayDiff(const Point3f& p, const Vec3f& wi, float coneWidth,
                                   float coneSpread) {
    Frame f = Frame::FromZ(wi);
    float w = (isfinite(coneWidth) && coneWidth > 0.0f) ? coneWidth : 0.0f;
    float s = (isfinite(coneSpread) && coneSpread > 0.0f) ? coneSpread : 0.0f;
    Point3f rxO = p + f.x * w;
    Vec3f rxD = Normalize(wi + f.x * s);
    Point3f ryO = p + f.y * w;
    Vec3f ryD = Normalize(wi + f.y * s);
    return MakeRayDiff(rxO, rxD, ryO, ryD);
}

PBRT_HD GpuRayDiff TransferSpecularRayDiff(const Point3f& p, const Normal3f& ng, const Vec3f& wo,
                                           const Vec3f& wi, float etaIncOverTrans,
                                           bool isTransmission, const GpuRayDiff& inDiff,
                                           float coneWidth, float coneSpread) {
    if (!inDiff.IsValid()) {
        return MakeConeRayDiff(p, wi, coneWidth, coneSpread);
    }

    Normal3f n = FaceForward(ng, wo);
    Point3f px;
    Point3f py;
    if (!IntersectRayDiffPlane(p, n, inDiff, 1e-6f, &px, &py)) {
        return MakeConeRayDiff(p, wi, coneWidth, coneSpread);
    }

    Vec3f rxDIn(inDiff.rxD.x, inDiff.rxD.y, inDiff.rxD.z);
    Vec3f ryDIn(inDiff.ryD.x, inDiff.ryD.y, inDiff.ryD.z);
    Vec3f inc = -wo;
    Vec3f dIx = rxDIn - inc;
    Vec3f dIy = ryDIn - inc;

    Vec3f rxDOut(0.0f);
    Vec3f ryDOut(0.0f);
    if (!isTransmission) {
        Vec3f dRx = dIx - (2.0f * Dot(dIx, n)) * Vec3f(n);
        Vec3f dRy = dIy - (2.0f * Dot(dIy, n)) * Vec3f(n);
        rxDOut = Normalize(wi + dRx);
        ryDOut = Normalize(wi + dRy);
    } else {
        float cosT = Dot(wi, n);
        if (etaIncOverTrans <= 1e-5f || fabsf(cosT) < 1e-4f) {
            return MakeConeRayDiff(p, wi, coneWidth, coneSpread);
        }
        float cosI = Dot(inc, n);
        float k = 1.0f - etaIncOverTrans * (cosI / cosT);
        Vec3f dTx = etaIncOverTrans * dIx - (etaIncOverTrans * Dot(dIx, n) * k) * Vec3f(n);
        Vec3f dTy = etaIncOverTrans * dIy - (etaIncOverTrans * Dot(dIy, n) * k) * Vec3f(n);
        rxDOut = Normalize(wi + dTx);
        ryDOut = Normalize(wi + dTy);
    }

    if (!IsFinite(px) || !IsFinite(py) || !IsFinite(rxDOut) || !IsFinite(ryDOut) ||
        LengthSquared(rxDOut) < 0.25f || LengthSquared(ryDOut) < 0.25f) {
        return MakeConeRayDiff(p, wi, coneWidth, coneSpread);
    }
    return MakeRayDiff(px, rxDOut, py, ryDOut);
}

} // namespace pbrt
