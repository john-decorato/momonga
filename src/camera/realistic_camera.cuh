#pragma once

#include "camera/camera_resources.cuh"
#include "core/math.cuh"
#include "sampling/distributions.cuh"
#include "spectral/spectrum.cuh"

#include <cstdint>

namespace pbrt {

struct RealisticRaySample {
    Point3f localOrig;
    Vec3f localDir;
    float weight;
    bool valid;
    bool dispersed;
};

// Uniformly sample a unit circular disk (when blades < 3) or regular N-blade polygon aperture
PBRT_HD Vec2f SamplePolygonalAperture(const Vec2f& u, int blades, float rotationRad) {
    if (blades < 3) {
        return SampleConcentricDisk(u);
    }
    int n = (blades > 16) ? 16 : blades;
    float fn = static_cast<float>(n);
    float sectorF = Clamp(u.x, 0.0f, 0.999999f) * fn;
    int sector = static_cast<int>(sectorF);
    if (sector >= n) sector = n - 1;
    float u1 = sectorF - static_cast<float>(sector);
    float u2 = Clamp(u.y, 0.0f, 0.999999f);

    float sectorAngle = 2.0f * kPi / fn;
    float a0 = rotationRad + static_cast<float>(sector) * sectorAngle;
    float a1 = a0 + sectorAngle;

    Vec2f v0(cosf(a0), sinf(a0));
    Vec2f v1(cosf(a1), sinf(a1));
    float s = sqrtf(u1);
    return Vec2f(s * ((1.0f - u2) * v0.x + u2 * v1.x), s * ((1.0f - u2) * v0.y + u2 * v1.y));
}

// Intersect a camera-space ray (+z forward toward scene, film at z = 0) with spherical interface at
// axial vertex zVertex, radius R. (R > 0 means convex toward +z scene; center at zVertex - R).
PBRT_HD bool IntersectLensInterface(const Point3f& ro, const Vec3f& rd, float zVertex, float R,
                                    float* tHit, Normal3f* nOut, bool isFlat = false) {
    if (isFlat || fabsf(R) < 1e-4f) {
        if (fabsf(rd.z) < 1e-7f) return false;
        float t = (zVertex - ro.z) / rd.z;
        if (t <= 1e-5f) return false;
        *tHit = t;
        *nOut = Normal3f(0.0f, 0.0f, (rd.z > 0.0f) ? -1.0f : 1.0f);
        return true;
    }
    Point3f center(0.0f, 0.0f, zVertex - R);
    Vec3f oc = ro - center;
    float b = Dot(oc, rd);
    float c = Dot(oc, oc) - R * R;
    float disc = b * b - c;
    if (disc < 0.0f) return false;
    float sqrtD = sqrtf(disc);
    bool useFar = (R * rd.z > 0.0f);
    float t = useFar ? (-b + sqrtD) : (-b - sqrtD);
    if (t <= 1e-5f) return false;

    Point3f ph = ro + t * rd;
    Normal3f n = Normal3f(Normalize((ph - center) * (1.0f / R)));
    if (Dot(n, rd) > 0.0f) n = -n;
    *tHit = t;
    *nOut = n;
    return true;
}

PBRT_HD bool RefractLensRay(const Vec3f& rd, const Normal3f& n, float curIor, float nextIor,
                            Vec3f* outRd) {
    if (fabsf(curIor - nextIor) <= 1e-4f) {
        *outRd = rd;
        return true;
    }
    float eta = curIor / fmaxf(1e-4f, nextIor);
    float cosI = Clamp(Dot(-rd, n), 0.0f, 1.0f);
    float sin2T = eta * eta * fmaxf(0.0f, 1.0f - cosI * cosI);
    if (sin2T >= 1.0f) return false;
    float cosT = sqrtf(1.0f - sin2T);
    *outRd = Normalize(eta * rd + (eta * cosI - cosT) * Vec3f(n.x, n.y, n.z));
    return true;
}

PBRT_HD float EvalLensElementIor(float baseIorIn, float abbeVd, float lamNm) {
    float baseIor = (baseIorIn > 0.0f) ? baseIorIn : 1.0f;
    if (lamNm > 0.0f && abbeVd > 0.0f && baseIor > 1.0f) {
        return CauchyIOR(baseIor, abbeVd, lamNm);
    }
    return baseIor;
}

template <bool FrontToRear, typename StopFilter>
PBRT_HD bool TraceLensElements(const GpuLensElement* elems, uint32_t count, float startZMm,
                               Point3f& ro, Vec3f& rd, float stopSemiDiamMm, bool enforceApertures,
                               float lamNm, StopFilter&& stopFilter, bool* outDispersed = nullptr) {
    if (elems == nullptr || count == 0u) return false;
    float zVertex = FrontToRear ? 0.0f : startZMm;
    float curIor = FrontToRear
                       ? 1.0f
                       : EvalLensElementIor(elems[count - 1u].ior, elems[count - 1u].abbeVd, lamNm);
    bool dispersed = false;

    for (uint32_t step = 0u; step < count; ++step) {
        uint32_t idx = FrontToRear ? step : (count - 1u - step);
        const GpuLensElement elem = elems[idx];
        float tHit = 0.0f;
        Normal3f n(0.0f, 0.0f, FrontToRear ? 1.0f : -1.0f);
        if (!IntersectLensInterface(ro, rd, zVertex, elem.curvatureRadiusMm, &tHit, &n,
                                    elem.IsFlat())) {
            return false;
        }
        Point3f pHit = ro + tHit * rd;
        bool isStop = (elem.flags & kLensElemFlagStop) != 0u;
        float maxR = (isStop && stopSemiDiamMm > 0.0f) ? stopSemiDiamMm : elem.semiDiameterMm;
        if (enforceApertures && (pHit.x * pHit.x + pHit.y * pHit.y > maxR * maxR)) {
            return false;
        }
        if (isStop && !stopFilter(pHit, maxR)) {
            return false;
        }

        ro = pHit;
        float nextIor = 1.0f;
        float nextAbbe = 0.0f;
        float stepThick = 0.0f;
        if constexpr (FrontToRear) {
            nextIor = EvalLensElementIor(elem.ior, elem.abbeVd, lamNm);
            nextAbbe = elem.abbeVd;
            if (idx + 1u < count) stepThick = elem.thicknessMm;
        } else {
            if (idx > 0u) {
                const GpuLensElement prevE = elems[idx - 1u];
                nextIor = EvalLensElementIor(prevE.ior, prevE.abbeVd, lamNm);
                nextAbbe = prevE.abbeVd;
                stepThick = prevE.thicknessMm;
            }
        }
        if (lamNm > 0.0f && (elem.abbeVd > 0.0f || nextAbbe > 0.0f)) {
            dispersed = true;
        }
        if (!RefractLensRay(rd, n, curIor, nextIor, &rd)) {
            return false;
        }
        curIor = nextIor;
        if constexpr (FrontToRear) {
            zVertex -= stepThick;
        } else {
            zVertex += stepThick;
        }
    }

    if (outDispersed != nullptr) *outDispersed = dispersed;
    return true;
}

PBRT_HD_NOINLINE float EvalRealisticStopFilter(const GpuCameraResources* resPtr, int apertureBlades,
                                               float apertureRotation, float hitX, float hitY,
                                               float maxR) {
    if (apertureBlades >= 3) {
        int nBlades = (apertureBlades > 16) ? 16 : apertureBlades;
        float stepAng = 2.0f * kPi / static_cast<float>(nBlades);
        float maxProj = maxR * cosf(0.5f * stepAng);
        for (int b = 0; b < nBlades; ++b) {
            float ang = apertureRotation + (static_cast<float>(b) + 0.5f) * stepAng;
            if (hitX * cosf(ang) + hitY * sinf(ang) > maxProj) {
                return -1.0f;
            }
        }
    }
    float mul = 1.0f;
    const float* mask = resPtr->bokehMask;
    if (mask != nullptr && resPtr->bokehW > 0u && resPtr->bokehH > 0u) {
        float invMaxR = 1.0f / fmaxf(1e-5f, maxR);
        float bu = 0.5f + 0.5f * (hitX * invMaxR);
        float bv = 0.5f - 0.5f * (hitY * invMaxR);
        if (bu < 0.0f || bu >= 1.0f || bv < 0.0f || bv >= 1.0f) return -1.0f;
        uint32_t bw = resPtr->bokehW;
        uint32_t bh = resPtr->bokehH;
        uint32_t bx = static_cast<uint32_t>(bu * static_cast<float>(bw));
        uint32_t by = static_cast<uint32_t>(bv * static_cast<float>(bh));
        if (bx >= bw) bx = bw - 1u;
        if (by >= bh) by = bh - 1u;
        float maskVal = mask[by * bw + bx];
        if (maskVal <= 0.01f) return -1.0f;
        mul = maskVal;
    }
    return mul;
}

PBRT_HD_NOINLINE RealisticRaySample GenerateRealisticCameraRay(
    const GpuCameraResources* resPtr, int apertureBlades, float apertureRotation, float filmXMm,
    float filmYMm, Vec2f uLens, float heroLambda = 0.0f) {
    RealisticRaySample out{Point3f(0.0f), Vec3f(0.0f, 0.0f, 1.0f), 0.0f, false, false};
    if (resPtr == nullptr || resPtr->lensElements == nullptr || resPtr->lensElementCount == 0u) {
        return out;
    }
    const GpuLensElement* elems = resPtr->lensElements;
    const uint32_t count = resPtr->lensElementCount;
    const float rearZ = resPtr->lensFilmZMm;
    if (rearZ <= 1e-4f) return out;

    float lamNm = fabsf(heroLambda);
    float rearSemiDiam = elems[count - 1u].semiDiameterMm;

    Point3f pFilm(filmXMm, filmYMm, 0.0f);
    float rFilm = sqrtf(filmXMm * filmXMm + filmYMm * filmYMm);

    Point3f pRear(0.0f, 0.0f, rearZ);
    float aExit = 0.0f;
    const GpuExitPupilBound* pupils = resPtr->exitPupils;
    const uint32_t zones = resPtr->exitPupilZones;
    if (pupils != nullptr && zones > 0u) {
        float rNorm = (resPtr->exitPupilDiagMm > 1e-5f) ? (rFilm / resPtr->exitPupilDiagMm) : 0.0f;
        int zIdx = static_cast<int>(rNorm * static_cast<float>(zones));
        if (zIdx < 0) zIdx = 0;
        if (zIdx >= static_cast<int>(zones)) zIdx = static_cast<int>(zones) - 1;
        GpuExitPupilBound b = pupils[zIdx];
        if (b.minX > b.maxX || b.minY > b.maxY) return out;

        float px = Lerp(Clamp(uLens.x, 0.0f, 1.0f), b.minX, b.maxX);
        float py = Lerp(Clamp(uLens.y, 0.0f, 1.0f), b.minY, b.maxY);
        float cosA = (rFilm > 1e-6f) ? (filmXMm / rFilm) : 1.0f;
        float sinA = (rFilm > 1e-6f) ? (filmYMm / rFilm) : 0.0f;
        pRear = Point3f(px * cosA - py * sinA, px * sinA + py * cosA, rearZ);
        aExit = (b.maxX - b.minX) * (b.maxY - b.minY);
    } else {
        Vec2f pDisk = SampleConcentricDisk(uLens) * rearSemiDiam;
        pRear = Point3f(pDisk.x, pDisk.y, rearZ);
        aExit = kPi * rearSemiDiam * rearSemiDiam;
    }

    if (aExit <= 1e-8f) return out;

    Vec3f rd = Normalize(pRear - pFilm);
    Point3f ro = pFilm;

    float cos2 = rd.z * rd.z;
    float cos4 = cos2 * cos2;
    float areaRatio = (resPtr->exitPupilArea0 > 1e-6f) ? (aExit / resPtr->exitPupilArea0) : 1.0f;
    float weight = cos4 * areaRatio;

    auto stopFilter = [&](const Point3f& pHit, float maxR) -> bool {
        float mul =
            EvalRealisticStopFilter(resPtr, apertureBlades, apertureRotation, pHit.x, pHit.y, maxR);
        if (mul < 0.0f) return false;
        weight *= mul;
        return true;
    };

    bool dispersed = false;
    if (!TraceLensElements<false>(elems, count, rearZ, ro, rd, resPtr->lensStopSemiDiamMm, true,
                                  lamNm, stopFilter, &dispersed)) {
        return out;
    }

    if (rd.z <= 0.05f || !(weight > 0.0f)) return out;

    out.localOrig = Point3f(ro.x * 0.001f, ro.y * 0.001f, (ro.z - resPtr->lensTotalLenMm) * 0.001f);
    out.localDir = Normalize(rd);
    out.weight = weight;
    out.valid = true;
    out.dispersed = dispersed;
    return out;
}

} // namespace pbrt
