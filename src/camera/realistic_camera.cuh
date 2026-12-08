#pragma once

#include "camera/lens_presets.hpp"
#include "core/math.cuh"
#include "sampling/distributions.cuh"
#include "spectral/spectrum.cuh"

#include <cstdint>

namespace pbrt {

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
                                    float* tHit, Normal3f* nOut) {
    if (fabsf(R) < 1e-4f) {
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
    float t = (R > 0.0f) ? (-b + sqrtD) : (-b - sqrtD);
    if (t <= 1e-5f) return false;

    Point3f ph = ro + t * rd;
    Normal3f n = Normalize((ph - center) * (1.0f / R));
    if (Dot(n, rd) > 0.0f) n = -n;
    *tHit = t;
    *nOut = n;
    return true;
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    bool
    GenerateRealisticCameraRay(uint32_t presetId, int apertureBlades, float apertureRotation,
                               float sensorWidthMm, float aspect, float filmU, float filmV,
                               const Vec2f& uLens, Point3f* outLocalOrig, Vec3f* outLocalDir,
                               float* outWeight, float heroLambda = 0.0f,
                               bool* outDispersed = nullptr) {
    if (outDispersed != nullptr) *outDispersed = false;
    float lamNm = fabsf(heroLambda);
    auto lensElemIor = [&](const LensElement& e) -> float {
        if (lamNm > 0.0f && e.abbeVd > 0.0f && e.ior > 1.0f) {
            return CauchyIOR(e.ior, e.abbeVd, lamNm);
        }
        return e.ior;
    };
    uint32_t count = GetLensElementCount(presetId);
    if (count == 0u) return false;

    // Total axial track from front (index 0) to film: sum thicknessMm
    float totalLen = 0.0f;
    for (uint32_t i = 0u; i < count; ++i) {
        totalLen += GetLensElement(presetId, i).thicknessMm;
    }
    LensElement rearElem = GetLensElement(presetId, count - 1u);
    float rearZ = rearElem.thicknessMm;

    // Film plane at z = 0; inverted image maps (filmU, filmV) -> pFilm
    Point3f pFilm(-(filmU - 0.5f) * sensorWidthMm, (filmV - 0.5f) * (sensorWidthMm * aspect), 0.0f);

    // Sample point on rear exit pupil scaled by rear element semi-diameter
    Vec2f pPupil = SamplePolygonalAperture(uLens, apertureBlades, apertureRotation) *
                   (rearElem.semiDiameterMm * 0.75f);
    Point3f pTarget(pPupil.x, pPupil.y, rearZ);
    Vec3f rd = Normalize(pTarget - pFilm);
    Point3f ro = pFilm;

    float cos4Film = rd.z * rd.z;
    cos4Film = cos4Film * cos4Film;

    // March backwards from film-side element (count-1) to front element (0)
    float zVertex = rearZ;
    float curIor = 1.0f;
    for (int idx = static_cast<int>(count) - 1; idx >= 0; --idx) {
        LensElement elem = GetLensElement(presetId, static_cast<uint32_t>(idx));
        float tHit = 0.0f;
        Normal3f n(0.0f, 0.0f, -1.0f);
        if (!IntersectLensInterface(ro, rd, zVertex, elem.curvatureRadiusMm, &tHit, &n)) {
            return false;
        }
        Point3f pHit = ro + tHit * rd;
        float r2 = pHit.x * pHit.x + pHit.y * pHit.y;
        if (r2 > elem.semiDiameterMm * elem.semiDiameterMm) {
            return false;
        }

        // At flat aperture stop element, enforce polygonal blade mask
        if (fabsf(elem.curvatureRadiusMm) < 1e-4f && apertureBlades >= 3) {
            int nBlades = (apertureBlades > 16) ? 16 : apertureBlades;
            float maxProj = elem.semiDiameterMm * cosf(kPi / static_cast<float>(nBlades));
            for (int b = 0; b < nBlades; ++b) {
                float ang =
                    apertureRotation + (static_cast<float>(b) + 0.5f) * (2.0f * kPi / nBlades);
                if (pHit.x * cosf(ang) + pHit.y * sinf(ang) > maxProj) {
                    return false;
                }
            }
        }

        ro = pHit;
        float nextIor = (idx == 0)
                            ? 1.0f
                            : lensElemIor(GetLensElement(presetId, static_cast<uint32_t>(idx - 1)));
        if (lamNm > 0.0f &&
            (elem.abbeVd > 0.0f ||
             (idx > 0 && GetLensElement(presetId, static_cast<uint32_t>(idx - 1)).abbeVd > 0.0f))) {
            if (outDispersed != nullptr) *outDispersed = true;
        }
        if (fabsf(curIor - nextIor) > 1e-4f) {
            float eta = curIor / fmaxf(1e-4f, nextIor);
            float cosI = Clamp(Dot(-rd, n), 0.0f, 1.0f);
            float sin2T = eta * eta * fmaxf(0.0f, 1.0f - cosI * cosI);
            if (sin2T >= 1.0f) return false;
            float cosT = sqrtf(1.0f - sin2T);
            rd = Normalize(eta * rd + (eta * cosI - cosT) * Vec3f(n.x, n.y, n.z));
        }
        curIor = nextIor;

        if (idx > 0) {
            zVertex += GetLensElement(presetId, static_cast<uint32_t>(idx - 1)).thicknessMm;
        }
    }

    if (rd.z <= 0.1f) return false;

    // Scale mm coordinates down to meters around camera origin
    *outLocalOrig = Point3f(ro.x * 0.001f, ro.y * 0.001f, (ro.z - totalLen) * 0.001f);
    *outLocalDir = Normalize(rd);
    *outWeight = Clamp(cos4Film, 0.05f, 1.0f);
    return true;
}

} // namespace pbrt
