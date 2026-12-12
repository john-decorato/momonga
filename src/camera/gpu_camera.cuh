#pragma once

#include "core/math.cuh"
#include "core/quaternion.cuh"

#include <cstdint>

namespace pbrt {

enum class CameraType : uint8_t {
    kPerspective = 0,
    kOrthographic = 1,
    kEnvironment = 2,
    kRealistic = 3,
    kFisheye = 4,
    kSphericalStereo = 5,
};

struct alignas(16) GpuCamera {
    Quaternion startQuat;
    Quaternion endQuat;
    Point3f pos;
    float shutterOpen;
    Vec3f forward;
    float shutterClose;
    Vec3f right;
    uint32_t hasMotion;
    Vec3f up;
    uint32_t flipX;
    Point3f endPos;
    float tanHalfFov;
    float screenMinX;
    float screenMaxX;
    float screenMinY;
    float screenMaxY;
    float lensRadius;
    float focalDistance;
    uint32_t width;
    uint32_t height;
    uint32_t type;
    int apertureBlades;
    float apertureRotation;
    float vignetteStrength;
    uint32_t lensPresetId;
    float focalLengthMm;
    float sensorWidthMm;
    float filmScaleMm;
    float shiftX;
    float shiftY;
    float tiltXRad;
    float tiltYRad;
    float radialK1;
    float radialK2;
    float catsEyeStrength;
    float interocularDist;
    float fisheyeFovRad;
    float clipNear = 0.0f;
    float clipFar = 0.0f;
    float pad2 = 0.0f;
};
static_assert(sizeof(GpuCamera) == 224, "GpuCamera must be 224 bytes");
static_assert(alignof(GpuCamera) == 16, "GpuCamera must be 16-byte aligned");

PBRT_HD bool GpuCameraMatches(const GpuCamera& a, const GpuCamera& b) {
    if (a.type != b.type || a.width != b.width || a.height != b.height ||
        a.lensPresetId != b.lensPresetId || a.apertureBlades != b.apertureBlades ||
        a.hasMotion != b.hasMotion || a.flipX != b.flipX) {
        return false;
    }
    if (LengthSquared(a.pos - b.pos) > 1e-10f || LengthSquared(a.forward - b.forward) > 1e-10f ||
        LengthSquared(a.right - b.right) > 1e-10f || LengthSquared(a.up - b.up) > 1e-10f ||
        LengthSquared(a.endPos - b.endPos) > 1e-10f) {
        return false;
    }
    auto quatDiffers = [](const Quaternion& qa, const Quaternion& qb) {
        float dPos =
            fabsf(qa.x - qb.x) + fabsf(qa.y - qb.y) + fabsf(qa.z - qb.z) + fabsf(qa.w - qb.w);
        float dNeg =
            fabsf(qa.x + qb.x) + fabsf(qa.y + qb.y) + fabsf(qa.z + qb.z) + fabsf(qa.w + qb.w);
        return fminf(dPos, dNeg) > 1e-5f;
    };
    if (quatDiffers(a.startQuat, b.startQuat) || quatDiffers(a.endQuat, b.endQuat)) {
        return false;
    }
    if (fabsf(a.shutterOpen - b.shutterOpen) > 1e-6f ||
        fabsf(a.shutterClose - b.shutterClose) > 1e-6f ||
        fabsf(a.vignetteStrength - b.vignetteStrength) > 1e-6f ||
        fabsf(a.apertureRotation - b.apertureRotation) > 1e-6f ||
        fabsf(a.tanHalfFov - b.tanHalfFov) > 1e-6f || fabsf(a.lensRadius - b.lensRadius) > 1e-6f ||
        fabsf(a.focalDistance - b.focalDistance) > 1e-6f ||
        fabsf(a.screenMinX - b.screenMinX) > 1e-6f || fabsf(a.screenMaxX - b.screenMaxX) > 1e-6f ||
        fabsf(a.screenMinY - b.screenMinY) > 1e-6f || fabsf(a.screenMaxY - b.screenMaxY) > 1e-6f ||
        fabsf(a.sensorWidthMm - b.sensorWidthMm) > 1e-5f || fabsf(a.shiftX - b.shiftX) > 1e-6f ||
        fabsf(a.shiftY - b.shiftY) > 1e-6f || fabsf(a.tiltXRad - b.tiltXRad) > 1e-6f ||
        fabsf(a.tiltYRad - b.tiltYRad) > 1e-6f || fabsf(a.radialK1 - b.radialK1) > 1e-6f ||
        fabsf(a.radialK2 - b.radialK2) > 1e-6f ||
        fabsf(a.catsEyeStrength - b.catsEyeStrength) > 1e-6f ||
        fabsf(a.interocularDist - b.interocularDist) > 1e-6f ||
        fabsf(a.fisheyeFovRad - b.fisheyeFovRad) > 1e-6f ||
        fabsf(a.clipNear - b.clipNear) > 1e-6f || fabsf(a.clipFar - b.clipFar) > 1e-6f) {
        return false;
    }
    return true;
}

PBRT_HD bool ProjectWorldToPixelFloat(const GpuCamera& prevCam, const Point3f& p, uint32_t w,
                                      uint32_t h, float* outX, float* outY) {
    if (w == 0u || h == 0u) return false;
    if (prevCam.lensPresetId > 0u) return false;
    auto cType = static_cast<CameraType>(prevCam.type);
    float sx = 0.0f;
    float sy = 0.0f;
    Vec3f d = p - prevCam.pos;
    if (cType == CameraType::kPerspective) {
        if (fabsf(prevCam.radialK1) > 1e-6f || fabsf(prevCam.radialK2) > 1e-6f) return false;
        float z = Dot(d, prevCam.forward);
        if (z <= 1e-4f) return false;
        float invZ = 1.0f / z;
        float invTan = 1.0f / fmaxf(prevCam.tanHalfFov, 1e-6f);
        sx = (Dot(d, prevCam.right) * invZ) * invTan - prevCam.shiftX;
        sy = (Dot(d, prevCam.up) * invZ) * invTan - prevCam.shiftY;
    } else if (cType == CameraType::kOrthographic) {
        sx = Dot(d, prevCam.right);
        sy = Dot(d, prevCam.up);
    } else {
        return false;
    }
    float spanX = prevCam.screenMaxX - prevCam.screenMinX;
    float spanY = prevCam.screenMaxY - prevCam.screenMinY;
    if (fabsf(spanX) <= 1e-6f || fabsf(spanY) <= 1e-6f) return false;
    float uPx = (sx - prevCam.screenMinX) / spanX;
    float vPx = (prevCam.screenMaxY - sy) / spanY;
    *outX = uPx * static_cast<float>(w);
    *outY = vPx * static_cast<float>(h);
    return true;
}

PBRT_HD bool ProjectWorldToPixel(const GpuCamera& prevCam, const Point3f& p, uint32_t w, uint32_t h,
                                 int32_t* outX, int32_t* outY) {
    float fx = 0.0f;
    float fy = 0.0f;
    if (!ProjectWorldToPixelFloat(prevCam, p, w, h, &fx, &fy)) return false;
    int32_t px = static_cast<int32_t>(floorf(fx));
    int32_t py = static_cast<int32_t>(floorf(fy));
    if (px < 0 || py < 0 || px >= static_cast<int32_t>(w) || py >= static_cast<int32_t>(h)) {
        return false;
    }
    *outX = px;
    *outY = py;
    return true;
}

} // namespace pbrt
