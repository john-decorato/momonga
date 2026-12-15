#include "accel/cwbvh_traversal.cuh"
#include "camera/gpu_camera.cuh"
#include "camera/realistic_camera.cuh"
#include "gpu/pixel_probe.cuh"
#include "gpu/wavefront_common.cuh"
#include "gpu/wavefront_hit_shade.cuh"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "media/equiangular.cuh"
#include "media/medium.cuh"
#include "media/phase.cuh"
#include "sampling/pixel_filter.cuh"
#include "sampling/sampler.cuh"

namespace pbrt {
namespace kernels {

__global__ __launch_bounds__(1, 1) void ResetBounceQueuesKernel(BounceQueueCounters counters) {
    *counters.missCount = 0u;
    *counters.hitLightCount = 0u;
    *counters.matteCount = 0u;
    *counters.glossyCount = 0u;
    *counters.glassMirrorCount = 0u;
    if (counters.specialMatCount != nullptr) *counters.specialMatCount = 0u;
    if (counters.sssRay0Count != nullptr) *counters.sssRay0Count = 0u;
    if (counters.mediumRayCount != nullptr) *counters.mediumRayCount = 0u;
    if (counters.volScatterCount != nullptr) *counters.volScatterCount = 0u;
    *counters.shadowCount = 0u;
    *counters.nextRayCount = 0u;
    counters.rayCursors[0] = 0u;
    counters.rayCursors[1] = 0u;
    counters.rayCursors[2] = 0u;
    if (counters.closureStdCount != nullptr) {
        counters.closureStdCount[kClosureCounterTotal] = 0u;
        counters.closureStdCount[kClosureCounterBucketMask] = 0u;
        counters.closureStdCount[kClosureCounterMatteEnd] = 0u;
        counters.closureStdCount[kClosureCounterGlossyEnd] = 0u;
    }
}

__global__ __launch_bounds__(1, 1) void ResetSssStepKernel(uint32_t* sssWalkCount,
                                                           uint32_t* nextSssRayCount,
                                                           uint32_t* sssRayCursor) {
    *sssWalkCount = 0u;
    *nextSssRayCount = 0u;
    *sssRayCursor = 0u;
}

struct GeneratedCamRay {
    Point3f orig;
    Vec3f dir;
    float weight;
    bool valid;
    bool dispersed;
};

PBRT_D Vec2f SampleCameraApertureUnit(const GpuCameraResources* camRes, int apertureBlades,
                                      float apertureRotation, const Vec2f& uLens) {
    if (camRes != nullptr && camRes->bokehAlias != nullptr && camRes->bokehW > 0u &&
        camRes->bokehH > 0u) {
        AliasTable2DDesc desc{0u, camRes->bokehW, camRes->bokehH, 1.0f};
        Vec2f uv = SampleAliasTable2D(camRes->bokehAlias, desc, uLens, nullptr);
        return Vec2f(uv.x * 2.0f - 1.0f, (1.0f - uv.y) * 2.0f - 1.0f);
    }
    return SamplePolygonalAperture(uLens, apertureBlades, apertureRotation);
}

PBRT_D Vec3f EvalEnvironmentCameraDir(const Vec3f& camRight, const Vec3f& camUp,
                                      const Vec3f& camFwd, float u, float v) {
    float theta = kPi * Clamp(v, 0.0f, 1.0f);
    float phi = 2.0f * kPi * u;
    float sinT = sinf(theta);
    return Normalize(camRight * (sinT * sinf(phi)) + camUp * cosf(theta) +
                     camFwd * (sinT * cosf(phi)));
}

PBRT_D bool EvalFisheyeCameraDir(float aspect, float fisheyeFovRad, const Vec3f& camFwd,
                                 const Vec3f& camRight, const Vec3f& camUp, float u, float v,
                                 Vec3f* outDir) {
    float nx = (u - 0.5f) * 2.0f * fmaxf(aspect, 1.0f);
    float ny = (0.5f - v) * 2.0f * fmaxf(1.0f / aspect, 1.0f);
    float r = sqrtf(nx * nx + ny * ny);
    if (r > 1.0f) return false;
    float theta = r * 0.5f * fisheyeFovRad;
    float sinT = sinf(theta);
    float cosT = cosf(theta);
    float cosPhi = (r > 1e-6f) ? (nx / r) : 1.0f;
    float sinPhi = (r > 1e-6f) ? (ny / r) : 0.0f;
    *outDir = Normalize(camFwd * cosT + (camRight * cosPhi + camUp * sinPhi) * sinT);
    return true;
}

PBRT_D void EvalSphericalStereoCameraRay(float interocularDist, const Point3f& camPos,
                                         const Vec3f& camFwd, const Vec3f& camRight,
                                         const Vec3f& camUp, float u, float vEye, float eyeSign,
                                         Point3f* outOrig, Vec3f* outDir) {
    float theta = kPi * Clamp(vEye, 0.0f, 1.0f);
    float phi = (u - 0.5f) * 2.0f * kPi;
    float sinT = sinf(theta);
    float cosT = cosf(theta);
    float sinP = sinf(phi);
    float cosP = cosf(phi);
    Vec3f gazeRight = camRight * cosP - camFwd * sinP;
    *outOrig = camPos + gazeRight * (0.5f * interocularDist * eyeSign);
    *outDir = Normalize(camFwd * (sinT * cosP) + camRight * (sinT * sinP) + camUp * cosT);
}

PBRT_D bool ApplyPerspectiveDistortionShift(float sx, float sy, float shiftX, float shiftY,
                                            float radialK1, float radialK2, float* outSx,
                                            float* outSy) {
    float sxEff = sx + shiftX;
    float syEff = sy + shiftY;
    if (radialK1 != 0.0f || radialK2 != 0.0f) {
        float r2 = sxEff * sxEff + syEff * syEff;
        float scale = 1.0f + radialK1 * r2 + radialK2 * r2 * r2;
        if (scale <= 0.05f) return false;
        sxEff *= scale;
        syEff *= scale;
    }
    *outSx = sxEff;
    *outSy = syEff;
    return true;
}

PBRT_D float ComputeTiltedFocusDist(float focalDistance, float tiltXRad, float tiltYRad, float cx,
                                    float cy) {
    if (tiltXRad == 0.0f && tiltYRad == 0.0f) return focalDistance;
    Vec3f nFocus =
        Normalize(Vec3f(sinf(tiltYRad), sinf(tiltXRad), cosf(tiltXRad) * cosf(tiltYRad)));
    float denom = cx * nFocus.x + cy * nFocus.y + nFocus.z;
    if (denom > 1e-4f) {
        return Clamp((focalDistance * nFocus.z) / denom, 1e-3f, 1e7f);
    }
    return focalDistance;
}

PBRT_D void TransformCameraLocalRayToWorld(const Point3f& camPos, const Vec3f& camRight,
                                           const Vec3f& camUp, const Vec3f& camFwd,
                                           const Point3f& localOrig, const Vec3f& localDir,
                                           Point3f* outOrig, Vec3f* outDir) {
    *outOrig = camPos + camRight * localOrig.x + camUp * localOrig.y + camFwd * localOrig.z;
    *outDir = Normalize(camRight * localDir.x + camUp * localDir.y + camFwd * localDir.z);
}

PBRT_D_NOINLINE GeneratedCamRay GenerateSpecialCameraRayDev(
    CameraType camType, float aspect, float fisheyeFovRad, float interocularDist, float lensRadius,
    float focalDistance, int apertureBlades, float apertureRotation,
    const GpuCameraResources* camRes, Point3f camPos, Vec3f camFwd, Vec3f camRight, Vec3f camUp,
    float uPx, float vPx, float sx, float sy, Vec2f uLens) {
    GeneratedCamRay out{camPos, camFwd, 1.0f, true, false};
    if (camType == CameraType::kFisheye) {
        out.orig = camPos;
        out.valid = EvalFisheyeCameraDir(aspect, fisheyeFovRad, camFwd, camRight, camUp, uPx, vPx,
                                         &out.dir);
        return out;
    }
    if (camType == CameraType::kSphericalStereo) {
        bool isLeft = (vPx < 0.5f);
        float eyeSign = isLeft ? -1.0f : 1.0f;
        float vEye = isLeft ? (vPx * 2.0f) : ((vPx - 0.5f) * 2.0f);
        EvalSphericalStereoCameraRay(interocularDist, camPos, camFwd, camRight, camUp, uPx, vEye,
                                     eyeSign, &out.orig, &out.dir);
        return out;
    }
    if (camType == CameraType::kEnvironment) {
        out.orig = camPos;
        out.dir = EvalEnvironmentCameraDir(camRight, camUp, camFwd, uPx, vPx);
        return out;
    }
    out.orig = camPos + camRight * sx + camUp * sy;
    out.dir = camFwd;
    if (lensRadius > 0.0f) {
        Vec2f pLens =
            lensRadius * SampleCameraApertureUnit(camRes, apertureBlades, apertureRotation, uLens);
        Point3f pFocus = out.orig + camFwd * focalDistance;
        out.orig = camPos + camRight * pLens.x + camUp * pLens.y;
        out.dir = Normalize(pFocus - out.orig);
    }
    return out;
}

PBRT_D_NOINLINE GeneratedCamRay GeneratePerspectiveOpticalRayDev(
    float tanHalfFov, float shiftX, float shiftY, float tiltXRad, float tiltYRad, float radialK1,
    float radialK2, float catsEyeStrength, float vignetteStrength, float lensRadius,
    float focalDistance, int apertureBlades, float apertureRotation,
    const GpuCameraResources* camRes, Point3f camPos, Vec3f camFwd, Vec3f camRight, Vec3f camUp,
    float sx, float sy, Vec2f uLens) {
    GeneratedCamRay out{camPos, camFwd, 1.0f, true, false};
    float sxEff = 0.0f;
    float syEff = 0.0f;
    if (!ApplyPerspectiveDistortionShift(sx, sy, shiftX, shiftY, radialK1, radialK2, &sxEff,
                                         &syEff)) {
        out.valid = false;
        return out;
    }

    float cx = sxEff * tanHalfFov;
    float cy = syEff * tanHalfFov;
    Vec3f rayCam = camFwd + camRight * cx + camUp * cy;
    out.dir = Normalize(rayCam);
    if (vignetteStrength > 0.0f) {
        float cosAxis = Clamp(Dot(out.dir, camFwd), 0.0f, 1.0f);
        float cos4 = cosAxis * cosAxis;
        cos4 = cos4 * cos4;
        out.weight = Lerp(Clamp(vignetteStrength, 0.0f, 1.0f), 1.0f, cos4);
    }

    if (lensRadius > 0.0f) {
        Vec2f pLensUnit = SampleCameraApertureUnit(camRes, apertureBlades, apertureRotation, uLens);
        if (catsEyeStrength > 0.0f) {
            float cdx = pLensUnit.x - sxEff * catsEyeStrength;
            float cdy = pLensUnit.y - syEff * catsEyeStrength;
            if (cdx * cdx + cdy * cdy > 1.0f) {
                out.valid = false;
                return out;
            }
        }
        float tFocus = ComputeTiltedFocusDist(focalDistance, tiltXRad, tiltYRad, cx, cy);
        Point3f pFocus = camPos + rayCam * tFocus;
        Vec2f pLens = lensRadius * pLensUnit;
        out.orig = camPos + camRight * pLens.x + camUp * pLens.y;
        out.dir = Normalize(pFocus - out.orig);
    }
    return out;
}

struct EvalCameraPose {
    Point3f pos;
    Vec3f fwd;
    Vec3f right;
    Vec3f up;
};

PBRT_D_NOINLINE EvalCameraPose EvaluateCameraPoseAtTimeDev(
    Point3f startPos, Quaternion startQuat, Point3f endPos, Quaternion endQuat, float shutterOpen,
    float shutterClose, uint32_t flipX, const GpuCameraResources* camRes, float rayTime) {
    Point3f pos = startPos;
    Quaternion q = startQuat;
    if (camRes != nullptr && camRes->camKeys != nullptr && camRes->camKeyCount >= 2u) {
        const GpuCameraKeyframe* keys = camRes->camKeys;
        const uint32_t n = camRes->camKeyCount;
        if (rayTime <= keys[0].time) {
            pos = Point3f(keys[0].px, keys[0].py, keys[0].pz);
            q = Quaternion{keys[0].qx, keys[0].qy, keys[0].qz, keys[0].qw};
        } else if (rayTime >= keys[n - 1u].time) {
            pos = Point3f(keys[n - 1u].px, keys[n - 1u].py, keys[n - 1u].pz);
            q = Quaternion{keys[n - 1u].qx, keys[n - 1u].qy, keys[n - 1u].qz, keys[n - 1u].qw};
        } else {
            uint32_t lo = 0u;
            uint32_t hi = n - 1u;
            while (lo + 1u < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1u);
                if (keys[mid].time <= rayTime) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            const GpuCameraKeyframe& k0 = keys[lo];
            const GpuCameraKeyframe& k1 = keys[lo + 1u];
            float dt = fmaxf(1e-8f, k1.time - k0.time);
            float u = Clamp((rayTime - k0.time) / dt, 0.0f, 1.0f);
            pos = Lerp(u, Point3f(k0.px, k0.py, k0.pz), Point3f(k1.px, k1.py, k1.pz));
            q = Quaternion::Slerp({k0.qx, k0.qy, k0.qz, k0.qw}, {k1.qx, k1.qy, k1.qz, k1.qw}, u);
        }
    } else {
        float span = shutterClose - shutterOpen;
        float u = (span > 1e-8f) ? Clamp((rayTime - shutterOpen) / span, 0.0f, 1.0f)
                                 : Clamp(rayTime, 0.0f, 1.0f);
        pos = Lerp(u, startPos, endPos);
        q = Quaternion::Slerp(startQuat, endQuat, u);
    }

    Vec3f camRight = q.Rotate(Vec3f(1.0f, 0.0f, 0.0f));
    if (flipX != 0u) camRight = -camRight;
    Vec3f camUp = q.Rotate(Vec3f(0.0f, 1.0f, 0.0f));
    Vec3f camFwd = q.Rotate(Vec3f(0.0f, 0.0f, -1.0f));
    return {pos, camFwd, camRight, camUp};
}

PBRT_D EvalCameraPose ResolveCameraPose(const GpuCamera& cam, const GpuCameraResources* camRes,
                                        float rayTime) {
    if (cam.hasMotion != 0u) {
        return EvaluateCameraPoseAtTimeDev(cam.pos, cam.startQuat, cam.endPos, cam.endQuat,
                                           cam.shutterOpen, cam.shutterClose, cam.flipX, camRes,
                                           rayTime);
    }
    return {cam.pos, cam.forward, cam.right, cam.up};
}

__global__ __launch_bounds__(128, 6) void GenerateCameraRaysKernel(
    GpuCamera cam, RenderTile tile, uint32_t sampleIdx, PixelFilterType pixelFilter,
    float filterRadius, float filterSigma, float filterB, float filterC,
    const GpuVolumeResources* volumeRes, const GpuCameraResources* camRes, RayQueue::View outRays,
    FilmBuffer::View film, bool adaptiveActive, bool compactCameraRays, bool enableSpectral) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;

    uint32_t x = tile.x + lx;
    uint32_t y = tile.y + ly;
    if (x >= cam.width || y >= cam.height) return;

    uint32_t pix = y * cam.width + x;
    if (adaptiveActive && film.pixelConverged != nullptr && film.pixelConverged[pix] != 0u) {
        return;
    }

    uint32_t seed = HashCombine(pix, 0x9E3779B9u);
    uint32_t sampleKey = ComputeSampleKey(pix, cam.width, sampleIdx, film.samplerCfg);
    Vec2f jitter = SampleQmc2D(sampleKey, QmcPrimaryDims::kJitter, seed, film.samplerCfg);
    FilterSample fs =
        SamplePixelFilterWeighted(pixelFilter, filterRadius, filterSigma, filterB, filterC, jitter);
    if (film.curFilterWeight != nullptr) film.curFilterWeight[pix] = fs.weight;
    if (film.filterWeightSum != nullptr) film.filterWeightSum[pix] += fs.weight;
    if (film.pixelSamples != nullptr) film.pixelSamples[pix] += 1u;

    float uPx = (static_cast<float>(x) + 0.5f + fs.offset.x) / static_cast<float>(cam.width);
    float vPx = (static_cast<float>(y) + 0.5f + fs.offset.y) / static_cast<float>(cam.height);
    float sx = Lerp(uPx, cam.screenMinX, cam.screenMaxX);
    float sy = Lerp(vPx, cam.screenMaxY, cam.screenMinY);

    float rayTime = cam.shutterOpen;
    if (cam.shutterClose > cam.shutterOpen) {
        float uTime = SampleQmc1D(sampleKey, QmcPrimaryDims::kTime, HashCombine(seed, 0xA24BAED4u),
                                  film.samplerCfg);
        rayTime = Lerp(uTime, cam.shutterOpen, cam.shutterClose);
    }
    EvalCameraPose pose = ResolveCameraPose(cam, camRes, rayTime);
    Point3f camPos = pose.pos;
    Vec3f camFwd = pose.fwd;
    Vec3f camRight = pose.right;
    Vec3f camUp = pose.up;

    Point3f orig = camPos;
    Vec3f dir(0.0f, 0.0f, -1.0f);
    float camWeight = 1.0f;
    auto camType = static_cast<CameraType>(cam.type);

    float heroLambda = 0.0f;
    bool lensDispersed = false;
    if (enableSpectral) {
        float uLambda = SampleQmc1D(sampleKey, QmcPrimaryDims::kLambda,
                                    HashCombine(seed, 0xD1B54A35u), film.samplerCfg);
        heroLambda = SampleVisibleWavelength(uLambda);
    }

    if (camType == CameraType::kRealistic || cam.lensPresetId > 0u) {
        if (camRes == nullptr) return;
        Vec2f uLens = SampleQmc2D(sampleKey, QmcPrimaryDims::kLens, HashCombine(seed, 0x517CC1B7u),
                                  film.samplerCfg);
        float filmXMm = -(sx + cam.shiftX) * cam.filmScaleMm;
        float filmYMm = -(sy + cam.shiftY) * cam.filmScaleMm;
        RealisticRaySample rs = GenerateRealisticCameraRay(
            camRes, cam.apertureBlades, cam.apertureRotation, filmXMm, filmYMm, uLens, heroLambda);
        if (!rs.valid) {
            return;
        }
        TransformCameraLocalRayToWorld(camPos, camRight, camUp, camFwd, rs.localOrig, rs.localDir,
                                       &orig, &dir);
        camWeight = rs.weight;
        lensDispersed = rs.dispersed;
    } else if (camType != CameraType::kPerspective) {
        Vec2f uLens = (camType == CameraType::kOrthographic && cam.lensRadius > 0.0f)
                          ? SampleQmc2D(sampleKey, QmcPrimaryDims::kLens,
                                        HashCombine(seed, 0x517CC1B7u), film.samplerCfg)
                          : Vec2f(0.5f, 0.5f);
        float aspect = static_cast<float>(cam.width) / fmaxf(1.0f, static_cast<float>(cam.height));
        GeneratedCamRay r = GenerateSpecialCameraRayDev(
            camType, aspect, cam.fisheyeFovRad, cam.interocularDist, cam.lensRadius,
            cam.focalDistance, cam.apertureBlades, cam.apertureRotation, camRes, camPos, camFwd,
            camRight, camUp, uPx, vPx, sx, sy, uLens);
        if (!r.valid) return;
        orig = r.orig;
        dir = r.dir;
        camWeight = r.weight;
    } else if (cam.lensRadius > 0.0f || cam.vignetteStrength > 0.0f || cam.shiftX != 0.0f ||
               cam.shiftY != 0.0f || cam.tiltXRad != 0.0f || cam.tiltYRad != 0.0f ||
               cam.radialK1 != 0.0f || cam.radialK2 != 0.0f || cam.catsEyeStrength > 0.0f) {
        Vec2f uLens = (cam.lensRadius > 0.0f)
                          ? SampleQmc2D(sampleKey, QmcPrimaryDims::kLens,
                                        HashCombine(seed, 0x517CC1B7u), film.samplerCfg)
                          : Vec2f(0.5f, 0.5f);
        GeneratedCamRay r = GeneratePerspectiveOpticalRayDev(
            cam.tanHalfFov, cam.shiftX, cam.shiftY, cam.tiltXRad, cam.tiltYRad, cam.radialK1,
            cam.radialK2, cam.catsEyeStrength, cam.vignetteStrength, cam.lensRadius,
            cam.focalDistance, cam.apertureBlades, cam.apertureRotation, camRes, camPos, camFwd,
            camRight, camUp, sx, sy, uLens);
        if (!r.valid) return;
        orig = r.orig;
        dir = r.dir;
        camWeight = r.weight;
    } else {
        float cx = sx * cam.tanHalfFov;
        float cy = sy * cam.tanHalfFov;
        dir = Normalize(camFwd + camRight * cx + camUp * cy);
    }

    if (cam.clipNear > 0.0f) {
        float tNear = (camType == CameraType::kOrthographic)
                          ? cam.clipNear
                          : (cam.clipNear / fmaxf(Dot(dir, camFwd), 1e-4f));
        orig += dir * tNear;
    }

    uint32_t raySlot = compactCameraRays ? WarpAtomicInc(outRays.count) : (ly * tile.w + lx);
    if (raySlot >= outRays.capacity) return;

    outRays.ox[raySlot] = orig.x;
    outRays.oy[raySlot] = orig.y;
    outRays.oz[raySlot] = orig.z;
    outRays.dx[raySlot] = dir.x;
    outRays.dy[raySlot] = dir.y;
    outRays.dz[raySlot] = dir.z;
    outRays.betaR[raySlot] = camWeight;
    outRays.betaG[raySlot] = (enableSpectral && lensDispersed) ? 0.0f : camWeight;
    outRays.betaB[raySlot] = (enableSpectral && lensDispersed) ? 0.0f : camWeight;
    outRays.prevNOct[raySlot] = 0u;
    outRays.prevPdf[raySlot] = 1.0f;
    outRays.pixelIdx[raySlot] = PackRayPixelFlags(pix, kPixelFlagSpecular);
    if (outRays.medStackMeta != nullptr) {
        if (volumeRes != nullptr && volumeRes->cameraMediumId >= 0) {
            StoreMediumStack(
                outRays.medStackIds, outRays.medStackMeta, outRays.capacity, raySlot,
                MakeSingleRawMediumStack(static_cast<uint32_t>(volumeRes->cameraMediumId)));
        } else {
            outRays.medStackMeta[raySlot] = 0ull;
        }
    }
    if (outRays.rayDepthState != nullptr) {
        outRays.rayDepthState[raySlot] = PackRayDepthState(0u, 0u, 0u, kVisCamera);
    }
    if (outRays.pathState != nullptr) {
        outRays.pathState[raySlot] = 0u;
    }
    if (outRays.prevObjectId != nullptr) {
        outRays.prevObjectId[raySlot] = kNoLightLinkObjId;
    }
    float hCam = fmaxf(1.0f, static_cast<float>(cam.height));
    float spanY = fabsf(cam.screenMaxY - cam.screenMinY);
    if (outRays.coneWidth != nullptr) {
        outRays.coneWidth[raySlot] = (camType == CameraType::kOrthographic) ? (spanY / hCam) : 0.0f;
    }
    if (outRays.coneSpread != nullptr) {
        float pixAngle = 0.0f;
        if (camType == CameraType::kRealistic || cam.lensPresetId > 0u) {
            float effF = (camRes != nullptr && camRes->lensEffFocalMm > 1.0f)
                             ? camRes->lensEffFocalMm
                             : cam.focalLengthMm;
            float sensorH = cam.sensorWidthMm * hCam / fmaxf(1.0f, static_cast<float>(cam.width));
            pixAngle = atanf(sensorH / fmaxf(1e-3f, hCam * fmaxf(1e-3f, effF)));
        } else if (camType == CameraType::kOrthographic) {
            pixAngle = 0.0f;
        } else if (camType == CameraType::kEnvironment) {
            pixAngle = kPi / hCam;
        } else if (camType == CameraType::kFisheye) {
            pixAngle = cam.fisheyeFovRad / fminf(fmaxf(1.0f, static_cast<float>(cam.width)), hCam);
        } else if (camType == CameraType::kSphericalStereo) {
            pixAngle = (2.0f * kPi) / hCam;
        } else {
            pixAngle = atanf(spanY * cam.tanHalfFov / hCam);
        }
        outRays.coneSpread[raySlot] = pixAngle;
    }
    if (outRays.rayTime != nullptr) outRays.rayTime[raySlot] = rayTime;
    if (enableSpectral) {
        float encodedLam = lensDispersed ? -heroLambda : heroLambda;
        if (outRays.heroLambda != nullptr) outRays.heroLambda[raySlot] = encodedLam;
        if (outRays.betaW != nullptr) {
            outRays.betaW[raySlot] = lensDispersed ? 0.0f : camWeight;
        }
    } else {
        if (outRays.heroLambda != nullptr) outRays.heroLambda[raySlot] = 0.0f;
        if (outRays.betaW != nullptr) outRays.betaW[raySlot] = 0.0f;
    }
    if (!compactCameraRays && raySlot == 0u) {
        *outRays.count = tile.w * tile.h;
    }
}

__global__ __launch_bounds__(128, 4) void GenerateCameraRayDiffsKernel(
    GpuCamera cam, uint32_t sampleIdx, PixelFilterType pixelFilter, float filterRadius,
    float filterSigma, float filterB, float filterC, const GpuCameraResources* camRes,
    RayQueue::View rays, uint32_t samplerCfg) {
    if (rays.rayDiff == nullptr) return;
    uint32_t rawCount = *rays.count;
    uint32_t rayCount = (rawCount < rays.capacity) ? rawCount : rays.capacity;
    uint32_t raySlot = blockIdx.x * blockDim.x + threadIdx.x;
    if (raySlot >= rayCount) return;

    uint32_t pix = UnpackRayPixel(rays.pixelIdx[raySlot]);
    uint32_t x = pix % cam.width;
    uint32_t y = pix / cam.width;
    uint32_t seed = HashCombine(pix, 0x9E3779B9u);
    uint32_t sampleKey = ComputeSampleKey(pix, cam.width, sampleIdx, samplerCfg);
    Vec2f jitter = SampleQmc2D(sampleKey, QmcPrimaryDims::kJitter, seed, samplerCfg);
    FilterSample fs =
        SamplePixelFilterWeighted(pixelFilter, filterRadius, filterSigma, filterB, filterC, jitter);

    float w = fmaxf(1.0f, static_cast<float>(cam.width));
    float h = fmaxf(1.0f, static_cast<float>(cam.height));
    float du = 1.0f / w;
    float dv = 1.0f / h;
    float uPx = (static_cast<float>(x) + 0.5f + fs.offset.x) * du;
    float vPx = (static_cast<float>(y) + 0.5f + fs.offset.y) * dv;
    float sx = Lerp(uPx, cam.screenMinX, cam.screenMaxX);
    float sy = Lerp(vPx, cam.screenMaxY, cam.screenMinY);
    float dSx = (cam.screenMaxX - cam.screenMinX) * du;
    float dSy = (cam.screenMinY - cam.screenMaxY) * dv;

    float rayTime = (rays.rayTime != nullptr) ? rays.rayTime[raySlot] : cam.shutterOpen;
    EvalCameraPose pose = ResolveCameraPose(cam, camRes, rayTime);
    Point3f camPos = pose.pos;
    Vec3f camFwd = pose.fwd;
    Vec3f camRight = pose.right;
    Vec3f camUp = pose.up;

    Point3f orig(rays.ox[raySlot], rays.oy[raySlot], rays.oz[raySlot]);
    Vec3f dir(rays.dx[raySlot], rays.dy[raySlot], rays.dz[raySlot]);
    float coneWidth = (rays.coneWidth != nullptr) ? rays.coneWidth[raySlot] : 0.0f;
    float coneSpread = (rays.coneSpread != nullptr) ? rays.coneSpread[raySlot] : 0.0f;
    auto camType = static_cast<CameraType>(cam.type);

    if (camType == CameraType::kRealistic || cam.lensPresetId > 0u) {
        Vec2f uLens = SampleQmc2D(sampleKey, QmcPrimaryDims::kLens, HashCombine(seed, 0x517CC1B7u),
                                  samplerCfg);
        float heroLambda = (rays.heroLambda != nullptr) ? fabsf(rays.heroLambda[raySlot]) : 0.0f;
        float filmXMm = -(sx + cam.shiftX) * cam.filmScaleMm;
        float filmYMm = -(sy + cam.shiftY) * cam.filmScaleMm;
        float dFilmX = -dSx * cam.filmScaleMm;
        float dFilmY = -dSy * cam.filmScaleMm;
        auto traceWorld = [&](float fx, float fy, Point3f* outO, Vec3f* outD) -> bool {
            RealisticRaySample rs = GenerateRealisticCameraRay(
                camRes, cam.apertureBlades, cam.apertureRotation, fx, fy, uLens, heroLambda);
            if (!rs.valid) return false;
            TransformCameraLocalRayToWorld(camPos, camRight, camUp, camFwd, rs.localOrig,
                                           rs.localDir, outO, outD);
            return IsFinite(*outO) && IsFinite(*outD) && LengthSquared(*outD) > 0.25f;
        };
        Point3f rxO = orig;
        Vec3f rxD = dir;
        bool okX = traceWorld(filmXMm + dFilmX, filmYMm, &rxO, &rxD);
        if (!okX) {
            Point3f oNeg(0.0f);
            Vec3f dNeg(0.0f);
            if (traceWorld(filmXMm - dFilmX, filmYMm, &oNeg, &dNeg)) {
                rxO = orig + (orig - oNeg);
                rxD = Normalize(dir + (dir - dNeg));
                okX = IsFinite(rxO) && IsFinite(rxD) && LengthSquared(rxD) > 0.25f;
            }
        }
        Point3f ryO = orig;
        Vec3f ryD = dir;
        bool okY = traceWorld(filmXMm, filmYMm + dFilmY, &ryO, &ryD);
        if (!okY) {
            Point3f oNeg(0.0f);
            Vec3f dNeg(0.0f);
            if (traceWorld(filmXMm, filmYMm - dFilmY, &oNeg, &dNeg)) {
                ryO = orig + (orig - oNeg);
                ryD = Normalize(dir + (dir - dNeg));
                okY = IsFinite(ryO) && IsFinite(ryD) && LengthSquared(ryD) > 0.25f;
            }
        }
        rays.rayDiff[raySlot] = (okX && okY) ? MakeRayDiff(rxO, rxD, ryO, ryD)
                                             : MakeConeRayDiff(orig, dir, coneWidth, coneSpread);
        return;
    }

    if (camType == CameraType::kOrthographic) {
        if (cam.lensRadius > 0.0f) {
            Point3f pFocusX =
                camPos + camRight * (sx + dSx) + camUp * sy + camFwd * cam.focalDistance;
            Point3f pFocusY =
                camPos + camRight * sx + camUp * (sy + dSy) + camFwd * cam.focalDistance;
            rays.rayDiff[raySlot] =
                MakeRayDiff(orig, Normalize(pFocusX - orig), orig, Normalize(pFocusY - orig));
        } else {
            rays.rayDiff[raySlot] =
                MakeRayDiff(orig + camRight * dSx, dir, orig + camUp * dSy, dir);
        }
        return;
    }

    if (camType == CameraType::kEnvironment) {
        Vec3f rxD = EvalEnvironmentCameraDir(camRight, camUp, camFwd, uPx + du, vPx);
        Vec3f ryD = (vPx + dv <= 1.0f)
                        ? EvalEnvironmentCameraDir(camRight, camUp, camFwd, uPx, vPx + dv)
                        : Normalize(dir + (dir - EvalEnvironmentCameraDir(camRight, camUp, camFwd,
                                                                          uPx, vPx - dv)));
        rays.rayDiff[raySlot] = MakeRayDiff(orig, rxD, orig, ryD);
        return;
    }

    if (camType == CameraType::kFisheye) {
        float aspect = w / h;
        Vec3f rxD(0.0f);
        Vec3f ryD(0.0f);
        bool okX = EvalFisheyeCameraDir(aspect, cam.fisheyeFovRad, camFwd, camRight, camUp,
                                        uPx + du, vPx, &rxD);
        if (!okX && EvalFisheyeCameraDir(aspect, cam.fisheyeFovRad, camFwd, camRight, camUp,
                                         uPx - du, vPx, &rxD)) {
            rxD = Normalize(dir + (dir - rxD));
            okX = IsFinite(rxD) && LengthSquared(rxD) > 0.25f;
        }
        bool okY = EvalFisheyeCameraDir(aspect, cam.fisheyeFovRad, camFwd, camRight, camUp, uPx,
                                        vPx + dv, &ryD);
        if (!okY && EvalFisheyeCameraDir(aspect, cam.fisheyeFovRad, camFwd, camRight, camUp, uPx,
                                         vPx - dv, &ryD)) {
            ryD = Normalize(dir + (dir - ryD));
            okY = IsFinite(ryD) && LengthSquared(ryD) > 0.25f;
        }
        rays.rayDiff[raySlot] = (okX && okY) ? MakeRayDiff(orig, rxD, orig, ryD)
                                             : MakeConeRayDiff(orig, dir, coneWidth, coneSpread);
        return;
    }

    if (camType == CameraType::kSphericalStereo) {
        bool isLeft = (vPx < 0.5f);
        float eyeSign = isLeft ? -1.0f : 1.0f;
        float vEye = isLeft ? (vPx * 2.0f) : ((vPx - 0.5f) * 2.0f);
        float dvEye = dv * 2.0f;
        Point3f rxO(0.0f);
        Point3f ryO(0.0f);
        Vec3f rxD(0.0f);
        Vec3f ryD(0.0f);
        EvalSphericalStereoCameraRay(cam.interocularDist, camPos, camFwd, camRight, camUp, uPx + du,
                                     vEye, eyeSign, &rxO, &rxD);
        if (vEye + dvEye <= 1.0f) {
            EvalSphericalStereoCameraRay(cam.interocularDist, camPos, camFwd, camRight, camUp, uPx,
                                         vEye + dvEye, eyeSign, &ryO, &ryD);
        } else {
            Point3f oNeg(0.0f);
            Vec3f dNeg(0.0f);
            EvalSphericalStereoCameraRay(cam.interocularDist, camPos, camFwd, camRight, camUp, uPx,
                                         vEye - dvEye, eyeSign, &oNeg, &dNeg);
            ryO = orig + (orig - oNeg);
            ryD = Normalize(dir + (dir - dNeg));
        }
        rays.rayDiff[raySlot] = MakeRayDiff(rxO, rxD, ryO, ryD);
        return;
    }

    auto evalPerspDir = [&](float sxi, float syi, Vec3f* dOut) -> bool {
        float sxEff = 0.0f;
        float syEff = 0.0f;
        if (!ApplyPerspectiveDistortionShift(sxi, syi, cam.shiftX, cam.shiftY, cam.radialK1,
                                             cam.radialK2, &sxEff, &syEff)) {
            return false;
        }
        float cx = sxEff * cam.tanHalfFov;
        float cy = syEff * cam.tanHalfFov;
        Vec3f rayCam = camFwd + camRight * cx + camUp * cy;
        if (cam.lensRadius > 0.0f) {
            float tFocus =
                ComputeTiltedFocusDist(cam.focalDistance, cam.tiltXRad, cam.tiltYRad, cx, cy);
            Point3f pFocus = camPos + rayCam * tFocus;
            *dOut = Normalize(pFocus - orig);
        } else {
            *dOut = Normalize(rayCam);
        }
        return IsFinite(*dOut) && LengthSquared(*dOut) > 0.25f;
    };
    Vec3f rxD(0.0f);
    Vec3f ryD(0.0f);
    bool okX = evalPerspDir(sx + dSx, sy, &rxD);
    if (!okX && evalPerspDir(sx - dSx, sy, &rxD)) {
        rxD = Normalize(dir + (dir - rxD));
        okX = IsFinite(rxD) && LengthSquared(rxD) > 0.25f;
    }
    bool okY = evalPerspDir(sx, sy + dSy, &ryD);
    if (!okY && evalPerspDir(sx, sy - dSy, &ryD)) {
        ryD = Normalize(dir + (dir - ryD));
        okY = IsFinite(ryD) && LengthSquared(ryD) > 0.25f;
    }
    rays.rayDiff[raySlot] = (okX && okY) ? MakeRayDiff(orig, rxD, orig, ryD)
                                         : MakeConeRayDiff(orig, dir, coneWidth, coneSpread);
}

PBRT_D uint32_t ComputeRayBucket10(const Point3f& o, const Vec3f& d, const Point3f& bMin,
                                   const Vec3f& invDiag) {
    uint32_t qx =
        static_cast<uint32_t>(Clamp(static_cast<int>((o.x - bMin.x) * invDiag.x * 4.0f), 0, 3));
    uint32_t qy =
        static_cast<uint32_t>(Clamp(static_cast<int>((o.y - bMin.y) * invDiag.y * 4.0f), 0, 3));
    uint32_t qz =
        static_cast<uint32_t>(Clamp(static_cast<int>((o.z - bMin.z) * invDiag.z * 4.0f), 0, 3));
    uint32_t morton6 = ((qx & 2u) << 4u) | ((qy & 2u) << 3u) | ((qz & 2u) << 2u) |
                       ((qx & 1u) << 2u) | ((qy & 1u) << 1u) | (qz & 1u);

    float2 oct = EncodeOctUnitFloat2(d);
    uint32_t du =
        static_cast<uint32_t>(Clamp(static_cast<int>((oct.x * 0.5f + 0.5f) * 4.0f), 0, 3));
    uint32_t dv =
        static_cast<uint32_t>(Clamp(static_cast<int>((oct.y * 0.5f + 0.5f) * 4.0f), 0, 3));
    return (morton6 << 4u) | (du << 2u) | dv;
}

__global__ __launch_bounds__(256, 4) void CountRayBucketsKernel(RayQueue::View rays, Point3f bMin,
                                                                Vec3f invDiag, uint32_t* rayBuckets,
                                                                uint32_t* bucketCounts) {
    __shared__ uint32_t sHist[kRaySortBuckets];
    for (uint32_t k = threadIdx.x; k < kRaySortBuckets; k += blockDim.x) {
        sHist[k] = 0u;
    }
    __syncthreads();

    uint32_t rawCount = *rays.count;
    uint32_t rayCount = (rawCount < rays.capacity) ? rawCount : rays.capacity;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rayCount; i += stride) {
        uint32_t b = ComputeRayBucket10(Point3f(rays.ox[i], rays.oy[i], rays.oz[i]),
                                        Vec3f(rays.dx[i], rays.dy[i], rays.dz[i]), bMin, invDiag);
        rayBuckets[i] = b;
        atomicAdd(&sHist[b], 1u);
    }
    __syncthreads();

    for (uint32_t k = threadIdx.x; k < kRaySortBuckets; k += blockDim.x) {
        uint32_t c = sHist[k];
        if (c > 0u) {
            atomicAdd(&bucketCounts[k], c);
        }
    }
}

__global__ void PrefixSumBucketsKernel(uint32_t* bucketCounts, uint32_t* bucketOffsets) {
    __shared__ uint32_t sWarpSums[32];
    uint32_t tid = threadIdx.x;
    uint32_t val = (tid < kRaySortBuckets) ? bucketCounts[tid] : 0u;
    if (tid < kRaySortBuckets) {
        bucketCounts[tid] = 0u;
    }

    uint32_t lane = tid & 31u;
    uint32_t warpId = tid >> 5u;
    uint32_t inc = val;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, static_cast<unsigned int>(offset));
        if (lane >= static_cast<uint32_t>(offset)) inc += n;
    }
    if (lane == 31u) {
        sWarpSums[warpId] = inc;
    }
    __syncthreads();

    if (warpId == 0u) {
        uint32_t origW = sWarpSums[lane];
        uint32_t w = origW;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w, static_cast<unsigned int>(offset));
            if (lane >= static_cast<uint32_t>(offset)) w += n;
        }
        sWarpSums[lane] = w - origW;
    }
    __syncthreads();

    if (tid < kRaySortBuckets) {
        bucketOffsets[tid] = (inc - val) + sWarpSums[warpId];
    }
}

__global__ __launch_bounds__(256, 4) void ScatterSortedRayIndicesKernel(RayQueue::View rays,
                                                                        const uint32_t* rayBuckets,
                                                                        uint32_t* bucketOffsets,
                                                                        uint32_t* sortedRayIdx) {
    uint32_t rawCount = *rays.count;
    uint32_t rayCount = (rawCount < rays.capacity) ? rawCount : rays.capacity;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rayCount; i += stride) {
        uint32_t b = rayBuckets[i];
        uint32_t dst = atomicAdd(&bucketOffsets[b], 1u);
        sortedRayIdx[dst] = i;
    }
}

template <bool kTwoLevel, bool kProceduralPref = false>
__device__ __forceinline__ void
ResolveClosestHitItemImpl(DeviceSceneView scene, RayQueue::View rays, uint32_t rIdx, uint32_t depth,
                          Ray ray, RayHit hit, uint32_t packedPix, uint32_t pix, float rayTime,
                          MissQueue::View missQ, HitAreaLightQueue::View lightQ,
                          MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
                          MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
                          MediumRayQueue::View mediumQ, FilmBuffer::View film) {
    if (!hit.hit) {
        hit.t = kInfinity;
        hit.triIdx = 0xFFFFFFFFu;
        hit.instIdx = 0xFFFFFFFFu;
    }
    if (scene.extraPrimRes != nullptr) {
        uint32_t extraVisMask = (rays.rayDepthState != nullptr)
                                    ? static_cast<uint32_t>(GetRayVisMask(rays.rayDepthState[rIdx]))
                                    : static_cast<uint32_t>(kVisAll);
        ExtraPrimClosestResult ex = IntersectExtraPrimitivesClosestBVH(
            Ray(ray.o, ray.d, hit.t), rayTime, scene.extraPrimRes, extraVisMask);
        if (ex.primRef != 0xFFFFFFFFu) {
            hit.hit = true;
            hit.t = ex.t;
            hit.triIdx = ex.primRef;
            hit.instIdx = kMediumHitExtraPrimInst;
            hit.u = -1.0f;
            hit.v = 0.0f;
            hit.pError = Vec3f(0.0f);
        }
    }

    Vec3f beta(rays.betaR[rIdx], rays.betaG[rIdx], rays.betaB[rIdx]);
    float betaW = (rays.betaW != nullptr) ? rays.betaW[rIdx] : 0.0f;
    uint32_t rayFlags = UnpackRayFlags(packedPix);
    float prevPdf = rays.prevPdf[rIdx];
    uint32_t prevNOct = rays.prevNOct[rIdx];
    MediumStackRef medRef{rays.medStackIds, rays.medStackMeta, rays.capacity, rIdx};
    uint32_t depthState =
        (rays.rayDepthState != nullptr) ? rays.rayDepthState[rIdx] : PackRayDepthState(depth, 0u);
    uint32_t surfDepth = UnpackSurfaceDepth(depthState);
    uint32_t volDepth = UnpackVolDepth(depthState);
    uint8_t rayVisMask = GetRayVisMask(depthState);
    int32_t stackMedId = LoadTopMediumIdRef(medRef, scene.materials, scene.materialExt);
    float coneWidth = (rays.coneWidth != nullptr) ? rays.coneWidth[rIdx] : 0.0f;
    float coneSpread = (rays.coneSpread != nullptr) ? rays.coneSpread[rIdx] : 0.0f;
    float heroLambda = (rays.heroLambda != nullptr) ? rays.heroLambda[rIdx] : 0.0f;
    uint32_t pathState = (rays.pathState != nullptr) ? rays.pathState[rIdx] : 0u;
    uint32_t prevObjId =
        (rays.prevObjectId != nullptr) ? rays.prevObjectId[rIdx] : kNoLightLinkObjId;

    if (scene.hasAnalyticLights != 0u) {
        AnalyticLightHit ah{};
        if (IntersectAnalyticLightsBVH(scene, Ray(ray.o, ray.d, hit.t), &ah, rayVisMask)) {
            if (scene.mediumCount > 0u && mediumQ.ox != nullptr &&
                RayOverlapsAnyMedium(scene, ray, ah.t, stackMedId)) {
                PushMediumRayItem(mediumQ, ray, prevNOct, prevPdf, packedPix, medRef, depthState,
                                  coneWidth, coneSpread, beta, ah.t, ah.punctualIdx,
                                  kMediumHitAnalyticInst, ah.uv.x, ah.uv.y,
                                  Vec3f(ah.normal.x, ah.normal.y, ah.normal.z), rayTime, heroLambda,
                                  betaW, rays.rayDiff, rIdx, pathState, prevObjId);
            } else {
                ProcessAnalyticLightHit(scene, ray, prevNOct, prevPdf, rayFlags, beta, pix,
                                        depthState, ah, medRef, lightQ, film, heroLambda, betaW,
                                        pathState, prevObjId);
            }
            return;
        }
    }
    if (scene.mediumCount > 0u && mediumQ.ox != nullptr &&
        RayOverlapsAnyMedium(scene, ray, hit.t, stackMedId)) {
        PushMediumRayItem(mediumQ, ray, prevNOct, prevPdf, packedPix, medRef, depthState, coneWidth,
                          coneSpread, beta, hit.t, hit.triIdx, hit.instIdx, hit.u, hit.v,
                          hit.pError, rayTime, heroLambda, betaW, rays.rayDiff, rIdx, pathState,
                          prevObjId);
    } else if (hit.triIdx == 0xFFFFFFFFu) {
        PushMissItem(missQ, ray.d, beta, prevPdf, rayFlags, pix, surfDepth, heroLambda, betaW,
                     ray.o, prevNOct, volDepth, rayVisMask, pathState, prevObjId);
    } else {
        ProcessClosestHitSurface<kTwoLevel, kProceduralPref>(
            scene, ray, prevNOct, prevPdf, rayFlags, beta, pix, depthState, hit.triIdx, hit.instIdx,
            hit.t, hit.u, hit.v, hit.pError, medRef, coneWidth, coneSpread, lightQ, matteQ, glossyQ,
            glassMirrorQ, specialMatQ, film, rayTime, heroLambda, betaW, rays.rayDiff, rIdx,
            pathState, prevObjId);
    }
}

template <bool kTwoLevel, bool kProceduralPref, int kMinBlocks>
__global__ __launch_bounds__(128, kMinBlocks) void TraceClosestHitKernel(
    DeviceSceneView scene, RayQueue::View rays, const uint32_t* sortedRayIdx, uint32_t depth,
    uint32_t sampleIdx, MissQueue::View missQ, HitAreaLightQueue::View lightQ,
    MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    MediumRayQueue::View mediumQ, FilmBuffer::View film, unsigned long long* totalRays,
    uint32_t* rayCursor, uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
    uint32_t* gOverflowCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];

    ForEachPersistentRay(
        rays.count, rays.capacity, totalRays, rayCursor,
        [&](uint32_t i, uint32_t globalTid, uint32_t stride) {
            uint32_t rIdx = (sortedRayIdx != nullptr) ? sortedRayIdx[i] : i;
            Ray ray(Point3f(rays.ox[rIdx], rays.oy[rIdx], rays.oz[rIdx]),
                    Vec3f(rays.dx[rIdx], rays.dy[rIdx], rays.dz[rIdx]), kInfinity);
            uint32_t packedPix = rays.pixelIdx[rIdx];
            uint32_t pix = UnpackRayPixel(packedPix);
            float rayTime = (rays.rayTime != nullptr) ? rays.rayTime[rIdx] : 0.0f;
            uint32_t alphaHash = HashCombine(pix, HashCombine(sampleIdx, depth * 0x9E3779B9u + 1u));

            RayHit hit;
            AlphaTestData alphaTest{scene.triShading, scene.materials,
                                    scene.textures,   scene.textureCount,
                                    scene.instExtRes, scene.texExtRes,
                                    scene.procRes,    kTwoLevel ? nullptr : scene.passRes};
            uint32_t rayVisMask =
                (rays.rayDepthState != nullptr)
                    ? static_cast<uint32_t>(GetRayVisMask(rays.rayDepthState[rIdx]))
                    : static_cast<uint32_t>(kVisAll);
            if constexpr (kTwoLevel) {
                hit = IntersectTLASShared<false, false>(
                    scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, ray,
                    sStackBase, sStackMask, kBlockSize, gOverflowBase, gOverflowMaskTMin, globalTid,
                    stride, alphaTest, alphaHash, sStackTMin, scene.triMotion, scene.motionRes,
                    rayTime, gOverflowCount, 0u, rayVisMask);
            } else {
                hit = IntersectCWBVHShared<false, false>(
                    scene.bvhNodes, scene.triGeom, ray, sStackBase, sStackMask, kBlockSize,
                    gOverflowBase, gOverflowMaskTMin, globalTid, stride, alphaTest, alphaHash,
                    sStackTMin, scene.triMotion, rayTime, gOverflowCount, 0u, scene.motionRes,
                    rayVisMask);
            }
            ResolveClosestHitItemImpl<kTwoLevel, kProceduralPref>(
                scene, rays, rIdx, depth, ray, hit, packedPix, pix, rayTime, missQ, lightQ, matteQ,
                glossyQ, glassMirrorQ, specialMatQ, mediumQ, film);
        });
}

template <bool kTwoLevel>
__global__ __launch_bounds__(128, 2) void TraceClosestHitAlphaBvhKernel(
    DeviceSceneView scene, RayQueue::View rays, const uint32_t* sortedRayIdx, uint32_t depth,
    uint32_t sampleIdx, GpuProcRawHit* procRawHits, unsigned long long* totalRays,
    uint32_t* rayCursor, uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
    uint32_t* gOverflowCount) {
    if (procRawHits == nullptr) return;
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];

    ForEachPersistentRay(
        rays.count, rays.capacity, totalRays, rayCursor,
        [&](uint32_t i, uint32_t globalTid, uint32_t stride) {
            uint32_t rIdx = (sortedRayIdx != nullptr) ? sortedRayIdx[i] : i;
            Ray ray(Point3f(rays.ox[rIdx], rays.oy[rIdx], rays.oz[rIdx]),
                    Vec3f(rays.dx[rIdx], rays.dy[rIdx], rays.dz[rIdx]), kInfinity);
            uint32_t pix = UnpackRayPixel(rays.pixelIdx[rIdx]);
            float rayTime = (rays.rayTime != nullptr) ? rays.rayTime[rIdx] : 0.0f;
            uint32_t alphaHash = HashCombine(pix, HashCombine(sampleIdx, depth * 0x9E3779B9u + 1u));
            AlphaTestData alphaTest{scene.triShading, scene.materials,
                                    scene.textures,   scene.textureCount,
                                    scene.instExtRes, scene.texExtRes,
                                    scene.procRes,    kTwoLevel ? nullptr : scene.passRes};
            uint32_t rayVisMask =
                (rays.rayDepthState != nullptr)
                    ? static_cast<uint32_t>(GetRayVisMask(rays.rayDepthState[rIdx]))
                    : static_cast<uint32_t>(kVisAll);
            RayHit hit;
            if constexpr (kTwoLevel) {
                hit = IntersectTLASShared<false, true>(
                    scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, ray,
                    sStackBase, sStackMask, kBlockSize, gOverflowBase, gOverflowMaskTMin, globalTid,
                    stride, alphaTest, alphaHash, sStackTMin, scene.triMotion, scene.motionRes,
                    rayTime, gOverflowCount, 0u, rayVisMask);
            } else {
                hit = IntersectCWBVHShared<false, true>(
                    scene.bvhNodes, scene.triGeom, ray, sStackBase, sStackMask, kBlockSize,
                    gOverflowBase, gOverflowMaskTMin, globalTid, stride, alphaTest, alphaHash,
                    sStackTMin, scene.triMotion, rayTime, gOverflowCount, 0u, scene.motionRes,
                    rayVisMask);
            }
            GpuProcRawHit out{};
            out.t = hit.hit ? hit.t : kInfinity;
            out.triIdx = hit.hit ? hit.triIdx : 0xFFFFFFFFu;
            out.instIdx = hit.hit ? hit.instIdx : 0xFFFFFFFFu;
            out.u = hit.u;
            out.v = hit.v;
            out.errX = hit.pError.x;
            out.errY = hit.pError.y;
            out.errZ = hit.pError.z;
            procRawHits[i] = out;
        });
}

template <bool kTwoLevel>
__global__ __launch_bounds__(128, 3) void ResolveClosestHitAlphaKernel(
    DeviceSceneView scene, RayQueue::View rays, const uint32_t* sortedRayIdx, uint32_t depth,
    const GpuProcRawHit* procRawHits, MissQueue::View missQ, HitAreaLightQueue::View lightQ,
    MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    MediumRayQueue::View mediumQ, FilmBuffer::View film) {
    uint32_t rawCount = *rays.count;
    uint32_t rayCount = (rawCount < rays.capacity) ? rawCount : rays.capacity;
    if (rayCount == 0u || procRawHits == nullptr) return;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rayCount; i += stride) {
        uint32_t rIdx = (sortedRayIdx != nullptr) ? sortedRayIdx[i] : i;
        Ray ray(Point3f(rays.ox[rIdx], rays.oy[rIdx], rays.oz[rIdx]),
                Vec3f(rays.dx[rIdx], rays.dy[rIdx], rays.dz[rIdx]), kInfinity);
        uint32_t packedPix = rays.pixelIdx[rIdx];
        uint32_t pix = UnpackRayPixel(packedPix);
        float rayTime = (rays.rayTime != nullptr) ? rays.rayTime[rIdx] : 0.0f;
        const GpuProcRawHit rh = procRawHits[i];
        RayHit hit{};
        hit.hit = (rh.triIdx != 0xFFFFFFFFu);
        hit.t = rh.t;
        hit.triIdx = rh.triIdx;
        hit.instIdx = rh.instIdx;
        hit.u = rh.u;
        hit.v = rh.v;
        hit.pError = Vec3f(rh.errX, rh.errY, rh.errZ);
        ResolveClosestHitItemImpl<kTwoLevel, true>(scene, rays, rIdx, depth, ray, hit, packedPix,
                                                   pix, rayTime, missQ, lightQ, matteQ, glossyQ,
                                                   glassMirrorQ, specialMatQ, mediumQ, film);
    }
}

template <bool kTwoLevel, bool kProceduralOpacity, int kMinBlocks>
__global__ __launch_bounds__(128, kMinBlocks) void TraceSssRaysKernel(
    DeviceSceneView scene, SssRayQueue::View sssRays, uint32_t sampleIdx,
    SubsurfaceWalkQueue::View sssWalkQ, unsigned long long* totalRays, uint32_t* rayCursor,
    uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];

    ForEachPersistentRay(
        sssRays.count, sssRays.capacity, totalRays, rayCursor,
        [&](uint32_t i, uint32_t globalTid, uint32_t stride) {
            Ray ray(Point3f(sssRays.ox[i], sssRays.oy[i], sssRays.oz[i]),
                    Vec3f(sssRays.dx[i], sssRays.dy[i], sssRays.dz[i]), sssRays.tMax[i]);
            uint32_t targetObjId = sssRays.sssObjId[i];
            float rayTime = (sssRays.rayTime != nullptr) ? sssRays.rayTime[i] : 0.0f;
            uint32_t alphaHash =
                HashCombine(sssRays.pixelIdx[i], HashCombine(sampleIdx, 0x517CC1B7u));
            AlphaTestData alphaTest{scene.triShading, scene.materials,
                                    scene.textures,   scene.textureCount,
                                    scene.instExtRes, scene.texExtRes,
                                    scene.procRes,    kTwoLevel ? nullptr : scene.passRes};

            RayHit hit;
            if constexpr (kTwoLevel) {
                hit = IntersectTLASShared<true, kProceduralOpacity>(
                    scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, ray,
                    sStackBase, sStackMask, kBlockSize, gOverflowBase, gOverflowMaskTMin, globalTid,
                    stride, alphaTest, alphaHash, sStackTMin, scene.triMotion, scene.motionRes,
                    rayTime, gOverflowCount, targetObjId, kVisSss);
            } else {
                hit = IntersectCWBVHShared<true, kProceduralOpacity>(
                    scene.bvhNodes, scene.triGeom, ray, sStackBase, sStackMask, kBlockSize,
                    gOverflowBase, gOverflowMaskTMin, globalTid, stride, alphaTest, alphaHash,
                    sStackTMin, scene.triMotion, rayTime, gOverflowCount, targetObjId,
                    scene.motionRes, kVisSss);
            }

            auto pushSssWalkFromRay = [&](const Point3f& p, float t, float errDist,
                                          const Normal3f& ng, const Normal3f& ns,
                                          const Vec2f& exitUv, float coneFootprint,
                                          float hitConeWidth, float coneSpread) {
                Point3f entryP(sssRays.entryPx[i], sssRays.entryPy[i], sssRays.entryPz[i]);
                uint32_t entryNOct = sssRays.entryNOct[i];
                Vec3f alb(sssRays.albR[i], sssRays.albG[i], sssRays.albB[i]);
                Vec3f mfp(sssRays.mfpR[i], sssRays.mfpG[i], sssRays.mfpB[i]);
                Vec3f beta(sssRays.betaR[i], sssRays.betaG[i], sssRays.betaB[i]);
                MediumStackRef medRef{sssRays.medStackIds, sssRays.medStackMeta, sssRays.capacity,
                                      i};
                uint32_t depthState = (sssRays.rayDepthState != nullptr)
                                          ? sssRays.rayDepthState[i]
                                          : PackRayDepthState(0u, 0u);
                float heroLambda = (sssRays.heroLambda != nullptr) ? sssRays.heroLambda[i] : 0.0f;
                float betaW = (sssRays.betaW != nullptr) ? sssRays.betaW[i] : 0.0f;
                uint32_t pathState = (sssRays.pathState != nullptr) ? sssRays.pathState[i] : 0u;
                PushSssWalkHit(sssWalkQ, p, t, errDist, -ray.d, ng, ns, entryP, entryNOct, alb, mfp,
                               exitUv, coneFootprint, beta, targetObjId, sssRays.sssMatId[i],
                               sssRays.sssFlags[i], sssRays.pixelIdx[i], medRef, depthState,
                               hitConeWidth, coneSpread, rayTime, heroLambda, betaW, pathState);
            };

            if (scene.extraPrimRes != nullptr) {
                float hitT = hit.hit ? hit.t : ray.tMax;
                Ray spRay(ray.o, ray.d, hitT);
                ExtraPrimHit bestSp{};
                if (IntersectExtraPrimitivesSssBVH(spRay, rayTime, targetObjId, scene.extraPrimRes,
                                                   &bestSp)) {
                    float coneSpread = sssRays.coneSpread[i];
                    float hitConeWidth = sssRays.coneWidth[i] + bestSp.t * coneSpread;
                    pushSssWalkFromRay(bestSp.p, bestSp.t, bestSp.errDist, bestSp.ng, bestSp.ng,
                                       bestSp.uv, hitConeWidth, hitConeWidth, coneSpread);
                    return;
                }
            }

            if (!hit.hit) return;

            float coneSpread = sssRays.coneSpread[i];
            if constexpr (kTwoLevel) {
                SssTriangleHitResolved sssHit{};
                ResolveSssTriangleHitGeomDev<true>(scene, hit.triIdx, hit.instIdx, hit.u, hit.v,
                                                   rayTime, &sssHit);
                float hitConeWidth = sssRays.coneWidth[i] + hit.t * coneSpread;
                float coneFootprint = hitConeWidth * sssHit.coneFootprint /
                                      fmaxf(0.15f, fabsf(Dot(sssHit.ns, -ray.d)));
                pushSssWalkFromRay(sssHit.p, hit.t, sssHit.errDist, sssHit.ng, sssHit.ns, sssHit.uv,
                                   coneFootprint, hitConeWidth, coneSpread);
            } else {
                SssTriangleHitResolved sssHit = ResolveSssTriangleHit<false>(
                    scene, hit.triIdx, hit.instIdx, hit.t, hit.u, hit.v, -ray.d,
                    sssRays.coneWidth[i], coneSpread, rayTime);
                pushSssWalkFromRay(sssHit.p, hit.t, sssHit.errDist, sssHit.ng, sssHit.ns, sssHit.uv,
                                   sssHit.coneFootprint, sssHit.hitConeWidth, coneSpread);
            }
        });
}

PBRT_D Vec3f ComputeMissRgb(const float* __restrict__ rgb2specLut, const Vec3f& le, float weight,
                            float4 beta4, float heroLambda, bool isBounce, float indirectClamp) {
    if (heroLambda != 0.0f) {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLambda, &sw);
        float4 le4 = EvalRgbSpectrum4(rgb2specLut, le, sw.lambda);
        if (sw.secondaryTerminated) le4 = TerminateSecondary4(le4);
        float4 rad4 = Scale4(Mul4(beta4, le4), weight);
        if (isBounce) rad4 = ClampRadiance4(rad4, indirectClamp);
        return SpectralToLinearRGB4(rad4, heroLambda);
    }
    Vec3f rad = BetaVec3(beta4) * le * weight;
    if (isBounce) rad = ClampRadiance(rad, indirectClamp);
    return rad;
}

PBRT_D void AccumulateMissEmission(const float* __restrict__ rgb2specLut, const Vec3f& le,
                                   float weight, float4 beta4, float heroLambda, bool isBounce,
                                   float indirectClamp, uint32_t pix, bool isDirect, bool isFromVol,
                                   bool isPrimaryVolScatter, FilmBuffer::View film,
                                   uint32_t pathState = 0u, uint32_t lightGroupId = 0u,
                                   bool depositPass = true) {
    Vec3f rgb = ComputeMissRgb(rgb2specLut, le, weight, beta4, heroLambda, isBounce, indirectClamp);
    AddFilmRadiance(film, pix, rgb, isDirect);
    if (depositPass && film.passFilm != nullptr &&
        (film.passFilm->passAovFlags & (kPassAovLightGroups | kPassAovLpe)) != 0u) {
        float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
        DepositPassRadianceFromPathDev(film.passFilm, fw, pix, rgb, UnpackLpeState(pathState),
                                       kLpeLightEnv, lightGroupId);
    }
    if (isFromVol) {
        AddFilmVolumeRadiance(film, pix, rgb, isPrimaryVolScatter);
    }
}

PBRT_D_NOINLINE void EvalMissInfiniteAndSun(
    const GpuInfiniteLight* __restrict__ infiniteLights, uint32_t infiniteLightCount,
    const GpuPortalLight* __restrict__ portals, uint32_t portalCount,
    const GpuSunDisk* __restrict__ sunDisk, const float* __restrict__ rgb2specLut, float probEnv,
    float probSunDisk, const Vec3f& dir, const Point3f& prevO, const Normal3f& prevN,
    bool hasPrevNormal, bool applyMis, float prevPdf, float4 beta4, float heroLambda, bool isBounce,
    float indirectClamp, uint32_t pix, bool isDirect, bool isFromVol, bool isPrimaryVolScatter,
    FilmBuffer::View film, const GpuPassResources* passRes, uint8_t rayVisMask,
    uint32_t prevObjId = kNoLightLinkObjId, uint32_t pathState = 0u) {
    const bool wantPassDeposit =
        (film.passFilm != nullptr) &&
        ((film.passFilm->passAovFlags & (kPassAovLightGroups | kPassAovLpe)) != 0u);
    if (infiniteLights != nullptr && infiniteLightCount > 0u) {
        Vec3f le(0.0f);
        if (passRes != nullptr &&
            (passRes->passFlags & (kPassFlagHasLightVis | kPassFlagHasLightLinks)) != 0u) {
            for (uint32_t k = 0u; k < infiniteLightCount; ++k) {
                if (IsInfiniteLightVisible(passRes, k, rayVisMask) &&
                    IsInfiniteLightLinked(passRes, prevObjId, k)) {
                    le += EvalSingleInfiniteLight(infiniteLights[k], dir);
                }
            }
        } else {
            le = EvalAllInfiniteLightsList(infiniteLights, infiniteLightCount, dir);
        }
        if (MaxComponent(le) > 0.0f) {
            float weight = 1.0f;
            if (applyMis && probEnv > 0.0f) {
                float envPdf = (portalCount > 0u && portals != nullptr)
                                   ? InfiniteLightsPdfWithPortalsList(
                                         infiniteLights, infiniteLightCount, portals, portalCount,
                                         prevO, prevN, hasPrevNormal, dir)
                                   : InfiniteLightsPdfList(infiniteLights, infiniteLightCount, dir);
                weight = PowerHeuristic(1, prevPdf, 1, envPdf * probEnv);
            }
            if (!wantPassDeposit || infiniteLightCount == 1u) {
                uint32_t envGrp = GetInfiniteLightGroup(passRes, 0u);
                AccumulateMissEmission(rgb2specLut, le, weight, beta4, heroLambda, isBounce,
                                       indirectClamp, pix, isDirect, isFromVol, isPrimaryVolScatter,
                                       film, pathState, envGrp, wantPassDeposit);
            } else {
                AccumulateMissEmission(rgb2specLut, le, weight, beta4, heroLambda, isBounce,
                                       indirectClamp, pix, isDirect, isFromVol, isPrimaryVolScatter,
                                       film, pathState, 0u, false);
                float clampScale = 1.0f;
                if (isBounce && indirectClamp > 0.0f) {
                    Vec3f unclampedTot =
                        ComputeMissRgb(rgb2specLut, le, weight, beta4, heroLambda, false, 0.0f);
                    Vec3f clampedTot = ComputeMissRgb(rgb2specLut, le, weight, beta4, heroLambda,
                                                      true, indirectClamp);
                    float uLum = Luminance(unclampedTot);
                    float cLum = Luminance(clampedTot);
                    if (uLum > 1e-12f && cLum < uLum) {
                        clampScale = cLum / uLum;
                    }
                }
                float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
                uint8_t lpeS = UnpackLpeState(pathState);
                for (uint32_t k = 0u; k < infiniteLightCount; ++k) {
                    if (!IsInfiniteLightVisible(passRes, k, rayVisMask) ||
                        !IsInfiniteLightLinked(passRes, prevObjId, k)) {
                        continue;
                    }
                    Vec3f lek = EvalSingleInfiniteLight(infiniteLights[k], dir);
                    if (MaxComponent(lek) <= 0.0f) continue;
                    Vec3f rgbK =
                        ComputeMissRgb(rgb2specLut, lek, weight, beta4, heroLambda, false, 0.0f) *
                        clampScale;
                    DepositPassRadianceFromPathDev(film.passFilm, fw, pix, rgbK, lpeS, kLpeLightEnv,
                                                   GetInfiniteLightGroup(passRes, k));
                }
            }
        }
    }
    if (sunDisk != nullptr && sunDisk->enabled != 0u &&
        IsInfiniteLightVisible(passRes, 0u, rayVisMask) &&
        IsInfiniteLightLinked(passRes, prevObjId, 0u)) {
        Vec3f sunLe = EvalSunDiskRadiance(*sunDisk, dir);
        if (MaxComponent(sunLe) > 0.0f) {
            float weight = 1.0f;
            if (applyMis && probSunDisk > 0.0f) {
                float sunPdf = SunDiskPdf(*sunDisk, dir) * probSunDisk;
                weight = PowerHeuristic(1, prevPdf, 1, sunPdf);
            }
            AccumulateMissEmission(rgb2specLut, sunLe, weight, beta4, heroLambda, isBounce,
                                   indirectClamp, pix, isDirect, isFromVol, isPrimaryVolScatter,
                                   film, pathState, GetInfiniteLightGroup(passRes, 0u),
                                   wantPassDeposit);
        }
    }
}

__global__ __launch_bounds__(128, 6) void HandleMissRaysKernel(DeviceSceneView scene,
                                                               MissQueue::View missQ,
                                                               uint32_t depth, float indirectClamp,
                                                               FilmBuffer::View film,
                                                               bool suppressPrimaryEnv) {
    if (!SceneHasInfiniteOrSunLight(scene)) return;
    uint32_t rawCount = *missQ.count;
    uint32_t count = (rawCount < missQ.capacity) ? rawCount : missQ.capacity;
    if (count == 0u) return;

    (void)depth;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t flags = missQ.flags[i];
        uint32_t surfDepth = UnpackHitSurfaceDepth(flags);
        uint32_t volDepth = UnpackHitVolDepth(flags);
        uint8_t rayVisMask = UnpackHitRayVisMask(flags);
        bool isFromVol = ((flags & kPixelFlagMediumScatter) != 0u) || (volDepth > 0u);
        bool isBounce = (surfDepth > 0u) || isFromVol;
        if (suppressPrimaryEnv && !isBounce) continue;
        bool isDirect = (surfDepth == 0u && volDepth <= 1u) || (surfDepth == 1u && volDepth == 0u);
        bool isPrimaryVolScatter = (surfDepth == 0u && volDepth == 1u);
        if (surfDepth > 0u && (flags & kPixelFlagRestirHandled) != 0u) continue;
        Vec3f dir(missQ.dx[i], missQ.dy[i], missQ.dz[i]);
        Vec3f beta(missQ.betaR[i], missQ.betaG[i], missQ.betaB[i]);
        float betaW = (missQ.betaW != nullptr) ? missQ.betaW[i] : 0.0f;
        float heroLambda = (missQ.heroLambda != nullptr) ? missQ.heroLambda[i] : 0.0f;
        float4 beta4 = MakeBeta4(beta, betaW);
        bool isSpec = (flags & kPixelFlagSpecular) != 0u;
        bool applyMis = isBounce && !isSpec;
        Point3f prevO(0.0f);
        Normal3f prevN(0.0f, 1.0f, 0.0f);
        bool hasPrevNormal = false;
        if (missQ.prevOx != nullptr) {
            prevO = Point3f(missQ.prevOx[i], missQ.prevOy[i], missQ.prevOz[i]);
            hasPrevNormal = (flags & (kPixelFlagMediumScatter | kPixelFlagTwoSided)) == 0u;
            if (hasPrevNormal) {
                prevN = DecodeOctNormal(missQ.prevNOct[i]);
            }
        }
        uint32_t linkObjId = (surfDepth > 0u && missQ.prevObjectId != nullptr)
                                 ? missQ.prevObjectId[i]
                                 : kNoLightLinkObjId;
        uint32_t missPathState = (missQ.pathState != nullptr) ? missQ.pathState[i] : 0u;
        EvalMissInfiniteAndSun(scene.infiniteLights, scene.infiniteLightCount, scene.portals,
                               scene.portalCount, scene.sunDisk, scene.rgb2specLut, scene.probEnv,
                               scene.probSunDisk, dir, prevO, prevN, hasPrevNormal, applyMis,
                               missQ.prevPdf[i], beta4, heroLambda, isBounce, indirectClamp,
                               missQ.pixelIdx[i], isDirect, isFromVol, isPrimaryVolScatter, film,
                               scene.passRes, rayVisMask, linkObjId, missPathState);
    }
}

PBRT_D_NOINLINE void DepositAreaLightPassRadianceDev(const GpuPassFilmView* pf,
                                                     const float* curFilterWeight,
                                                     const GpuPassResources* passRes,
                                                     const uint32_t* pathStateArr, uint32_t idx,
                                                     uint32_t lid, uint32_t pix, Vec3f outRgb) {
    if (pf == nullptr) return;
    bool isAnalytic = (lid & kHitLightAnalyticFlag) != 0u;
    uint32_t groupId = isAnalytic ? GetPunctualLightGroup(passRes, lid & ~kHitLightAnalyticFlag)
                                  : GetAreaLightGroup(passRes, lid);
    uint8_t lightSym = isAnalytic ? kLpeLightPunctual : kLpeLightArea;
    uint8_t curLpeState = (pathStateArr != nullptr) ? UnpackLpeState(pathStateArr[idx]) : 0u;
    float fw = (curFilterWeight != nullptr) ? curFilterWeight[pix] : 1.0f;
    DepositPassRadianceFromPathDev(pf, fw, pix, outRgb, curLpeState, lightSym, groupId);
}

__global__ __launch_bounds__(128, 6) void HandleAreaLightHitsKernel(DeviceSceneView scene,
                                                                    HitAreaLightQueue::View lightQ,
                                                                    uint32_t depth,
                                                                    float indirectClamp,
                                                                    FilmBuffer::View film) {
    uint32_t rawCount = *lightQ.count;
    uint32_t count = (rawCount < lightQ.capacity) ? rawCount : lightQ.capacity;
    if (count == 0u) return;

    (void)depth;
    float pArea = scene.probLightBvh;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t flags = lightQ.flags[i];
        uint32_t surfDepth = UnpackHitSurfaceDepth(flags);
        uint32_t volDepth = UnpackHitVolDepth(flags);
        uint8_t rayVisMask = UnpackHitRayVisMask(flags);
        bool isFromVol = ((flags & kPixelFlagMediumScatter) != 0u) || (volDepth > 0u);
        bool isBounce = (surfDepth > 0u) || isFromVol;
        bool isDirect = (surfDepth == 0u && volDepth <= 1u) || (surfDepth == 1u && volDepth == 0u);
        bool isPrimaryVolScatter = (surfDepth == 0u && volDepth == 1u);
        if (surfDepth > 0u && (flags & kPixelFlagRestirHandled) != 0u) continue;
        if (surfDepth >= 2u && (flags & kPixelFlagSpecular) != 0u && lightQ.prevPdf[i] < 0.0f) {
            continue;
        }
        uint32_t lid = lightQ.lightId[i];
        uint32_t linkObjId = (surfDepth > 0u && lightQ.prevObjectId != nullptr)
                                 ? lightQ.prevObjectId[i]
                                 : kNoLightLinkObjId;

        Vec3f rad(0.0f);
        Vec3f texCol(1.0f);
        bool hasTexCol = false;
        bool isScalarTex = false;
        int32_t lightSpdId = -1;
        float weight = 1.0f;

        if ((lid & kHitLightAnalyticFlag) != 0u) {
            uint32_t pIdx = lid & ~kHitLightAnalyticFlag;
            if (pIdx >= scene.punctualLightCount || scene.punctualLights == nullptr) continue;
            if (!IsPunctualLightVisible(scene.passRes, pIdx, rayVisMask)) continue;
            if (!IsPunctualLightLinked(scene.passRes, linkObjId, pIdx)) continue;
            const GpuPunctualLight pl = scene.punctualLights[pIdx];
            auto type = static_cast<PunctualLightType>(pl.type);
            Vec3f wi(lightQ.dirX[i], lightQ.dirY[i], lightQ.dirZ[i]);
            if (type == PunctualLightType::kDisk || type == PunctualLightType::kQuad) {
                Normal3f ln = (type == PunctualLightType::kQuad)
                                  ? QuadLightNormal(pl)
                                  : Normal3f(Normalize(pl.direction));
                bool doubleSided = (pl.flags & kPunctualFlagDoubleSided) != 0u;
                float dotL = Dot(ln, -wi);
                if (!doubleSided && dotL <= 0.0f) continue;
            }
            if (pl.ProfileTexId() >= 0 &&
                static_cast<uint32_t>(pl.ProfileTexId()) < scene.textureCount) {
                if (type == PunctualLightType::kSphere || type == PunctualLightType::kDisk) {
                    texCol = EvalPhotometricProfile(pl, -wi, scene.textures, scene.textureCount);
                    hasTexCol = true;
                    isScalarTex = ((pl.flags & kPunctualFlagScalarProfile) != 0u);
                } else if (type == PunctualLightType::kQuad) {
                    int32_t tid = pl.ProfileTexId();
                    if ((pl.flags & kPunctualFlagScalarProfile) != 0u) {
                        texCol =
                            Vec3f(tex2D<float>(scene.textures[tid], lightQ.uvX[i], lightQ.uvY[i]));
                        isScalarTex = true;
                    } else {
                        float4 c = tex2D<float4>(scene.textures[tid], lightQ.uvX[i], lightQ.uvY[i]);
                        texCol = Vec3f(c.x, c.y, c.z);
                    }
                    hasTexCol = true;
                }
            }
            rad = pl.colorIntensity * texCol;
            lightSpdId = pl.spdId;
            if (Luminance(rad) <= 0.0f && (lightSpdId < 0 || Luminance(texCol) <= 0.0f)) continue;

            if (isBounce && (flags & kPixelFlagSpecular) == 0u && scene.lightNodeCount > 0u) {
                Point3f prevO(lightQ.prevOx[i], lightQ.prevOy[i], lightQ.prevOz[i]);
                Normal3f prevN = DecodeOctNormal(lightQ.prevNOct[i]);
                bool hasPrevNormal = (flags & (kPixelFlagMediumScatter | kPixelFlagTwoSided)) == 0u;
                float pmf =
                    LightBVHPmfPunctual(scene.lightNodes, scene.punctualLights,
                                        scene.lightNodeCount, prevO, prevN, hasPrevNormal, pIdx);
                float solidPdf = AnalyticLightSolidAnglePdf(pl, prevO, wi);
                float lightPdf = pmf * pArea * solidPdf;
                weight = PowerHeuristic(1, lightQ.prevPdf[i], 1, lightPdf);
            }
        } else {
            if (lid >= scene.lightCount || scene.lights == nullptr) continue;
            if (!IsAreaLightVisible(scene.passRes, lid, rayVisMask)) continue;
            if (!IsAreaLightLinked(scene.passRes, linkObjId, lid)) continue;
            const GpuAreaLight light = scene.lights[lid];
            Vec3f wi(lightQ.dirX[i], lightQ.dirY[i], lightQ.dirZ[i]);
            float dotLight = Dot(light.normal, -wi);
            float cosLight = light.IsDoubleSided() ? fabsf(dotLight) : dotLight;
            if (cosLight <= 0.0f) continue;

            float b1 = lightQ.uvX[i];
            float b2 = lightQ.uvY[i];
            float b0 = 1.0f - b1 - b2;
            Vec2f triUv = b0 * light.uv0 + b1 * light.uv1 + b2 * light.uv2;

            rad = light.radiance;
            lightSpdId = light.spdId;
            if (light.emissiveTexId >= 0 &&
                static_cast<uint32_t>(light.emissiveTexId) < scene.textureCount) {
                float4 emTex = SampleTexDev(scene, light.emissiveTexId, triUv.x, triUv.y);
                texCol = Vec3f(emTex.x, emTex.y, emTex.z);
                hasTexCol = true;
                rad *= texCol;
            }
            if (Luminance(rad) <= 0.0f && lightSpdId < 0) continue;

            if (isBounce && (flags & kPixelFlagSpecular) == 0u && scene.lightNodeCount > 0u) {
                Point3f prevO(lightQ.prevOx[i], lightQ.prevOy[i], lightQ.prevOz[i]);
                Normal3f prevN = DecodeOctNormal(lightQ.prevNOct[i]);
                bool hasPrevNormal = (flags & (kPixelFlagMediumScatter | kPixelFlagTwoSided)) == 0u;
                float pmf = LightBVHPmf(scene.lightNodes, scene.lights, scene.lightNodeCount, prevO,
                                        prevN, hasPrevNormal, lid);
                float texPdf = 1.0f;
                if (light.distId >= 0 && scene.lightAliasEntries != nullptr &&
                    scene.lightAliasDescs != nullptr &&
                    static_cast<uint32_t>(light.distId) < scene.lightAliasDescCount) {
                    Vec2f uSquare = InvertUniformTriangle(b0, b1);
                    texPdf = AliasTable2DPdf(scene.lightAliasEntries,
                                             scene.lightAliasDescs[light.distId], uSquare);
                }
                float dist = lightQ.hitDist[i];
                float lightPdf =
                    pmf * pArea * (texPdf * dist * dist) / (fmaxf(light.area, 1e-10f) * cosLight);
                weight = PowerHeuristic(1, lightQ.prevPdf[i], 1, lightPdf);
            }
        }

        Vec3f beta(lightQ.betaR[i], lightQ.betaG[i], lightQ.betaB[i]);
        float betaW = (lightQ.betaW != nullptr) ? lightQ.betaW[i] : 0.0f;
        float heroLambda = (lightQ.heroLambda != nullptr) ? lightQ.heroLambda[i] : 0.0f;
        Vec3f outRgb(0.0f);
        if (heroLambda != 0.0f) {
            float4 le4 = EvalRgbOrSpd4(scene, rad, lightSpdId, heroLambda);
            if (lightSpdId >= 0 && hasTexCol) {
                le4 = isScalarTex ? Scale4(le4, texCol.x)
                                  : Mul4(le4, EvalRgbOrSpd4(scene, texCol, -1, heroLambda));
            }
            float4 contrib4 = Scale4(Mul4(MakeBeta4(beta, betaW), le4), weight);
            if (isBounce) contrib4 = ClampRadiance4(contrib4, indirectClamp);
            outRgb = SpectralToLinearRGB4(contrib4, heroLambda);
        } else {
            Vec3f contrib = beta * rad * weight;
            if (isBounce) contrib = ClampRadiance(contrib, indirectClamp);
            outRgb = contrib;
        }
        AddFilmRadiance(film, lightQ.pixelIdx[i], outRgb, isDirect);
        if (film.passFilm != nullptr &&
            (film.passFilm->passAovFlags & (kPassAovLightGroups | kPassAovLpe)) != 0u) {
            DepositAreaLightPassRadianceDev(film.passFilm, film.curFilterWeight, scene.passRes,
                                            lightQ.pathState, i, lid, lightQ.pixelIdx[i], outRgb);
        }
        if (isFromVol) {
            AddFilmVolumeRadiance(film, lightQ.pixelIdx[i], outRgb, isPrimaryVolScatter);
        }
    }
}

template <bool kTwoLevel, bool kProceduralOpacity, bool kShadowLink>
__device__ __forceinline__ void
TraceShadowRaysImpl(DeviceSceneView scene, ShadowRayQueue::View shadowQ, uint32_t sampleIdx,
                    FilmBuffer::View film, unsigned long long* totalRays, uint32_t* rayCursor,
                    uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount,
                    uint32_t* sStackBase, uint16_t* sStackMask, uint8_t* restirOccluded) {
    ForEachPersistentRay(
        shadowQ.count, shadowQ.capacity, totalRays, rayCursor,
        [&](uint32_t i, uint32_t globalTid, uint32_t stride) {
            Ray ray(Point3f(shadowQ.ox[i], shadowQ.oy[i], shadowQ.oz[i]),
                    Vec3f(shadowQ.dx[i], shadowQ.dy[i], shadowQ.dz[i]), shadowQ.tMax[i]);
            float rayTime = (shadowQ.rayTime != nullptr) ? shadowQ.rayTime[i] : 0.0f;
            uint32_t alphaHash =
                HashCombine(shadowQ.pixelIdx[i], HashCombine(sampleIdx, 0x9E3779B9u));
            AlphaTestData alphaTest{scene.triShading,   scene.materials,  scene.textures,
                                    scene.textureCount, scene.instExtRes, scene.texExtRes,
                                    scene.procRes,      scene.passRes};
            uint64_t shMask = kDefaultLinkMask;
            if constexpr (kShadowLink) {
                shMask = (shadowQ.shadowLinkMask != nullptr) ? shadowQ.shadowLinkMask[i]
                                                             : kDefaultLinkMask;
            }
            bool occ = false;
            if constexpr (kTwoLevel) {
                occ = OccludedTLASShared<kProceduralOpacity, kShadowLink>(
                    scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, ray,
                    sStackBase, sStackMask, kBlockSize, gOverflowBase, gOverflowMaskTMin, globalTid,
                    stride, alphaTest, alphaHash, scene.triMotion, scene.motionRes, rayTime,
                    gOverflowCount, kVisShadow, shMask);
            } else {
                occ = OccludedCWBVHShared<kProceduralOpacity, kShadowLink>(
                    scene.bvhNodes, scene.triGeom, ray, sStackBase, sStackMask, kBlockSize,
                    gOverflowBase, gOverflowMaskTMin, globalTid, stride, alphaTest, alphaHash,
                    scene.triMotion, rayTime, gOverflowCount, scene.motionRes, kVisShadow, shMask);
            }
            if (!occ && scene.extraPrimRes != nullptr) {
                if constexpr (kShadowLink) {
                    occ = OccludedExtraPrimitivesShadowLinkBVH(ray, rayTime, scene.extraPrimRes,
                                                               kVisShadow, scene.passRes, shMask);
                } else {
                    occ = OccludedExtraPrimitivesBVH(ray, rayTime, scene.extraPrimRes, kVisShadow);
                }
            }
            if (!occ && scene.hasAnalyticLights != 0u) {
                occ = OccludedAnalyticLightsBVH(scene, ray);
            }
            FinalizeShadowVisibility<false>(scene, shadowQ, i, film, restirOccluded, occ, ray,
                                            alphaHash, rayTime);
        });
}

template <bool kTwoLevel, bool kProceduralOpacity, bool kShadowLink, int kMinBlocks>
__global__ __launch_bounds__(128, kMinBlocks) void TraceShadowRaysKernel(
    DeviceSceneView scene, ShadowRayQueue::View shadowQ, uint32_t sampleIdx, FilmBuffer::View film,
    unsigned long long* totalRays, uint32_t* rayCursor, uint32_t* gOverflowBase,
    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount, uint8_t* restirOccluded) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    TraceShadowRaysImpl<kTwoLevel, kProceduralOpacity, kShadowLink>(
        scene, shadowQ, sampleIdx, film, totalRays, rayCursor, gOverflowBase, gOverflowMaskTMin,
        gOverflowCount, sStackBase, sStackMask, restirOccluded);
}

template <bool kTwoLevel, bool kShadowLink = false>
__device__ __forceinline__ ShadowCrossingResult StepShadowInterfaceCrossingImpl(
    const DeviceSceneView& scene, const Ray& segRay, RayHit hit, uint32_t alphaHash,
    uint32_t crossing, float rayTime, float heroLambda, const uint8_t* restirOccluded,
    float4& totalTr4, Point3f& curO, float& remT, MediumStack& curStack,
    uint64_t shadowLinkMask = kDefaultLinkMask) {
    if (!hit.hit) {
        hit.t = remT;
    }
    if (scene.extraPrimRes != nullptr) {
        ExtraPrimClosestResult ex{};
        if constexpr (kShadowLink) {
            ex = IntersectExtraPrimitivesClosestShadowLinkBVH(Ray(curO, segRay.d, hit.t), rayTime,
                                                              scene.extraPrimRes, kVisShadow,
                                                              scene.passRes, shadowLinkMask);
        } else {
            (void)shadowLinkMask;
            ex = IntersectExtraPrimitivesClosestBVH(Ray(curO, segRay.d, hit.t), rayTime,
                                                    scene.extraPrimRes, kVisShadow);
        }
        if (ex.primRef != 0xFFFFFFFFu) {
            hit.hit = true;
            hit.t = ex.t;
            hit.triIdx = ex.primRef;
            hit.instIdx = kMediumHitExtraPrimInst;
        }
    }
    if (scene.hasAnalyticLights != 0u &&
        OccludedAnalyticLightsBVH(scene, Ray(curO, segRay.d, hit.t))) {
        return ShadowCrossingResult::kOccluded;
    }
    if (restirOccluded == nullptr) {
        uint32_t segSeed = alphaHash ^ (crossing * 0x9E3779B9u);
        totalTr4 =
            Mul4(totalTr4, EvalShadowSegmentTransmittance4(scene, Ray(curO, segRay.d, hit.t),
                                                           curStack, segSeed, heroLambda, rayTime));
        if (MaxComponent4(totalTr4) < 1e-5f) {
            return ShadowCrossingResult::kOccluded;
        }
    }
    if (!hit.hit) {
        return ShadowCrossingResult::kReachedLight;
    }
    return AdvanceShadowInterfaceCrossing<kTwoLevel>(scene, hit.triIdx, hit.instIdx, hit.u, hit.v,
                                                     segRay.d, hit.t, rayTime, curO, remT,
                                                     curStack);
}

template <bool kTwoLevel, bool kShadowLink, int kMinBlocks>
__global__ __launch_bounds__(128, kMinBlocks) void TraceShadowRaysInterfaceKernel(
    DeviceSceneView scene, ShadowRayQueue::View shadowQ, uint32_t sampleIdx, FilmBuffer::View film,
    unsigned long long* totalRays, uint32_t* rayCursor, uint32_t* gOverflowBase,
    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount, uint8_t* restirOccluded) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];

    ForEachPersistentRay(
        shadowQ.count, shadowQ.capacity, totalRays, rayCursor,
        [&](uint32_t i, uint32_t globalTid, uint32_t stride) {
            Point3f curO(shadowQ.ox[i], shadowQ.oy[i], shadowQ.oz[i]);
            Vec3f dir(shadowQ.dx[i], shadowQ.dy[i], shadowQ.dz[i]);
            float remT = shadowQ.tMax[i];
            float rayTime = (shadowQ.rayTime != nullptr) ? shadowQ.rayTime[i] : 0.0f;
            float heroLambda = (shadowQ.heroLambda != nullptr) ? shadowQ.heroLambda[i] : 0.0f;
            uint32_t alphaHash =
                HashCombine(shadowQ.pixelIdx[i], HashCombine(sampleIdx, 0x9E3779B9u));

            MediumStack curStack =
                LoadMediumStack(shadowQ.medStackIds, shadowQ.medStackMeta, shadowQ.capacity, i);
            float4 totalTr4 = (heroLambda == 0.0f)
                                  ? make_float4(1.0f, 1.0f, 1.0f, 0.0f)
                                  : ((heroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                                         : make_float4(1.0f, 1.0f, 1.0f, 1.0f));
            bool occ = true;
            uint64_t shMask = kDefaultLinkMask;
            if constexpr (kShadowLink) {
                shMask = (shadowQ.shadowLinkMask != nullptr) ? shadowQ.shadowLinkMask[i]
                                                             : kDefaultLinkMask;
            }

            for (uint32_t crossing = 0u; crossing < kMaxInterfacePassThrough; ++crossing) {
                Ray segRay(curO, dir, remT);
                RayHit hit;
                AlphaTestData alphaTest{scene.triShading,   scene.materials,  scene.textures,
                                        scene.textureCount, scene.instExtRes, scene.texExtRes,
                                        scene.procRes,      scene.passRes};
                if constexpr (kTwoLevel) {
                    hit = IntersectTLASShared<false, false, kShadowLink>(
                        scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, segRay,
                        sStackBase, sStackMask, kBlockSize, gOverflowBase, gOverflowMaskTMin,
                        globalTid, stride, alphaTest, alphaHash, sStackTMin, scene.triMotion,
                        scene.motionRes, rayTime, gOverflowCount, 0u, kVisShadow, shMask);
                } else {
                    hit = IntersectCWBVHShared<false, false, kShadowLink>(
                        scene.bvhNodes, scene.triGeom, segRay, sStackBase, sStackMask, kBlockSize,
                        gOverflowBase, gOverflowMaskTMin, globalTid, stride, alphaTest, alphaHash,
                        sStackTMin, scene.triMotion, rayTime, gOverflowCount, 0u, scene.motionRes,
                        kVisShadow, shMask);
                }
                ShadowCrossingResult cr = StepShadowInterfaceCrossingImpl<kTwoLevel, kShadowLink>(
                    scene, segRay, hit, alphaHash, crossing, rayTime, heroLambda, restirOccluded,
                    totalTr4, curO, remT, curStack, shMask);
                if (cr != ShadowCrossingResult::kContinue) {
                    occ = (cr != ShadowCrossingResult::kReachedLight);
                    break;
                }
            }

            FinalizeShadowVisibility<true>(scene, shadowQ, i, film, restirOccluded, occ,
                                           Ray(curO, dir, remT), alphaHash, rayTime, heroLambda,
                                           totalTr4);
        });
}

__global__ __launch_bounds__(128,
                             4) void InitShadowIfcAlphaKernel(ShadowRayQueue::View shadowQ,
                                                              GpuProcShadowIfcState* procShadowIfc,
                                                              unsigned long long* totalRays) {
    uint32_t rawCount = *shadowQ.count;
    uint32_t count = (rawCount < shadowQ.capacity) ? rawCount : shadowQ.capacity;
    if (blockIdx.x == 0u && threadIdx.x == 0u && count > 0u) {
        atomicAdd(totalRays, static_cast<unsigned long long>(count));
    }
    if (count == 0u || procShadowIfc == nullptr) return;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        float heroLambda = (shadowQ.heroLambda != nullptr) ? shadowQ.heroLambda[i] : 0.0f;
        GpuProcShadowIfcState st{};
        st.curOx = shadowQ.ox[i];
        st.curOy = shadowQ.oy[i];
        st.curOz = shadowQ.oz[i];
        st.remT = shadowQ.tMax[i];
        st.totalTr4 = (heroLambda == 0.0f)
                          ? make_float4(1.0f, 1.0f, 1.0f, 0.0f)
                          : ((heroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                                 : make_float4(1.0f, 1.0f, 1.0f, 1.0f));
        st.curStack =
            LoadMediumStack(shadowQ.medStackIds, shadowQ.medStackMeta, shadowQ.capacity, i);
        st.active = 1u;
        procShadowIfc[i] = st;
    }
}

template <bool kTwoLevel>
__global__ __launch_bounds__(128, 2) void TraceShadowIfcAlphaBvhKernel(
    DeviceSceneView scene, ShadowRayQueue::View shadowQ, const GpuProcShadowIfcState* procShadowIfc,
    GpuProcRawHit* procRawHits, uint32_t sampleIdx, uint32_t* gOverflowBase,
    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];

    uint32_t rawCount = *shadowQ.count;
    uint32_t count = (rawCount < shadowQ.capacity) ? rawCount : shadowQ.capacity;
    if (count == 0u || procShadowIfc == nullptr || procRawHits == nullptr) return;
    uint32_t globalTid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = globalTid; i < count; i += stride) {
        const GpuProcShadowIfcState st = procShadowIfc[i];
        if (st.active == 0u) continue;
        Ray segRay(Point3f(st.curOx, st.curOy, st.curOz),
                   Vec3f(shadowQ.dx[i], shadowQ.dy[i], shadowQ.dz[i]), st.remT);
        float rayTime = (shadowQ.rayTime != nullptr) ? shadowQ.rayTime[i] : 0.0f;
        uint32_t alphaHash = HashCombine(shadowQ.pixelIdx[i], HashCombine(sampleIdx, 0x9E3779B9u));
        AlphaTestData alphaTest{scene.triShading,   scene.materials,  scene.textures,
                                scene.textureCount, scene.instExtRes, scene.texExtRes,
                                scene.procRes,      scene.passRes};
        uint64_t shMask =
            (shadowQ.shadowLinkMask != nullptr) ? shadowQ.shadowLinkMask[i] : kDefaultLinkMask;
        RayHit hit;
        if constexpr (kTwoLevel) {
            hit = IntersectTLASShared<false, true, true>(
                scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, segRay, sStackBase,
                sStackMask, kBlockSize, gOverflowBase, gOverflowMaskTMin, globalTid, stride,
                alphaTest, alphaHash, sStackTMin, scene.triMotion, scene.motionRes, rayTime,
                gOverflowCount, 0u, kVisShadow, shMask);
        } else {
            hit = IntersectCWBVHShared<false, true, true>(
                scene.bvhNodes, scene.triGeom, segRay, sStackBase, sStackMask, kBlockSize,
                gOverflowBase, gOverflowMaskTMin, globalTid, stride, alphaTest, alphaHash,
                sStackTMin, scene.triMotion, rayTime, gOverflowCount, 0u, scene.motionRes,
                kVisShadow, shMask);
        }
        GpuProcRawHit out{};
        out.t = hit.hit ? hit.t : kInfinity;
        out.triIdx = hit.hit ? hit.triIdx : 0xFFFFFFFFu;
        out.instIdx = hit.hit ? hit.instIdx : 0xFFFFFFFFu;
        out.u = hit.u;
        out.v = hit.v;
        procRawHits[i] = out;
    }
}

template <bool kTwoLevel>
__global__ __launch_bounds__(128, 3) void AdvanceShadowIfcAlphaKernel(
    DeviceSceneView scene, ShadowRayQueue::View shadowQ, GpuProcShadowIfcState* procShadowIfc,
    const GpuProcRawHit* procRawHits, uint32_t sampleIdx, uint32_t crossing, bool isLastCrossing,
    FilmBuffer::View film, uint8_t* restirOccluded) {
    uint32_t rawCount = *shadowQ.count;
    uint32_t count = (rawCount < shadowQ.capacity) ? rawCount : shadowQ.capacity;
    if (count == 0u || procShadowIfc == nullptr || procRawHits == nullptr) return;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        GpuProcShadowIfcState st = procShadowIfc[i];
        if (st.active == 0u) continue;
        Point3f curO(st.curOx, st.curOy, st.curOz);
        Vec3f dir(shadowQ.dx[i], shadowQ.dy[i], shadowQ.dz[i]);
        float remT = st.remT;
        float rayTime = (shadowQ.rayTime != nullptr) ? shadowQ.rayTime[i] : 0.0f;
        float heroLambda = (shadowQ.heroLambda != nullptr) ? shadowQ.heroLambda[i] : 0.0f;
        uint32_t alphaHash = HashCombine(shadowQ.pixelIdx[i], HashCombine(sampleIdx, 0x9E3779B9u));
        const GpuProcRawHit rh = procRawHits[i];
        RayHit hit{};
        hit.hit = (rh.triIdx != 0xFFFFFFFFu);
        hit.t = rh.t;
        hit.triIdx = rh.triIdx;
        hit.instIdx = rh.instIdx;
        hit.u = rh.u;
        hit.v = rh.v;
        uint64_t shMask =
            (shadowQ.shadowLinkMask != nullptr) ? shadowQ.shadowLinkMask[i] : kDefaultLinkMask;
        ShadowCrossingResult cr = StepShadowInterfaceCrossingImpl<kTwoLevel, true>(
            scene, Ray(curO, dir, remT), hit, alphaHash, crossing, rayTime, heroLambda,
            restirOccluded, st.totalTr4, curO, remT, st.curStack, shMask);
        if (cr != ShadowCrossingResult::kContinue || isLastCrossing) {
            bool occ = (cr != ShadowCrossingResult::kReachedLight);
            FinalizeShadowVisibility<true>(scene, shadowQ, i, film, restirOccluded, occ,
                                           Ray(curO, dir, remT), alphaHash, rayTime, heroLambda,
                                           st.totalTr4);
            st.active = 0u;
        } else {
            st.curOx = curO.x;
            st.curOy = curO.y;
            st.curOz = curO.z;
            st.remT = remT;
        }
        procShadowIfc[i] = st;
    }
}

PBRT_D void ComputeMillerChannelProbs(float4 beta4, float heroLambda, float4* probsOut,
                                      uint32_t* numChOut) {
    if (heroLambda < 0.0f) {
        *probsOut = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
        *numChOut = 1u;
        return;
    }
    if (heroLambda == 0.0f) {
        *numChOut = 3u;
        float w0 = fabsf(beta4.x);
        float w1 = fabsf(beta4.y);
        float w2 = fabsf(beta4.z);
        float sum = w0 + w1 + w2;
        if (sum <= 1e-12f) {
            constexpr float kThird = 1.0f / 3.0f;
            *probsOut = make_float4(kThird, kThird, kThird, 0.0f);
        } else {
            float invSum = 0.95f / sum;
            constexpr float kFloor = 0.05f / 3.0f;
            *probsOut =
                make_float4(w0 * invSum + kFloor, w1 * invSum + kFloor, w2 * invSum + kFloor, 0.0f);
        }
        return;
    }
    *numChOut = 4u;
    float w0 = fabsf(beta4.x);
    float w1 = fabsf(beta4.y);
    float w2 = fabsf(beta4.z);
    float w3 = fabsf(beta4.w);
    float sum = w0 + w1 + w2 + w3;
    if (sum <= 1e-12f) {
        *probsOut = make_float4(0.25f, 0.25f, 0.25f, 0.25f);
    } else {
        float invSum = 0.95f / sum;
        constexpr float kFloor = 0.05f * 0.25f;
        *probsOut = make_float4(w0 * invSum + kFloor, w1 * invSum + kFloor, w2 * invSum + kFloor,
                                w3 * invSum + kFloor);
    }
}

PBRT_D uint32_t SampleMillerChannel(float4 p, uint32_t numCh, float u) {
    if (numCh <= 1u) return 0u;
    if (u < p.x) return 0u;
    if (u < p.x + p.y) return 1u;
    if (numCh == 3u) return 2u;
    if (u < p.x + p.y + p.z) return 2u;
    return 3u;
}

PBRT_D float ChannelAt4(float4 v, uint32_t c) {
    if (c == 0u) return v.x;
    if (c == 1u) return v.y;
    if (c == 2u) return v.z;
    return v.w;
}

PBRT_D float MeanChannels4(float4 v, uint32_t numCh) {
    if (numCh <= 1u) return v.x;
    if (numCh == 3u) return (v.x + v.y + v.z) * (1.0f / 3.0f);
    return 0.25f * (v.x + v.y + v.z + v.w);
}

PBRT_D float4 SafeMediumExp4(float4 sigma4, float dist, float heroLambda) {
    float e0 = SafeMediumExp(fmaxf(0.0f, sigma4.x), dist);
    if (heroLambda < 0.0f) return make_float4(e0, 0.0f, 0.0f, 0.0f);
    float e1 = SafeMediumExp(fmaxf(0.0f, sigma4.y), dist);
    float e2 = SafeMediumExp(fmaxf(0.0f, sigma4.z), dist);
    float e3 = (heroLambda > 0.0f) ? SafeMediumExp(fmaxf(0.0f, sigma4.w), dist) : 0.0f;
    return make_float4(e0, e1, e2, e3);
}

PBRT_D float ComputeHomogeneousPdfTrans(float4 probs, uint32_t numCh, float4 sigmaT4, float4 tr4) {
    float pdf = probs.x * sigmaT4.x * tr4.x;
    if (numCh >= 3u) {
        pdf += probs.y * sigmaT4.y * tr4.y + probs.z * sigmaT4.z * tr4.z;
    }
    if (numCh == 4u) {
        pdf += probs.w * sigmaT4.w * tr4.w;
    }
    return pdf;
}

PBRT_D float ComputeHomogeneousMissProb(float4 probs, uint32_t numCh, float4 tr4) {
    float pm = probs.x * tr4.x;
    if (numCh >= 3u) {
        pm += probs.y * tr4.y + probs.z * tr4.z;
    }
    if (numCh == 4u) {
        pm += probs.w * tr4.w;
    }
    return pm;
}

PBRT_D bool LookupEmissiveVolCellPower(const GpuVolumeResources* vr, uint32_t medIdx,
                                       uint32_t cellIdx, float* outWorldVol, float* outPower) {
    if (vr == nullptr || vr->emissiveCells == nullptr || vr->emissiveCellCount == 0u) {
        return false;
    }
    uint64_t target = (static_cast<uint64_t>(medIdx) << 32u) | static_cast<uint64_t>(cellIdx);
    uint32_t lo = 0u;
    uint32_t hi = vr->emissiveCellCount;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1u);
        const GpuEmissiveVolCell c = vr->emissiveCells[mid];
        uint64_t key =
            (static_cast<uint64_t>(c.mediumIdx) << 32u) | static_cast<uint64_t>(c.cellIdx);
        if (key == target) {
            *outWorldVol = c.worldVolume;
            *outPower = c.power;
            return true;
        }
        if (key < target) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return false;
}

struct MediaTrackResult {
    float4 beta4;
    float4 emission4;
    float scatterT;
    float scatterG;
    uint32_t scatterMedIdx;
    float segT0;
    float segT1;
    float pdfTrans;
    bool scattered;
};

struct HetTrackResult {
    float4 weight4;
    float4 emit4;
    float eventT;
    float eventG;
    bool scattered;
    bool absorbed;
};

__device__ __noinline__ float4 EvalOtherHomAbsorbAndBeerLambert4(
    const DeviceSceneView& scene, const Ray& ray, int32_t stackMedId, uint32_t topDielId,
    uint32_t skipMedIdx, float tEnd, float heroLambda, const GpuMediumTransform* transforms) {
    float4 tr4 = UnitSpectrum4(heroLambda);
    if (tEnd <= 1e-6f) return tr4;
    if (topDielId != kAirMediumEntry) {
        tr4 = Mul4(tr4, EvalBeerLambertSpectral4(scene, topDielId, tEnd, heroLambda));
    }
    if (scene.mediumCount > 1u) {
        for (uint32_t hm = 0u; hm < scene.mediumCount; ++hm) {
            if (hm == skipMedIdx) continue;
            const GpuMedium& hmed = scene.media[hm];
            if (static_cast<MediumType>(hmed.type) != MediumType::kHomogeneous) continue;
            bool hStack = (static_cast<int32_t>(hm) == stackMedId);
            if (hmed.isMeshBounded != 0u && !hStack) continue;
            float ht0 = 0.0f;
            float ht1 = 0.0f;
            if (!IntersectActiveMediumInterval(ray.o, ray.d, tEnd, hmed, hStack, &ht0, &ht1,
                                               transforms)) {
                continue;
            }
            float hLen = ht1 - ht0;
            if (hLen <= 1e-6f) continue;
            float4 hsA4, hsS4, hsT4;
            EvalMediumSpectralParams4(scene, hmed, heroLambda, &hsA4, &hsS4, &hsT4);
            if (MaxComponent4(hsA4) > 1e-7f) {
                tr4 = Mul4(tr4, SafeMediumExp4(hsA4, hLen, heroLambda));
            }
        }
    }
    return tr4;
}

__device__ __noinline__ void
TrackSingleHetMedium(const DeviceSceneView& scene, const Ray& ray, uint32_t m, int32_t stackMedId,
                     uint32_t topDielId, float t0, float t1, uint32_t seed, float heroLambda,
                     float rayTime, float prevPdf, float probVolNee, float4 chanProbs,
                     uint32_t numCh, bool allowRealEvent, HetTrackResult* out) {
    float4 one4 = (heroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                      : ((heroLambda > 0.0f) ? make_float4(1.0f, 1.0f, 1.0f, 1.0f)
                                                             : make_float4(1.0f, 1.0f, 1.0f, 0.0f));
    float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    out->weight4 = one4;
    out->emit4 = zero4;
    out->eventT = t1;
    out->eventG = 0.0f;
    out->scattered = false;
    out->absorbed = false;

    const GpuVolumeResources* vr = scene.volumeRes;
    const GpuMedium& med = scene.media[m];
    const GpuMediumTransform* transforms =
        (vr != nullptr && vr->transformCount > 0u) ? vr->transforms : nullptr;

    float4 baseSigmaA4, baseSigmaS4, baseSigmaT4;
    EvalMediumSpectralParams4(scene, med, heroLambda, &baseSigmaA4, &baseSigmaS4, &baseSigmaT4);
    uint32_t rng = HashCombine(seed, m * 0x9E3779B9u + 1u) ^ 0x6C8E9CF5u;

    const GpuSparseVolumeDesc desc = vr->sparseVolumes[med.volumeIdx];
    float maxAlb = (desc.albedoTableOffset >= 0) ? fmaxf(1.0f, desc.albedoValScale) : 1.0f;
    float4 baseMaj4 =
        Scale4(Add4(baseSigmaA4, Scale4(baseSigmaS4, maxAlb)), med.densityScale * 1.02f);
    float maxBaseMaj = fmaxf(MaxComponent4(baseMaj4), med.majorantSigmaT);
    float floorMaj = 0.05f * maxBaseMaj;
    baseMaj4.x = fmaxf(baseMaj4.x, floorMaj);
    if (numCh >= 3u) {
        baseMaj4.y = fmaxf(baseMaj4.y, floorMaj);
        baseMaj4.z = fmaxf(baseMaj4.z, floorMaj);
    } else {
        baseMaj4.y = 0.0f;
        baseMaj4.z = 0.0f;
    }
    baseMaj4.w = (numCh == 4u) ? fmaxf(baseMaj4.w, floorMaj) : 0.0f;

    uint32_t driveCh = SampleMillerChannel(chanProbs, numCh, MediumRand01(rng));
    float4 rU = Scale4(chanProbs, static_cast<float>(numCh));
    float4 curW = one4;
    float4 candEmit4 = zero4;
    float t = t0;
    uint32_t steps = 0u;
    bool hitRealEvent = false;

    while (t < t1 - 1e-5f && steps < 16384u) {
        ++steps;
        float2 hdda = LookupMacroCellHDDA(ray.o, ray.d, t, t1, med, vr);
        float majNorm = hdda.x;
        float tCellEnd = hdda.y;
        if (majNorm <= 1e-6f || maxBaseMaj <= 1e-6f) {
            t = tCellEnd;
            continue;
        }
        float4 mu4 = Scale4(baseMaj4, majNorm);
        float muC = fmaxf(1e-6f, ChannelAt4(mu4, driveCh));
        float dt = -logf(fmaxf(1e-7f, 1.0f - MediumRand01(rng))) / muC;
        if (t + dt >= tCellEnd) {
            float segDt = tCellEnd - t;
            float4 tMaj4 = SafeMediumExp4(mu4, segDt, heroLambda);
            curW = Mul4(curW, tMaj4);
            rU = Mul4(rU, tMaj4);
            float avgRu = MeanChannels4(rU, numCh);
            if (avgRu <= 1e-30f) {
                out->weight4 = zero4;
                out->emit4 = candEmit4;
                out->eventT = tCellEnd;
                out->absorbed = allowRealEvent;
                return;
            }
            float invRu = 1.0f / avgRu;
            curW = Scale4(curW, invRu);
            rU = Scale4(rU, invRu);
            t = tCellEnd;
            continue;
        }

        t += dt;
        float4 tMaj4 = SafeMediumExp4(mu4, dt, heroLambda);
        Point3f pSample = ray.o + t * ray.d;
        float4 s = SampleSparseDensityAlbedo(vr, med, pSample, rayTime);
        float2 tg = SampleSparseTempAndG(vr, med, pSample, rayTime);

        float4 sigmaA4 = Scale4(baseSigmaA4, s.w);
        float4 sigmaS4 = Scale4(baseSigmaS4, s.w);
        if (s.x != 1.0f || s.y != 1.0f || s.z != 1.0f) {
            float4 alb4 = EvalRgbOrSpd4(scene, Vec3f(s.x, s.y, s.z), -1, heroLambda);
            sigmaS4 = Mul4(sigmaS4, alb4);
        }
        float4 sigmaT4 = Add4(sigmaA4, sigmaS4);
        mu4.x = fmaxf(mu4.x, sigmaT4.x);
        if (numCh >= 3u) {
            mu4.y = fmaxf(mu4.y, sigmaT4.y);
            mu4.z = fmaxf(mu4.z, sigmaT4.z);
        }
        if (numCh == 4u) {
            mu4.w = fmaxf(mu4.w, sigmaT4.w);
        }

        // Continuous tentative-collision volumetric emission:
        //   sigma_a(x) * Planck(T(x)) * blackbodyIntensity + med.emission * rho(x)
        float4 leVol4 = zero4;
        if (tg.x > 0.0f && med.blackbodyIntensity > 0.0f && s.w > 0.0f) {
            float tempK = tg.x * med.blackbodyTempScale;
            if (tempK >= 600.0f) {
                float4 bb4 = EvalBlackbody4(tempK, heroLambda);
                leVol4 = Add4(leVol4, Scale4(Mul4(sigmaA4, bb4), med.blackbodyIntensity));
            }
        }
        if (Luminance(med.emission) > 0.0f && s.w > 0.0f) {
            float4 medEm4 = EvalRgbOrSpd4(scene, med.emission, -1, heroLambda);
            leVol4 = Add4(leVol4, Scale4(medEm4, s.w));
        }
        if (MaxComponent4(leVol4) > 0.0f) {
            if (topDielId != kAirMediumEntry || scene.mediumCount > 1u) {
                leVol4 = Mul4(leVol4,
                              EvalOtherHomAbsorbAndBeerLambert4(scene, ray, stackMedId, topDielId,
                                                                m, t, heroLambda, transforms));
            }
            float4 rEmit4 = Mul4(Mul4(rU, tMaj4), mu4);
            float emitDenom = MeanChannels4(rEmit4, numCh);
            if (emitDenom > 1e-20f) {
                float volEmitMis = 1.0f;
                if (probVolNee > 1e-6f && prevPdf > 0.0f && vr->emissiveTotalPower > 0.0f) {
                    Vec3f uvw = WorldToVolumeUVW(pSample, med, transforms);
                    constexpr float kDimF = static_cast<float>(kMajorantGridDim);
                    uint32_t cx =
                        static_cast<uint32_t>(Clamp(floorf(uvw.x * kDimF), 0.0f, kDimF - 1.0f));
                    uint32_t cy =
                        static_cast<uint32_t>(Clamp(floorf(uvw.y * kDimF), 0.0f, kDimF - 1.0f));
                    uint32_t cz =
                        static_cast<uint32_t>(Clamp(floorf(uvw.z * kDimF), 0.0f, kDimF - 1.0f));
                    uint32_t cIdx = (cz * kMajorantGridDim + cy) * kMajorantGridDim + cx;
                    float cellVol = 0.0f;
                    float cellPow = 0.0f;
                    if (LookupEmissiveVolCellPower(vr, m, cIdx, &cellVol, &cellPow) &&
                        cellVol > 1e-12f && cellPow > 0.0f) {
                        float pVol = probVolNee * (cellPow / vr->emissiveTotalPower) / cellVol;
                        float pNeeDir = pVol * t * t * cbrtf(cellVol);
                        volEmitMis = PowerHeuristic(1, prevPdf, 1, pNeeDir);
                    }
                }
                candEmit4 = Add4(candEmit4,
                                 Scale4(Mul4(Mul4(curW, tMaj4), leVol4), volEmitMis / emitDenom));
            }
        }

        float sAc = ChannelAt4(sigmaA4, driveCh);
        float sSc = ChannelAt4(sigmaS4, driveCh);
        float muCNow = fmaxf(1e-6f, ChannelAt4(mu4, driveCh));
        float pS = Clamp(sSc / muCNow, 0.0f, 1.0f);
        float pA = Clamp(sAc / muCNow, 0.0f, 1.0f - pS);
        float uEvent = MediumRand01(rng);

        if (allowRealEvent) {
            if (uEvent < pS) {
                curW = Mul4(Mul4(curW, tMaj4), sigmaS4);
                rU = Mul4(Mul4(rU, tMaj4), sigmaS4);
                float denom = MeanChannels4(rU, numCh);
                out->weight4 = (denom > 1e-20f) ? Scale4(curW, 1.0f / denom) : zero4;
                out->emit4 = candEmit4;
                out->eventT = t;
                out->eventG = tg.y;
                out->scattered = true;
                out->absorbed = false;
                hitRealEvent = true;
                break;
            }
            if (uEvent < pS + pA) {
                out->weight4 = zero4;
                out->emit4 = candEmit4;
                out->eventT = t;
                out->scattered = false;
                out->absorbed = true;
                hitRealEvent = true;
                break;
            }
        }

        // Null collision
        float4 sigmaN4 = make_float4(fmaxf(0.0f, mu4.x - sigmaT4.x),
                                     (numCh >= 3u) ? fmaxf(0.0f, mu4.y - sigmaT4.y) : 0.0f,
                                     (numCh >= 3u) ? fmaxf(0.0f, mu4.z - sigmaT4.z) : 0.0f,
                                     (numCh == 4u) ? fmaxf(0.0f, mu4.w - sigmaT4.w) : 0.0f);
        curW = Mul4(Mul4(curW, tMaj4), sigmaN4);
        rU = Mul4(Mul4(rU, tMaj4), sigmaN4);
        float denom = MeanChannels4(rU, numCh);
        if (denom <= 1e-30f) {
            out->weight4 = zero4;
            out->emit4 = candEmit4;
            out->eventT = t;
            out->absorbed = allowRealEvent;
            return;
        }
        float invDenom = 1.0f / denom;
        curW = Scale4(curW, invDenom);
        rU = Scale4(rU, invDenom);

        // Unbiased Russian Roulette on very long low-throughput null walks
        if (steps > 64u && MaxComponent4(curW) < 0.05f) {
            float q = Clamp(MaxComponent4(curW), 0.05f, 0.95f);
            float uRr = MediumRand01(rng);
            if (allowRealEvent && uRr >= q) {
                out->weight4 = zero4;
                out->emit4 = candEmit4;
                out->eventT = t;
                out->scattered = false;
                out->absorbed = true;
                hitRealEvent = true;
                break;
            }
            curW = Scale4(curW, 1.0f / q);
        }
    }

    if (!hitRealEvent) {
        float denom = MeanChannels4(rU, numCh);
        out->weight4 = (denom > 1e-20f) ? Scale4(curW, 1.0f / denom) : zero4;
        out->emit4 = candEmit4;
    }
}

__device__ __noinline__ void TrackRayThroughMedia(const DeviceSceneView& scene, const Ray& ray,
                                                  int32_t stackMedId, uint32_t topDielId,
                                                  uint32_t seed, float heroLambda, float rayTime,
                                                  float prevPdf, bool applyEmissiveVolMis,
                                                  float4 origBeta4, MediaTrackResult* outRes) {
    float4 one4 = (heroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                      : ((heroLambda > 0.0f) ? make_float4(1.0f, 1.0f, 1.0f, 1.0f)
                                                             : make_float4(1.0f, 1.0f, 1.0f, 0.0f));
    float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float4 chanProbs{};
    uint32_t numCh = 3u;
    ComputeMillerChannelProbs(origBeta4, heroLambda, &chanProbs, &numCh);

    bool scattered = false;
    bool absorbed = false;
    float bestT = ray.tMax;
    uint32_t bestMed = 0xFFFFFFFFu;
    float bestG = 0.0f;
    float bestSegT0 = 0.0f;
    float bestSegT1 = ray.tMax;
    float bestPdfTrans = 0.0f;
    float4 bestWeight4 = one4;
    float4 bestEmit4 = zero4;
    float4 accumHetExitW4 = one4;
    float4 accumOtherEmit4 = zero4;

    const GpuVolumeResources* vr = scene.volumeRes;
    const GpuMediumTransform* transforms =
        (vr != nullptr && vr->transformCount > 0u) ? vr->transforms : nullptr;
    float probVolNee = applyEmissiveVolMis ? ComputeEmissiveVolProb(scene) : 0.0f;

    // Pass 1: find earliest interaction (bestT, bestMed) across all overlapping media.
    // Never fold earlier exiting media into accumHetExitW4 / accumOtherEmit4 when mediumCount > 1,
    // because a later medium may shorten bestT.
    for (uint32_t m = 0u; m < scene.mediumCount; ++m) {
        const GpuMedium& med = scene.media[m];
        bool isStackMed = (static_cast<int32_t>(m) == stackMedId);
        if (med.isMeshBounded != 0u && !isStackMed) continue;
        float fullT0 = 0.0f;
        float fullT1 = 0.0f;
        if (!IntersectActiveMediumInterval(ray.o, ray.d, ray.tMax, med, isStackMed, &fullT0,
                                           &fullT1, transforms)) {
            continue;
        }
        if (fullT0 >= bestT - 1e-5f) continue;
        float t0 = fullT0;
        float t1 = fminf(fullT1, bestT);
        if (t1 <= t0 + 1e-5f) continue;

        if (static_cast<MediumType>(med.type) == MediumType::kHomogeneous) {
            float4 baseSigmaA4, baseSigmaS4, baseSigmaT4;
            EvalMediumSpectralParams4(scene, med, heroLambda, &baseSigmaA4, &baseSigmaS4,
                                      &baseSigmaT4);
            if (MaxComponent4(baseSigmaS4) <= 1e-7f) {
                continue;
            }
            uint32_t rng = HashCombine(seed, m * 0x9E3779B9u + 1u) ^ 0x6C8E9CF5u;
            uint32_t driveCh = SampleMillerChannel(chanProbs, numCh, MediumRand01(rng));
            float ss = ChannelAt4(baseSigmaS4, driveCh);
            float dist =
                (ss > 1e-7f) ? (-logf(fmaxf(1e-7f, 1.0f - MediumRand01(rng))) / ss) : kInfinity;
            float tSample = t0 + dist;
            if (tSample < t1 && tSample < bestT) {
                float4 trS4 = SafeMediumExp4(baseSigmaS4, dist, heroLambda);
                float4 trT4 = SafeMediumExp4(baseSigmaT4, dist, heroLambda);
                float pdf = ComputeHomogeneousPdfTrans(chanProbs, numCh, baseSigmaS4, trS4);
                if (pdf > 1e-12f) {
                    bestT = tSample;
                    bestMed = m;
                    scattered = true;
                    absorbed = false;
                    bestG = med.g;
                    bestSegT0 = fullT0;
                    bestSegT1 = fullT1;
                    bestPdfTrans = pdf;
                    bestWeight4 = Scale4(Mul4(trT4, baseSigmaS4), 1.0f / pdf);
                    bestEmit4 = zero4;
                }
            }
        } else if (vr != nullptr && med.volumeIdx >= 0 &&
                   static_cast<uint32_t>(med.volumeIdx) < vr->sparseVolumeCount) {
            HetTrackResult hr{};
            TrackSingleHetMedium(scene, ray, m, stackMedId, topDielId, t0, t1, seed, heroLambda,
                                 rayTime, prevPdf, probVolNee, chanProbs, numCh, true, &hr);
            if (hr.scattered) {
                bestT = hr.eventT;
                bestMed = m;
                scattered = true;
                absorbed = false;
                bestG = hr.eventG;
                bestSegT0 = fullT0;
                bestSegT1 = fullT1;
                bestPdfTrans = 0.0f;
                bestWeight4 = hr.weight4;
                bestEmit4 = hr.emit4;
            } else if (hr.absorbed) {
                bestT = hr.eventT;
                bestMed = m;
                scattered = false;
                absorbed = true;
                bestWeight4 = zero4;
                bestEmit4 = hr.emit4;
            } else if (scene.mediumCount == 1u) {
                accumHetExitW4 = hr.weight4;
                accumOtherEmit4 = hr.emit4;
            }
        }
    }

    // Pass 2: with bestT finalized, integrate every overlapping medium strictly on [0, bestT].
    float4 homCorr4 = one4;
    float4 homEmit4 = zero4;
    float4 dielSigma4 = zero4;
    if (topDielId != kAirMediumEntry && scene.materials != nullptr) {
        const Vec3f dSig = scene.materials[topDielId].attenuationSigma;
        if (dSig.x > 0.0f || dSig.y > 0.0f || dSig.z > 0.0f) {
            dielSigma4 = EvalRgbOrSpd4(scene, dSig, -1, heroLambda);
        }
    }

    for (uint32_t m = 0u; m < scene.mediumCount; ++m) {
        const GpuMedium& med = scene.media[m];
        bool isStackMed = (static_cast<int32_t>(m) == stackMedId);
        if (med.isMeshBounded != 0u && !isStackMed) continue;

        float fullT0 = 0.0f;
        float fullT1 = 0.0f;
        if (!IntersectActiveMediumInterval(ray.o, ray.d, ray.tMax, med, isStackMed, &fullT0,
                                           &fullT1, transforms)) {
            continue;
        }
        if (fullT0 >= bestT - 1e-5f) continue;
        float segEnd = fminf(fullT1, bestT);
        float segLen = segEnd - fullT0;
        if (segLen <= 1e-5f) continue;

        if (static_cast<MediumType>(med.type) == MediumType::kHomogeneous) {
            float4 sA4, sS4, sigmaT4;
            EvalMediumSpectralParams4(scene, med, heroLambda, &sA4, &sS4, &sigmaT4);

            // Analytical homogeneous emission strictly on [fullT0, segEnd], including enclosing
            // dielectric Beer-Lambert absorption and any upstream homogeneous absorbers.
            if (Luminance(med.emission) > 0.0f) {
                float4 preTr4 = EvalOtherHomAbsorbAndBeerLambert4(
                    scene, ray, stackMedId, topDielId, m, fullT0, heroLambda, transforms);
                float4 effSigmaT4 = Add4(sigmaT4, dielSigma4);
                float4 trSeg = SafeMediumExp4(effSigmaT4, segLen, heroLambda);
                float4 medEm4 = Mul4(EvalRgbOrSpd4(scene, med.emission, -1, heroLambda), preTr4);
                auto emitComp = [&](float em, float st, float tr) -> float {
                    if (st > 1e-6f) return em * (1.0f - tr) / st;
                    return isfinite(segLen) ? (em * segLen) : 0.0f;
                };
                homEmit4.x += emitComp(medEm4.x, effSigmaT4.x, trSeg.x);
                if (numCh >= 3u) {
                    homEmit4.y += emitComp(medEm4.y, effSigmaT4.y, trSeg.y);
                    homEmit4.z += emitComp(medEm4.z, effSigmaT4.z, trSeg.z);
                }
                if (numCh == 4u) {
                    homEmit4.w += emitComp(medEm4.w, effSigmaT4.w, trSeg.w);
                }
            }

            if (m == bestMed) continue;
            float4 trM = SafeMediumExp4(sigmaT4, segLen, heroLambda);
            if (MaxComponent4(sS4) <= 1e-7f) {
                homCorr4 = Mul4(homCorr4, trM);
            } else {
                float4 trS = SafeMediumExp4(sS4, segLen, heroLambda);
                float pMiss = ComputeHomogeneousMissProb(chanProbs, numCh, trS);
                if (pMiss > 1e-12f) {
                    homCorr4 = Mul4(homCorr4, Scale4(trM, 1.0f / pMiss));
                } else {
                    homCorr4 = zero4;
                }
            }
        } else if (m != bestMed && scene.mediumCount > 1u && vr != nullptr && med.volumeIdx >= 0 &&
                   static_cast<uint32_t>(med.volumeIdx) < vr->sparseVolumeCount) {
            HetTrackResult hr{};
            TrackSingleHetMedium(scene, ray, m, stackMedId, topDielId, fullT0, segEnd, seed,
                                 heroLambda, rayTime, prevPdf, probVolNee, chanProbs, numCh, false,
                                 &hr);
            accumHetExitW4 = Mul4(accumHetExitW4, hr.weight4);
            accumOtherEmit4 = Add4(accumOtherEmit4, hr.emit4);
        }
    }

    float4 totalEmit4 = Add4(homEmit4, Add4(accumOtherEmit4, bestEmit4));
    outRes->emission4 = Mul4(origBeta4, totalEmit4);
    outRes->scatterT = bestT;
    outRes->scatterG = bestG;
    outRes->scatterMedIdx = bestMed;
    outRes->segT0 = bestSegT0;
    outRes->segT1 = bestSegT1;
    outRes->pdfTrans = bestPdfTrans;

    if (absorbed) {
        outRes->beta4 = zero4;
        outRes->scattered = false;
        return;
    }

    float4 combinedW = Mul4(homCorr4, accumHetExitW4);
    if (scattered) {
        combinedW = Mul4(combinedW, bestWeight4);
    }
    outRes->beta4 = Mul4(origBeta4, combinedW);
    outRes->scattered = scattered;
}

// ---------------------------------------------------------------------------
// Power-weighted LightBVH sampling + Equiangular NEE pass (Homogeneous media)
// ---------------------------------------------------------------------------
PBRT_D_NOINLINE void
EvalEquiangularMediaNEE(const DeviceSceneView& scene, const Ray& ray, int32_t stackMedId,
                        float4 origBeta4, uint4 meta, uint4 cfg, float4 scalars,
                        const MediumStackRef& medRef, ShadowRayQueue::View shadowQ,
                        const GpuPassFilmView* passFilm = nullptr, uint32_t curPathState = 0u) {
    uint32_t depth = meta.x;
    uint32_t sampleIdx = meta.y;
    uint32_t pix = meta.z;
    uint32_t seed = meta.w;
    uint32_t surfDepth = cfg.x;
    uint32_t volDepth = cfg.y;
    uint32_t activeWidth = cfg.z;
    uint32_t samplerCfg = cfg.w;
    float hitT = scalars.x;
    float indirectClamp = scalars.y;
    float rayTime = scalars.z;
    float heroLambda = scalars.w;
    if (scene.lightNodeCount == 0u || scene.lightNodes == nullptr || scene.probLightBvh <= 0.0f) {
        return;
    }
    float totalBvhPower = scene.lightNodes[0].phi;
    if (totalBvhPower <= 1e-12f) return;

    const GpuVolumeResources* vr = scene.volumeRes;
    const GpuMediumTransform* transforms =
        (vr != nullptr && vr->transformCount > 0u) ? vr->transforms : nullptr;

    float4 chanProbs{};
    uint32_t numCh = 3u;
    ComputeMillerChannelProbs(origBeta4, heroLambda, &chanProbs, &numCh);
    uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);
    QmcEquiangularDims eqQmc = QmcEquiangular(depth);
    Vec3f wo = -ray.d;
    bool isPrimaryScatter = (surfDepth == 0u && volDepth == 0u);
    uint32_t shadowFlags =
        kShadowFlagVolume |
        (isPrimaryScatter ? (kShadowFlagDirect | kShadowFlagPrimaryVolScatter) : 0u);

    for (uint32_t m = 0u; m < scene.mediumCount; ++m) {
        const GpuMedium& med = scene.media[m];
        if (static_cast<MediumType>(med.type) != MediumType::kHomogeneous) continue;
        bool isStackMed = (static_cast<int32_t>(m) == stackMedId);
        if (med.isMeshBounded != 0u && !isStackMed) continue;

        float t0 = 0.0f;
        float t1 = 0.0f;
        if (!IntersectActiveMediumInterval(ray.o, ray.d, hitT, med, isStackMed, &t0, &t1,
                                           transforms)) {
            continue;
        }
        float4 sA4, sS4, sigmaT4;
        EvalMediumSpectralParams4(scene, med, heroLambda, &sA4, &sS4, &sigmaT4);
        if (MaxComponent4(sS4) <= 1e-7f) continue;

        uint32_t mSeed = HashCombine(seed, m * 0x517CC1B7u + 0x2C1B3C6Du);
        float uPick = SampleQmc1D(sampleKey, eqQmc.LightPick(), mSeed, samplerCfg);
        Vec2f uPos = SampleQmc2D(sampleKey, eqQmc.LightPos(), mSeed, samplerCfg);
        float uEq =
            SampleQmc1D(sampleKey, eqQmc.Distance(), HashCombine(mSeed, 0x94D049BBu), samplerCfg);

        // Traverse LightBVH by pure node power so eqPmf == leaf.power / root.power
        uint32_t nodeIdx = 0u;
        float u = Clamp(uPick, 0.0f, 0.999999f);
        while (scene.lightNodes[nodeIdx].isLeaf == 0u) {
            uint32_t leftIdx = nodeIdx + 1u;
            uint32_t rightIdx = scene.lightNodes[nodeIdx].leftOrLight;
            float wL = fmaxf(0.0f, scene.lightNodes[leftIdx].phi);
            float wR = fmaxf(0.0f, scene.lightNodes[rightIdx].phi);
            float sum = wL + wR;
            float pL = (sum > 0.0f) ? (wL / sum) : 0.5f;
            if (pL >= 1.0f || (pL > 0.0f && u < pL)) {
                u = Clamp(u / fmaxf(pL, 1e-6f), 0.0f, 0.999999f);
                nodeIdx = leftIdx;
            } else {
                float pR = 1.0f - pL;
                u = Clamp((u - pL) / fmaxf(pR, 1e-6f), 0.0f, 0.999999f);
                nodeIdx = rightIdx;
            }
        }

        const LightBVHNode leaf = scene.lightNodes[nodeIdx];
        float eqPmf = leaf.phi / totalBvhPower;
        if (eqPmf <= 1e-12f) continue;

        Point3f lightPos(0.0f);
        bool isPunctual = (leaf.isLeaf == 2u);
        bool isDelta = false;
        uint32_t lIdx = leaf.leftOrLight;
        Vec2f triBary(0.0f);
        float triTexPdf = 1.0f;

        if (isPunctual) {
            if (scene.punctualLights == nullptr || lIdx >= scene.punctualLightCount) continue;
            if (!IsPunctualLightVisible(scene.passRes, lIdx, kVisVolume)) continue;
            const GpuPunctualLight pl = scene.punctualLights[lIdx];
            auto pt = static_cast<PunctualLightType>(pl.type);
            if (pt != PunctualLightType::kPoint && pt != PunctualLightType::kSpot) {
                continue; // Analytic solid-angle lights handled by free-flight NEE (misFf = 1)
            }
            lightPos = pl.position;
            isDelta = true;
        } else {
            if (scene.lights == nullptr || lIdx >= scene.lightCount) continue;
            if (!IsAreaLightVisible(scene.passRes, lIdx, kVisVolume)) continue;
            const GpuAreaLight light = scene.lights[lIdx];
            Vec2f uTri = uPos;
            if (light.distId >= 0 && scene.lightAliasEntries != nullptr &&
                scene.lightAliasDescs != nullptr &&
                static_cast<uint32_t>(light.distId) < scene.lightAliasDescCount) {
                uTri = SampleAliasTable2D(scene.lightAliasEntries,
                                          scene.lightAliasDescs[light.distId], uPos, &triTexPdf);
            }
            triBary = SampleUniformTriangle(uTri);
            float b0 = triBary.x;
            float b1 = triBary.y;
            float b2 = 1.0f - b0 - b1;
            lightPos = b0 * light.v0 + b1 * light.v1 + b2 * light.v2;
            isDelta = false;
        }

        float tEq = 0.0f;
        float pdfEq = 0.0f;
        if (!SampleEquiangular(ray.o, ray.d, t0, t1, lightPos, uEq, &tEq, &pdfEq)) {
            continue;
        }
        Point3f pEq = ray.o + tEq * ray.d;

        Vec3f wi(0.0f);
        Vec3f rad(0.0f);
        Vec3f texCol(1.0f);
        bool hasTexCol = false;
        int32_t spdId = -1;
        float tShadowMax = 0.0f;
        float surfSolidPdf = 1.0f;
        float bvhPmf = 1.0f;

        if (isPunctual) {
            const GpuPunctualLight pl = scene.punctualLights[lIdx];
            PunctualSampleResult ps =
                SamplePunctualLightDist(pl, pEq, 0.0f, Normal3f(0.0f, 1.0f, 0.0f), uPos,
                                        scene.textures, scene.textureCount);
            if (!ps.valid) continue;
            wi = ps.wi;
            rad = ps.radiance;
            if (ps.profileScale.x != 1.0f || ps.profileScale.y != 1.0f ||
                ps.profileScale.z != 1.0f) {
                texCol = ps.profileScale;
                hasTexCol = true;
            }
            spdId = pl.spdId;
            tShadowMax = ps.tMax;
            surfSolidPdf = 1.0f;
            bvhPmf =
                LightBVHPmfPunctual(scene.lightNodes, scene.punctualLights, scene.lightNodeCount,
                                    pEq, Normal3f(0.0f, 1.0f, 0.0f), false, lIdx);
        } else {
            const GpuAreaLight light = scene.lights[lIdx];
            Vec3f seg = lightPos - pEq;
            float seg2 = LengthSquared(seg);
            if (seg2 <= 1e-8f) continue;
            float segLen = sqrtf(seg2);
            wi = seg / segLen;
            float dotL = Dot(light.normal, -wi);
            float cosL = light.IsDoubleSided() ? fabsf(dotL) : dotL;
            if (cosL <= 0.0f) continue;
            rad = light.radiance;
            spdId = light.spdId;
            if (light.emissiveTexId >= 0 &&
                static_cast<uint32_t>(light.emissiveTexId) < scene.textureCount) {
                float b0 = triBary.x;
                float b1 = triBary.y;
                float b2 = 1.0f - b0 - b1;
                Vec2f triUv = b0 * light.uv0 + b1 * light.uv1 + b2 * light.uv2;
                float4 emTex = SampleTexDev(scene, light.emissiveTexId, triUv.x, triUv.y);
                texCol = Vec3f(emTex.x, emTex.y, emTex.z);
                hasTexCol = true;
                rad *= texCol;
            }
            if (Luminance(rad) <= 0.0f && spdId < 0) continue;
            float areaPdf = triTexPdf / fmaxf(light.area, 1e-10f);
            surfSolidPdf = areaPdf * seg2 / cosL;
            if (surfSolidPdf <= 1e-10f) continue;
            tShadowMax = segLen * 0.999f;
            bvhPmf = LightBVHPmf(scene.lightNodes, scene.lights, scene.lightNodeCount, pEq,
                                 Normal3f(0.0f, 1.0f, 0.0f), false, lIdx);
        }

        PhaseParams phaseP = BuildPhaseParams(med, med.g);
        float phaseVal = EvalPhase(phaseP, wo, wi);
        if (phaseVal <= 0.0f) continue;

        float4 trM4 = SafeMediumExp4(sigmaT4, tEq - t0, heroLambda);
        float4 trS4 = SafeMediumExp4(sS4, tEq - t0, heroLambda);
        float pFf = ComputeHomogeneousPdfTrans(chanProbs, numCh, sS4, trS4);

        float pEqJoint = pdfEq * eqPmf;
        float pFfJoint = pFf * (scene.probLightBvh * bvhPmf);
        float misEq = PowerHeuristic(1, pEqJoint, 1, pFfJoint);
        float misLightPhase =
            isDelta ? 1.0f
                    : PowerHeuristic(1, scene.probLightBvh * bvhPmf * surfSolidPdf, 1, phaseVal);
        float denom = pEqJoint * surfSolidPdf;
        if (denom <= 1e-12f) continue;

        float4 scatterBeta4 = Mul4(origBeta4, Mul4(trM4, sS4));
        if (scene.mediumCount > 1u) {
            for (uint32_t om = 0u; om < scene.mediumCount; ++om) {
                if (om == m) continue;
                const GpuMedium omed = scene.media[om];
                bool oStack = (static_cast<int32_t>(om) == stackMedId);
                if (omed.isMeshBounded != 0u && !oStack) continue;
                scatterBeta4 =
                    Mul4(scatterBeta4, EvaluateSingleMediumTransmittance4(
                                           scene, om, Ray(ray.o, ray.d, tEq),
                                           mSeed ^ (om * 0x9E3779B9u), heroLambda, rayTime));
            }
        }
        scatterBeta4 = ApplyDielectricBeerLambert4(scene, medRef, tEq, heroLambda, scatterBeta4);

        float scalarW = (phaseVal * misEq * misLightPhase) / denom;
        bool isIndirect = (surfDepth > 0u || volDepth > 0u);
        bool useSpd = (heroLambda != 0.0f && spdId >= 0 && scene.spectralCurves != nullptr &&
                       static_cast<uint32_t>(spdId) < scene.spectralCurveCount);
        uint32_t eqPackedLight =
            PackShadowLinkLight(isPunctual ? kShadowLightKindPunctual : kShadowLightKindArea, lIdx);
        PushScalarNeeShadow(scene, shadowQ, Ray(pEq, wi, tShadowMax),
                            (useSpd && hasTexCol) ? texCol : rad, 0.0f, spdId, useSpd && hasTexCol,
                            scatterBeta4, scalarW, isIndirect, indirectClamp, pix | shadowFlags,
                            rayTime, heroLambda, medRef, eqPackedLight, passFilm, curPathState,
                            kLpeVolume);
    }
}

struct VolumeNeeSample {
    UnifiedNeeSample base;
    Point3f lightPoint{0.0f};
    float bvhPmf = 0.0f;
    float eqPmf = 0.0f;
    bool eqEligible = false;
};

PBRT_D_NOINLINE void SampleVolumeLightBvhNEE(const DeviceSceneView& scene, const Point3f& p,
                                             float uBvh, const Vec2f& uLightPos, bool spectralMode,
                                             VolumeNeeSample* outPtr) {
    VolumeNeeSample out{};
    LightSampleResult ls = SampleLightBVH(
        scene.lightNodes, scene.lights, scene.punctualLights, scene.lightAliasEntries,
        scene.lightAliasDescs, scene.textures, scene.textureCount, scene.lightNodeCount, p, 0.0f,
        Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f), false, uBvh, uLightPos);
    PackLightBvhNeeSample(scene, ls, spectralMode, &out.base, kVisVolume);
    if (out.base.valid) {
        bool eqOk = false;
        float leafPower = 0.0f;
        if (ls.isPunctual) {
            if (scene.punctualLights != nullptr && ls.lightIdx < scene.punctualLightCount) {
                const GpuPunctualLight pl = scene.punctualLights[ls.lightIdx];
                auto pt = static_cast<PunctualLightType>(pl.type);
                if (pt == PunctualLightType::kPoint || pt == PunctualLightType::kSpot) {
                    eqOk = true;
                    leafPower = (pl.leafNodeIdx < scene.lightNodeCount)
                                    ? scene.lightNodes[pl.leafNodeIdx].phi
                                    : 0.0f;
                }
            }
        } else {
            eqOk = true;
            if (scene.lights != nullptr && ls.lightIdx < scene.lightCount) {
                uint32_t lnIdx = scene.lights[ls.lightIdx].leafNodeIdx;
                leafPower = (lnIdx < scene.lightNodeCount) ? scene.lightNodes[lnIdx].phi : 0.0f;
            }
        }
        out.lightPoint = ls.lightPoint;
        out.bvhPmf = ls.pmf;
        float rootPower = scene.lightNodes[0].phi;
        out.eqPmf = (eqOk && rootPower > 1e-12f) ? (leafPower / rootPower) : 0.0f;
        out.eqEligible = (eqOk && out.eqPmf > 1e-12f);
    }
    *outPtr = out;
}

PBRT_D_NOINLINE void SampleVolumeLightNonBvhNEE(const DeviceSceneView& scene, const Point3f& p,
                                                float uLightPick, const Vec2f& uLightPos,
                                                bool spectralMode, float rayTime, float heroLambda,
                                                UnifiedNeeSample* outPtr) {
    SampleNonBvhLightNEECore(scene, p, 0.0f, Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f),
                             false, uLightPick, uLightPos, spectralMode, rayTime, heroLambda,
                             outPtr, kVisVolume);
}

PBRT_D_NOINLINE void ShadeVolumeScatterNeeStep(
    const DeviceSceneView& scene, const VolumeScatterQueue::View& vq, uint32_t i, float4 beta4,
    float heroLambda, uint32_t pix, uint32_t depthState, uint32_t sampleKey, QmcBounceDims qmc,
    uint32_t seed, uint32_t samplerCfg, float indirectClamp, bool enableEquiangular,
    const ShadowRayQueue::View& shadowQ, const GpuPassFilmView* passFilm = nullptr) {
    Vec2f uLightPos = SampleQmc2D(sampleKey, qmc.LightPos(), seed, samplerCfg);
    float uLightPick = SampleQmc1D(sampleKey, qmc.LightPick(), seed, samplerCfg);
    Point3f pScatter(vq.px[i], vq.py[i], vq.pz[i]);
    float rayTime = vq.rayTime[i];

    bool hasBvh =
        (scene.lightNodeCount > 0u && scene.lightNodes != nullptr && scene.probLightBvh > 0.0f);
    float bvhStart = scene.probEnv + scene.probSunDisk;
    VolumeNeeSample vnee{};
    if (hasBvh && uLightPick >= bvhStart && uLightPick < (bvhStart + scene.probLightBvh)) {
        float uBvh =
            Clamp((uLightPick - bvhStart) / fmaxf(scene.probLightBvh, 1e-6f), 0.0f, 0.999999f);
        SampleVolumeLightBvhNEE(scene, pScatter, uBvh, uLightPos, heroLambda != 0.0f, &vnee);
    } else {
        SampleVolumeLightNonBvhNEE(scene, pScatter, uLightPick, uLightPos, heroLambda != 0.0f,
                                   rayTime, heroLambda, &vnee.base);
    }
    if (!vnee.base.valid) return;

    uint32_t medIdx = vq.mediumIdx[i];
    float gLocal = vq.gLocal[i];
    PhaseParams phaseP{};
    if (scene.media != nullptr && medIdx < scene.mediumCount) {
        phaseP = BuildPhaseParams(scene.media[medIdx], gLocal);
    } else {
        phaseP.g = gLocal;
    }
    Vec3f wo(vq.wox[i], vq.woy[i], vq.woz[i]);
    float phaseVal = EvalPhase(phaseP, wo, vnee.base.wi);
    if (phaseVal <= 0.0f) return;

    float misWeight = vnee.base.isDelta ? 1.0f : PowerHeuristic(1, vnee.base.pdf, 1, phaseVal);
    float pdfTrans = vq.pdfTrans[i];
    if (enableEquiangular && vnee.eqEligible && pdfTrans > 0.0f) {
        Point3f segO(vq.segOx[i], vq.segOy[i], vq.segOz[i]);
        float pdfEq =
            PdfEquiangular(segO, -wo, vq.segT0[i], vq.segT1[i], vnee.lightPoint, vq.scatterT[i]);
        if (pdfEq > 0.0f) {
            float pFfJoint = pdfTrans * (scene.probLightBvh * vnee.bvhPmf);
            float pEqJoint = pdfEq * vnee.eqPmf;
            misWeight *= PowerHeuristic(1, pFfJoint, 1, pEqJoint);
        }
    }

    float scalarW = phaseVal * misWeight / vnee.base.pdf;
    bool isPrimaryScatter =
        (UnpackSurfaceDepth(depthState) == 0u && UnpackVolDepth(depthState) == 0u);
    bool isIndirect = !isPrimaryScatter;
    uint32_t shadowFlags =
        kShadowFlagVolume |
        (isPrimaryScatter ? (kShadowFlagDirect | kShadowFlagPrimaryVolScatter) : 0u);
    MediumStackRef medRef{vq.medStackIds, vq.medStackMeta, vq.capacity, i};
    uint32_t curPathState = (vq.pathState != nullptr) ? vq.pathState[i] : 0u;
    PushScalarNeeShadow(scene, shadowQ, Ray(vnee.base.shadowOrig, vnee.base.wi, vnee.base.tMax),
                        vnee.base.radiance, vnee.base.radianceW, vnee.base.spdId,
                        vnee.base.hasTexScale, beta4, scalarW, isIndirect, indirectClamp,
                        pix | shadowFlags, rayTime, heroLambda, medRef, vnee.base.packedShadowLight,
                        passFilm, curPathState, kLpeVolume);
}

PBRT_D_NOINLINE void ShadeVolumeScatterBounceStep(
    const DeviceSceneView& scene, const VolumeScatterQueue::View& vq, uint32_t i, float4 beta4,
    float heroLambda, uint32_t pix, uint32_t depthState, uint32_t sampleKey, QmcBounceDims qmc,
    uint32_t seed, uint32_t samplerCfg, int rrStartDepth, const RayQueue::View& nextRays,
    const GpuPassFilmView* passFilm = nullptr) {
    uint32_t volDepth = UnpackVolDepth(depthState);
    Vec2f uPhase = SampleQmc2D(sampleKey, qmc.Bsdf(), HashCombine(seed, 0x94D049BBu), samplerCfg);
    uint32_t medIdx = vq.mediumIdx[i];
    float gLocal = vq.gLocal[i];
    PhaseParams phaseP{};
    if (scene.media != nullptr && medIdx < scene.mediumCount) {
        phaseP = BuildPhaseParams(scene.media[medIdx], gLocal);
    } else {
        phaseP.g = gLocal;
    }
    Vec3f wo(vq.wox[i], vq.woy[i], vq.woz[i]);
    Vec3f wi(0.0f);
    float phasePdf = 0.0f;
    SamplePhase(phaseP, wo, uPhase, &wi, &phasePdf);
    if (phasePdf <= 1e-6f || !IsFinite(wi)) return;

    float4 newBeta4 = beta4;
    if (static_cast<int>(volDepth) + 1 >= rrStartDepth) {
        float qRR = Clamp(MaxComponent4(newBeta4), 0.05f, 0.95f);
        float uRR =
            SampleQmc1D(sampleKey, qmc.Choice(), HashCombine(seed, 0xBF58476Du), samplerCfg);
        if (uRR > qRR) return;
        newBeta4 = Scale4(newBeta4, 1.0f / qRR);
    }
    Point3f pScatter(vq.px[i], vq.py[i], vq.pz[i]);
    float coneSpread = vq.coneSpread[i];
    float nextConeWidth = vq.coneWidth[i] + vq.scatterT[i] * coneSpread;
    MediumStackRef medRef{vq.medStackIds, vq.medStackMeta, vq.capacity, i};
    uint32_t curPathState = (vq.pathState != nullptr) ? vq.pathState[i] : 0u;
    uint32_t nextPathState = SetPathNonSpecular(curPathState);
    if (passFilm != nullptr && (passFilm->passAovFlags & kPassAovLpe) != 0u &&
        passFilm->lpeDfa != nullptr) {
        nextPathState = WithLpeState(
            nextPathState, StepLpeDfa(passFilm->lpeDfa, UnpackLpeState(curPathState), kLpeVolume));
    }
    uint32_t dstIdx = PushNextRay(
        nextRays, Ray(pScatter, wi, kInfinity), BetaVec3(newBeta4), Normal3f(0.0f, 1.0f, 0.0f),
        phasePdf, pix, kPixelFlagMediumScatter, medRef,
        PackRayDepthState(UnpackSurfaceDepth(depthState), UnpackPassThroughCount(depthState),
                          volDepth + 1u, kVisVolume),
        nextConeWidth, coneSpread, vq.rayTime[i], heroLambda, newBeta4.w, nextPathState);
    if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
        StoreConeRayDiffDev(nextRays.rayDiff, dstIdx, pScatter, wi, nextConeWidth, coneSpread);
    }
}

__global__ __launch_bounds__(128, 4) void ShadeVolumeScatterKernel(
    DeviceSceneView scene, VolumeScatterQueue::View vq, uint32_t depth, uint32_t sampleIdx,
    int volumeMaxDepth, int rrStartDepth, float indirectClamp, bool enableEquiangular,
    RayQueue::View nextRays, ShadowRayQueue::View shadowQ, FilmBuffer::View film) {
    uint32_t rawCount = *vq.count;
    uint32_t count = (rawCount < vq.capacity) ? rawCount : vq.capacity;
    if (count == 0u) return;

    uint32_t activeWidth = film.activeWidth;
    uint32_t samplerCfg = film.samplerCfg;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        float heroLambda = (vq.heroLambda != nullptr) ? vq.heroLambda[i] : 0.0f;
        float4 beta4 = make_float4(vq.betaR[i], vq.betaG[i], vq.betaB[i],
                                   (vq.betaW != nullptr) ? vq.betaW[i] : 0.0f);
        MediumStackRef medRef{vq.medStackIds, vq.medStackMeta, vq.capacity, i};

        beta4 = ApplyDielectricBeerLambert4(scene, medRef, vq.scatterT[i], heroLambda, beta4);
        if (MaxComponent4(beta4) <= 1e-6f || !IsFinite4(beta4)) continue;

        uint32_t pix = UnpackRayPixel(vq.pixelIdx[i]);
        uint32_t depthState = vq.rayDepthState[i];
        uint32_t seed = HashCombine(pix, HashCombine(sampleIdx * 0x9E3779B9u + depth, 0x85EBCA6Bu));
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);
        QmcBounceDims qmc = QmcBounce(depth);

        // 1. Volume NEE with Phase MIS + Free-Flight vs Equiangular MIS
        if (SceneHasAnyLight(scene)) {
            ShadeVolumeScatterNeeStep(scene, vq, i, beta4, heroLambda, pix, depthState, sampleKey,
                                      qmc, seed, samplerCfg, indirectClamp, enableEquiangular,
                                      shadowQ, film.passFilm);
        }

        // 2. Phase function bounce controlled by dedicated volumeMaxDepth (independent of maxDepth)
        if (static_cast<int>(UnpackVolDepth(depthState)) + 1 < volumeMaxDepth) {
            ShadeVolumeScatterBounceStep(scene, vq, i, beta4, heroLambda, pix, depthState,
                                         sampleKey, qmc, seed, samplerCfg, rrStartDepth, nextRays,
                                         film.passFilm);
        }
    }
}

template <bool kTwoLevel>
__global__ __launch_bounds__(128, 2) void SampleMediumKernel(
    DeviceSceneView scene, MediumRayQueue::View mediumQ, uint32_t depth, uint32_t sampleIdx,
    float indirectClamp, bool enableEquiangular, MissQueue::View missQ,
    HitAreaLightQueue::View lightQ, MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    VolumeScatterQueue::View volScatterQ, ShadowRayQueue::View shadowQ, FilmBuffer::View film) {
    uint32_t rawCount = *mediumQ.count;
    uint32_t count = (rawCount < mediumQ.capacity) ? rawCount : mediumQ.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        Ray ray(Point3f(mediumQ.ox[i], mediumQ.oy[i], mediumQ.oz[i]),
                Vec3f(mediumQ.dx[i], mediumQ.dy[i], mediumQ.dz[i]), kInfinity);
        uint32_t packedPix = mediumQ.pixelIdx[i];
        uint32_t pix = UnpackRayPixel(packedPix);
        uint32_t rayFlags = UnpackRayFlags(packedPix);
        int32_t stackMedId = LoadTopMediumId(mediumQ.medStackIds, mediumQ.medStackMeta, i,
                                             scene.materials, scene.materialExt);
        float rayTime = (mediumQ.rayTime != nullptr) ? mediumQ.rayTime[i] : 0.0f;
        float heroLambda = (mediumQ.heroLambda != nullptr) ? mediumQ.heroLambda[i] : 0.0f;
        float4 origBeta4 = make_float4(mediumQ.betaR[i], mediumQ.betaG[i], mediumQ.betaB[i],
                                       (mediumQ.betaW != nullptr) ? mediumQ.betaW[i] : 0.0f);
        float hitT = mediumQ.hitT[i];
        float prevPdf = mediumQ.prevPdf[i];
        uint32_t depthState = (mediumQ.rayDepthState != nullptr) ? mediumQ.rayDepthState[i]
                                                                 : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);
        uint32_t volDepth = UnpackVolDepth(depthState);
        uint32_t pathState = (mediumQ.pathState != nullptr) ? mediumQ.pathState[i] : 0u;
        uint32_t seed = HashCombine(pix, HashCombine(sampleIdx * 0x9E3779B9u + depth, 0x85EBCA6Bu));
        MediumStackRef medRef{mediumQ.medStackIds, mediumQ.medStackMeta, mediumQ.capacity, i};

        // Equiangular NEE runs on every ray segment overlapping a homogeneous medium (before
        // scatter/exit branching) for exact unbiased Power-Heuristic MIS with Free-Flight NEE.
        if (enableEquiangular && scene.lightNodeCount > 0u) {
            EvalEquiangularMediaNEE(
                scene, ray, stackMedId, origBeta4, make_uint4(depth, sampleIdx, pix, seed),
                make_uint4(surfDepth, volDepth, film.activeWidth, film.samplerCfg),
                make_float4(hitT, indirectClamp, rayTime, heroLambda), medRef, shadowQ,
                film.passFilm, pathState);
        }

        bool isBounce =
            (surfDepth > 0u) || (volDepth > 0u) || ((rayFlags & kPixelFlagMediumScatter) != 0u);
        bool applyEmissiveVolMis = isBounce && ((rayFlags & kPixelFlagSpecular) == 0u) &&
                                   ((rayFlags & kPixelFlagRestirHandled) == 0u);

        MediaTrackResult tr{};
        uint32_t topDielId = LoadTopDielectricMatIdRef(medRef, scene.materials);
        TrackRayThroughMedia(scene, Ray(ray.o, ray.d, hitT), stackMedId, topDielId, seed,
                             heroLambda, rayTime, prevPdf, applyEmissiveVolMis, origBeta4, &tr);

        if (MeanActive4(tr.emission4, heroLambda) > 0.0f) {
            float4 em4 = isBounce ? ClampRadiance4(tr.emission4, indirectClamp) : tr.emission4;
            Vec3f em = (heroLambda != 0.0f) ? SpectralToLinearRGB4(em4, heroLambda) : BetaVec3(em4);
            AddFilmRadiance(film, pix, em, !isBounce);
            if (film.passFilm != nullptr &&
                (film.passFilm->passAovFlags & (kPassAovLightGroups | kPassAovLpe)) != 0u) {
                float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
                DepositPassRadianceFromPathDev(film.passFilm, fw, pix, em,
                                               UnpackLpeState(pathState), kLpeLightArea, 0u);
            }
            AddFilmVolumeRadiance(film, pix, em, false);
        }

        if (tr.scattered) {
            Point3f pScatter = ray.o + tr.scatterT * ray.d;
            PushVolumeScatterItem(volScatterQ, pScatter, -ray.d, BetaVec3(tr.beta4), tr.beta4.w,
                                  packedPix, depthState, tr.scatterMedIdx, tr.scatterG, rayTime,
                                  heroLambda, mediumQ.coneWidth[i], mediumQ.coneSpread[i], ray.o,
                                  tr.segT0, tr.segT1, tr.scatterT, tr.pdfTrans, medRef, pathState);
            continue;
        }

        if (MaxComponent4(tr.beta4) <= 1e-6f || !IsFinite4(tr.beta4)) continue;
        uint32_t prevNOct = mediumQ.prevNOct[i];
        float coneWidth = mediumQ.coneWidth[i];
        float coneSpread = mediumQ.coneSpread[i];
        uint32_t triIdx = mediumQ.triIdx[i];
        uint32_t instIdx = mediumQ.instIdx[i];
        uint32_t prevObjId =
            (mediumQ.prevObjectId != nullptr) ? mediumQ.prevObjectId[i] : kNoLightLinkObjId;
        if (triIdx == 0xFFFFFFFFu) {
            PushMissItem(missQ, ray.d, BetaVec3(tr.beta4), prevPdf, rayFlags, pix, surfDepth,
                         heroLambda, tr.beta4.w, ray.o, prevNOct, volDepth,
                         GetRayVisMask(depthState), pathState, prevObjId);
        } else if (instIdx == kMediumHitAnalyticInst) {
            AnalyticLightHit ah{};
            ah.punctualIdx = triIdx;
            ah.t = hitT;
            ah.normal = Normal3f(mediumQ.errX[i], mediumQ.errY[i], mediumQ.errZ[i]);
            ah.uv = Vec2f(mediumQ.b1[i], mediumQ.b2[i]);
            ah.hit = true;
            ProcessAnalyticLightHit(scene, ray, prevNOct, prevPdf, rayFlags, BetaVec3(tr.beta4),
                                    pix, depthState, ah, medRef, lightQ, film, heroLambda,
                                    tr.beta4.w, pathState, prevObjId);
        } else {
            Vec3f pErr(mediumQ.errX[i], mediumQ.errY[i], mediumQ.errZ[i]);
            ProcessClosestHitSurface<kTwoLevel>(
                scene, ray, prevNOct, prevPdf, rayFlags, BetaVec3(tr.beta4), pix, depthState,
                triIdx, instIdx, hitT, mediumQ.b1[i], mediumQ.b2[i], pErr, medRef, coneWidth,
                coneSpread, lightQ, matteQ, glossyQ, glassMirrorQ, specialMatQ, film, rayTime,
                heroLambda, tr.beta4.w, mediumQ.rayDiff, i, pathState, prevObjId);
        }
    }
}

void ConfigureTraceKernels() {
    const void* kTraceKernels[] = {
        reinterpret_cast<const void*>(&TraceClosestHitKernel<false, false, 3>),
        reinterpret_cast<const void*>(&TraceClosestHitKernel<true, false, 3>),
        reinterpret_cast<const void*>(&TraceSssRaysKernel<false, false, 3>),
        reinterpret_cast<const void*>(&TraceSssRaysKernel<true, false, 3>),
        reinterpret_cast<const void*>(&TraceShadowRaysKernel<false, false, false, 4>),
        reinterpret_cast<const void*>(&TraceShadowRaysKernel<true, false, false, 4>),
        reinterpret_cast<const void*>(&TraceShadowRaysKernel<false, false, true, 3>),
        reinterpret_cast<const void*>(&TraceShadowRaysKernel<true, false, true, 3>),
        reinterpret_cast<const void*>(&TraceShadowRaysInterfaceKernel<false, false, 3>),
        reinterpret_cast<const void*>(&TraceShadowRaysInterfaceKernel<true, false, 3>),
        reinterpret_cast<const void*>(&TraceShadowRaysInterfaceKernel<false, true, 2>),
        reinterpret_cast<const void*>(&TraceShadowRaysInterfaceKernel<true, true, 2>),
        reinterpret_cast<const void*>(&TraceClosestHitKernel<false, true, 2>),
        reinterpret_cast<const void*>(&TraceClosestHitKernel<true, true, 2>),
        reinterpret_cast<const void*>(&TraceClosestHitAlphaBvhKernel<false>),
        reinterpret_cast<const void*>(&TraceClosestHitAlphaBvhKernel<true>),
        reinterpret_cast<const void*>(&TraceSssRaysKernel<false, true, 2>),
        reinterpret_cast<const void*>(&TraceSssRaysKernel<true, true, 2>),
        reinterpret_cast<const void*>(&TraceShadowRaysKernel<false, true, true, 2>),
        reinterpret_cast<const void*>(&TraceShadowRaysKernel<true, true, true, 2>),
        reinterpret_cast<const void*>(&TraceShadowIfcAlphaBvhKernel<false>),
        reinterpret_cast<const void*>(&TraceShadowIfcAlphaBvhKernel<true>),
    };
    for (const void* fn : kTraceKernels) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
    }
}

uint32_t CWBVHSharedStackDepth() {
    return static_cast<uint32_t>(kCWBVHSharedStackDepth);
}

uint32_t CWBVHOverflowDepth() {
    return static_cast<uint32_t>(kCWBVHOverflowDepth);
}

void LaunchResetBounceQueues(const BounceQueueCounters& counters, cudaStream_t stream) {
    ResetBounceQueuesKernel<<<1, 1, 0, stream>>>(counters);
    CUDA_CHECK_LAST();
}

void LaunchResetSssStep(uint32_t* sssWalkCount, uint32_t* nextSssRayCount, uint32_t* sssRayCursor,
                        cudaStream_t stream) {
    ResetSssStepKernel<<<1, 1, 0, stream>>>(sssWalkCount, nextSssRayCount, sssRayCursor);
    CUDA_CHECK_LAST();
}

void LaunchGenerateCameraRays(const GpuCamera& cam, RenderTile tile, uint32_t sampleIdx,
                              PixelFilterType pixelFilter, float filterRadius, float filterSigma,
                              float filterB, float filterC, const GpuVolumeResources* volumeRes,
                              const GpuCameraResources* camRes, RayQueue::View outRays,
                              FilmBuffer::View film, bool adaptiveActive, bool compactCameraRays,
                              bool enableSpectral, cudaStream_t stream) {
    dim3 block2D(16, 8);
    dim3 grid2D((tile.w + block2D.x - 1u) / block2D.x, (tile.h + block2D.y - 1u) / block2D.y);
    GenerateCameraRaysKernel<<<grid2D, block2D, 0, stream>>>(
        cam, tile, sampleIdx, pixelFilter, filterRadius, filterSigma, filterB, filterC, volumeRes,
        camRes, outRays, film, adaptiveActive, compactCameraRays, enableSpectral);
    CUDA_CHECK_LAST();
    if (outRays.rayDiff != nullptr) {
        uint32_t tilePixels = tile.w * tile.h;
        uint32_t diffGrid = (tilePixels + kBlockSize - 1u) / kBlockSize;
        if (diffGrid > 0u) {
            GenerateCameraRayDiffsKernel<<<diffGrid, kBlockSize, 0, stream>>>(
                cam, sampleIdx, pixelFilter, filterRadius, filterSigma, filterB, filterC, camRes,
                outRays, film.samplerCfg);
            CUDA_CHECK_LAST();
        }
    }
}

void LaunchSortRays(uint32_t sortGrid, RayQueue::View rays, Point3f bMin, Vec3f invDiag,
                    uint32_t* rayBuckets, uint32_t* bucketCounts, uint32_t* bucketOffsets,
                    uint32_t* sortedRayIdx, cudaStream_t stream) {
    CountRayBucketsKernel<<<sortGrid, 256, 0, stream>>>(rays, bMin, invDiag, rayBuckets,
                                                        bucketCounts);
    CUDA_CHECK_LAST();
    PrefixSumBucketsKernel<<<1, kRaySortBuckets, 0, stream>>>(bucketCounts, bucketOffsets);
    CUDA_CHECK_LAST();
    ScatterSortedRayIndicesKernel<<<sortGrid, 256, 0, stream>>>(rays, rayBuckets, bucketOffsets,
                                                                sortedRayIdx);
    CUDA_CHECK_LAST();
}

void LaunchTraceClosestHit(bool twoLevel, uint32_t grid, DeviceSceneView scene, RayQueue::View rays,
                           const uint32_t* sortedRayIdx, uint32_t depth, uint32_t sampleIdx,
                           MissQueue::View missQ, HitAreaLightQueue::View lightQ,
                           MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
                           MaterialEvalQueue::View glassMirrorQ,
                           MaterialEvalQueue::View specialMatQ, MediumRayQueue::View mediumQ,
                           FilmBuffer::View film, unsigned long long* totalRays,
                           uint32_t* rayCursor, uint32_t* gOverflowBase,
                           uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount,
                           cudaStream_t stream, bool useProcPref, bool useProcOpacity,
                           GpuProcRawHit* procRawHits) {
    DispatchBool(twoLevel, [&](auto twoLevelTag) {
        constexpr bool kTwoLevel = decltype(twoLevelTag)::value;
        if (useProcOpacity && procRawHits != nullptr) {
            TraceClosestHitAlphaBvhKernel<kTwoLevel><<<grid, kBlockSize, 0, stream>>>(
                scene, rays, sortedRayIdx, depth, sampleIdx, procRawHits, totalRays, rayCursor,
                gOverflowBase, gOverflowMaskTMin, gOverflowCount);
            CUDA_CHECK_LAST();
            ResolveClosestHitAlphaKernel<kTwoLevel><<<grid, kBlockSize, 0, stream>>>(
                scene, rays, sortedRayIdx, depth, procRawHits, missQ, lightQ, matteQ, glossyQ,
                glassMirrorQ, specialMatQ, mediumQ, film);
            CUDA_CHECK_LAST();
        } else if (useProcPref) {
            TraceClosestHitKernel<kTwoLevel, true, 2><<<grid, kBlockSize, 0, stream>>>(
                scene, rays, sortedRayIdx, depth, sampleIdx, missQ, lightQ, matteQ, glossyQ,
                glassMirrorQ, specialMatQ, mediumQ, film, totalRays, rayCursor, gOverflowBase,
                gOverflowMaskTMin, gOverflowCount);
            CUDA_CHECK_LAST();
        } else {
            TraceClosestHitKernel<kTwoLevel, false, 3><<<grid, kBlockSize, 0, stream>>>(
                scene, rays, sortedRayIdx, depth, sampleIdx, missQ, lightQ, matteQ, glossyQ,
                glassMirrorQ, specialMatQ, mediumQ, film, totalRays, rayCursor, gOverflowBase,
                gOverflowMaskTMin, gOverflowCount);
            CUDA_CHECK_LAST();
        }
    });
}

void LaunchTraceSssRays(bool twoLevel, uint32_t grid, DeviceSceneView scene,
                        SssRayQueue::View sssRays, uint32_t sampleIdx,
                        SubsurfaceWalkQueue::View sssWalkQ, unsigned long long* totalRays,
                        uint32_t* rayCursor, uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
                        uint32_t* gOverflowCount, cudaStream_t stream, bool useProcOpacity) {
    DispatchBool(twoLevel, [&](auto twoLevelTag) {
        constexpr bool kTwoLevel = decltype(twoLevelTag)::value;
        if (useProcOpacity) {
            TraceSssRaysKernel<kTwoLevel, true, 2><<<grid, kBlockSize, 0, stream>>>(
                scene, sssRays, sampleIdx, sssWalkQ, totalRays, rayCursor, gOverflowBase,
                gOverflowMaskTMin, gOverflowCount);
            CUDA_CHECK_LAST();
        } else {
            TraceSssRaysKernel<kTwoLevel, false, 3><<<grid, kBlockSize, 0, stream>>>(
                scene, sssRays, sampleIdx, sssWalkQ, totalRays, rayCursor, gOverflowBase,
                gOverflowMaskTMin, gOverflowCount);
            CUDA_CHECK_LAST();
        }
    });
}

void LaunchHandleMissRays(uint32_t grid, DeviceSceneView scene, MissQueue::View missQ,
                          uint32_t depth, float indirectClamp, FilmBuffer::View film,
                          cudaStream_t stream, bool suppressPrimaryEnv) {
    HandleMissRaysKernel<<<grid, kBlockSize, 0, stream>>>(scene, missQ, depth, indirectClamp, film,
                                                          suppressPrimaryEnv);
    CUDA_CHECK_LAST();
}

void LaunchHandleAreaLightHits(uint32_t grid, DeviceSceneView scene, HitAreaLightQueue::View lightQ,
                               uint32_t depth, float indirectClamp, FilmBuffer::View film,
                               cudaStream_t stream) {
    HandleAreaLightHitsKernel<<<grid, kBlockSize, 0, stream>>>(scene, lightQ, depth, indirectClamp,
                                                               film);
    CUDA_CHECK_LAST();
}

void LaunchTraceShadowRays(bool twoLevel, bool useInterfaceShadow, uint32_t grid,
                           DeviceSceneView scene, ShadowRayQueue::View shadowQ, uint32_t sampleIdx,
                           FilmBuffer::View film, unsigned long long* totalRays,
                           uint32_t* rayCursor, uint32_t* gOverflowBase,
                           uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount,
                           uint8_t* restirOccluded, cudaStream_t stream, bool useProcOpacity,
                           GpuProcRawHit* procRawHits, GpuProcShadowIfcState* procShadowIfc) {
    DispatchBool(twoLevel, [&](auto twoLevelTag) {
        constexpr bool kTwoLevel = decltype(twoLevelTag)::value;
        if (useProcOpacity) {
            if (useInterfaceShadow && procRawHits != nullptr && procShadowIfc != nullptr) {
                InitShadowIfcAlphaKernel<<<grid, kBlockSize, 0, stream>>>(shadowQ, procShadowIfc,
                                                                          totalRays);
                CUDA_CHECK_LAST();
                for (uint32_t crossing = 0u; crossing < kMaxInterfacePassThrough; ++crossing) {
                    bool isLast = (crossing + 1u == kMaxInterfacePassThrough);
                    TraceShadowIfcAlphaBvhKernel<kTwoLevel><<<grid, kBlockSize, 0, stream>>>(
                        scene, shadowQ, procShadowIfc, procRawHits, sampleIdx, gOverflowBase,
                        gOverflowMaskTMin, gOverflowCount);
                    CUDA_CHECK_LAST();
                    AdvanceShadowIfcAlphaKernel<kTwoLevel><<<grid, kBlockSize, 0, stream>>>(
                        scene, shadowQ, procShadowIfc, procRawHits, sampleIdx, crossing, isLast,
                        film, restirOccluded);
                    CUDA_CHECK_LAST();
                }
            } else {
                TraceShadowRaysKernel<kTwoLevel, true, true, 2><<<grid, kBlockSize, 0, stream>>>(
                    scene, shadowQ, sampleIdx, film, totalRays, rayCursor, gOverflowBase,
                    gOverflowMaskTMin, gOverflowCount, restirOccluded);
                CUDA_CHECK_LAST();
            }
        } else if (useInterfaceShadow) {
            if (shadowQ.shadowLinkMask != nullptr) {
                TraceShadowRaysInterfaceKernel<kTwoLevel, true, 2><<<grid, kBlockSize, 0, stream>>>(
                    scene, shadowQ, sampleIdx, film, totalRays, rayCursor, gOverflowBase,
                    gOverflowMaskTMin, gOverflowCount, restirOccluded);
                CUDA_CHECK_LAST();
            } else {
                TraceShadowRaysInterfaceKernel<kTwoLevel, false, 3>
                    <<<grid, kBlockSize, 0, stream>>>(scene, shadowQ, sampleIdx, film, totalRays,
                                                      rayCursor, gOverflowBase, gOverflowMaskTMin,
                                                      gOverflowCount, restirOccluded);
                CUDA_CHECK_LAST();
            }
        } else if (shadowQ.shadowLinkMask != nullptr) {
            TraceShadowRaysKernel<kTwoLevel, false, true, 3><<<grid, kBlockSize, 0, stream>>>(
                scene, shadowQ, sampleIdx, film, totalRays, rayCursor, gOverflowBase,
                gOverflowMaskTMin, gOverflowCount, restirOccluded);
            CUDA_CHECK_LAST();
        } else {
            TraceShadowRaysKernel<kTwoLevel, false, false, 4><<<grid, kBlockSize, 0, stream>>>(
                scene, shadowQ, sampleIdx, film, totalRays, rayCursor, gOverflowBase,
                gOverflowMaskTMin, gOverflowCount, restirOccluded);
            CUDA_CHECK_LAST();
        }
    });
}

void LaunchSampleMedium(bool twoLevel, uint32_t grid, DeviceSceneView scene,
                        MediumRayQueue::View mediumQ, uint32_t depth, uint32_t sampleIdx,
                        float indirectClamp, bool enableEquiangular, MissQueue::View missQ,
                        HitAreaLightQueue::View lightQ, MaterialEvalQueue::View matteQ,
                        MaterialEvalQueue::View glossyQ, MaterialEvalQueue::View glassMirrorQ,
                        MaterialEvalQueue::View specialMatQ, VolumeScatterQueue::View volScatterQ,
                        ShadowRayQueue::View shadowQ, FilmBuffer::View film, cudaStream_t stream) {
    DispatchBool(twoLevel, [&](auto twoLevelTag) {
        constexpr bool kTwoLevel = decltype(twoLevelTag)::value;
        SampleMediumKernel<kTwoLevel><<<grid, kBlockSize, 0, stream>>>(
            scene, mediumQ, depth, sampleIdx, indirectClamp, enableEquiangular, missQ, lightQ,
            matteQ, glossyQ, glassMirrorQ, specialMatQ, volScatterQ, shadowQ, film);
        CUDA_CHECK_LAST();
    });
}

void LaunchShadeVolumeScatter(uint32_t grid, DeviceSceneView scene,
                              VolumeScatterQueue::View volScatterQ, uint32_t depth,
                              uint32_t sampleIdx, int volumeMaxDepth, int rrStartDepth,
                              float indirectClamp, bool enableEquiangular, RayQueue::View nextRays,
                              ShadowRayQueue::View shadowQ, FilmBuffer::View film,
                              cudaStream_t stream) {
    ShadeVolumeScatterKernel<<<grid, kBlockSize, 0, stream>>>(
        scene, volScatterQ, depth, sampleIdx, volumeMaxDepth, rrStartDepth, indirectClamp,
        enableEquiangular, nextRays, shadowQ, film);
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// Headless Single-Pixel Path Probe Kernels (cold <<<1, 1>>>; zero spill)
// ---------------------------------------------------------------------------

template <typename T> PBRT_D void SaveOrRestoreFilmSlot(T* buf, uint32_t pix, T* saved, bool save) {
    if (buf == nullptr) return;
    if (save) {
        *saved = buf[pix];
    } else {
        buf[pix] = *saved;
    }
}

PBRT_D void ZeroFilmSlotIfPresent(float* buf, uint32_t pix) {
    if (buf != nullptr) buf[pix] = 0.0f;
}

__global__ __launch_bounds__(1, 1) void SaveRestoreProbeFilmPixelKernel(
    FilmBuffer::View film, uint32_t pix, GpuProbeSavedFilmPixel* saved, bool save) {
    if (saved == nullptr) return;
    SaveOrRestoreFilmSlot(film.accumR, pix, &saved->accumR, save);
    SaveOrRestoreFilmSlot(film.accumG, pix, &saved->accumG, save);
    SaveOrRestoreFilmSlot(film.accumB, pix, &saved->accumB, save);
    SaveOrRestoreFilmSlot(film.directR, pix, &saved->directR, save);
    SaveOrRestoreFilmSlot(film.directG, pix, &saved->directG, save);
    SaveOrRestoreFilmSlot(film.directB, pix, &saved->directB, save);
    SaveOrRestoreFilmSlot(film.volumeR, pix, &saved->volumeR, save);
    SaveOrRestoreFilmSlot(film.volumeG, pix, &saved->volumeG, save);
    SaveOrRestoreFilmSlot(film.volumeB, pix, &saved->volumeB, save);
    SaveOrRestoreFilmSlot(film.volumeScatterR, pix, &saved->volumeScatterR, save);
    SaveOrRestoreFilmSlot(film.volumeScatterG, pix, &saved->volumeScatterG, save);
    SaveOrRestoreFilmSlot(film.volumeScatterB, pix, &saved->volumeScatterB, save);
    SaveOrRestoreFilmSlot(film.albedoR, pix, &saved->albedoR, save);
    SaveOrRestoreFilmSlot(film.albedoG, pix, &saved->albedoG, save);
    SaveOrRestoreFilmSlot(film.albedoB, pix, &saved->albedoB, save);
    SaveOrRestoreFilmSlot(film.normalX, pix, &saved->normalX, save);
    SaveOrRestoreFilmSlot(film.normalY, pix, &saved->normalY, save);
    SaveOrRestoreFilmSlot(film.normalZ, pix, &saved->normalZ, save);
    SaveOrRestoreFilmSlot(film.posX, pix, &saved->posX, save);
    SaveOrRestoreFilmSlot(film.posY, pix, &saved->posY, save);
    SaveOrRestoreFilmSlot(film.posZ, pix, &saved->posZ, save);
    SaveOrRestoreFilmSlot(film.depthAccum, pix, &saved->depthAccum, save);
    SaveOrRestoreFilmSlot(film.roughAccum, pix, &saved->roughAccum, save);
    SaveOrRestoreFilmSlot(film.metalAccum, pix, &saved->metalAccum, save);
    SaveOrRestoreFilmSlot(film.objectId, pix, &saved->objectId, save);
    SaveOrRestoreFilmSlot(film.motionX, pix, &saved->motionX, save);
    SaveOrRestoreFilmSlot(film.motionY, pix, &saved->motionY, save);
    SaveOrRestoreFilmSlot(film.pixelSamples, pix, &saved->pixelSamples, save);
    SaveOrRestoreFilmSlot(film.hitSamples, pix, &saved->hitSamples, save);
    SaveOrRestoreFilmSlot(film.filterWeightSum, pix, &saved->filterWeightSum, save);
    SaveOrRestoreFilmSlot(film.curFilterWeight, pix, &saved->curFilterWeight, save);
    SaveOrRestoreFilmSlot(film.prevAccumR, pix, &saved->prevAccumR, save);
    SaveOrRestoreFilmSlot(film.prevAccumG, pix, &saved->prevAccumG, save);
    SaveOrRestoreFilmSlot(film.prevAccumB, pix, &saved->prevAccumB, save);

    if (save) {
        ZeroFilmSlotIfPresent(film.accumR, pix);
        ZeroFilmSlotIfPresent(film.accumG, pix);
        ZeroFilmSlotIfPresent(film.accumB, pix);
        ZeroFilmSlotIfPresent(film.directR, pix);
        ZeroFilmSlotIfPresent(film.directG, pix);
        ZeroFilmSlotIfPresent(film.directB, pix);
        ZeroFilmSlotIfPresent(film.volumeR, pix);
        ZeroFilmSlotIfPresent(film.volumeG, pix);
        ZeroFilmSlotIfPresent(film.volumeB, pix);
        ZeroFilmSlotIfPresent(film.volumeScatterR, pix);
        ZeroFilmSlotIfPresent(film.volumeScatterG, pix);
        ZeroFilmSlotIfPresent(film.volumeScatterB, pix);
        ZeroFilmSlotIfPresent(film.prevAccumR, pix);
        ZeroFilmSlotIfPresent(film.prevAccumG, pix);
        ZeroFilmSlotIfPresent(film.prevAccumB, pix);
    }
}

template <bool kTwoLevel, bool kProceduralOpacity>
__global__ __launch_bounds__(1, 1) void ProbeSingleRayHitCWBVHKernel(
    DeviceSceneView scene, RayQueue::View rays, uint32_t depth, uint32_t sampleIdx,
    uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount,
    SppmPhotonHit* outHit) {
    if (outHit == nullptr) return;
    SppmPhotonHit res{};
    res.hitT = kInfinity;
    res.triIdx = 0xFFFFFFFFu;
    res.instIdx = 0xFFFFFFFFu;
    if (rays.count == nullptr || *rays.count == 0u) {
        outHit[0] = res;
        return;
    }

    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth];

    Ray ray(Point3f(rays.ox[0], rays.oy[0], rays.oz[0]), Vec3f(rays.dx[0], rays.dy[0], rays.dz[0]),
            kInfinity);
    uint32_t pix = UnpackRayPixel(rays.pixelIdx[0]);
    float rayTime = (rays.rayTime != nullptr) ? rays.rayTime[0] : 0.0f;
    uint32_t alphaHash = HashCombine(pix, HashCombine(sampleIdx, depth * 0x9E3779B9u + 1u));
    uint32_t rayVisMask = (rays.rayDepthState != nullptr)
                              ? static_cast<uint32_t>(GetRayVisMask(rays.rayDepthState[0]))
                              : static_cast<uint32_t>(kVisAll);

    AlphaTestData alphaTest{
        scene.triShading, scene.materials, scene.textures, scene.textureCount,
        scene.instExtRes, scene.texExtRes, scene.procRes,  kTwoLevel ? nullptr : scene.passRes};
    RayHit hit{};
    if constexpr (kTwoLevel) {
        hit = IntersectTLASShared<false, kProceduralOpacity>(
            scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, ray, sStackBase,
            sStackMask, 1u, gOverflowBase, gOverflowMaskTMin, 0u, 1u, alphaTest, alphaHash,
            sStackTMin, scene.triMotion, scene.motionRes, rayTime, gOverflowCount, 0u, rayVisMask);
    } else {
        hit = IntersectCWBVHShared<false, kProceduralOpacity>(
            scene.bvhNodes, scene.triGeom, ray, sStackBase, sStackMask, 1u, gOverflowBase,
            gOverflowMaskTMin, 0u, 1u, alphaTest, alphaHash, sStackTMin, scene.triMotion, rayTime,
            gOverflowCount, 0u, scene.motionRes, rayVisMask);
    }
    if (!hit.hit) {
        hit.t = kInfinity;
        hit.triIdx = 0xFFFFFFFFu;
        hit.instIdx = 0xFFFFFFFFu;
    }

    if (scene.extraPrimRes != nullptr) {
        ExtraPrimClosestResult ex = IntersectExtraPrimitivesClosestBVH(
            Ray(ray.o, ray.d, hit.t), rayTime, scene.extraPrimRes, rayVisMask);
        if (ex.primRef != 0xFFFFFFFFu) {
            hit.hit = true;
            hit.t = ex.t;
            hit.triIdx = ex.primRef;
            hit.instIdx = kMediumHitExtraPrimInst;
            hit.u = -1.0f;
            hit.v = 0.0f;
        }
    }

    if (scene.hasAnalyticLights != 0u) {
        AnalyticLightHit ah{};
        if (IntersectAnalyticLightsBVH(scene, Ray(ray.o, ray.d, hit.t), &ah,
                                       static_cast<uint8_t>(rayVisMask))) {
            hit.hit = true;
            hit.t = ah.t;
            hit.triIdx = ah.punctualIdx;
            hit.instIdx = kMediumHitAnalyticInst;
            hit.u = ah.uv.x;
            hit.v = ah.uv.y;
        }
    }

    res.hitT = hit.t;
    res.triIdx = hit.triIdx;
    res.instIdx = hit.instIdx;
    res.b1 = hit.u;
    res.b2 = hit.v;
    outHit[0] = res;
}

__global__ __launch_bounds__(1, 1) void CaptureProbePreTraceKernel(RayQueue::View rays,
                                                                   FilmBuffer::View film,
                                                                   uint32_t pix, uint32_t bounce,
                                                                   GpuPixelProbeBounce* outBounce,
                                                                   GpuProbeScratch* scratch) {
    if (outBounce == nullptr || scratch == nullptr) return;
    GpuPixelProbeBounce rec{};
    rec.recBounce = bounce;

    GpuProbeScratch sc{};
    sc.prevAccumR = (film.accumR != nullptr) ? film.accumR[pix] : 0.0f;
    sc.prevAccumG = (film.accumG != nullptr) ? film.accumG[pix] : 0.0f;
    sc.prevAccumB = (film.accumB != nullptr) ? film.accumB[pix] : 0.0f;
    sc.filterWeight = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;

    uint32_t cnt = (rays.count != nullptr) ? *rays.count : 0u;
    if (cnt == 0u) {
        sc.hasRay = 0u;
        rec.stageFlags = kProbeStageInvalidRay;
        rec.recTerminatedReason = static_cast<uint32_t>(ProbeTerminatedReason::kInvalidRay);
        *scratch = sc;
        *outBounce = rec;
        return;
    }

    rec.rayOriginX = rays.ox[0];
    rec.rayOriginY = rays.oy[0];
    rec.rayOriginZ = rays.oz[0];
    rec.rayDirX = rays.dx[0];
    rec.rayDirY = rays.dy[0];
    rec.rayDirZ = rays.dz[0];

    Vec3f beta(rays.betaR[0], rays.betaG[0], rays.betaB[0]);
    float heroLambda = (rays.heroLambda != nullptr) ? rays.heroLambda[0] : 0.0f;
    float betaW = (rays.betaW != nullptr) ? rays.betaW[0] : 0.0f;
    if (heroLambda != 0.0f) {
        beta = SpectralToLinearRGB4(MakeBeta4(beta, betaW), heroLambda);
    }
    rec.throughputR = beta.x;
    rec.throughputG = beta.y;
    rec.throughputB = beta.z;

    uint32_t depthState =
        (rays.rayDepthState != nullptr) ? rays.rayDepthState[0] : PackRayDepthState(bounce, 0u);
    sc.surfDepth = UnpackSurfaceDepth(depthState);
    sc.volDepth = UnpackVolDepth(depthState);
    sc.hasRay = 1u;

    *scratch = sc;
    *outBounce = rec;
}

PBRT_D void ResolveProbeRawHitIds(bool twoLevel, const DeviceSceneView& scene,
                                  const SppmPhotonHit* rawHit, int32_t* outPrimId,
                                  int32_t* outInstId) {
    *outPrimId = -1;
    *outInstId = -1;
    if (rawHit == nullptr || rawHit->triIdx == 0xFFFFFFFFu) return;
    if (rawHit->instIdx == kMediumHitAnalyticInst) {
        *outPrimId = static_cast<int32_t>(rawHit->triIdx);
        return;
    }
    if (rawHit->instIdx == kMediumHitExtraPrimInst) {
        *outPrimId = static_cast<int32_t>(UnpackExtraPrimIdx(rawHit->triIdx));
        return;
    }
    *outPrimId = (scene.triGeom != nullptr)
                     ? static_cast<int32_t>(scene.triGeom[rawHit->triIdx].origTriIdx)
                     : static_cast<int32_t>(rawHit->triIdx);
    if (twoLevel && rawHit->instIdx != 0xFFFFFFFFu && scene.instances != nullptr) {
        *outInstId = static_cast<int32_t>(CanonicalInstanceId(scene.instances[rawHit->instIdx]));
    }
}

PBRT_D uint32_t ResolveProbeTriMatId(bool twoLevel, const DeviceSceneView& scene,
                                     const SppmPhotonHit* rawHit) {
    uint32_t matId = scene.triShading[rawHit->triIdx].matId;
    if (twoLevel && rawHit->instIdx != 0xFFFFFFFFu && scene.instances != nullptr) {
        uint32_t canonicalInstId = CanonicalInstanceId(scene.instances[rawHit->instIdx]);
        matId = ResolveInstanceMatId(matId, canonicalInstId, scene.instExtRes);
    }
    return matId;
}

PBRT_D Normal3f ResolveProbeTriGeoNormal(bool twoLevel, const DeviceSceneView& scene,
                                         const SppmPhotonHit* rawHit) {
    Normal3f ng = scene.triShading[rawHit->triIdx].geomNormal;
    if (twoLevel && rawHit->instIdx != 0xFFFFFFFFu && scene.instances != nullptr) {
        float o2w[12];
        float w2o[12];
        LoadInstanceMats(scene.instances[rawHit->instIdx], scene.motionRes, 0.0f, o2w, w2o);
        ng = TransformNormalInvT3x4(w2o, ng);
    }
    return ng;
}

PBRT_D bool CaptureSurfaceQueueHit(bool twoLevel, const DeviceSceneView& scene,
                                   const SppmPhotonHit* rawHit, MaterialEvalQueue::View q,
                                   ProbeMaterialCategory cat, GpuPixelProbeBounce* outBounce) {
    if (q.count == nullptr || *q.count == 0u) return false;
    outBounce->recHit = 1u;
    if (rawHit != nullptr && isfinite(rawHit->hitT) && rawHit->hitT < kInfinity) {
        outBounce->tHit = rawHit->hitT;
    } else {
        Vec3f dp(q.px[0] - outBounce->rayOriginX, q.py[0] - outBounce->rayOriginY,
                 q.pz[0] - outBounce->rayOriginZ);
        outBounce->tHit = Length(dp);
    }
    ResolveProbeRawHitIds(twoLevel, scene, rawHit, &outBounce->recPrimId,
                          &outBounce->recInstanceId);
    outBounce->recMaterialId = static_cast<int32_t>(q.matIdFlags[0] & kMatIdMask);
    outBounce->recMaterialCategory = static_cast<uint32_t>(cat);
    Normal3f ng = DecodeOctNormal(q.ngOct[0]);
    Normal3f ns = DecodeOctNormal(q.nsOct[0]);
    outBounce->geoNormalX = ng.x;
    outBounce->geoNormalY = ng.y;
    outBounce->geoNormalZ = ng.z;
    outBounce->shadingNormalX = ns.x;
    outBounce->shadingNormalY = ns.y;
    outBounce->shadingNormalZ = ns.z;
    outBounce->stageFlags |= kProbeStageSurfaceQueue;
    return true;
}

__global__ __launch_bounds__(1, 1) void CaptureProbePostHitKernel(
    bool twoLevel, DeviceSceneView scene, const SppmPhotonHit* rawHit, MissQueue::View missQ,
    HitAreaLightQueue::View lightQ, MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    VolumeScatterQueue::View volScatterQ, GpuPixelProbeBounce* outBounce,
    const GpuProbeScratch* scratch) {
    if (outBounce == nullptr || scratch == nullptr || scratch->hasRay == 0u) return;

    if (volScatterQ.count != nullptr && *volScatterQ.count > 0u) {
        outBounce->recHit = 1u;
        Vec3f dp(volScatterQ.px[0] - outBounce->rayOriginX,
                 volScatterQ.py[0] - outBounce->rayOriginY,
                 volScatterQ.pz[0] - outBounce->rayOriginZ);
        outBounce->tHit = Length(dp);
        outBounce->recPrimId = -1;
        outBounce->recInstanceId = -1;
        outBounce->recMaterialId = -1;
        outBounce->recMaterialCategory = static_cast<uint32_t>(ProbeMaterialCategory::kVolume);
        outBounce->stageFlags |= kProbeStageVolumeScatter;
        return;
    }

    if (CaptureSurfaceQueueHit(twoLevel, scene, rawHit, matteQ, ProbeMaterialCategory::kMatte,
                               outBounce) ||
        CaptureSurfaceQueueHit(twoLevel, scene, rawHit, glossyQ, ProbeMaterialCategory::kGlossy,
                               outBounce) ||
        CaptureSurfaceQueueHit(twoLevel, scene, rawHit, glassMirrorQ,
                               ProbeMaterialCategory::kGlassMirror, outBounce) ||
        CaptureSurfaceQueueHit(twoLevel, scene, rawHit, specialMatQ,
                               ProbeMaterialCategory::kSpecial, outBounce)) {
        return;
    }

    if (lightQ.count != nullptr && *lightQ.count > 0u) {
        outBounce->recHit = 1u;
        outBounce->tHit = lightQ.hitDist[0];
        ResolveProbeRawHitIds(twoLevel, scene, rawHit, &outBounce->recPrimId,
                              &outBounce->recInstanceId);
        const bool isAnalytic = (rawHit != nullptr && rawHit->instIdx == kMediumHitAnalyticInst) ||
                                ((lightQ.lightId[0] & kHitLightAnalyticFlag) != 0u);
        if (isAnalytic) {
            outBounce->recMaterialId = -1;
            outBounce->recMaterialCategory =
                static_cast<uint32_t>(ProbeMaterialCategory::kAnalyticLight);
            outBounce->stageFlags |= kProbeStageAnalyticLight;
            uint32_t plIdx = lightQ.lightId[0] & ~kHitLightAnalyticFlag;
            if (scene.punctualLights != nullptr && plIdx < scene.punctualLightCount) {
                const GpuPunctualLight pl = scene.punctualLights[plIdx];
                Normal3f ln(0.0f, 0.0f, 0.0f);
                auto pType = static_cast<PunctualLightType>(pl.type);
                if (pType == PunctualLightType::kQuad) {
                    ln = QuadLightNormal(pl);
                } else if (pType == PunctualLightType::kSphere) {
                    Point3f hp(outBounce->rayOriginX + outBounce->tHit * outBounce->rayDirX,
                               outBounce->rayOriginY + outBounce->tHit * outBounce->rayDirY,
                               outBounce->rayOriginZ + outBounce->tHit * outBounce->rayDirZ);
                    Vec3f rad = hp - pl.position;
                    ln = (LengthSquared(rad) > 1e-12f) ? Normal3f(Normalize(rad))
                                                       : Normal3f(0.0f, 1.0f, 0.0f);
                } else if (LengthSquared(pl.direction) > 1e-12f) {
                    ln = Normal3f(Normalize(pl.direction));
                }
                outBounce->geoNormalX = ln.x;
                outBounce->geoNormalY = ln.y;
                outBounce->geoNormalZ = ln.z;
                outBounce->shadingNormalX = ln.x;
                outBounce->shadingNormalY = ln.y;
                outBounce->shadingNormalZ = ln.z;
            }
            return;
        }
        outBounce->recMaterialCategory = static_cast<uint32_t>(ProbeMaterialCategory::kAreaLight);
        outBounce->stageFlags |= kProbeStageAreaLight;
        if (rawHit != nullptr && rawHit->triIdx != 0xFFFFFFFFu &&
            rawHit->instIdx != kMediumHitExtraPrimInst && scene.triShading != nullptr) {
            outBounce->recMaterialId =
                static_cast<int32_t>(ResolveProbeTriMatId(twoLevel, scene, rawHit));
        }
        uint32_t lid = lightQ.lightId[0];
        if (scene.lights != nullptr && lid < scene.lightCount) {
            Normal3f ln = scene.lights[lid].normal;
            outBounce->geoNormalX = ln.x;
            outBounce->geoNormalY = ln.y;
            outBounce->geoNormalZ = ln.z;
            outBounce->shadingNormalX = ln.x;
            outBounce->shadingNormalY = ln.y;
            outBounce->shadingNormalZ = ln.z;
        }
        return;
    }

    if (missQ.count != nullptr && *missQ.count > 0u) {
        outBounce->recHit = 0u;
        outBounce->tHit = 0.0f;
        outBounce->recPrimId = -1;
        outBounce->recInstanceId = -1;
        outBounce->recMaterialId = -1;
        outBounce->recMaterialCategory = static_cast<uint32_t>(ProbeMaterialCategory::kNone);
        outBounce->stageFlags |= kProbeStageMiss;
        return;
    }

    if (rawHit != nullptr && rawHit->triIdx != 0xFFFFFFFFu) {
        outBounce->recHit = 1u;
        outBounce->tHit =
            (isfinite(rawHit->hitT) && rawHit->hitT < kInfinity) ? rawHit->hitT : 0.0f;
        ResolveProbeRawHitIds(twoLevel, scene, rawHit, &outBounce->recPrimId,
                              &outBounce->recInstanceId);
        if (rawHit->instIdx == kMediumHitAnalyticInst) {
            outBounce->recMaterialCategory =
                static_cast<uint32_t>(ProbeMaterialCategory::kAnalyticLight);
            outBounce->stageFlags |= kProbeStageAnalyticLight;
        } else if (rawHit->instIdx != kMediumHitExtraPrimInst && scene.triShading != nullptr &&
                   scene.materials != nullptr) {
            uint32_t matId = ResolveProbeTriMatId(twoLevel, scene, rawHit);
            outBounce->recMaterialId = static_cast<int32_t>(matId);
            outBounce->recMaterialCategory =
                static_cast<uint32_t>(ProbeCategoryFromMaterial(scene.materials[matId].category));
            if ((scene.materials[matId].flags & kMatFlagHoldout) != 0u) {
                outBounce->stageFlags |= kProbeStageHoldout;
            }
            Normal3f ng = ResolveProbeTriGeoNormal(twoLevel, scene, rawHit);
            outBounce->geoNormalX = ng.x;
            outBounce->geoNormalY = ng.y;
            outBounce->geoNormalZ = ng.z;
            outBounce->shadingNormalX = ng.x;
            outBounce->shadingNormalY = ng.y;
            outBounce->shadingNormalZ = ng.z;
        }
        return;
    }

    outBounce->recHit = 0u;
    outBounce->stageFlags |= kProbeStageMiss;
}

__global__ __launch_bounds__(1, 1) void CaptureProbePostShadeKernel(
    RayQueue::View nextRays, FilmBuffer::View film, uint32_t pix, int maxDepth, int volumeMaxDepth,
    uint32_t bounce, uint32_t maxRecordBounces, GpuPixelProbeBounce* outBounce,
    const GpuProbeScratch* scratch, uint32_t* outContinueFlag) {
    if (outContinueFlag != nullptr) *outContinueFlag = 0u;
    if (outBounce == nullptr || scratch == nullptr) return;
    if (scratch->hasRay == 0u) return;

    float fw = scratch->filterWeight;
    float invW = (isfinite(fw) && fabsf(fw) > 1e-12f) ? (1.0f / fw) : 1.0f;
    float curR = (film.accumR != nullptr) ? film.accumR[pix] : scratch->prevAccumR;
    float curG = (film.accumG != nullptr) ? film.accumG[pix] : scratch->prevAccumG;
    float curB = (film.accumB != nullptr) ? film.accumB[pix] : scratch->prevAccumB;
    outBounce->emissionR = (curR - scratch->prevAccumR) * invW;
    outBounce->emissionG = (curG - scratch->prevAccumG) * invW;
    outBounce->emissionB = (curB - scratch->prevAccumB) * invW;

    uint32_t nextCnt = (nextRays.count != nullptr) ? *nextRays.count : 0u;
    if (nextCnt > 0u) {
        outBounce->nextDirX = nextRays.dx[0];
        outBounce->nextDirY = nextRays.dy[0];
        outBounce->nextDirZ = nextRays.dz[0];
        outBounce->bsdfPdf = nextRays.prevPdf[0];
        if (bounce + 1u < maxRecordBounces) {
            outBounce->recTerminatedReason = static_cast<uint32_t>(ProbeTerminatedReason::kNone);
            if (outContinueFlag != nullptr) *outContinueFlag = 1u;
        } else {
            outBounce->recTerminatedReason =
                static_cast<uint32_t>(ProbeTerminatedReason::kTraceCap);
        }
    } else {
        uint32_t sf = outBounce->stageFlags;
        ProbeTerminatedReason reason = ProbeTerminatedReason::kRrOrBsdfTerminated;
        if ((sf & kProbeStageInvalidRay) != 0u) {
            reason = ProbeTerminatedReason::kInvalidRay;
        } else if ((sf & kProbeStageMiss) != 0u) {
            reason = ProbeTerminatedReason::kMiss;
        } else if ((sf & kProbeStageAnalyticLight) != 0u) {
            reason = ProbeTerminatedReason::kAnalyticLight;
        } else if ((sf & kProbeStageAreaLight) != 0u) {
            reason = ProbeTerminatedReason::kAreaLight;
        } else if ((sf & kProbeStageHoldout) != 0u) {
            reason = ProbeTerminatedReason::kHoldout;
        } else if ((sf & kProbeStageShadowCatcher) != 0u) {
            reason = ProbeTerminatedReason::kShadowCatcher;
        } else if ((sf & kProbeStageUnlit) != 0u) {
            reason = ProbeTerminatedReason::kUnlit;
        } else if ((sf & kProbeStageBackfaceCulled) != 0u) {
            reason = ProbeTerminatedReason::kBackfaceCulled;
        } else if ((sf & kProbeStageVolumeScatter) != 0u) {
            reason = (static_cast<int>(scratch->volDepth) + 1 >= volumeMaxDepth)
                         ? ProbeTerminatedReason::kMaxDepth
                         : ProbeTerminatedReason::kVolumeTerminated;
        } else if ((sf & kProbeStageInterface) == 0u &&
                   static_cast<int>(scratch->surfDepth) + 1 >= maxDepth) {
            reason = ProbeTerminatedReason::kMaxDepth;
        }
        outBounce->recTerminatedReason = static_cast<uint32_t>(reason);
    }

    bool allFinite = isfinite(outBounce->rayOriginX) && isfinite(outBounce->rayOriginY) &&
                     isfinite(outBounce->rayOriginZ) && isfinite(outBounce->tHit) &&
                     isfinite(outBounce->rayDirX) && isfinite(outBounce->rayDirY) &&
                     isfinite(outBounce->rayDirZ) && isfinite(outBounce->bsdfPdf) &&
                     isfinite(outBounce->shadingNormalX) && isfinite(outBounce->shadingNormalY) &&
                     isfinite(outBounce->shadingNormalZ) && isfinite(outBounce->geoNormalX) &&
                     isfinite(outBounce->geoNormalY) && isfinite(outBounce->geoNormalZ) &&
                     isfinite(outBounce->throughputR) && isfinite(outBounce->throughputG) &&
                     isfinite(outBounce->throughputB) && isfinite(outBounce->emissionR) &&
                     isfinite(outBounce->emissionG) && isfinite(outBounce->emissionB) &&
                     isfinite(outBounce->nextDirX) && isfinite(outBounce->nextDirY) &&
                     isfinite(outBounce->nextDirZ);
    outBounce->recHasNonFinite = allFinite ? 0u : 1u;
}

void LaunchSaveRestoreProbeFilmPixel(FilmBuffer::View film, uint32_t pix,
                                     GpuProbeSavedFilmPixel* saved, bool save,
                                     cudaStream_t stream) {
    if (saved == nullptr) return;
    SaveRestoreProbeFilmPixelKernel<<<1, 1, 0, stream>>>(film, pix, saved, save);
    CUDA_CHECK_LAST();
}

void LaunchProbeSingleRayHitCWBVH(bool twoLevel, bool useProcOpacity, DeviceSceneView scene,
                                  RayQueue::View rays, uint32_t depth, uint32_t sampleIdx,
                                  uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
                                  uint32_t* gOverflowCount, SppmPhotonHit* outHit,
                                  cudaStream_t stream) {
    if (outHit == nullptr) return;
    DispatchBool(twoLevel, [&](auto twoLevelTag) {
        constexpr bool kTwoLevel = decltype(twoLevelTag)::value;
        if (useProcOpacity) {
            ProbeSingleRayHitCWBVHKernel<kTwoLevel, true>
                <<<1, 1, 0, stream>>>(scene, rays, depth, sampleIdx, gOverflowBase,
                                      gOverflowMaskTMin, gOverflowCount, outHit);
            CUDA_CHECK_LAST();
        } else {
            ProbeSingleRayHitCWBVHKernel<kTwoLevel, false>
                <<<1, 1, 0, stream>>>(scene, rays, depth, sampleIdx, gOverflowBase,
                                      gOverflowMaskTMin, gOverflowCount, outHit);
            CUDA_CHECK_LAST();
        }
    });
}

void LaunchCaptureProbePreTrace(RayQueue::View rays, FilmBuffer::View film, uint32_t pix,
                                uint32_t bounce, GpuPixelProbeBounce* outBounce,
                                GpuProbeScratch* scratch, cudaStream_t stream) {
    if (outBounce == nullptr || scratch == nullptr) return;
    CaptureProbePreTraceKernel<<<1, 1, 0, stream>>>(rays, film, pix, bounce, outBounce, scratch);
    CUDA_CHECK_LAST();
}

void LaunchCaptureProbePostHit(bool twoLevel, DeviceSceneView scene, const SppmPhotonHit* rawHit,
                               MissQueue::View missQ, HitAreaLightQueue::View lightQ,
                               MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
                               MaterialEvalQueue::View glassMirrorQ,
                               MaterialEvalQueue::View specialMatQ,
                               VolumeScatterQueue::View volScatterQ, GpuPixelProbeBounce* outBounce,
                               const GpuProbeScratch* scratch, cudaStream_t stream) {
    if (outBounce == nullptr || scratch == nullptr) return;
    CaptureProbePostHitKernel<<<1, 1, 0, stream>>>(twoLevel, scene, rawHit, missQ, lightQ, matteQ,
                                                   glossyQ, glassMirrorQ, specialMatQ, volScatterQ,
                                                   outBounce, scratch);
    CUDA_CHECK_LAST();
}

void LaunchCaptureProbePostShade(RayQueue::View nextRays, FilmBuffer::View film, uint32_t pix,
                                 int maxDepth, int volumeMaxDepth, uint32_t bounce,
                                 uint32_t maxRecordBounces, GpuPixelProbeBounce* outBounce,
                                 const GpuProbeScratch* scratch, uint32_t* outContinueFlag,
                                 cudaStream_t stream) {
    if (outBounce == nullptr || scratch == nullptr) return;
    CaptureProbePostShadeKernel<<<1, 1, 0, stream>>>(nextRays, film, pix, maxDepth, volumeMaxDepth,
                                                     bounce, maxRecordBounces, outBounce, scratch,
                                                     outContinueFlag);
    CUDA_CHECK_LAST();
}

} // namespace kernels
} // namespace pbrt
