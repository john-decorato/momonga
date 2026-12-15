#include "camera/gpu_camera.cuh"
#include "camera/realistic_camera.cuh"
#include "gpu/wavefront_common.cuh"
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

PBRT_D_NOINLINE float ComputeCameraPixelConeSpread(CameraType camType, uint32_t lensPresetId,
                                                   float focalLengthMm, float sensorWidthMm,
                                                   float widthF, float fisheyeFovRad,
                                                   float tanHalfFov,
                                                   const GpuCameraResources* camRes, float hCam,
                                                   float spanY) {
    if (camType == CameraType::kRealistic || lensPresetId > 0u) {
        float effF = (camRes != nullptr && camRes->lensEffFocalMm > 1.0f) ? camRes->lensEffFocalMm
                                                                          : focalLengthMm;
        float sensorH = sensorWidthMm * hCam / fmaxf(1.0f, widthF);
        return atanf(sensorH / fmaxf(1e-3f, hCam * fmaxf(1e-3f, effF)));
    }
    if (camType == CameraType::kOrthographic) return 0.0f;
    if (camType == CameraType::kEnvironment) return kPi / hCam;
    if (camType == CameraType::kFisheye) {
        return fisheyeFovRad / fminf(fmaxf(1.0f, widthF), hCam);
    }
    if (camType == CameraType::kSphericalStereo) return (2.0f * kPi) / hCam;
    return atanf(spanY * tanHalfFov / hCam);
}

PBRT_D void WriteGeneratedCameraRaySlot(const GpuCamera& cam, const GpuCameraResources* camRes,
                                        const GpuVolumeResources* volumeRes, CameraType camType,
                                        RayQueue::View outRays, uint32_t raySlot, uint32_t pix,
                                        const Point3f& orig, const Vec3f& dir, float camWeight,
                                        float rayTime, float heroLambda, bool enableSpectral,
                                        bool lensDispersed) {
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
        outRays.coneSpread[raySlot] = ComputeCameraPixelConeSpread(
            camType, cam.lensPresetId, cam.focalLengthMm, cam.sensorWidthMm,
            static_cast<float>(cam.width), cam.fisheyeFovRad, cam.tanHalfFov, camRes, hCam, spanY);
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

    uint32_t linearSlot = ly * tile.w + lx;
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

    float sx = Lerp(uPx, cam.screenMinX, cam.screenMaxX);
    float sy = Lerp(vPx, cam.screenMaxY, cam.screenMinY);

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

    uint32_t raySlot = compactCameraRays ? WarpAtomicInc(outRays.count) : linearSlot;
    if (raySlot >= outRays.capacity) return;

    WriteGeneratedCameraRaySlot(cam, camRes, volumeRes, camType, outRays, raySlot, pix, orig, dir,
                                camWeight, rayTime, heroLambda, enableSpectral, lensDispersed);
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

} // namespace kernels
} // namespace pbrt
