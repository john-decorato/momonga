#pragma once

#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "core/quaternion.cuh"
#include "gpu/wavefront_queues.cuh"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "materials/bsdf_eval.cuh"
#include "scene/scene.hpp"
#include "spectral/spectral_bsdf.cuh"
#include "spectral/spectrum.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kRestirLightNone = 0u;
inline constexpr uint32_t kRestirLightArea = 1u;
inline constexpr uint32_t kRestirLightPunctual = 2u;
inline constexpr uint32_t kRestirLightEnv = 3u;
inline constexpr uint32_t kRestirLightIdxMask = 0x0FFFFFFFu;

inline constexpr uint32_t kRestirMaxTemporalM = 20u;
inline constexpr uint32_t kRestirMaxSpatialK = 8u;

inline constexpr uint8_t kGbFlagDiValid = 1u << 0u;
inline constexpr uint8_t kGbFlagGiValid = 1u << 1u;
inline constexpr uint8_t kGbFlagConverged = 1u << 2u;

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
    float pad0;
    float pad1;
    float pad2;
};
static_assert(sizeof(GpuCamera) == 224, "GpuCamera must be 224 bytes");
static_assert(alignof(GpuCamera) == 16, "GpuCamera must be 16-byte aligned");

struct PrimaryGBuffer {
    DeviceBuffer<float4> posErr;       // xyz = p, w = errDist
    DeviceBuffer<uint4> octFrames;     // x = ngOct, y = nsOct, z = woOct, w = dpduOct
    DeviceBuffer<float4> albedoRoughU; // xyz = albedo, w = roughness
    DeviceBuffer<float4> specRoughV;   // xyz = specular, w = roughnessV
    DeviceBuffer<float4> kEta;         // xyz = k, w = eta
    DeviceBuffer<float4> sheenIrid;    // xyz = sheenColor, w = iridescence
    DeviceBuffer<float4>
        metalCoatTime;               // x = metallic, y = clearcoat, z = clearcoatRough, w = rayTime
    DeviceBuffer<float4> betaLambda; // xyz = primary beta (camWeight * medTr), w = heroLambda
    DeviceBuffer<float> betaW;
    DeviceBuffer<uint32_t> matId;
    DeviceBuffer<uint8_t> valid; // bit0: DI valid, bit1: GI valid, bit2: converged
    uint32_t capacity = 0u;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        posErr.Resize(cap);
        octFrames.Resize(cap);
        albedoRoughU.Resize(cap);
        specRoughV.Resize(cap);
        kEta.Resize(cap);
        sheenIrid.Resize(cap);
        metalCoatTime.Resize(cap);
        betaLambda.Resize(cap);
        if (betaW.Size() > 0u) betaW.Resize(cap);
        matId.Resize(cap);
        valid.Resize(cap);
        valid.Zero();
    }

    void EnsureSpectral(uint32_t cap) {
        uint32_t target = (cap > capacity) ? cap : capacity;
        if (target > 0u && betaW.Size() < target) betaW.Resize(target);
    }

    void ZeroValidAsync(cudaStream_t stream) {
        if (capacity > 0u) valid.ZeroAsync(stream);
    }

    struct View {
        float4* posErr;
        uint4* octFrames;
        float4* albedoRoughU;
        float4* specRoughV;
        float4* kEta;
        float4* sheenIrid;
        float4* metalCoatTime;
        float4* betaLambda;
        float* betaW;
        uint32_t* matId;
        uint8_t* valid;
        uint32_t capacity;
    };

    View GetView() {
        return {posErr.Data(), octFrames.Data(), albedoRoughU.Data(),  specRoughV.Data(),
                kEta.Data(),   sheenIrid.Data(), metalCoatTime.Data(), betaLambda.Data(),
                betaW.Data(),  matId.Data(),     valid.Data(),         capacity};
    }
};

struct DiReservoirBuffer {
    DeviceBuffer<uint32_t> lightTypeAndIdx;
    DeviceBuffer<float2> sampleUV; // area/punctual UV in [0,1]^2, or float2 octahedral dir for env
    DeviceBuffer<float> weightSum; // holds W after normalization or interim wSum
    DeviceBuffer<float> targetPdf;
    DeviceBuffer<uint32_t> M;
    uint32_t capacity = 0u;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        lightTypeAndIdx.Resize(cap);
        sampleUV.Resize(cap);
        weightSum.Resize(cap);
        targetPdf.Resize(cap);
        M.Resize(cap);
        Zero();
    }

    void Zero() {
        if (capacity == 0u) return;
        lightTypeAndIdx.Zero();
        sampleUV.Zero();
        weightSum.Zero();
        targetPdf.Zero();
        M.Zero();
    }

    void ZeroAsync(cudaStream_t stream) {
        if (capacity == 0u) return;
        lightTypeAndIdx.ZeroAsync(stream);
        sampleUV.ZeroAsync(stream);
        weightSum.ZeroAsync(stream);
        targetPdf.ZeroAsync(stream);
        M.ZeroAsync(stream);
    }

    struct View {
        uint32_t* lightTypeAndIdx;
        float2* sampleUV;
        float* weightSum;
        float* targetPdf;
        uint32_t* M;
        uint32_t capacity;
    };

    View GetView() {
        return {lightTypeAndIdx.Data(), sampleUV.Data(), weightSum.Data(),
                targetPdf.Data(),       M.Data(),        capacity};
    }
};

PBRT_HD uint32_t PackRestirLight(uint32_t type, uint32_t idx) {
    return ((type & 0x3u) << 28u) | (idx & kRestirLightIdxMask);
}

PBRT_HD uint32_t UnpackRestirLightType(uint32_t packed) {
    return (packed >> 28u) & 0x3u;
}

PBRT_HD uint32_t UnpackRestirLightIdx(uint32_t packed) {
    return packed & kRestirLightIdxMask;
}

PBRT_HD float2 EncodeOctUnitFloat2(const Vec3f& vIn) {
    float len2 = LengthSquared(vIn);
    if (!(len2 > 1e-20f)) {
        return make_float2(0.0f, 0.0f);
    }
#if defined(__CUDA_ARCH__)
    Vec3f v = vIn * rsqrtf(len2);
#else
    Vec3f v = vIn * (1.0f / sqrtf(len2));
#endif
    float l1 = fabsf(v.x) + fabsf(v.y) + fabsf(v.z);
    float invL1 = (l1 > 0.0f) ? (1.0f / l1) : 1.0f;
    float ox = v.x * invL1;
    float oy = v.y * invL1;
    if (v.z < 0.0f) {
        float nx = (1.0f - fabsf(oy)) * ((ox >= 0.0f) ? 1.0f : -1.0f);
        float ny = (1.0f - fabsf(ox)) * ((oy >= 0.0f) ? 1.0f : -1.0f);
        ox = nx;
        oy = ny;
    }
    return make_float2(Clamp(ox, -1.0f, 1.0f), Clamp(oy, -1.0f, 1.0f));
}

PBRT_HD Vec3f DecodeOctUnitFloat2(float2 enc) {
    float ox = Clamp(enc.x, -1.0f, 1.0f);
    float oy = Clamp(enc.y, -1.0f, 1.0f);
    float oz = 1.0f - fabsf(ox) - fabsf(oy);
    if (oz < 0.0f) {
        float nx = (1.0f - fabsf(oy)) * ((ox >= 0.0f) ? 1.0f : -1.0f);
        float ny = (1.0f - fabsf(ox)) * ((oy >= 0.0f) ? 1.0f : -1.0f);
        ox = nx;
        oy = ny;
    }
    Vec3f v(ox, oy, oz);
    float len2 = LengthSquared(v);
    if (!(len2 > 1e-20f)) return Vec3f(0.0f, 0.0f, 1.0f);
#if defined(__CUDA_ARCH__)
    return v * rsqrtf(len2);
#else
    return v * (1.0f / sqrtf(len2));
#endif
}

PBRT_HD float ComputeSceneDiag(const Vec3f& invDiag) {
    float dx = (invDiag.x > 1e-6f) ? (1.0f / invDiag.x) : 0.0f;
    float dy = (invDiag.y > 1e-6f) ? (1.0f / invDiag.y) : 0.0f;
    float dz = (invDiag.z > 1e-6f) ? (1.0f / invDiag.z) : 0.0f;
    return fmaxf(1.0f, sqrtf(dx * dx + dy * dy + dz * dz));
}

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
        fabsf(a.fisheyeFovRad - b.fisheyeFovRad) > 1e-6f) {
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

PBRT_HD bool ReprojectRestirPixel(const GpuCamera& curCam, const GpuCamera& prevCam,
                                  const Point3f& p, uint32_t pix, uint32_t width, uint32_t height,
                                  const float* linearMotion, const float* objMotionX,
                                  const float* objMotionY, const uint32_t* hitSamples,
                                  uint32_t* outPrevPix, bool* outUsedDynMotion) {
    *outUsedDynMotion = false;
    if (width == 0u || height == 0u) return false;
    if (curCam.lensPresetId > 0u) return false;
    float curFx = static_cast<float>(pix % width) + 0.5f;
    float curFy = static_cast<float>(pix / width) + 0.5f;

    float fx = 0.0f;
    float fy = 0.0f;
    bool hasProj = ProjectWorldToPixelFloat(prevCam, p, width, height, &fx, &fy);

    if (objMotionX != nullptr && objMotionY != nullptr) {
        uint32_t hits = (hitSamples != nullptr) ? hitSamples[pix] : 1u;
        float invH = (hits > 0u) ? (1.0f / static_cast<float>(hits)) : 0.0f;
        float omx = objMotionX[pix] * invH;
        float omy = objMotionY[pix] * invH;
        if (isfinite(omx) && isfinite(omy) && (fabsf(omx) > 1e-4f || fabsf(omy) > 1e-4f)) {
            float prevFx = (hasProj ? fx : curFx) - omx;
            float prevFy = (hasProj ? fy : curFy) - omy;
            int32_t px = static_cast<int32_t>(floorf(prevFx));
            int32_t py = static_cast<int32_t>(floorf(prevFy));
            if (px < 0 || py < 0 || px >= static_cast<int32_t>(width) ||
                py >= static_cast<int32_t>(height)) {
                return false;
            }
            *outPrevPix = static_cast<uint32_t>(py) * width + static_cast<uint32_t>(px);
            *outUsedDynMotion = true;
            return true;
        }
    }

    auto cType = static_cast<CameraType>(curCam.type);
    if ((cType == CameraType::kRealistic || cType == CameraType::kEnvironment ||
         cType == CameraType::kFisheye || cType == CameraType::kSphericalStereo ||
         GpuCameraMatches(curCam, prevCam)) &&
        linearMotion != nullptr) {
        float lmx = linearMotion[pix * 2u + 0u];
        float lmy = linearMotion[pix * 2u + 1u];
        if (isfinite(lmx) && isfinite(lmy) && (fabsf(lmx) > 1e-4f || fabsf(lmy) > 1e-4f)) {
            int32_t px = static_cast<int32_t>(floorf(curFx - lmx));
            int32_t py = static_cast<int32_t>(floorf(curFy - lmy));
            if (px < 0 || py < 0 || px >= static_cast<int32_t>(width) ||
                py >= static_cast<int32_t>(height)) {
                return false;
            }
            *outPrevPix = static_cast<uint32_t>(py) * width + static_cast<uint32_t>(px);
            *outUsedDynMotion = true;
            return true;
        }
    }

    if (!hasProj) return false;
    int32_t px = static_cast<int32_t>(floorf(fx));
    int32_t py = static_cast<int32_t>(floorf(fy));
    if (px < 0 || py < 0 || px >= static_cast<int32_t>(width) ||
        py >= static_cast<int32_t>(height)) {
        return false;
    }
    *outPrevPix = static_cast<uint32_t>(py) * width + static_cast<uint32_t>(px);
    return true;
}

PBRT_HD void ApplySpectralGBufferMaterial(GpuMaterial* mat, float evalLambda, float cosThetaI) {
    if (!(evalLambda > 0.0f)) return;
    if (mat->dispersionAbbe > 0.0f) {
        mat->eta = CauchyIOR(mat->eta, mat->dispersionAbbe, evalLambda);
    }
    mat->albedo = Vec3f(EvalRgbSpectrum(mat->albedo, evalLambda));
    mat->specular = Vec3f(EvalRgbSpectrum(mat->specular, evalLambda));
    mat->k = Vec3f(EvalRgbSpectrum(mat->k, evalLambda));
    mat->sheenColor = Vec3f(EvalRgbSpectrum(mat->sheenColor, evalLambda));
    mat->attenuationSigma = Vec3f(EvalRgbSpectrum(mat->attenuationSigma, evalLambda));
    if (mat->iridescence > 0.0f) {
        float tf = EvalThinFilmSpectral(cosThetaI, 1.0f, mat->iridescenceIor, mat->eta,
                                        mat->iridescenceThicknessNm, evalLambda);
        mat->specular *= Lerp(mat->iridescence, 1.0f, tf);
        mat->iridescence = 0.0f;
    }
}

PBRT_D void LoadGBufferMaterial(const DeviceSceneView& scene, const PrimaryGBuffer::View& gb,
                                uint32_t pix, GpuMaterial* outMat, Point3f* outP, float* outErr,
                                Normal3f* outNg, Normal3f* outNs, Vec3f* outWo, Vec3f* outDpdu) {
    float4 pe = gb.posErr[pix];
    uint4 of = gb.octFrames[pix];
    float4 ar = gb.albedoRoughU[pix];
    float4 sr = gb.specRoughV[pix];
    float4 ke = gb.kEta[pix];
    float4 si = gb.sheenIrid[pix];
    float4 mc = gb.metalCoatTime[pix];

    *outP = Point3f(pe.x, pe.y, pe.z);
    *outErr = pe.w;
    Vec3f wo = DecodeOctUnit(of.z);
    Normal3f ng = DecodeOctUnit(of.x);
    Normal3f ns = DecodeOctUnit(of.y);
    if (Dot(ng, wo) < 0.0f) ng = -ng;
    if (Dot(ns, wo) < 0.0f) ns = -ns;
    *outNg = ng;
    *outNs = ns;
    *outWo = wo;
    *outDpdu = DecodeOctUnit(of.w);

    GpuMaterial mat = scene.materials[gb.matId[pix]];
    mat.albedo = Vec3f(ar.x, ar.y, ar.z);
    mat.roughness = ar.w;
    mat.specular = Vec3f(sr.x, sr.y, sr.z);
    mat.roughnessV = sr.w;
    mat.k = Vec3f(ke.x, ke.y, ke.z);
    mat.eta = ke.w;
    mat.sheenColor = Vec3f(si.x, si.y, si.z);
    mat.iridescence = si.w;
    mat.metallic = mc.x;
    mat.clearcoat = mc.y;
    mat.clearcoatRoughness = mc.z;
    *outMat = mat;
}

PBRT_D_NOINLINE float EvalReSTIRLightSample(const DeviceSceneView& scene,
                                            const PrimaryGBuffer::View& gb, uint32_t pix,
                                            uint32_t lightTypeAndIdx, float2 sampleUV, Vec3f* outWi,
                                            Vec3f* outContrib, float* outTMax,
                                            Point3f* outShadowOrig, float4* outContrib4 = nullptr) {
    *outContrib = Vec3f(0.0f);
    if (outContrib4 != nullptr) *outContrib4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    *outWi = Vec3f(0.0f, 1.0f, 0.0f);
    *outTMax = kInfinity;
    uint32_t lType = UnpackRestirLightType(lightTypeAndIdx);
    if (lType == kRestirLightNone || (gb.valid[pix] & kGbFlagDiValid) == 0u) return 0.0f;

    Point3f p(0.0f);
    float errDist = 0.0f;
    Normal3f ng(0.0f, 1.0f, 0.0f);
    Normal3f ns(0.0f, 1.0f, 0.0f);
    Vec3f wo(0.0f, 1.0f, 0.0f);
    Vec3f dpdu(1.0f, 0.0f, 0.0f);
    GpuMaterial mat{};
    LoadGBufferMaterial(scene, gb, pix, &mat, &p, &errDist, &ng, &ns, &wo, &dpdu);

    float heroLambda = gb.betaLambda[pix].w;
    uint32_t lIdx = UnpackRestirLightIdx(lightTypeAndIdx);
    Vec3f wi(0.0f);
    Vec3f rad(0.0f);
    int32_t lightSpdId = -1;
    Vec3f lightTexScale(1.0f);
    float geomTerm = 1.0f;
    float tMax = kInfinity;
    Point3f shadowOrig(0.0f);

    if (lType == kRestirLightArea) {
        if (lIdx >= scene.lightCount) return 0.0f;
        const GpuAreaLight light = scene.lights[lIdx];
        float b0 = sampleUV.x;
        float b1 = sampleUV.y;
        float b2 = fmaxf(0.0f, 1.0f - b0 - b1);
        Point3f lp = b0 * light.v0 + b1 * light.v1 + b2 * light.v2;
        Vec3f toL = lp - p;
        float d2 = LengthSquared(toL);
        if (d2 <= 1e-10f) return 0.0f;
        Vec3f dirEst = toL / sqrtf(d2);
        shadowOrig = OffsetRayOriginDist(p, errDist, ng, dirEst);
        Vec3f seg = lp - shadowOrig;
        float segLen2 = LengthSquared(seg);
        if (segLen2 <= 1e-10f) return 0.0f;
        float segLen = sqrtf(segLen2);
        wi = seg / segLen;
        float dotLight = Dot(light.normal, -wi);
        float cosLight = light.IsDoubleSided() ? fabsf(dotLight) : dotLight;
        if (cosLight <= 0.0f) return 0.0f;
        float cosSurf = fabsf(Dot(ns, wi));
        if (cosSurf <= 0.0f) return 0.0f;

        rad = light.radiance;
        lightSpdId = light.spdId;
#if defined(__CUDA_ARCH__)
        if (light.emissiveTexId >= 0 &&
            static_cast<uint32_t>(light.emissiveTexId) < scene.textureCount) {
            Vec2f uv = b0 * light.uv0 + b1 * light.uv1 + b2 * light.uv2;
            float4 emTex = tex2D<float4>(scene.textures[light.emissiveTexId], uv.x, uv.y);
            lightTexScale = Vec3f(emTex.x, emTex.y, emTex.z);
            rad *= lightTexScale;
        }
#endif
        geomTerm = (cosSurf * cosLight) / segLen2;
        tMax = segLen * 0.999f;
    } else if (lType == kRestirLightPunctual) {
        if (lIdx >= scene.punctualLightCount) return 0.0f;
        PunctualSampleResult ps = SamplePunctualLightDist(scene.punctualLights[lIdx], p, errDist,
                                                          ng, Vec2f(sampleUV.x, sampleUV.y),
                                                          scene.textures, scene.textureCount);
        if (!ps.valid) return 0.0f;
        wi = ps.wi;
        rad = ps.radiance;
        lightTexScale = ps.profileScale;
        lightSpdId = scene.punctualLights[lIdx].spdId;
        float cosSurf = fabsf(Dot(ns, wi));
        if (cosSurf <= 0.0f) return 0.0f;
        geomTerm = cosSurf / fmaxf(ps.pdf, 1e-8f);
        tMax = ps.tMax;
        shadowOrig = ps.shadowOrig;
    } else if (lType == kRestirLightEnv) {
        wi = DecodeOctUnitFloat2(sampleUV);
        float cosSurf = fabsf(Dot(ns, wi));
        if (cosSurf <= 0.0f) return 0.0f;
        if (lIdx == 1u) {
            if (scene.sunDisk == nullptr || scene.sunDisk->enabled == 0u) return 0.0f;
            rad = EvalSunDiskRadiance(*scene.sunDisk, wi);
        } else {
            if (scene.infiniteLightCount == 0u || scene.infiniteLights == nullptr) return 0.0f;
            rad = EvalAllInfiniteLightsList(scene.infiniteLights, scene.infiniteLightCount, wi);
        }
        geomTerm = cosSurf;
        tMax = kInfinity;
        shadowOrig = OffsetRayOriginDist(p, errDist, ng, wi);
    } else {
        return 0.0f;
    }

    if (Luminance(rad) <= 0.0f && lightSpdId < 0) return 0.0f;

    Frame frame = (fabsf(mat.roughness - mat.roughnessV) > 1e-4f) ? Frame::FromZAndTangent(ns, dpdu)
                                                                  : Frame::FromZ(ns);
    Vec3f woLocal = frame.ToLocal(wo);
    Vec3f wiLocal = frame.ToLocal(wi);
    if (heroLambda != 0.0f) {
        SampledWavelengths sw = ReconstructHeroWavelengths(heroLambda);
        float4 f4 =
            EvalMaterialBsdfSpectral4<4>(scene, mat, gb.matId[pix], woLocal, wiLocal, heroLambda,
                                         0u, 1.0f, mat.eta, kAirSpectralMediumIds, true, nullptr);
        float4 rad4 = EvalRgbOrSpd4Sw(scene, rad, lightSpdId, sw);
        if (lightSpdId >= 0 && (lType == kRestirLightArea || lType == kRestirLightPunctual) &&
            (lightTexScale.x != 1.0f || lightTexScale.y != 1.0f || lightTexScale.z != 1.0f)) {
            rad4 = Mul4(rad4, EvalRgbOrSpd4Sw(scene, lightTexScale, -1, sw));
        }
        float4 contrib4 = Scale4(Mul4(f4, rad4), geomTerm);
        if (!IsFinite4(contrib4)) return 0.0f;
        float pHat = MeanActive4(contrib4, heroLambda);
        if (pHat <= 0.0f) return 0.0f;
        *outWi = wi;
        *outContrib = BetaVec3(contrib4);
        if (outContrib4 != nullptr) *outContrib4 = contrib4;
        *outTMax = tMax;
        *outShadowOrig = shadowOrig;
        return pHat;
    }

    const GpuMaterialExt* matExt =
        (scene.materialExt != nullptr && (mat.flags & kMatFlagHasExt) != 0u)
            ? &scene.materialExt[gb.matId[pix]]
            : nullptr;
    Vec3f f = (static_cast<MaterialCategory>(mat.category) == MaterialCategory::kMatte)
                  ? EvalMatteBSDF(mat, woLocal, wiLocal, nullptr)
                  : EvalGlossyBSDF(mat, woLocal, wiLocal, nullptr, matExt, scene.sheenLtcLut);
    Vec3f contrib = f * rad * geomTerm;
    if (!IsFinite(contrib)) return 0.0f;
    float pHat = Luminance(contrib);
    if (pHat <= 0.0f) return 0.0f;

    *outWi = wi;
    *outContrib = contrib;
    if (outContrib4 != nullptr) *outContrib4 = make_float4(contrib.x, contrib.y, contrib.z, 0.0f);
    *outTMax = tMax;
    *outShadowOrig = shadowOrig;
    return pHat;
}

} // namespace pbrt
