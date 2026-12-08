#pragma once

#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "gpu/wavefront_queues.cuh"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "materials/bsdf_eval.cuh"
#include "scene/scene.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kRestirLightNone = 0u;
inline constexpr uint32_t kRestirLightArea = 1u;
inline constexpr uint32_t kRestirLightPunctual = 2u;
inline constexpr uint32_t kRestirLightEnv = 3u;
inline constexpr uint32_t kRestirLightIdxMask = 0x0FFFFFFFu;

inline constexpr uint32_t kRestirMaxTemporalM = 20u;
inline constexpr uint32_t kRestirMaxSpatialK = 3u;
inline constexpr uint32_t kRestirVisStride = 4u;

struct GpuCamera {
    Point3f pos;
    Vec3f forward;
    Vec3f right;
    Vec3f up;
    float screenMinX;
    float screenMaxX;
    float screenMinY;
    float screenMaxY;
    float tanHalfFov;
    float lensRadius;
    float focalDistance;
    uint32_t width;
    uint32_t height;
    uint32_t type;
    float shutterOpen;
    float shutterClose;
    uint32_t hasMotion;
    Point3f endPos;
    Vec3f endForward;
    Vec3f endRight;
    Vec3f endUp;
    int apertureBlades;
    float apertureRotation;
    float vignetteStrength;
    uint32_t lensPresetId;
    float focalLengthMm;
};

struct PrimaryGBuffer {
    DeviceBuffer<float> px, py, pz;
    DeviceBuffer<float> errDist;
    DeviceBuffer<uint32_t> ngOct, nsOct, woOct, dpduOct;
    DeviceBuffer<float> albedoR, albedoG, albedoB;
    DeviceBuffer<float> specR, specG, specB;
    DeviceBuffer<float> roughU, roughV, metallic, clearcoat;
    DeviceBuffer<uint32_t> matId;
    DeviceBuffer<uint8_t> valid;
    uint32_t capacity = 0u;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        px.Resize(cap);
        py.Resize(cap);
        pz.Resize(cap);
        errDist.Resize(cap);
        ngOct.Resize(cap);
        nsOct.Resize(cap);
        woOct.Resize(cap);
        dpduOct.Resize(cap);
        albedoR.Resize(cap);
        albedoG.Resize(cap);
        albedoB.Resize(cap);
        specR.Resize(cap);
        specG.Resize(cap);
        specB.Resize(cap);
        roughU.Resize(cap);
        roughV.Resize(cap);
        metallic.Resize(cap);
        clearcoat.Resize(cap);
        matId.Resize(cap);
        valid.Resize(cap);
        valid.Zero();
    }

    void ZeroValidAsync(cudaStream_t stream) { valid.ZeroAsync(stream); }

    struct View {
        float* px;
        float* py;
        float* pz;
        float* errDist;
        uint32_t* ngOct;
        uint32_t* nsOct;
        uint32_t* woOct;
        uint32_t* dpduOct;
        float* albedoR;
        float* albedoG;
        float* albedoB;
        float* specR;
        float* specG;
        float* specB;
        float* roughU;
        float* roughV;
        float* metallic;
        float* clearcoat;
        uint32_t* matId;
        uint8_t* valid;
        uint32_t capacity;
    };

    View GetView() {
        return {px.Data(),      py.Data(),       pz.Data(),        errDist.Data(), ngOct.Data(),
                nsOct.Data(),   woOct.Data(),    dpduOct.Data(),   albedoR.Data(), albedoG.Data(),
                albedoB.Data(), specR.Data(),    specG.Data(),     specB.Data(),   roughU.Data(),
                roughV.Data(),  metallic.Data(), clearcoat.Data(), matId.Data(),   valid.Data(),
                capacity};
    }
};

struct DiReservoirBuffer {
    DeviceBuffer<uint32_t> lightTypeAndIdx;
    DeviceBuffer<uint32_t> packedUV;
    DeviceBuffer<float> weightSum; // holds W after normalization or interim wSum
    DeviceBuffer<float> targetPdf;
    DeviceBuffer<uint32_t> M;
    DeviceBuffer<uint32_t> chosenOrigSlot; // temp during spatial reuse: center + neighbors
    uint32_t capacity = 0u;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        lightTypeAndIdx.Resize(cap);
        packedUV.Resize(cap);
        weightSum.Resize(cap);
        targetPdf.Resize(cap);
        M.Resize(cap);
        chosenOrigSlot.Resize(cap);
        Zero();
    }

    void Zero() {
        lightTypeAndIdx.Zero();
        packedUV.Zero();
        weightSum.Zero();
        targetPdf.Zero();
        M.Zero();
        chosenOrigSlot.Zero();
    }

    void ZeroAsync(cudaStream_t stream) {
        lightTypeAndIdx.ZeroAsync(stream);
        packedUV.ZeroAsync(stream);
        weightSum.ZeroAsync(stream);
        targetPdf.ZeroAsync(stream);
        M.ZeroAsync(stream);
        chosenOrigSlot.ZeroAsync(stream);
    }

    struct View {
        uint32_t* lightTypeAndIdx;
        uint32_t* packedUV;
        float* weightSum;
        float* targetPdf;
        uint32_t* M;
        uint32_t* chosenOrigSlot;
        uint32_t capacity;
    };

    View GetView() {
        return {
            lightTypeAndIdx.Data(), packedUV.Data(), weightSum.Data(), targetPdf.Data(), M.Data(),
            chosenOrigSlot.Data(),  capacity};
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

PBRT_HD uint32_t PackUV16(float u, float v) {
    uint32_t iu = static_cast<uint32_t>(rintf(Clamp(u, 0.0f, 1.0f) * 65535.0f));
    uint32_t iv = static_cast<uint32_t>(rintf(Clamp(v, 0.0f, 1.0f) * 65535.0f));
    return (iu & 0xFFFFu) | ((iv & 0xFFFFu) << 16u);
}

PBRT_HD Vec2f UnpackUV16(uint32_t packed) {
    float u = static_cast<float>(packed & 0xFFFFu) * (1.0f / 65535.0f);
    float v = static_cast<float>((packed >> 16u) & 0xFFFFu) * (1.0f / 65535.0f);
    return {u, v};
}

PBRT_HD float LightCategoryProbRestir(const DeviceSceneView& scene) {
    int n = (scene.envMap.valid ? 1 : 0) + (scene.lightCount > 0u ? 1 : 0) +
            (scene.punctualLightCount > 0u ? 1 : 0);
    return (n > 0) ? (1.0f / static_cast<float>(n)) : 0.0f;
}

PBRT_HD bool ProjectWorldToPixelFloat(const GpuCamera& prevCam, const Point3f& p, uint32_t w,
                                      uint32_t h, float* outX, float* outY) {
    if (w == 0u || h == 0u) return false;
    auto cType = static_cast<CameraType>(prevCam.type);
    float sx = 0.0f;
    float sy = 0.0f;
    Vec3f d = p - prevCam.pos;
    if (cType == CameraType::kPerspective) {
        float z = Dot(d, prevCam.forward);
        if (z <= 1e-4f) return false;
        float invZ = 1.0f / z;
        float invTan = 1.0f / fmaxf(prevCam.tanHalfFov, 1e-6f);
        sx = (Dot(d, prevCam.right) * invZ) * invTan;
        sy = (Dot(d, prevCam.up) * invZ) * invTan;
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
    if (static_cast<CameraType>(prevCam.type) != CameraType::kPerspective) return false;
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

PBRT_D_NOINLINE float EvalReSTIRLightSample(const DeviceSceneView& scene,
                                            const PrimaryGBuffer::View& gb, uint32_t pix,
                                            uint32_t lightTypeAndIdx, uint32_t packedUV,
                                            Vec3f* outWi, Vec3f* outContrib, float* outTMax,
                                            Point3f* outShadowOrig) {
    *outContrib = Vec3f(0.0f);
    *outWi = Vec3f(0.0f, 1.0f, 0.0f);
    *outTMax = kInfinity;
    uint32_t lType = UnpackRestirLightType(lightTypeAndIdx);
    if (lType == kRestirLightNone || gb.valid[pix] == 0u) return 0.0f;

    Point3f p(gb.px[pix], gb.py[pix], gb.pz[pix]);
    float errDist = gb.errDist[pix];
    Normal3f ng = DecodeOctUnit(gb.ngOct[pix]);
    Normal3f ns = DecodeOctUnit(gb.nsOct[pix]);
    Vec3f wo = DecodeOctUnit(gb.woOct[pix]);

    if (Dot(ng, wo) < 0.0f) ng = -ng;
    if (Dot(ns, wo) < 0.0f) ns = -ns;

    uint32_t lIdx = UnpackRestirLightIdx(lightTypeAndIdx);
    Vec3f wi(0.0f);
    Vec3f rad(0.0f);
    float geomTerm = 1.0f;
    float tMax = kInfinity;
    Point3f shadowOrig(0.0f);

    if (lType == kRestirLightArea) {
        if (lIdx >= scene.lightCount) return 0.0f;
        const GpuAreaLight light = scene.lights[lIdx];
        Vec2f bary = UnpackUV16(packedUV);
        float b0 = bary.x;
        float b1 = bary.y;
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
#if defined(__CUDA_ARCH__)
        if (light.emissiveTexId >= 0 &&
            static_cast<uint32_t>(light.emissiveTexId) < scene.textureCount) {
            Vec2f uv = b0 * light.uv0 + b1 * light.uv1 + b2 * light.uv2;
            float4 emTex = tex2D<float4>(scene.textures[light.emissiveTexId], uv.x, uv.y);
            rad *= Vec3f(emTex.x, emTex.y, emTex.z);
        }
#endif
        geomTerm = (cosSurf * cosLight) / segLen2;
        tMax = segLen * 0.999f;
    } else if (lType == kRestirLightPunctual) {
        if (lIdx >= scene.punctualLightCount) return 0.0f;
        PunctualSampleResult ps =
            SamplePunctualLightDist(scene.punctualLights[lIdx], p, errDist, ng,
                                    UnpackUV16(packedUV), scene.textures, scene.textureCount);
        if (!ps.valid) return 0.0f;
        wi = ps.wi;
        rad = ps.radiance;
        float cosSurf = fabsf(Dot(ns, wi));
        if (cosSurf <= 0.0f) return 0.0f;
        geomTerm = cosSurf / fmaxf(ps.pdf, 1e-8f);
        tMax = ps.tMax;
        shadowOrig = ps.shadowOrig;
    } else if (lType == kRestirLightEnv) {
        if (!scene.envMap.valid) return 0.0f;
        wi = DecodeOctUnit(packedUV);
        float cosSurf = fabsf(Dot(ns, wi));
        if (cosSurf <= 0.0f) return 0.0f;
        rad = EvalEnvMap(scene.envMap, wi);
        geomTerm = cosSurf;
        tMax = kInfinity;
        shadowOrig = OffsetRayOriginDist(p, errDist, ng, wi);
    } else {
        return 0.0f;
    }

    if (Luminance(rad) <= 0.0f) return 0.0f;

    GpuMaterial mat = scene.materials[gb.matId[pix]];
    mat.albedo = Vec3f(gb.albedoR[pix], gb.albedoG[pix], gb.albedoB[pix]);
    mat.specular = Vec3f(gb.specR[pix], gb.specG[pix], gb.specB[pix]);
    mat.roughness = gb.roughU[pix];
    mat.roughnessV = gb.roughV[pix];
    mat.metallic = gb.metallic[pix];
    mat.clearcoat = gb.clearcoat[pix];

    Vec3f dpdu = DecodeOctUnit(gb.dpduOct[pix]);
    Frame frame = (fabsf(mat.roughness - mat.roughnessV) > 1e-4f) ? Frame::FromZAndTangent(ns, dpdu)
                                                                  : Frame::FromZ(ns);
    Vec3f woLocal = frame.ToLocal(wo);
    Vec3f wiLocal = frame.ToLocal(wi);
    Vec3f f = (static_cast<MaterialCategory>(mat.category) == MaterialCategory::kMatte)
                  ? EvalMatteBSDF(mat, woLocal, wiLocal, nullptr)
                  : EvalGlossyBSDF(mat, woLocal, wiLocal, nullptr);
    Vec3f contrib = f * rad * geomTerm;
    if (!IsFinite(contrib)) return 0.0f;
    float pHat = Luminance(contrib);
    if (pHat <= 0.0f) return 0.0f;

    *outWi = wi;
    *outContrib = contrib;
    *outTMax = tMax;
    *outShadowOrig = shadowOrig;
    return pHat;
}

} // namespace pbrt
