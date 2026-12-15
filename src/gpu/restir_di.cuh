#pragma once

#include "accel/cwbvh_traversal.cuh"
#include "camera/gpu_camera.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "gpu/wavefront_queues.cuh"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "materials/bsdf_eval.cuh"
#include "scene/device_scene_view.cuh"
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

enum class RestirBounceFlags : uint32_t {
    kNone = 0u,
    kDi = 1u << 0u,
    kGi = 1u << 1u,
};

PBRT_HD constexpr RestirBounceFlags operator|(RestirBounceFlags a, RestirBounceFlags b) {
    return static_cast<RestirBounceFlags>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}

PBRT_HD constexpr bool HasRestirBounceFlag(RestirBounceFlags flags, RestirBounceFlags bit) {
    return (static_cast<uint32_t>(flags) & static_cast<uint32_t>(bit)) != 0u;
}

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
        ResizeBuffers(cap, posErr, octFrames, albedoRoughU, specRoughV, kEta, sheenIrid,
                      metalCoatTime, betaLambda, matId, valid);
        if (betaW.Size() > 0u) betaW.Resize(cap);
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
        ResizeBuffers(cap, lightTypeAndIdx, sampleUV, weightSum, targetPdf, M);
        Zero();
    }

    void Zero() {
        if (capacity == 0u) return;
        ZeroBuffers(lightTypeAndIdx, sampleUV, weightSum, targetPdf, M);
    }

    void ZeroAsync(cudaStream_t stream) {
        if (capacity == 0u) return;
        ZeroBuffersAsync(stream, lightTypeAndIdx, sampleUV, weightSum, targetPdf, M);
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

PBRT_HD float ComputeSceneDiag(const Vec3f& invDiag) {
    float dx = (invDiag.x > 1e-6f) ? (1.0f / invDiag.x) : 0.0f;
    float dy = (invDiag.y > 1e-6f) ? (1.0f / invDiag.y) : 0.0f;
    float dz = (invDiag.z > 1e-6f) ? (1.0f / invDiag.z) : 0.0f;
    return fmaxf(1.0f, sqrtf(dx * dx + dy * dy + dz * dz));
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

PBRT_D void LoadGBufferMaterial(const DeviceSceneView& scene, const PrimaryGBuffer::View& gb,
                                uint32_t pix, GpuMaterial* outMat, Point3f* outP, float* outErr,
                                Normal3f* outNg, Normal3f* outNs, Vec3f* outWo, Vec3f* outDpdu) {
    uint4 of = gb.octFrames[pix];
    float4 ar = gb.albedoRoughU[pix];
    float4 sr = gb.specRoughV[pix];
    float4 ke = gb.kEta[pix];
    float4 si = gb.sheenIrid[pix];
    float4 mc = gb.metalCoatTime[pix];

    if (outP != nullptr || outErr != nullptr) {
        float4 pe = gb.posErr[pix];
        if (outP != nullptr) *outP = Point3f(pe.x, pe.y, pe.z);
        if (outErr != nullptr) *outErr = pe.w;
    }
    Vec3f wo = DecodeOctUnit(of.z);
    if (outNg != nullptr) {
        Normal3f ng = DecodeOctNormal(of.x);
        if (Dot(ng, wo) < 0.0f) ng = -ng;
        *outNg = ng;
    }
    Normal3f ns = DecodeOctNormal(of.y);
    if (Dot(ns, wo) < 0.0f) ns = -ns;
    *outNs = ns;
    *outWo = wo;
    *outDpdu = DecodeOctUnit(of.w);

    *outMat = scene.materials[gb.matId[pix]];
    outMat->albedo = Vec3f(ar.x, ar.y, ar.z);
    outMat->roughness = ar.w;
    outMat->specular = Vec3f(sr.x, sr.y, sr.z);
    outMat->roughnessV = sr.w;
    outMat->k = Vec3f(ke.x, ke.y, ke.z);
    outMat->eta = ke.w;
    outMat->sheenColor = Vec3f(si.x, si.y, si.z);
    outMat->iridescence = si.w;
    outMat->metallic = mc.x;
    outMat->clearcoat = mc.y;
    outMat->clearcoatRoughness = mc.z;
}

PBRT_D_NOINLINE float EvalReSTIRSpectralContribDev(const DeviceSceneView& scene,
                                                   const GpuMaterial& mat, uint32_t matId,
                                                   Vec3f woLocal, Vec3f wiLocal, float heroLambda,
                                                   Vec3f rad, int32_t lightSpdId, uint32_t lType,
                                                   Vec3f lightTexScale, float geomTerm,
                                                   float4* __restrict__ outContrib4) {
    SampledWavelengths sw = ReconstructHeroWavelengths(heroLambda);
    float4 f4 = EvalMaterialBsdfSpectral4<BsdfCategoryMode::kMatteOrGlossy>(
        scene, mat, matId, woLocal, wiLocal, heroLambda, 0u, 1.0f, mat.eta, kAirSpectralMediumIds,
        true, nullptr);
    float4 rad4 = EvalRgbOrSpd4Sw(scene, rad, lightSpdId, sw);
    if (lightSpdId >= 0 && (lType == kRestirLightArea || lType == kRestirLightPunctual) &&
        (lightTexScale.x != 1.0f || lightTexScale.y != 1.0f || lightTexScale.z != 1.0f)) {
        rad4 = Mul4(rad4, EvalRgbOrSpd4Sw(scene, lightTexScale, -1, sw));
    }
    float4 contrib4 = Scale4(Mul4(f4, rad4), geomTerm);
    if (!IsFinite4(contrib4)) return 0.0f;
    float pHat = MeanActive4(contrib4, heroLambda);
    if (pHat <= 0.0f) return 0.0f;
    *outContrib4 = contrib4;
    return pHat;
}

struct RestirLightGeomEval {
    Vec3f wi;
    Vec3f rad;
    Vec3f lightTexScale;
    Point3f shadowOrig;
    float geomTerm;
    float tMax;
    int32_t lightSpdId;
};

PBRT_D_NOINLINE bool EvalReSTIRLightGeomDev(const DeviceSceneView& scene, Point3f p, float errDist,
                                            Normal3f ng, Normal3f ns, uint8_t restirVisMask,
                                            uint32_t lType, uint32_t lIdx, float2 sampleUV,
                                            RestirLightGeomEval* __restrict__ out) {
    Vec3f wi(0.0f);
    Vec3f rad(0.0f);
    int32_t lightSpdId = -1;
    Vec3f lightTexScale(1.0f);
    float geomTerm = 1.0f;
    float tMax = kInfinity;
    Point3f shadowOrig(0.0f);

    if (lType == kRestirLightArea) {
        if (lIdx >= scene.lightCount) return false;
        if (!IsAreaLightVisible(scene.passRes, lIdx, restirVisMask)) return false;
        const GpuAreaLight& light = scene.lights[lIdx];
        float b0 = sampleUV.x;
        float b1 = sampleUV.y;
        float b2 = fmaxf(0.0f, 1.0f - b0 - b1);
        Point3f lp = b0 * light.v0 + b1 * light.v1 + b2 * light.v2;
        Vec3f toL = lp - p;
        float d2 = LengthSquared(toL);
        if (d2 <= 1e-10f) return false;
        Vec3f dirEst = toL / sqrtf(d2);
        shadowOrig = OffsetRayOriginDist(p, errDist, ng, dirEst);
        Vec3f seg = lp - shadowOrig;
        float segLen2 = LengthSquared(seg);
        if (segLen2 <= 1e-10f) return false;
        float segLen = sqrtf(segLen2);
        wi = seg / segLen;
        float dotLight = Dot(light.normal, -wi);
        float cosLight = light.IsDoubleSided() ? fabsf(dotLight) : dotLight;
        if (cosLight <= 0.0f) return false;
        float cosSurf = fabsf(Dot(ns, wi));
        if (cosSurf <= 0.0f) return false;

        rad = light.radiance;
        lightSpdId = light.spdId;
#if defined(__CUDA_ARCH__)
        if (light.emissiveTexId >= 0 &&
            static_cast<uint32_t>(light.emissiveTexId) < scene.textureCount) {
            Vec2f uv = b0 * light.uv0 + b1 * light.uv1 + b2 * light.uv2;
            int32_t emId = light.emissiveTexId;
            if (scene.texExtRes != nullptr && scene.texExtRes->hasUdim != 0u) {
                UdimSampleCoord uc = ResolveUdimTexIdDev(scene.texExtRes, emId, uv.x, uv.y);
                emId = uc.texId;
                uv.x = uc.u;
                uv.y = uc.v;
            }
            if (emId >= 0 && static_cast<uint32_t>(emId) < scene.textureCount) {
                float4 emTex = tex2D<float4>(scene.textures[emId], uv.x, uv.y);
                lightTexScale = Vec3f(emTex.x, emTex.y, emTex.z);
            } else {
                lightTexScale = Vec3f(0.0f);
            }
            rad *= lightTexScale;
        }
#endif
        geomTerm = (cosSurf * cosLight) / segLen2;
        tMax = segLen * 0.999f;
    } else if (lType == kRestirLightPunctual) {
        if (lIdx >= scene.punctualLightCount) return false;
        if (!IsPunctualLightVisible(scene.passRes, lIdx, restirVisMask)) return false;
        PunctualSampleResult ps = SamplePunctualLightDist(scene.punctualLights[lIdx], p, errDist,
                                                          ng, Vec2f(sampleUV.x, sampleUV.y),
                                                          scene.textures, scene.textureCount);
        if (!ps.valid) return false;
        wi = ps.wi;
        rad = ps.radiance;
        lightTexScale = ps.profileScale;
        lightSpdId = scene.punctualLights[lIdx].spdId;
        float cosSurf = fabsf(Dot(ns, wi));
        if (cosSurf <= 0.0f) return false;
        geomTerm = cosSurf / fmaxf(ps.pdf, 1e-8f);
        tMax = ps.tMax;
        shadowOrig = ps.shadowOrig;
    } else if (lType == kRestirLightEnv) {
        wi = DecodeOctUnitFloat2(sampleUV);
        float cosSurf = fabsf(Dot(ns, wi));
        if (cosSurf <= 0.0f) return false;
        if (lIdx == 1u) {
            if (scene.sunDisk == nullptr || scene.sunDisk->enabled == 0u ||
                !IsInfiniteLightVisible(scene.passRes, 0u, restirVisMask)) {
                return false;
            }
            rad = EvalSunDiskRadiance(*scene.sunDisk, wi);
        } else {
            if (scene.infiniteLightCount == 0u || scene.infiniteLights == nullptr) return false;
            if (scene.passRes != nullptr &&
                (scene.passRes->passFlags & kPassFlagHasLightVis) != 0u) {
                rad = Vec3f(0.0f);
                for (uint32_t k = 0u; k < scene.infiniteLightCount; ++k) {
                    if (IsInfiniteLightVisible(scene.passRes, k, restirVisMask)) {
                        rad += EvalSingleInfiniteLight(scene.infiniteLights[k], wi);
                    }
                }
            } else {
                rad = EvalAllInfiniteLightsList(scene.infiniteLights, scene.infiniteLightCount, wi);
            }
        }
        geomTerm = cosSurf;
        tMax = kInfinity;
        shadowOrig = OffsetRayOriginDist(p, errDist, ng, wi);
    } else {
        return false;
    }

    if (Luminance(rad) <= 0.0f && lightSpdId < 0) return false;
    out->wi = wi;
    out->rad = rad;
    out->lightTexScale = lightTexScale;
    out->shadowOrig = shadowOrig;
    out->geomTerm = geomTerm;
    out->tMax = tMax;
    out->lightSpdId = lightSpdId;
    return true;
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

    float4 pe = gb.posErr[pix];
    uint4 of = gb.octFrames[pix];
    Point3f p(pe.x, pe.y, pe.z);
    Normal3f ng = DecodeOctNormal(of.x);
    Normal3f ns = DecodeOctNormal(of.y);
    uint32_t matId = gb.matId[pix];
    uint8_t restirVisMask =
        (static_cast<MaterialCategory>(scene.materials[matId].category) == MaterialCategory::kMatte)
            ? kVisDiffuse
            : static_cast<uint8_t>(kVisDiffuse | kVisGlossy);

    RestirLightGeomEval lg{};
    if (!EvalReSTIRLightGeomDev(scene, p, pe.w, ng, ns, restirVisMask, lType,
                                UnpackRestirLightIdx(lightTypeAndIdx), sampleUV, &lg)) {
        return 0.0f;
    }

    Vec3f wo(0.0f, 1.0f, 0.0f);
    Vec3f dpdu(1.0f, 0.0f, 0.0f);
    GpuMaterial mat{};
    LoadGBufferMaterial(scene, gb, pix, &mat, nullptr, nullptr, nullptr, &ns, &wo, &dpdu);

    float heroLambda = gb.betaLambda[pix].w;
    Frame frame = (fabsf(mat.roughness - mat.roughnessV) > 1e-4f) ? Frame::FromZAndTangent(ns, dpdu)
                                                                  : Frame::FromZ(ns);
    Vec3f woLocal = frame.ToLocal(wo);
    Vec3f wiLocal = frame.ToLocal(lg.wi);
    if (heroLambda != 0.0f) {
        float4 contrib4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float pHat = EvalReSTIRSpectralContribDev(scene, mat, matId, woLocal, wiLocal, heroLambda,
                                                  lg.rad, lg.lightSpdId, lType, lg.lightTexScale,
                                                  lg.geomTerm, &contrib4);
        if (pHat <= 0.0f) return 0.0f;
        *outWi = lg.wi;
        *outContrib = BetaVec3(contrib4);
        if (outContrib4 != nullptr) *outContrib4 = contrib4;
        *outTMax = lg.tMax;
        *outShadowOrig = lg.shadowOrig;
        return pHat;
    }

    const GpuMaterialExt* matExt =
        (scene.materialExt != nullptr && (mat.flags & kMatFlagHasExt) != 0u)
            ? &scene.materialExt[matId]
            : nullptr;
    Vec3f f = (static_cast<MaterialCategory>(mat.category) == MaterialCategory::kMatte)
                  ? EvalMatteBSDF(mat, woLocal, wiLocal, nullptr)
                  : EvalGlossyBSDF(mat, woLocal, wiLocal, nullptr, matExt, scene.sheenLtcLut);
    Vec3f contrib = f * lg.rad * lg.geomTerm;
    if (!IsFinite(contrib)) return 0.0f;
    float pHat = Luminance(contrib);
    if (pHat <= 0.0f) return 0.0f;

    *outWi = lg.wi;
    *outContrib = contrib;
    if (outContrib4 != nullptr) *outContrib4 = make_float4(contrib.x, contrib.y, contrib.z, 0.0f);
    *outTMax = lg.tMax;
    *outShadowOrig = lg.shadowOrig;
    return pHat;
}

} // namespace pbrt
