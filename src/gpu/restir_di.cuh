#pragma once

#include "accel/cwbvh_traversal.cuh"
#include "camera/gpu_camera.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "gpu/wavefront_queues.cuh"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "materials/closure.cuh"
#include "scene/device_scene_view.cuh"
#include "spectral/spectral_eval.cuh"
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
inline constexpr uint8_t kGbFlagHasTangent = 1u << 3u;
inline constexpr uint8_t kGbFlagFastDiffuse = 1u << 4u;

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
    DeviceBuffer<float4> posErr;
    DeviceBuffer<uint4> octFrames;
    DeviceBuffer<float4> betaLambda;
    DeviceBuffer<uint4> meta;
    DeviceBuffer<SurfaceClosure> closures;
    DeviceBuffer<float> betaW;
    DeviceBuffer<uint32_t> topMedMatId;
    DeviceBuffer<uint8_t> valid;
    uint32_t capacity = 0u;

    void FillTopMedAirSentinel() {
        static_assert(closure_detail::kAirMatSentinel == 0xFFFFFFFFu,
                      "kAirMatSentinel must be all-1 bits for 0xFF byte memset");
        if (topMedMatId.Size() > 0u) {
            CUDA_CHECK(cudaMemset(topMedMatId.Data(), 0xFF, topMedMatId.Size() * sizeof(uint32_t)));
        }
    }

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ResizeBuffers(cap, posErr, octFrames, betaLambda, meta, closures, valid);
        closures.ZeroAsync(nullptr);
        if (betaW.Size() > 0u) {
            betaW.Resize(cap);
            betaW.Zero();
            topMedMatId.Resize(cap);
            FillTopMedAirSentinel();
        }
        valid.Zero();
    }

    void EnsureSpectral(uint32_t cap) {
        uint32_t target = (cap > capacity) ? cap : capacity;
        if (target > 0u && betaW.Size() < target) {
            betaW.Resize(target);
            betaW.Zero();
        }
        if (target > 0u && topMedMatId.Size() < target) {
            topMedMatId.Resize(target);
            FillTopMedAirSentinel();
        }
    }

    void ZeroValidAsync(cudaStream_t stream) {
        if (capacity > 0u) valid.ZeroAsync(stream);
    }

    struct View {
        float4* posErr = nullptr;
        uint4* octFrames = nullptr;
        float4* betaLambda = nullptr;
        uint4* meta = nullptr;
        SurfaceClosure* closures = nullptr;
        float* betaW = nullptr;
        uint32_t* topMedMatId = nullptr;
        uint8_t* valid = nullptr;
        uint32_t capacity = 0u;
    };

    View GetView() {
        return {posErr.Data(), octFrames.Data(),   betaLambda.Data(), meta.Data(), closures.Data(),
                betaW.Data(),  topMedMatId.Data(), valid.Data(),      capacity};
    }
};

PBRT_HD uint4 PackPrimaryGbOctFrames(const Normal3f& ng, const Normal3f& ns, const Vec3f& wo,
                                     const Vec3f& dpdu) {
    return make_uint4(EncodeOctUnit(ng), EncodeOctUnit(ns), EncodeOctUnit(wo), EncodeOctUnit(dpdu));
}

PBRT_HD Normal3f UnpackGbNg(uint4 of) {
    return DecodeOctNormal(of.x);
}

PBRT_HD Normal3f UnpackGbNs(uint4 of) {
    return DecodeOctNormal(of.y);
}

PBRT_HD Vec3f UnpackGbWo(uint4 of) {
    return DecodeOctUnit(of.z);
}

PBRT_HD Vec3f UnpackGbDpdu(uint4 of) {
    return DecodeOctUnit(of.w);
}

PBRT_HD uint4 PackPrimaryGbMeta(float rayTime, float effRoughness, float metallic,
                                uint32_t sourceMatId) {
    return make_uint4(FloatToBits(rayTime), FloatToBits(effRoughness), FloatToBits(metallic),
                      sourceMatId);
}

PBRT_HD float UnpackGbRayTime(uint4 m) {
    return BitsToFloat(m.x);
}

PBRT_HD float UnpackGbEffRough(uint4 m) {
    return BitsToFloat(m.y);
}

PBRT_HD float UnpackGbMetallic(uint4 m) {
    return BitsToFloat(m.z);
}

PBRT_HD uint32_t UnpackGbSourceMatId(uint4 m) {
    return m.w;
}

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

struct RestirLightGeomEval {
    Vec3f wi;
    Vec3f rad;
    Vec3f lightTexScale;
    Point3f shadowOrig;
    float geomTerm;
    float tMax;
    int32_t lightSpdId;
};

struct RestirLightSampleEval {
    Vec3f wi;
    Vec3f contrib;
    Point3f shadowOrig;
    float tMax;
    float contribW;
};

PBRT_D void StoreClosureActiveContigDev(SurfaceClosure* __restrict__ dst,
                                        const SurfaceClosure* __restrict__ src) {
    uint4* __restrict__ dstVec = reinterpret_cast<uint4*>(dst);
    const uint4* __restrict__ srcVec = reinterpret_cast<const uint4*>(src);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (uint32_t k = 0u; k < kClosureHeaderUint4Count; ++k) {
        dstVec[k] = srcVec[k];
    }
    uint32_t rawLobes = static_cast<uint32_t>(src->lobeCount);
    uint32_t nLobes = (rawLobes < kMaxClosureLobes) ? rawLobes : kMaxClosureLobes;
    uint32_t lobeVecs = nLobes * kClosureLobeUint4Count;
    for (uint32_t k = 0u; k < lobeVecs; ++k) {
        dstVec[kClosureHeaderUint4Count + k] = srcVec[kClosureHeaderUint4Count + k];
    }
}

PBRT_D Vec3f EvalFastDiffuseClosureLobeRgb(const ClosureLobe& l0, Vec3f woLocal, Vec3f wiLocal) {
    if (woLocal.z <= 1e-6f || wiLocal.z <= 1e-6f || l0.weight <= 0.0f) return Vec3f(0.0f);
    if (l0.roughnessU <= 1e-4f) return l0.colorA * (l0.weight * kInvPi);
    return EvalEonDiffuse(l0.colorA, l0.roughnessU, woLocal, wiLocal) * l0.weight;
}

PBRT_D_NOINLINE float EvalReSTIRSpectralContribDev(const DeviceSceneView& scene,
                                                   const SurfaceClosure* __restrict__ cPtr,
                                                   uint32_t topMedMatId, Vec3f woLocal,
                                                   Vec3f wiLocal, float heroLambda, uint32_t lType,
                                                   const RestirLightGeomEval* __restrict__ lg,
                                                   RestirLightSampleEval* __restrict__ out) {
    SampledWavelengths sw{};
    ReconstructHeroWavelengths(heroLambda, &sw);
    ClosureSpectralContext sctx = MakeClosureSpectralContext(scene, topMedMatId);
    float4 f4 = EvalClosureOpaqueReflectSpectral4(*cPtr, woLocal, wiLocal, sw, sctx);
    float4 rad4 = EvalRgbOrSpd4Sw(scene, lg->rad, lg->lightSpdId, sw);
    if (lg->lightSpdId >= 0 && (lType == kRestirLightArea || lType == kRestirLightPunctual) &&
        (lg->lightTexScale.x != 1.0f || lg->lightTexScale.y != 1.0f ||
         lg->lightTexScale.z != 1.0f)) {
        rad4 = Mul4(rad4, EvalRgbOrSpd4Sw(scene, lg->lightTexScale, -1, sw));
    }
    float4 contrib4 = Scale4(Mul4(f4, rad4), lg->geomTerm);
    if (!IsFinite4(contrib4)) return 0.0f;
    float pHat = MeanActive4(contrib4, heroLambda);
    if (pHat <= 0.0f) return 0.0f;
    if (out != nullptr) {
        out->contrib = BetaVec3(contrib4);
        out->contribW = contrib4.w;
    }
    return pHat;
}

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
                                            uint32_t lightTypeAndIdx, float2 sampleUV,
                                            RestirLightSampleEval* __restrict__ out) {
    if (out != nullptr) {
        out->wi = Vec3f(0.0f, 1.0f, 0.0f);
        out->contrib = Vec3f(0.0f);
        out->tMax = kInfinity;
        out->contribW = 0.0f;
    }
    uint32_t lType = UnpackRestirLightType(lightTypeAndIdx);
    if (pix >= gb.capacity || gb.closures == nullptr) return 0.0f;
    uint8_t gbFlags = gb.valid[pix];
    if (lType == kRestirLightNone || (gbFlags & kGbFlagDiValid) == 0u) return 0.0f;

    float4 pe = gb.posErr[pix];
    uint4 of = gb.octFrames[pix];
    Point3f p(pe.x, pe.y, pe.z);
    float errDist = pe.w;
    Vec3f wo = UnpackGbWo(of);
    Normal3f ng = UnpackGbNg(of);
    Normal3f ns = UnpackGbNs(of);
    if (Dot(ng, wo) < 0.0f) ng = -ng;
    if (Dot(ns, wo) < 0.0f) ns = -ns;
    const SurfaceClosure& c = gb.closures[pix];
    uint8_t restirVisMask =
        ((gbFlags & kGbFlagFastDiffuse) != 0u) ? kVisDiffuse : ClosureNeeVisMaskFromFlags(c.flags);

    RestirLightGeomEval lg{};
    if (!EvalReSTIRLightGeomDev(scene, p, errDist, ng, ns, restirVisMask, lType,
                                UnpackRestirLightIdx(lightTypeAndIdx), sampleUV, &lg)) {
        return 0.0f;
    }

    if (out != nullptr) {
        out->wi = lg.wi;
        out->tMax = lg.tMax;
        out->shadowOrig = lg.shadowOrig;
    }

    float heroLambda = gb.betaLambda[pix].w;
    Frame frame = ((gbFlags & kGbFlagHasTangent) != 0u)
                      ? Frame::FromZAndTangent(ns, UnpackGbDpdu(of))
                      : Frame::FromZ(ns);
    Vec3f woLocal = frame.ToLocal(wo);
    Vec3f wiLocal = frame.ToLocal(lg.wi);
    if (heroLambda != 0.0f) {
        uint32_t topMed =
            (gb.topMedMatId != nullptr) ? gb.topMedMatId[pix] : closure_detail::kAirMatSentinel;
        return EvalReSTIRSpectralContribDev(scene, &c, topMed, woLocal, wiLocal, heroLambda, lType,
                                            &lg, out);
    }

    Vec3f f(0.0f);
    if ((gbFlags & kGbFlagFastDiffuse) != 0u) {
        f = EvalFastDiffuseClosureLobeRgb(c.lobes[0], woLocal, wiLocal);
    } else {
        ClosureEvalContext evalCtx{};
        evalCtx.sheenLtcLut = scene.sheenLtcLut;
        f = EvalClosureOpaqueReflectRgb(c, woLocal, wiLocal, evalCtx);
    }
    Vec3f contrib = f * lg.rad * lg.geomTerm;
    if (!IsFinite(contrib)) return 0.0f;
    float pHat = Luminance(contrib);
    if (pHat <= 0.0f) return 0.0f;

    if (out != nullptr) {
        out->contrib = contrib;
        out->contribW = 0.0f;
    }
    return pHat;
}

} // namespace pbrt
