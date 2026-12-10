#include "gpu/wavefront_common.cuh"
#include "gpu/wavefront_hit_shade.cuh"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "materials/bsdf_eval.cuh"
#include "materials/hair_bsdf.cuh"
#include "materials/layered_bsdf.cuh"
#include "materials/sss.cuh"
#include "media/medium.cuh"
#include "sampling/sampler.cuh"
#include "spectral/spectral_bsdf.cuh"

namespace pbrt {
namespace kernels {

__device__ __noinline__ void
ResolveLayeredBottomMaterial(const DeviceSceneView& scene, const GpuMaterial& topMat,
                             const Vec2f& uv, float footprint, const Normal3f& ns,
                             uint32_t* botIdOut, GpuMaterial* botMatOut, GpuMaterialExt* botExtOut,
                             bool* botHasExtOut) {
    uint32_t botId = (scene.materials != nullptr && topMat.layerBottomMatId != 0xFFFFFFFFu)
                         ? topMat.layerBottomMatId
                         : 0xFFFFFFFFu;
    GpuMaterial bm =
        (botId != 0xFFFFFFFFu) ? scene.materials[botId] : MakeMatteMaterial(topMat.albedo);
    const GpuMaterialExt* bExtPtr =
        (botId != 0xFFFFFFFFu && scene.materialExt != nullptr && (bm.flags & kMatFlagHasExt) != 0u)
            ? &scene.materialExt[botId]
            : nullptr;
    if (bExtPtr != nullptr) {
        *botExtOut = *bExtPtr;
    }
    if (scene.textureCount > 0u) {
        if (bm.albedoTexId >= 0 && static_cast<uint32_t>(bm.albedoTexId) < scene.textureCount) {
            float4 t = SampleTexLodDev(scene, bm.albedoTexId, uv.x, uv.y, footprint);
            bm.albedo *= Vec3f(t.x, t.y, t.z);
            if (static_cast<MaterialType>(bm.type) == MaterialType::kTranslucent) {
                bm.k *= Vec3f(t.x, t.y, t.z);
            }
        }
        if (bm.specularTexId >= 0 && static_cast<uint32_t>(bm.specularTexId) < scene.textureCount) {
            float4 t = SampleTexLodDev(scene, bm.specularTexId, uv.x, uv.y, footprint);
            bm.specular *= Vec3f(t.x, t.y, t.z);
        }
        if (bm.roughMetalTexId >= 0 &&
            static_cast<uint32_t>(bm.roughMetalTexId) < scene.textureCount) {
            float4 rm = SampleTexLodDev(scene, bm.roughMetalTexId, uv.x, uv.y, footprint);
            if ((bm.flags & kMatFlagAnisoRoughTex) != 0u) {
                bm.roughness = fmaxf(0.02f, bm.roughness * rm.y);
                bm.roughnessV = fmaxf(0.02f, bm.roughnessV * rm.x);
            } else {
                bm.roughness = fmaxf(0.02f, bm.roughness * rm.y);
                bm.roughnessV = fmaxf(0.02f, bm.roughnessV * rm.y);
                bm.metallic = Clamp(bm.metallic * rm.z, 0.0f, 1.0f);
            }
        }
        if (bExtPtr != nullptr) {
            ApplyMaterialExtTextures(scene, bExtPtr, uv, footprint, ns, &bm, nullptr, botExtOut);
        }
    }
    *botIdOut = botId;
    *botMatOut = bm;
    *botHasExtOut = (bExtPtr != nullptr);
}

struct LayeredNeeSample {
    Vec3f wi;
    Vec3f rad;
    Point3f shadowOrig;
    float pdf;
    float tMax;
    int32_t spdId;
    bool isDelta;
};

__device__ __noinline__ void ResolveLayeredTopTextures(const DeviceSceneView& scene, uint32_t matId,
                                                       uint32_t matIdFlags, const Vec2f& uv,
                                                       float footprint, const Normal3f& ng,
                                                       GpuMaterial* matOut, Normal3f* nsInOut,
                                                       uint32_t* dpduOctInOut) {
    GpuMaterial mat = scene.materials[matId];
    const GpuMaterialExt* matExtPtr =
        (scene.materialExt != nullptr && (mat.flags & kMatFlagHasExt) != 0u)
            ? &scene.materialExt[matId]
            : nullptr;
    bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
    if (scene.textureCount > 0u) {
        if (mat.normalTexId >= 0 || mat.bumpTexId >= 0 ||
            (matExtPtr != nullptr && matExtPtr->coatNormalTexId >= 0)) {
            ApplySurfaceNormalAndBump(scene, mat, matExtPtr, matIdFlags, uv, footprint, ng,
                                      *dpduOctInOut, nsInOut);
        }
        if (mat.roughMetalTexId >= 0 &&
            static_cast<uint32_t>(mat.roughMetalTexId) < scene.textureCount) {
            float4 rm = SampleTexLodDev(scene, mat.roughMetalTexId, uv.x, uv.y, footprint);
            if ((mat.flags & kMatFlagAnisoRoughTex) != 0u) {
                mat.roughness = fmaxf(0.02f, mat.roughness * rm.y);
                mat.roughnessV = fmaxf(0.02f, mat.roughnessV * rm.x);
            } else {
                mat.roughness = fmaxf(0.02f, mat.roughness * rm.y);
                mat.roughnessV = fmaxf(0.02f, mat.roughnessV * rm.y);
            }
        }
        if (matExtPtr != nullptr) {
            ApplyMaterialExtTextures(scene, matExtPtr, uv, footprint, *nsInOut, &mat,
                                     hasTangent ? dpduOctInOut : nullptr, nullptr);
        }
    }
    *matOut = mat;
}

__device__ __noinline__ bool SampleLayeredNeeLight(const DeviceSceneView& scene, const Point3f& p,
                                                   float errDist, const Vec3f& wo,
                                                   const Normal3f& ng, const Normal3f& ns,
                                                   bool layeredTransGlass, bool botIsTranslucent,
                                                   uint32_t sampleKey, uint32_t basePair,
                                                   uint32_t seed, uint32_t samplerCfg,
                                                   LayeredNeeSample* out) {
    bool hasArea = (scene.lightCount > 0u);
    bool hasEnv = scene.envMap.valid;
    bool hasPunctual = (scene.punctualLightCount > 0u);
    if (!hasArea && !hasEnv && !hasPunctual) return false;

    Vec2f uLightPos = SampleQmc2D(sampleKey, basePair, seed, samplerCfg);
    float uLightPick = SampleQmc1D(sampleKey, basePair * 2u + 2u, seed, samplerCfg);
    float pCat = LightCategoryProb(scene);
    float pEnv = hasEnv ? pCat : 0.0f;
    float pArea = hasArea ? pCat : 0.0f;
    float pPunct = hasPunctual ? pCat : 0.0f;

    out->spdId = -1;
    out->isDelta = false;
    out->tMax = kInfinity;

    if (hasEnv && uLightPick < pEnv) {
        EnvMapSample es = SampleEnvMap(scene.envMap, uLightPos);
        float lightPdf = es.pdf * pEnv;
        if (es.valid && lightPdf > 1e-6f) {
            out->wi = es.wi;
            out->rad = es.radiance;
            out->pdf = lightPdf;
            out->shadowOrig = OffsetRayOriginDist(p, errDist, ng, es.wi);
            return true;
        }
        return false;
    }
    if (hasArea && uLightPick < (pEnv + pArea)) {
        float uArea = Clamp((uLightPick - pEnv) / fmaxf(pArea, 1e-6f), 0.0f, 0.999999f);
        Normal3f nRef = layeredTransGlass ? FaceForward(ns, wo) : ns;
        Point3f bvhOrig = OffsetRayOriginDist(p, errDist, ng, nRef);
        bool twoSidedCull = !layeredTransGlass && !botIsTranslucent;
        LightSampleResult ls = SampleLightBVH(scene.lightNodes, scene.lights, scene.lightNodeCount,
                                              bvhOrig, nRef, twoSidedCull, uArea, uLightPos);
        float lightPdf = ls.areaPdf * pArea;
        if (ls.valid && lightPdf > 1e-6f) {
            Vec3f toLight = ls.lightPoint - bvhOrig;
            float dist = Length(toLight);
            if (dist > 1e-4f) {
                Point3f shadowOrig = OffsetRayOriginDist(p, errDist, ng, toLight / dist);
                Vec3f seg = ls.lightPoint - shadowOrig;
                float segLen = Length(seg);
                if (segLen > 1e-4f) {
                    Vec3f rad = ls.radiance;
                    if (ls.emissiveTexId >= 0 &&
                        static_cast<uint32_t>(ls.emissiveTexId) < scene.textureCount) {
                        float4 emTex =
                            tex2D<float4>(scene.textures[ls.emissiveTexId], ls.uv.x, ls.uv.y);
                        rad *= Vec3f(emTex.x, emTex.y, emTex.z);
                    }
                    if (Luminance(rad) > 0.0f || scene.lights[ls.lightIdx].spdId >= 0) {
                        out->wi = seg / segLen;
                        out->rad = rad;
                        out->spdId = scene.lights[ls.lightIdx].spdId;
                        out->pdf = lightPdf;
                        out->tMax = segLen * 0.999f;
                        out->shadowOrig = shadowOrig;
                        return true;
                    }
                }
            }
        }
        return false;
    }
    if (hasPunctual) {
        float uPunct = Clamp((uLightPick - pEnv - pArea) / fmaxf(pPunct, 1e-6f), 0.0f, 0.999999f);
        uint32_t pIdx =
            static_cast<uint32_t>(uPunct * static_cast<float>(scene.punctualLightCount));
        if (pIdx >= scene.punctualLightCount) pIdx = scene.punctualLightCount - 1u;
        PunctualSampleResult ps =
            SamplePunctualLightDist(scene.punctualLights[pIdx], p, errDist, ng, uLightPos,
                                    scene.textures, scene.textureCount);
        if (ps.valid) {
            out->isDelta = true;
            out->wi = ps.wi;
            out->rad = ps.radiance;
            out->spdId = scene.punctualLights[pIdx].spdId;
            out->pdf =
                (pPunct / static_cast<float>(scene.punctualLightCount)) * fmaxf(ps.pdf, 1e-8f);
            out->tMax = ps.tMax;
            out->shadowOrig = ps.shadowOrig;
            return true;
        }
    }
    return false;
}

template <bool kSpectral>
__global__ __launch_bounds__(128, 2) void EvalLayeredNeeKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    float indirectClamp, ShadowRayQueue::View shadowQ, FilmBuffer::View film) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t matIdFlags = q.matIdFlags[i];
        uint32_t matId = matIdFlags & kMatIdMask;
        if (static_cast<MaterialType>(scene.materials[matId].type) != MaterialType::kLayered) {
            continue;
        }

        uint32_t pix = q.pixelIdx[i];
        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctUnit(q.ngOct[i]);
        Normal3f ns = DecodeOctUnit(q.nsOct[i]);
        Vec2f uv(q.uvX[i], q.uvY[i]);
        float footprint = (q.coneFootprint != nullptr) ? q.coneFootprint[i] : 0.0f;
        bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
        uint32_t dpduOct = hasTangent ? q.dpduOct[i] : 0u;

        GpuMaterial mat{};
        ResolveLayeredTopTextures(scene, matId, matIdFlags, uv, footprint, ng, &mat, &ns, &dpduOct);

        uint32_t botId = 0xFFFFFFFFu;
        GpuMaterial botMat{};
        GpuMaterialExt botExt{};
        bool botHasExt = false;
        ResolveLayeredBottomMaterial(scene, mat, uv, footprint, ns, &botId, &botMat, &botExt,
                                     &botHasExt);
        bool botIsTranslucent =
            (static_cast<MaterialType>(botMat.type) == MaterialType::kTranslucent);
        ApplyVertexColorModulation(q, i, &botMat, botIsTranslucent);

        if ((matIdFlags & kMatFlagPrimaryAov) != 0u) {
            Vec3f alb = ClampVec(botMat.albedo, 0.0f, 1.0f);
            Normal3f nVis = FaceForward(ns, wo);
            film.albedoR[pix] += alb.x;
            film.albedoG[pix] += alb.y;
            film.albedoB[pix] += alb.z;
            film.normalX[pix] += nVis.x;
            film.normalY[pix] += nVis.y;
            film.normalZ[pix] += nVis.z;
            if (film.roughAccum != nullptr) film.roughAccum[pix] += mat.roughness;
            if (film.metalAccum != nullptr) film.metalAccum[pix] += botMat.metallic;
        }

        bool layeredTransGlass = (static_cast<MaterialType>(botMat.type) == MaterialType::kGlass);
        if (!layeredTransGlass) {
            if ((mat.flags & kMatFlagSingleSided) != 0u && !botIsTranslucent &&
                Dot(ng, wo) < 0.0f) {
                continue;
            }
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        } else {
            if (Dot(ng, ns) < 0.0f) ns = -ns;
        }

        uint32_t basePair = 4u + depth * 8u;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);

        LayeredNeeSample nee{};
        if (!SampleLayeredNeeLight(scene, p, errDist, wo, ng, ns, layeredTransGlass,
                                   botIsTranslucent, sampleKey, basePair, seed, film.samplerCfg,
                                   &nee)) {
            continue;
        }

        float cosSurf = fabsf(Dot(ns, nee.wi));
        if (cosSurf <= 0.0f) continue;

        float cosSt = cosSurf * ((!layeredTransGlass && !botIsTranslucent && Dot(ns, nee.wi) > 0.0f)
                                     ? ShadowTerminatorTerm(ng, ns, nee.wi)
                                     : 1.0f);
        Frame frame =
            hasTangent ? Frame::FromZAndTangent(ns, DecodeOctUnit(dpduOct)) : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);
        Vec3f wiLocal = frame.ToLocal(nee.wi);

        uint64_t mediumStack = (q.mediumStack != nullptr) ? q.mediumStack[i] : kEmptyMediumStack;
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);

        uint32_t layerSeed = HashCombine(seed, sampleIdx * 0x9E3779B9u + 0x7F4A7C15u);
        if constexpr (kSpectral) {
            float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
            float4 beta4 = MakeBeta4(beta, betaW);
            const GpuMaterial* specBotPtr = &botMat;
            if (static_cast<MaterialType>(botMat.type) == MaterialType::kLayered) {
                specBotPtr = ResolveLayeredInnerBottomPtr(botMat, scene.materials, &botMat);
            }
            LayeredSpecCall call{&scene,
                                 &mat,
                                 matId,
                                 specBotPtr,
                                 botId,
                                 botHasExt ? &botExt : nullptr,
                                 heroLambda,
                                 layerSeed,
                                 mediumStack,
                                 kDefaultLayeredSamples,
                                 kDefaultLayeredMaxDepth};
            SpectralBsdfEval lr = EvalLayeredBsdfSpectral4Impl(&call, woLocal, wiLocal);
            if ((nee.isDelta || lr.pdf > 1e-6f) && MaxComponent4(lr.f4) > 0.0f) {
                float misW = nee.isDelta ? 1.0f : PowerHeuristic(1, nee.pdf, 1, lr.pdf);
                float4 rad4 = EvalRgbOrSpd4(scene, nee.rad, nee.spdId, heroLambda);
                float4 ld4 = Scale4(Mul4(Mul4(beta4, lr.f4), rad4), cosSt * misW / nee.pdf);
                if (depth > 0u) ld4 = ClampRadiance4(ld4, indirectClamp);
                if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
                    uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                    PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), BetaVec3(ld4),
                                  shadowPix, rayTime, heroLambda, ld4.w);
                }
            }
        } else {
            if (static_cast<MaterialType>(botMat.type) == MaterialType::kLayered) {
                continue;
            }
            float eta1 = ResolveIncidentEtaFast(mediumStack, scene.materials);
            LayeredEvalCtx lctx{&mat,
                                &botMat,
                                botHasExt ? &botExt : nullptr,
                                scene.dielectricELut,
                                scene.dielectricEAvgLut,
                                scene.sheenLtcLut,
                                nullptr,
                                eta1,
                                kDefaultLayeredSamples,
                                kDefaultLayeredMaxDepth};
            float4 lr = EvalLayeredLevel0(&lctx, woLocal, wiLocal, layerSeed);
            Vec3f f(lr.x, lr.y, lr.z);
            float bsdfPdf = lr.w;
            if ((nee.isDelta || bsdfPdf > 1e-6f) && Luminance(f) > 0.0f) {
                float misW = nee.isDelta ? 1.0f : PowerHeuristic(1, nee.pdf, 1, bsdfPdf);
                Vec3f ld = beta * f * nee.rad * (cosSt * misW / nee.pdf);
                if (depth > 0u) ld = ClampRadiance(ld, indirectClamp);
                if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                    uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                    PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), ld, shadowPix,
                                  rayTime, heroLambda);
                }
            }
        }
    }
}

__global__ __launch_bounds__(128, 2) void EvalLayeredStackedNeeKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    float indirectClamp, ShadowRayQueue::View shadowQ, uint32_t activeWidth, uint32_t samplerCfg) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t matIdFlags = q.matIdFlags[i];
        uint32_t matId = matIdFlags & kMatIdMask;
        const GpuMaterial& topRef = scene.materials[matId];
        if (static_cast<MaterialType>(topRef.type) != MaterialType::kLayered) continue;
        if (topRef.layerBottomMatId == 0xFFFFFFFFu) continue;
        const GpuMaterial& botRef = scene.materials[topRef.layerBottomMatId];
        if (static_cast<MaterialType>(botRef.type) != MaterialType::kLayered) continue;

        uint32_t pix = q.pixelIdx[i];
        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctUnit(q.ngOct[i]);
        Normal3f ns = DecodeOctUnit(q.nsOct[i]);
        if (Dot(ng, wo) < 0.0f) ng = -ng;
        if (Dot(ns, wo) < 0.0f) ns = -ns;

        uint32_t basePair = 4u + depth * 8u;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);

        LayeredNeeSample nee{};
        if (!SampleLayeredNeeLight(scene, p, errDist, wo, ng, ns, false, false, sampleKey, basePair,
                                   seed, samplerCfg, &nee)) {
            continue;
        }
        float cosSurf = fabsf(Dot(ns, nee.wi));
        if (cosSurf <= 0.0f) continue;

        float cosSt =
            cosSurf * ((Dot(ns, nee.wi) > 0.0f) ? ShadowTerminatorTerm(ng, ns, nee.wi) : 1.0f);
        Frame frame = Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);
        Vec3f wiLocal = frame.ToLocal(nee.wi);

        uint64_t mediumStack = (q.mediumStack != nullptr) ? q.mediumStack[i] : kEmptyMediumStack;
        float eta1 = ResolveIncidentEtaFast(mediumStack, scene.materials);
        GpuMaterial innerFallback{};
        const GpuMaterial* innerPtr =
            ResolveLayeredInnerBottomPtr(botRef, scene.materials, &innerFallback);
        LayeredEvalCtx lctx{
            &topRef,           &botRef,  nullptr, scene.dielectricELut,   scene.dielectricEAvgLut,
            scene.sheenLtcLut, innerPtr, eta1,    kDefaultLayeredSamples, kDefaultLayeredMaxDepth};
        uint32_t layerSeed = HashCombine(seed, sampleIdx * 0x9E3779B9u + 0x7F4A7C15u);
        float4 lr = EvalLayeredLevel1(&lctx, woLocal, wiLocal, layerSeed);
        Vec3f f(lr.x, lr.y, lr.z);
        float bsdfPdf = lr.w;
        if ((nee.isDelta || bsdfPdf > 1e-6f) && Luminance(f) > 0.0f) {
            float misW = nee.isDelta ? 1.0f : PowerHeuristic(1, nee.pdf, 1, bsdfPdf);
            Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
            Vec3f ld = beta * f * nee.rad * (cosSt * misW / nee.pdf);
            if (depth > 0u) ld = ClampRadiance(ld, indirectClamp);
            if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
                float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
                uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), ld, shadowPix,
                              rayTime, heroLambda);
            }
        }
    }
}

template <bool kSpectral>
__global__ __launch_bounds__(128, 2) void SampleLayeredBounceKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, RayQueue::View nextRays, uint32_t activeWidth,
    uint32_t samplerCfg) {
    if (static_cast<int>(depth) + 1 >= maxDepth) return;
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t matIdFlags = q.matIdFlags[i];
        uint32_t matId = matIdFlags & kMatIdMask;
        if (static_cast<MaterialType>(scene.materials[matId].type) != MaterialType::kLayered) {
            continue;
        }

        uint32_t pix = q.pixelIdx[i];
        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctUnit(q.ngOct[i]);
        Normal3f ns = DecodeOctUnit(q.nsOct[i]);
        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
        Vec2f uv(q.uvX[i], q.uvY[i]);
        GpuMaterial mat = scene.materials[matId];
        uint64_t mediumStack = (q.mediumStack != nullptr) ? q.mediumStack[i] : kEmptyMediumStack;
        float coneWidth = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
        float coneSpread = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
        float footprint = (q.coneFootprint != nullptr) ? q.coneFootprint[i] : 0.0f;
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
        float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
        float4 beta4 = MakeBeta4(beta, betaW);

        uint32_t basePair = 4u + depth * 8u;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);

        const GpuMaterialExt* matExtPtr =
            (scene.materialExt != nullptr && (mat.flags & kMatFlagHasExt) != 0u)
                ? &scene.materialExt[matId]
                : nullptr;
        bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
        uint32_t dpduOct = hasTangent ? q.dpduOct[i] : 0u;

        if (scene.textureCount > 0u) {
            if (mat.normalTexId >= 0 || mat.bumpTexId >= 0 ||
                (matExtPtr != nullptr && matExtPtr->coatNormalTexId >= 0)) {
                ApplySurfaceNormalAndBump(scene, mat, matExtPtr, matIdFlags, uv, footprint, ng,
                                          dpduOct, &ns);
            }
            if (mat.roughMetalTexId >= 0 &&
                static_cast<uint32_t>(mat.roughMetalTexId) < scene.textureCount) {
                float4 rm = SampleTexLodDev(scene, mat.roughMetalTexId, uv.x, uv.y, footprint);
                if ((mat.flags & kMatFlagAnisoRoughTex) != 0u) {
                    mat.roughness = fmaxf(0.02f, mat.roughness * rm.y);
                    mat.roughnessV = fmaxf(0.02f, mat.roughnessV * rm.x);
                } else {
                    mat.roughness = fmaxf(0.02f, mat.roughness * rm.y);
                    mat.roughnessV = fmaxf(0.02f, mat.roughnessV * rm.y);
                }
            }
            if (matExtPtr != nullptr) {
                ApplyMaterialExtTextures(scene, matExtPtr, uv, footprint, ns, &mat,
                                         hasTangent ? &dpduOct : nullptr, nullptr);
            }
        }

        uint32_t botId = 0xFFFFFFFFu;
        GpuMaterial botMat{};
        GpuMaterialExt botExt{};
        bool botHasExt = false;
        ResolveLayeredBottomMaterial(scene, mat, uv, footprint, ns, &botId, &botMat, &botExt,
                                     &botHasExt);
        ApplyVertexColorModulation(
            q, i, &botMat, static_cast<MaterialType>(botMat.type) == MaterialType::kTranslucent);

        bool layeredTransGlass = (static_cast<MaterialType>(botMat.type) == MaterialType::kGlass);
        uint64_t nextTransmittedStack = mediumStack;
        if (!layeredTransGlass) {
            if ((mat.flags & kMatFlagSingleSided) != 0u &&
                static_cast<MaterialType>(botMat.type) != MaterialType::kTranslucent &&
                Dot(ng, wo) < 0.0f) {
                continue;
            }
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        } else {
            if (Dot(ng, ns) < 0.0f) ns = -ns;
            bool enteringGlass = (Dot(ng, wo) > 0.0f);
            if (botId != 0xFFFFFFFFu && (botMat.flags & kMatFlagThinWalled) == 0u) {
                if constexpr (kSpectral) {
                    bool dummyDisp = false;
                    DielectricInterfaceInfo di = ResolveDielectricInterfaceSpectral(
                        mediumStack, botId, enteringGlass, scene.materials, scene.spectralCurves,
                        scene.spectralCurveCount, scene.spdSamples, scene.materialSpectral,
                        scene.materialSpectralCount, fabsf(heroLambda), &dummyDisp);
                    nextTransmittedStack = di.transmittedStack;
                } else {
                    DielectricInterfaceInfo di = ResolveDielectricInterface(
                        mediumStack, botId, enteringGlass, scene.materials);
                    nextTransmittedStack = di.transmittedStack;
                }
            }
        }

        Frame frame =
            hasTangent ? Frame::FromZAndTangent(ns, DecodeOctUnit(dpduOct)) : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);

        Vec2f uBsdf = SampleQmc2D(sampleKey, basePair + 2u, seed, samplerCfg);
        float uChoice =
            SampleQmc1D(sampleKey, basePair * 2u + 6u, HashCombine(seed, 0x27D4EB2Du), samplerCfg);

        BSDFSample bs{};
        float4 newBeta4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint32_t layerSeed = HashCombine(seed, sampleIdx * 0x9E3779B9u + 0x517CC1B7u);
        if constexpr (kSpectral) {
            const GpuMaterial* specBotPtr = &botMat;
            if (static_cast<MaterialType>(botMat.type) == MaterialType::kLayered) {
                specBotPtr = ResolveLayeredInnerBottomPtr(botMat, scene.materials, &botMat);
            }
            LayeredSpecCall call{&scene,
                                 &mat,
                                 matId,
                                 specBotPtr,
                                 botId,
                                 botHasExt ? &botExt : nullptr,
                                 heroLambda,
                                 layerSeed,
                                 mediumStack,
                                 1,
                                 kDefaultLayeredMaxDepth};
            SpectralLayeredSample sbs =
                SampleLayeredBsdfSpectral4Impl(&call, woLocal, uBsdf, uChoice);
            bs = sbs.bs;
            if (!bs.valid || bs.pdf <= 1e-6f) continue;
            newBeta4 = Mul4(beta4, sbs.w4);
        } else {
            (void)beta4;
            float eta1 = ResolveIncidentEta(mediumStack, scene.materials);
            bs = SampleLayeredBSDFWithBottom(mat, botMat, woLocal, uBsdf, uChoice, layerSeed, eta1,
                                             botHasExt ? &botExt : nullptr, scene.dielectricELut,
                                             scene.dielectricEAvgLut, scene.sheenLtcLut,
                                             scene.materials);
            if (!bs.valid || bs.pdf <= 1e-6f) continue;
            Vec3f wiW = Normalize(frame.ToWorld(bs.wiLocal));
            float cosTerm = bs.isDelta ? fabsf(bs.wiLocal.z) : fabsf(Dot(ns, wiW));
            Vec3f nb = beta * bs.f * (cosTerm / bs.pdf);
            newBeta4 = make_float4(nb.x, nb.y, nb.z, 0.0f);
        }
        if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 0.0f) continue;

        if (static_cast<int>(depth) >= rrStartDepth) {
            float qProb = fminf(0.95f, MaxComponent4(newBeta4));
            float uRR = SampleQmc1D(sampleKey, basePair * 2u + 8u, HashCombine(seed, 0x165667B1u),
                                    samplerCfg);
            if (uRR >= qProb) continue;
            newBeta4 = Scale4(newBeta4, 1.0f / fmaxf(qProb, 1e-4f));
        }

        Vec3f wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
        uint64_t outStack = bs.isTransmission ? nextTransmittedStack : mediumStack;
        PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(newBeta4), ns, bs.pdf,
                    pix, bs.isDelta ? kPixelFlagSpecular : 0u, outStack, coneWidth,
                    coneSpread + (bs.isDelta ? 0.0f : mat.roughness * 0.25f), rayTime, heroLambda,
                    newBeta4.w);
    }
}

__global__ __launch_bounds__(128, 2) void EvalSpecialMaterialsKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, RayQueue::View nextRays,
    SssRayQueue::View sssRaysOut, ShadowRayQueue::View shadowQ, FilmBuffer::View film) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t pix = q.pixelIdx[i];
        uint32_t matIdFlags = q.matIdFlags[i];
        uint32_t matId = matIdFlags & kMatIdMask;
        uint32_t basePair = 4u + depth * 8u;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);

        for (int mixDepth = 0;
             mixDepth < 4 &&
             static_cast<MaterialType>(scene.materials[matId].type) == MaterialType::kMix;
             ++mixDepth) {
            if (scene.materialExt == nullptr) break;
            GpuMaterialExt mixExt = scene.materialExt[matId];
            float wMix = Clamp(mixExt.mixAmount, 0.0f, 1.0f);
            if (mixExt.mixAmountTexId >= 0 &&
                static_cast<uint32_t>(mixExt.mixAmountTexId) < scene.textureCount) {
                float fp = (q.coneFootprint != nullptr) ? q.coneFootprint[i] : 0.0f;
                wMix = Clamp(
                    wMix * SampleTexLodDev(scene, mixExt.mixAmountTexId, q.uvX[i], q.uvY[i], fp).x,
                    0.0f, 1.0f);
            }
            float uMix =
                SampleQmc1D(sampleKey, basePair * 2u + 10u + static_cast<uint32_t>(mixDepth), seed,
                            film.samplerCfg);
            matId = (uMix < wMix) ? mixExt.mixMatId1 : mixExt.mixMatId0;
        }

        auto mType = static_cast<MaterialType>(scene.materials[matId].type);
        if (mType == MaterialType::kLayered) {
            q.matIdFlags[i] = (matIdFlags & ~kMatIdMask) | matId;
            continue;
        }

        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctUnit(q.ngOct[i]);
        Normal3f ns = DecodeOctUnit(q.nsOct[i]);
        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
        Vec2f uv(q.uvX[i], q.uvY[i]);
        GpuMaterial mat = scene.materials[matId];
        uint64_t mediumStack = (q.mediumStack != nullptr) ? q.mediumStack[i] : kEmptyMediumStack;
        float coneWidth = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
        float coneSpread = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
        float footprint = (q.coneFootprint != nullptr) ? q.coneFootprint[i] : 0.0f;
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
        float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
        float4 beta4 = MakeBeta4(beta, betaW);

        if (mType == MaterialType::kInterface) {
            if (static_cast<int>(depth) + 1 < maxDepth) {
                Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, -wo);
                uint32_t ifaceFlags =
                    kPixelFlagSpecular |
                    (((matIdFlags & kMatFlagPrimaryAov) != 0u) ? kPixelFlagPrimaryAov : 0u);
                PushNextRay(nextRays, Ray(nextOrig, -wo, kInfinity), beta, ns, 1.0f, pix,
                            ifaceFlags, mediumStack, coneWidth, coneSpread, rayTime, heroLambda,
                            betaW);
            }
            continue;
        }

        const GpuMaterialExt* matExtPtr =
            (scene.materialExt != nullptr && (mat.flags & kMatFlagHasExt) != 0u)
                ? &scene.materialExt[matId]
                : nullptr;
        GpuMaterialExt matExtLoc{};
        if (matExtPtr != nullptr) {
            matExtLoc = *matExtPtr;
        } else {
            InitDefaultMaterialExt(&matExtLoc);
        }

        bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
        uint32_t dpduOct = hasTangent ? q.dpduOct[i] : 0u;

        if (scene.textureCount > 0u) {
            if (mat.normalTexId >= 0 || mat.bumpTexId >= 0 ||
                (matExtPtr != nullptr && matExtPtr->coatNormalTexId >= 0)) {
                ApplySurfaceNormalAndBump(scene, mat, matExtPtr, matIdFlags, uv, footprint, ng,
                                          dpduOct, &ns);
            }
            if (mat.albedoTexId >= 0 &&
                static_cast<uint32_t>(mat.albedoTexId) < scene.textureCount) {
                float4 t = SampleTexLodDev(scene, mat.albedoTexId, uv.x, uv.y, footprint);
                mat.albedo *= Vec3f(t.x, t.y, t.z);
                if (static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent) {
                    mat.k *= Vec3f(t.x, t.y, t.z);
                }
            }
            if (mat.specularTexId >= 0 &&
                static_cast<uint32_t>(mat.specularTexId) < scene.textureCount) {
                float4 t = SampleTexLodDev(scene, mat.specularTexId, uv.x, uv.y, footprint);
                mat.specular *= Vec3f(t.x, t.y, t.z);
            }
            if (mat.roughMetalTexId >= 0 &&
                static_cast<uint32_t>(mat.roughMetalTexId) < scene.textureCount) {
                float4 rm = SampleTexLodDev(scene, mat.roughMetalTexId, uv.x, uv.y, footprint);
                if ((mat.flags & kMatFlagAnisoRoughTex) != 0u) {
                    mat.roughness = fmaxf(0.02f, mat.roughness * rm.y);
                    mat.roughnessV = fmaxf(0.02f, mat.roughnessV * rm.x);
                } else {
                    mat.roughness = fmaxf(0.02f, mat.roughness * rm.y);
                    mat.roughnessV = fmaxf(0.02f, mat.roughnessV * rm.y);
                    mat.metallic = Clamp(mat.metallic * rm.z, 0.0f, 1.0f);
                }
            }
            if (mat.extraTexId >= 0 && static_cast<uint32_t>(mat.extraTexId) < scene.textureCount) {
                if ((mat.flags & kMatFlagTransmissionTex) != 0u) {
                    float trTex = SampleTexLodDev(scene, mat.extraTexId, uv.x, uv.y, footprint).x;
                    if (static_cast<MaterialType>(mat.type) == MaterialType::kPrincipled) {
                        matExtLoc.transmissionWeight =
                            Clamp(matExtLoc.transmissionWeight * trTex, 0.0f, 1.0f);
                    } else {
                        mat.albedo *= trTex;
                    }
                } else if ((mat.flags & kMatFlagClearcoatTex) != 0u) {
                    float ccTex = SampleTexLodDev(scene, mat.extraTexId, uv.x, uv.y, footprint).x;
                    mat.clearcoat = Clamp(mat.clearcoat * ccTex, 0.0f, 1.0f);
                }
            }
            if (matExtPtr != nullptr) {
                ApplyMaterialExtTextures(scene, matExtPtr, uv, footprint, ns, &mat,
                                         hasTangent ? &dpduOct : nullptr, &matExtLoc);
            }
        }
        if ((mat.flags & kMatFlagProcedural) != 0u && mat.proceduralNodeIdx >= 0 &&
            scene.proceduralNodeCount > 0u) {
            Vec3f procCol = EvalProceduralNode(scene.proceduralNodes, scene.proceduralNodeCount,
                                               mat.proceduralNodeIdx, p, ns, scene.textures,
                                               scene.textureCount);
            mat.albedo *= procCol;
        }
        ApplyVertexColorModulation(q, i, &mat, mType == MaterialType::kTranslucent);
        if ((matIdFlags & kMatFlagFromAreaLight) == 0u && matExtPtr != nullptr &&
            matExtPtr->emissionScale > 0.0f && Luminance(matExtPtr->emissionColor) > 0.0f) {
            EmitMaterialSurfaceRadiance(scene, mat, matExtPtr, uv, footprint, beta, betaW,
                                        heroLambda, depth, pix, film);
        }

        if ((matIdFlags & kMatFlagPrimaryAov) != 0u) {
            Vec3f alb = ClampVec(mat.albedo, 0.0f, 1.0f);
            Normal3f nVis = FaceForward(ns, wo);
            film.albedoR[pix] += alb.x;
            film.albedoG[pix] += alb.y;
            film.albedoB[pix] += alb.z;
            film.normalX[pix] += nVis.x;
            film.normalY[pix] += nVis.y;
            film.normalZ[pix] += nVis.z;
            if (film.roughAccum != nullptr) film.roughAccum[pix] += mat.roughness;
            if (film.metalAccum != nullptr) film.metalAccum[pix] += mat.metallic;
        }

        bool isTransDielectric =
            (mType == MaterialType::kGlass) ||
            (mType == MaterialType::kPrincipled && matExtLoc.transmissionWeight > 1e-5f);
        bool enteringGlass = true;
        bool isDispersive = false;
        uint64_t nextTransmittedStack = mediumStack;
        float etaIOver = -1.0f;
        float etaTOver = -1.0f;

        if (!isTransDielectric) {
            if ((mat.flags & kMatFlagSingleSided) != 0u && mType != MaterialType::kTranslucent &&
                mType != MaterialType::kSubsurface && Dot(ng, wo) < 0.0f) {
                continue;
            }
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        } else {
            if (Dot(ng, ns) < 0.0f) ns = -ns;
            enteringGlass = (Dot(ng, wo) > 0.0f);
            if ((mat.flags & kMatFlagThinWalled) == 0u) {
                DielectricInterfaceInfo di =
                    (heroLambda != 0.0f)
                        ? ResolveDielectricInterfaceSpectral(
                              mediumStack, matId, enteringGlass, scene.materials,
                              scene.spectralCurves, scene.spectralCurveCount, scene.spdSamples,
                              scene.materialSpectral, scene.materialSpectralCount,
                              fabsf(heroLambda), &isDispersive)
                        : ResolveDielectricInterface(mediumStack, matId, enteringGlass,
                                                     scene.materials);
                if (di.isFalseInterface) {
                    if (static_cast<int>(depth) + 1 < maxDepth) {
                        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, -wo);
                        uint32_t ifaceFlags =
                            kPixelFlagSpecular |
                            (((matIdFlags & kMatFlagPrimaryAov) != 0u) ? kPixelFlagPrimaryAov : 0u);
                        PushNextRay(nextRays, Ray(nextOrig, -wo, kInfinity), beta, ns, 1.0f, pix,
                                    ifaceFlags, di.transmittedStack, coneWidth, coneSpread, rayTime,
                                    heroLambda, betaW);
                    }
                    continue;
                }
                etaIOver = di.etaI;
                etaTOver = di.etaT;
                nextTransmittedStack = di.transmittedStack;
            }
        }

        Frame frame =
            hasTangent ? Frame::FromZAndTangent(ns, DecodeOctUnit(dpduOct)) : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);

        // NEE for Hair, Layered, Uber-Principled, & Mix-resolved materials
        bool hasArea = (scene.lightCount > 0u);
        bool hasEnv = scene.envMap.valid;
        bool hasPunctual = (scene.punctualLightCount > 0u);
        bool isSmoothGlass =
            isTransDielectric && (mat.roughness < 0.005f && mat.roughnessV < 0.005f) &&
            (mType == MaterialType::kGlass || matExtLoc.transmissionWeight >= 0.999f);
        bool isSmoothSss = (mType == MaterialType::kSubsurface) &&
                           (mat.roughness < 0.005f && mat.roughnessV < 0.005f);
        if (mType != MaterialType::kMirror && !isSmoothGlass && !isSmoothSss &&
            (hasArea || hasEnv || hasPunctual)) {
            Vec2f uLightPos = SampleQmc2D(sampleKey, basePair, seed, film.samplerCfg);
            float uLightPick = SampleQmc1D(sampleKey, basePair * 2u + 2u, seed, film.samplerCfg);
            float pCat = LightCategoryProb(scene);
            float pEnv = hasEnv ? pCat : 0.0f;
            float pArea = hasArea ? pCat : 0.0f;
            float pPunct = hasPunctual ? pCat : 0.0f;

            bool neeValid = false;
            bool neeIsDelta = false;
            Vec3f neeWi(0.0f);
            Vec3f neeRad(0.0f);
            int32_t neeSpdId = -1;
            float neePdf = 0.0f;
            float neeTMax = kInfinity;
            Point3f shadowOrig(0.0f);

            if (hasEnv && uLightPick < pEnv) {
                EnvMapSample es = SampleEnvMap(scene.envMap, uLightPos);
                float lightPdf = es.pdf * pEnv;
                if (es.valid && lightPdf > 1e-6f) {
                    neeValid = true;
                    neeWi = es.wi;
                    neeRad = es.radiance;
                    neePdf = lightPdf;
                    shadowOrig = OffsetRayOriginDist(p, errDist, ng, neeWi);
                }
            } else if (hasArea && uLightPick < (pEnv + pArea)) {
                float uArea = Clamp((uLightPick - pEnv) / fmaxf(pArea, 1e-6f), 0.0f, 0.999999f);
                Normal3f nRef = isTransDielectric ? FaceForward(ns, wo) : ns;
                Point3f bvhOrig = OffsetRayOriginDist(p, errDist, ng, nRef);
                bool twoSidedCull = (mType != MaterialType::kHair) && !isTransDielectric &&
                                    (mType != MaterialType::kTranslucent);
                LightSampleResult ls =
                    SampleLightBVH(scene.lightNodes, scene.lights, scene.lightNodeCount, bvhOrig,
                                   nRef, twoSidedCull, uArea, uLightPos);
                float lightPdf = ls.areaPdf * pArea;
                if (ls.valid && lightPdf > 1e-6f) {
                    Vec3f toLight = ls.lightPoint - bvhOrig;
                    float dist = Length(toLight);
                    if (dist > 1e-4f) {
                        shadowOrig = OffsetRayOriginDist(p, errDist, ng, toLight / dist);
                        Vec3f seg = ls.lightPoint - shadowOrig;
                        float segLen = Length(seg);
                        if (segLen > 1e-4f) {
                            Vec3f rad = ls.radiance;
                            if (ls.emissiveTexId >= 0 &&
                                static_cast<uint32_t>(ls.emissiveTexId) < scene.textureCount) {
                                float4 emTex = tex2D<float4>(scene.textures[ls.emissiveTexId],
                                                             ls.uv.x, ls.uv.y);
                                rad *= Vec3f(emTex.x, emTex.y, emTex.z);
                            }
                            if (Luminance(rad) > 0.0f || scene.lights[ls.lightIdx].spdId >= 0) {
                                neeValid = true;
                                neeWi = seg / segLen;
                                neeRad = rad;
                                neeSpdId = scene.lights[ls.lightIdx].spdId;
                                neePdf = lightPdf;
                                neeTMax = segLen * 0.999f;
                            }
                        }
                    }
                }
            } else if (hasPunctual) {
                float uPunct =
                    Clamp((uLightPick - pEnv - pArea) / fmaxf(pPunct, 1e-6f), 0.0f, 0.999999f);
                uint32_t pIdx =
                    static_cast<uint32_t>(uPunct * static_cast<float>(scene.punctualLightCount));
                if (pIdx >= scene.punctualLightCount) pIdx = scene.punctualLightCount - 1u;
                PunctualSampleResult ps =
                    SamplePunctualLightDist(scene.punctualLights[pIdx], p, errDist, ng, uLightPos,
                                            scene.textures, scene.textureCount);
                if (ps.valid) {
                    neeValid = true;
                    neeIsDelta = true;
                    neeWi = ps.wi;
                    neeRad = ps.radiance;
                    neeSpdId = scene.punctualLights[pIdx].spdId;
                    neePdf = (pPunct / static_cast<float>(scene.punctualLightCount)) *
                             fmaxf(ps.pdf, 1e-8f);
                    neeTMax = ps.tMax;
                    shadowOrig = ps.shadowOrig;
                }
            }

            if (neeValid) {
                Vec3f wiLocal = frame.ToLocal(neeWi);
                float cosSurf = fabsf(Dot(ns, neeWi));
                float stTerm = (!isTransDielectric && mType != MaterialType::kHair &&
                                mType != MaterialType::kTranslucent && Dot(ns, neeWi) > 0.0f)
                                   ? ShadowTerminatorTerm(ng, ns, neeWi)
                                   : 1.0f;
                if (heroLambda != 0.0f && cosSurf > 0.0f) {
                    float bsdfPdf = 0.0f;
                    float4 f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (mType == MaterialType::kSubsurface) {
                        if (wiLocal.z > 0.0f) {
                            float etaInSss = ResolveIncidentEta(mediumStack, scene.materials);
                            float fSss =
                                EvalSssBoundary(woLocal, wiLocal, mat.roughness, mat.roughnessV,
                                                etaInSss, fmaxf(1.001f, mat.eta), &bsdfPdf);
                            f4 = make_float4(fSss, (heroLambda < 0.0f) ? 0.0f : fSss,
                                             (heroLambda < 0.0f) ? 0.0f : fSss,
                                             (heroLambda < 0.0f) ? 0.0f : fSss);
                        }
                    } else {
                        float hairH = (mType == MaterialType::kHair)
                                          ? Clamp(2.0f * q.uvY[i] - 1.0f, -1.0f, 1.0f)
                                          : 0.0f;
                        f4 = EvalMaterialBsdfSpectral4<-1, false>(
                            scene, mat, matId, woLocal, wiLocal, heroLambda, seed, etaIOver,
                            etaTOver, mediumStack, enteringGlass, &bsdfPdf, &matExtLoc, hairH);
                    }
                    if ((neeIsDelta || bsdfPdf > 1e-6f) && MaxComponent4(f4) > 0.0f) {
                        float misW = neeIsDelta ? 1.0f : PowerHeuristic(1, neePdf, 1, bsdfPdf);
                        float4 rad4 = EvalRgbOrSpd4(scene, neeRad, neeSpdId, heroLambda);
                        float4 ld4 =
                            Scale4(Mul4(Mul4(beta4, f4), rad4), cosSurf * stTerm * misW / neePdf);
                        if (depth > 0u) ld4 = ClampRadiance4(ld4, indirectClamp);
                        if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
                            uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                            PushShadowRay(shadowQ, Ray(shadowOrig, neeWi, neeTMax), BetaVec3(ld4),
                                          shadowPix, rayTime, heroLambda, ld4.w);
                        }
                    }
                } else if (cosSurf > 0.0f) {
                    float bsdfPdf = 0.0f;
                    Vec3f f(0.0f);
                    if (mType == MaterialType::kSubsurface) {
                        if (wiLocal.z > 0.0f) {
                            float etaInSss = ResolveIncidentEta(mediumStack, scene.materials);
                            float fSss =
                                EvalSssBoundary(woLocal, wiLocal, mat.roughness, mat.roughnessV,
                                                etaInSss, fmaxf(1.001f, mat.eta), &bsdfPdf);
                            f = Vec3f(fSss);
                        }
                    } else if (mType == MaterialType::kHair) {
                        float hairH = Clamp(2.0f * q.uvY[i] - 1.0f, -1.0f, 1.0f);
                        f = EvalHairBSDF(mat, woLocal, wiLocal, &bsdfPdf, hairH, &matExtLoc);
                    } else if (mType == MaterialType::kPrincipled) {
                        f = EvalPrincipledUberBSDF(
                            mat, matExtLoc, woLocal, wiLocal, &bsdfPdf, etaIOver, etaTOver,
                            scene.dielectricELut, scene.dielectricEAvgLut, scene.sheenLtcLut,
                            ResolveIncidentEta(mediumStack, scene.materials));
                    } else {
                        f = EvalBSDF(mat, woLocal, wiLocal, &bsdfPdf, &matExtLoc,
                                     scene.dielectricELut, scene.dielectricEAvgLut,
                                     scene.sheenLtcLut);
                    }
                    if ((neeIsDelta || bsdfPdf > 1e-6f) && Luminance(f) > 0.0f) {
                        float misW = neeIsDelta ? 1.0f : PowerHeuristic(1, neePdf, 1, bsdfPdf);
                        Vec3f ld = beta * f * neeRad * (cosSurf * stTerm * misW / neePdf);
                        if (depth > 0u) ld = ClampRadiance(ld, indirectClamp);
                        if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                            uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                            PushShadowRay(shadowQ, Ray(shadowOrig, neeWi, neeTMax), ld, shadowPix,
                                          rayTime, heroLambda);
                        }
                    }
                }
            }
        }

        if (static_cast<int>(depth) + 1 >= maxDepth) continue;

        Vec2f uBsdf = SampleQmc2D(sampleKey, basePair + 2u, seed, film.samplerCfg);
        float uChoice = SampleQmc1D(sampleKey, basePair * 2u + 6u, HashCombine(seed, 0x27D4EB2Du),
                                    film.samplerCfg);

        if (mType == MaterialType::kSubsurface) {
            uint32_t hitObjId = (q.objectId != nullptr) ? q.objectId[i] : (matId + 1u);
            float etaInSss = ResolveIncidentEta(mediumStack, scene.materials);
            float etaSss = fmaxf(1.001f, mat.eta);
            Vec3f sssAlb = ClampVec(mat.albedo, 0.0f, 1.0f);
            float sssScale = fmaxf(1e-4f, matExtLoc.sssScale);
            Vec3f sssMfp = Max(mat.sssMeanFreePath * sssScale, Vec3f(1e-4f));

            SssBoundarySample bs = SampleSssBoundary(woLocal, mat.roughness, mat.roughnessV,
                                                     etaInSss, etaSss, uBsdf, uChoice);
            if (!bs.valid || bs.weight <= 0.0f) continue;

            if (!bs.isTransmission) {
                Vec3f wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
                float4 newBeta4 = Scale4(beta4, bs.weight);
                if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 0.0f) continue;
                Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
                PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(newBeta4), ns,
                            bs.pdf, pix, bs.isDelta ? kPixelFlagSpecular : 0u, mediumStack,
                            coneWidth, coneSpread + (bs.isDelta ? 0.0f : mat.roughness * 0.25f),
                            rayTime, heroLambda, newBeta4.w);
            } else if (matExtLoc.sssMode == kSssModeBurleyDiffusion) {
                float burleyEntryW =
                    bs.weight * ((etaSss * etaSss) / fmaxf(1e-6f, etaInSss * etaInSss));
                float4 b4 = Scale4(beta4, burleyEntryW);
                if (!IsFinite4(b4) || MaxComponent4(b4) <= 0.0f) continue;

                uint32_t burleySeed = HashCombine(seed, 0xB3A79C21u);
                float uAxis =
                    SampleQmc1D(sampleKey, basePair * 2u + 7u, burleySeed, film.samplerCfg);
                float uChan = SampleQmc1D(sampleKey, basePair * 2u + 9u,
                                          HashCombine(burleySeed, 0x9E3779B9u), film.samplerCfg);
                Vec2f uDisk = SampleQmc2D(sampleKey, basePair + 5u,
                                          HashCombine(burleySeed, 0x517CC1B7u), film.samplerCfg);

                float dChan = 1e-4f;
                if (heroLambda == 0.0f) {
                    Vec3f dVec(sssMfp.x / BurleyScalingFactor(sssAlb.x),
                               sssMfp.y / BurleyScalingFactor(sssAlb.y),
                               sssMfp.z / BurleyScalingFactor(sssAlb.z));
                    dChan =
                        (uChan < 0.33333334f) ? dVec.x : ((uChan < 0.66666669f) ? dVec.y : dVec.z);
                } else {
                    float4 alb4 = EvalRgbOrSpd4(scene, sssAlb, -1, heroLambda);
                    float4 mfp4 = EvalRgbOrSpd4(scene, sssMfp, -1, heroLambda);
                    if (heroLambda < 0.0f) {
                        dChan = fmaxf(1e-4f, mfp4.x) / BurleyScalingFactor(alb4.x);
                    } else {
                        float d0 = fmaxf(1e-4f, mfp4.x) / BurleyScalingFactor(alb4.x);
                        float d1 = fmaxf(1e-4f, mfp4.y) / BurleyScalingFactor(alb4.y);
                        float d2 = fmaxf(1e-4f, mfp4.z) / BurleyScalingFactor(alb4.z);
                        float d3 = fmaxf(1e-4f, mfp4.w) / BurleyScalingFactor(alb4.w);
                        dChan = (uChan < 0.25f)
                                    ? d0
                                    : ((uChan < 0.50f) ? d1 : ((uChan < 0.75f) ? d2 : d3));
                    }
                }

                float r = SampleBurleyDiffusionRadius(dChan, uDisk.x);
                float rMax = SampleBurleyDiffusionRadius(dChan, 0.999f);
                if (r >= rMax || rMax <= 1e-6f) continue;

                Frame bFrame = Frame::FromZ(ns);
                uint32_t axis = 0u;
                Vec3f vx = bFrame.x;
                Vec3f vy = bFrame.y;
                Vec3f vz = bFrame.z;
                if (uAxis >= 0.75f) {
                    axis = 2u;
                    vx = bFrame.z;
                    vy = bFrame.x;
                    vz = bFrame.y;
                } else if (uAxis >= 0.5f) {
                    axis = 1u;
                    vx = bFrame.y;
                    vy = bFrame.z;
                    vz = bFrame.x;
                }

                float l = 2.0f * sqrtf(fmaxf(0.0f, rMax * rMax - r * r));
                if (l <= 1e-6f) continue;
                float phi = 2.0f * kPi * uDisk.y;
                Point3f pStart = p + r * (cosf(phi) * vx + sinf(phi) * vy) + (0.5f * l) * vz;
                Vec3f dProbe = -vz;
                uint32_t sssFlags = kSssFlagBurleyProbe | (axis << kSssFlagBurleyAxisShift);
                PushSssRay(sssRaysOut, Ray(pStart, dProbe, l), p, EncodeOctUnit(ns), sssAlb, sssMfp,
                           BetaVec3(b4), hitObjId, matId, sssFlags, pix, mediumStack, coneWidth,
                           coneSpread, rayTime, heroLambda, b4.w);
            } else {
                Vec3f wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
                float4 b4 = Scale4(beta4, bs.weight);
                if (!IsFinite4(b4) || MaxComponent4(b4) <= 0.0f) continue;
                Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
                uint64_t nextStack =
                    PushMediumPriority(mediumStack, static_cast<uint16_t>(matId), scene.materials);
                PushSssRay(sssRaysOut, Ray(nextOrig, wiWorld, kInfinity), p, EncodeOctUnit(ns),
                           sssAlb, sssMfp, BetaVec3(b4), hitObjId, matId, 0u, pix, nextStack,
                           coneWidth, coneSpread, rayTime, heroLambda, b4.w);
            }
            continue;
        }

        BSDFSample bs{};
        if (mType == MaterialType::kHair) {
            float hairH = Clamp(2.0f * q.uvY[i] - 1.0f, -1.0f, 1.0f);
            bs = SampleHairBSDF(mat, woLocal, uBsdf, uChoice, hairH, &matExtLoc);
        } else if (mType == MaterialType::kPrincipled) {
            bs = SamplePrincipledUberBSDF(mat, matExtLoc, woLocal, uBsdf, uChoice, etaIOver,
                                          etaTOver, scene.dielectricELut, scene.dielectricEAvgLut,
                                          scene.sheenLtcLut,
                                          ResolveIncidentEta(mediumStack, scene.materials));
        } else if (static_cast<MaterialCategory>(mat.category) == MaterialCategory::kGlassMirror) {
            bs = SampleGlassMirrorBSDF(mat, woLocal, uBsdf, uChoice, etaIOver, etaTOver,
                                       scene.dielectricELut, scene.dielectricEAvgLut);
        } else {
            bs = SampleBSDF(mat, woLocal, uBsdf, uChoice, &matExtLoc, scene.dielectricELut,
                            scene.dielectricEAvgLut, scene.sheenLtcLut);
        }
        if (!bs.valid || bs.pdf <= 1e-6f) continue;

        Vec3f wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
        float cosTerm = bs.isDelta ? fabsf(bs.wiLocal.z) : fabsf(Dot(ns, wiWorld));
        float4 newBeta4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (heroLambda != 0.0f) {
            bool termSec = false;
            float hairH =
                (mType == MaterialType::kHair) ? Clamp(2.0f * q.uvY[i] - 1.0f, -1.0f, 1.0f) : 0.0f;
            float4 w4 = EvalSampledBsdfWeight4<-1, false>(
                scene, mat, matId, woLocal, bs, mediumStack, enteringGlass, isDispersive, etaIOver,
                etaTOver, heroLambda, seed, &termSec, &matExtLoc, hairH);
            newBeta4 = Mul4(beta4, w4);
            if (termSec && heroLambda > 0.0f) {
                heroLambda = -heroLambda;
                newBeta4 = TerminateSecondary4(newBeta4);
            }
        } else {
            Vec3f nb = beta * bs.f * (cosTerm / bs.pdf);
            newBeta4 = make_float4(nb.x, nb.y, nb.z, 0.0f);
        }
        if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 0.0f) continue;

        if (static_cast<int>(depth) >= rrStartDepth) {
            float qProb = fminf(0.95f, MaxComponent4(newBeta4));
            float uRR = SampleQmc1D(sampleKey, basePair * 2u + 8u, HashCombine(seed, 0x165667B1u),
                                    film.samplerCfg);
            if (uRR >= qProb) continue;
            newBeta4 = Scale4(newBeta4, 1.0f / fmaxf(qProb, 1e-4f));
        }

        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
        uint64_t outStack = bs.isTransmission ? nextTransmittedStack : mediumStack;
        PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(newBeta4), ns, bs.pdf,
                    pix, bs.isDelta ? kPixelFlagSpecular : 0u, outStack, coneWidth,
                    coneSpread + (bs.isDelta ? 0.0f : mat.roughness * 0.25f), rayTime, heroLambda,
                    newBeta4.w);
    }
}

__global__ __launch_bounds__(128, 2) void StepSubsurfaceKernel(
    DeviceSceneView scene, SubsurfaceWalkQueue::View sq, uint32_t depth, uint32_t sssStep,
    uint32_t sampleIdx, int rrStartDepth, float indirectClamp, SssRayQueue::View nextSssRays,
    RayQueue::View nextRays, ShadowRayQueue::View shadowQ, uint32_t frameWidth,
    uint32_t samplerCfg) {
    uint32_t rawCount = *sq.count;
    uint32_t count = (rawCount < sq.capacity) ? rawCount : sq.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t pix = sq.pixelIdx[i];
        Point3f p(sq.px[i], sq.py[i], sq.pz[i]);
        float hitT = sq.hitDist[i];
        float errDist = sq.errDist[i];
        Vec3f wo = DecodeOctUnit(sq.woOct[i]);
        Normal3f ng = DecodeOctUnit(sq.ngOct[i]);
        Normal3f ns = DecodeOctUnit(sq.nsOct[i]);
        Point3f entryP(sq.entryPx[i], sq.entryPy[i], sq.entryPz[i]);
        uint32_t entryNOct = sq.sssEntryNOct[i];
        Normal3f entryN = DecodeOctUnit(entryNOct);
        Vec3f albEntry(sq.sssAlbR[i], sq.sssAlbG[i], sq.sssAlbB[i]);
        Vec3f mfpEntry(sq.sssMfpR[i], sq.sssMfpG[i], sq.sssMfpB[i]);
        Vec3f beta(sq.betaR[i], sq.betaG[i], sq.betaB[i]);
        uint32_t sssObjId = sq.sssObjId[i];
        uint32_t sssMatId = sq.sssMatId[i];
        uint32_t sssFlags = sq.sssFlags[i];
        uint64_t mediumStack = sq.mediumStack[i];
        float rayTime = (sq.rayTime != nullptr) ? sq.rayTime[i] : 0.0f;
        float heroLambda = (sq.heroLambda != nullptr) ? sq.heroLambda[i] : 0.0f;
        float betaW = (sq.betaW != nullptr) ? sq.betaW[i] : 0.0f;
        float4 beta4 = MakeBeta4(beta, betaW);
        const GpuMaterial mat = scene.materials[sssMatId];

        uint32_t seed = HashCombine(
            pix, HashCombine(depth * 0x9E3779B9u + 0x517CC1B7u, sssStep * 0x85EBCA6Bu + 1u));
        uint32_t sampleKey = ComputeSampleKey(pix, frameWidth, sampleIdx, samplerCfg);
        uint32_t qmcBase = 4u + depth * 1024u + sssStep * 8u;
        int activeCh = (heroLambda == 0.0f) ? 3 : ((heroLambda < 0.0f) ? 1 : 4);

        bool doExitNee = false;
        bool doBounce = false;
        bool isBurleyExit = false;
        float4 exitBeta4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 bounceBeta4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        Normal3f nSurf = ns;
        Normal3f ngSurf = ng;
        Frame exitFrame = Frame::FromZ(ns);
        Vec3f rwWoLocal(0.0f, 0.0f, 1.0f);
        Vec3f exitWiWorld(0.0f, 0.0f, 1.0f);
        float exitPdf = 1.0f;
        bool exitIsDelta = false;
        float exitEtaIn = fmaxf(1.001f, mat.eta);
        float exitEtaOut = 1.0f;
        float burleyCNorm = 1.0f;
        uint64_t exitStack = mediumStack;

        if ((sssFlags & kSssFlagBurleyProbe) != 0u) {
            Vec3f albEff = albEntry;
            if (mat.albedoTexId >= 0 && scene.textureCount > 0u &&
                static_cast<uint32_t>(mat.albedoTexId) < scene.textureCount) {
                float4 t = SampleTexLodDev(scene, mat.albedoTexId, sq.sssExitUvX[i],
                                           sq.sssExitUvY[i], sq.sssConeFootprint[i]);
                Vec3f albExit = ClampVec(mat.albedo * Vec3f(t.x, t.y, t.z), 0.0f, 1.0f);
                albEff = Vec3f(sqrtf(fmaxf(0.0f, albEntry.x * albExit.x)),
                               sqrtf(fmaxf(0.0f, albEntry.y * albExit.y)),
                               sqrtf(fmaxf(0.0f, albEntry.z * albExit.z)));
            }

            float4 d4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 albEff4 = make_float4(albEff.x, albEff.y, albEff.z, 0.0f);
            if (heroLambda == 0.0f) {
                d4 = make_float4(fmaxf(1e-4f, mfpEntry.x) / BurleyScalingFactor(albEntry.x),
                                 fmaxf(1e-4f, mfpEntry.y) / BurleyScalingFactor(albEntry.y),
                                 fmaxf(1e-4f, mfpEntry.z) / BurleyScalingFactor(albEntry.z), 0.0f);
            } else {
                float4 albEnt4 = EvalRgbOrSpd4(scene, albEntry, -1, heroLambda);
                float4 mfp4 = EvalRgbOrSpd4(scene, mfpEntry, -1, heroLambda);
                albEff4 = EvalRgbOrSpd4(scene, albEff, -1, heroLambda);
                d4 = make_float4(
                    fmaxf(1e-4f, mfp4.x) / BurleyScalingFactor(albEnt4.x),
                    (activeCh > 1) ? (fmaxf(1e-4f, mfp4.y) / BurleyScalingFactor(albEnt4.y)) : 1.0f,
                    (activeCh > 2) ? (fmaxf(1e-4f, mfp4.z) / BurleyScalingFactor(albEnt4.z)) : 1.0f,
                    (activeCh > 3) ? (fmaxf(1e-4f, mfp4.w) / BurleyScalingFactor(albEnt4.w))
                                   : 1.0f);
            }

            Vec3f dp = p - entryP;
            float r2 = Dot(dp, dp);
            float r3d = sqrtf(fmaxf(0.0f, r2));
            Frame ef = Frame::FromZ(entryN);
            const Vec3f axes[3] = {ef.z, ef.x, ef.y};
            const float axisP[3] = {0.5f, 0.25f, 0.25f};
            float invK = 1.0f / static_cast<float>(activeCh);
            float pdfTotal = 0.0f;
            for (int a = 0; a < 3; ++a) {
                float proj = Dot(dp, axes[a]);
                float rProj = sqrtf(fmaxf(0.0f, r2 - proj * proj));
                float cosAxis = fabsf(Dot(ns, axes[a]));
                if (cosAxis <= 1e-6f) continue;
                float avgR = EvalBurleyDiffusionProfile(rProj, d4.x);
                if (activeCh > 1) avgR += EvalBurleyDiffusionProfile(rProj, d4.y);
                if (activeCh > 2) avgR += EvalBurleyDiffusionProfile(rProj, d4.z);
                if (activeCh > 3) avgR += EvalBurleyDiffusionProfile(rProj, d4.w);
                pdfTotal += axisP[a] * cosAxis * (avgR * invK);
            }
            if (pdfTotal <= 1e-10f) continue;

            float invPdf = 1.0f / pdfTotal;
            float4 sp4 = make_float4(
                albEff4.x * EvalBurleyDiffusionProfile(r3d, d4.x) * invPdf,
                (activeCh > 1) ? (albEff4.y * EvalBurleyDiffusionProfile(r3d, d4.y) * invPdf)
                               : 0.0f,
                (activeCh > 2) ? (albEff4.z * EvalBurleyDiffusionProfile(r3d, d4.z) * invPdf)
                               : 0.0f,
                (activeCh > 3) ? (albEff4.w * EvalBurleyDiffusionProfile(r3d, d4.w) * invPdf)
                               : 0.0f);
            exitBeta4 = Mul4(beta4, sp4);
            if (!IsFinite4(exitBeta4) || MaxComponent4(exitBeta4) <= 0.0f) continue;

            exitStack = mediumStack;
            exitEtaOut = ResolveIncidentEta(exitStack, scene.materials);
            float etaRel = fmaxf(1.001f, mat.eta) / fmaxf(1e-4f, exitEtaOut);
            burleyCNorm = fmaxf(0.05f, 1.0f - 2.0f * BurleyFresnelMoment1(1.0f / etaRel));
            nSurf = ns;
            ngSurf = ng;
            exitFrame = Frame::FromZ(nSurf);

            Vec2f uBounce =
                SampleQmc2D(sampleKey, qmcBase + 1u, HashCombine(seed, 0x7F4A7C15u), samplerCfg);
            Vec3f wiLocal = SampleCosineHemisphere(uBounce);
            float exitF = FresnelDielectric(wiLocal.z, 1.0f, etaRel);
            bounceBeta4 = Scale4(exitBeta4, (1.0f - exitF) / burleyCNorm);
            exitWiWorld = Normalize(exitFrame.ToWorld(wiLocal));
            exitPdf = CosineHemispherePdf(wiLocal.z);
            exitIsDelta = false;
            isBurleyExit = true;
            doExitNee = true;
            doBounce = true;
        } else {
            uint32_t sssMode = kSssModeRandomWalkDwivedi;
            float dwivediW = 0.5f;
            if (scene.materialExt != nullptr && (mat.flags & kMatFlagHasExt) != 0u) {
                const GpuMaterialExt& me = scene.materialExt[sssMatId];
                sssMode = me.sssMode;
                dwivediW = (sssMode == kSssModeRandomWalkDwivedi) ? me.sssDwivediWeight : 0.0f;
            }
            if (sssMode != kSssModeRandomWalkDwivedi) dwivediW = 0.0f;

            float4 sigmaT4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 sigmaS4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float alphaMean = 0.0f;
            float etaSssInv = fmaxf(1.0f, mat.eta);
            if (heroLambda == 0.0f) {
                Vec3f mfpSafe = Max(mfpEntry, Vec3f(1e-4f));
                Vec3f sigT = Vec3f(1.0f) / mfpSafe;
                Vec3f aSss(InvertSssAlbedoChiangEta(albEntry.x, etaSssInv),
                           InvertSssAlbedoChiangEta(albEntry.y, etaSssInv),
                           InvertSssAlbedoChiangEta(albEntry.z, etaSssInv));
                Vec3f sigS = aSss * sigT;
                sigmaT4 = make_float4(sigT.x, sigT.y, sigT.z, 0.0f);
                sigmaS4 = make_float4(sigS.x, sigS.y, sigS.z, 0.0f);
                alphaMean = (aSss.x + aSss.y + aSss.z) * (1.0f / 3.0f);
            } else {
                float4 alb4 = EvalRgbOrSpd4(scene, albEntry, -1, heroLambda);
                float4 mfp4 = EvalRgbOrSpd4(scene, mfpEntry, -1, heroLambda);
                sigmaT4 = make_float4(1.0f / fmaxf(1e-4f, mfp4.x),
                                      (heroLambda < 0.0f) ? 0.0f : (1.0f / fmaxf(1e-4f, mfp4.y)),
                                      (heroLambda < 0.0f) ? 0.0f : (1.0f / fmaxf(1e-4f, mfp4.z)),
                                      (heroLambda < 0.0f) ? 0.0f : (1.0f / fmaxf(1e-4f, mfp4.w)));
                float4 a4 = InvertSssAlbedoChiangEta4(alb4, etaSssInv, heroLambda < 0.0f);
                sigmaS4 = Mul4(a4, sigmaT4);
                alphaMean = (heroLambda < 0.0f) ? a4.x : (0.25f * (a4.x + a4.y + a4.z + a4.w));
            }

            float nu0 = 2.0f;
            if (dwivediW > 0.0f && alphaMean > 0.75f) {
                float gClamped = Clamp(mat.sssAnisotropy, -0.95f, 0.95f);
                float alphaPrime =
                    Clamp(alphaMean * (1.0f - gClamped) / fmaxf(1e-4f, 1.0f - alphaMean * gClamped),
                          0.75f, 0.9995f);
                nu0 = ComputeDwivediNu0(alphaPrime);
            } else {
                dwivediW = 0.0f;
            }

            float uStratDist = SampleQmc1D(sampleKey, qmcBase * 2u + 4u, seed, samplerCfg);
            float uChan = SampleQmc1D(sampleKey, qmcBase * 2u + 5u, seed, samplerCfg);
            float uDist = SampleQmc1D(sampleKey, qmcBase * 2u + 6u, seed, samplerCfg);

            float cosToEntry = Dot(-wo, entryN);
            SssDistanceSample ds =
                SampleSssDistanceMIS(sigmaT4, sigmaS4, beta4, hitT, cosToEntry, nu0, dwivediW,
                                     activeCh, uStratDist, uChan, uDist);
            float4 newBeta4 = Mul4(beta4, ds.Weight4());
            if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 0.0f) continue;

            if (ds.scattered) {
                Point3f pWalk = p + wo * (hitT - ds.t);
                float uStratDir = SampleQmc1D(sampleKey, qmcBase * 2u + 7u,
                                              HashCombine(seed, 0x27D4EB2Du), samplerCfg);
                Vec2f uDir = SampleQmc2D(sampleKey, qmcBase + 1u, HashCombine(seed, 0x7F4A7C15u),
                                         samplerCfg);
                float dirW = 1.0f;
                Vec3f wiWorld = SampleSssDirectionMIS(wo, mat.sssAnisotropy, entryN, nu0, dwivediW,
                                                      uStratDir, uDir, &dirW);
                newBeta4 = Scale4(newBeta4, dirW);
                if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 0.0f) continue;

                uint32_t rrStep =
                    (rrStartDepth > 4) ? static_cast<uint32_t>(rrStartDepth * 4) : 16u;
                if (sssStep >= rrStep) {
                    float qProb = fminf(0.95f, MaxComponent4(newBeta4) * (mat.eta * mat.eta));
                    float uRR = SampleQmc1D(sampleKey, qmcBase * 2u + 8u,
                                            HashCombine(seed, 0x165667B1u), samplerCfg);
                    if (uRR >= qProb) continue;
                    newBeta4 = Scale4(newBeta4, 1.0f / fmaxf(qProb, 1e-4f));
                }

                PushSssRay(nextSssRays, Ray(pWalk, wiWorld, kInfinity), entryP, entryNOct, albEntry,
                           mfpEntry, BetaVec3(newBeta4), sssObjId, sssMatId, 0u, pix, mediumStack,
                           sq.coneWidth[i], sq.coneSpread[i], rayTime, heroLambda, newBeta4.w);
                continue;
            }

            // Reached same-object boundary: sample rough/smooth dielectric exit
            Normal3f nIn = (Dot(ng, wo) < 0.0f) ? -ng : ng;
            Normal3f nsIn = (Dot(ns, nIn) < 0.0f) ? -ns : ns;
            exitStack = RemoveMediumMatId(mediumStack, static_cast<uint16_t>(sssMatId));
            exitEtaOut = ResolveIncidentEta(exitStack, scene.materials);
            exitEtaIn = fmaxf(1.001f, mat.eta);
            exitFrame = Frame::FromZ(nsIn);
            rwWoLocal = exitFrame.ToLocal(wo);
            nSurf = -nsIn;
            ngSurf = -nIn;

            bool isRoughExit = (mat.roughness >= 0.005f || mat.roughnessV >= 0.005f);
            Vec2f uMicro =
                SampleQmc2D(sampleKey, qmcBase + 1u, HashCombine(seed, 0x7F4A7C15u), samplerCfg);
            float uExitF = SampleQmc1D(sampleKey, qmcBase * 2u + 9u, HashCombine(seed, 0x27D4EB2Du),
                                       samplerCfg);
            SssBoundarySample bs = SampleSssBoundary(rwWoLocal, mat.roughness, mat.roughnessV,
                                                     exitEtaIn, exitEtaOut, uMicro, uExitF);

            // Compute exit-point texture ratio whenever we may exit (rough NEE or transmitted ray)
            if (isRoughExit || (bs.valid && bs.isTransmission)) {
                exitBeta4 = newBeta4;
                if (mat.albedoTexId >= 0 && scene.textureCount > 0u &&
                    static_cast<uint32_t>(mat.albedoTexId) < scene.textureCount) {
                    float4 t = SampleTexLodDev(scene, mat.albedoTexId, sq.sssExitUvX[i],
                                               sq.sssExitUvY[i], sq.sssConeFootprint[i]);
                    Vec3f albExit = ClampVec(mat.albedo * Vec3f(t.x, t.y, t.z), 0.0f, 1.0f);
                    if (heroLambda == 0.0f) {
                        Vec3f ratio(Clamp(sqrtf(albExit.x / fmaxf(0.05f, albEntry.x)), 0.0f, 2.0f),
                                    Clamp(sqrtf(albExit.y / fmaxf(0.05f, albEntry.y)), 0.0f, 2.0f),
                                    Clamp(sqrtf(albExit.z / fmaxf(0.05f, albEntry.z)), 0.0f, 2.0f));
                        exitBeta4 = make_float4(exitBeta4.x * ratio.x, exitBeta4.y * ratio.y,
                                                exitBeta4.z * ratio.z, 0.0f);
                    } else {
                        float4 aEnt4 = EvalRgbOrSpd4(scene, albEntry, -1, heroLambda);
                        float4 aExt4 = EvalRgbOrSpd4(scene, albExit, -1, heroLambda);
                        float4 r4 = make_float4(
                            Clamp(sqrtf(fmaxf(0.0f, aExt4.x) / fmaxf(0.05f, aEnt4.x)), 0.0f, 2.0f),
                            (heroLambda < 0.0f)
                                ? 0.0f
                                : Clamp(sqrtf(fmaxf(0.0f, aExt4.y) / fmaxf(0.05f, aEnt4.y)), 0.0f,
                                        2.0f),
                            (heroLambda < 0.0f)
                                ? 0.0f
                                : Clamp(sqrtf(fmaxf(0.0f, aExt4.z) / fmaxf(0.05f, aEnt4.z)), 0.0f,
                                        2.0f),
                            (heroLambda < 0.0f)
                                ? 0.0f
                                : Clamp(sqrtf(fmaxf(0.0f, aExt4.w) / fmaxf(0.05f, aEnt4.w)), 0.0f,
                                        2.0f));
                        exitBeta4 = Mul4(exitBeta4, r4);
                    }
                }
                if (isRoughExit && IsFinite4(exitBeta4) && MaxComponent4(exitBeta4) > 0.0f) {
                    isBurleyExit = false;
                    doExitNee = true;
                }
            }

            if (bs.valid && bs.weight > 0.0f) {
                if (!bs.isTransmission) {
                    Vec3f wiWorld = Normalize(exitFrame.ToWorld(bs.wiLocal));
                    float4 reflBeta4 = Scale4(newBeta4, bs.weight);
                    if (IsFinite4(reflBeta4) && MaxComponent4(reflBeta4) > 0.0f) {
                        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
                        PushSssRay(nextSssRays, Ray(nextOrig, wiWorld, kInfinity), entryP,
                                   entryNOct, albEntry, mfpEntry, BetaVec3(reflBeta4), sssObjId,
                                   sssMatId, 0u, pix, mediumStack, sq.coneWidth[i],
                                   sq.coneSpread[i], rayTime, heroLambda, reflBeta4.w);
                    }
                } else {
                    bounceBeta4 = Scale4(exitBeta4, bs.weight);
                    exitWiWorld = Normalize(exitFrame.ToWorld(bs.wiLocal));
                    exitPdf = bs.pdf;
                    exitIsDelta = bs.isDelta;
                    if (IsFinite4(bounceBeta4) && MaxComponent4(bounceBeta4) > 0.0f) {
                        doBounce = true;
                    }
                }
            }
        }

        if (!doExitNee && !doBounce) continue;

        // Shared exit NEE for non-delta exits (Burley or rough Random Walk boundary)
        bool hasArea = (scene.lightCount > 0u);
        bool hasEnv = scene.envMap.valid;
        bool hasPunctual = (scene.punctualLightCount > 0u);
        if (doExitNee && (hasArea || hasEnv || hasPunctual)) {
            Vec2f uNeeDir =
                SampleQmc2D(sampleKey, qmcBase + 0u, HashCombine(seed, 0xA24BAED4u), samplerCfg);
            float uPick = SampleQmc1D(sampleKey, qmcBase * 2u + 10u, HashCombine(seed, 0x9E3779B9u),
                                      samplerCfg);
            float pCat = LightCategoryProb(scene);
            float pEnv = hasEnv ? pCat : 0.0f;
            float pArea = hasArea ? pCat : 0.0f;
            float pPunct = hasPunctual ? pCat : 0.0f;

            bool neeValid = false;
            bool neeIsDelta = false;
            Vec3f neeWi(0.0f);
            Vec3f neeRad(0.0f);
            int32_t neeSpdId = -1;
            float neePdf = 0.0f;
            float neeTMax = kInfinity;
            Point3f shadowOrig(0.0f);

            if (hasEnv && uPick < pEnv) {
                EnvMapSample es = SampleEnvMap(scene.envMap, uNeeDir);
                if (es.valid && es.pdf * pEnv > 1e-6f) {
                    neeValid = true;
                    neeWi = es.wi;
                    neeRad = es.radiance;
                    neePdf = es.pdf * pEnv;
                    shadowOrig = OffsetRayOriginDist(p, errDist, ngSurf, neeWi);
                }
            } else if (hasArea && uPick < (pEnv + pArea)) {
                float uArea = Clamp((uPick - pEnv) / fmaxf(pArea, 1e-6f), 0.0f, 0.999999f);
                Point3f bvhOrig = OffsetRayOriginDist(p, errDist, ngSurf, nSurf);
                LightSampleResult ls =
                    SampleLightBVH(scene.lightNodes, scene.lights, scene.lightNodeCount, bvhOrig,
                                   nSurf, true, uArea, uNeeDir);
                if (ls.valid && ls.areaPdf * pArea > 1e-6f) {
                    Vec3f toL = ls.lightPoint - bvhOrig;
                    float d = Length(toL);
                    if (d > 1e-4f) {
                        shadowOrig = OffsetRayOriginDist(p, errDist, ngSurf, toL / d);
                        Vec3f seg = ls.lightPoint - shadowOrig;
                        float segLen = Length(seg);
                        if (segLen > 1e-4f) {
                            Vec3f rad = ls.radiance;
                            if (ls.emissiveTexId >= 0 &&
                                static_cast<uint32_t>(ls.emissiveTexId) < scene.textureCount) {
                                float4 emTex = tex2D<float4>(scene.textures[ls.emissiveTexId],
                                                             ls.uv.x, ls.uv.y);
                                rad *= Vec3f(emTex.x, emTex.y, emTex.z);
                            }
                            if (Luminance(rad) > 0.0f || scene.lights[ls.lightIdx].spdId >= 0) {
                                neeValid = true;
                                neeWi = seg / segLen;
                                neeRad = rad;
                                neeSpdId = scene.lights[ls.lightIdx].spdId;
                                neePdf = ls.areaPdf * pArea;
                                neeTMax = segLen * 0.999f;
                            }
                        }
                    }
                }
            } else if (hasPunctual) {
                float uPunct =
                    Clamp((uPick - pEnv - pArea) / fmaxf(pPunct, 1e-6f), 0.0f, 0.999999f);
                uint32_t pIdx =
                    static_cast<uint32_t>(uPunct * static_cast<float>(scene.punctualLightCount));
                if (pIdx >= scene.punctualLightCount) pIdx = scene.punctualLightCount - 1u;
                PunctualSampleResult ps =
                    SamplePunctualLightDist(scene.punctualLights[pIdx], p, errDist, ngSurf, uNeeDir,
                                            scene.textures, scene.textureCount);
                if (ps.valid) {
                    neeValid = true;
                    neeIsDelta = true;
                    neeWi = ps.wi;
                    neeRad = ps.radiance;
                    neeSpdId = scene.punctualLights[pIdx].spdId;
                    neePdf = (pPunct / static_cast<float>(scene.punctualLightCount)) *
                             fmaxf(ps.pdf, 1e-8f);
                    neeTMax = ps.tMax;
                    shadowOrig = ps.shadowOrig;
                }
            }

            if (neeValid) {
                float cosSurf = fmaxf(0.0f, Dot(nSurf, neeWi));
                if (cosSurf > 0.0f) {
                    float fExit = 0.0f;
                    float bsdfPdf = 0.0f;
                    if (isBurleyExit) {
                        float etaRel = fmaxf(1.001f, mat.eta) / fmaxf(1e-4f, exitEtaOut);
                        fExit =
                            (1.0f - FresnelDielectric(cosSurf, 1.0f, etaRel)) / (burleyCNorm * kPi);
                        bsdfPdf = CosineHemispherePdf(cosSurf);
                    } else {
                        Vec3f wiLocal = exitFrame.ToLocal(neeWi);
                        if (wiLocal.z < -1e-6f) {
                            fExit =
                                EvalSssBoundary(rwWoLocal, wiLocal, mat.roughness, mat.roughnessV,
                                                exitEtaIn, exitEtaOut, &bsdfPdf);
                        }
                    }
                    if (fExit > 0.0f && (neeIsDelta || bsdfPdf > 1e-6f)) {
                        float misW = neeIsDelta ? 1.0f : PowerHeuristic(1, neePdf, 1, bsdfPdf);
                        float scalarW = fExit * cosSurf * misW / neePdf;
                        float4 ld4 =
                            (heroLambda != 0.0f)
                                ? Scale4(Mul4(exitBeta4,
                                              EvalRgbOrSpd4(scene, neeRad, neeSpdId, heroLambda)),
                                         scalarW)
                                : Scale4(MakeBeta4(BetaVec3(exitBeta4) * neeRad, 0.0f), scalarW);
                        if (depth > 0u) ld4 = ClampRadiance4(ld4, indirectClamp);
                        if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
                            uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                            PushShadowRay(shadowQ, Ray(shadowOrig, neeWi, neeTMax), BetaVec3(ld4),
                                          shadowPix, rayTime, heroLambda, ld4.w);
                        }
                    }
                }
            }
        }

        if (doBounce) {
            Point3f nextOrig = OffsetRayOriginDist(p, errDist, ngSurf, exitWiWorld);
            PushNextRay(nextRays, Ray(nextOrig, exitWiWorld, kInfinity), BetaVec3(bounceBeta4),
                        nSurf, exitPdf, pix, exitIsDelta ? kPixelFlagSpecular : 0u, exitStack,
                        sq.coneWidth[i], sq.coneSpread[i] + (exitIsDelta ? 0.0f : 0.15f), rayTime,
                        heroLambda, bounceBeta4.w);
        }
    }
}

void LaunchEvalSpecialMaterials(uint32_t grid, DeviceSceneView scene, MaterialEvalQueue::View q,
                                uint32_t depth, uint32_t sampleIdx, int maxDepth, int rrStartDepth,
                                float indirectClamp, RayQueue::View nextRays,
                                SssRayQueue::View sssRaysOut, ShadowRayQueue::View shadowQ,
                                FilmBuffer::View film, cudaStream_t stream) {
    EvalSpecialMaterialsKernel<<<grid, kBlockSize, 0, stream>>>(
        scene, q, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, nextRays, sssRaysOut,
        shadowQ, film);
    CUDA_CHECK_LAST();
}

void LaunchEvalLayeredNee(bool spectral, uint32_t grid, DeviceSceneView scene,
                          MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
                          float indirectClamp, ShadowRayQueue::View shadowQ, FilmBuffer::View film,
                          cudaStream_t stream) {
    if (spectral) {
        EvalLayeredNeeKernel<true><<<grid, kBlockSize, 0, stream>>>(scene, q, depth, sampleIdx,
                                                                    indirectClamp, shadowQ, film);
    } else {
        EvalLayeredNeeKernel<false><<<grid, kBlockSize, 0, stream>>>(scene, q, depth, sampleIdx,
                                                                     indirectClamp, shadowQ, film);
    }
    CUDA_CHECK_LAST();
}

void LaunchEvalLayeredStackedNee(uint32_t grid, DeviceSceneView scene, MaterialEvalQueue::View q,
                                 uint32_t depth, uint32_t sampleIdx, float indirectClamp,
                                 ShadowRayQueue::View shadowQ, uint32_t filmWidth,
                                 uint32_t samplerCfg, cudaStream_t stream) {
    EvalLayeredStackedNeeKernel<<<grid, kBlockSize, 0, stream>>>(
        scene, q, depth, sampleIdx, indirectClamp, shadowQ, filmWidth, samplerCfg);
    CUDA_CHECK_LAST();
}

void LaunchSampleLayeredBounce(bool spectral, uint32_t grid, DeviceSceneView scene,
                               MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
                               int maxDepth, int rrStartDepth, RayQueue::View nextRays,
                               uint32_t filmWidth, uint32_t samplerCfg, cudaStream_t stream) {
    if (spectral) {
        SampleLayeredBounceKernel<true><<<grid, kBlockSize, 0, stream>>>(
            scene, q, depth, sampleIdx, maxDepth, rrStartDepth, nextRays, filmWidth, samplerCfg);
    } else {
        SampleLayeredBounceKernel<false><<<grid, kBlockSize, 0, stream>>>(
            scene, q, depth, sampleIdx, maxDepth, rrStartDepth, nextRays, filmWidth, samplerCfg);
    }
    CUDA_CHECK_LAST();
}

void LaunchStepSubsurface(uint32_t grid, DeviceSceneView scene, SubsurfaceWalkQueue::View walkQ,
                          uint32_t depth, uint32_t sssStep, uint32_t sampleIdx, int rrStartDepth,
                          float indirectClamp, SssRayQueue::View nextSssRays,
                          RayQueue::View nextRays, ShadowRayQueue::View shadowQ, uint32_t filmWidth,
                          uint32_t samplerCfg, cudaStream_t stream) {
    StepSubsurfaceKernel<<<grid, kBlockSize, 0, stream>>>(scene, walkQ, depth, sssStep, sampleIdx,
                                                          rrStartDepth, indirectClamp, nextSssRays,
                                                          nextRays, shadowQ, filmWidth, samplerCfg);
    CUDA_CHECK_LAST();
}

} // namespace kernels
} // namespace pbrt
