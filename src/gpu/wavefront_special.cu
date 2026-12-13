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
                             const Vec2f& uv, float4 uvGrad, const Normal3f& ns, uint32_t* botIdOut,
                             GpuMaterial* botMatOut, GpuMaterialExt* botExtOut,
                             bool* botHasExtOut) {
    uint32_t botId = (scene.materials != nullptr && topMat.layerBottomMatId != 0xFFFFFFFFu)
                         ? topMat.layerBottomMatId
                         : 0xFFFFFFFFu;
    GpuMaterial bm =
        (botId != 0xFFFFFFFFu) ? scene.materials[botId] : MakeMatteMaterial(topMat.albedo);
    const GpuMaterialExt* bExtPtr =
        (botId != 0xFFFFFFFFu) ? LookupMaterialExtPtr(scene.materialExt, bm.flags, botId) : nullptr;
    if (bExtPtr != nullptr) {
        *botExtOut = *bExtPtr;
    }
    if (scene.textureCount > 0u) {
        if (bm.albedoTexId >= 0 && static_cast<uint32_t>(bm.albedoTexId) < scene.textureCount) {
            float4 t = SampleTexGradDev(scene, bm.albedoTexId, uv.x, uv.y, uvGrad);
            bm.albedo *= Vec3f(t.x, t.y, t.z);
            if (static_cast<MaterialType>(bm.type) == MaterialType::kTranslucent) {
                bm.k *= Vec3f(t.x, t.y, t.z);
            }
        }
        if (bm.specularTexId >= 0 && static_cast<uint32_t>(bm.specularTexId) < scene.textureCount) {
            float4 t = SampleTexGradDev(scene, bm.specularTexId, uv.x, uv.y, uvGrad);
            bm.specular *= Vec3f(t.x, t.y, t.z);
        }
        ApplyRoughMetalTexture(scene, uv, uvGrad, &bm);
        if (bExtPtr != nullptr || bm.extraTexId >= 0) {
            ApplyMaterialExtTextures(scene, bExtPtr, uv, uvGrad, ns, &bm, nullptr, botExtOut);
        }
    }
    *botIdOut = botId;
    *botMatOut = bm;
    *botHasExtOut = (bExtPtr != nullptr);
}

__device__ __noinline__ void ResolveLayeredTopTextures(const DeviceSceneView& scene, uint32_t matId,
                                                       uint32_t matIdFlags, const Vec2f& uv,
                                                       float4 uvGrad, const Normal3f& ng,
                                                       GpuMaterial* matOut, Normal3f* nsInOut,
                                                       uint32_t* dpduOctInOut) {
    GpuMaterial mat = scene.materials[matId];
    const GpuMaterialExt* matExtPtr = LookupMaterialExtPtr(scene.materialExt, mat.flags, matId);
    bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
    if (scene.textureCount > 0u) {
        float toksvigVar = 0.0f;
        if (mat.normalTexId >= 0 || mat.bumpTexId >= 0 ||
            (matExtPtr != nullptr && matExtPtr->coatNormalTexId >= 0)) {
            toksvigVar = ApplySurfaceNormalAndBump(scene, mat, matExtPtr, matIdFlags, uv, uvGrad,
                                                   ng, *dpduOctInOut, nsInOut);
        }
        ApplyRoughMetalTexture(scene, uv, uvGrad, &mat, false, false);
        if (matExtPtr != nullptr || mat.extraTexId >= 0) {
            ApplyMaterialExtTextures(scene, matExtPtr, uv, uvGrad, *nsInOut, &mat,
                                     hasTangent ? dpduOctInOut : nullptr, nullptr);
        }
        if (toksvigVar > 0.0f) {
            ApplyToksvigRoughness(toksvigVar, &mat);
        }
    }
    *matOut = mat;
}

__device__ __noinline__ bool
SampleLayeredNeeLight(const DeviceSceneView& scene, const Point3f& p, float errDist,
                      const Vec3f& wo, const Normal3f& ng, const Normal3f& ns,
                      bool layeredTransGlass, bool botIsTranslucent, uint32_t sampleKey,
                      uint32_t basePair, uint32_t seed, uint32_t samplerCfg, bool spectralMode,
                      float rayTime, float heroLambda, UnifiedNeeSample* out,
                      uint8_t neeVisMask = kVisAll, uint32_t objId = kNoLightLinkObjId) {
    if (!SceneHasAnyLight(scene)) return false;

    Vec2f uLightPos = SampleQmc2D(sampleKey, basePair, seed, samplerCfg);
    float uLightPick = SampleQmc1D(sampleKey, basePair * 2u + 2u, seed, samplerCfg);
    Normal3f nRef = layeredTransGlass ? FaceForward(ns, wo) : ns;
    bool twoSidedCull = !layeredTransGlass && !botIsTranslucent;
    SampleUnifiedLightNEEOut(scene, p, errDist, ng, nRef, twoSidedCull, uLightPick, uLightPos,
                             spectralMode, rayTime, heroLambda, out, neeVisMask, objId);
    return out->valid;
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
        if ((matIdFlags & kMatFlagPrimaryAov) != 0u &&
            (scene.materials[matId].flags & kMatFlagShadowCatcher) != 0u) {
            continue;
        }
        if (static_cast<MaterialType>(scene.materials[matId].type) != MaterialType::kLayered) {
            continue;
        }

        uint32_t pix = q.pixelIdx[i];
        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec2f uv(q.uvX[i], q.uvY[i]);
        float4 uvGrad = LoadMaterialUvGrad(q, i);
        bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
        uint32_t dpduOct = hasTangent ? q.dpduOct[i] : 0u;

        GpuMaterial mat{};
        ResolveLayeredTopTextures(scene, matId, matIdFlags, uv, uvGrad, ng, &mat, &ns, &dpduOct);
        if (q.procResolved != nullptr && (mat.flags & kMatFlagProcedural) != 0u) {
            ApplyResolvedProcMatDev(q.procResolved[i], &mat, nullptr);
        }

        uint32_t botId = 0xFFFFFFFFu;
        GpuMaterial botMat{};
        GpuMaterialExt botExt{};
        bool botHasExt = false;
        ResolveLayeredBottomMaterial(scene, mat, uv, uvGrad, ns, &botId, &botMat, &botExt,
                                     &botHasExt);
        if (q.procResolved != nullptr && (mat.flags & kMatFlagProcedural) != 0u) {
            const GpuResolvedProcMat& rp = q.procResolved[i];
            if ((rp.channelMask & (1u << 0u)) != 0u) {
                botMat.albedo = (rp.albedoReplace != 0u) ? rp.albedo : (botMat.albedo * rp.albedo);
            }
        }
        bool botIsTranslucent =
            (static_cast<MaterialType>(botMat.type) == MaterialType::kTranslucent);
        bool botThinTrans =
            botIsTranslucent ||
            (static_cast<MaterialType>(botMat.type) == MaterialType::kPrincipled && botHasExt &&
             (botExt.diffuseTransmissionWeight > 1e-5f || botExt.subsurfaceWeight > 1e-5f));
        ApplyVertexColorModulation(q, i, &botMat, botIsTranslucent);

        if ((matIdFlags & kMatFlagPrimaryAov) != 0u) {
            AccumulatePrimaryMaterialAov(film, pix, botMat.albedo, ns, wo, mat.roughness,
                                         botMat.metallic);
        }
        if (q.pathState != nullptr && IsPathRegularizationEnabled(film.bounceCtrl)) {
            uint32_t curPs = q.pathState[i];
            ApplyPathRegularization(&mat, film.bounceCtrl, curPs);
            ApplyPathRegularization(&botMat, film.bounceCtrl, curPs);
        }

        bool layeredTransGlass = (static_cast<MaterialType>(botMat.type) == MaterialType::kGlass);
        if (!layeredTransGlass) {
            if ((mat.flags & kMatFlagSingleSided) != 0u && !botThinTrans && Dot(ng, wo) < 0.0f) {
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

        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;

        uint8_t layeredNeeVis = layeredTransGlass
                                    ? static_cast<uint8_t>(kVisGlossy | kVisTransmission)
                                    : static_cast<uint8_t>(kVisGlossy | kVisDiffuse);
        uint32_t layeredObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
        UnifiedNeeSample nee{};
        if (!SampleLayeredNeeLight(scene, p, errDist, wo, ng, ns, layeredTransGlass, botThinTrans,
                                   sampleKey, basePair, seed, film.samplerCfg, kSpectral, rayTime,
                                   kSpectral ? heroLambda : 0.0f, &nee, layeredNeeVis,
                                   layeredObjId)) {
            continue;
        }

        float cosSurf = fabsf(Dot(ns, nee.wi));
        if (cosSurf <= 0.0f) continue;

        float cosSt = cosSurf * ((!layeredTransGlass && !botThinTrans && Dot(ns, nee.wi) > 0.0f)
                                     ? ShadowTerminatorTerm(ng, ns, nee.wi)
                                     : 1.0f);
        Frame frame =
            hasTangent ? Frame::FromZAndTangent(ns, DecodeOctUnit(dpduOct)) : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);
        Vec3f wiLocal = frame.ToLocal(nee.wi);

        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
        uint32_t depthState =
            (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);
        uint32_t topMedMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);

        uint8_t layeredNeeSym = (wiLocal.z * woLocal.z < 0.0f)
                                    ? (botThinTrans ? kLpeTransmitDiffuse : kLpeTransmitGlossy)
                                    : kLpeReflectGlossy;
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
                                 topMedMatId,
                                 kDefaultLayeredSamples,
                                 kDefaultLayeredMaxDepth};
            SpectralBsdfEval lr = EvalLayeredBsdfSpectral4Impl(&call, woLocal, wiLocal);
            PushNeeShadowSpectral4(scene, shadowQ, nee, beta4, lr.f4, lr.pdf, cosSt, surfDepth,
                                   indirectClamp, pix, rayTime, heroLambda, medRef, film.passFilm,
                                   q.pathState, i, layeredNeeSym);
        } else {
            if (static_cast<MaterialType>(botMat.type) == MaterialType::kLayered) {
                continue;
            }
            float eta1 = ResolveIncidentEtaFast(topMedMatId, scene.materials);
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
            PushNeeShadowRgb(scene, shadowQ, nee, beta, Vec3f(lr.x, lr.y, lr.z), lr.w, cosSt,
                             surfDepth, indirectClamp, pix, rayTime, heroLambda, medRef,
                             film.passFilm, q.pathState, i, layeredNeeSym);
        }
    }
}

__global__ __launch_bounds__(128, 2) void EvalLayeredStackedNeeKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    float indirectClamp, ShadowRayQueue::View shadowQ, uint32_t activeWidth, uint32_t samplerCfg,
    uint32_t bounceCtrl, const GpuPassFilmView* passFilm) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t matIdFlags = q.matIdFlags[i];
        uint32_t matId = matIdFlags & kMatIdMask;
        const GpuMaterial& topRef = scene.materials[matId];
        if ((matIdFlags & kMatFlagPrimaryAov) != 0u &&
            (topRef.flags & kMatFlagShadowCatcher) != 0u) {
            continue;
        }
        if (static_cast<MaterialType>(topRef.type) != MaterialType::kLayered) continue;
        if (topRef.layerBottomMatId == 0xFFFFFFFFu) continue;
        const GpuMaterial& botRef = scene.materials[topRef.layerBottomMatId];
        if (static_cast<MaterialType>(botRef.type) != MaterialType::kLayered) continue;

        uint32_t pix = q.pixelIdx[i];
        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec2f uv(q.uvX[i], q.uvY[i]);
        uint32_t dpduOct = ((matIdFlags & kMatFlagHasTangent) != 0u) ? q.dpduOct[i] : 0u;
        float4 uvGrad = LoadMaterialUvGrad(q, i);
        GpuMaterial topMat{};
        ResolveLayeredTopTextures(scene, matId, matIdFlags, uv, uvGrad, ng, &topMat, &ns, &dpduOct);
        if (q.procResolved != nullptr && (topMat.flags & kMatFlagProcedural) != 0u) {
            ApplyResolvedProcMatDev(q.procResolved[i], &topMat, nullptr);
        }
        if (q.pathState != nullptr) {
            ApplyPathRegularizationDev(&topMat, bounceCtrl, q.pathState, i);
        }
        if (Dot(ng, wo) < 0.0f) ng = -ng;
        if (Dot(ns, wo) < 0.0f) ns = -ns;

        uint32_t basePair = 4u + depth * 8u;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);

        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        uint32_t stackedObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
        UnifiedNeeSample nee{};
        if (!SampleLayeredNeeLight(scene, p, errDist, wo, ng, ns, false, false, sampleKey, basePair,
                                   seed, samplerCfg, false, rayTime, 0.0f, &nee,
                                   static_cast<uint8_t>(kVisGlossy | kVisDiffuse), stackedObjId)) {
            continue;
        }
        float cosSurf = fabsf(Dot(ns, nee.wi));
        if (cosSurf <= 0.0f) continue;

        float cosSt =
            cosSurf * ((Dot(ns, nee.wi) > 0.0f) ? ShadowTerminatorTerm(ng, ns, nee.wi) : 1.0f);
        Frame frame = Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);
        Vec3f wiLocal = frame.ToLocal(nee.wi);

        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
        uint32_t depthState =
            (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);
        uint32_t topMedMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
        float eta1 = ResolveIncidentEtaFast(topMedMatId, scene.materials);
        GpuMaterial innerFallback{};
        const GpuMaterial* innerPtr =
            ResolveLayeredInnerBottomPtr(botRef, scene.materials, &innerFallback);
        LayeredEvalCtx lctx{
            &topMat,           &botRef,  nullptr, scene.dielectricELut,   scene.dielectricEAvgLut,
            scene.sheenLtcLut, innerPtr, eta1,    kDefaultLayeredSamples, kDefaultLayeredMaxDepth};
        uint32_t layerSeed = HashCombine(seed, sampleIdx * 0x9E3779B9u + 0x7F4A7C15u);
        float4 lr = EvalLayeredLevel1(&lctx, woLocal, wiLocal, layerSeed);
        Vec3f f(lr.x, lr.y, lr.z);
        if ((nee.isDelta || lr.w > 1e-6f) && Luminance(f) > 0.0f) {
            Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
            float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
            PushNeeShadowRgb(scene, shadowQ, nee, beta, f, lr.w, cosSt, surfDepth, indirectClamp,
                             pix, rayTime, heroLambda, medRef, passFilm, q.pathState, i,
                             kLpeReflectGlossy);
        }
    }
}

template <bool kSpectral>
__global__ __launch_bounds__(128, 2) void SampleLayeredBounceKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, RayQueue::View nextRays, uint32_t activeWidth,
    uint32_t samplerCfg, uint32_t bounceCtrl, const GpuPassFilmView* passFilm) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t depthState =
            (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);
        uint32_t passThrough = UnpackPassThroughCount(depthState);
        if (static_cast<int>(surfDepth) + 1 >= maxDepth) continue;
        uint32_t matIdFlags = q.matIdFlags[i];
        uint32_t matId = matIdFlags & kMatIdMask;
        if ((matIdFlags & kMatFlagPrimaryAov) != 0u &&
            (scene.materials[matId].flags & kMatFlagShadowCatcher) != 0u) {
            continue;
        }
        if (static_cast<MaterialType>(scene.materials[matId].type) != MaterialType::kLayered) {
            continue;
        }

        uint32_t pix = q.pixelIdx[i];
        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
        Vec2f uv(q.uvX[i], q.uvY[i]);
        GpuMaterial mat = scene.materials[matId];
        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
        uint32_t topMedMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
        float coneWidth = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
        float coneSpread = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
        float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
        float4 beta4 = MakeBeta4(beta, betaW);

        uint32_t basePair = 4u + depth * 8u;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);

        const bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
        uint32_t dpduOct = hasTangent ? q.dpduOct[i] : 0u;
        float4 uvGrad = LoadMaterialUvGrad(q, i);
        ResolveLayeredTopTextures(scene, matId, matIdFlags, uv, uvGrad, ng, &mat, &ns, &dpduOct);
        if (q.procResolved != nullptr && (mat.flags & kMatFlagProcedural) != 0u) {
            ApplyResolvedProcMatDev(q.procResolved[i], &mat, nullptr);
        }

        uint32_t botId = 0xFFFFFFFFu;
        GpuMaterial botMat{};
        GpuMaterialExt botExt{};
        bool botHasExt = false;
        ResolveLayeredBottomMaterial(scene, mat, uv, uvGrad, ns, &botId, &botMat, &botExt,
                                     &botHasExt);
        if (q.procResolved != nullptr && (mat.flags & kMatFlagProcedural) != 0u) {
            const GpuResolvedProcMat& rp = q.procResolved[i];
            if ((rp.channelMask & (1u << 0u)) != 0u) {
                botMat.albedo = (rp.albedoReplace != 0u) ? rp.albedo : (botMat.albedo * rp.albedo);
            }
        }
        ApplyVertexColorModulation(
            q, i, &botMat, static_cast<MaterialType>(botMat.type) == MaterialType::kTranslucent);
        if (q.pathState != nullptr && IsPathRegularizationEnabled(bounceCtrl)) {
            uint32_t curPs = q.pathState[i];
            ApplyPathRegularization(&mat, bounceCtrl, curPs);
            ApplyPathRegularization(&botMat, bounceCtrl, curPs);
        }

        const MaterialType botType = static_cast<MaterialType>(botMat.type);
        const bool botThinTrans =
            (botType == MaterialType::kTranslucent) || (botType == MaterialType::kSubsurface) ||
            (botType == MaterialType::kPrincipled && botHasExt &&
             (botExt.diffuseTransmissionWeight > 1e-5f || botExt.subsurfaceWeight > 1e-5f));
        bool layeredTransGlass = (botType == MaterialType::kGlass);
        bool enteringGlass = true;
        if (!layeredTransGlass) {
            if ((mat.flags & kMatFlagSingleSided) != 0u && !botThinTrans && Dot(ng, wo) < 0.0f) {
                continue;
            }
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        } else {
            if (Dot(ng, ns) < 0.0f) ns = -ns;
            enteringGlass = (Dot(ng, wo) > 0.0f);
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
                                 topMedMatId,
                                 1,
                                 kDefaultLayeredMaxDepth};
            SpectralLayeredSample sbs =
                SampleLayeredBsdfSpectral4Impl(&call, woLocal, uBsdf, uChoice);
            bs = sbs.bs;
            if (!bs.valid || bs.pdf <= 1e-6f) continue;
            newBeta4 = Mul4(beta4, sbs.w4);
        } else {
            (void)beta4;
            float eta1 = ResolveIncidentEtaFast(topMedMatId, scene.materials);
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

        if (static_cast<int>(surfDepth) >= rrStartDepth) {
            float qProb = fminf(0.95f, MaxComponent4(newBeta4));
            float uRR = SampleQmc1D(sampleKey, basePair * 2u + 8u, HashCombine(seed, 0x165667B1u),
                                    samplerCfg);
            if (uRR >= qProb) continue;
            newBeta4 = Scale4(newBeta4, 1.0f / fmaxf(qProb, 1e-4f));
        }

        Vec3f wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
        bool twoSidedBounce = layeredTransGlass || botThinTrans;
        uint32_t nextFlags =
            (bs.isDelta ? kPixelFlagSpecular : 0u) | (twoSidedBounce ? kPixelFlagTwoSided : 0u);
        uint8_t nextVisMask =
            bs.isTransmission ? kVisTransmission : (bs.isDiffuse ? kVisDiffuse : kVisGlossy);
        uint32_t nextPathState = 0u;
        if (q.pathState != nullptr) {
            bool isNonSpec = bs.isDiffuse ||
                             (!bs.isDelta && IsNonSpecularRoughness(mat.roughness, mat.roughnessV));
            uint8_t lpeBounceSym =
                ClassifyBsdfLpeSymbol(bs.isDelta, bs.isDiffuse, bs.isTransmission);
            if (!AdvancePathBounceStateDev(
                    bounceCtrl, q.pathState, i,
                    PackBounceAdvanceMeta(nextVisMask, lpeBounceSym, isNonSpec), passFilm,
                    &nextPathState)) {
                continue;
            }
        }
        uint32_t nextDepthState = WithRayVisMask(IncrementSurfaceDepth(depthState), nextVisMask);
        float outSpread = coneSpread + (bs.isDelta ? 0.0f : mat.roughness * 0.25f);
        uint32_t layeredBounceObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
        uint32_t dstIdx = PushDielectricBounceRay(
            scene, q, i, nextRays, medRef, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(newBeta4),
            newBeta4.w, ns, bs.pdf, pix, nextFlags, nextDepthState, coneWidth, outSpread, rayTime,
            heroLambda, layeredTransGlass, bs.isTransmission, bs.isDelta, botId, botMat.flags,
            botMat.eta, enteringGlass, -1.0f, -1.0f, nullptr, nullptr, nextPathState,
            layeredBounceObjId);
        if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
            StoreConeRayDiffDev(nextRays.rayDiff, dstIdx, p, wiWorld, coneWidth, outSpread);
        }
    }
}

__global__ __launch_bounds__(128, 4) void ResolveMixMaterialsKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    uint32_t activeWidth, uint32_t samplerCfg) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u || scene.materials == nullptr || scene.materialExt == nullptr) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t matIdFlags = q.matIdFlags[i];
        uint32_t matId = matIdFlags & kMatIdMask;
        if (static_cast<MaterialType>(scene.materials[matId].type) != MaterialType::kMix) {
            continue;
        }
        uint32_t pix = q.pixelIdx[i];
        uint32_t basePair = 4u + depth * 8u;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);

        for (int mixDepth = 0;
             mixDepth < 4 &&
             static_cast<MaterialType>(scene.materials[matId].type) == MaterialType::kMix;
             ++mixDepth) {
            GpuMaterialExt mixExt = scene.materialExt[matId];
            float wMix = Clamp(mixExt.mixAmount, 0.0f, 1.0f);
            if (mixExt.mixAmountTexId >= 0 &&
                static_cast<uint32_t>(mixExt.mixAmountTexId) < scene.textureCount) {
                float4 mixGrad = LoadMaterialUvGrad(q, i);
                wMix = Clamp(wMix * SampleTexGradDev(scene, mixExt.mixAmountTexId, q.uvX[i],
                                                     q.uvY[i], mixGrad)
                                        .x,
                             0.0f, 1.0f);
            }
            float uMix = SampleQmc1D(
                sampleKey, basePair * 2u + 10u + static_cast<uint32_t>(mixDepth), seed, samplerCfg);
            matId = (uMix < wMix) ? mixExt.mixMatId1 : mixExt.mixMatId0;
        }
        q.matIdFlags[i] = (matIdFlags & ~kMatIdMask) | (matId & kMatIdMask);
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
                float4 mixGrad = LoadMaterialUvGrad(q, i);
                wMix = Clamp(wMix * SampleTexGradDev(scene, mixExt.mixAmountTexId, q.uvX[i],
                                                     q.uvY[i], mixGrad)
                                        .x,
                             0.0f, 1.0f);
            }
            float uMix =
                SampleQmc1D(sampleKey, basePair * 2u + 10u + static_cast<uint32_t>(mixDepth), seed,
                            film.samplerCfg);
            matId = (uMix < wMix) ? mixExt.mixMatId1 : mixExt.mixMatId0;
        }

        auto mType = static_cast<MaterialType>(scene.materials[matId].type);
        if ((matIdFlags & kMatFlagPrimaryAov) != 0u) {
            uint32_t mFlags = scene.materials[matId].flags;
            if ((mFlags & kMatFlagHoldout) != 0u) {
                continue;
            }
            if ((mFlags & kMatFlagShadowCatcher) != 0u) {
                q.matIdFlags[i] = (matIdFlags & ~kMatIdMask) | matId;
                continue;
            }
            if ((matIdFlags & kMatFlagDeferredAlpha) != 0u && mType != MaterialType::kInterface) {
                AddFilmPrimaryAlpha(film, pix, 1.0f);
            }
        }
        if (mType == MaterialType::kLayered) {
            q.matIdFlags[i] = (matIdFlags & ~kMatIdMask) | matId;
            continue;
        }

        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
        Vec2f uv(q.uvX[i], q.uvY[i]);
        GpuMaterial mat = scene.materials[matId];
        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
        uint32_t depthState =
            (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);
        uint32_t passThrough = UnpackPassThroughCount(depthState);
        uint32_t topMedMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
        float coneWidth = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
        float coneSpread = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
        float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
        float4 beta4 = MakeBeta4(beta, betaW);

        if (mType == MaterialType::kInterface) {
            if (passThrough < kMaxInterfacePassThrough && static_cast<int>(surfDepth) < maxDepth) {
                bool enteringIface = (Dot(ng, wo) > 0.0f);
                MediumStack curSt = LoadMediumStack(q.medStackIds, q.medStackMeta, q.capacity, i);
                MediumStack nextSt =
                    ResolveMediumInterfaceTransition(curSt, matId, enteringIface, scene.materials,
                                                     scene.materialExt, 0xFFFFFFFFu, scene.media);
                PushPassThroughInterfaceRay(nextRays, q, i, p, errDist, ng, ns, wo, beta, betaW,
                                            heroLambda, pix, matIdFlags, depthState, passThrough,
                                            surfDepth, maxDepth, nextSt);
            }
            continue;
        }

        const GpuMaterialExt* matExtPtr = LookupMaterialExtPtr(scene.materialExt, mat.flags, matId);
        GpuMaterialExt matExtLoc{};
        if (matExtPtr != nullptr) {
            matExtLoc = *matExtPtr;
        } else {
            InitDefaultMaterialExt(&matExtLoc);
        }

        bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
        uint32_t dpduOct = hasTangent ? q.dpduOct[i] : 0u;

        if (scene.textureCount > 0u) {
            float4 uvGrad = LoadMaterialUvGrad(q, i);
            float toksvigVar = 0.0f;
            if (mat.normalTexId >= 0 || mat.bumpTexId >= 0 ||
                (matExtPtr != nullptr && matExtPtr->coatNormalTexId >= 0)) {
                toksvigVar = ApplySurfaceNormalAndBump(scene, mat, matExtPtr, matIdFlags, uv,
                                                       uvGrad, ng, dpduOct, &ns);
            }
            if (mat.albedoTexId >= 0 &&
                static_cast<uint32_t>(mat.albedoTexId) < scene.textureCount) {
                float4 t = SampleTexGradDev(scene, mat.albedoTexId, uv.x, uv.y, uvGrad);
                mat.albedo *= Vec3f(t.x, t.y, t.z);
                if (static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent) {
                    mat.k *= Vec3f(t.x, t.y, t.z);
                }
            }
            if (mat.specularTexId >= 0 &&
                static_cast<uint32_t>(mat.specularTexId) < scene.textureCount) {
                float4 t = SampleTexGradDev(scene, mat.specularTexId, uv.x, uv.y, uvGrad);
                mat.specular *= Vec3f(t.x, t.y, t.z);
            }
            ApplyRoughMetalTexture(scene, uv, uvGrad, &mat);
            if (matExtPtr != nullptr || mat.extraTexId >= 0) {
                ApplyMaterialExtTextures(scene, matExtPtr, uv, uvGrad, ns, &mat,
                                         hasTangent ? &dpduOct : nullptr, &matExtLoc);
            }
            if (toksvigVar > 0.0f) {
                ApplyToksvigRoughness(toksvigVar, &mat);
            }
        }
        if (q.procResolved != nullptr && (mat.flags & kMatFlagProcedural) != 0u) {
            Vec3f procEmit(-1.0f, -1.0f, -1.0f);
            const GpuResolvedProcMat rp = q.procResolved[i];
            ApplyResolvedProcMatDev(rp, &mat, &procEmit);
            if (mType == MaterialType::kMirror && (rp.channelMask & (1u << 0u)) != 0u) {
                mat.specular = (rp.albedoReplace != 0u) ? rp.albedo : (mat.specular * rp.albedo);
            }
            if (procEmit.x >= 0.0f) {
                matExtLoc.emissionColor = (Luminance(matExtLoc.emissionColor) > 0.0f)
                                              ? (matExtLoc.emissionColor * procEmit)
                                              : procEmit;
            }
        }
        ApplyVertexColorModulation(q, i, &mat, mType == MaterialType::kTranslucent);
        if ((matIdFlags & kMatFlagFromAreaLight) == 0u && matExtLoc.emissionScale > 0.0f &&
            Luminance(matExtLoc.emissionColor) > 0.0f) {
            uint32_t emitPs = (q.pathState != nullptr) ? q.pathState[i] : 0u;
            EmitMaterialSurfaceRadiance(scene, mat, &matExtLoc, uv, LoadMaterialUvGrad(q, i), beta,
                                        betaW, heroLambda, surfDepth, pix, film, emitPs);
        }

        if ((matIdFlags & kMatFlagPrimaryAov) != 0u) {
            Vec3f alb = (mType == MaterialType::kMirror) ? mat.specular : mat.albedo;
            AccumulatePrimaryMaterialAov(film, pix, alb, ns, wo, mat.roughness, mat.metallic);
        }
        if (q.pathState != nullptr && IsPathRegularizationEnabled(film.bounceCtrl)) {
            ApplyPathRegularization(&mat, film.bounceCtrl, q.pathState[i]);
        }

        bool isTransDielectric =
            (mType == MaterialType::kGlass) ||
            (mType == MaterialType::kPrincipled && matExtLoc.transmissionWeight > 1e-5f);
        bool isThinDiffuseTrans =
            (mType == MaterialType::kPrincipled) && !isTransDielectric &&
            (matExtLoc.subsurfaceWeight > 1e-5f || matExtLoc.diffuseTransmissionWeight > 1e-5f);
        bool enteringGlass = true;
        bool isDispersive = false;
        uint64_t packedMedIds = PackSpectralMediumIds(topMedMatId);
        float etaIOver = -1.0f;
        float etaTOver = -1.0f;

        if (!isTransDielectric) {
            if ((mat.flags & kMatFlagSingleSided) != 0u && mType != MaterialType::kTranslucent &&
                mType != MaterialType::kSubsurface && !isThinDiffuseTrans && Dot(ng, wo) < 0.0f) {
                continue;
            }
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        } else {
            if (!ResolveShadingDielectricInterface(
                    scene, q, i, nextRays, mat, matId, matIdFlags, pix, p, errDist, ng, &ns, wo,
                    beta, betaW, heroLambda, depthState, passThrough, surfDepth, maxDepth,
                    topMedMatId, &enteringGlass, &isDispersive, &etaIOver, &etaTOver,
                    &packedMedIds)) {
                continue;
            }
        }

        Frame frame =
            hasTangent ? Frame::FromZAndTangent(ns, DecodeOctUnit(dpduOct)) : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);

        // NEE for Hair, Layered, Uber-Principled, & Mix-resolved materials
        bool hasAnyLight = SceneHasAnyLight(scene);
        bool isSmoothMirror =
            (mType == MaterialType::kMirror) && (mat.roughness < 0.005f && mat.roughnessV < 0.005f);
        bool isSmoothGlass =
            isTransDielectric && (mat.roughness < 0.005f && mat.roughnessV < 0.005f) &&
            (mType == MaterialType::kGlass || matExtLoc.transmissionWeight >= 0.999f);
        bool isSmoothSss = (mType == MaterialType::kSubsurface) &&
                           (mat.roughness < 0.005f && mat.roughnessV < 0.005f);
        if (!isSmoothMirror && !isSmoothGlass && !isSmoothSss && hasAnyLight) {
            Vec2f uLightPos = SampleQmc2D(sampleKey, basePair, seed, film.samplerCfg);
            float uLightPick = SampleQmc1D(sampleKey, basePair * 2u + 2u, seed, film.samplerCfg);
            Normal3f nRef = isTransDielectric ? FaceForward(ns, wo) : ns;
            bool twoSidedCull = (mType != MaterialType::kHair) && !isTransDielectric &&
                                (mType != MaterialType::kTranslucent) && !isThinDiffuseTrans;
            uint8_t specNeeVis = static_cast<uint8_t>(kVisGlossy | kVisDiffuse);
            if (mType == MaterialType::kSubsurface) {
                specNeeVis = static_cast<uint8_t>(kVisGlossy | kVisSss);
            } else if (isTransDielectric) {
                specNeeVis = static_cast<uint8_t>(kVisGlossy | kVisTransmission | kVisDiffuse);
            } else if (mType == MaterialType::kTranslucent) {
                specNeeVis = static_cast<uint8_t>(kVisDiffuse | kVisTransmission);
            }
            uint32_t specObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
            UnifiedNeeSample nee = SampleUnifiedLightNEE(
                scene, p, errDist, ng, nRef, twoSidedCull, uLightPick, uLightPos,
                heroLambda != 0.0f, rayTime, heroLambda, specNeeVis, specObjId);

            if (nee.valid) {
                Vec3f wiLocal = frame.ToLocal(nee.wi);
                float cosSurf = fabsf(Dot(ns, nee.wi));
                float stTerm = (!isTransDielectric && mType != MaterialType::kHair &&
                                mType != MaterialType::kTranslucent && !isThinDiffuseTrans &&
                                Dot(ns, nee.wi) > 0.0f)
                                   ? ShadowTerminatorTerm(ng, ns, nee.wi)
                                   : 1.0f;
                uint8_t specNeeSym = kLpeReflectGlossy;
                if (wiLocal.z * woLocal.z < 0.0f) {
                    specNeeSym = (mType == MaterialType::kTranslucent || isThinDiffuseTrans)
                                     ? kLpeTransmitDiffuse
                                     : kLpeTransmitGlossy;
                } else if (mType == MaterialType::kMatte || mType == MaterialType::kTranslucent) {
                    specNeeSym = kLpeReflectDiffuse;
                }
                if (heroLambda != 0.0f && cosSurf > 0.0f) {
                    float bsdfPdf = 0.0f;
                    float4 f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (mType == MaterialType::kSubsurface) {
                        if (wiLocal.z > 0.0f) {
                            float etaInSss = ResolveIncidentEtaFast(topMedMatId, scene.materials);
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
                        f4 = EvalMaterialBsdfSpectral4<BsdfCategoryMode::kDynamic, false>(
                            scene, mat, matId, woLocal, wiLocal, heroLambda, seed, etaIOver,
                            etaTOver, packedMedIds, enteringGlass, &bsdfPdf, &matExtLoc, hairH);
                    }
                    PushNeeShadowSpectral4(scene, shadowQ, nee, beta4, f4, bsdfPdf,
                                           cosSurf * stTerm, surfDepth, indirectClamp, pix, rayTime,
                                           heroLambda, medRef, film.passFilm, q.pathState, i,
                                           specNeeSym);
                } else if (cosSurf > 0.0f) {
                    float bsdfPdf = 0.0f;
                    Vec3f f(0.0f);
                    float etaIn = ResolveIncidentEtaFast(topMedMatId, scene.materials);
                    if (mType == MaterialType::kSubsurface) {
                        if (wiLocal.z > 0.0f) {
                            float fSss =
                                EvalSssBoundary(woLocal, wiLocal, mat.roughness, mat.roughnessV,
                                                etaIn, fmaxf(1.001f, mat.eta), &bsdfPdf);
                            f = Vec3f(fSss);
                        }
                    } else if (mType == MaterialType::kHair) {
                        float hairH = Clamp(2.0f * q.uvY[i] - 1.0f, -1.0f, 1.0f);
                        f = EvalHairBSDF(mat, woLocal, wiLocal, &bsdfPdf, hairH, &matExtLoc);
                    } else if (mType == MaterialType::kPrincipled) {
                        f = EvalPrincipledUberBSDF(mat, matExtLoc, woLocal, wiLocal, &bsdfPdf,
                                                   etaIOver, etaTOver, scene.dielectricELut,
                                                   scene.dielectricEAvgLut, scene.sheenLtcLut,
                                                   etaIn);
                    } else {
                        f = EvalBSDF(mat, woLocal, wiLocal, &bsdfPdf, &matExtLoc,
                                     scene.dielectricELut, scene.dielectricEAvgLut,
                                     scene.sheenLtcLut, etaIn);
                    }
                    PushNeeShadowRgb(scene, shadowQ, nee, beta, f, bsdfPdf, cosSurf * stTerm,
                                     surfDepth, indirectClamp, pix, rayTime, heroLambda, medRef,
                                     film.passFilm, q.pathState, i, specNeeSym);
                }
            }
        }

        if (static_cast<int>(surfDepth) + 1 >= maxDepth) continue;

        Vec2f uBsdf = SampleQmc2D(sampleKey, basePair + 2u, seed, film.samplerCfg);
        float uChoice = SampleQmc1D(sampleKey, basePair * 2u + 6u, HashCombine(seed, 0x27D4EB2Du),
                                    film.samplerCfg);

        if (mType == MaterialType::kSubsurface) {
            uint32_t hitObjId = (q.objectId != nullptr) ? q.objectId[i] : (matId + 1u);
            float etaInSss = ResolveIncidentEtaFast(topMedMatId, scene.materials);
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
                uint32_t nextPathState = 0u;
                if (q.pathState != nullptr || NeedsPathStateTracking(film.bounceCtrl)) {
                    bool isNonSpec =
                        !bs.isDelta && IsNonSpecularRoughness(mat.roughness, mat.roughnessV);
                    uint8_t sssReflSym = bs.isDelta ? kLpeReflectSpecular : kLpeReflectGlossy;
                    if (!AdvancePathBounceStateDev(
                            film.bounceCtrl, q.pathState, i,
                            PackBounceAdvanceMeta(kVisGlossy, sssReflSym, isNonSpec), film.passFilm,
                            &nextPathState)) {
                        continue;
                    }
                }
                Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
                float outSpread = coneSpread + (bs.isDelta ? 0.0f : mat.roughness * 0.25f);
                uint32_t sssReflObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
                uint32_t dstIdx = PushNextRay(
                    nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(newBeta4), ns, bs.pdf,
                    pix, bs.isDelta ? kPixelFlagSpecular : 0u, medRef,
                    WithRayVisMask(IncrementSurfaceDepth(depthState), kVisGlossy), coneWidth,
                    outSpread, rayTime, heroLambda, newBeta4.w, nextPathState, sssReflObjId);
                if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
                    StoreBounceRayDiffDev(
                        nextRays.rayDiff, dstIdx, q.rayDiff, i, p, q.ngOct[i], q.woOct[i], wiWorld,
                        1.0f, bs.isDelta ? kRayDiffFlagDelta : 0u, coneWidth, outSpread);
                }
            } else {
                uint32_t sssNextPathState = 0u;
                if (q.pathState != nullptr || NeedsPathStateTracking(film.bounceCtrl)) {
                    uint32_t curPs = (q.pathState != nullptr) ? q.pathState[i] : 0u;
                    if (!TryAdvancePathBounceState(film.bounceCtrl, curPs, kVisSss, true,
                                                   &sssNextPathState)) {
                        continue;
                    }
                }
                if (matExtLoc.sssMode == kSssModeBurleyDiffusion) {
                    float burleyEntryW =
                        bs.weight * ((etaSss * etaSss) / fmaxf(1e-6f, etaInSss * etaInSss));
                    float4 b4 = Scale4(beta4, burleyEntryW);
                    if (!IsFinite4(b4) || MaxComponent4(b4) <= 0.0f) continue;

                    uint32_t burleySeed = HashCombine(seed, 0xB3A79C21u);
                    float uAxis =
                        SampleQmc1D(sampleKey, basePair * 2u + 7u, burleySeed, film.samplerCfg);
                    float uChan =
                        SampleQmc1D(sampleKey, basePair * 2u + 9u,
                                    HashCombine(burleySeed, 0x9E3779B9u), film.samplerCfg);
                    Vec2f uDisk =
                        SampleQmc2D(sampleKey, basePair + 5u, HashCombine(burleySeed, 0x517CC1B7u),
                                    film.samplerCfg);

                    float dChan = 1e-4f;
                    if (heroLambda == 0.0f) {
                        Vec3f dVec(sssMfp.x / BurleyScalingFactor(sssAlb.x),
                                   sssMfp.y / BurleyScalingFactor(sssAlb.y),
                                   sssMfp.z / BurleyScalingFactor(sssAlb.z));
                        dChan = (uChan < 0.33333334f) ? dVec.x
                                                      : ((uChan < 0.66666669f) ? dVec.y : dVec.z);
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
                    PushSssRay(sssRaysOut, Ray(pStart, dProbe, l), p, EncodeOctUnit(ns), sssAlb,
                               sssMfp, BetaVec3(b4), hitObjId, matId, sssFlags, pix, medRef,
                               depthState, coneWidth, coneSpread, rayTime, heroLambda, b4.w,
                               sssNextPathState);
                } else {
                    Vec3f wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
                    float4 b4 = Scale4(beta4, bs.weight);
                    if (!IsFinite4(b4) || MaxComponent4(b4) <= 0.0f) continue;
                    Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
                    MediumStack curSt =
                        LoadMediumStack(q.medStackIds, q.medStackMeta, q.capacity, i);
                    MediumStack nextStack =
                        PushMediumEntry(curSt, matId, false, scene.materials, scene.media);
                    PushSssRay(sssRaysOut, Ray(nextOrig, wiWorld, kInfinity), p, EncodeOctUnit(ns),
                               sssAlb, sssMfp, BetaVec3(b4), hitObjId, matId, 0u, pix, nextStack,
                               depthState, coneWidth, coneSpread, rayTime, heroLambda, b4.w,
                               sssNextPathState);
                }
            }
            continue;
        }

        BSDFSample bs{};
        float etaIn = ResolveIncidentEtaFast(topMedMatId, scene.materials);
        if (mType == MaterialType::kHair) {
            float hairH = Clamp(2.0f * q.uvY[i] - 1.0f, -1.0f, 1.0f);
            bs = SampleHairBSDF(mat, woLocal, uBsdf, uChoice, hairH, &matExtLoc);
        } else if (mType == MaterialType::kPrincipled) {
            bs = SamplePrincipledUberBSDF(mat, matExtLoc, woLocal, uBsdf, uChoice, etaIOver,
                                          etaTOver, scene.dielectricELut, scene.dielectricEAvgLut,
                                          scene.sheenLtcLut, etaIn);
        } else if (static_cast<MaterialCategory>(mat.category) == MaterialCategory::kGlassMirror) {
            bs = SampleGlassMirrorBSDF(mat, woLocal, uBsdf, uChoice, etaIOver, etaTOver,
                                       scene.dielectricELut, scene.dielectricEAvgLut);
        } else {
            bs = SampleBSDF(mat, woLocal, uBsdf, uChoice, &matExtLoc, scene.dielectricELut,
                            scene.dielectricEAvgLut, scene.sheenLtcLut, etaIn);
        }
        if (!bs.valid || bs.pdf <= 1e-6f) continue;

        Vec3f wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
        float cosTerm = bs.isDelta ? fabsf(bs.wiLocal.z) : fabsf(Dot(ns, wiWorld));
        float4 newBeta4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (heroLambda != 0.0f) {
            bool termSec = false;
            float hairH =
                (mType == MaterialType::kHair) ? Clamp(2.0f * q.uvY[i] - 1.0f, -1.0f, 1.0f) : 0.0f;
            float4 w4 = EvalSampledBsdfWeight4<BsdfCategoryMode::kDynamic, false>(
                scene, mat, matId, woLocal, bs, packedMedIds, enteringGlass, isDispersive, etaIOver,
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

        if (static_cast<int>(surfDepth) >= rrStartDepth) {
            float qProb = fminf(0.95f, MaxComponent4(newBeta4));
            float uRR = SampleQmc1D(sampleKey, basePair * 2u + 8u, HashCombine(seed, 0x165667B1u),
                                    film.samplerCfg);
            if (uRR >= qProb) continue;
            newBeta4 = Scale4(newBeta4, 1.0f / fmaxf(qProb, 1e-4f));
        }

        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
        bool twoSidedSpec = (mType == MaterialType::kHair) || isTransDielectric ||
                            (mType == MaterialType::kTranslucent) || isThinDiffuseTrans;
        uint32_t nextFlags =
            (bs.isDelta ? kPixelFlagSpecular : 0u) | (twoSidedSpec ? kPixelFlagTwoSided : 0u);
        uint8_t nextVisMask =
            bs.isTransmission ? kVisTransmission : (bs.isDiffuse ? kVisDiffuse : kVisGlossy);
        uint32_t nextPathState = 0u;
        if (q.pathState != nullptr || NeedsPathStateTracking(film.bounceCtrl)) {
            bool isNonSpec = bs.isDiffuse ||
                             (!bs.isDelta && IsNonSpecularRoughness(mat.roughness, mat.roughnessV));
            uint8_t lpeBounceSym =
                ClassifyBsdfLpeSymbol(bs.isDelta, bs.isDiffuse, bs.isTransmission);
            if (!AdvancePathBounceStateDev(
                    film.bounceCtrl, q.pathState, i,
                    PackBounceAdvanceMeta(nextVisMask, lpeBounceSym, isNonSpec), film.passFilm,
                    &nextPathState)) {
                continue;
            }
        }
        uint32_t nextDepthState = WithRayVisMask(IncrementSurfaceDepth(depthState), nextVisMask);
        float outSpread = coneSpread + (bs.isDelta ? 0.0f : mat.roughness * 0.25f);
        float diffEta = 1.0f;
        uint32_t diffFlags = 0u;
        uint32_t dstIdx = PushDielectricBounceRay(
            scene, q, i, nextRays, medRef, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(newBeta4),
            newBeta4.w, ns, bs.pdf, pix, nextFlags, nextDepthState, coneWidth, outSpread, rayTime,
            heroLambda, isTransDielectric, bs.isTransmission, bs.isDelta, matId, mat.flags, mat.eta,
            enteringGlass, etaIOver, etaTOver, &diffEta, &diffFlags, nextPathState,
            (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId);
        if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
            StoreBounceRayDiffDev(nextRays.rayDiff, dstIdx, q.rayDiff, i, p, q.ngOct[i], q.woOct[i],
                                  wiWorld, diffEta, diffFlags, coneWidth, outSpread);
        }
    }
}

__global__ __launch_bounds__(128, 2) void StepSubsurfaceKernel(
    DeviceSceneView scene, SubsurfaceWalkQueue::View sq, uint32_t depth, uint32_t sssStep,
    uint32_t sampleIdx, int rrStartDepth, float indirectClamp, SssRayQueue::View nextSssRays,
    RayQueue::View nextRays, ShadowRayQueue::View shadowQ, uint32_t frameWidth, uint32_t samplerCfg,
    uint32_t bounceCtrl, const GpuPassFilmView* passFilm) {
    (void)bounceCtrl;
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
        Normal3f ng = DecodeOctNormal(sq.ngOct[i]);
        Normal3f ns = DecodeOctNormal(sq.nsOct[i]);
        Point3f entryP(sq.entryPx[i], sq.entryPy[i], sq.entryPz[i]);
        uint32_t entryNOct = sq.sssEntryNOct[i];
        Normal3f entryN = DecodeOctNormal(entryNOct);
        Vec3f albEntry(sq.sssAlbR[i], sq.sssAlbG[i], sq.sssAlbB[i]);
        Vec3f mfpEntry(sq.sssMfpR[i], sq.sssMfpG[i], sq.sssMfpB[i]);
        Vec3f beta(sq.betaR[i], sq.betaG[i], sq.betaB[i]);
        uint32_t sssObjId = sq.sssObjId[i];
        uint32_t sssMatId = sq.sssMatId[i];
        uint32_t sssFlags = sq.sssFlags[i];
        MediumStackRef medRef{sq.medStackIds, sq.medStackMeta, sq.capacity, i};
        uint32_t depthState =
            (sq.rayDepthState != nullptr) ? sq.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);
        uint32_t passThrough = UnpackPassThroughCount(depthState);
        float rayTime = (sq.rayTime != nullptr) ? sq.rayTime[i] : 0.0f;
        float heroLambda = (sq.heroLambda != nullptr) ? sq.heroLambda[i] : 0.0f;
        float betaW = (sq.betaW != nullptr) ? sq.betaW[i] : 0.0f;
        float4 beta4 = MakeBeta4(beta, betaW);
        uint32_t curPathState = (sq.pathState != nullptr) ? sq.pathState[i] : 0u;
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
        bool popSssOnExit = false;

        if ((sssFlags & kSssFlagBurleyProbe) != 0u) {
            Vec3f albEff = albEntry;
            if (mat.albedoTexId >= 0 && scene.textureCount > 0u &&
                static_cast<uint32_t>(mat.albedoTexId) < scene.textureCount) {
                float4 t =
                    SampleTexGradDev(scene, mat.albedoTexId, sq.sssExitUvX[i], sq.sssExitUvY[i],
                                     MakeIsoUvGrad(sq.sssConeFootprint[i]));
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

            exitEtaOut = ResolveIncidentEtaFast(LoadTopDielectricMatIdRef(medRef, scene.materials),
                                                scene.materials);
            popSssOnExit = false;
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
            const GpuMaterialExt* me = LookupMaterialExtPtr(scene.materialExt, mat.flags, sssMatId);
            if (me != nullptr) {
                sssMode = me->sssMode;
                dwivediW = (sssMode == kSssModeRandomWalkDwivedi) ? me->sssDwivediWeight : 0.0f;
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
                           mfpEntry, BetaVec3(newBeta4), sssObjId, sssMatId, 0u, pix, medRef,
                           depthState, sq.coneWidth[i], sq.coneSpread[i], rayTime, heroLambda,
                           newBeta4.w, curPathState);
                continue;
            }

            // Reached same-object boundary: sample rough/smooth dielectric exit
            Normal3f nIn = (Dot(ng, wo) < 0.0f) ? -ng : ng;
            Normal3f nsIn = (Dot(ns, nIn) < 0.0f) ? -ns : ns;
            {
                MediumStack curSt =
                    LoadMediumStack(sq.medStackIds, sq.medStackMeta, sq.capacity, i);
                MediumStack popped = RemoveMediumEntry(curSt, sssMatId, false);
                exitEtaOut = ResolveIncidentEta(popped, scene.materials);
            }
            popSssOnExit = true;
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
                    float4 t =
                        SampleTexGradDev(scene, mat.albedoTexId, sq.sssExitUvX[i], sq.sssExitUvY[i],
                                         MakeIsoUvGrad(sq.sssConeFootprint[i]));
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
                                   sssMatId, 0u, pix, medRef, depthState, sq.coneWidth[i],
                                   sq.coneSpread[i], rayTime, heroLambda, reflBeta4.w,
                                   curPathState);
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
        bool hasAnyLight = SceneHasAnyLight(scene);
        if (doExitNee && hasAnyLight) {
            Vec2f uNeeDir =
                SampleQmc2D(sampleKey, qmcBase + 0u, HashCombine(seed, 0xA24BAED4u), samplerCfg);
            float uPick = SampleQmc1D(sampleKey, qmcBase * 2u + 10u, HashCombine(seed, 0x9E3779B9u),
                                      samplerCfg);
            UnifiedNeeSample nee =
                SampleUnifiedLightNEE(scene, p, errDist, ngSurf, nSurf, true, uPick, uNeeDir,
                                      heroLambda != 0.0f, rayTime, heroLambda, kVisSss, sssObjId);

            if (nee.valid) {
                float cosSurf = fmaxf(0.0f, Dot(nSurf, nee.wi));
                if (cosSurf > 0.0f) {
                    float fExit = 0.0f;
                    float bsdfPdf = 0.0f;
                    if (isBurleyExit) {
                        float etaRel = fmaxf(1.001f, mat.eta) / fmaxf(1e-4f, exitEtaOut);
                        fExit =
                            (1.0f - FresnelDielectric(cosSurf, 1.0f, etaRel)) / (burleyCNorm * kPi);
                        bsdfPdf = CosineHemispherePdf(cosSurf);
                    } else {
                        Vec3f wiLocal = exitFrame.ToLocal(nee.wi);
                        if (wiLocal.z < -1e-6f) {
                            fExit =
                                EvalSssBoundary(rwWoLocal, wiLocal, mat.roughness, mat.roughnessV,
                                                exitEtaIn, exitEtaOut, &bsdfPdf);
                        }
                    }
                    if (fExit > 0.0f && (nee.isDelta || bsdfPdf > 1e-6f)) {
                        float misW = nee.isDelta ? 1.0f : PowerHeuristic(1, nee.pdf, 1, bsdfPdf);
                        float scalarW = fExit * cosSurf * misW / nee.pdf;
                        float4 ld4{};
                        if (EvalScalarNeeShadowLd4(scene, nee.radiance, nee.radianceW, nee.spdId,
                                                   nee.hasTexScale, exitBeta4, scalarW,
                                                   surfDepth > 0u, indirectClamp, heroLambda,
                                                   &ld4)) {
                            uint32_t shadowPix =
                                (surfDepth == 0u) ? (pix | kShadowFlagDirect) : pix;
                            if (popSssOnExit) {
                                MediumStack curSt = LoadMediumStack(sq.medStackIds, sq.medStackMeta,
                                                                    sq.capacity, i);
                                MediumStack popped = RemoveMediumEntry(curSt, sssMatId, false);
                                PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax),
                                              BetaVec3(ld4), shadowPix, rayTime, heroLambda, ld4.w,
                                              popped, curPathState, scene.passRes,
                                              scene.infiniteLightCount, nee.packedShadowLight,
                                              passFilm, kLpeTransmitDiffuse);
                            } else {
                                PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax),
                                              BetaVec3(ld4), shadowPix, rayTime, heroLambda, ld4.w,
                                              medRef, curPathState, scene.passRes,
                                              scene.infiniteLightCount, nee.packedShadowLight,
                                              passFilm, kLpeTransmitDiffuse);
                            }
                        }
                    }
                }
            }
        }

        if (doBounce) {
            Point3f nextOrig = OffsetRayOriginDist(p, errDist, ngSurf, exitWiWorld);
            uint32_t nextDepthState = WithRayVisMask(IncrementSurfaceDepth(depthState),
                                                     exitIsDelta ? kVisGlossy : kVisDiffuse);
            float outSpread = sq.coneSpread[i] + (exitIsDelta ? 0.0f : 0.15f);
            uint32_t dstIdx = 0xFFFFFFFFu;
            uint32_t exitPathState = SetPathNonSpecular(curPathState);
            if (passFilm != nullptr && (passFilm->passAovFlags & kPassAovLpe) != 0u &&
                passFilm->lpeDfa != nullptr) {
                exitPathState = WithLpeState(exitPathState, StepLpeDfa(passFilm->lpeDfa,
                                                                       UnpackLpeState(curPathState),
                                                                       kLpeTransmitDiffuse));
            }
            if (popSssOnExit) {
                MediumStack curSt =
                    LoadMediumStack(sq.medStackIds, sq.medStackMeta, sq.capacity, i);
                MediumStack popped = RemoveMediumEntry(curSt, sssMatId, false);
                dstIdx = PushNextRay(nextRays, Ray(nextOrig, exitWiWorld, kInfinity),
                                     BetaVec3(bounceBeta4), nSurf, exitPdf, pix,
                                     exitIsDelta ? kPixelFlagSpecular : 0u, popped, nextDepthState,
                                     sq.coneWidth[i], outSpread, rayTime, heroLambda, bounceBeta4.w,
                                     exitPathState, sssObjId);
            } else {
                dstIdx = PushNextRay(nextRays, Ray(nextOrig, exitWiWorld, kInfinity),
                                     BetaVec3(bounceBeta4), nSurf, exitPdf, pix,
                                     exitIsDelta ? kPixelFlagSpecular : 0u, medRef, nextDepthState,
                                     sq.coneWidth[i], outSpread, rayTime, heroLambda, bounceBeta4.w,
                                     exitPathState, sssObjId);
            }
            if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
                StoreConeRayDiffDev(nextRays.rayDiff, dstIdx, p, exitWiWorld, sq.coneWidth[i],
                                    outSpread);
            }
        }
    }
}

void LaunchResolveMixMaterials(uint32_t grid, DeviceSceneView scene, MaterialEvalQueue::View q,
                               uint32_t depth, uint32_t sampleIdx, uint32_t filmWidth,
                               uint32_t samplerCfg, cudaStream_t stream) {
    ResolveMixMaterialsKernel<<<grid, kBlockSize, 0, stream>>>(scene, q, depth, sampleIdx,
                                                               filmWidth, samplerCfg);
    CUDA_CHECK_LAST();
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
                                 uint32_t samplerCfg, uint32_t bounceCtrl,
                                 const GpuPassFilmView* passFilm, cudaStream_t stream) {
    EvalLayeredStackedNeeKernel<<<grid, kBlockSize, 0, stream>>>(scene, q, depth, sampleIdx,
                                                                 indirectClamp, shadowQ, filmWidth,
                                                                 samplerCfg, bounceCtrl, passFilm);
    CUDA_CHECK_LAST();
}

void LaunchSampleLayeredBounce(bool spectral, uint32_t grid, DeviceSceneView scene,
                               MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
                               int maxDepth, int rrStartDepth, RayQueue::View nextRays,
                               uint32_t filmWidth, uint32_t samplerCfg, uint32_t bounceCtrl,
                               const GpuPassFilmView* passFilm, cudaStream_t stream) {
    if (spectral) {
        SampleLayeredBounceKernel<true><<<grid, kBlockSize, 0, stream>>>(
            scene, q, depth, sampleIdx, maxDepth, rrStartDepth, nextRays, filmWidth, samplerCfg,
            bounceCtrl, passFilm);
    } else {
        SampleLayeredBounceKernel<false><<<grid, kBlockSize, 0, stream>>>(
            scene, q, depth, sampleIdx, maxDepth, rrStartDepth, nextRays, filmWidth, samplerCfg,
            bounceCtrl, passFilm);
    }
    CUDA_CHECK_LAST();
}

void LaunchStepSubsurface(uint32_t grid, DeviceSceneView scene, SubsurfaceWalkQueue::View walkQ,
                          uint32_t depth, uint32_t sssStep, uint32_t sampleIdx, int rrStartDepth,
                          float indirectClamp, SssRayQueue::View nextSssRays,
                          RayQueue::View nextRays, ShadowRayQueue::View shadowQ, uint32_t filmWidth,
                          uint32_t samplerCfg, uint32_t bounceCtrl, const GpuPassFilmView* passFilm,
                          cudaStream_t stream) {
    StepSubsurfaceKernel<<<grid, kBlockSize, 0, stream>>>(
        scene, walkQ, depth, sssStep, sampleIdx, rrStartDepth, indirectClamp, nextSssRays, nextRays,
        shadowQ, filmWidth, samplerCfg, bounceCtrl, passFilm);
    CUDA_CHECK_LAST();
}

} // namespace kernels
} // namespace pbrt
