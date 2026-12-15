#include "gpu/wavefront_closure.cuh"

#include "gpu/pixel_probe.cuh"
#include "gpu/wavefront_common.cuh"
#include "gpu/wavefront_hit_shade.cuh"
#include "materials/closure.cuh"
#include "materials/medium_stack.cuh"
#include "sampling/sampler.cuh"

#include <cstddef>

namespace pbrt {
namespace kernels {

static_assert(offsetof(SurfaceClosure, lobes) == 144u,
              "SurfaceClosure::lobes must start at byte offset 144 (9 uint4s)");
static_assert(sizeof(ClosureLobe) == 64u, "ClosureLobe must be 64 bytes (4 uint4s)");
static_assert(alignof(SurfaceClosure) == 16u, "SurfaceClosure must be 16-byte aligned");

__global__ __launch_bounds__(1, 1) void ResetClosureQueuesKernel(uint32_t* standardCount,
                                                                 uint32_t* specialCount) {
    if (standardCount != nullptr) {
        standardCount[kClosureCounterTotal] = 0u;
        standardCount[kClosureCounterBucketMask] = 0u;
        standardCount[kClosureCounterMatteEnd] = 0u;
        standardCount[kClosureCounterGlossyEnd] = 0u;
    }
    if (specialCount != nullptr) {
        specialCount[kClosureCounterTotal] = 0u;
        specialCount[kClosureCounterBucketMask] = 0u;
        specialCount[kClosureCounterMatteEnd] = 0u;
        specialCount[kClosureCounterGlossyEnd] = 0u;
    }
}

PBRT_HD uint32_t PackClosureHitFlags(uint32_t matIdFlags, bool hasLayeredBotExt = false) {
    uint32_t flags = kClosureHitFlagNone;
    if ((matIdFlags & kMatFlagPrimaryAov) != 0u) flags |= kClosureHitFlagPrimaryAov;
    if ((matIdFlags & kMatFlagFromAreaLight) != 0u) flags |= kClosureHitFlagFromAreaLight;
    if ((matIdFlags & kMatFlagFromNonSms) != 0u) flags |= kClosureHitFlagFromNonSms;
    if ((matIdFlags & kMatFlagHasTangent) != 0u) flags |= kClosureHitFlagHasTangent;
    if ((matIdFlags & kMatFlagDeferredAlpha) != 0u) flags |= kClosureHitFlagDeferredAlpha;
    if (hasLayeredBotExt) flags |= kClosureHitFlagHasLayeredBotExt;
    return flags;
}

PBRT_D void StoreClosureEmissionSoARaw(uint4* __restrict__ closureVecs, uint32_t capacity,
                                       uint32_t slot, const Vec3f& emit) {
#if defined(__CUDA_ARCH__)
    closureVecs[8u * static_cast<size_t>(capacity) + slot] =
        make_uint4(__float_as_uint(emit.x), __float_as_uint(emit.y), __float_as_uint(emit.z), 0u);
#else
    (void)closureVecs;
    (void)capacity;
    (void)slot;
    (void)emit;
#endif
}

PBRT_D_NOINLINE void ApplyClosureRegularizationSoARawDev(uint4* __restrict__ closureVecs,
                                                         uint32_t capacity, uint32_t slot,
                                                         float minRoughness) {
    ClosureQueue::View tmpQ{};
    tmpQ.closureVecs = closureVecs;
    tmpQ.capacity = capacity;
    SurfaceClosure c{};
    LoadClosureSoADev(tmpQ, slot, &c);
    ApplyClosureRegularization(&c, minRoughness);
    StoreClosureSoADev(tmpQ, slot, c);
}

PBRT_D void CopyClosureHitPassthroughDev(const ClosureQueue::View& dstQ, uint32_t dst,
                                         const MaterialEvalQueue::View& q, uint32_t src,
                                         uint32_t depth, uint32_t nsOct, uint32_t dpduOct,
                                         uint32_t hitFlags) {
    dstQ.px[dst] = q.px[src];
    dstQ.py[dst] = q.py[src];
    dstQ.pz[dst] = q.pz[src];
    dstQ.errDist[dst] = q.errDist[src];
    dstQ.woOct[dst] = q.woOct[src];
    dstQ.ngOct[dst] = q.ngOct[src];
    dstQ.nsOct[dst] = nsOct;
    dstQ.dpduOct[dst] = dpduOct;
    dstQ.betaR[dst] = q.betaR[src];
    dstQ.betaG[dst] = q.betaG[src];
    dstQ.betaB[dst] = q.betaB[src];
    dstQ.pixelIdx[dst] = q.pixelIdx[src];
    dstQ.hitFlags[dst] = hitFlags;
    dstQ.rayDepthState[dst] =
        (q.rayDepthState != nullptr) ? q.rayDepthState[src] : PackRayDepthState(depth, 0u);
    dstQ.coneWidth[dst] = (q.coneWidth != nullptr) ? q.coneWidth[src] : 0.0f;
    dstQ.coneSpread[dst] = (q.coneSpread != nullptr) ? q.coneSpread[src] : 0.0f;
    dstQ.rayTime[dst] = (q.rayTime != nullptr) ? q.rayTime[src] : 0.0f;
    CopyMediumStackSlot(dstQ.medStackIds, dstQ.medStackMeta, dstQ.capacity, dst, q.medStackIds,
                        q.medStackMeta, q.capacity, src);
    if (dstQ.heroLambda != nullptr) {
        dstQ.heroLambda[dst] = (q.heroLambda != nullptr) ? q.heroLambda[src] : 0.0f;
    }
    if (dstQ.betaW != nullptr) {
        dstQ.betaW[dst] = (q.betaW != nullptr) ? q.betaW[src] : 0.0f;
    }
    if (dstQ.objectId != nullptr) {
        dstQ.objectId[dst] = (q.objectId != nullptr) ? q.objectId[src] : 0u;
    }
    if (dstQ.rayDiff != nullptr) {
        dstQ.rayDiff[dst] = (q.rayDiff != nullptr) ? q.rayDiff[src] : GpuRayDiff::Invalid();
    }
    if (dstQ.pathState != nullptr) {
        dstQ.pathState[dst] = (q.pathState != nullptr) ? q.pathState[src] : 0u;
    }
}

struct ComplexEvalQueueView {
    const uint32_t* ngOct = nullptr;
    const uint32_t* nsOct = nullptr;
    const uint32_t* dpduOct = nullptr;
    const float* uvX = nullptr;
    const float* uvY = nullptr;
    const float4* uvGrad = nullptr;
    const float* coneFootprint = nullptr;
    const uint32_t* vcolPacked = nullptr;
    const GpuResolvedProcMat* procResolved = nullptr;
    const uint32_t* pathState = nullptr;
};

__device__ __forceinline__ ComplexEvalQueueView
MakeComplexEvalQueueView(const MaterialEvalQueue::View& q) {
    return ComplexEvalQueueView{q.ngOct,        q.nsOct,    q.dpduOct,       q.uvX,
                                q.uvY,          q.uvGrad,   q.coneFootprint, q.vcolPacked,
                                q.procResolved, q.pathState};
}

struct LayeredClosureDstView {
    uint4* stdVecs = nullptr;
    uint32_t* stdCount = nullptr;
    uint32_t stdCap = 0u;
    uint4* specVecs = nullptr;
    uint32_t* specCount = nullptr;
    uint32_t specCap = 0u;
    GpuMaterial* layeredBotMat = nullptr;
    GpuMaterialExt* layeredBotExt = nullptr;
};

PBRT_D void ResolveLayeredCollapsedTierDev(const GpuMaterial& topMat, const GpuMaterial& botMat,
                                           const GpuMaterialExt* botExtPtr,
                                           const GpuMaterial* materials,
                                           const GpuMaterialExt* materialExt, uint32_t matId,
                                           float mediumEta1, bool* isLayeredOut,
                                           bool* isStdTierOut) {
    const GpuMaterial* cur = &topMat;
    const GpuMaterialExt* curExt = LookupMaterialExtPtr(materialExt, topMat.flags, matId);
    uint32_t curId = matId;
    const GpuMaterial* layBot = &botMat;
    const GpuMaterialExt* layBotExt = botExtPtr;
    const uint32_t matCount = (materials != nullptr) ? 0xFFFFFFFFu : 0u;
    for (int pass = 0; pass < 2; ++pass) {
        if (static_cast<MaterialType>(cur->type) == MaterialType::kMix) {
            float uStep = 0.5f;
            for (int d = 0; d < 4 && static_cast<MaterialType>(cur->type) == MaterialType::kMix;
                 ++d) {
                const GpuMaterialExt* mixExt =
                    (curExt != nullptr) ? curExt
                                        : closure_detail::LookupMaterialExtSafe(
                                              materials, materialExt, matCount, curId, false);
                if (mixExt == nullptr || materials == nullptr) break;
                float wMix = Clamp(mixExt->mixAmount, 0.0f, 1.0f);
                bool pick1 = (uStep < wMix);
                uint32_t nextId = pick1 ? mixExt->mixMatId1 : mixExt->mixMatId0;
                const GpuMaterial* nextMat =
                    closure_detail::LookupMaterialSafe(materials, matCount, nextId);
                if (nextMat == nullptr) break;
                uStep = pick1 ? Clamp(uStep / fmaxf(1e-6f, wMix), 0.0f, 0.999999f)
                              : Clamp((uStep - wMix) / fmaxf(1e-6f, 1.0f - wMix), 0.0f, 0.999999f);
                curId = nextId;
                cur = nextMat;
                curExt = closure_detail::LookupMaterialExtSafe(
                    materials, materialExt, matCount, curId,
                    static_cast<MaterialType>(cur->type) != MaterialType::kMix);
            }
        }
        if (static_cast<MaterialType>(cur->type) == MaterialType::kLayered &&
            LayeredShouldCollapse(*cur, fmaxf(1.0f, mediumEta1))) {
            const GpuMaterial* nextPtr = layBot;
            const GpuMaterialExt* nextExt = layBotExt;
            uint32_t botId = cur->layerBottomMatId;
            if (nextPtr == nullptr && botId != closure_detail::kAirMatSentinel) {
                nextPtr = closure_detail::LookupMaterialSafe(materials, matCount, botId);
                if (nextPtr != nullptr) {
                    nextExt = closure_detail::LookupMaterialExtSafe(materials, materialExt,
                                                                    matCount, botId);
                }
            } else if (nextPtr != nullptr && nextExt == nullptr &&
                       botId != closure_detail::kAirMatSentinel) {
                nextExt =
                    closure_detail::LookupMaterialExtSafe(materials, materialExt, matCount, botId);
            }
            if (nextPtr != nullptr) {
                curId = (botId != closure_detail::kAirMatSentinel) ? botId : curId;
                cur = nextPtr;
                curExt = nextExt;
                layBot = nullptr;
                layBotExt = nullptr;
                continue;
            }
        }
        break;
    }
    auto ft = static_cast<MaterialType>(cur->type);
    *isLayeredOut = (ft == MaterialType::kLayered);
    *isStdTierOut =
        !*isLayeredOut && (ft != MaterialType::kHair) && (ft != MaterialType::kSubsurface);
}

PBRT_D_NOINLINE bool EvalLayeredClosureDev(TexLookupView tv, const GpuMaterial* materials,
                                           const GpuMaterialExt* materialExt,
                                           ComplexEvalQueueView qv, LayeredClosureDstView dstV,
                                           uint32_t i, uint32_t matId, uint32_t matIdFlags,
                                           uint32_t bounceCtrl, float mediumEta1,
                                           uint32_t* dstSlotOut, uint32_t* nsOctOut,
                                           uint32_t* dpduOctOut, uint32_t* outFlags) {
    Normal3f ng = DecodeOctNormal(qv.ngOct[i]);
    Normal3f ns = DecodeOctNormal(qv.nsOct[i]);
    bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
    uint32_t dpduOct = hasTangent ? qv.dpduOct[i] : 0u;
    Vec2f uv(qv.uvX[i], qv.uvY[i]);
    float4 uvGrad = (qv.uvGrad != nullptr)
                        ? qv.uvGrad[i]
                        : MakeIsoUvGrad((qv.coneFootprint != nullptr) ? qv.coneFootprint[i] : 0.0f);

    GpuMaterial topMat{};
    ResolveLayeredTopTexturesView(tv, materials, materialExt, matId, matIdFlags, uv, uvGrad, ng,
                                  &topMat, &ns, &dpduOct);
    Vec3f procEmit(-1.0f, -1.0f, -1.0f);
    if (qv.procResolved != nullptr && (topMat.flags & kMatFlagProcedural) != 0u) {
        ApplyResolvedProcMatDev(qv.procResolved[i], &topMat, &procEmit);
    }

    uint32_t botId = 0xFFFFFFFFu;
    GpuMaterial botMat{};
    GpuMaterialExt botExt{};
    bool botHasExt = false;
    ResolveLayeredBottomMaterialView(tv, materials, materialExt, &topMat, uv, uvGrad, ns, &botId,
                                     &botMat, &botExt, &botHasExt);
    if (qv.procResolved != nullptr && (topMat.flags & kMatFlagProcedural) != 0u) {
        const GpuResolvedProcMat& rp = qv.procResolved[i];
        if ((rp.channelMask & (1u << 0u)) != 0u) {
            botMat.albedo = (rp.albedoReplace != 0u) ? rp.albedo : (botMat.albedo * rp.albedo);
        }
    }
    ApplyVertexColorModulation(qv.vcolPacked, i, &botMat,
                               static_cast<MaterialType>(botMat.type) ==
                                   MaterialType::kTranslucent);

    bool regularize = (qv.pathState != nullptr) && IsPathRegularizationEnabled(bounceCtrl) &&
                      PathHasNonSpecular(qv.pathState[i]);
    if (regularize) {
        ApplyPathRegularization(&botMat, bounceCtrl, qv.pathState[i]);
    }

    bool isLayeredClosure = false;
    bool isStdTier = false;
    ResolveLayeredCollapsedTierDev(topMat, botMat, botHasExt ? &botExt : nullptr, materials,
                                   materialExt, matId, mediumEta1, &isLayeredClosure, &isStdTier);

    uint4* dstVecs = isStdTier ? dstV.stdVecs : dstV.specVecs;
    uint32_t* dstCount = isStdTier ? dstV.stdCount : dstV.specCount;
    uint32_t dstCap = isStdTier ? dstV.stdCap : dstV.specCap;
    if (dstVecs == nullptr || dstCount == nullptr) return false;
    uint32_t dst = WarpAtomicInc(dstCount);
    if (dst >= dstCap) return false;

    const GpuMaterialExt* topExtPtr = LookupMaterialExtPtr(materialExt, topMat.flags, matId);
    ClosureBuildParams bp{};
    bp.mediumEta1 = mediumEta1;
    bp.hairH = Clamp(2.0f * uv.y - 1.0f, -1.0f, 1.0f);
    bp.matId = matId;
    bp.materials = materials;
    bp.materialExt = materialExt;
    bp.materialCount = (materials != nullptr) ? 0xFFFFFFFFu : 0u;
    bp.layeredBotMat = &botMat;
    bp.layeredBotExt = botHasExt ? &botExt : nullptr;

    BuildClosureIntoSoA<true>(dstVecs, dstCap, dst, topMat, topExtPtr, bp);
    if (regularize) {
        ApplyClosureRegularizationSoARawDev(dstVecs, dstCap, dst, kPathRegularizeMinRoughness);
    }

    Vec3f emit(0.0f);
    if (isLayeredClosure) {
        Vec3f aovAlb = ClampVec(botMat.albedo, 0.0f, 1.0f);
        auto botType = static_cast<MaterialType>(botMat.type);
        if (MaxComponent(aovAlb) <= 0.0f && botType == MaterialType::kMirror) {
            aovAlb = ClampVec(botMat.specular, 0.0f, 1.0f);
        }
        float aovMetal = (botType == MaterialType::kMetal || botType == MaterialType::kMirror)
                             ? 1.0f
                             : Clamp(botMat.metallic, 0.0f, 1.0f);
        const size_t stride = static_cast<size_t>(dstCap);
        uint4 h6 = dstVecs[6u * stride + dst];
        h6.w = __float_as_uint(aovMetal);
        dstVecs[6u * stride + dst] = h6;
        uint4 h7 = dstVecs[7u * stride + dst];
        dstVecs[7u * stride + dst] = make_uint4(
            __float_as_uint(aovAlb.x), __float_as_uint(aovAlb.y), __float_as_uint(aovAlb.z), h7.w);
        emit = ComputeSurfaceEmissionColorViewDev(tv, topMat, topExtPtr, procEmit, uv, uvGrad);
    } else {
        emit = ((botMat.flags & kMatFlagUnlit) != 0u)
                   ? botMat.albedo
                   : ComputeSurfaceEmissionColorViewDev(tv, botMat, botHasExt ? &botExt : nullptr,
                                                        procEmit, uv, uvGrad);
    }
    StoreClosureEmissionSoARaw(dstVecs, dstCap, dst, emit);

    bool writeBotExt =
        !isStdTier && isLayeredClosure && botHasExt && (dstV.layeredBotExt != nullptr);
    if (!isStdTier && isLayeredClosure && dstV.layeredBotMat != nullptr) {
        dstV.layeredBotMat[dst] = botMat;
    }
    if (writeBotExt) {
        dstV.layeredBotExt[dst] = botExt;
    }
    *dstSlotOut = dst;
    *nsOctOut = EncodeOctUnit(ns);
    *dpduOctOut = dpduOct;
    *outFlags = (isStdTier ? 1u : 0u) | (writeBotExt ? 2u : 0u);
    return true;
}

PBRT_D_NOINLINE void
EvalStandardClosureComplexDev(TexLookupView tv, const GpuMaterial* materials,
                              const GpuMaterialExt* materialExt, ComplexEvalQueueView qv,
                              uint4* __restrict__ dstVecs, uint32_t dstCap, uint32_t dstSlot,
                              uint32_t i, uint32_t matId, uint32_t matIdFlags, float mediumEta1,
                              uint32_t bounceCtrl, uint32_t* nsOctOut, uint32_t* dpduOctOut) {
    Normal3f ng = DecodeOctNormal(qv.ngOct[i]);
    Normal3f ns = DecodeOctNormal(qv.nsOct[i]);
    bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
    uint32_t dpduOct = hasTangent ? qv.dpduOct[i] : 0u;
    Vec2f uv(qv.uvX[i], qv.uvY[i]);

    GpuMaterial mat = materials[matId];
    const GpuMaterialExt* matExtPtr = LookupMaterialExtPtr(materialExt, mat.flags, matId);
    GpuMaterialExt matExtLoc{};
    GpuMaterialExt* matExtMut = nullptr;
    if (matExtPtr != nullptr) {
        matExtLoc = *matExtPtr;
        matExtMut = &matExtLoc;
    }

    float4 uvGrad = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tv.textureCount > 0u) {
        if (qv.uvGrad != nullptr) {
            uvGrad = qv.uvGrad[i];
        } else {
            float fp = (qv.coneFootprint != nullptr) ? qv.coneFootprint[i] : 0.0f;
            uvGrad = MakeIsoUvGrad(fp);
        }
        float toksvigVar = 0.0f;
        bool hasBump = (mat.normalTexId >= 0 || mat.bumpTexId >= 0 ||
                        (matExtPtr != nullptr && matExtPtr->coatNormalTexId >= 0));
        if (hasBump) {
            toksvigVar = ApplySurfaceNormalAndBumpView(tv, mat, matExtPtr, matIdFlags, uv, uvGrad,
                                                       ng, dpduOct, &ns);
        }
        if (mat.albedoTexId >= 0 && static_cast<uint32_t>(mat.albedoTexId) < tv.textureCount) {
            float4 texel = SampleTexGradViewDev(tv, mat.albedoTexId, uv.x, uv.y, uvGrad);
            Vec3f texCol(texel.x, texel.y, texel.z);
            mat.albedo *= texCol;
            if (static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent) {
                mat.k *= texCol;
            }
        }
        if (mat.roughMetalTexId >= 0 &&
            static_cast<uint32_t>(mat.roughMetalTexId) < tv.textureCount) {
            float4 rm = SampleTexGradViewDev(tv, mat.roughMetalTexId, uv.x, uv.y, uvGrad);
            if (static_cast<MaterialCategory>(mat.category) == MaterialCategory::kMatte) {
                mat.roughness = Clamp(mat.roughness * rm.y, 0.0f, 1.0f);
                mat.roughnessV = mat.roughness;
            } else if ((mat.flags & kMatFlagAnisoRoughTex) != 0u) {
                mat.roughness = fmaxf(0.02f, mat.roughness * rm.y);
                mat.roughnessV = fmaxf(0.02f, mat.roughnessV * rm.x);
            } else {
                mat.roughness = fmaxf(0.02f, mat.roughness * rm.y);
                mat.roughnessV = fmaxf(0.02f, mat.roughnessV * rm.y);
                mat.metallic = Clamp(mat.metallic * rm.z, 0.0f, 1.0f);
            }
        }
        if (mat.specularTexId >= 0 && static_cast<uint32_t>(mat.specularTexId) < tv.textureCount) {
            float4 texel = SampleTexGradViewDev(tv, mat.specularTexId, uv.x, uv.y, uvGrad);
            Vec3f specCol(texel.x, texel.y, texel.z);
            mat.specular *= specCol;
            if (static_cast<MaterialType>(mat.type) == MaterialType::kMirror) {
                mat.albedo *= specCol;
            }
        }
        if (matExtPtr != nullptr) {
            ApplyMaterialExtTexturesView(tv, matExtPtr, uv, uvGrad, ns, &mat,
                                         hasTangent ? &dpduOct : nullptr, matExtMut);
        }
        if (toksvigVar > 0.0f) {
            ApplyToksvigRoughness(toksvigVar, &mat);
        }
    }

    Vec3f procEmit(-1.0f, -1.0f, -1.0f);
    if (qv.procResolved != nullptr && (mat.flags & kMatFlagProcedural) != 0u) {
        const GpuResolvedProcMat rp = qv.procResolved[i];
        ApplyResolvedProcMatDev(rp, &mat, &procEmit);
        if (static_cast<MaterialType>(mat.type) == MaterialType::kMirror &&
            (rp.channelMask & (1u << 0u)) != 0u) {
            mat.specular = (rp.albedoReplace != 0u) ? rp.albedo : (mat.specular * rp.albedo);
        }
    }
    ApplyVertexColorModulation(qv.vcolPacked, i, &mat,
                               static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent);

    ClosureBuildParams bp{};
    bp.mediumEta1 = mediumEta1;
    bp.matId = matId;
    bp.materials = materials;
    bp.materialExt = materialExt;
    bp.materialCount = 0xFFFFFFFFu;
    BuildClosureIntoSoA<false>(dstVecs, dstCap, dstSlot, mat, matExtMut, bp);

    Vec3f emit = ((mat.flags & kMatFlagUnlit) != 0u)
                     ? mat.albedo
                     : ComputeSurfaceEmissionColorViewDev(tv, mat, matExtMut, procEmit, uv, uvGrad);
    StoreClosureEmissionSoARaw(dstVecs, dstCap, dstSlot, emit);

    if (qv.pathState != nullptr && IsPathRegularizationEnabled(bounceCtrl) &&
        PathHasNonSpecular(qv.pathState[i])) {
        ApplyClosureRegularizationSoARawDev(dstVecs, dstCap, dstSlot, kPathRegularizeMinRoughness);
    }
    *nsOctOut = EncodeOctUnit(ns);
    *dpduOctOut = dpduOct;
}

__device__ __forceinline__ uint32_t EvalOneStandardItemDev(
    const DeviceSceneView& scene, const MaterialEvalQueue::View& q, uint32_t src,
    const ClosureQueue::View& dstQ, uint32_t dst, uint32_t depth, uint32_t bounceCtrl) {
    uint32_t matIdFlags = q.matIdFlags[src];
    uint32_t matId = matIdFlags & kMatIdMask;
    MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, src};
    uint32_t topMedMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
    float mediumEta1 = ResolveIncidentEtaFast(topMedMatId, scene.materials);

    const GpuMaterial& matRef = scene.materials[matId];
    bool hasVcol = (q.vcolPacked != nullptr && q.vcolPacked[src] != 0xFFFFFFFFu);
    bool simpleStandard = (scene.textureCount == 0u) && (q.procResolved == nullptr) && !hasVcol &&
                          ((matRef.flags & (kMatFlagHasExt | kMatFlagProcedural)) == 0u);
    uint32_t nsOct = q.nsOct[src];
    uint32_t dpduOct = ((matIdFlags & kMatFlagHasTangent) != 0u) ? q.dpduOct[src] : 0u;
    uint32_t bucketBits = kClosureBucketAll | kClosureBucketUnpartitioned;
    if (simpleStandard) {
        ClosureBuildParams bp{};
        bp.mediumEta1 = mediumEta1;
        bp.matId = matId;
        BuildClosureIntoSoA<false>(dstQ.closureVecs, dstQ.capacity, dst, matRef, nullptr, bp);
        if (q.pathState != nullptr && IsPathRegularizationEnabled(bounceCtrl) &&
            PathHasNonSpecular(q.pathState[src])) {
            ApplyClosureRegularizationSoARawDev(dstQ.closureVecs, dstQ.capacity, dst,
                                                kPathRegularizeMinRoughness);
        }
        bool hasComplexFlags =
            ((matRef.flags & (kMatFlagUnlit | kMatFlagHoldout | kMatFlagShadowCatcher)) != 0u) ||
            (matRef.clearcoat > 1e-4f) || (Luminance(matRef.sheenColor) > 1e-4f) ||
            (matRef.iridescence > 1e-4f);
        auto mType = static_cast<MaterialType>(matRef.type);
        if (!hasComplexFlags && mType == MaterialType::kMatte) {
            bucketBits = kClosureBucketDiffuse;
        } else if (!hasComplexFlags &&
                   (mType == MaterialType::kMirror || mType == MaterialType::kMetal ||
                    mType == MaterialType::kPlastic)) {
            bucketBits = kClosureBucketGlossy;
        } else if (!hasComplexFlags && mType == MaterialType::kGlass) {
            bucketBits = kClosureBucketGlass;
        } else {
            bucketBits = kClosureBucketGeneral | kClosureBucketUnpartitioned;
        }
    } else {
        EvalStandardClosureComplexDev(MakeTexLookupView(scene), scene.materials, scene.materialExt,
                                      MakeComplexEvalQueueView(q), dstQ.closureVecs, dstQ.capacity,
                                      dst, src, matId, matIdFlags, mediumEta1, bounceCtrl, &nsOct,
                                      &dpduOct);
    }
    CopyClosureHitPassthroughDev(dstQ, dst, q, src, depth, nsOct, dpduOct,
                                 PackClosureHitFlags(matIdFlags, false));
    return bucketBits;
}

__global__ __launch_bounds__(128, 3) void EvalStandardClosuresBatchKernel(
    DeviceSceneView scene, MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, ClosureQueue::View outStandard, uint32_t* outSpecialCount,
    uint32_t depth, uint32_t bounceCtrl) {
    auto clampedCount = [](const MaterialEvalQueue::View& mq) -> uint32_t {
        if (mq.count == nullptr) return 0u;
        uint32_t r = *mq.count;
        return (r < mq.capacity) ? r : mq.capacity;
    };
    uint32_t n0 = clampedCount(matteQ);
    uint32_t n1 = clampedCount(glossyQ);
    uint32_t n2 = clampedCount(glassMirrorQ);
    uint32_t total = n0 + n1 + n2;
    uint32_t outCount = (total < outStandard.capacity) ? total : outStandard.capacity;
    uint32_t n01 = n0 + n1;

    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        if (outStandard.count != nullptr) {
            outStandard.count[kClosureCounterTotal] = outCount;
            outStandard.count[kClosureCounterMatteEnd] = (n0 < outCount) ? n0 : outCount;
            outStandard.count[kClosureCounterGlossyEnd] = (n01 < outCount) ? n01 : outCount;
        }
        if (outSpecialCount != nullptr) *outSpecialCount = 0u;
    }
    if (outCount == 0u || scene.materials == nullptr || outStandard.closureVecs == nullptr) return;

    __shared__ uint32_t sBucketMask;
    if (threadIdx.x == 0u) sBucketMask = 0u;
    __syncthreads();

    uint32_t myBits = 0u;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t dst = blockIdx.x * blockDim.x + threadIdx.x; dst < outCount; dst += stride) {
        if (dst < n0) {
            myBits |=
                EvalOneStandardItemDev(scene, matteQ, dst, outStandard, dst, depth, bounceCtrl);
        } else if (dst < n01) {
            myBits |= EvalOneStandardItemDev(scene, glossyQ, dst - n0, outStandard, dst, depth,
                                             bounceCtrl);
        } else {
            myBits |= EvalOneStandardItemDev(scene, glassMirrorQ, dst - n01, outStandard, dst,
                                             depth, bounceCtrl);
        }
    }
    if (myBits != 0u) {
        atomicOr(&sBucketMask, myBits);
    }
    __syncthreads();
    if (threadIdx.x == 0u && sBucketMask != 0u && outStandard.count != nullptr) {
        atomicOr(&outStandard.count[kClosureCounterBucketMask], sBucketMask);
    }
}

template <bool kAllowSpecial>
__global__ __launch_bounds__(128, kAllowSpecial ? 2 : 3) void EvalSurfaceClosureKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, ClosureQueues::View out, uint32_t depth,
    uint32_t sampleIdx, uint32_t activeWidth, uint32_t samplerCfg, uint32_t bounceCtrl) {
    if (q.count == nullptr || scene.materials == nullptr) return;
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    if constexpr (!kAllowSpecial) {
        if (out.standard.closureVecs == nullptr || out.standard.count == nullptr) return;
        bool wroteStd = false;
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
            uint32_t dst = WarpAtomicInc(out.standard.count);
            if (dst >= out.standard.capacity) continue;
            (void)EvalOneStandardItemDev(scene, q, i, out.standard, dst, depth, bounceCtrl);
            wroteStd = true;
        }
        if (wroteStd) {
            uint32_t fullBits = kClosureBucketAll | kClosureBucketUnpartitioned;
            if ((out.standard.count[kClosureCounterBucketMask] & fullBits) != fullBits) {
                atomicOr(&out.standard.count[kClosureCounterBucketMask], fullBits);
            }
        }
    } else {
        bool wroteStd = false;
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
            uint32_t matIdFlags = q.matIdFlags[i];
            uint32_t matId = matIdFlags & kMatIdMask;

            if (static_cast<MaterialType>(scene.materials[matId].type) == MaterialType::kMix) {
                uint32_t pix = q.pixelIdx[i];
                QmcBounceDims qmc = QmcBounce(depth);
                uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
                uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);
                matId = ResolveMixMaterialIdQmcDev(scene, q, i, matId, sampleKey, qmc, seed,
                                                   samplerCfg);
            }

            MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
            uint32_t topMedMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
            float mediumEta1 = ResolveIncidentEtaFast(topMedMatId, scene.materials);

            auto mType = static_cast<MaterialType>(scene.materials[matId].type);
            if (mType == MaterialType::kLayered) {
                LayeredClosureDstView dstV{out.standard.closureVecs, out.standard.count,
                                           out.standard.capacity,    out.special.closureVecs,
                                           out.special.count,        out.special.capacity,
                                           out.layeredBotMat,        out.layeredBotExt};
                uint32_t dstSlot = 0u;
                uint32_t nsOct = 0u;
                uint32_t dpduOct = 0u;
                uint32_t outFlags = 0u;
                if (EvalLayeredClosureDev(MakeTexLookupView(scene), scene.materials,
                                          scene.materialExt, MakeComplexEvalQueueView(q), dstV, i,
                                          matId, matIdFlags, bounceCtrl, mediumEta1, &dstSlot,
                                          &nsOct, &dpduOct, &outFlags)) {
                    bool isStd = (outFlags & 1u) != 0u;
                    bool writeBotExt = (outFlags & 2u) != 0u;
                    uint32_t hitFlags = PackClosureHitFlags(matIdFlags, writeBotExt);
                    if (isStd) {
                        CopyClosureHitPassthroughDev(out.standard, dstSlot, q, i, depth, nsOct,
                                                     dpduOct, hitFlags);
                        wroteStd = true;
                    } else {
                        CopyClosureHitPassthroughDev(out.special, dstSlot, q, i, depth, nsOct,
                                                     dpduOct, hitFlags);
                    }
                }
                continue;
            }

            Normal3f ng = DecodeOctNormal(q.ngOct[i]);
            Normal3f ns = DecodeOctNormal(q.nsOct[i]);
            bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
            uint32_t dpduOct = hasTangent ? q.dpduOct[i] : 0u;
            Vec2f uv(q.uvX[i], q.uvY[i]);

            GpuMaterial mat = scene.materials[matId];
            const GpuMaterialExt* matExtPtr =
                LookupMaterialExtPtr(scene.materialExt, mat.flags, matId);
            GpuMaterialExt matExtLoc{};
            GpuMaterialExt* matExtMut = nullptr;
            if (matExtPtr != nullptr) {
                matExtLoc = *matExtPtr;
                matExtMut = &matExtLoc;
            }

            Vec3f procEmit = EvalMaterialTexturesAndProc<BsdfCategoryMode::kDynamic>(
                scene, q, i, matId, matIdFlags, uv, ng, &mat, &ns, &dpduOct, matExtMut);

            ClosureBuildParams bp{};
            bp.mediumEta1 = mediumEta1;
            bp.hairH =
                (mType == MaterialType::kHair) ? Clamp(2.0f * uv.y - 1.0f, -1.0f, 1.0f) : 0.0f;
            bp.matId = matId;
            bp.materials = scene.materials;
            bp.materialExt = scene.materialExt;
            bp.materialCount = 0xFFFFFFFFu;

            bool isSpecialTier =
                (mType == MaterialType::kHair || mType == MaterialType::kSubsurface);
            uint4* dstVecs = isSpecialTier ? out.special.closureVecs : out.standard.closureVecs;
            uint32_t* dstCount = isSpecialTier ? out.special.count : out.standard.count;
            uint32_t dstCap = isSpecialTier ? out.special.capacity : out.standard.capacity;
            if (dstVecs == nullptr || dstCount == nullptr) continue;
            uint32_t dst = WarpAtomicInc(dstCount);
            if (dst >= dstCap) continue;
            BuildClosureIntoSoA<true>(dstVecs, dstCap, dst, mat, matExtMut, bp);
            Vec3f emit(0.0f);
            if ((mat.flags & kMatFlagUnlit) != 0u) {
                emit = mat.albedo;
            } else {
                float4 emitGrad = (mat.emissiveTexId >= 0) ? LoadMaterialUvGrad(q, i)
                                                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                emit =
                    ComputeSurfaceEmissionColorDev(scene, mat, matExtMut, procEmit, uv, emitGrad);
            }
            StoreClosureEmissionSoARaw(dstVecs, dstCap, dst, emit);
            if (q.pathState != nullptr && IsPathRegularizationEnabled(bounceCtrl) &&
                PathHasNonSpecular(q.pathState[i])) {
                ApplyClosureRegularizationSoARawDev(dstVecs, dstCap, dst,
                                                    kPathRegularizeMinRoughness);
            }
            uint32_t nsOct = EncodeOctUnit(ns);
            uint32_t hitFlags = PackClosureHitFlags(matIdFlags, false);
            if (isSpecialTier) {
                CopyClosureHitPassthroughDev(out.special, dst, q, i, depth, nsOct, dpduOct,
                                             hitFlags);
            } else {
                CopyClosureHitPassthroughDev(out.standard, dst, q, i, depth, nsOct, dpduOct,
                                             hitFlags);
                wroteStd = true;
            }
        }
        if (wroteStd && out.standard.count != nullptr) {
            uint32_t fullBits = kClosureBucketAll | kClosureBucketUnpartitioned;
            if ((out.standard.count[kClosureCounterBucketMask] & fullBits) != fullBits) {
                atomicOr(&out.standard.count[kClosureCounterBucketMask], fullBits);
            }
        }
    }
}

void LaunchResetClosureQueues(uint32_t* standardCount, uint32_t* specialCount,
                              cudaStream_t stream) {
    if (standardCount == nullptr && specialCount == nullptr) return;
    ResetClosureQueuesKernel<<<1, 1, 0, stream>>>(standardCount, specialCount);
    CUDA_CHECK_LAST();
}

void LaunchEvalSurfaceClosure(bool allowSpecial, uint32_t grid, DeviceSceneView scene,
                              MaterialEvalQueue::View q, ClosureQueues::View out, uint32_t depth,
                              uint32_t sampleIdx, uint32_t activeWidth, uint32_t samplerCfg,
                              uint32_t bounceCtrl, cudaStream_t stream) {
    if (allowSpecial) {
        EvalSurfaceClosureKernel<true><<<grid, kBlockSize, 0, stream>>>(
            scene, q, out, depth, sampleIdx, activeWidth, samplerCfg, bounceCtrl);
    } else {
        EvalSurfaceClosureKernel<false><<<grid, kBlockSize, 0, stream>>>(
            scene, q, out, depth, sampleIdx, activeWidth, samplerCfg, bounceCtrl);
    }
    CUDA_CHECK_LAST();
}

void LaunchEvalStandardClosuresBatch(uint32_t grid, DeviceSceneView scene,
                                     MaterialEvalQueue::View matteQ,
                                     MaterialEvalQueue::View glossyQ,
                                     MaterialEvalQueue::View glassMirrorQ,
                                     ClosureQueue::View outStandard, uint32_t* outSpecialCount,
                                     uint32_t depth, uint32_t bounceCtrl, cudaStream_t stream) {
    EvalStandardClosuresBatchKernel<<<grid, kBlockSize, 0, stream>>>(
        scene, matteQ, glossyQ, glassMirrorQ, outStandard, outSpecialCount, depth, bounceCtrl);
    CUDA_CHECK_LAST();
}

__global__ __launch_bounds__(1,
                             1) void CaptureProbePostClosureKernel(DeviceSceneView scene,
                                                                   ClosureQueues::View closures,
                                                                   GpuPixelProbeBounce* outBounce,
                                                                   const GpuProbeScratch* scratch) {
    if (outBounce == nullptr || scratch == nullptr || scratch->hasRay == 0u) return;
    if ((outBounce->stageFlags & kProbeStageSurfaceQueue) == 0u) return;

    const bool hasStd =
        (closures.standard.count != nullptr && closures.standard.count[kClosureCounterTotal] > 0u);
    const bool hasSpec =
        (closures.special.count != nullptr && closures.special.count[kClosureCounterTotal] > 0u);
    if (!hasStd && !hasSpec) return;

    const ClosureQueue::View q = hasStd ? closures.standard : closures.special;
    Normal3f ng = DecodeOctNormal(q.ngOct[0]);
    Normal3f ns = DecodeOctNormal(q.nsOct[0]);
    Vec3f wo = DecodeOctUnit(q.woOct[0]);
    uint4 h0 = LoadClosureHeader0(q, 0u);
    uint32_t cFlags = h0.x;
    uint32_t matId = h0.y;

    outBounce->geoNormalX = ng.x;
    outBounce->geoNormalY = ng.y;
    outBounce->geoNormalZ = ng.z;
    outBounce->shadingNormalX = ns.x;
    outBounce->shadingNormalY = ns.y;
    outBounce->shadingNormalZ = ns.z;
    outBounce->recMaterialId = static_cast<int32_t>(matId);
    if (scene.materials != nullptr) {
        outBounce->recMaterialCategory =
            static_cast<uint32_t>(ProbeCategoryFromMaterial(scene.materials[matId].category));
    }

    if ((cFlags & kClosureFlagUnlit) != 0u) {
        outBounce->stageFlags |= kProbeStageUnlit;
    }
    if ((cFlags & kClosureFlagHoldout) != 0u) {
        outBounce->stageFlags |= kProbeStageHoldout;
    }
    if ((cFlags & kClosureFlagShadowCatcher) != 0u) {
        outBounce->stageFlags |= kProbeStageShadowCatcher;
    }
    if ((cFlags & kClosureFlagSingleSided) != 0u && Dot(wo, ng) <= 0.0f) {
        outBounce->stageFlags |= kProbeStageBackfaceCulled;
    }
    if ((cFlags & kClosureFlagSubsurface) != 0u) {
        outBounce->stageFlags |= kProbeStageSubsurface;
    }
    if ((cFlags & kClosureFlagInterface) != 0u) {
        outBounce->stageFlags |= kProbeStageInterface;
    }
}

void LaunchCaptureProbePostClosure(DeviceSceneView scene, ClosureQueues::View closures,
                                   GpuPixelProbeBounce* outBounce, const GpuProbeScratch* scratch,
                                   cudaStream_t stream) {
    if (outBounce == nullptr || scratch == nullptr) return;
    CaptureProbePostClosureKernel<<<1, 1, 0, stream>>>(scene, closures, outBounce, scratch);
    CUDA_CHECK_LAST();
}

} // namespace kernels
} // namespace pbrt
