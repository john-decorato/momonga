#include "gpu/wavefront_closure.cuh"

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
    if (standardCount != nullptr) *standardCount = 0u;
    if (specialCount != nullptr) *specialCount = 0u;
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

PBRT_D void StoreClosureCompactDev(SurfaceClosure* __restrict__ dst, const SurfaceClosure& src) {
    const uint4* srcVec = reinterpret_cast<const uint4*>(&src);
    uint4* dstVec = reinterpret_cast<uint4*>(dst);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (uint32_t k = 0u; k < 9u; ++k) {
        dstVec[k] = srcVec[k];
    }
    uint32_t nLobes = (src.lobeCount < kMaxClosureLobes) ? static_cast<uint32_t>(src.lobeCount)
                                                         : kMaxClosureLobes;
    uint32_t lobeVecs = nLobes * 4u;
    for (uint32_t k = 0u; k < lobeVecs; ++k) {
        dstVec[9u + k] = srcVec[9u + k];
    }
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

PBRT_D_NOINLINE void EvalLayeredClosureDev(const DeviceSceneView& scene,
                                           const MaterialEvalQueue::View& q,
                                           const ClosureQueues::View& out, uint32_t i,
                                           uint32_t matId, uint32_t matIdFlags, uint32_t depth,
                                           uint32_t bounceCtrl, float mediumEta1) {
    Normal3f ng = DecodeOctNormal(q.ngOct[i]);
    Normal3f ns = DecodeOctNormal(q.nsOct[i]);
    bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
    uint32_t dpduOct = hasTangent ? q.dpduOct[i] : 0u;
    Vec2f uv(q.uvX[i], q.uvY[i]);
    float4 uvGrad = LoadMaterialUvGrad(q, i);

    GpuMaterial topMat{};
    ResolveLayeredTopTextures(scene, matId, matIdFlags, uv, uvGrad, ng, &topMat, &ns, &dpduOct);
    Vec3f procEmit(-1.0f, -1.0f, -1.0f);
    if (q.procResolved != nullptr && (topMat.flags & kMatFlagProcedural) != 0u) {
        ApplyResolvedProcMatDev(q.procResolved[i], &topMat, &procEmit);
    }

    uint32_t botId = 0xFFFFFFFFu;
    GpuMaterial botMat{};
    GpuMaterialExt botExt{};
    bool botHasExt = false;
    ResolveLayeredBottomMaterial(scene, topMat, uv, uvGrad, ns, &botId, &botMat, &botExt,
                                 &botHasExt);
    if (q.procResolved != nullptr && (topMat.flags & kMatFlagProcedural) != 0u) {
        const GpuResolvedProcMat& rp = q.procResolved[i];
        if ((rp.channelMask & (1u << 0u)) != 0u) {
            botMat.albedo = (rp.albedoReplace != 0u) ? rp.albedo : (botMat.albedo * rp.albedo);
        }
    }
    bool botIsTranslucent = (static_cast<MaterialType>(botMat.type) == MaterialType::kTranslucent);
    ApplyVertexColorModulation(q, i, &botMat, botIsTranslucent);

    bool regularize = (q.pathState != nullptr) && IsPathRegularizationEnabled(bounceCtrl) &&
                      PathHasNonSpecular(q.pathState[i]);
    if (regularize) {
        ApplyPathRegularization(&botMat, bounceCtrl, q.pathState[i]);
    }

    const GpuMaterialExt* topExtPtr = LookupMaterialExtPtr(scene.materialExt, topMat.flags, matId);
    ClosureBuildParams bp{};
    bp.mediumEta1 = mediumEta1;
    bp.hairH = Clamp(2.0f * uv.y - 1.0f, -1.0f, 1.0f);
    bp.matId = matId;
    bp.materials = scene.materials;
    bp.materialExt = scene.materialExt;
    bp.materialCount = (scene.materials != nullptr) ? 0xFFFFFFFFu : 0u;
    bp.layeredBotMat = &botMat;
    bp.layeredBotExt = botHasExt ? &botExt : nullptr;

    SurfaceClosure c = BuildClosureFromMaterial(topMat, topExtPtr, bp);
    if (regularize) {
        ApplyClosureRegularization(&c, kPathRegularizeMinRoughness);
    }

    bool isLayeredClosure = ClosureHasFlag(c, kClosureFlagLayered);
    if (isLayeredClosure) {
        c.aovAlbedo = ClampVec(botMat.albedo, 0.0f, 1.0f);
        auto botType = static_cast<MaterialType>(botMat.type);
        if (MaxComponent(c.aovAlbedo) <= 0.0f && botType == MaterialType::kMirror) {
            c.aovAlbedo = ClampVec(botMat.specular, 0.0f, 1.0f);
        }
        c.aovMetallic = (botType == MaterialType::kMetal || botType == MaterialType::kMirror)
                            ? 1.0f
                            : Clamp(botMat.metallic, 0.0f, 1.0f);
        c.emission = ComputeSurfaceEmissionColorDev(scene, topMat, topExtPtr, procEmit, uv, uvGrad);
    } else {
        c.emission = ((botMat.flags & kMatFlagUnlit) != 0u)
                         ? botMat.albedo
                         : ComputeSurfaceEmissionColorDev(
                               scene, botMat, botHasExt ? &botExt : nullptr, procEmit, uv, uvGrad);
    }

    uint32_t nsOct = EncodeOctUnit(ns);
    if (c.tier == ClosureTier::kStandard) {
        if (out.standard.closures == nullptr || out.standard.count == nullptr) return;
        uint32_t dst = WarpAtomicInc(out.standard.count);
        if (dst >= out.standard.capacity) return;
        StoreClosureCompactDev(&out.standard.closures[dst], c);
        CopyClosureHitPassthroughDev(out.standard, dst, q, i, depth, nsOct, dpduOct,
                                     PackClosureHitFlags(matIdFlags, false));
        return;
    }

    if (out.special.closures == nullptr || out.special.count == nullptr) return;
    uint32_t dst = WarpAtomicInc(out.special.count);
    if (dst >= out.special.capacity) return;
    StoreClosureCompactDev(&out.special.closures[dst], c);
    bool writeBotExt = isLayeredClosure && botHasExt && (out.layeredBotExt != nullptr);
    if (isLayeredClosure && out.layeredBotMat != nullptr) {
        out.layeredBotMat[dst] = botMat;
    }
    if (writeBotExt) {
        out.layeredBotExt[dst] = botExt;
    }
    CopyClosureHitPassthroughDev(out.special, dst, q, i, depth, nsOct, dpduOct,
                                 PackClosureHitFlags(matIdFlags, writeBotExt));
}

template <bool kAllowSpecial>
__global__ __launch_bounds__(128, 2) void EvalSurfaceClosureKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, ClosureQueues::View out, uint32_t depth,
    uint32_t sampleIdx, uint32_t activeWidth, uint32_t samplerCfg, uint32_t bounceCtrl) {
    if (q.count == nullptr || scene.materials == nullptr) return;
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t matIdFlags = q.matIdFlags[i];
        uint32_t matId = matIdFlags & kMatIdMask;

        if constexpr (kAllowSpecial) {
            if (static_cast<MaterialType>(scene.materials[matId].type) == MaterialType::kMix) {
                uint32_t pix = q.pixelIdx[i];
                uint32_t basePair = 4u + depth * 8u;
                uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
                uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);
                matId = ResolveMixMaterialIdQmcDev(scene, q, i, matId, sampleKey, basePair, seed,
                                                   samplerCfg);
            }
        }

        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
        uint32_t topMedMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
        float mediumEta1 = ResolveIncidentEtaFast(topMedMatId, scene.materials);

        auto mType = static_cast<MaterialType>(scene.materials[matId].type);
        if constexpr (kAllowSpecial) {
            if (mType == MaterialType::kLayered) {
                EvalLayeredClosureDev(scene, q, out, i, matId, matIdFlags, depth, bounceCtrl,
                                      mediumEta1);
                continue;
            }
        }

        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
        uint32_t dpduOct = hasTangent ? q.dpduOct[i] : 0u;
        Vec2f uv(q.uvX[i], q.uvY[i]);

        GpuMaterial mat = scene.materials[matId];
        const GpuMaterialExt* matExtPtr = LookupMaterialExtPtr(scene.materialExt, mat.flags, matId);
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
        bp.hairH = (kAllowSpecial && mType == MaterialType::kHair)
                       ? Clamp(2.0f * uv.y - 1.0f, -1.0f, 1.0f)
                       : 0.0f;
        bp.matId = matId;
        bp.materials = scene.materials;
        bp.materialExt = scene.materialExt;
        bp.materialCount = 0xFFFFFFFFu;

        SurfaceClosure c = BuildClosureFromMaterial(mat, matExtMut, bp);
        if ((mat.flags & kMatFlagUnlit) != 0u) {
            c.emission = mat.albedo;
        } else {
            float4 emitGrad = (mat.emissiveTexId >= 0) ? LoadMaterialUvGrad(q, i)
                                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            c.emission =
                ComputeSurfaceEmissionColorDev(scene, mat, matExtMut, procEmit, uv, emitGrad);
        }

        if (q.pathState != nullptr && IsPathRegularizationEnabled(bounceCtrl) &&
            PathHasNonSpecular(q.pathState[i])) {
            ApplyClosureRegularization(&c, kPathRegularizeMinRoughness);
        }

        uint32_t nsOct = EncodeOctUnit(ns);
        uint32_t hitFlags = PackClosureHitFlags(matIdFlags, false);
        if constexpr (kAllowSpecial) {
            if (c.tier == ClosureTier::kSpecial) {
                if (out.special.closures == nullptr || out.special.count == nullptr) continue;
                uint32_t dst = WarpAtomicInc(out.special.count);
                if (dst >= out.special.capacity) continue;
                StoreClosureCompactDev(&out.special.closures[dst], c);
                CopyClosureHitPassthroughDev(out.special, dst, q, i, depth, nsOct, dpduOct,
                                             hitFlags);
                continue;
            }
        }

        if (out.standard.closures == nullptr || out.standard.count == nullptr) continue;
        uint32_t dst = WarpAtomicInc(out.standard.count);
        if (dst >= out.standard.capacity) continue;
        StoreClosureCompactDev(&out.standard.closures[dst], c);
        CopyClosureHitPassthroughDev(out.standard, dst, q, i, depth, nsOct, dpduOct, hitFlags);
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

} // namespace kernels
} // namespace pbrt
