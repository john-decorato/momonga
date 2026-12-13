#include "gpu/caustics_sms.cuh"
#include "gpu/path_guiding.cuh"
#include "gpu/restir_di.cuh"
#include "gpu/restir_gi.cuh"
#include "gpu/wavefront_common.cuh"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "materials/bsdf_eval.cuh"
#include "media/medium.cuh"
#include "sampling/sampler.cuh"
#include "spectral/spectral_bsdf.cuh"

namespace pbrt {
namespace kernels {

__device__ __noinline__ void
PopulateRestirGBuffer(PrimaryGBuffer::View restirGb, uint32_t pix, Point3f p, float errDist,
                      Vec3f wo, Normal3f ng, Normal3f ns, const GpuMaterial& mat, Vec3f beta,
                      float betaW, float heroLambda, float rayTime, uint32_t matId, bool hasTangent,
                      uint32_t dpduOct, bool anisoFrame, bool canDi, bool canGi) {
    Normal3f gbNg = (Dot(ng, wo) < 0.0f) ? -ng : ng;
    Normal3f gbNs = (Dot(ns, wo) < 0.0f) ? -ns : ns;
    Frame gbFrame = Frame::FromZ(gbNs);
    if (anisoFrame && fabsf(mat.roughness - mat.roughnessV) > 1e-4f) {
        Vec3f dpduAniso = hasTangent ? DecodeOctUnit(dpduOct) : Vec3f(0.0f);
        gbFrame = Frame::FromZAndTangent(gbNs, dpduAniso);
    }
    restirGb.posErr[pix] = make_float4(p.x, p.y, p.z, errDist);
    restirGb.octFrames[pix] = make_uint4(EncodeOctUnit(gbNg), EncodeOctUnit(gbNs),
                                         EncodeOctUnit(wo), EncodeOctUnit(gbFrame.x));
    restirGb.albedoRoughU[pix] =
        make_float4(mat.albedo.x, mat.albedo.y, mat.albedo.z, mat.roughness);
    restirGb.specRoughV[pix] =
        make_float4(mat.specular.x, mat.specular.y, mat.specular.z, mat.roughnessV);
    restirGb.kEta[pix] = make_float4(mat.k.x, mat.k.y, mat.k.z, mat.eta);
    restirGb.sheenIrid[pix] =
        make_float4(mat.sheenColor.x, mat.sheenColor.y, mat.sheenColor.z, mat.iridescence);
    restirGb.metalCoatTime[pix] =
        make_float4(mat.metallic, mat.clearcoat, mat.clearcoatRoughness, rayTime);
    restirGb.betaLambda[pix] = make_float4(beta.x, beta.y, beta.z, heroLambda);
    if (restirGb.betaW != nullptr) restirGb.betaW[pix] = betaW;
    restirGb.matId[pix] = matId;
    restirGb.valid[pix] = (canDi ? kGbFlagDiValid : 0u) | (canGi ? kGbFlagGiValid : 0u);
}

__device__ __noinline__ void RecordGuidingPathVertex(GuidingPathBuffer::View guidingPaths,
                                                     Point3f p, Point3f worldBoundsMin,
                                                     Vec3f worldBoundsInvDiag, Vec3f wiWorld,
                                                     float bEnterLum, uint32_t pix,
                                                     uint32_t depth) {
    uint32_t gx = pix % guidingPaths.frameWidth;
    uint32_t gy = pix / guidingPaths.frameWidth;
    if (gx < guidingPaths.tileX || gy < guidingPaths.tileY) return;
    uint32_t lx = gx - guidingPaths.tileX;
    uint32_t ly = gy - guidingPaths.tileY;
    uint32_t localPix = ly * guidingPaths.tileW + lx;
    if (lx >= guidingPaths.tileW || localPix >= guidingPaths.capacity) return;
    uint32_t gKey = 0u;
    uint32_t gSlotBase = 0u;
    HashGuidingKeyAndSlot(p, worldBoundsMin, worldBoundsInvDiag, &gKey, &gSlotBase);
    size_t vIdx = static_cast<size_t>(depth) * guidingPaths.capacity + localPix;
    guidingPaths.cellKey[vIdx] = gKey;
    guidingPaths.hashBase[vIdx] = gSlotBase;
    guidingPaths.wiOct[vIdx] = EncodeOctUnit(wiWorld);
    guidingPaths.betaNextLum[vIdx] = bEnterLum;
}

__device__ __noinline__ float4 WriteGiCapFallbackDev(GiSnapshotBuffer::CaptureView giCap,
                                                     uint32_t pix, float4 beta4, float4 newBeta4,
                                                     Vec3f bsF, float bsPdf, float cosTerm,
                                                     float rrProb, float heroLambda) {
    float effPdf = bsPdf * rrProb;
    Vec3f giFallbackBeta =
        (heroLambda != 0.0f)
            ? (Vec3f(MeanActive4(beta4, heroLambda)) * bsF * (cosTerm / fmaxf(1e-7f, effPdf)))
            : BetaVec3(newBeta4);
    giCap.bounceBetaPdf[pix] =
        make_float4(giFallbackBeta.x, giFallbackBeta.y, giFallbackBeta.z, effPdf);
    giCap.giValid[pix] = GiReservoirState::kEmpty;
    return (heroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                               : ((heroLambda > 0.0f) ? make_float4(1.0f, 1.0f, 1.0f, 1.0f)
                                                      : make_float4(1.0f, 1.0f, 1.0f, 0.0f));
}

__device__ __forceinline__ bool IsPrimaryShadowCatcherItem(const DeviceSceneView& scene,
                                                           const MaterialEvalQueue::View& q,
                                                           uint32_t i) {
    uint32_t mf = q.matIdFlags[i];
    return ((mf & kMatFlagPrimaryAov) != 0u) &&
           ((scene.materials[mf & kMatIdMask].flags & kMatFlagShadowCatcher) != 0u);
}

__device__ __noinline__ BSDFSample SampleGlossyMaterialDev(const GpuMaterial& mat, Vec3f woLocal,
                                                           Vec2f uBsdf, float uChoice,
                                                           const GpuMaterialExt* matExt,
                                                           const float* sheenLtcLut, float eta1) {
    return SampleGlossyBSDF(mat, woLocal, uBsdf, uChoice, matExt, sheenLtcLut, eta1);
}

template <BsdfCategoryMode kCategoryMode, bool kRestirMode>
__device__ void
ShadeMaterialItem(uint32_t i, DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth,
                  uint32_t sampleIdx, int maxDepth, int rrStartDepth, float indirectClamp,
                  RayQueue::View nextRays, ShadowRayQueue::View shadowQ, FilmBuffer::View film,
                  PrimaryGBuffer::View restirGb, RestirBounceFlags restirFlags,
                  GiSnapshotBuffer::CaptureView giCap, const GuidingCell* guidingCells = nullptr,
                  GuidingPathBuffer::View guidingPaths = {}, bool enableSmsCaustics = false) {
    uint32_t pix = q.pixelIdx[i];
    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    Normal3f ng = DecodeOctNormal(q.ngOct[i]);
    Normal3f ns = DecodeOctNormal(q.nsOct[i]);
    uint32_t matIdFlags = q.matIdFlags[i];
    uint32_t matId = matIdFlags & kMatIdMask;
    bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;

    Vec2f uv(q.uvX[i], q.uvY[i]);
    GpuMaterial mat = scene.materials[matId];
    auto getMatExt = [&]() -> const GpuMaterialExt* {
        return LookupMaterialExtPtr(scene.materialExt, mat.flags, matId);
    };

    bool isTranslucent = false;
    if constexpr (kCategoryMode == BsdfCategoryMode::kMatte) {
        isTranslucent = (static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent);
    }

    uint32_t dpduOct = hasTangent ? q.dpduOct[i] : 0u;
    if (scene.textureCount > 0u) {
        float4 uvGrad = LoadMaterialUvGrad(q, i);
        auto sampleTexGrad = [&](int32_t texId, float u, float v) -> float4 {
            return SampleTexGradDev(scene, texId, u, v, uvGrad);
        };
        const GpuMaterialExt* extTex = getMatExt();
        float toksvigVar = 0.0f;
        if (mat.normalTexId >= 0 || mat.bumpTexId >= 0 ||
            (extTex != nullptr && extTex->coatNormalTexId >= 0)) {
            toksvigVar = ApplySurfaceNormalAndBump(scene, mat, extTex, matIdFlags, uv, uvGrad, ng,
                                                   dpduOct, &ns);
        }

        if (mat.albedoTexId >= 0 && static_cast<uint32_t>(mat.albedoTexId) < scene.textureCount) {
            float4 texel = sampleTexGrad(mat.albedoTexId, uv.x, uv.y);
            Vec3f texCol(texel.x, texel.y, texel.z);
            mat.albedo *= texCol;
            if constexpr (kCategoryMode == BsdfCategoryMode::kMatte) {
                if (isTranslucent) {
                    mat.k *= texCol;
                }
            }
        }
        ApplyRoughMetalTexture(scene, uv, uvGrad, &mat, kCategoryMode == BsdfCategoryMode::kMatte);
        if constexpr (kCategoryMode != BsdfCategoryMode::kMatte) {
            if (mat.specularTexId >= 0 &&
                static_cast<uint32_t>(mat.specularTexId) < scene.textureCount) {
                float4 texel = sampleTexGrad(mat.specularTexId, uv.x, uv.y);
                Vec3f specCol(texel.x, texel.y, texel.z);
                mat.specular *= specCol;
                if constexpr (kCategoryMode == BsdfCategoryMode::kGlassMirror) {
                    if (static_cast<MaterialType>(mat.type) == MaterialType::kMirror) {
                        mat.albedo *= specCol;
                    }
                }
            }
        }
        if (extTex != nullptr || mat.extraTexId >= 0) {
            ApplyMaterialExtTextures(scene, extTex, uv, uvGrad, ns, &mat,
                                     hasTangent ? &dpduOct : nullptr, nullptr);
        }
        if (toksvigVar > 0.0f) {
            ApplyToksvigRoughness(toksvigVar, &mat);
        }
    }
    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
    float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
    auto getBeta4 = [&]() -> float4 { return MakeBeta4(beta, betaW); };
    auto loadRayTime = [&]() -> float { return (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f; };
    MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
    uint32_t depthState =
        (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
    uint32_t surfDepth = UnpackSurfaceDepth(depthState);
    Vec3f procEmit(-1.0f, -1.0f, -1.0f);
    if (q.procResolved != nullptr && (mat.flags & kMatFlagProcedural) != 0u) {
        const GpuResolvedProcMat rp = q.procResolved[i];
        ApplyResolvedProcMatDev(rp, &mat, &procEmit);
        if constexpr (kCategoryMode == BsdfCategoryMode::kGlassMirror) {
            if (static_cast<MaterialType>(mat.type) == MaterialType::kMirror &&
                (rp.channelMask & (1u << 0u)) != 0u) {
                mat.specular = (rp.albedoReplace != 0u) ? rp.albedo : (mat.specular * rp.albedo);
            }
        }
    }
    ApplyVertexColorModulation(q, i, &mat, isTranslucent);
    if constexpr (kCategoryMode == BsdfCategoryMode::kMatte) {
        if ((mat.flags & kMatFlagUnlit) != 0u) {
            if ((matIdFlags & kMatFlagPrimaryAov) != 0u) {
                AccumulatePrimaryMaterialAov(film, pix, mat.albedo, ns, wo, mat.roughness,
                                             mat.metallic);
            }
            uint32_t emitPs = (q.pathState != nullptr) ? q.pathState[i] : 0u;
            EmitEvaluatedColorRadiance(scene, mat.albedo, beta, betaW, heroLambda, surfDepth, pix,
                                       film, emitPs);
            return;
        }
    }
    if ((matIdFlags & kMatFlagFromAreaLight) == 0u) {
        const GpuMaterialExt* extEm = getMatExt();
        if (procEmit.x >= 0.0f || (extEm != nullptr && extEm->emissionScale > 0.0f &&
                                   Luminance(extEm->emissionColor) > 0.0f)) {
            uint32_t emitPs = (q.pathState != nullptr) ? q.pathState[i] : 0u;
            EmitProceduralOrMaterialRadiance(scene, mat, extEm, procEmit, uv,
                                             LoadMaterialUvGrad(q, i), beta, betaW, heroLambda,
                                             surfDepth, pix, film, emitPs);
        }
    }

    Point3f p(q.px[i], q.py[i], q.pz[i]);
    float errDist = q.errDist[i];
    bool hasAnyLight = SceneHasAnyLight(scene);
    uint8_t restirMask = 0u;
    if constexpr (kCategoryMode != BsdfCategoryMode::kGlassMirror && kRestirMode) {
        bool roughEnoughForRestir = true;
        bool roughEnoughForGi = true;
        if constexpr (kCategoryMode == BsdfCategoryMode::kGlossy) {
            roughEnoughForRestir =
                (mat.roughness >= 0.22f && mat.roughnessV >= 0.22f && mat.clearcoat <= 0.1f);
            roughEnoughForGi = (mat.roughness >= 0.10f || mat.roughnessV >= 0.10f);
        }
        bool hasBeta = (MaxComponent4(getBeta4()) > 0.0f);
        bool canDi = HasRestirBounceFlag(restirFlags, RestirBounceFlags::kDi) && !isTranslucent &&
                     roughEnoughForRestir && hasAnyLight && hasBeta && (pix < restirGb.capacity);
        bool canGi = HasRestirBounceFlag(restirFlags, RestirBounceFlags::kGi) && !isTranslucent &&
                     roughEnoughForGi && hasBeta && (static_cast<int>(surfDepth) + 1 < maxDepth) &&
                     (pix < restirGb.capacity) && (pix < giCap.capacity);
        if (canDi || canGi) {
            PopulateRestirGBuffer(restirGb, pix, p, errDist, wo, ng, ns, mat, beta, betaW,
                                  heroLambda, loadRayTime(), matId, hasTangent, dpduOct,
                                  (kCategoryMode != BsdfCategoryMode::kMatte), canDi, canGi);
            restirMask = static_cast<uint8_t>((canDi ? 1u : 0u) | (canGi ? 2u : 0u));
        }
    }

    if ((matIdFlags & kMatFlagPrimaryAov) != 0u) {
        Vec3f alb = mat.albedo;
        if constexpr (kCategoryMode == BsdfCategoryMode::kGlassMirror) {
            if (static_cast<MaterialType>(mat.type) == MaterialType::kMirror &&
                mat.albedoTexId < 0) {
                alb = mat.specular;
            }
        }
        AccumulatePrimaryMaterialAov(film, pix, alb, ns, wo, mat.roughness, mat.metallic);
    }

    if (q.pathState != nullptr) {
        ApplyPathRegularizationDev(&mat, film.bounceCtrl, q.pathState, i);
    }

    uint32_t topMedMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
    bool isGlass = false;
    bool isSmoothDelta = false;
    bool isDispersive = false;
    bool enteringGlass = true;
    uint64_t packedMedIds = (kCategoryMode == BsdfCategoryMode::kGlassMirror)
                                ? PackSpectralMediumIds(topMedMatId)
                                : 0ull;
    auto getPackedMedIds = [&]() -> uint64_t {
        if constexpr (kCategoryMode == BsdfCategoryMode::kGlassMirror) {
            return packedMedIds;
        } else {
            return PackSpectralMediumIds(topMedMatId);
        }
    };
    float etaIOver = -1.0f;
    float etaTOver = -1.0f;
    if constexpr (kCategoryMode == BsdfCategoryMode::kGlassMirror) {
        auto type = static_cast<MaterialType>(mat.type);
        isGlass = (type == MaterialType::kGlass);
        isSmoothDelta = (mat.roughness < 0.005f && mat.roughnessV < 0.005f);
        if (!isGlass) {
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        } else {
            if (!ResolveShadingDielectricInterface(
                    scene, q, i, nextRays, mat, matId, matIdFlags, pix, p, errDist, ng, &ns, wo,
                    beta, betaW, heroLambda, depthState, UnpackPassThroughCount(depthState),
                    surfDepth, maxDepth, topMedMatId, &enteringGlass, &isDispersive, &etaIOver,
                    &etaTOver, &packedMedIds)) {
                return;
            }
        }
    } else {
        if ((mat.flags & kMatFlagSingleSided) != 0u && !isTranslucent && Dot(ng, wo) < 0.0f) {
            return;
        }
        if (Dot(ng, wo) < 0.0f) ng = -ng;
        if (Dot(ns, wo) < 0.0f) ns = -ns;
    }

    Frame frame = Frame::FromZ(ns);
    if constexpr (kCategoryMode != BsdfCategoryMode::kMatte) {
        if (fabsf(mat.roughness - mat.roughnessV) > 1e-4f && hasTangent) {
            frame = Frame::FromZAndTangent(ns, DecodeOctUnit(dpduOct));
        }
    }
    Vec3f woLocal = frame.ToLocal(wo);

    uint32_t basePair = 4u + depth * 8u;
    uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
    uint32_t sampleKey = ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);

    bool twoSidedCull = !isGlass && !isTranslucent;

    // 1. Direct Lighting (ReSTIR DI at depth 0 if active, else NEE via Unified Light BVH / Env /
    // Dir)
    if ((restirMask & 1u) == 0u && !isSmoothDelta && hasAnyLight) {
        Vec2f uLightPos = SampleQmc2D(sampleKey, basePair, seed, film.samplerCfg);
        float uLightPick = SampleQmc1D(sampleKey, basePair * 2u + 2u, seed, film.samplerCfg);
        Normal3f nRef = isGlass ? FaceForward(ns, wo) : ns;
        uint8_t neeVisMask = kVisAll;
        if constexpr (kCategoryMode == BsdfCategoryMode::kMatte) {
            neeVisMask =
                isTranslucent ? static_cast<uint8_t>(kVisDiffuse | kVisTransmission) : kVisDiffuse;
        } else if constexpr (kCategoryMode == BsdfCategoryMode::kGlossy) {
            neeVisMask =
                (static_cast<MaterialType>(mat.type) == MaterialType::kMetal || mat.metallic > 0.5f)
                    ? kVisGlossy
                    : static_cast<uint8_t>(kVisGlossy | kVisDiffuse);
        } else {
            neeVisMask = isGlass ? static_cast<uint8_t>(kVisGlossy | kVisTransmission) : kVisGlossy;
        }
        uint32_t neeObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
        UnifiedNeeSample nee = SampleUnifiedLightNEE(
            scene, p, errDist, ng, nRef, twoSidedCull, uLightPick, uLightPos, heroLambda != 0.0f,
            loadRayTime(), heroLambda, neeVisMask, neeObjId);

        if (nee.valid) {
            Vec3f wiLocal = frame.ToLocal(nee.wi);
            float cosSurf = fabsf(Dot(ns, nee.wi));
            if (cosSurf > 0.0f) {
                float stTerm = (!isGlass && !isTranslucent && Dot(ns, nee.wi) > 0.0f)
                                   ? ShadowTerminatorTerm(ng, ns, nee.wi)
                                   : 1.0f;
                uint32_t shadowSlot = 0xFFFFFFFFu;
                if (heroLambda != 0.0f) {
                    float bsdfPdf = 0.0f;
                    float4 f4 = EvalMaterialBsdfSpectral4<kCategoryMode>(
                        scene, mat, matId, woLocal, wiLocal, heroLambda, 0u, etaIOver, etaTOver,
                        getPackedMedIds(), enteringGlass, &bsdfPdf);
                    shadowSlot = PushNeeShadowSpectral4Slot(
                        scene, shadowQ, nee, getBeta4(), f4, bsdfPdf, cosSurf * stTerm, surfDepth,
                        indirectClamp, pix, loadRayTime(), heroLambda, medRef);
                } else {
                    float bsdfPdf = 0.0f;
                    Vec3f f(0.0f);
                    if constexpr (kCategoryMode == BsdfCategoryMode::kMatte) {
                        float eta1 = isTranslucent
                                         ? ResolveIncidentEtaFast(topMedMatId, scene.materials)
                                         : 1.0f;
                        f = EvalMatteBSDF(mat, woLocal, wiLocal, &bsdfPdf, eta1);
                    } else if constexpr (kCategoryMode == BsdfCategoryMode::kGlossy) {
                        float eta1 = ResolveIncidentEtaFast(topMedMatId, scene.materials);
                        f = EvalGlossyBSDF(mat, woLocal, wiLocal, &bsdfPdf, getMatExt(),
                                           scene.sheenLtcLut, 1.0f, eta1);
                    } else {
                        f = EvalGlassMirrorBSDF(mat, woLocal, wiLocal, &bsdfPdf, etaIOver, etaTOver,
                                                scene.dielectricELut, scene.dielectricEAvgLut);
                    }
                    shadowSlot = PushNeeShadowRgbSlot(shadowQ, nee, beta, f, bsdfPdf,
                                                      cosSurf * stTerm, surfDepth, indirectClamp,
                                                      pix, loadRayTime(), heroLambda, medRef);
                }
                if (shadowSlot != 0xFFFFFFFFu &&
                    (shadowQ.shadowLinkMask != nullptr || shadowQ.shadowPassTag != nullptr)) {
                    uint8_t neeSym = kLpeReflectGlossy;
                    if constexpr (kCategoryMode == BsdfCategoryMode::kMatte) {
                        neeSym = (isTranslucent && wiLocal.z < 0.0f) ? kLpeTransmitDiffuse
                                                                     : kLpeReflectDiffuse;
                    } else if constexpr (kCategoryMode == BsdfCategoryMode::kGlassMirror) {
                        neeSym = (isGlass && wiLocal.z * woLocal.z < 0.0f) ? kLpeTransmitGlossy
                                                                           : kLpeReflectGlossy;
                    } else if constexpr (!kRestirMode) {
                        if (film.passFilm != nullptr &&
                            (film.passFilm->passAovFlags & kPassAovLpe) != 0u) {
                            neeSym = IsGlossyNeeDiffuseDominant(mat, woLocal, wiLocal)
                                         ? kLpeReflectDiffuse
                                         : kLpeReflectGlossy;
                        }
                    }
                    StoreShadowPassSidecarsDev(shadowQ.shadowLinkMask, shadowQ.shadowPassTag,
                                               shadowSlot, scene.passRes, scene.infiniteLightCount,
                                               nee.packedShadowLight, film.passFilm, q.pathState, i,
                                               neeSym);
                }
            }
        }
    }

    // 2. Indirect Bounce Sample
    if (static_cast<int>(surfDepth) + 1 >= maxDepth) {
        return;
    }

    Vec2f uBsdf = SampleQmc2D(sampleKey, basePair + 2u, seed, film.samplerCfg);
    BSDFSample bs;
    Vec3f wiWorld(0.0f);
    if constexpr (kCategoryMode == BsdfCategoryMode::kMatte ||
                  kCategoryMode == BsdfCategoryMode::kGlossy) {
        uint32_t gSlot =
            (guidingCells != nullptr)
                ? FindGuidingCell(guidingCells, p, scene.worldBoundsMin, scene.worldBoundsInvDiag)
                : kGuidingInvalidCell;
        float alphaGuide =
            (gSlot != kGuidingInvalidCell)
                ? ComputeGuidingAlpha(guidingCells[gSlot], ns, isTranslucent,
                                      kCategoryMode == BsdfCategoryMode::kGlossy, mat.roughness)
                : 0.0f;
        bool sampledByGuiding = false;
        if (alphaGuide > 0.0f) {
            float uBranch = SampleQmc1D(sampleKey, basePair * 2u + 7u,
                                        HashCombine(seed, 0x7F4A7C15u), film.samplerCfg);
            if (uBranch < alphaGuide) {
                sampledByGuiding = true;
                float uPick = SampleQmc1D(sampleKey, basePair * 2u + 8u,
                                          HashCombine(seed, 0x94D049BBu), film.samplerCfg);
                float guidePdf = 0.0f;
                wiWorld = SampleGuidingMixtureHemisphere(guidingCells[gSlot], ns, isTranslucent,
                                                         uBsdf, uPick, &guidePdf);
                Vec3f wiLoc = frame.ToLocal(wiWorld);
                if (wiLoc.z > 1e-4f || (isTranslucent && fabsf(wiLoc.z) > 1e-4f)) {
                    float bsdfPdf = 0.0f;
                    float eta1 = (kCategoryMode == BsdfCategoryMode::kGlossy || isTranslucent)
                                     ? ResolveIncidentEtaFast(topMedMatId, scene.materials)
                                     : 1.0f;
                    Vec3f f = (kCategoryMode == BsdfCategoryMode::kMatte)
                                  ? EvalMatteBSDF(mat, woLocal, wiLoc, &bsdfPdf, eta1)
                                  : EvalGlossyBSDF(mat, woLocal, wiLoc, &bsdfPdf, getMatExt(),
                                                   scene.sheenLtcLut, 1.0f, eta1);
                    float combPdf = (1.0f - alphaGuide) * bsdfPdf + alphaGuide * guidePdf;
                    if (combPdf > 1e-6f && Luminance(f) > 0.0f) {
                        bs.valid = true;
                        bs.f = f;
                        bs.wiLocal = wiLoc;
                        bs.pdf = combPdf;
                        bs.isDelta = false;
                        bs.isTransmission = (wiLoc.z < 0.0f);
                    }
                }
            }
        }
        if (!sampledByGuiding) {
            float uChoice =
                (kCategoryMode == BsdfCategoryMode::kGlossy || isTranslucent || alphaGuide > 0.0f)
                    ? SampleQmc1D(sampleKey, basePair * 2u + 6u, HashCombine(seed, 0x27D4EB2Du),
                                  film.samplerCfg)
                    : 0.5f;
            float eta1 = (kCategoryMode == BsdfCategoryMode::kGlossy || isTranslucent)
                             ? ResolveIncidentEtaFast(topMedMatId, scene.materials)
                             : 1.0f;
            bs = (kCategoryMode == BsdfCategoryMode::kMatte)
                     ? SampleMatteBSDF(mat, woLocal, uBsdf, uChoice, eta1)
                     : SampleGlossyMaterialDev(mat, woLocal, uBsdf, uChoice, getMatExt(),
                                               scene.sheenLtcLut, eta1);
            if (bs.valid) {
                wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
                if (alphaGuide > 0.0f && bs.pdf > 1e-6f) {
                    float guidePdf = EvalGuidingCellPdfHemisphere(guidingCells[gSlot], ns,
                                                                  isTranslucent, wiWorld);
                    bs.pdf = (1.0f - alphaGuide) * bs.pdf + alphaGuide * guidePdf;
                }
            }
        }
    } else {
        float uChoice = SampleQmc1D(sampleKey, basePair * 2u + 6u, HashCombine(seed, 0x27D4EB2Du),
                                    film.samplerCfg);
        bs = SampleGlassMirrorBSDF(mat, woLocal, uBsdf, uChoice, etaIOver, etaTOver,
                                   scene.dielectricELut, scene.dielectricEAvgLut);
        if (bs.valid) wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
    }
    if (!bs.valid || bs.pdf <= 1e-6f) {
        if constexpr (kCategoryMode != BsdfCategoryMode::kGlassMirror && kRestirMode) {
            if ((restirMask & 2u) != 0u) {
                giCap.bounceBetaPdf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                giCap.giValid[pix] = GiReservoirState::kEmpty;
            }
        }
        return;
    }

    float cosTerm = bs.isDelta ? fabsf(bs.wiLocal.z) : fabsf(Dot(ns, wiWorld));
    float4 newBeta4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (heroLambda != 0.0f) {
        bool termSec = false;
        float4 w4 = EvalSampledBsdfWeight4<kCategoryMode>(
            scene, mat, matId, woLocal, bs, getPackedMedIds(), enteringGlass, isDispersive,
            etaIOver, etaTOver, heroLambda, 0u, &termSec);
        newBeta4 = Mul4(getBeta4(), w4);
        if (termSec && heroLambda > 0.0f) {
            heroLambda = -heroLambda;
            newBeta4 = TerminateSecondary4(newBeta4);
        }
    } else {
        Vec3f nb = beta * bs.f * (cosTerm / bs.pdf);
        newBeta4 = make_float4(nb.x, nb.y, nb.z, 0.0f);
    }
    if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 0.0f) {
        if constexpr (kCategoryMode != BsdfCategoryMode::kGlassMirror && kRestirMode) {
            if ((restirMask & 2u) != 0u) {
                giCap.bounceBetaPdf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                giCap.giValid[pix] = GiReservoirState::kEmpty;
            }
        }
        return;
    }

    // Russian Roulette
    float rrProb = 1.0f;
    if (static_cast<int>(surfDepth) >= rrStartDepth) {
        float qProb = fminf(0.95f, MaxComponent4(newBeta4));
        float uRR = SampleQmc1D(sampleKey, basePair * 2u + 9u, HashCombine(seed, 0x165667B1u),
                                film.samplerCfg);
        if (uRR >= qProb) {
            if constexpr (kCategoryMode != BsdfCategoryMode::kGlassMirror && kRestirMode) {
                if ((restirMask & 2u) != 0u) {
                    giCap.bounceBetaPdf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    giCap.giValid[pix] = GiReservoirState::kEmpty;
                }
            }
            return;
        }
        rrProb = qProb;
        newBeta4 = Scale4(newBeta4, 1.0f / fmaxf(qProb, 1e-4f));
    }

    float4 outBeta4 = newBeta4;
    if constexpr (kCategoryMode != BsdfCategoryMode::kGlassMirror && kRestirMode) {
        if ((restirMask & 2u) != 0u && !bs.isDelta) {
            outBeta4 = WriteGiCapFallbackDev(giCap, pix, getBeta4(), newBeta4, bs.f, bs.pdf,
                                             cosTerm, rrProb, heroLambda);
        }
    }

    if constexpr (kCategoryMode == BsdfCategoryMode::kMatte ||
                  kCategoryMode == BsdfCategoryMode::kGlossy) {
        if (guidingPaths.cellKey != nullptr && depth < kGuidingMaxTrainDepth &&
            guidingPaths.frameWidth > 0u && guidingPaths.tileW > 0u) {
            float bEnterLum =
                (heroLambda != 0.0f) ? MeanActive4(getBeta4(), heroLambda) : Luminance(beta);
            RecordGuidingPathVertex(guidingPaths, p, scene.worldBoundsMin, scene.worldBoundsInvDiag,
                                    wiWorld, bEnterLum, pix, depth);
        }
    }

    uint8_t nextVisMask = kVisGlossy;
    bool isNonSpecBounce = false;
    uint8_t lpeBounceSym = kLpeReflectGlossy;
    if constexpr (kCategoryMode == BsdfCategoryMode::kMatte) {
        nextVisMask = bs.isTransmission ? kVisTransmission : kVisDiffuse;
        isNonSpecBounce = true;
        lpeBounceSym = bs.isTransmission ? kLpeTransmitDiffuse : kLpeReflectDiffuse;
    } else if constexpr (kCategoryMode == BsdfCategoryMode::kGlossy) {
        nextVisMask = bs.isDiffuse ? kVisDiffuse : kVisGlossy;
        isNonSpecBounce = bs.isDiffuse || IsNonSpecularRoughness(mat.roughness, mat.roughnessV);
        lpeBounceSym = ClassifyBsdfLpeSymbol(bs.isDelta, bs.isDiffuse, bs.isTransmission);
    } else {
        nextVisMask = bs.isTransmission ? kVisTransmission : kVisGlossy;
        isNonSpecBounce = !bs.isDelta && IsNonSpecularRoughness(mat.roughness, mat.roughnessV);
        lpeBounceSym = ClassifyBsdfLpeSymbol(bs.isDelta, false, bs.isTransmission);
    }
    uint32_t nextPathState = 0u;
    if (q.pathState != nullptr) {
        uint32_t bounceMeta = PackBounceAdvanceMeta(nextVisMask, lpeBounceSym, isNonSpecBounce);
        if (!AdvancePathBounceStateDev(film.bounceCtrl, q.pathState, i, bounceMeta, film.passFilm,
                                       &nextPathState)) {
            if constexpr (kCategoryMode != BsdfCategoryMode::kGlassMirror && kRestirMode) {
                if ((restirMask & 2u) != 0u) {
                    giCap.bounceBetaPdf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    giCap.giValid[pix] = GiReservoirState::kEmpty;
                }
            }
            return;
        }
    }
    Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
    uint32_t nextFlags = (bs.isDelta ? kPixelFlagSpecular : 0u) |
                         (((restirMask & 1u) != 0u) ? kPixelFlagRestirHandled : 0u) |
                         (twoSidedCull ? 0u : kPixelFlagTwoSided);
    float nextConeWidth = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
    float nextConeSpread = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
    float outSpread = nextConeSpread + (bs.isDelta ? 0.0f : (mat.roughness * 0.25f));
    float outPrevPdf = bs.pdf;
    if constexpr (kCategoryMode == BsdfCategoryMode::kGlassMirror) {
        if (bs.isDelta && enableSmsCaustics && scene.specularPrimCount > 0u && surfDepth >= 1u &&
            (matIdFlags & kMatFlagFromNonSms) == 0u && mat.roughness < 0.05f) {
            outPrevPdf = -1.0f;
        }
    }
    uint32_t nextDepthState = WithRayVisMask(IncrementSurfaceDepth(depthState), nextVisMask);
    uint32_t dstIdx = 0xFFFFFFFFu;
    float diffEta = 1.0f;
    uint32_t diffFlags = 0u;
    if constexpr (kCategoryMode == BsdfCategoryMode::kGlassMirror) {
        dstIdx = PushDielectricBounceRay(
            scene, q, i, nextRays, medRef, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(outBeta4),
            outBeta4.w, ns, outPrevPdf, pix, nextFlags, nextDepthState, nextConeWidth, outSpread,
            loadRayTime(), heroLambda, isGlass, bs.isTransmission, bs.isDelta, matId, mat.flags,
            mat.eta, enteringGlass, etaIOver, etaTOver, &diffEta, &diffFlags, nextPathState);
    } else {
        if (bs.isDelta) diffFlags = kRayDiffFlagDelta;
        dstIdx = PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(outBeta4), ns,
                             outPrevPdf, pix, nextFlags, medRef, nextDepthState, nextConeWidth,
                             outSpread, loadRayTime(), heroLambda, outBeta4.w, nextPathState);
    }
    if (nextRays.prevObjectId != nullptr && dstIdx != 0xFFFFFFFFu) {
        nextRays.prevObjectId[dstIdx] = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
    }
    if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
        Point3f hitP(q.px[i], q.py[i], q.pz[i]);
        if constexpr (kCategoryMode == BsdfCategoryMode::kMatte) {
            StoreConeRayDiffDev(nextRays.rayDiff, dstIdx, hitP, wiWorld, nextConeWidth, outSpread);
        } else {
            StoreBounceRayDiffDev(nextRays.rayDiff, dstIdx, q.rayDiff, i, hitP, q.ngOct[i],
                                  q.woOct[i], wiWorld, diffEta, diffFlags, nextConeWidth,
                                  outSpread);
        }
    }
}

__global__ __launch_bounds__(128, 3) void EvalMatteKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, RayQueue::View nextRays,
    ShadowRayQueue::View shadowQ, FilmBuffer::View film, const GuidingCell* guidingCells,
    GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    PrimaryGBuffer::View unusedGb{};
    GiSnapshotBuffer::CaptureView unusedGi{};
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        if (IsPrimaryShadowCatcherItem(scene, q, i)) continue;
        ShadeMaterialItem<BsdfCategoryMode::kMatte, false>(
            i, scene, q, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, nextRays, shadowQ,
            film, unusedGb, RestirBounceFlags::kNone, unusedGi, guidingCells, guidingPaths,
            enableSmsCaustics);
    }
}

__global__ __launch_bounds__(128, 3) void EvalMatteRestirKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, RayQueue::View nextRays,
    ShadowRayQueue::View shadowQ, FilmBuffer::View film, PrimaryGBuffer::View restirGb,
    RestirBounceFlags restirFlags, GiSnapshotBuffer::CaptureView giCap,
    const GuidingCell* guidingCells, GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        if (IsPrimaryShadowCatcherItem(scene, q, i)) continue;
        ShadeMaterialItem<BsdfCategoryMode::kMatte, true>(
            i, scene, q, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, nextRays, shadowQ,
            film, restirGb, restirFlags, giCap, guidingCells, guidingPaths, enableSmsCaustics);
    }
}

__global__ __launch_bounds__(128, 3) void EvalGlossyKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, RayQueue::View nextRays,
    ShadowRayQueue::View shadowQ, FilmBuffer::View film, const GuidingCell* guidingCells,
    GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    PrimaryGBuffer::View unusedGb{};
    GiSnapshotBuffer::CaptureView unusedGi{};
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        if (IsPrimaryShadowCatcherItem(scene, q, i)) continue;
        ShadeMaterialItem<BsdfCategoryMode::kGlossy, false>(
            i, scene, q, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, nextRays, shadowQ,
            film, unusedGb, RestirBounceFlags::kNone, unusedGi, guidingCells, guidingPaths,
            enableSmsCaustics);
    }
}

__global__ __launch_bounds__(128, 3) void EvalGlossyRestirKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, RayQueue::View nextRays,
    ShadowRayQueue::View shadowQ, FilmBuffer::View film, PrimaryGBuffer::View restirGb,
    RestirBounceFlags restirFlags, GiSnapshotBuffer::CaptureView giCap,
    const GuidingCell* guidingCells, GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        if (IsPrimaryShadowCatcherItem(scene, q, i)) continue;
        ShadeMaterialItem<BsdfCategoryMode::kGlossy, true>(
            i, scene, q, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, nextRays, shadowQ,
            film, restirGb, restirFlags, giCap, guidingCells, guidingPaths, enableSmsCaustics);
    }
}

__global__ __launch_bounds__(128, 3) void EvalGlassMirrorKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, RayQueue::View nextRays,
    ShadowRayQueue::View shadowQ, FilmBuffer::View film, bool enableSmsCaustics) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    PrimaryGBuffer::View unusedGb{};
    GiSnapshotBuffer::CaptureView unusedGi{};
    GuidingPathBuffer::View unusedGp{};
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        if (IsPrimaryShadowCatcherItem(scene, q, i)) continue;
        ShadeMaterialItem<BsdfCategoryMode::kGlassMirror, false>(
            i, scene, q, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, nextRays, shadowQ,
            film, unusedGb, RestirBounceFlags::kNone, unusedGi, nullptr, unusedGp,
            enableSmsCaustics);
    }
}

template <BsdfCategoryMode kCategoryMode>
__global__ __launch_bounds__(128, 3) void EvalSmsCausticsKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    float indirectClamp, ShadowRayQueue::View shadowQ, SmsCausticBuffer::View smsBuf) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t matIdFlags = q.matIdFlags[i];
        uint32_t matId = matIdFlags & kMatIdMask;
        GpuMaterial mat = scene.materials[matId];
        if constexpr (kCategoryMode == BsdfCategoryMode::kMatte) {
            if (static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent) continue;
        }
        uint32_t pix = q.pixelIdx[i];
        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        if (Dot(ng, wo) < 0.0f) ng = -ng;
        if (Dot(ns, wo) < 0.0f) ns = -ns;

        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
        float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
        float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
        float4 beta4 = MakeBeta4(beta, betaW);
        if (MaxComponent4(beta4) <= 1e-6f) continue;

        Vec2f uv(q.uvX[i], q.uvY[i]);
        if (scene.textureCount > 0u) {
            float4 uvGrad = LoadMaterialUvGrad(q, i);
            auto sampleTexGrad = [&](int32_t texId) -> float4 {
                return SampleTexGradDev(scene, texId, uv.x, uv.y, uvGrad);
            };
            if (mat.albedoTexId >= 0 &&
                static_cast<uint32_t>(mat.albedoTexId) < scene.textureCount) {
                float4 t = sampleTexGrad(mat.albedoTexId);
                mat.albedo *= Vec3f(t.x, t.y, t.z);
            }
            if constexpr (kCategoryMode == BsdfCategoryMode::kGlossy) {
                if (mat.specularTexId >= 0 &&
                    static_cast<uint32_t>(mat.specularTexId) < scene.textureCount) {
                    float4 t = sampleTexGrad(mat.specularTexId);
                    mat.specular *= Vec3f(t.x, t.y, t.z);
                }
                ApplyRoughMetalTexture(scene, uv, uvGrad, &mat);
            }
        }
        if (q.procResolved != nullptr && (mat.flags & kMatFlagProcedural) != 0u) {
            ApplyResolvedProcMatDev(q.procResolved[i], &mat, nullptr);
        }

        uint32_t topMedMatId =
            LoadTopDielectricMatId(q.medStackIds, q.medStackMeta, q.capacity, i, scene.materials);
        uint64_t packedMedIds = PackSpectralMediumIds(topMedMatId);
        uint32_t depthState =
            (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);

        SmsCausticResult res{};
        if (!TrySolveSmsCaustic<kCategoryMode>(scene, p, errDist, ng, ns, mat, matId, wo, sampleIdx,
                                               seed, rayTime, heroLambda, packedMedIds, &res)) {
            continue;
        }
        float4 ld4 = Mul4(beta4, res.ld4);
        if (surfDepth > 0u) ld4 = ClampRadiance4(ld4, indirectClamp);
        if (!IsFinite4(ld4) || MeanActive4(ld4, heroLambda) <= 1e-6f) continue;

        uint32_t cIdx = WarpAtomicInc(smsBuf.count);
        if (cIdx >= smsBuf.capacity) continue;
        uint32_t s1 = PushShadowRaySlot(shadowQ, res.seg1, Vec3f(0.0f), cIdx * 2u + 0u, rayTime,
                                        heroLambda, 0.0f);
        uint32_t s2 = PushShadowRaySlot(shadowQ, res.seg2, Vec3f(0.0f), cIdx * 2u + 1u, rayTime,
                                        heroLambda, 0.0f);
        if (shadowQ.shadowLinkMask != nullptr) {
            if (s1 != 0xFFFFFFFFu) shadowQ.shadowLinkMask[s1] = kDefaultLinkMask;
            if (s2 != 0xFFFFFFFFu) shadowQ.shadowLinkMask[s2] = kDefaultLinkMask;
        }
        if (shadowQ.shadowPassTag != nullptr) {
            if (s1 != 0xFFFFFFFFu) shadowQ.shadowPassTag[s1] = 0u;
            if (s2 != 0xFFFFFFFFu) shadowQ.shadowPassTag[s2] = 0u;
        }
        smsBuf.radR[cIdx] = ld4.x;
        smsBuf.radG[cIdx] = ld4.y;
        smsBuf.radB[cIdx] = ld4.z;
        smsBuf.radW[cIdx] = ld4.w;
        smsBuf.heroLambda[cIdx] = heroLambda;
        smsBuf.rayTime[cIdx] = rayTime;
        smsBuf.pixelIdx[cIdx] = (surfDepth == 0u) ? (pix | kShadowFlagDirect) : pix;
        smsBuf.seg1Slot[cIdx] = s1;
        smsBuf.seg2Slot[cIdx] = s2;
    }
}

__global__ __launch_bounds__(128, 4) void ApplySmsCausticsKernel(
    DeviceSceneView scene, SmsCausticBuffer::View smsBuf, ShadowRayQueue::View shadowQ,
    const uint8_t* smsOccluded, uint32_t sampleIdx, FilmBuffer::View film) {
    uint32_t rawCount = *smsBuf.count;
    uint32_t count = (rawCount < smsBuf.capacity) ? rawCount : smsBuf.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t cIdx = blockIdx.x * blockDim.x + threadIdx.x; cIdx < count; cIdx += stride) {
        uint32_t s1 = smsBuf.seg1Slot[cIdx];
        uint32_t s2 = smsBuf.seg2Slot[cIdx];
        if (s1 == 0xFFFFFFFFu || s2 == 0xFFFFFFFFu) continue;
        if (smsOccluded[cIdx * 2u + 0u] != 0u || smsOccluded[cIdx * 2u + 1u] != 0u) continue;

        uint32_t rawPix = smsBuf.pixelIdx[cIdx];
        uint32_t pix = UnpackRayPixel(rawPix);
        bool isDirect = (rawPix & kShadowFlagDirect) != 0u;
        float heroLambda = smsBuf.heroLambda[cIdx];
        float4 ld4 =
            make_float4(smsBuf.radR[cIdx], smsBuf.radG[cIdx], smsBuf.radB[cIdx], smsBuf.radW[cIdx]);

        if (scene.mediumCount > 0u) {
            float rayTime = (smsBuf.rayTime != nullptr) ? smsBuf.rayTime[cIdx] : 0.0f;
            Ray r1(Point3f(shadowQ.ox[s1], shadowQ.oy[s1], shadowQ.oz[s1]),
                   Vec3f(shadowQ.dx[s1], shadowQ.dy[s1], shadowQ.dz[s1]), shadowQ.tMax[s1]);
            Ray r2(Point3f(shadowQ.ox[s2], shadowQ.oy[s2], shadowQ.oz[s2]),
                   Vec3f(shadowQ.dx[s2], shadowQ.dy[s2], shadowQ.dz[s2]), shadowQ.tMax[s2]);
            uint32_t h1 = HashCombine(rawPix, HashCombine(sampleIdx, 0x9E3779B9u));
            uint32_t h2 = HashCombine(rawPix, HashCombine(sampleIdx, 0x517CC1B7u));
            ld4 = Mul4(ld4, EvaluateMediaTransmittance4(scene, r1, h1, heroLambda, rayTime));
            ld4 = Mul4(ld4, EvaluateMediaTransmittance4(scene, r2, h2, heroLambda, rayTime));
            if (MeanActive4(ld4, heroLambda) <= 0.0f) continue;
        }

        Vec3f rgb = (heroLambda != 0.0f) ? SpectralToLinearRGB4(ld4, heroLambda) : BetaVec3(ld4);
        AddFilmRadiance(film, pix, rgb, isDirect);
    }
}

PBRT_D void FillProcHitTriGeomInline(const TriGeom* triGeom, const TriShading* triShading,
                                     const TriVertexExtra* triVertexExtra,
                                     const TriGeomMotion* triMotion, const GpuInstance* instances,
                                     const GpuMotionResources* motionRes,
                                     const GpuProceduralResources* procRes, uint32_t triIdx,
                                     uint32_t packedInst, float b1, float b2, float rayTime,
                                     ProcShaderHitCtx* ctx) {
    if (triGeom == nullptr || triShading == nullptr) return;
    const TriGeom tg = triGeom[triIdx];
    const TriShading ts = triShading[triIdx];
    float b0 = 1.0f - b1 - b2;
    ctx->pref = b0 * tg.v0 + b1 * tg.v1 + b2 * tg.v2;
    if (triVertexExtra != nullptr) {
        const TriVertexExtra& ve = triVertexExtra[triIdx];
        if ((ve.extraFlags & kTriExtraUv1) != 0u) {
            ctx->uv1 = b0 * ve.uv1_0 + b1 * ve.uv1_1 + b2 * ve.uv1_2;
        }
    }

    Vec3f e01 = tg.v1 - tg.v0;
    Vec3f e02 = tg.v2 - tg.v0;
    Vec3f dn01 = Vec3f(ts.n1 - ts.n0);
    Vec3f dn02 = Vec3f(ts.n2 - ts.n0);
    float E = Dot(e01, e01);
    float F = Dot(e01, e02);
    float G = Dot(e02, e02);
    float det = E * G - F * F;
    float meanCurv = 0.0f;
    if (det > 1e-12f) {
        float L = Dot(dn01, e01);
        float M = 0.5f * (Dot(dn01, e02) + Dot(dn02, e01));
        float N = Dot(dn02, e02);
        meanCurv = 0.5f * (L * G - 2.0f * M * F + N * E) / det;
    }
    ctx->curv = meanCurv;

    bool isTwoLevel = (packedInst != 0xFFFFFFFFu && instances != nullptr);
    uint32_t cid = 0u;
    float o2w[12];
    if (isTwoLevel) {
        const GpuInstance inst = instances[packedInst];
        cid = inst.instanceId;
        ctx->hasInst = 1u;
        if (InstanceHasMotionKeys(motionRes, cid)) {
            EvalInstanceMotionMats(motionRes, cid, rayTime, o2w, ctx->w2o);
        } else {
            for (int k = 0; k < 12; ++k) {
                o2w[k] = inst.objToWorld[k];
                ctx->w2o[k] = inst.worldToObj[k];
            }
        }
        ctx->objNg = TransformNormalInvT3x4(o2w, ctx->ng);
    }
    ctx->ao = LookupProceduralTriAoDev(procRes, tg.origTriIdx, cid, isTwoLevel, b1, b2);

    Vec3f e1 = e01;
    Vec3f e2 = e02;
    if (TriMotionHasVertexDeform(motionRes)) {
        TriVerts mv = EvalMotionTriVertsInline(triGeom, triMotion, motionRes, triIdx, rayTime);
        e1 = mv.v1 - mv.v0;
        e2 = mv.v2 - mv.v0;
    }
    if (isTwoLevel) {
        e1 = TransformVector3x4(o2w, e1);
        e2 = TransformVector3x4(o2w, e2);
    }
    ctx->e1World = e1;
    ctx->e2World = e2;
    ctx->duv1 = ts.uv1 - ts.uv0;
    ctx->duv2 = ts.uv2 - ts.uv0;
}

__global__ __launch_bounds__(128, 2) void EvalProceduralShadersKernel(DeviceSceneView scene,
                                                                      MaterialEvalQueue::View q) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u || q.procResolved == nullptr || scene.procRes == nullptr) return;

    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t threadSlot = blockIdx.x * blockDim.x + threadIdx.x;
    for (uint32_t i = threadSlot; i < count; i += stride) {
        uint32_t matIdFlags = q.matIdFlags[i];
        uint32_t matId = matIdFlags & kMatIdMask;
        const GpuMaterial& mat = scene.materials[matId];
        GpuResolvedProcMat rp{};
        if ((mat.flags & kMatFlagProcedural) != 0u) {
            ProcShaderHitCtx ctx{};
            ctx.p = Point3f(q.px[i], q.py[i], q.pz[i]);
            ctx.pref = ctx.p;
            ctx.ng = DecodeOctNormal(q.ngOct[i]);
            ctx.objNg = ctx.ng;
            ctx.ns = DecodeOctNormal(q.nsOct[i]);
            ctx.wo = DecodeOctUnit(q.woOct[i]);
            ctx.uv = Vec2f(q.uvX[i], q.uvY[i]);
            ctx.uv1 = ctx.uv;
            ctx.uvGrad = LoadMaterialUvGrad(q, i);
            float coneW = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
            ctx.worldFootprint = coneW / fmaxf(0.15f, fabsf(Dot(ctx.ns, ctx.wo)));
            ctx.curv = 0.0f;
            ctx.ao = 1.0f;
            ctx.matNormalScale = mat.normalScale;
            ctx.bitangentSign = ((matIdFlags & kMatFlagBitangentSignNeg) != 0u) ? -1.0f : 1.0f;
            ctx.hasTangent = ((matIdFlags & kMatFlagHasTangent) != 0u) ? 1u : 0u;
            ctx.dpduOct = (ctx.hasTangent != 0u) ? q.dpduOct[i] : 0u;
            ctx.matId = matId;
            ctx.threadSlot = threadSlot;
            if (q.prefPos != nullptr) {
                float4 pf = q.prefPos[i];
                uint32_t packedTri = __float_as_uint(pf.x);
                uint32_t packedInst = __float_as_uint(pf.y);
                if (packedTri != 0xFFFFFFFFu && packedInst != kHitInstMediumExtraPrim) {
                    float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
                    FillProcHitTriGeomInline(scene.triGeom, scene.triShading, scene.triVertexExtra,
                                             scene.triMotion, scene.instances, scene.motionRes,
                                             scene.procRes, packedTri, packedInst, pf.z, pf.w,
                                             rayTime, &ctx);
                }
            }
            EvalProceduralMaterialToResolvedDev(scene.procRes, scene.textures, scene.textureCount,
                                                scene.texExtRes, &ctx, &rp);
            q.nsOct[i] = EncodeOctUnit(ctx.ns);
        }
        q.procResolved[i] = rp;
    }
}

__global__ __launch_bounds__(128, 3) void EvalShadowCatcherKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    ShadowRayQueue::View shadowQ, FilmBuffer::View film) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t matIdFlags = q.matIdFlags[i];
        if ((matIdFlags & kMatFlagPrimaryAov) == 0u) continue;
        uint32_t matId = matIdFlags & kMatIdMask;
        if ((scene.materials[matId].flags & kMatFlagShadowCatcher) == 0u) continue;
        ShadePrimaryShadowCatcherDev(scene, q, i, depth, sampleIdx, shadowQ, film);
    }
}

void LaunchEvalShadowCatcher(uint32_t grid, DeviceSceneView scene, MaterialEvalQueue::View q,
                             uint32_t depth, uint32_t sampleIdx, ShadowRayQueue::View shadowQ,
                             FilmBuffer::View film, cudaStream_t stream) {
    EvalShadowCatcherKernel<<<grid, kBlockSize, 0, stream>>>(scene, q, depth, sampleIdx, shadowQ,
                                                             film);
    CUDA_CHECK_LAST();
}

void LaunchEvalProceduralShaders(uint32_t grid, DeviceSceneView scene, MaterialEvalQueue::View q,
                                 cudaStream_t stream) {
    EvalProceduralShadersKernel<<<grid, kBlockSize, 0, stream>>>(scene, q);
    CUDA_CHECK_LAST();
}

void LaunchEvalMatte(uint32_t grid, DeviceSceneView scene, MaterialEvalQueue::View q,
                     uint32_t depth, uint32_t sampleIdx, int maxDepth, int rrStartDepth,
                     float indirectClamp, RayQueue::View nextRays, ShadowRayQueue::View shadowQ,
                     FilmBuffer::View film, const GuidingCell* guidingCells,
                     GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics,
                     cudaStream_t stream) {
    EvalMatteKernel<<<grid, kBlockSize, 0, stream>>>(
        scene, q, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, nextRays, shadowQ, film,
        guidingCells, guidingPaths, enableSmsCaustics);
    CUDA_CHECK_LAST();
}

void LaunchEvalMatteRestir(uint32_t grid, DeviceSceneView scene, MaterialEvalQueue::View q,
                           uint32_t depth, uint32_t sampleIdx, int maxDepth, int rrStartDepth,
                           float indirectClamp, RayQueue::View nextRays,
                           ShadowRayQueue::View shadowQ, FilmBuffer::View film,
                           PrimaryGBuffer::View restirGb, RestirBounceFlags restirFlags,
                           GiSnapshotBuffer::CaptureView giCap, const GuidingCell* guidingCells,
                           GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics,
                           cudaStream_t stream) {
    EvalMatteRestirKernel<<<grid, kBlockSize, 0, stream>>>(
        scene, q, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, nextRays, shadowQ, film,
        restirGb, restirFlags, giCap, guidingCells, guidingPaths, enableSmsCaustics);
    CUDA_CHECK_LAST();
}

void LaunchEvalGlossy(uint32_t grid, DeviceSceneView scene, MaterialEvalQueue::View q,
                      uint32_t depth, uint32_t sampleIdx, int maxDepth, int rrStartDepth,
                      float indirectClamp, RayQueue::View nextRays, ShadowRayQueue::View shadowQ,
                      FilmBuffer::View film, const GuidingCell* guidingCells,
                      GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics,
                      cudaStream_t stream) {
    EvalGlossyKernel<<<grid, kBlockSize, 0, stream>>>(
        scene, q, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, nextRays, shadowQ, film,
        guidingCells, guidingPaths, enableSmsCaustics);
    CUDA_CHECK_LAST();
}

void LaunchEvalGlossyRestir(uint32_t grid, DeviceSceneView scene, MaterialEvalQueue::View q,
                            uint32_t depth, uint32_t sampleIdx, int maxDepth, int rrStartDepth,
                            float indirectClamp, RayQueue::View nextRays,
                            ShadowRayQueue::View shadowQ, FilmBuffer::View film,
                            PrimaryGBuffer::View restirGb, RestirBounceFlags restirFlags,
                            GiSnapshotBuffer::CaptureView giCap, const GuidingCell* guidingCells,
                            GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics,
                            cudaStream_t stream) {
    EvalGlossyRestirKernel<<<grid, kBlockSize, 0, stream>>>(
        scene, q, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, nextRays, shadowQ, film,
        restirGb, restirFlags, giCap, guidingCells, guidingPaths, enableSmsCaustics);
    CUDA_CHECK_LAST();
}

void LaunchEvalGlassMirror(uint32_t grid, DeviceSceneView scene, MaterialEvalQueue::View q,
                           uint32_t depth, uint32_t sampleIdx, int maxDepth, int rrStartDepth,
                           float indirectClamp, RayQueue::View nextRays,
                           ShadowRayQueue::View shadowQ, FilmBuffer::View film,
                           bool enableSmsCaustics, cudaStream_t stream) {
    EvalGlassMirrorKernel<<<grid, kBlockSize, 0, stream>>>(scene, q, depth, sampleIdx, maxDepth,
                                                           rrStartDepth, indirectClamp, nextRays,
                                                           shadowQ, film, enableSmsCaustics);
    CUDA_CHECK_LAST();
}

void LaunchEvalSmsCaustics(BsdfCategoryMode categoryMode, uint32_t grid, DeviceSceneView scene,
                           MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
                           float indirectClamp, ShadowRayQueue::View shadowQ,
                           SmsCausticBuffer::View smsBuf, cudaStream_t stream) {
    if (categoryMode == BsdfCategoryMode::kMatte) {
        EvalSmsCausticsKernel<BsdfCategoryMode::kMatte><<<grid, kBlockSize, 0, stream>>>(
            scene, q, depth, sampleIdx, indirectClamp, shadowQ, smsBuf);
    } else {
        EvalSmsCausticsKernel<BsdfCategoryMode::kGlossy><<<grid, kBlockSize, 0, stream>>>(
            scene, q, depth, sampleIdx, indirectClamp, shadowQ, smsBuf);
    }
    CUDA_CHECK_LAST();
}

void LaunchApplySmsCaustics(uint32_t grid, DeviceSceneView scene, SmsCausticBuffer::View smsBuf,
                            ShadowRayQueue::View shadowQ, const uint8_t* smsOccluded,
                            uint32_t sampleIdx, FilmBuffer::View film, cudaStream_t stream) {
    ApplySmsCausticsKernel<<<grid, kBlockSize, 0, stream>>>(scene, smsBuf, shadowQ, smsOccluded,
                                                            sampleIdx, film);
    CUDA_CHECK_LAST();
}

} // namespace kernels
} // namespace pbrt
