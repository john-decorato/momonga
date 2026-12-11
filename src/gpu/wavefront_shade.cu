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
                                                     Point3f p, Vec3f worldBoundsMin,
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

__device__ __noinline__ BSDFSample SampleGlossyMaterialDev(const GpuMaterial& mat, Vec3f woLocal,
                                                           Vec2f uBsdf, float uChoice,
                                                           const GpuMaterialExt* matExt,
                                                           const float* sheenLtcLut, float eta1) {
    return SampleGlossyBSDF(mat, woLocal, uBsdf, uChoice, matExt, sheenLtcLut, eta1);
}

template <int kCategoryMode, bool kRestirMode>
__device__ void
ShadeMaterialItem(uint32_t i, DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth,
                  uint32_t sampleIdx, int maxDepth, int rrStartDepth, float indirectClamp,
                  RayQueue::View nextRays, ShadowRayQueue::View shadowQ, FilmBuffer::View film,
                  PrimaryGBuffer::View restirGb, uint32_t restirFlags,
                  GiSnapshotBuffer::CaptureView giCap, const GuidingCell* guidingCells = nullptr,
                  GuidingPathBuffer::View guidingPaths = {}, bool enableSmsCaustics = false) {
    uint32_t pix = q.pixelIdx[i];
    Point3f p(q.px[i], q.py[i], q.pz[i]);
    float errDist = q.errDist[i];
    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    Normal3f ng = DecodeOctUnit(q.ngOct[i]);
    Normal3f ns = DecodeOctUnit(q.nsOct[i]);
    uint32_t matIdFlags = q.matIdFlags[i];
    uint32_t matId = matIdFlags & kMatIdMask;
    bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;

    Vec2f uv(q.uvX[i], q.uvY[i]);
    GpuMaterial mat = scene.materials[matId];
    auto getMatExt = [&]() -> const GpuMaterialExt* {
        return (scene.materialExt != nullptr && (mat.flags & kMatFlagHasExt) != 0u)
                   ? &scene.materialExt[matId]
                   : nullptr;
    };

    bool isTranslucent = false;
    if constexpr (kCategoryMode == 0) {
        isTranslucent = (static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent);
    }

    Vec3f mirrorAlbTex(1.0f);
    uint32_t dpduOct = hasTangent ? q.dpduOct[i] : 0u;
    if (scene.textureCount > 0u) {
        float4 uvGrad = LoadMaterialUvGrad(q, i);
        auto sampleTexGrad = [&](int32_t texId, float u, float v) -> float4 {
            return SampleTexGradDev(scene, texId, u, v, uvGrad);
        };
        const GpuMaterialExt* extTex = getMatExt();
        if (mat.normalTexId >= 0 || mat.bumpTexId >= 0 ||
            (extTex != nullptr && extTex->coatNormalTexId >= 0)) {
            ApplySurfaceNormalAndBump(scene, mat, extTex, matIdFlags, uv, uvGrad, ng, dpduOct, &ns);
        }

        if (mat.albedoTexId >= 0 && static_cast<uint32_t>(mat.albedoTexId) < scene.textureCount) {
            float4 texel = sampleTexGrad(mat.albedoTexId, uv.x, uv.y);
            Vec3f texCol(texel.x, texel.y, texel.z);
            mat.albedo *= texCol;
            if constexpr (kCategoryMode == 0) {
                if (isTranslucent) {
                    mat.k *= texCol;
                }
            } else if constexpr (kCategoryMode == 2) {
                mirrorAlbTex = texCol;
            }
        }
        if (mat.roughMetalTexId >= 0 &&
            static_cast<uint32_t>(mat.roughMetalTexId) < scene.textureCount) {
            float4 rm = sampleTexGrad(mat.roughMetalTexId, uv.x, uv.y);
            if constexpr (kCategoryMode == 0) {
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
        if constexpr (kCategoryMode != 0) {
            if (mat.specularTexId >= 0 &&
                static_cast<uint32_t>(mat.specularTexId) < scene.textureCount) {
                float4 texel = sampleTexGrad(mat.specularTexId, uv.x, uv.y);
                mat.specular *= Vec3f(texel.x, texel.y, texel.z);
            }
            if (mat.extraTexId >= 0 && static_cast<uint32_t>(mat.extraTexId) < scene.textureCount) {
                if constexpr (kCategoryMode == 1) {
                    if ((mat.flags & kMatFlagClearcoatTex) != 0u) {
                        float ccTex = sampleTexGrad(mat.extraTexId, uv.x, uv.y).x;
                        mat.clearcoat = Clamp(mat.clearcoat * ccTex, 0.0f, 1.0f);
                    } else if ((mat.flags & kMatFlagSheenTex) != 0u) {
                        float4 shTex = sampleTexGrad(mat.extraTexId, uv.x, uv.y);
                        mat.sheenColor *= Vec3f(shTex.x, shTex.y, shTex.z);
                    }
                } else if constexpr (kCategoryMode == 2) {
                    if ((mat.flags & kMatFlagTransmissionTex) != 0u) {
                        float trTex = sampleTexGrad(mat.extraTexId, uv.x, uv.y).x;
                        mat.albedo *= trTex;
                    }
                }
            }
        }
        if (extTex != nullptr) {
            ApplyMaterialExtTextures(scene, extTex, uv, uvGrad, ns, &mat,
                                     hasTangent ? &dpduOct : nullptr, nullptr);
        }
    }
    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
    float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
    float4 beta4 = MakeBeta4(beta, betaW);
    auto loadRayTime = [&]() -> float { return (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f; };
    MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
    uint32_t depthState =
        (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
    uint32_t surfDepth = UnpackSurfaceDepth(depthState);
    uint32_t passThrough = UnpackPassThroughCount(depthState);
    uint32_t topMedMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
    if ((mat.flags & kMatFlagProcedural) != 0u && mat.proceduralNodeIdx >= 0 &&
        scene.proceduralNodeCount > 0u) {
        Vec3f procCol =
            EvalProceduralNode(scene.proceduralNodes, scene.proceduralNodeCount,
                               mat.proceduralNodeIdx, p, ns, scene.textures, scene.textureCount);
        mat.albedo *= procCol;
    }
    ApplyVertexColorModulation(q, i, &mat, isTranslucent);
    if ((matIdFlags & kMatFlagFromAreaLight) == 0u) {
        const GpuMaterialExt* extEm = getMatExt();
        if (extEm != nullptr && extEm->emissionScale > 0.0f &&
            Luminance(extEm->emissionColor) > 0.0f) {
            EmitMaterialSurfaceRadiance(scene, mat, extEm, uv, LoadMaterialUvGrad(q, i), beta,
                                        betaW, heroLambda, surfDepth, pix, film);
        }
    }

    bool hasAnyLight = SceneHasAnyLight(scene);
    bool handleByRestir = false;
    bool canGi = false;
    if constexpr (kCategoryMode != 2 && kRestirMode) {
        bool roughEnoughForRestir = true;
        bool roughEnoughForGi = true;
        if constexpr (kCategoryMode == 1) {
            roughEnoughForRestir =
                (mat.roughness >= 0.22f && mat.roughnessV >= 0.22f && mat.clearcoat <= 0.1f);
            roughEnoughForGi = (mat.roughness >= 0.10f || mat.roughnessV >= 0.10f);
        }
        bool hasBeta = (MaxComponent4(beta4) > 0.0f);
        bool canDi = ((restirFlags & 1u) != 0u) && !isTranslucent && roughEnoughForRestir &&
                     hasAnyLight && hasBeta && (pix < restirGb.capacity);
        canGi = ((restirFlags & 2u) != 0u) && !isTranslucent && roughEnoughForGi && hasBeta &&
                (static_cast<int>(surfDepth) + 1 < maxDepth) && (pix < restirGb.capacity) &&
                (pix < giCap.capacity);
        if (canDi || canGi) {
            PopulateRestirGBuffer(restirGb, pix, p, errDist, wo, ng, ns, mat, beta, betaW,
                                  heroLambda, loadRayTime(), matId, hasTangent, dpduOct,
                                  (kCategoryMode != 0), canDi, canGi);
            handleByRestir = canDi;
        }
    }

    if ((matIdFlags & kMatFlagPrimaryAov) != 0u) {
        Vec3f alb = mat.albedo;
        if constexpr (kCategoryMode == 2) {
            if (static_cast<MaterialType>(mat.type) == MaterialType::kMirror) {
                alb = (mat.albedoTexId >= 0) ? (mat.specular * mirrorAlbTex) : mat.specular;
            }
        }
        alb = ClampVec(alb, 0.0f, 1.0f);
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

    bool isGlass = false;
    bool isSmoothDelta = false;
    bool isDispersive = false;
    bool enteringGlass = true;
    uint64_t packedMedIds = PackSpectralMediumIds(topMedMatId);
    float etaIOver = -1.0f;
    float etaTOver = -1.0f;
    if constexpr (kCategoryMode == 2) {
        auto type = static_cast<MaterialType>(mat.type);
        isGlass = (type == MaterialType::kGlass);
        isSmoothDelta = (type == MaterialType::kMirror) ||
                        (isGlass && mat.roughness < 0.005f && mat.roughnessV < 0.005f);
        if (!isGlass) {
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        } else {
            if (Dot(ng, ns) < 0.0f) ns = -ns;
            enteringGlass = (Dot(ng, wo) > 0.0f);
            if ((mat.flags & kMatFlagThinWalled) == 0u) {
                MediumStack glassSt = LoadMediumStack(q.medStackIds, q.medStackMeta, q.capacity, i);
                DielectricInterfaceInfo di =
                    (heroLambda != 0.0f)
                        ? ResolveDielectricInterfaceSpectral(
                              glassSt, matId, enteringGlass, scene.materials, scene.spectralCurves,
                              scene.spectralCurveCount, scene.spdSamples, scene.materialSpectral,
                              scene.materialSpectralCount, fabsf(heroLambda), &isDispersive,
                              scene.media)
                        : ResolveDielectricInterface(glassSt, matId, enteringGlass, scene.materials,
                                                     scene.media);
                if (di.isFalseInterface) {
                    if (passThrough < kMaxInterfacePassThrough &&
                        static_cast<int>(surfDepth) < maxDepth) {
                        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, -wo);
                        uint32_t ifaceFlags =
                            kPixelFlagSpecular |
                            (((matIdFlags & kMatFlagPrimaryAov) != 0u) ? kPixelFlagPrimaryAov : 0u);
                        float fConeW = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
                        float fConeS = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
                        uint32_t dstIdx = PushNextRayStack(
                            nextRays, Ray(nextOrig, -wo, kInfinity), beta, ns, 1.0f, pix,
                            ifaceFlags, di.transmittedStack, depthState + 0x100u, fConeW, fConeS,
                            loadRayTime(), heroLambda, betaW);
                        if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
                            CopyRayDiffSlotDev(nextRays.rayDiff, dstIdx, q.rayDiff, i);
                        }
                    }
                    return;
                }
                etaIOver = di.etaI;
                etaTOver = di.etaT;
                packedMedIds = PackSpectralMediumIds(di.etaIMatId, di.etaTMatId);
            } else if (heroLambda != 0.0f) {
                isDispersive = IsMaterialDispersive(mat, scene.materialSpectral,
                                                    scene.materialSpectralCount, matId);
                float eLam = EvalDielectricEtaAtLambda(
                    mat, scene.spectralCurves, scene.spectralCurveCount, scene.spdSamples,
                    scene.materialSpectral, scene.materialSpectralCount, matId, fabsf(heroLambda));
                etaIOver = ResolveIncidentEtaSpectralFromTopMatId(
                    topMedMatId, scene.materials, scene.spectralCurves, scene.spectralCurveCount,
                    scene.spdSamples, scene.materialSpectral, scene.materialSpectralCount,
                    fabsf(heroLambda));
                etaTOver = eLam;
                packedMedIds = PackSpectralMediumIds(topMedMatId, matId);
            } else if (topMedMatId != kAirMediumEntry) {
                etaIOver = ResolveIncidentEtaFast(topMedMatId, scene.materials);
                etaTOver = mat.eta;
                packedMedIds = PackSpectralMediumIds(topMedMatId, matId);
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
    if constexpr (kCategoryMode != 0) {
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
    if (!handleByRestir && !isSmoothDelta && hasAnyLight) {
        Vec2f uLightPos = SampleQmc2D(sampleKey, basePair, seed, film.samplerCfg);
        float uLightPick = SampleQmc1D(sampleKey, basePair * 2u + 2u, seed, film.samplerCfg);
        Normal3f nRef = isGlass ? FaceForward(ns, wo) : ns;
        UnifiedNeeSample nee =
            SampleUnifiedLightNEE(scene, p, errDist, ng, nRef, twoSidedCull, uLightPick, uLightPos,
                                  heroLambda != 0.0f, loadRayTime(), heroLambda);

        if (nee.valid) {
            Vec3f wiLocal = frame.ToLocal(nee.wi);
            float cosSurf = fabsf(Dot(ns, nee.wi));
            if (heroLambda != 0.0f && cosSurf > 0.0f) {
                float bsdfPdf = 0.0f;
                float4 f4 = EvalMaterialBsdfSpectral4<kCategoryMode>(
                    scene, mat, matId, woLocal, wiLocal, heroLambda, 0u, etaIOver, etaTOver,
                    packedMedIds, enteringGlass, &bsdfPdf);
                if ((nee.isDelta || bsdfPdf > 1e-6f) && MaxComponent4(f4) > 0.0f) {
                    float stTerm = (!isGlass && !isTranslucent && Dot(ns, nee.wi) > 0.0f)
                                       ? ShadowTerminatorTerm(ng, ns, nee.wi)
                                       : 1.0f;
                    float misWeight = nee.isDelta ? 1.0f : PowerHeuristic(1, nee.pdf, 1, bsdfPdf);
                    float4 rad4 = ResolveNeeRadiance4(scene, nee.radiance, nee.radianceW, nee.spdId,
                                                      nee.hasTexScale, heroLambda);
                    float4 ld4 =
                        Scale4(Mul4(Mul4(beta4, f4), rad4), cosSurf * stTerm * misWeight / nee.pdf);
                    if (surfDepth > 0u) ld4 = ClampRadiance4(ld4, indirectClamp);
                    if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
                        uint32_t shadowPix = (surfDepth == 0u) ? (pix | kShadowFlagDirect) : pix;
                        PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), BetaVec3(ld4),
                                      shadowPix, loadRayTime(), heroLambda, ld4.w, medRef);
                    }
                }
            } else if (cosSurf > 0.0f) {
                float bsdfPdf = 0.0f;
                Vec3f f(0.0f);
                if constexpr (kCategoryMode == 0) {
                    float eta1 =
                        isTranslucent ? ResolveIncidentEtaFast(topMedMatId, scene.materials) : 1.0f;
                    f = EvalMatteBSDF(mat, woLocal, wiLocal, &bsdfPdf, eta1);
                } else if constexpr (kCategoryMode == 1) {
                    float eta1 = ResolveIncidentEtaFast(topMedMatId, scene.materials);
                    f = EvalGlossyBSDF(mat, woLocal, wiLocal, &bsdfPdf, getMatExt(),
                                       scene.sheenLtcLut, 1.0f, eta1);
                } else {
                    f = EvalGlassMirrorBSDF(mat, woLocal, wiLocal, &bsdfPdf, etaIOver, etaTOver,
                                            scene.dielectricELut, scene.dielectricEAvgLut);
                }
                if ((nee.isDelta || bsdfPdf > 1e-6f) && Luminance(f) > 0.0f) {
                    float stTerm = (!isGlass && !isTranslucent && Dot(ns, nee.wi) > 0.0f)
                                       ? ShadowTerminatorTerm(ng, ns, nee.wi)
                                       : 1.0f;
                    float misWeight = nee.isDelta ? 1.0f : PowerHeuristic(1, nee.pdf, 1, bsdfPdf);
                    Vec3f ld = beta * f * nee.radiance * (cosSurf * stTerm * misWeight / nee.pdf);
                    if (surfDepth > 0u) ld = ClampRadiance(ld, indirectClamp);
                    if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                        uint32_t shadowPix = (surfDepth == 0u) ? (pix | kShadowFlagDirect) : pix;
                        PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), ld, shadowPix,
                                      loadRayTime(), heroLambda, 0.0f, medRef);
                    }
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
    if constexpr (kCategoryMode < 2) {
        uint32_t gSlot =
            (guidingCells != nullptr)
                ? FindGuidingCell(guidingCells, p, scene.worldBoundsMin, scene.worldBoundsInvDiag)
                : kGuidingInvalidCell;
        float alphaGuide = (gSlot != kGuidingInvalidCell)
                               ? ComputeGuidingAlpha(guidingCells[gSlot], ns, isTranslucent,
                                                     kCategoryMode == 1, mat.roughness)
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
                    float eta1 = (kCategoryMode == 1 || isTranslucent)
                                     ? ResolveIncidentEtaFast(topMedMatId, scene.materials)
                                     : 1.0f;
                    Vec3f f = (kCategoryMode == 0)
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
            float uChoice = (kCategoryMode == 1 || isTranslucent || alphaGuide > 0.0f)
                                ? SampleQmc1D(sampleKey, basePair * 2u + 6u,
                                              HashCombine(seed, 0x27D4EB2Du), film.samplerCfg)
                                : 0.5f;
            float eta1 = (kCategoryMode == 1 || isTranslucent)
                             ? ResolveIncidentEtaFast(topMedMatId, scene.materials)
                             : 1.0f;
            bs = (kCategoryMode == 0)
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
        if constexpr (kCategoryMode != 2 && kRestirMode) {
            if (canGi) {
                giCap.bounceBetaPdf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                giCap.giValid[pix] = 1u;
            }
        }
        return;
    }

    float cosTerm = bs.isDelta ? fabsf(bs.wiLocal.z) : fabsf(Dot(ns, wiWorld));
    float4 newBeta4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (heroLambda != 0.0f) {
        bool termSec = false;
        float4 w4 = EvalSampledBsdfWeight4<kCategoryMode>(
            scene, mat, matId, woLocal, bs, packedMedIds, enteringGlass, isDispersive, etaIOver,
            etaTOver, heroLambda, 0u, &termSec);
        newBeta4 = Mul4(beta4, w4);
        if (termSec && heroLambda > 0.0f) {
            heroLambda = -heroLambda;
            newBeta4 = TerminateSecondary4(newBeta4);
        }
    } else {
        Vec3f nb = beta * bs.f * (cosTerm / bs.pdf);
        newBeta4 = make_float4(nb.x, nb.y, nb.z, 0.0f);
    }
    if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 0.0f) {
        if constexpr (kCategoryMode != 2 && kRestirMode) {
            if (canGi) {
                giCap.bounceBetaPdf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                giCap.giValid[pix] = 1u;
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
            if constexpr (kCategoryMode != 2 && kRestirMode) {
                if (canGi) {
                    giCap.bounceBetaPdf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    giCap.giValid[pix] = 1u;
                }
            }
            return;
        }
        rrProb = qProb;
        newBeta4 = Scale4(newBeta4, 1.0f / fmaxf(qProb, 1e-4f));
    }

    float4 outBeta4 = newBeta4;
    if constexpr (kCategoryMode != 2 && kRestirMode) {
        if (canGi && !bs.isDelta) {
            float effPdf = bs.pdf * rrProb;
            Vec3f giFallbackBeta = (heroLambda != 0.0f) ? (Vec3f(MeanActive4(beta4, heroLambda)) *
                                                           bs.f * (cosTerm / fmaxf(1e-7f, effPdf)))
                                                        : BetaVec3(newBeta4);
            giCap.bounceBetaPdf[pix] =
                make_float4(giFallbackBeta.x, giFallbackBeta.y, giFallbackBeta.z, effPdf);
            giCap.giValid[pix] = 1u;
            outBeta4 = (heroLambda < 0.0f)
                           ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                           : ((heroLambda > 0.0f) ? make_float4(1.0f, 1.0f, 1.0f, 1.0f)
                                                  : make_float4(1.0f, 1.0f, 1.0f, 0.0f));
        }
    }

    if constexpr (kCategoryMode < 2) {
        if (guidingPaths.cellKey != nullptr && depth < kGuidingMaxTrainDepth &&
            guidingPaths.frameWidth > 0u && guidingPaths.tileW > 0u) {
            float bEnterLum =
                (heroLambda != 0.0f) ? MeanActive4(beta4, heroLambda) : Luminance(beta);
            RecordGuidingPathVertex(guidingPaths, p, scene.worldBoundsMin, scene.worldBoundsInvDiag,
                                    wiWorld, bEnterLum, pix, depth);
        }
    }

    Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
    uint32_t nextFlags = (bs.isDelta ? kPixelFlagSpecular : 0u) |
                         (handleByRestir ? kPixelFlagRestirHandled : 0u) |
                         (twoSidedCull ? 0u : kPixelFlagTwoSided);
    float nextConeWidth = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
    float nextConeSpread = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
    float outSpread = nextConeSpread + (bs.isDelta ? 0.0f : (mat.roughness * 0.25f));
    float outPrevPdf = bs.pdf;
    if constexpr (kCategoryMode == 2) {
        if (bs.isDelta && enableSmsCaustics && scene.specularPrimCount > 0u && surfDepth >= 1u &&
            (matIdFlags & kMatFlagFromNonSms) == 0u && mat.roughness < 0.05f) {
            outPrevPdf = -1.0f;
        }
    }
    uint8_t nextVisMask = kVisGlossy;
    if constexpr (kCategoryMode == 0) {
        nextVisMask = bs.isTransmission ? kVisTransmission : kVisDiffuse;
    } else if constexpr (kCategoryMode == 1) {
        nextVisMask = bs.isDiffuse ? kVisDiffuse : kVisGlossy;
    } else {
        nextVisMask = bs.isTransmission ? kVisTransmission : kVisGlossy;
    }
    uint32_t nextDepthState = WithRayVisMask(depthState + 1u, nextVisMask);
    uint32_t dstIdx = 0xFFFFFFFFu;
    float diffEta = 1.0f;
    uint32_t diffFlags = 0u;
    if constexpr (kCategoryMode == 2) {
        if (isGlass && bs.isTransmission && (mat.flags & kMatFlagThinWalled) == 0u) {
            MediumStack curSt = LoadMediumStack(q.medStackIds, q.medStackMeta, q.capacity, i);
            MediumStack outStack =
                TransitionDielectricMediumStack(curSt, matId, enteringGlass, scene.materials,
                                                scene.materialExt, 0xFFFFFFFFu, scene.media);
            if (bs.isDelta) {
                float eI = (etaIOver > 0.0f) ? etaIOver : (enteringGlass ? 1.0f : mat.eta);
                float eT = (etaTOver > 0.0f) ? etaTOver : (enteringGlass ? mat.eta : 1.0f);
                diffEta = eI / fmaxf(1e-4f, eT);
                diffFlags = kRayDiffFlagDelta | kRayDiffFlagTransmission;
            }
            dstIdx =
                PushNextRayStack(nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(outBeta4),
                                 ns, outPrevPdf, pix, nextFlags, outStack, nextDepthState,
                                 nextConeWidth, outSpread, loadRayTime(), heroLambda, outBeta4.w);
        } else {
            if (bs.isDelta) {
                diffFlags = (isGlass && bs.isTransmission && (mat.flags & kMatFlagThinWalled) != 0u)
                                ? kRayDiffFlagPassThrough
                                : kRayDiffFlagDelta;
            }
            dstIdx = PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(outBeta4),
                                 ns, outPrevPdf, pix, nextFlags, medRef, nextDepthState,
                                 nextConeWidth, outSpread, loadRayTime(), heroLambda, outBeta4.w);
        }
    } else {
        if (bs.isDelta) diffFlags = kRayDiffFlagDelta;
        dstIdx = PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(outBeta4), ns,
                             outPrevPdf, pix, nextFlags, medRef, nextDepthState, nextConeWidth,
                             outSpread, loadRayTime(), heroLambda, outBeta4.w);
    }
    if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
        Point3f hitP(q.px[i], q.py[i], q.pz[i]);
        if constexpr (kCategoryMode == 0) {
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
        ShadeMaterialItem<0, false>(i, scene, q, depth, sampleIdx, maxDepth, rrStartDepth,
                                    indirectClamp, nextRays, shadowQ, film, unusedGb, 0u, unusedGi,
                                    guidingCells, guidingPaths, enableSmsCaustics);
    }
}

__global__ __launch_bounds__(128, 3) void EvalMatteRestirKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, RayQueue::View nextRays,
    ShadowRayQueue::View shadowQ, FilmBuffer::View film, PrimaryGBuffer::View restirGb,
    uint32_t restirFlags, GiSnapshotBuffer::CaptureView giCap, const GuidingCell* guidingCells,
    GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        ShadeMaterialItem<0, true>(i, scene, q, depth, sampleIdx, maxDepth, rrStartDepth,
                                   indirectClamp, nextRays, shadowQ, film, restirGb, restirFlags,
                                   giCap, guidingCells, guidingPaths, enableSmsCaustics);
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
        ShadeMaterialItem<1, false>(i, scene, q, depth, sampleIdx, maxDepth, rrStartDepth,
                                    indirectClamp, nextRays, shadowQ, film, unusedGb, 0u, unusedGi,
                                    guidingCells, guidingPaths, enableSmsCaustics);
    }
}

__global__ __launch_bounds__(128, 3) void EvalGlossyRestirKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, RayQueue::View nextRays,
    ShadowRayQueue::View shadowQ, FilmBuffer::View film, PrimaryGBuffer::View restirGb,
    uint32_t restirFlags, GiSnapshotBuffer::CaptureView giCap, const GuidingCell* guidingCells,
    GuidingPathBuffer::View guidingPaths, bool enableSmsCaustics) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        ShadeMaterialItem<1, true>(i, scene, q, depth, sampleIdx, maxDepth, rrStartDepth,
                                   indirectClamp, nextRays, shadowQ, film, restirGb, restirFlags,
                                   giCap, guidingCells, guidingPaths, enableSmsCaustics);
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
        ShadeMaterialItem<2, false>(i, scene, q, depth, sampleIdx, maxDepth, rrStartDepth,
                                    indirectClamp, nextRays, shadowQ, film, unusedGb, 0u, unusedGi,
                                    nullptr, unusedGp, enableSmsCaustics);
    }
}

template <int kCategoryMode>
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
        if constexpr (kCategoryMode == 0) {
            if (static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent) continue;
        }
        uint32_t pix = q.pixelIdx[i];
        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctUnit(q.ngOct[i]);
        Normal3f ns = DecodeOctUnit(q.nsOct[i]);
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
            if constexpr (kCategoryMode == 1) {
                if (mat.specularTexId >= 0 &&
                    static_cast<uint32_t>(mat.specularTexId) < scene.textureCount) {
                    float4 t = sampleTexGrad(mat.specularTexId);
                    mat.specular *= Vec3f(t.x, t.y, t.z);
                }
                if (mat.roughMetalTexId >= 0 &&
                    static_cast<uint32_t>(mat.roughMetalTexId) < scene.textureCount) {
                    float4 rm = sampleTexGrad(mat.roughMetalTexId);
                    if ((mat.flags & kMatFlagAnisoRoughTex) != 0u) {
                        mat.roughness = fmaxf(0.02f, mat.roughness * rm.y);
                        mat.roughnessV = fmaxf(0.02f, mat.roughnessV * rm.x);
                    } else {
                        mat.roughness = fmaxf(0.02f, mat.roughness * rm.y);
                        mat.roughnessV = fmaxf(0.02f, mat.roughnessV * rm.y);
                        mat.metallic = Clamp(mat.metallic * rm.z, 0.0f, 1.0f);
                    }
                }
            }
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
                           PrimaryGBuffer::View restirGb, uint32_t restirFlags,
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
                            PrimaryGBuffer::View restirGb, uint32_t restirFlags,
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

void LaunchEvalSmsCaustics(int categoryMode, uint32_t grid, DeviceSceneView scene,
                           MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
                           float indirectClamp, ShadowRayQueue::View shadowQ,
                           SmsCausticBuffer::View smsBuf, cudaStream_t stream) {
    if (categoryMode == 0) {
        EvalSmsCausticsKernel<0><<<grid, kBlockSize, 0, stream>>>(scene, q, depth, sampleIdx,
                                                                  indirectClamp, shadowQ, smsBuf);
    } else {
        EvalSmsCausticsKernel<1><<<grid, kBlockSize, 0, stream>>>(scene, q, depth, sampleIdx,
                                                                  indirectClamp, shadowQ, smsBuf);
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
