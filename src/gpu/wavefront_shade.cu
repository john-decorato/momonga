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
    float footprint = (q.coneFootprint != nullptr) ? q.coneFootprint[i] : 0.0f;
    uint32_t dpduOct = hasTangent ? q.dpduOct[i] : 0u;
    auto sampleTexLod = [&](int32_t texId, float u, float v) -> float4 {
        return SampleTexLodDev(scene, texId, u, v, footprint);
    };
    if (scene.textureCount > 0u) {
        const GpuMaterialExt* extTex = getMatExt();
        if (mat.normalTexId >= 0 || mat.bumpTexId >= 0 ||
            (extTex != nullptr && extTex->coatNormalTexId >= 0)) {
            ApplySurfaceNormalAndBump(scene, mat, extTex, matIdFlags, uv, footprint, ng, dpduOct,
                                      &ns);
        }

        if (mat.albedoTexId >= 0 && static_cast<uint32_t>(mat.albedoTexId) < scene.textureCount) {
            float4 texel = sampleTexLod(mat.albedoTexId, uv.x, uv.y);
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
            float4 rm = sampleTexLod(mat.roughMetalTexId, uv.x, uv.y);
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
                float4 texel = sampleTexLod(mat.specularTexId, uv.x, uv.y);
                mat.specular *= Vec3f(texel.x, texel.y, texel.z);
            }
            if (mat.extraTexId >= 0 && static_cast<uint32_t>(mat.extraTexId) < scene.textureCount) {
                if constexpr (kCategoryMode == 1) {
                    if ((mat.flags & kMatFlagClearcoatTex) != 0u) {
                        float ccTex = sampleTexLod(mat.extraTexId, uv.x, uv.y).x;
                        mat.clearcoat = Clamp(mat.clearcoat * ccTex, 0.0f, 1.0f);
                    } else if ((mat.flags & kMatFlagSheenTex) != 0u) {
                        float4 shTex = sampleTexLod(mat.extraTexId, uv.x, uv.y);
                        mat.sheenColor *= Vec3f(shTex.x, shTex.y, shTex.z);
                    }
                } else if constexpr (kCategoryMode == 2) {
                    if ((mat.flags & kMatFlagTransmissionTex) != 0u) {
                        float trTex = sampleTexLod(mat.extraTexId, uv.x, uv.y).x;
                        mat.albedo *= trTex;
                    }
                }
            }
        }
        if (extTex != nullptr) {
            ApplyMaterialExtTextures(scene, extTex, uv, footprint, ns, &mat,
                                     hasTangent ? &dpduOct : nullptr, nullptr);
        }
    }
    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
    float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
    float4 beta4 = MakeBeta4(beta, betaW);
    auto loadRayTime = [&]() -> float { return (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f; };
    auto loadMediumStack = [&]() -> uint64_t {
        return (q.mediumStack != nullptr) ? q.mediumStack[i] : kEmptyMediumStack;
    };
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
            EmitMaterialSurfaceRadiance(scene, mat, extEm, uv, footprint, beta, betaW, heroLambda,
                                        depth, pix, film);
        }
    }

    bool hasArea = (scene.lightCount > 0u);
    bool hasEnv = scene.envMap.valid;
    bool hasPunctual = (scene.punctualLightCount > 0u);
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
                     (hasArea || hasEnv || hasPunctual) && hasBeta && (pix < restirGb.capacity);
        canGi = ((restirFlags & 2u) != 0u) && !isTranslucent && roughEnoughForGi && hasBeta &&
                (static_cast<int>(depth) + 1 < maxDepth) && (pix < restirGb.capacity) &&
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
    uint64_t glassMedStack = kEmptyMediumStack;
    uint64_t nextTransmittedStack = kEmptyMediumStack;
    float etaIOver = -1.0f;
    float etaTOver = -1.0f;
    if constexpr (kCategoryMode == 2) {
        glassMedStack = loadMediumStack();
        nextTransmittedStack = glassMedStack;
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
                DielectricInterfaceInfo di =
                    (heroLambda != 0.0f)
                        ? ResolveDielectricInterfaceSpectral(
                              glassMedStack, matId, enteringGlass, scene.materials,
                              scene.spectralCurves, scene.spectralCurveCount, scene.spdSamples,
                              scene.materialSpectral, scene.materialSpectralCount,
                              fabsf(heroLambda), &isDispersive)
                        : ResolveDielectricInterface(glassMedStack, matId, enteringGlass,
                                                     scene.materials);
                if (di.isFalseInterface) {
                    if (static_cast<int>(depth) + 1 < maxDepth) {
                        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, -wo);
                        uint32_t ifaceFlags =
                            kPixelFlagSpecular |
                            (((matIdFlags & kMatFlagPrimaryAov) != 0u) ? kPixelFlagPrimaryAov : 0u);
                        float fConeW = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
                        float fConeS = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
                        PushNextRay(nextRays, Ray(nextOrig, -wo, kInfinity), beta, ns, 1.0f, pix,
                                    ifaceFlags, di.transmittedStack, fConeW, fConeS, loadRayTime(),
                                    heroLambda, betaW);
                    }
                    return;
                }
                etaIOver = di.etaI;
                etaTOver = di.etaT;
                nextTransmittedStack = di.transmittedStack;
            } else if (heroLambda != 0.0f) {
                uint16_t gmId = static_cast<uint16_t>(matId & 0xFFFFu);
                isDispersive = IsMaterialDispersive(mat, scene.materialSpectral,
                                                    scene.materialSpectralCount, gmId);
                float eLam = EvalDielectricEtaAtLambda(
                    mat, scene.spectralCurves, scene.spectralCurveCount, scene.spdSamples,
                    scene.materialSpectral, scene.materialSpectralCount, gmId, fabsf(heroLambda));
                etaIOver = ResolveIncidentEta(glassMedStack, scene.materials);
                etaTOver = eLam;
            } else if (TopMediumMatId(glassMedStack) != kAirMediumMatId) {
                etaIOver = ResolveIncidentEta(glassMedStack, scene.materials);
                etaTOver = mat.eta;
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

    // 1. Direct Lighting (ReSTIR DI at depth 0 if active, else NEE via Light BVH / Env / Punctual)
    if (!handleByRestir && !isSmoothDelta && (hasArea || hasEnv || hasPunctual)) {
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
        Vec3f neeTexScale(1.0f);
        bool neeHasTex = false;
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
                neeTMax = kInfinity;
                shadowOrig = OffsetRayOriginDist(p, errDist, ng, neeWi);
            }
        } else if (hasArea && uLightPick < (pEnv + pArea)) {
            float uArea = Clamp((uLightPick - pEnv) / fmaxf(pArea, 1e-6f), 0.0f, 0.999999f);
            Normal3f nRef = isGlass ? FaceForward(ns, wo) : ns;
            Point3f bvhOrig = OffsetRayOriginDist(p, errDist, ng, nRef);
            bool twoSidedCull = !isGlass && !isTranslucent;
            LightSampleResult ls =
                SampleLightBVH(scene.lightNodes, scene.lights, scene.lightNodeCount, bvhOrig, nRef,
                               twoSidedCull, uArea, uLightPos);
            float lightPdf = ls.areaPdf * pArea;
            if (ls.valid && lightPdf > 1e-6f) {
                Vec3f toLight = ls.lightPoint - bvhOrig;
                float dist = Length(toLight);
                if (dist > 1e-4f) {
                    Vec3f dirEst = toLight / dist;
                    shadowOrig = OffsetRayOriginDist(p, errDist, ng, dirEst);
                    Vec3f seg = ls.lightPoint - shadowOrig;
                    float segLen = Length(seg);
                    if (segLen > 1e-4f) {
                        Vec3f rad = ls.radiance;
                        int32_t spd = scene.lights[ls.lightIdx].spdId;
                        if (ls.emissiveTexId >= 0 &&
                            static_cast<uint32_t>(ls.emissiveTexId) < scene.textureCount) {
                            float4 emTex =
                                tex2D<float4>(scene.textures[ls.emissiveTexId], ls.uv.x, ls.uv.y);
                            neeTexScale = Vec3f(emTex.x, emTex.y, emTex.z);
                            neeHasTex = true;
                            rad *= neeTexScale;
                        }
                        if (Luminance(rad) > 0.0f || spd >= 0) {
                            neeValid = true;
                            neeWi = seg / segLen;
                            neeRad = rad;
                            neeSpdId = spd;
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
            if (pIdx >= scene.punctualLightCount) {
                pIdx = scene.punctualLightCount - 1u;
            }
            PunctualSampleResult ps =
                SamplePunctualLightDist(scene.punctualLights[pIdx], p, errDist, ng, uLightPos,
                                        scene.textures, scene.textureCount);
            if (ps.valid) {
                neeValid = true;
                // Analytic punctual lights are not in the triangle BVH, so BSDF rays cannot hit
                // them.
                neeIsDelta = true;
                neeWi = ps.wi;
                neeRad = ps.radiance;
                neeSpdId = scene.punctualLights[pIdx].spdId;
                neePdf =
                    (pPunct / static_cast<float>(scene.punctualLightCount)) * fmaxf(ps.pdf, 1e-8f);
                neeTMax = ps.tMax;
                shadowOrig = ps.shadowOrig;
            }
        }

        if (neeValid) {
            Vec3f wiLocal = frame.ToLocal(neeWi);
            float cosSurf = fabsf(Dot(ns, neeWi));
            if (heroLambda != 0.0f && cosSurf > 0.0f) {
                float bsdfPdf = 0.0f;
                uint64_t curMedStack = (kCategoryMode == 2) ? glassMedStack : loadMediumStack();
                float4 f4 = EvalMaterialBsdfSpectral4<kCategoryMode>(
                    scene, mat, matId, woLocal, wiLocal, heroLambda, 0u, etaIOver, etaTOver,
                    curMedStack, enteringGlass, &bsdfPdf);
                if ((neeIsDelta || bsdfPdf > 1e-6f) && MaxComponent4(f4) > 0.0f) {
                    float stTerm = (!isGlass && !isTranslucent && Dot(ns, neeWi) > 0.0f)
                                       ? ShadowTerminatorTerm(ng, ns, neeWi)
                                       : 1.0f;
                    float misWeight = neeIsDelta ? 1.0f : PowerHeuristic(1, neePdf, 1, bsdfPdf);
                    float4 rad4 = EvalRgbOrSpd4(scene, neeRad, neeSpdId, heroLambda);
                    if (neeSpdId >= 0 && neeHasTex) {
                        rad4 = Mul4(rad4, EvalRgbOrSpd4(scene, neeTexScale, -1, heroLambda));
                    }
                    float4 ld4 =
                        Scale4(Mul4(Mul4(beta4, f4), rad4), cosSurf * stTerm * misWeight / neePdf);
                    if (depth > 0u) ld4 = ClampRadiance4(ld4, indirectClamp);
                    if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
                        uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                        PushShadowRay(shadowQ, Ray(shadowOrig, neeWi, neeTMax), BetaVec3(ld4),
                                      shadowPix, loadRayTime(), heroLambda, ld4.w);
                    }
                }
            } else if (cosSurf > 0.0f) {
                float bsdfPdf = 0.0f;
                Vec3f f(0.0f);
                if constexpr (kCategoryMode == 0) {
                    f = EvalMatteBSDF(mat, woLocal, wiLocal, &bsdfPdf);
                } else if constexpr (kCategoryMode == 1) {
                    float eta1 = ResolveIncidentEtaFast(loadMediumStack(), scene.materials);
                    f = EvalGlossyBSDF(mat, woLocal, wiLocal, &bsdfPdf, getMatExt(),
                                       scene.sheenLtcLut, 1.0f, eta1);
                } else {
                    f = EvalGlassMirrorBSDF(mat, woLocal, wiLocal, &bsdfPdf, etaIOver, etaTOver,
                                            scene.dielectricELut, scene.dielectricEAvgLut);
                }
                if ((neeIsDelta || bsdfPdf > 1e-6f) && Luminance(f) > 0.0f) {
                    float stTerm = (!isGlass && !isTranslucent && Dot(ns, neeWi) > 0.0f)
                                       ? ShadowTerminatorTerm(ng, ns, neeWi)
                                       : 1.0f;
                    float misWeight = neeIsDelta ? 1.0f : PowerHeuristic(1, neePdf, 1, bsdfPdf);
                    Vec3f ld = beta * f * neeRad * (cosSurf * stTerm * misWeight / neePdf);
                    if (depth > 0u) ld = ClampRadiance(ld, indirectClamp);
                    if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                        uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                        PushShadowRay(shadowQ, Ray(shadowOrig, neeWi, neeTMax), ld, shadowPix,
                                      loadRayTime(), heroLambda);
                    }
                }
            }
        }
    }

    // 2. Indirect Bounce Sample
    if (static_cast<int>(depth) + 1 >= maxDepth) {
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
                    Vec3f f =
                        (kCategoryMode == 0)
                            ? EvalMatteBSDF(mat, woLocal, wiLoc, &bsdfPdf)
                            : EvalGlossyBSDF(
                                  mat, woLocal, wiLoc, &bsdfPdf, getMatExt(), scene.sheenLtcLut,
                                  1.0f, ResolveIncidentEtaFast(loadMediumStack(), scene.materials));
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
            bs = (kCategoryMode == 0)
                     ? SampleMatteBSDF(mat, woLocal, uBsdf, uChoice)
                     : SampleGlossyMaterialDev(
                           mat, woLocal, uBsdf, uChoice, getMatExt(), scene.sheenLtcLut,
                           ResolveIncidentEtaFast(loadMediumStack(), scene.materials));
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
        uint64_t curMedStack = (kCategoryMode == 2) ? glassMedStack : loadMediumStack();
        float4 w4 = EvalSampledBsdfWeight4<kCategoryMode>(
            scene, mat, matId, woLocal, bs, curMedStack, enteringGlass, isDispersive, etaIOver,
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
    if (static_cast<int>(depth) >= rrStartDepth) {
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
    uint32_t nextFlags =
        (bs.isDelta ? kPixelFlagSpecular : 0u) | (handleByRestir ? kPixelFlagRestirHandled : 0u);
    uint64_t outStack = (kCategoryMode == 2)
                            ? (bs.isTransmission ? nextTransmittedStack : glassMedStack)
                            : loadMediumStack();
    float nextConeWidth = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
    float nextConeSpread = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
    float outSpread = nextConeSpread + (bs.isDelta ? 0.0f : (mat.roughness * 0.25f));
    float outPrevPdf = bs.pdf;
    if constexpr (kCategoryMode == 2) {
        if (bs.isDelta && enableSmsCaustics && scene.specularPrimCount > 0u && depth >= 1u &&
            (matIdFlags & kMatFlagFromNonSms) == 0u && mat.roughness < 0.05f) {
            outPrevPdf = -1.0f;
        }
    }
    PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(outBeta4), ns, outPrevPdf,
                pix, nextFlags, outStack, nextConeWidth, outSpread, loadRayTime(), heroLambda,
                outBeta4.w);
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
        float footprint = (q.coneFootprint != nullptr) ? q.coneFootprint[i] : 0.0f;
        if (scene.textureCount > 0u) {
            auto sampleTexLod = [&](int32_t texId) -> float4 {
                float lod = 0.0f;
                if (scene.textureDims != nullptr && footprint > 0.0f) {
                    lod = Clamp(log2f(fmaxf(1e-6f, footprint * scene.textureDims[texId])), 0.0f,
                                10.0f);
                }
                return tex2DLod<float4>(scene.textures[texId], uv.x, uv.y, lod);
            };
            if (mat.albedoTexId >= 0 &&
                static_cast<uint32_t>(mat.albedoTexId) < scene.textureCount) {
                float4 t = sampleTexLod(mat.albedoTexId);
                mat.albedo *= Vec3f(t.x, t.y, t.z);
            }
            if constexpr (kCategoryMode == 1) {
                if (mat.specularTexId >= 0 &&
                    static_cast<uint32_t>(mat.specularTexId) < scene.textureCount) {
                    float4 t = sampleTexLod(mat.specularTexId);
                    mat.specular *= Vec3f(t.x, t.y, t.z);
                }
                if (mat.roughMetalTexId >= 0 &&
                    static_cast<uint32_t>(mat.roughMetalTexId) < scene.textureCount) {
                    float4 rm = sampleTexLod(mat.roughMetalTexId);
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

        uint64_t mediumStack = (q.mediumStack != nullptr) ? q.mediumStack[i] : kEmptyMediumStack;
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);

        SmsCausticResult res{};
        if (!TrySolveSmsCaustic<kCategoryMode>(scene, p, errDist, ng, ns, mat, matId, wo, sampleIdx,
                                               seed, rayTime, heroLambda, mediumStack, &res)) {
            continue;
        }
        float4 ld4 = Mul4(beta4, res.ld4);
        if (depth > 0u) ld4 = ClampRadiance4(ld4, indirectClamp);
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
        smsBuf.pixelIdx[cIdx] = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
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
            Ray r1(Point3f(shadowQ.ox[s1], shadowQ.oy[s1], shadowQ.oz[s1]),
                   Vec3f(shadowQ.dx[s1], shadowQ.dy[s1], shadowQ.dz[s1]), shadowQ.tMax[s1]);
            Ray r2(Point3f(shadowQ.ox[s2], shadowQ.oy[s2], shadowQ.oz[s2]),
                   Vec3f(shadowQ.dx[s2], shadowQ.dy[s2], shadowQ.dz[s2]), shadowQ.tMax[s2]);
            uint32_t h1 = HashCombine(rawPix, HashCombine(sampleIdx, 0x9E3779B9u));
            uint32_t h2 = HashCombine(rawPix, HashCombine(sampleIdx, 0x517CC1B7u));
            ld4 = Mul4(ld4, EvaluateMediaTransmittance4(scene, r1, h1, heroLambda));
            ld4 = Mul4(ld4, EvaluateMediaTransmittance4(scene, r2, h2, heroLambda));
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
