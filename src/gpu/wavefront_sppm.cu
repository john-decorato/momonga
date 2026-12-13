#include "accel/cwbvh_traversal.cuh"
#include "accel/extra_primitives.cuh"
#include "gpu/sppm.cuh"
#include "gpu/wavefront_common.cuh"
#include "gpu/wavefront_hit_shade.cuh"
#include "gpu/wavefront_launchers.hpp"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "lights/physical_sky.cuh"
#include "materials/bsdf_eval.cuh"
#include "sampling/distributions.cuh"
#include "sampling/sampler.cuh"
#include "spectral/spectral_bsdf.cuh"
#include "spectral/spectral_eval.cuh"
#include "spectral/spectrum.cuh"

#include <algorithm>
#include <cstdint>

namespace pbrt {
namespace kernels {

namespace {

inline constexpr uint32_t kSppmBlockSize = 128u;
inline constexpr uint32_t kSppmUpdateBlockSize = 256u;

PBRT_D uint32_t SppmNextRng(uint32_t& state) {
    state ^= state << 13u;
    state ^= state >> 17u;
    state ^= state << 5u;
    return state;
}

PBRT_D float SppmRand01(uint32_t& state) {
    return static_cast<float>(SppmNextRng(state) >> 8u) * (1.0f / 16777216.0f);
}

PBRT_D float EvalRgbOrSpdSingleDev(const DeviceSceneView& scene, const Vec3f& rgb, int32_t spdId,
                                   float lambdaNm) {
    if (spdId >= 0 && scene.spectralCurves != nullptr &&
        static_cast<uint32_t>(spdId) < scene.spectralCurveCount) {
        return fmaxf(0.0f, EvalSpectralCurve(scene.spectralCurves, scene.spectralCurveCount,
                                             scene.spdSamples, spdId, lambdaNm));
    }
    return fmaxf(0.0f, EvalRgbSpectrum(rgb, lambdaNm, scene.rgb2specLut));
}

PBRT_D bool IsSppmSpecularSurface(const GpuMaterial& mat, const GpuMaterialExt* ext,
                                  float glossyThreshold) {
    auto type = static_cast<MaterialType>(mat.type);
    if (type == MaterialType::kMirror) {
        return (mat.roughness < glossyThreshold && mat.roughnessV < glossyThreshold);
    }
    if (type == MaterialType::kGlass) {
        return (mat.roughness < glossyThreshold && mat.roughnessV < glossyThreshold);
    }
    if (type == MaterialType::kMetal) {
        return (mat.roughness < glossyThreshold && mat.roughnessV < glossyThreshold);
    }
    if (type == MaterialType::kPrincipled) {
        const bool isTrans = (ext != nullptr && ext->transmissionWeight > 0.0f);
        return (mat.roughness < glossyThreshold && mat.roughnessV < glossyThreshold &&
                (mat.metallic > 0.5f || isTrans));
    }
    return false;
}

PBRT_D bool IsSppmNonDeltaReceiver(const GpuMaterial& mat, const GpuMaterialExt* ext,
                                   float glossyThreshold) {
    auto type = static_cast<MaterialType>(mat.type);
    if (type == MaterialType::kInterface) return false;
    if ((mat.flags & (kMatFlagUnlit | kMatFlagHoldout)) != 0u) return false;
    return !IsSppmSpecularSurface(mat, ext, glossyThreshold);
}

PBRT_D_NOINLINE Vec3f EvalSppmMaterialBsdfDev(const DeviceSceneView& scene, const GpuMaterial& mat,
                                              uint32_t matId, Vec3f woLocal, Vec3f wiLocal,
                                              float etaI, float etaT, float* outPdf) {
    auto cat = static_cast<MaterialCategory>(mat.category);
    const GpuMaterialExt* matExt = LookupMaterialExtPtr(scene.materialExt, mat.flags, matId);
    if (cat == MaterialCategory::kMatte) {
        return EvalMatteBSDF(mat, woLocal, wiLocal, outPdf, 1.0f);
    }
    if (cat == MaterialCategory::kGlossy) {
        return EvalGlossyBSDF(mat, woLocal, wiLocal, outPdf, matExt, scene.sheenLtcLut, 1.0f, 1.0f);
    }
    if (cat == MaterialCategory::kGlassMirror) {
        return EvalGlassMirrorBSDF(mat, woLocal, wiLocal, outPdf, etaI, etaT, scene.dielectricELut,
                                   scene.dielectricEAvgLut);
    }
    if (cat == MaterialCategory::kSpecial &&
        static_cast<MaterialType>(mat.type) == MaterialType::kPrincipled && matExt != nullptr) {
        return EvalPrincipledUberBSDF(mat, *matExt, woLocal, wiLocal, outPdf, etaI, etaT,
                                      scene.dielectricELut, scene.dielectricEAvgLut,
                                      scene.sheenLtcLut, 1.0f);
    }
    return EvalBSDF(mat, woLocal, wiLocal, outPdf, matExt, scene.dielectricELut,
                    scene.dielectricEAvgLut, scene.sheenLtcLut, 1.0f);
}

PBRT_D_NOINLINE BSDFSample
SampleSppmMaterialBsdfDev(const DeviceSceneView& scene, const GpuMaterial& mat, uint32_t matId,
                          Vec3f woLocal, Vec2f uBsdf, float uChoice, float etaI, float etaT,
                          TransportMode mode = TransportMode::kRadiance) {
    auto cat = static_cast<MaterialCategory>(mat.category);
    const GpuMaterialExt* matExt = LookupMaterialExtPtr(scene.materialExt, mat.flags, matId);
    BSDFSample bs{};
    if (cat == MaterialCategory::kMatte) {
        bs = SampleMatteBSDF(mat, woLocal, uBsdf, uChoice, 1.0f);
    } else if (cat == MaterialCategory::kGlossy) {
        bs = SampleGlossyBSDF(mat, woLocal, uBsdf, uChoice, matExt, scene.sheenLtcLut, 1.0f);
    } else if (cat == MaterialCategory::kGlassMirror) {
        bs = SampleGlassMirrorBSDF(mat, woLocal, uBsdf, uChoice, etaI, etaT, scene.dielectricELut,
                                   scene.dielectricEAvgLut);
    } else if (cat == MaterialCategory::kSpecial &&
               static_cast<MaterialType>(mat.type) == MaterialType::kPrincipled &&
               matExt != nullptr) {
        bs = SamplePrincipledUberBSDF(mat, *matExt, woLocal, uBsdf, uChoice, etaI, etaT,
                                      scene.dielectricELut, scene.dielectricEAvgLut,
                                      scene.sheenLtcLut, 1.0f);
    } else {
        bs = SampleBSDF(mat, woLocal, uBsdf, uChoice, matExt, scene.dielectricELut,
                        scene.dielectricEAvgLut, scene.sheenLtcLut, 1.0f);
    }
    if (mode == TransportMode::kImportance && bs.valid && bs.isTransmission && etaI > 0.0f &&
        etaT > 0.0f && (mat.flags & kMatFlagThinWalled) == 0u) {
        bs.f = bs.f * ((etaT * etaT) / fmaxf(1e-6f, etaI * etaI));
    }
    return bs;
}

PBRT_D_NOINLINE void PushSppmPhotonDev(SppmPhotonQueue::View q, Point3f orig, Vec3f dir, Vec3f flux,
                                       float rayTime, float heroLambda) {
    uint32_t slot = WarpAtomicInc(q.count);
    if (slot >= q.capacity) return;
    q.ox[slot] = orig.x;
    q.oy[slot] = orig.y;
    q.oz[slot] = orig.z;
    q.dx[slot] = dir.x;
    q.dy[slot] = dir.y;
    q.dz[slot] = dir.z;
    q.fluxR[slot] = flux.x;
    q.fluxG[slot] = flux.y;
    q.fluxB[slot] = flux.z;
    if (q.rayTime != nullptr) q.rayTime[slot] = rayTime;
    if (q.heroLambda != nullptr) q.heroLambda[slot] = heroLambda;
}

struct SppmResolvedHit {
    Point3f p{0.0f};
    Normal3f ng{0.0f, 1.0f, 0.0f};
    Normal3f ns{0.0f, 1.0f, 0.0f};
    Vec3f dpdu{1.0f, 0.0f, 0.0f};
    Vec2f uv{0.0f, 0.0f};
    float errDist = 0.0f;
    uint32_t matId = 0u;
    bool hasTangent = false;
    bool valid = false;
};

template <bool kTwoLevel>
PBRT_D_NOINLINE SppmResolvedHit ResolveSppmPhotonHitDev(const DeviceSceneView& scene, Point3f rayO,
                                                        Vec3f rayD, float rayTime,
                                                        SppmPhotonHit hit) {
    SppmResolvedHit out{};
    if (hit.triIdx == 0xFFFFFFFFu || !isfinite(hit.hitT)) return out;
    Ray ray(rayO, rayD, hit.hitT);

    if (hit.instIdx == kHitInstSphere) {
        if (scene.spherePrims == nullptr || hit.triIdx >= scene.spherePrimCount) return out;
        const GpuSpherePrim sp = scene.spherePrims[hit.triIdx];
        ExtraPrimHit eh =
            BuildSphereExtraPrimHit(ray, hit.hitT, sp.center, sp.radius, sp.matId,
                                    PackExtraPrimRef(kExtraKindSphere, hit.triIdx), sp.matId + 1u);
        out.p = eh.p;
        out.ng = eh.ng;
        out.ns = eh.ng;
        out.dpdu = eh.dpdu;
        out.uv = eh.uv;
        out.errDist = eh.errDist;
        out.matId = eh.matId;
        out.hasTangent = true;
        out.valid = true;
        return out;
    }
    if (hit.instIdx == kHitInstCurve) {
        if (scene.curves == nullptr || hit.triIdx >= scene.curveCount) return out;
        ExtraPrimHit eh = BuildCurveBezierExtraPrimHit(ray, hit.hitT, scene.curves[hit.triIdx],
                                                       hit.triIdx, hit.b1, true);
        out.p = eh.p;
        out.ng = eh.ng;
        out.ns = eh.ng;
        out.dpdu = eh.dpdu;
        out.uv = eh.uv;
        out.errDist = eh.errDist;
        out.matId = eh.matId;
        out.hasTangent = true;
        out.valid = true;
        return out;
    }
    if (hit.instIdx == kHitInstCurveCustom || hit.instIdx == kHitInstAnalytic) {
        uint32_t kind = (hit.instIdx == kHitInstAnalytic) ? kExtraKindAnalytic : kExtraKindCurve;
        uint32_t primRef = PackExtraPrimRef(kind, hit.triIdx);
        ExtraPrimHit eh{};
        if (!ResolveExtraPrimHitByRef(scene.extraPrimRes, primRef, ray, rayTime, hit.hitT, &eh,
                                      hit.b1)) {
            return out;
        }
        out.p = eh.p;
        out.ng = eh.ng;
        out.ns = eh.ng;
        out.dpdu = eh.dpdu;
        out.uv = eh.uv;
        out.errDist = eh.errDist;
        out.matId = eh.matId;
        out.hasTangent = true;
        out.valid = true;
        return out;
    }

    const TriShading ts = scene.triShading[hit.triIdx];
    TriGeom tg = scene.triGeom[hit.triIdx];
    float b1 = hit.b1;
    float b2 = hit.b2;
    float b0 = 1.0f - b1 - b2;
    Normal3f ns(0.0f, 1.0f, 0.0f);
    Normal3f ng(0.0f, 1.0f, 0.0f);
    if (TriMotionHasVertexDeform(scene.motionRes)) {
        MotionTriHit mh = EvalMotionTriHit(scene.triGeom, scene.triShading, scene.triMotion,
                                           scene.motionRes, hit.triIdx, b1, b2, rayTime);
        tg.v0 = mh.verts.v0;
        tg.v1 = mh.verts.v1;
        tg.v2 = mh.verts.v2;
        ns = mh.ns;
        ng = mh.ng;
    } else {
        ns = Normalize(b0 * ts.n0 + b1 * ts.n1 + b2 * ts.n2);
        ng = ts.geomNormal;
    }
    Point3f p = b0 * tg.v0 + b1 * tg.v1 + b2 * tg.v2;
    float triScale = fmaxf(MaxComponent(Vec3f(Abs(tg.v0))),
                           fmaxf(MaxComponent(Vec3f(Abs(tg.v1))), MaxComponent(Vec3f(Abs(tg.v2)))));
    Vec3f pErr =
        Gamma(7) * (Vec3f(Abs(b0 * tg.v0)) + Vec3f(Abs(b1 * tg.v1)) + Vec3f(Abs(b2 * tg.v2)));
    float minErr = Gamma(7) * triScale;
    pErr = Vec3f(fmaxf(pErr.x, minErr), fmaxf(pErr.y, minErr), fmaxf(pErr.z, minErr));
    Vec2f uv = b0 * ts.uv0 + b1 * ts.uv1 + b2 * ts.uv2;

    uint32_t canonicalInstId = 0xFFFFFFFFu;
    if constexpr (kTwoLevel) {
        if (hit.instIdx != 0xFFFFFFFFu && scene.instances != nullptr) {
            const GpuInstance inst = scene.instances[hit.instIdx];
            canonicalInstId = inst.instanceId;
            float o2w[12];
            float w2o[12];
            if (InstanceHasMotionKeys(scene.motionRes, canonicalInstId)) {
                EvalInstanceMotionMats(scene.motionRes, canonicalInstId, rayTime, o2w, w2o);
            } else {
                for (int k = 0; k < 12; ++k) {
                    o2w[k] = inst.objToWorld[k];
                    w2o[k] = inst.worldToObj[k];
                }
            }
            pErr = TransformPointError3x4(o2w, p, pErr);
            p = TransformPoint3x4(o2w, p);
            ns = TransformNormalInvT3x4(w2o, ns);
            ng = TransformNormalInvT3x4(w2o, ng);
        }
    }

    out.p = p;
    out.ng = ng;
    out.ns = ns;
    out.uv = uv;
    out.errDist = Dot(Abs(ng), pErr);
    out.matId = ResolveInstanceMatId(ts.matId, canonicalInstId, scene.instExtRes);
    out.hasTangent = false;
    out.valid = true;
    return out;
}

PBRT_D_NOINLINE void SplatPhotonToGridDev(const DeviceSceneView& scene,
                                          SppmVisiblePointBuffer::View vp,
                                          SppmPixelStateBuffer::View state,
                                          SppmHashGridBuffer::View gridBuf, Point3f p, Normal3f ng,
                                          Vec3f woPhoton, Vec3f photonFlux, float heroLambda) {
    float4 gp0 = gridBuf.gridParams[0];
    float4 gp1 = gridBuf.gridParams[1];
    float invCellSize = gp1.w;
    if (invCellSize <= 0.0f) return;
    if (p.x < gp0.x || p.y < gp0.y || p.z < gp0.z || p.x > gp1.x || p.y > gp1.y || p.z > gp1.z) {
        return;
    }

    SppmCellCoord cell = SppmPointToCell(p, Point3f(gp0.x, gp0.y, gp0.z), invCellSize);
    uint32_t bucket = SppmHashCell(cell.x, cell.y, cell.z);
    uint32_t nodeIdx = gridBuf.head[bucket];
    uint32_t steps = 0u;
    const bool isSpectral = (heroLambda > 0.0f);

    while (nodeIdx != 0xFFFFFFFFu && steps < vp.capacity) {
        uint32_t vpPix = gridBuf.nodePixel[nodeIdx];
        nodeIdx = gridBuf.nodeNext[nodeIdx];
        ++steps;

        if (vpPix >= vp.capacity || vp.valid[vpPix] == 0u) continue;
        float r = state.radius[vpPix];
        Point3f vpP(vp.px[vpPix], vp.py[vpPix], vp.pz[vpPix]);
        Vec3f diff = p - vpP;
        if (LengthSquared(diff) > r * r) continue;

        Normal3f vpNg = DecodeOctNormal(vp.ngOct[vpPix]);
        if (Dot(vpNg, woPhoton) <= 0.0f) continue;
        if (Dot(vpNg, ng) <= 0.1f) continue;

        Normal3f vpNs = DecodeOctNormal(vp.nsOct[vpPix]);
        Vec3f vpWo = DecodeOctUnit(vp.woOct[vpPix]);
        uint32_t matIdFlags = vp.matIdFlags[vpPix];
        uint32_t vpMatId = matIdFlags & kMatIdMask;
        GpuMaterial vpMat = scene.materials[vpMatId];
        vpMat.albedo = Vec3f(vp.albedoR[vpPix], vp.albedoG[vpPix], vp.albedoB[vpPix]);
        vpMat.specular = Vec3f(vp.specR[vpPix], vp.specG[vpPix], vp.specB[vpPix]);
        vpMat.roughness = vp.roughU[vpPix];
        vpMat.roughnessV = vp.roughV[vpPix];
        vpMat.metallic = vp.metallic[vpPix];
        vpMat.eta = vp.eta[vpPix];

        Frame vpFrame = Frame::FromZ(vpNs);
        if ((matIdFlags & kMatFlagHasTangent) != 0u &&
            fabsf(vpMat.roughness - vpMat.roughnessV) > 1e-4f) {
            vpFrame = Frame::FromZAndTangent(vpNs, DecodeOctUnit(vp.dpduOct[vpPix]));
        }
        Vec3f woLocal = vpFrame.ToLocal(vpWo);
        Vec3f wiLocal = vpFrame.ToLocal(woPhoton);

        Vec3f fRgb =
            EvalSppmMaterialBsdfDev(scene, vpMat, vpMatId, woLocal, wiLocal, -1.0f, -1.0f, nullptr);
        if (MaxComponent(fRgb) <= 0.0f) continue;

        Vec3f vpBeta(vp.betaR[vpPix], vp.betaG[vpPix], vp.betaB[vpPix]);
        Vec3f contrib(0.0f);
        if (isSpectral) {
            float fLam = fmaxf(0.0f, EvalRgbSpectrum(fRgb, heroLambda, scene.rgb2specLut));
            Vec3f photonRgb = SpectralSampleToLinearRGB(photonFlux.x * fLam, heroLambda);
            contrib = vpBeta * photonRgb;
        } else {
            contrib = vpBeta * photonFlux * fRgb;
        }
        if (!IsFinite(contrib)) continue;

        atomicAdd(&state.M[vpPix], 1u);
        if (contrib.x != 0.0f) atomicAdd(&state.phiR[vpPix], contrib.x);
        if (contrib.y != 0.0f) atomicAdd(&state.phiG[vpPix], contrib.y);
        if (contrib.z != 0.0f) atomicAdd(&state.phiB[vpPix], contrib.z);
    }
}

PBRT_D_NOINLINE void EmitSppmLightPhotonDev(const DeviceSceneView& scene, uint32_t photonIdx,
                                            uint32_t iterIdx, Point3f worldCenter,
                                            float worldRadius, float shutterOpen,
                                            float shutterClose, bool enableSpectral,
                                            SppmPhotonQueue::View photonsOut) {
    uint32_t rng = HashCombine(photonIdx + 1u, HashCombine(iterIdx + 1u, 0x9E3779B9u));
    if (rng == 0u) rng = 0x12345678u;

    float rayTime = shutterOpen;
    if (shutterClose > shutterOpen) {
        rayTime = Lerp(SppmRand01(rng), shutterOpen, shutterClose);
    }

    float heroLambda = 0.0f;
    float invLambdaPdfSpan = 1.0f;
    if (enableSpectral) {
        float uLam = SppmRand01(rng);
        heroLambda = SampleVisibleWavelength(uLam);
        float lamPdf = VisibleWavelengthPdf(heroLambda);
        if (lamPdf <= 1e-8f) return;
        invLambdaPdfSpan = 1.0f / (lamPdf * kLambdaSpan);
    }

    const bool hasEnv =
        (scene.infiniteLightCount > 0u && scene.infiniteLights != nullptr && scene.probEnv > 0.0f);
    const bool hasSun =
        (scene.sunDisk != nullptr && scene.sunDisk->enabled != 0u && scene.probSunDisk > 0.0f);
    const bool hasBvh =
        (scene.lightNodeCount > 0u && scene.lightNodes != nullptr && scene.probLightBvh > 0.0f);
    const bool hasDir = (scene.directionalCount > 0u && scene.directionalIndices != nullptr &&
                         scene.directionalCdf != nullptr && scene.directionalPmf != nullptr &&
                         scene.probDirectional > 0.0f);

    float wEnv = hasEnv ? scene.probEnv : 0.0f;
    float wSun = hasSun ? scene.probSunDisk : 0.0f;
    float wBvh = hasBvh ? scene.probLightBvh : 0.0f;
    float wDir = hasDir ? scene.probDirectional : 0.0f;
    float wSum = wEnv + wSun + wBvh + wDir;
    if (wSum <= 1e-8f) return;
    float invSum = 1.0f / wSum;
    float pEnv = wEnv * invSum;
    float pSun = wSun * invSum;
    float pBvh = wBvh * invSum;
    float pDir = wDir * invSum;

    float uCat = SppmRand01(rng);
    Vec2f uPos(SppmRand01(rng), SppmRand01(rng));
    Vec2f uDir(SppmRand01(rng), SppmRand01(rng));

    Point3f orig(0.0f);
    Vec3f dir(0.0f, -1.0f, 0.0f);
    Vec3f baseColor(0.0f);
    Vec3f texScale(1.0f);
    int32_t spdId = -1;
    float fluxGeomScale = 0.0f;
    constexpr uint8_t kSppmPhotonVis =
        static_cast<uint8_t>(kVisDiffuse | kVisGlossy | kVisTransmission);

    if (hasBvh && uCat < pBvh) {
        float uTree = Clamp(uCat / fmaxf(pBvh, 1e-6f), 0.0f, 0.999999f);
        uint32_t nodeIdx = 0u;
        float pmf = pBvh;
        while (scene.lightNodes[nodeIdx].isLeaf == 0u) {
            uint32_t leftIdx = nodeIdx + 1u;
            uint32_t rightIdx = scene.lightNodes[nodeIdx].leftOrLight;
            float wL = fmaxf(0.0f, scene.lightNodes[leftIdx].phi);
            float wR = fmaxf(0.0f, scene.lightNodes[rightIdx].phi);
            float s = wL + wR;
            float pL = (s > 0.0f) ? (wL / s) : 0.5f;
            if (pL >= 1.0f || (pL > 0.0f && uTree < pL)) {
                uTree = Clamp(uTree / fmaxf(pL, 1e-6f), 0.0f, 0.999999f);
                pmf *= pL;
                nodeIdx = leftIdx;
            } else {
                float pR = 1.0f - pL;
                uTree = Clamp((uTree - pL) / fmaxf(pR, 1e-6f), 0.0f, 0.999999f);
                pmf *= pR;
                nodeIdx = rightIdx;
            }
        }
        if (pmf <= 1e-12f) return;

        const LightBVHNode leaf = scene.lightNodes[nodeIdx];
        if (leaf.isLeaf == 1u) {
            uint32_t lid = leaf.leftOrLight;
            if (scene.lights == nullptr || lid >= scene.lightCount) return;
            if (!IsAreaLightVisible(scene.passRes, lid, kSppmPhotonVis)) return;
            const GpuAreaLight light = scene.lights[lid];
            if (light.area <= 1e-10f) return;

            Vec2f uTri = uPos;
            float texPdf = 1.0f;
            if (light.distId >= 0 && scene.lightAliasEntries != nullptr &&
                scene.lightAliasDescs != nullptr) {
                uTri = SampleAliasTable2D(scene.lightAliasEntries,
                                          scene.lightAliasDescs[light.distId], uPos, &texPdf);
            }
            Vec2f bary = SampleUniformTriangle(uTri);
            float b0 = bary.x;
            float b1 = bary.y;
            float b2 = 1.0f - b0 - b1;
            Point3f lp = b0 * light.v0 + b1 * light.v1 + b2 * light.v2;
            Vec3f pErr = Gamma(7) * (Vec3f(Abs(b0 * light.v0)) + Vec3f(Abs(b1 * light.v1)) +
                                     Vec3f(Abs(b2 * light.v2)));

            Normal3f nEmit = (LengthSquared(light.normal) > 1e-12f) ? Normalize(light.normal)
                                                                    : Normal3f(0.0f, -1.0f, 0.0f);
            float sideScale = 1.0f;
            if (light.IsDoubleSided()) {
                sideScale = 2.0f;
                if (SppmRand01(rng) < 0.5f) nEmit = -nEmit;
            }
            Frame f = Frame::FromZ(nEmit);
            Vec3f localDir = SampleCosineHemisphere(uDir);
            dir = Normalize(f.ToWorld(localDir));
            orig = OffsetRayOrigin(lp, pErr, nEmit, dir);

            if (light.emissiveTexId >= 0 &&
                static_cast<uint32_t>(light.emissiveTexId) < scene.textureCount) {
                Vec2f uv = b0 * light.uv0 + b1 * light.uv1 + b2 * light.uv2;
                float4 tc = SampleTexDev(scene, light.emissiveTexId, uv.x, uv.y);
                texScale = Vec3f(tc.x, tc.y, tc.z);
            }
            baseColor = light.radiance;
            spdId = light.spdId;
            fluxGeomScale = (sideScale * kPi * light.area) / (pmf * fmaxf(1e-8f, texPdf));
        } else if (leaf.isLeaf == 2u) {
            uint32_t pIdx = leaf.leftOrLight;
            if (scene.punctualLights == nullptr || pIdx >= scene.punctualLightCount) return;
            if (!IsPunctualLightVisible(scene.passRes, pIdx, kSppmPhotonVis)) return;
            const GpuPunctualLight pl = scene.punctualLights[pIdx];
            auto pType = static_cast<PunctualLightType>(pl.type);
            baseColor = pl.colorIntensity;
            spdId = pl.spdId;

            if (pType == PunctualLightType::kPoint) {
                float dirPdf = kInv4Pi;
                if (pl.profileDistId >= 0 && scene.lightAliasEntries != nullptr &&
                    scene.lightAliasDescs != nullptr) {
                    dir = SampleIESDirection(pl, scene.lightAliasEntries, scene.lightAliasDescs,
                                             uDir, &dirPdf);
                } else {
                    dir = SampleUniformSphere(uDir);
                }
                orig = pl.position;
                texScale = EvalPhotometricProfile(pl, dir, scene.textures, scene.textureCount);
                fluxGeomScale = 1.0f / (pmf * fmaxf(1e-8f, dirPdf));
            } else if (pType == PunctualLightType::kSpot) {
                Vec3f spotFwd = (LengthSquared(pl.direction) > 1e-12f) ? Normalize(pl.direction)
                                                                       : Vec3f(0.0f, -1.0f, 0.0f);
                Frame f = BuildPunctualLightFrame(pl);
                float cosO = Clamp(pl.cosOuter, -0.9999f, 0.9999f);
                if ((pl.flags & kPunctualFlagGobo) != 0u) {
                    float cosC = Clamp(pl.cosOuter, 0.01f, 0.9999f);
                    float tanO = sqrtf(fmaxf(1e-6f, 1.0f - cosC * cosC)) / cosC;
                    float aspect = (pl.goboAspect > 1e-4f) ? pl.goboAspect : 1.0f;
                    float a = aspect * tanO;
                    float b = tanO;
                    cosO = Clamp(1.0f / sqrtf(1.0f + a * a + b * b) - 1e-3f, -0.9999f, 0.9999f);
                }
                float cosTheta = Lerp(uDir.x, cosO, 1.0f);
                float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - cosTheta * cosTheta));
                float phi = 2.0f * kPi * uDir.y;
                Vec3f localD(sinTheta * cosf(phi), sinTheta * sinf(phi), cosTheta);
                dir = Normalize(f.ToWorld(localD));
                orig = pl.position;
                float dirPdf = 1.0f / (2.0f * kPi * fmaxf(1e-6f, 1.0f - cosO));
                float falloff = EvalSpotConeFalloff(pl, dir);
                Vec3f prof = EvalPhotometricProfile(pl, dir, scene.textures, scene.textureCount);
                texScale = prof * falloff;
                fluxGeomScale = 1.0f / (pmf * fmaxf(1e-8f, dirPdf));
                (void)spotFwd;
            } else if (pType == PunctualLightType::kSphere) {
                float r = pl.radius;
                if (r <= 1e-5f) return;
                Normal3f nEmit = Normal3f(SampleUniformSphere(uPos));
                Frame f = Frame::FromZ(nEmit);
                dir = Normalize(f.ToWorld(SampleCosineHemisphere(uDir)));
                orig = pl.position + Vec3f(nEmit) * (r * (1.0f + 1e-4f));
                if (pl.ProfileTexId() >= 0) {
                    texScale = EvalPhotometricProfile(pl, dir, scene.textures, scene.textureCount);
                }
                fluxGeomScale = (4.0f * kPi * kPi * r * r) / pmf;
            } else if (pType == PunctualLightType::kDisk) {
                float r = pl.radius;
                if (r <= 1e-5f) return;
                Normal3f nEmit = (LengthSquared(pl.direction) > 1e-12f)
                                     ? Normal3f(Normalize(pl.direction))
                                     : Normal3f(0.0f, -1.0f, 0.0f);
                float sideScale = 1.0f;
                if ((pl.flags & kPunctualFlagDoubleSided) != 0u) {
                    sideScale = 2.0f;
                    if (SppmRand01(rng) < 0.5f) nEmit = -nEmit;
                }
                Frame f = Frame::FromZ(nEmit);
                Vec2f diskP = SampleConcentricDisk(uPos) * r;
                Point3f lp = pl.position + f.x * diskP.x + f.y * diskP.y;
                dir = Normalize(f.ToWorld(SampleCosineHemisphere(uDir)));
                orig = lp + Vec3f(nEmit) * fmaxf(1e-4f, r * 1e-4f);
                if (pl.ProfileTexId() >= 0) {
                    texScale = EvalPhotometricProfile(pl, dir, scene.textures, scene.textureCount);
                }
                fluxGeomScale = (sideScale * kPi * kPi * r * r) / pmf;
            } else if (pType == PunctualLightType::kQuad) {
                float area = Length(Cross(pl.edgeU, pl.edgeV));
                if (area <= 1e-10f) return;
                Normal3f nEmit = QuadLightNormal(pl);
                float sideScale = 1.0f;
                if ((pl.flags & kPunctualFlagDoubleSided) != 0u) {
                    sideScale = 2.0f;
                    if (SppmRand01(rng) < 0.5f) nEmit = -nEmit;
                }
                Point3f lp = pl.position + uPos.x * pl.edgeU + uPos.y * pl.edgeV;
                Frame f = Frame::FromZ(nEmit);
                dir = Normalize(f.ToWorld(SampleCosineHemisphere(uDir)));
                orig = lp + Vec3f(nEmit) * fmaxf(1e-4f, sqrtf(area) * 1e-4f);
                if (pl.ProfileTexId() >= 0) {
                    texScale = EvalQuadProfileTex(pl, lp, scene.textures, scene.textureCount);
                }
                fluxGeomScale = (sideScale * kPi * area) / pmf;
            } else {
                return;
            }
        }
    } else if (hasDir && uCat < (pBvh + pDir)) {
        float uD = Clamp((uCat - pBvh) / fmaxf(pDir, 1e-6f), 0.0f, 0.999999f);
        uint32_t slot = SampleDirectionalIndex(scene.directionalCdf, scene.directionalCount, uD);
        uint32_t pIdx = scene.directionalIndices[slot];
        float pmf = pDir * scene.directionalPmf[slot];
        if (pmf <= 1e-12f || pIdx >= scene.punctualLightCount || scene.punctualLights == nullptr) {
            return;
        }
        if (!IsPunctualLightVisible(scene.passRes, pIdx, kSppmPhotonVis)) return;
        const GpuPunctualLight pl = scene.punctualLights[pIdx];
        dir = Normalize(pl.direction);
        Frame f = Frame::FromZ(dir);
        Vec2f diskP = SampleConcentricDisk(uPos) * worldRadius;
        orig = worldCenter - dir * worldRadius + f.x * diskP.x + f.y * diskP.y;
        baseColor = pl.colorIntensity;
        spdId = pl.spdId;
        fluxGeomScale = (kPi * worldRadius * worldRadius) / pmf;
    } else if (hasSun && uCat < (pBvh + pDir + pSun)) {
        if (!IsInfiniteLightVisible(scene.passRes, 0u, kSppmPhotonVis)) return;
        float sunPdf = 0.0f;
        const GpuSunDisk disk = *scene.sunDisk;
        Vec3f wiToSun = SampleSunDisk(disk, uDir, &sunPdf);
        float totalPdf = pSun * sunPdf;
        if (totalPdf <= 1e-10f) return;
        dir = -wiToSun;
        Frame f = Frame::FromZ(dir);
        Vec2f diskP = SampleConcentricDisk(uPos) * worldRadius;
        orig = worldCenter - dir * worldRadius + f.x * diskP.x + f.y * diskP.y;
        baseColor = EvalSunDiskRadiance(disk, wiToSun);
        fluxGeomScale = (kPi * worldRadius * worldRadius) / totalPdf;
    } else if (hasEnv) {
        float uE = Clamp((uCat - (pBvh + pDir + pSun)) / fmaxf(pEnv, 1e-6f), 0.0f, 0.999999f);
        Vec3f wiToEnv(0.0f);
        Vec3f envRad(0.0f);
        float envPdf = 0.0f;
        if (!SampleInfiniteLightsList(scene.infiniteLights, scene.infiniteLightCount, uE, uDir,
                                      &wiToEnv, &envRad, &envPdf)) {
            return;
        }
        if (scene.passRes != nullptr && (scene.passRes->passFlags & kPassFlagHasLightVis) != 0u) {
            Vec3f visRad(0.0f);
            for (uint32_t k = 0u; k < scene.infiniteLightCount; ++k) {
                if (IsInfiniteLightVisible(scene.passRes, k, kSppmPhotonVis)) {
                    visRad += EvalSingleInfiniteLight(scene.infiniteLights[k], wiToEnv);
                }
            }
            envRad = visRad;
            if (MaxComponent(envRad) <= 0.0f) return;
        }
        float totalPdf = pEnv * envPdf;
        if (totalPdf <= 1e-10f) return;
        dir = -wiToEnv;
        Frame f = Frame::FromZ(dir);
        Vec2f diskP = SampleConcentricDisk(uPos) * worldRadius;
        orig = worldCenter - dir * worldRadius + f.x * diskP.x + f.y * diskP.y;
        baseColor = envRad;
        fluxGeomScale = (kPi * worldRadius * worldRadius) / totalPdf;
    } else {
        return;
    }

    if (fluxGeomScale <= 0.0f || !isfinite(fluxGeomScale)) return;

    Vec3f flux(0.0f);
    if (enableSpectral) {
        float leLam = EvalRgbOrSpdSingleDev(scene, baseColor, spdId, heroLambda);
        float texLam = (texScale.x == 1.0f && texScale.y == 1.0f && texScale.z == 1.0f)
                           ? 1.0f
                           : EvalRgbOrSpdSingleDev(scene, texScale, -1, heroLambda);
        float fluxScalar = leLam * texLam * fluxGeomScale * invLambdaPdfSpan;
        if (!isfinite(fluxScalar) || fluxScalar <= 0.0f) return;
        flux = Vec3f(fluxScalar, 0.0f, 0.0f);
    } else {
        flux = baseColor * texScale * fluxGeomScale;
        if (!IsFinite(flux) || MaxComponent(flux) <= 0.0f) return;
    }

    PushSppmPhotonDev(photonsOut, orig, dir, flux, rayTime, heroLambda);
}

} // namespace

__global__ __launch_bounds__(256, 4) void InitSppmPixelStateKernel(SppmPixelStateBuffer::View state,
                                                                   uint32_t pixelCount,
                                                                   float initRadius) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= pixelCount || pix >= state.capacity) return;
    state.radius[pix] = initRadius;
    state.N[pix] = 0.0f;
    state.tauR[pix] = 0.0f;
    state.tauG[pix] = 0.0f;
    state.tauB[pix] = 0.0f;
    state.phiR[pix] = 0.0f;
    state.phiG[pix] = 0.0f;
    state.phiB[pix] = 0.0f;
    state.M[pix] = 0u;
    state.directR[pix] = 0.0f;
    state.directG[pix] = 0.0f;
    state.directB[pix] = 0.0f;
}

__global__
__launch_bounds__(128, 6) void PrepareSppmIterationKernel(SppmVisiblePointBuffer::View vp,
                                                          SppmPixelStateBuffer::View state,
                                                          RenderTile tile, uint32_t frameWidth) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;
    uint32_t pix = (tile.y + ly) * frameWidth + (tile.x + lx);
    if (pix >= vp.capacity || pix >= state.capacity) return;
    vp.valid[pix] = 0u;
    state.phiR[pix] = 0.0f;
    state.phiG[pix] = 0.0f;
    state.phiB[pix] = 0.0f;
    state.M[pix] = 0u;
}

__global__ __launch_bounds__(128, 2) void EvalSppmEyePassKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t iterIdx,
    int maxDepth, float glossyThreshold, RayQueue::View nextRays, ShadowRayQueue::View shadowQ,
    FilmBuffer::View eyeFilm, SppmVisiblePointBuffer::View vp) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t pix = q.pixelIdx[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctNormal(q.ngOct[i]);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        uint32_t matIdFlags = q.matIdFlags[i];
        uint32_t matId = matIdFlags & kMatIdMask;
        bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
        uint32_t dpduOct = hasTangent ? q.dpduOct[i] : 0u;

        Vec2f uv(q.uvX[i], q.uvY[i]);
        GpuMaterial mat = scene.materials[matId];
        auto mType = static_cast<MaterialType>(mat.type);
        if ((matIdFlags & kMatFlagPrimaryAov) != 0u) {
            if ((mat.flags & kMatFlagHoldout) != 0u) continue;
            if ((matIdFlags & kMatFlagDeferredAlpha) != 0u && mType != MaterialType::kInterface &&
                (mat.flags & kMatFlagShadowCatcher) == 0u) {
                AddFilmPrimaryAlpha(eyeFilm, pix, 1.0f);
            }
        }
        const GpuMaterialExt* extTex = LookupMaterialExtPtr(scene.materialExt, mat.flags, matId);
        bool isTranslucent = (mType == MaterialType::kTranslucent);

        if (scene.textureCount > 0u) {
            float4 uvGrad = LoadMaterialUvGrad(q, i);
            float toksvigVar = 0.0f;
            if (mat.normalTexId >= 0 || mat.bumpTexId >= 0 ||
                (extTex != nullptr && extTex->coatNormalTexId >= 0)) {
                toksvigVar = ApplySurfaceNormalAndBump(scene, mat, extTex, matIdFlags, uv, uvGrad,
                                                       ng, dpduOct, &ns);
            }
            if (mat.albedoTexId >= 0 &&
                static_cast<uint32_t>(mat.albedoTexId) < scene.textureCount) {
                float4 texel = SampleTexGradDev(scene, mat.albedoTexId, uv.x, uv.y, uvGrad);
                Vec3f texCol(texel.x, texel.y, texel.z);
                mat.albedo *= texCol;
                if (isTranslucent) mat.k *= texCol;
            }
            ApplyRoughMetalTexture(scene, uv, uvGrad, &mat,
                                   static_cast<MaterialCategory>(mat.category) ==
                                       MaterialCategory::kMatte);
            if (mat.specularTexId >= 0 &&
                static_cast<uint32_t>(mat.specularTexId) < scene.textureCount) {
                float4 texel = SampleTexGradDev(scene, mat.specularTexId, uv.x, uv.y, uvGrad);
                Vec3f specCol(texel.x, texel.y, texel.z);
                mat.specular *= specCol;
                if (mType == MaterialType::kMirror) mat.albedo *= specCol;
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
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        MediumStackRef medRef{q.medStackIds, q.medStackMeta, q.capacity, i};
        uint32_t depthState =
            (q.rayDepthState != nullptr) ? q.rayDepthState[i] : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);
        uint32_t passThrough = UnpackPassThroughCount(depthState);

        Vec3f procEmit(-1.0f, -1.0f, -1.0f);
        if (q.procResolved != nullptr && (mat.flags & kMatFlagProcedural) != 0u) {
            const GpuResolvedProcMat rp = q.procResolved[i];
            ApplyResolvedProcMatDev(rp, &mat, &procEmit);
            if (mType == MaterialType::kMirror && (rp.channelMask & (1u << 0u)) != 0u) {
                mat.specular = (rp.albedoReplace != 0u) ? rp.albedo : (mat.specular * rp.albedo);
            }
        }
        ApplyVertexColorModulation(q, i, &mat, isTranslucent);

        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];

        if (mType == MaterialType::kInterface) {
            MediumStack curSt = LoadMediumStack(q.medStackIds, q.medStackMeta, q.capacity, i);
            bool entering = (Dot(ng, wo) > 0.0f);
            MediumStack nextSt =
                TransitionDielectricMediumStack(curSt, matId, entering, scene.materials,
                                                scene.materialExt, 0xFFFFFFFFu, scene.media);
            PushPassThroughInterfaceRay(nextRays, q, i, p, errDist, ng, ns, wo, beta, betaW,
                                        heroLambda, pix, matIdFlags, depthState, passThrough,
                                        surfDepth, maxDepth, nextSt);
            continue;
        }

        if ((mat.flags & kMatFlagUnlit) != 0u) {
            if ((matIdFlags & kMatFlagPrimaryAov) != 0u) {
                AccumulatePrimaryMaterialAov(eyeFilm, pix, mat.albedo, ns, wo, mat.roughness,
                                             mat.metallic);
            }
            EmitEvaluatedColorRadiance(scene, mat.albedo, beta, betaW, heroLambda, surfDepth, pix,
                                       eyeFilm);
            continue;
        }

        if ((matIdFlags & kMatFlagFromAreaLight) == 0u) {
            if (procEmit.x >= 0.0f || (extTex != nullptr && extTex->emissionScale > 0.0f &&
                                       Luminance(extTex->emissionColor) > 0.0f)) {
                EmitProceduralOrMaterialRadiance(scene, mat, extTex, procEmit, uv,
                                                 LoadMaterialUvGrad(q, i), beta, betaW, heroLambda,
                                                 surfDepth, pix, eyeFilm);
            }
        }

        if ((matIdFlags & kMatFlagPrimaryAov) != 0u) {
            Vec3f alb =
                (mType == MaterialType::kMirror && mat.albedoTexId < 0) ? mat.specular : mat.albedo;
            AccumulatePrimaryMaterialAov(eyeFilm, pix, alb, ns, wo, mat.roughness, mat.metallic);
        }

        bool isTransDielectric = (mType == MaterialType::kGlass) ||
                                 (mType == MaterialType::kPrincipled && extTex != nullptr &&
                                  extTex->transmissionWeight > 0.0f);
        bool enteringGlass = true;
        bool isDispersive = false;
        float etaIOver = -1.0f;
        float etaTOver = -1.0f;
        uint32_t topMedMatId = LoadTopDielectricMatIdRef(medRef, scene.materials);
        uint64_t packedMedIds = PackSpectralMediumIds(topMedMatId);

        if (isTransDielectric) {
            if (!ResolveShadingDielectricInterface(
                    scene, q, i, nextRays, mat, matId, matIdFlags, pix, p, errDist, ng, &ns, wo,
                    beta, betaW, heroLambda, depthState, passThrough, surfDepth, maxDepth,
                    topMedMatId, &enteringGlass, &isDispersive, &etaIOver, &etaTOver,
                    &packedMedIds)) {
                continue;
            }
        } else {
            if ((mat.flags & kMatFlagSingleSided) != 0u && !isTranslucent && Dot(ng, wo) < 0.0f) {
                continue;
            }
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        }

        Frame frame = Frame::FromZ(ns);
        if (hasTangent && fabsf(mat.roughness - mat.roughnessV) > 1e-4f) {
            frame = Frame::FromZAndTangent(ns, DecodeOctUnit(dpduOct));
        }
        Vec3f woLocal = frame.ToLocal(wo);

        uint32_t basePair = 4u + depth * 8u;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey =
            ComputeSampleKey(pix, eyeFilm.activeWidth, iterIdx, eyeFilm.samplerCfg);

        if (IsSppmSpecularSurface(mat, extTex, glossyThreshold)) {
            if (static_cast<int>(surfDepth) + 1 >= maxDepth) continue;
            Vec2f uBsdf = SampleQmc2D(sampleKey, basePair + 2u, seed, eyeFilm.samplerCfg);
            float uChoice = SampleQmc1D(sampleKey, basePair * 2u + 6u, seed, eyeFilm.samplerCfg);
            BSDFSample bs = SampleSppmMaterialBsdfDev(scene, mat, matId, woLocal, uBsdf, uChoice,
                                                      etaIOver, etaTOver);
            if (!bs.valid || bs.pdf <= 1e-6f) continue;

            Vec3f wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
            if (bs.isTransmission) {
                if (isTransDielectric && (mat.flags & kMatFlagThinWalled) == 0u &&
                    Dot(wiWorld, ng) * Dot(wo, ng) >= 0.0f) {
                    continue;
                }
            } else if (Dot(wiWorld, ng) <= 0.0f && !isTransDielectric) {
                continue;
            }

            float cosNs = fabsf(Dot(wiWorld, ns));
            float4 nextBeta4 = MakeBeta4(beta, betaW);
            float outHeroLambda = heroLambda;
            if (heroLambda != 0.0f) {
                if (isTransDielectric && isDispersive && bs.isTransmission) {
                    if (outHeroLambda > 0.0f) {
                        outHeroLambda = -outHeroLambda;
                        nextBeta4 = TerminateSecondary4(nextBeta4);
                    }
                }
                Vec3f weightRgb = bs.f * (cosNs / bs.pdf);
                float4 w4 = EvalRgbOrSpd4(scene, weightRgb, -1, outHeroLambda);
                nextBeta4 = Mul4(nextBeta4, w4);
                if (!IsFinite4(nextBeta4) || MaxComponent4(nextBeta4) <= 1e-6f) continue;
            } else {
                Vec3f nextBeta = beta * bs.f * (cosNs / bs.pdf);
                if (!IsFinite(nextBeta) || MaxComponent(nextBeta) <= 1e-6f) continue;
                nextBeta4 = make_float4(nextBeta.x, nextBeta.y, nextBeta.z, 0.0f);
            }

            Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
            uint32_t nextFlags = kPixelFlagSpecular;
            uint32_t nextDepthState =
                WithRayVisMask(IncrementSurfaceDepth(depthState),
                               bs.isTransmission ? kVisTransmission : kVisGlossy);
            float coneW = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
            float coneS = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
            float diffEta = 1.0f;
            uint32_t diffFlags = 0u;
            uint32_t dstIdx = PushDielectricBounceRay(
                scene, q, i, nextRays, medRef, Ray(nextOrig, wiWorld, kInfinity),
                BetaVec3(nextBeta4), nextBeta4.w, ns, bs.pdf, pix, nextFlags, nextDepthState, coneW,
                coneS, rayTime, outHeroLambda, isTransDielectric, bs.isTransmission, bs.isDelta,
                matId, mat.flags, mat.eta, enteringGlass, etaIOver, etaTOver, &diffEta, &diffFlags);
            if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
                StoreBounceRayDiffDev(nextRays.rayDiff, dstIdx, q.rayDiff, i, p, q.ngOct[i],
                                      q.woOct[i], wiWorld, diffEta, diffFlags, coneW, coneS);
            }
            continue;
        }

        if (SceneHasAnyLight(scene)) {
            Vec2f uLightPos = SampleQmc2D(sampleKey, basePair, seed, eyeFilm.samplerCfg);
            float uLightPick = SampleQmc1D(sampleKey, basePair * 2u + 2u, seed, eyeFilm.samplerCfg);
            Normal3f nRef = isTransDielectric ? FaceForward(ns, wo) : ns;
            bool twoSidedCull = !isTransDielectric && !isTranslucent;
            uint32_t neeObjId = (q.objectId != nullptr) ? q.objectId[i] : kNoLightLinkObjId;
            UnifiedNeeSample nee = SampleUnifiedLightNEE(scene, p, errDist, ng, nRef, twoSidedCull,
                                                         uLightPick, uLightPos, heroLambda != 0.0f,
                                                         rayTime, heroLambda, kVisAll, neeObjId);
            if (nee.valid && nee.pdf > 1e-10f) {
                Vec3f wiLocal = frame.ToLocal(nee.wi);
                float cosSurf = fabsf(Dot(ns, nee.wi));
                if (cosSurf > 0.0f) {
                    float stTerm = (!isTransDielectric && !isTranslucent && Dot(ns, nee.wi) > 0.0f)
                                       ? ShadowTerminatorTerm(ng, ns, nee.wi)
                                       : 1.0f;
                    Vec3f fRgb = EvalSppmMaterialBsdfDev(scene, mat, matId, woLocal, wiLocal,
                                                         etaIOver, etaTOver, nullptr);
                    if (MaxComponent(fRgb) > 0.0f) {
                        if (heroLambda != 0.0f) {
                            float4 f4 = EvalRgbOrSpd4(scene, fRgb, -1, heroLambda);
                            float4 rad4 =
                                ResolveNeeRadiance4(scene, nee.radiance, nee.radianceW, nee.spdId,
                                                    nee.hasTexScale, heroLambda);
                            float4 ld4 = Scale4(Mul4(Mul4(MakeBeta4(beta, betaW), f4), rad4),
                                                cosSurf * stTerm / nee.pdf);
                            if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
                                PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax),
                                              BetaVec3(ld4), pix | kShadowFlagDirect, rayTime,
                                              heroLambda, ld4.w, medRef, 0u, scene.passRes,
                                              scene.infiniteLightCount, nee.packedShadowLight);
                            }
                        } else {
                            Vec3f ld = beta * fRgb * nee.radiance * (cosSurf * stTerm / nee.pdf);
                            if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                                PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), ld,
                                              pix | kShadowFlagDirect, rayTime, 0.0f, 0.0f, medRef,
                                              0u, scene.passRes, scene.infiniteLightCount,
                                              nee.packedShadowLight);
                            }
                        }
                    }
                }
            }
        }

        if (pix < vp.capacity) {
            Vec3f vpBeta = beta;
            if (heroLambda != 0.0f) {
                float4 b4 = MakeBeta4(beta, betaW);
                if (heroLambda > 0.0f && fabsf(b4.x - b4.y) < 1e-4f && fabsf(b4.x - b4.z) < 1e-4f &&
                    fabsf(b4.x - b4.w) < 1e-4f) {
                    vpBeta = Vec3f(b4.x);
                } else {
                    vpBeta = Max(Vec3f(0.0f), SpectralToLinearRGB4(b4, heroLambda));
                }
            }
            if (IsFinite(vpBeta) && MaxComponent(vpBeta) > 0.0f) {
                vp.px[pix] = p.x;
                vp.py[pix] = p.y;
                vp.pz[pix] = p.z;
                vp.woOct[pix] = EncodeOctUnit(wo);
                vp.ngOct[pix] = EncodeOctUnit(ng);
                vp.nsOct[pix] = EncodeOctUnit(ns);
                vp.dpduOct[pix] = dpduOct;
                vp.uvX[pix] = uv.x;
                vp.uvY[pix] = uv.y;
                vp.matIdFlags[pix] = (matId & kMatIdMask) | (hasTangent ? kMatFlagHasTangent : 0u);
                vp.vcolPacked[pix] = (q.vcolPacked != nullptr) ? q.vcolPacked[i] : 0xFFFFFFFFu;
                vp.betaR[pix] = vpBeta.x;
                vp.betaG[pix] = vpBeta.y;
                vp.betaB[pix] = vpBeta.z;
                vp.albedoR[pix] = mat.albedo.x;
                vp.albedoG[pix] = mat.albedo.y;
                vp.albedoB[pix] = mat.albedo.z;
                vp.specR[pix] = mat.specular.x;
                vp.specG[pix] = mat.specular.y;
                vp.specB[pix] = mat.specular.z;
                vp.roughU[pix] = mat.roughness;
                vp.roughV[pix] = mat.roughnessV;
                vp.metallic[pix] = mat.metallic;
                vp.eta[pix] = mat.eta;
                vp.valid[pix] = 1u;
            }
        }
    }
}

__global__ __launch_bounds__(256, 4) void ClearSppmHashGridKernel(SppmHashGridBuffer::View grid) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kSppmHashSize) {
        grid.head[i] = 0xFFFFFFFFu;
    }
    if (i == 0u) {
        *grid.nodeCount = 0u;
        uint32_t posInf = SppmFloatToOrderedUint(1e30f);
        uint32_t negInf = SppmFloatToOrderedUint(-1e30f);
        uint32_t zeroOrd = SppmFloatToOrderedUint(0.0f);
        grid.boundsAtomic[0] = posInf;
        grid.boundsAtomic[1] = posInf;
        grid.boundsAtomic[2] = posInf;
        grid.boundsAtomic[3] = negInf;
        grid.boundsAtomic[4] = negInf;
        grid.boundsAtomic[5] = negInf;
        grid.boundsAtomic[6] = zeroOrd;
    }
}

__global__ __launch_bounds__(128, 6) void ComputeSppmGridBoundsKernel(
    SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state,
    SppmHashGridBuffer::View grid, RenderTile tile, uint32_t frameWidth) {
    __shared__ float sMinX[128];
    __shared__ float sMinY[128];
    __shared__ float sMinZ[128];
    __shared__ float sMaxX[128];
    __shared__ float sMaxY[128];
    __shared__ float sMaxZ[128];
    __shared__ float sMaxR[128];

    uint32_t tid = threadIdx.x;
    uint32_t idx = blockIdx.x * blockDim.x + tid;
    uint32_t tilePixels = tile.w * tile.h;

    float minX = 1e30f;
    float minY = 1e30f;
    float minZ = 1e30f;
    float maxX = -1e30f;
    float maxY = -1e30f;
    float maxZ = -1e30f;
    float maxR = 0.0f;

    if (idx < tilePixels) {
        uint32_t lx = idx % tile.w;
        uint32_t ly = idx / tile.w;
        uint32_t pix = (tile.y + ly) * frameWidth + (tile.x + lx);
        if (pix < vp.capacity && pix < state.capacity && vp.valid[pix] != 0u) {
            float r = fmaxf(1e-5f, state.radius[pix]);
            float px = vp.px[pix];
            float py = vp.py[pix];
            float pz = vp.pz[pix];
            minX = px - r;
            minY = py - r;
            minZ = pz - r;
            maxX = px + r;
            maxY = py + r;
            maxZ = pz + r;
            maxR = r;
        }
    }

    sMinX[tid] = minX;
    sMinY[tid] = minY;
    sMinZ[tid] = minZ;
    sMaxX[tid] = maxX;
    sMaxY[tid] = maxY;
    sMaxZ[tid] = maxZ;
    sMaxR[tid] = maxR;
    __syncthreads();

    for (uint32_t off = 64u; off > 0u; off >>= 1u) {
        if (tid < off) {
            sMinX[tid] = fminf(sMinX[tid], sMinX[tid + off]);
            sMinY[tid] = fminf(sMinY[tid], sMinY[tid + off]);
            sMinZ[tid] = fminf(sMinZ[tid], sMinZ[tid + off]);
            sMaxX[tid] = fmaxf(sMaxX[tid], sMaxX[tid + off]);
            sMaxY[tid] = fmaxf(sMaxY[tid], sMaxY[tid + off]);
            sMaxZ[tid] = fmaxf(sMaxZ[tid], sMaxZ[tid + off]);
            sMaxR[tid] = fmaxf(sMaxR[tid], sMaxR[tid + off]);
        }
        __syncthreads();
    }

    if (tid == 0u && sMaxR[0] > 0.0f) {
        atomicMin(&grid.boundsAtomic[0], SppmFloatToOrderedUint(sMinX[0]));
        atomicMin(&grid.boundsAtomic[1], SppmFloatToOrderedUint(sMinY[0]));
        atomicMin(&grid.boundsAtomic[2], SppmFloatToOrderedUint(sMinZ[0]));
        atomicMax(&grid.boundsAtomic[3], SppmFloatToOrderedUint(sMaxX[0]));
        atomicMax(&grid.boundsAtomic[4], SppmFloatToOrderedUint(sMaxY[0]));
        atomicMax(&grid.boundsAtomic[5], SppmFloatToOrderedUint(sMaxZ[0]));
        atomicMax(&grid.boundsAtomic[6], SppmFloatToOrderedUint(sMaxR[0]));
    }
}

__global__ __launch_bounds__(1, 1) void FinalizeSppmGridParamsKernel(SppmHashGridBuffer::View grid,
                                                                     float minCellSize) {
    float maxR = SppmOrderedUintToFloat(grid.boundsAtomic[6]);
    if (maxR <= 0.0f) {
        grid.gridParams[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        grid.gridParams[1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    float minX = SppmOrderedUintToFloat(grid.boundsAtomic[0]);
    float minY = SppmOrderedUintToFloat(grid.boundsAtomic[1]);
    float minZ = SppmOrderedUintToFloat(grid.boundsAtomic[2]);
    float maxX = SppmOrderedUintToFloat(grid.boundsAtomic[3]);
    float maxY = SppmOrderedUintToFloat(grid.boundsAtomic[4]);
    float maxZ = SppmOrderedUintToFloat(grid.boundsAtomic[5]);
    float cellSize = SppmComputeCellSize(maxR, minCellSize);
    float pad = cellSize * 0.01f;
    grid.gridParams[0] = make_float4(minX - pad, minY - pad, minZ - pad, maxR);
    grid.gridParams[1] = make_float4(maxX + pad, maxY + pad, maxZ + pad, 1.0f / cellSize);
}

__global__ __launch_bounds__(128, 6) void InsertSppmVisiblePointsKernel(
    SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state,
    SppmHashGridBuffer::View grid, RenderTile tile, uint32_t frameWidth) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tilePixels = tile.w * tile.h;
    if (idx >= tilePixels) return;

    uint32_t lx = idx % tile.w;
    uint32_t ly = idx / tile.w;
    uint32_t pix = (tile.y + ly) * frameWidth + (tile.x + lx);
    if (pix >= vp.capacity || pix >= state.capacity || vp.valid[pix] == 0u) return;

    float4 gp0 = grid.gridParams[0];
    float4 gp1 = grid.gridParams[1];
    float invCellSize = gp1.w;
    if (invCellSize <= 0.0f) return;

    Point3f p(vp.px[pix], vp.py[pix], vp.pz[pix]);
    float r = fmaxf(1e-5f, state.radius[pix]);
    SppmCellRange cr =
        SppmComputeVisiblePointCellRange(p, r, Point3f(gp0.x, gp0.y, gp0.z), invCellSize);

    for (int32_t iz = cr.minZ; iz <= cr.maxZ; ++iz) {
        for (int32_t iy = cr.minY; iy <= cr.maxY; ++iy) {
            for (int32_t ix = cr.minX; ix <= cr.maxX; ++ix) {
                uint32_t nodeIdx = atomicAdd(grid.nodeCount, 1u);
                if (nodeIdx >= grid.nodeCapacity) return;
                uint32_t bucket = SppmHashCell(ix, iy, iz);
                uint32_t prevHead = atomicExch(&grid.head[bucket], nodeIdx);
                grid.nodeNext[nodeIdx] = prevHead;
                grid.nodePixel[nodeIdx] = pix;
            }
        }
    }
}

__global__ __launch_bounds__(128, 3) void EmitSppmPhotonsKernel(
    DeviceSceneView scene, uint32_t photonsPerIter, uint32_t iterIdx, Point3f worldCenter,
    float worldRadius, float shutterOpen, float shutterClose, bool enableSpectral,
    SppmPhotonQueue::View photonsOut) {
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < photonsPerIter;
         idx += stride) {
        EmitSppmLightPhotonDev(scene, idx, iterIdx, worldCenter, worldRadius, shutterOpen,
                               shutterClose, enableSpectral, photonsOut);
    }
}

template <bool kTwoLevel>
__device__ __forceinline__ void
TraceSppmPhotonsCWBVHImpl(DeviceSceneView scene, SppmPhotonQueue::View photons, uint32_t bounce,
                          uint32_t iterIdx, SppmPhotonHit* hitsOut, unsigned long long* totalRays,
                          uint32_t* rayCursor, uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
                          uint32_t* gOverflowCount, uint32_t* sStackBase, uint16_t* sStackMask,
                          uint16_t* sStackTMin) {
    uint32_t rawCount = *photons.count;
    uint32_t rayCount = (rawCount < photons.capacity) ? rawCount : photons.capacity;
    if (blockIdx.x == 0u && threadIdx.x == 0u && rayCount > 0u) {
        atomicAdd(totalRays, static_cast<unsigned long long>(rayCount));
    }
    if (rayCount == 0u) return;

    uint32_t globalTid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t laneId = 0u;
    asm("mov.u32 %0, %%laneid;" : "=r"(laneId));

    while (true) {
        uint32_t warpBase = 0u;
        if (laneId == 0u) {
            warpBase = atomicAdd(rayCursor, 32u);
        }
        warpBase = __shfl_sync(0xFFFFFFFFu, warpBase, 0);
        if (warpBase >= rayCount) break;

        uint32_t i = warpBase + laneId;
        if (i < rayCount) {
            Ray ray(Point3f(photons.ox[i], photons.oy[i], photons.oz[i]),
                    Vec3f(photons.dx[i], photons.dy[i], photons.dz[i]), kInfinity);
            float rayTime = (photons.rayTime != nullptr) ? photons.rayTime[i] : 0.0f;
            uint32_t alphaHash = HashCombine(i, HashCombine(iterIdx, bounce * 0x9E3779B9u + 7u));
            AlphaTestData alphaTest{scene.triShading, scene.materials,
                                    scene.textures,   scene.textureCount,
                                    scene.instExtRes, scene.texExtRes,
                                    scene.procRes,    kTwoLevel ? nullptr : scene.passRes};

            RayHit hit{};
            if constexpr (kTwoLevel) {
                hit = IntersectTLASShared<false, false>(
                    scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, ray,
                    sStackBase, sStackMask, kSppmBlockSize, gOverflowBase, gOverflowMaskTMin,
                    globalTid, stride, alphaTest, alphaHash, sStackTMin, scene.triMotion,
                    scene.motionRes, rayTime, gOverflowCount, 0u, static_cast<uint32_t>(kVisAll));
            } else {
                hit = IntersectCWBVHShared<false, false>(
                    scene.bvhNodes, scene.triGeom, ray, sStackBase, sStackMask, kSppmBlockSize,
                    gOverflowBase, gOverflowMaskTMin, globalTid, stride, alphaTest, alphaHash,
                    sStackTMin, scene.triMotion, rayTime, gOverflowCount, 0u, scene.motionRes,
                    static_cast<uint32_t>(kVisAll));
            }

            SppmPhotonHit out{};
            out.hitT = hit.hit ? hit.t : kInfinity;
            out.triIdx = hit.hit ? hit.triIdx : 0xFFFFFFFFu;
            out.instIdx = hit.hit ? hit.instIdx : 0xFFFFFFFFu;
            out.b1 = hit.u;
            out.b2 = hit.v;

            if (scene.extraPrimRes != nullptr) {
                ExtraPrimHit eh{};
                if (IntersectExtraPrimitivesBVH(Ray(ray.o, ray.d, out.hitT), rayTime,
                                                scene.extraPrimRes, &eh, kVisAll)) {
                    uint32_t kind = UnpackExtraPrimKind(eh.primRef);
                    out.hitT = eh.t;
                    out.triIdx = UnpackExtraPrimIdx(eh.primRef);
                    out.instIdx = (kind == kExtraKindSphere)
                                      ? kHitInstSphere
                                      : ((kind == kExtraKindAnalytic) ? kHitInstAnalytic
                                                                      : kHitInstCurveCustom);
                    out.b1 = eh.uv.x;
                    out.b2 = eh.uv.y;
                }
            }
            hitsOut[i] = out;
        }
    }
}

__global__ __launch_bounds__(128, 3) void TraceSppmPhotonsCWBVHKernel(
    DeviceSceneView scene, SppmPhotonQueue::View photons, uint32_t bounce, uint32_t iterIdx,
    SppmPhotonHit* hitsOut, unsigned long long* totalRays, uint32_t* rayCursor,
    uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kSppmBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kSppmBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kSppmBlockSize];
    TraceSppmPhotonsCWBVHImpl<false>(scene, photons, bounce, iterIdx, hitsOut, totalRays, rayCursor,
                                     gOverflowBase, gOverflowMaskTMin, gOverflowCount, sStackBase,
                                     sStackMask, sStackTMin);
}

__global__ __launch_bounds__(128, 3) void TraceSppmPhotonsCWBVHTLASKernel(
    DeviceSceneView scene, SppmPhotonQueue::View photons, uint32_t bounce, uint32_t iterIdx,
    SppmPhotonHit* hitsOut, unsigned long long* totalRays, uint32_t* rayCursor,
    uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kSppmBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kSppmBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kSppmBlockSize];
    TraceSppmPhotonsCWBVHImpl<true>(scene, photons, bounce, iterIdx, hitsOut, totalRays, rayCursor,
                                    gOverflowBase, gOverflowMaskTMin, gOverflowCount, sStackBase,
                                    sStackMask, sStackTMin);
}

template <bool kTwoLevel>
__device__ __forceinline__ void
ShadeSppmPhotonsAndSplatImpl(DeviceSceneView scene, SppmPhotonQueue::View photonsIn,
                             const SppmPhotonHit* hits, SppmVisiblePointBuffer::View vp,
                             SppmPixelStateBuffer::View state, SppmHashGridBuffer::View gridBuf,
                             uint32_t bounce, uint32_t iterIdx, int maxDepth, int rrStartDepth,
                             float glossyThreshold, float indirectClamp, bool enableSpectral,
                             SppmPhotonQueue::View photonsOut) {
    uint32_t rawCount = *photonsIn.count;
    uint32_t count = (rawCount < photonsIn.capacity) ? rawCount : photonsIn.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        const SppmPhotonHit hit = hits[i];
        if (hit.triIdx == 0xFFFFFFFFu) continue;

        Point3f rayO(photonsIn.ox[i], photonsIn.oy[i], photonsIn.oz[i]);
        Vec3f rayD(photonsIn.dx[i], photonsIn.dy[i], photonsIn.dz[i]);
        float rayTime = (photonsIn.rayTime != nullptr) ? photonsIn.rayTime[i] : 0.0f;
        float heroLambda =
            (enableSpectral && photonsIn.heroLambda != nullptr) ? photonsIn.heroLambda[i] : 0.0f;
        Vec3f flux(photonsIn.fluxR[i], photonsIn.fluxG[i], photonsIn.fluxB[i]);
        if (!IsFinite(flux) || MaxComponent(flux) <= 0.0f) continue;

        SppmResolvedHit rh = ResolveSppmPhotonHitDev<kTwoLevel>(scene, rayO, rayD, rayTime, hit);
        if (!rh.valid || scene.materials == nullptr) continue;

        uint32_t rng = HashCombine(
            i + 1u, HashCombine(iterIdx * 0x9E3779B9u + 17u, bounce * 0x85EBCA6Bu + 0xC2B2AE35u));
        if (rng == 0u) rng = 0x87654321u;

        GpuMaterial mat = scene.materials[rh.matId];
        auto mType = static_cast<MaterialType>(mat.type);
        for (int mixDepth = 0; mixDepth < 4 && mType == MaterialType::kMix; ++mixDepth) {
            if (scene.materialExt == nullptr) break;
            GpuMaterialExt mixExt = scene.materialExt[rh.matId];
            float wMix = Clamp(mixExt.mixAmount, 0.0f, 1.0f);
            if (mixExt.mixAmountTexId >= 0 &&
                static_cast<uint32_t>(mixExt.mixAmountTexId) < scene.textureCount) {
                wMix = Clamp(wMix * SampleTexDev(scene, mixExt.mixAmountTexId, rh.uv.x, rh.uv.y).x,
                             0.0f, 1.0f);
            }
            rh.matId = (SppmRand01(rng) < wMix) ? mixExt.mixMatId1 : mixExt.mixMatId0;
            mat = scene.materials[rh.matId];
            mType = static_cast<MaterialType>(mat.type);
        }
        const GpuMaterialExt* matExt = LookupMaterialExtPtr(scene.materialExt, mat.flags, rh.matId);

        Vec3f wo = -rayD;
        Normal3f ng = rh.ng;
        Normal3f ns = rh.ns;

        if (mType == MaterialType::kInterface) {
            if (static_cast<int>(bounce) + 1 < maxDepth) {
                Point3f nextO = OffsetRayOriginDist(rh.p, rh.errDist, ng, rayD);
                PushSppmPhotonDev(photonsOut, nextO, rayD, flux, rayTime, heroLambda);
            }
            continue;
        }

        if (scene.textureCount > 0u) {
            if (mat.normalTexId >= 0 || mat.bumpTexId >= 0) {
                uint32_t dpduOct = rh.hasTangent ? EncodeOctUnit(rh.dpdu) : 0u;
                uint32_t bumpFlags = rh.hasTangent ? kMatFlagHasTangent : 0u;
                ApplySurfaceNormalAndBump(scene, mat, matExt, bumpFlags, rh.uv,
                                          make_float4(0.0f, 0.0f, 0.0f, 0.0f), ng, dpduOct, &ns);
            }
            if (mat.albedoTexId >= 0 &&
                static_cast<uint32_t>(mat.albedoTexId) < scene.textureCount) {
                float4 tc = SampleTexDev(scene, mat.albedoTexId, rh.uv.x, rh.uv.y);
                mat.albedo *= Vec3f(tc.x, tc.y, tc.z);
            }
            if (mat.roughMetalTexId >= 0 &&
                static_cast<uint32_t>(mat.roughMetalTexId) < scene.textureCount) {
                float4 rm = SampleTexDev(scene, mat.roughMetalTexId, rh.uv.x, rh.uv.y);
                mat.roughness = Clamp(mat.roughness * rm.y, 0.0f, 1.0f);
                mat.roughnessV = mat.roughness;
                mat.metallic = Clamp(mat.metallic * rm.z, 0.0f, 1.0f);
            }
            if (mat.specularTexId >= 0 &&
                static_cast<uint32_t>(mat.specularTexId) < scene.textureCount) {
                float4 sc = SampleTexDev(scene, mat.specularTexId, rh.uv.x, rh.uv.y);
                mat.specular *= Vec3f(sc.x, sc.y, sc.z);
            }
        }

        bool isTransDielectric = (mType == MaterialType::kGlass) ||
                                 (mType == MaterialType::kPrincipled && matExt != nullptr &&
                                  matExt->transmissionWeight > 0.0f);
        bool entering = true;
        if (isTransDielectric) {
            if (Dot(ng, ns) < 0.0f) ns = -ns;
            entering = (Dot(ng, wo) > 0.0f);
        } else {
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        }

        if (bounce >= 1u && IsSppmNonDeltaReceiver(mat, matExt, glossyThreshold)) {
            Vec3f splatFlux = flux;
            if (indirectClamp > 0.0f && !enableSpectral) {
                splatFlux = ClampRadiance(splatFlux, indirectClamp * 100.0f);
            }
            SplatPhotonToGridDev(scene, vp, state, gridBuf, rh.p, ng, wo, splatFlux, heroLambda);
        }

        if (static_cast<int>(bounce) + 1 >= maxDepth) continue;
        if ((mat.flags & (kMatFlagUnlit | kMatFlagHoldout)) != 0u) continue;

        float etaI = -1.0f;
        float etaT = -1.0f;
        bool thinWalled = (mat.flags & kMatFlagThinWalled) != 0u;
        if (isTransDielectric) {
            float matEta =
                (enableSpectral && heroLambda > 0.0f)
                    ? EvalDielectricEtaAtLambda(mat, scene.spectralCurves, scene.spectralCurveCount,
                                                scene.spdSamples, scene.materialSpectral,
                                                scene.materialSpectralCount, rh.matId, heroLambda)
                    : mat.eta;
            etaI = thinWalled ? 1.0f : (entering ? 1.0f : matEta);
            etaT = thinWalled ? matEta : (entering ? matEta : 1.0f);
        }

        Frame frame = Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);

        Vec2f uBsdf(SppmRand01(rng), SppmRand01(rng));
        float uChoice = SppmRand01(rng);

        BSDFSample bs = SampleSppmMaterialBsdfDev(scene, mat, rh.matId, woLocal, uBsdf, uChoice,
                                                  etaI, etaT, TransportMode::kImportance);
        if (!bs.valid || bs.pdf <= 1e-6f) continue;

        Vec3f wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
        if (bs.isTransmission) {
            if (isTransDielectric && !thinWalled && Dot(wiWorld, ng) * Dot(wo, ng) >= 0.0f)
                continue;
        } else if (!isTransDielectric && Dot(wiWorld, ng) <= 0.0f) {
            continue;
        }

        float cosNs = fabsf(Dot(wiWorld, ns));
        float adjointCorr = 1.0f;
        if (!bs.isDelta) {
            float num = fabsf(Dot(wo, ns)) * fabsf(Dot(wiWorld, ng));
            float den = fmaxf(1e-6f, fabsf(Dot(wo, ng)) * cosNs);
            adjointCorr = Clamp(num / den, 0.25f, 4.0f);
        }

        Vec3f throughputRgb = bs.f * (cosNs * adjointCorr / bs.pdf);
        Vec3f nextFlux(0.0f);
        float surviveMetric = 0.0f;

        if (enableSpectral && heroLambda > 0.0f) {
            float tLam = EvalRgbOrSpdSingleDev(scene, throughputRgb, -1, heroLambda);
            float fNext = flux.x * tLam;
            if (!isfinite(fNext) || fNext <= 1e-12f) continue;
            surviveMetric = Clamp(tLam, 0.0f, 1.0f);
            nextFlux = Vec3f(fNext, 0.0f, 0.0f);
        } else {
            nextFlux = flux * throughputRgb;
            if (!IsFinite(nextFlux) || MaxComponent(nextFlux) <= 1e-12f) continue;
            surviveMetric = Clamp(MaxComponent(throughputRgb), 0.0f, 1.0f);
        }

        if (static_cast<int>(bounce) >= rrStartDepth) {
            float qSurvive = fminf(0.95f, fmaxf(0.05f, surviveMetric));
            if (SppmRand01(rng) >= qSurvive) continue;
            nextFlux = nextFlux * (1.0f / qSurvive);
        }

        Point3f nextO = OffsetRayOriginDist(rh.p, rh.errDist, ng, wiWorld);
        PushSppmPhotonDev(photonsOut, nextO, wiWorld, nextFlux, rayTime, heroLambda);
    }
}

__global__ __launch_bounds__(128, 2) void ShadeSppmPhotonsAndSplatKernel(
    DeviceSceneView scene, SppmPhotonQueue::View photonsIn, const SppmPhotonHit* hits,
    SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state,
    SppmHashGridBuffer::View gridBuf, uint32_t bounce, uint32_t iterIdx, int maxDepth,
    int rrStartDepth, float glossyThreshold, float indirectClamp, bool enableSpectral,
    SppmPhotonQueue::View photonsOut) {
    ShadeSppmPhotonsAndSplatImpl<false>(scene, photonsIn, hits, vp, state, gridBuf, bounce, iterIdx,
                                        maxDepth, rrStartDepth, glossyThreshold, indirectClamp,
                                        enableSpectral, photonsOut);
}

__global__ __launch_bounds__(128, 2) void ShadeSppmPhotonsAndSplatTLASKernel(
    DeviceSceneView scene, SppmPhotonQueue::View photonsIn, const SppmPhotonHit* hits,
    SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state,
    SppmHashGridBuffer::View gridBuf, uint32_t bounce, uint32_t iterIdx, int maxDepth,
    int rrStartDepth, float glossyThreshold, float indirectClamp, bool enableSpectral,
    SppmPhotonQueue::View photonsOut) {
    ShadeSppmPhotonsAndSplatImpl<true>(scene, photonsIn, hits, vp, state, gridBuf, bounce, iterIdx,
                                       maxDepth, rrStartDepth, glossyThreshold, indirectClamp,
                                       enableSpectral, photonsOut);
}

__global__ __launch_bounds__(128, 6) void UpdateSppmPixelsKernel(
    SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state, FilmBuffer::View film,
    RenderTile tile, uint32_t frameWidth, float alpha, uint64_t totalPhotonsEmitted) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;

    uint32_t pix = (tile.y + ly) * frameWidth + (tile.x + lx);
    if (pix >= vp.capacity || pix >= state.capacity) return;

    float r = state.radius[pix];
    float N = state.N[pix];
    Vec3f tau(state.tauR[pix], state.tauG[pix], state.tauB[pix]);

    if (vp.valid[pix] != 0u) {
        uint32_t M = state.M[pix];
        if (M > 0u) {
            Vec3f phi(state.phiR[pix], state.phiG[pix], state.phiB[pix]);
            float rNew = r;
            float nNew = N;
            Vec3f tauNew = tau;
            SppmProgressiveUpdate(r, N, tau, M, phi, alpha, &rNew, &nNew, &tauNew);
            state.radius[pix] = rNew;
            state.N[pix] = nNew;
            state.tauR[pix] = tauNew.x;
            state.tauG[pix] = tauNew.y;
            state.tauB[pix] = tauNew.z;
            r = rNew;
            tau = tauNew;
        }
    }

    Vec3f lIndirect = SppmEvalIndirectRadiance(tau, r, totalPhotonsEmitted);
    float wSum = (film.filterWeightSum != nullptr) ? film.filterWeightSum[pix] : 0.0f;
    uint32_t spp = (film.pixelSamples != nullptr) ? film.pixelSamples[pix] : 1u;
    float normW = (fabsf(wSum) > 1e-4f) ? wSum : static_cast<float>(spp);

    float dR = state.directR[pix];
    float dG = state.directG[pix];
    float dB = state.directB[pix];
    if (film.directR != nullptr) {
        film.directR[pix] = dR;
        film.directG[pix] = dG;
        film.directB[pix] = dB;
    }
    film.accumR[pix] = dR + lIndirect.x * normW;
    film.accumG[pix] = dG + lIndirect.y * normW;
    film.accumB[pix] = dB + lIndirect.z * normW;
}

void LaunchInitSppmPixelState(SppmPixelStateBuffer::View state, uint32_t pixelCount,
                              float initRadius, cudaStream_t stream) {
    if (pixelCount == 0u) return;
    uint32_t grid = (pixelCount + kSppmUpdateBlockSize - 1u) / kSppmUpdateBlockSize;
    InitSppmPixelStateKernel<<<grid, kSppmUpdateBlockSize, 0, stream>>>(state, pixelCount,
                                                                        initRadius);
    CUDA_CHECK_LAST();
}

void LaunchPrepareSppmIteration(SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state,
                                RenderTile tile, uint32_t frameWidth, cudaStream_t stream) {
    if (tile.w == 0u || tile.h == 0u) return;
    dim3 block(16u, 8u);
    dim3 grid((tile.w + block.x - 1u) / block.x, (tile.h + block.y - 1u) / block.y);
    PrepareSppmIterationKernel<<<grid, block, 0, stream>>>(vp, state, tile, frameWidth);
    CUDA_CHECK_LAST();
}

void LaunchEvalSppmEyePass(uint32_t grid, DeviceSceneView scene, MaterialEvalQueue::View q,
                           uint32_t depth, uint32_t iterIdx, int maxDepth, float glossyThreshold,
                           RayQueue::View nextRays, ShadowRayQueue::View shadowQ,
                           FilmBuffer::View eyeFilm, SppmVisiblePointBuffer::View vp,
                           cudaStream_t stream) {
    if (grid == 0u) return;
    EvalSppmEyePassKernel<<<grid, kSppmBlockSize, 0, stream>>>(
        scene, q, depth, iterIdx, maxDepth, glossyThreshold, nextRays, shadowQ, eyeFilm, vp);
    CUDA_CHECK_LAST();
}

void LaunchBuildSppmHashGrid(SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state,
                             SppmHashGridBuffer::View grid, RenderTile tile, uint32_t frameWidth,
                             float minCellSize, cudaStream_t stream) {
    uint32_t tilePixels = tile.w * tile.h;
    if (tilePixels == 0u) return;

    uint32_t clearGrid = (kSppmHashSize + kSppmUpdateBlockSize - 1u) / kSppmUpdateBlockSize;
    ClearSppmHashGridKernel<<<clearGrid, kSppmUpdateBlockSize, 0, stream>>>(grid);
    CUDA_CHECK_LAST();

    uint32_t vpGrid = (tilePixels + kSppmBlockSize - 1u) / kSppmBlockSize;
    ComputeSppmGridBoundsKernel<<<vpGrid, kSppmBlockSize, 0, stream>>>(vp, state, grid, tile,
                                                                       frameWidth);
    CUDA_CHECK_LAST();

    FinalizeSppmGridParamsKernel<<<1, 1, 0, stream>>>(grid, minCellSize);
    CUDA_CHECK_LAST();

    InsertSppmVisiblePointsKernel<<<vpGrid, kSppmBlockSize, 0, stream>>>(vp, state, grid, tile,
                                                                         frameWidth);
    CUDA_CHECK_LAST();
}

void LaunchEmitSppmPhotons(uint32_t grid, DeviceSceneView scene, uint32_t photonsPerIter,
                           uint32_t iterIdx, Point3f worldCenter, float worldRadius,
                           float shutterOpen, float shutterClose, bool enableSpectral,
                           SppmPhotonQueue::View photonsOut, cudaStream_t stream) {
    if (grid == 0u || photonsPerIter == 0u) return;
    EmitSppmPhotonsKernel<<<grid, kSppmBlockSize, 0, stream>>>(
        scene, photonsPerIter, iterIdx, worldCenter, worldRadius, shutterOpen, shutterClose,
        enableSpectral, photonsOut);
    CUDA_CHECK_LAST();
}

void LaunchTraceSppmPhotonsCWBVH(bool twoLevel, uint32_t grid, DeviceSceneView scene,
                                 SppmPhotonQueue::View photons, uint32_t bounce, uint32_t iterIdx,
                                 SppmPhotonHit* hitsOut, unsigned long long* totalRays,
                                 uint32_t* rayCursor, uint32_t* gOverflowBase,
                                 uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount,
                                 cudaStream_t stream) {
    if (grid == 0u) return;
    if (twoLevel) {
        TraceSppmPhotonsCWBVHTLASKernel<<<grid, kSppmBlockSize, 0, stream>>>(
            scene, photons, bounce, iterIdx, hitsOut, totalRays, rayCursor, gOverflowBase,
            gOverflowMaskTMin, gOverflowCount);
    } else {
        TraceSppmPhotonsCWBVHKernel<<<grid, kSppmBlockSize, 0, stream>>>(
            scene, photons, bounce, iterIdx, hitsOut, totalRays, rayCursor, gOverflowBase,
            gOverflowMaskTMin, gOverflowCount);
    }
    CUDA_CHECK_LAST();
}

void LaunchShadeSppmPhotonsAndSplat(bool twoLevel, uint32_t grid, DeviceSceneView scene,
                                    SppmPhotonQueue::View photonsIn, const SppmPhotonHit* hits,
                                    SppmVisiblePointBuffer::View vp,
                                    SppmPixelStateBuffer::View state,
                                    SppmHashGridBuffer::View gridBuf, uint32_t bounce,
                                    uint32_t iterIdx, int maxDepth, int rrStartDepth,
                                    float glossyThreshold, float indirectClamp, bool enableSpectral,
                                    SppmPhotonQueue::View photonsOut, cudaStream_t stream) {
    if (grid == 0u) return;
    if (twoLevel) {
        ShadeSppmPhotonsAndSplatTLASKernel<<<grid, kSppmBlockSize, 0, stream>>>(
            scene, photonsIn, hits, vp, state, gridBuf, bounce, iterIdx, maxDepth, rrStartDepth,
            glossyThreshold, indirectClamp, enableSpectral, photonsOut);
    } else {
        ShadeSppmPhotonsAndSplatKernel<<<grid, kSppmBlockSize, 0, stream>>>(
            scene, photonsIn, hits, vp, state, gridBuf, bounce, iterIdx, maxDepth, rrStartDepth,
            glossyThreshold, indirectClamp, enableSpectral, photonsOut);
    }
    CUDA_CHECK_LAST();
}

void LaunchUpdateSppmPixels(SppmVisiblePointBuffer::View vp, SppmPixelStateBuffer::View state,
                            FilmBuffer::View film, RenderTile tile, uint32_t frameWidth,
                            float alpha, uint64_t totalPhotonsEmitted, cudaStream_t stream) {
    if (tile.w == 0u || tile.h == 0u) return;
    dim3 block(16u, 8u);
    dim3 grid((tile.w + block.x - 1u) / block.x, (tile.h + block.y - 1u) / block.y);
    UpdateSppmPixelsKernel<<<grid, block, 0, stream>>>(vp, state, film, tile, frameWidth, alpha,
                                                       totalPhotonsEmitted);
    CUDA_CHECK_LAST();
}

} // namespace kernels
} // namespace pbrt
