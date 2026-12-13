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

// ---------------------------------------------------------------------------
// Unbiased Wavefront ReSTIR DI, ReSTIR GI & Adaptive Sampling Kernels
// ---------------------------------------------------------------------------
PBRT_D void CopyPrimaryGBufferPixel(PrimaryGBuffer::View src, uint32_t sPix,
                                    PrimaryGBuffer::View dst, uint32_t dPix,
                                    uint8_t validOverride) {
    dst.posErr[dPix] = src.posErr[sPix];
    dst.octFrames[dPix] = src.octFrames[sPix];
    dst.albedoRoughU[dPix] = src.albedoRoughU[sPix];
    dst.specRoughV[dPix] = src.specRoughV[sPix];
    dst.kEta[dPix] = src.kEta[sPix];
    dst.sheenIrid[dPix] = src.sheenIrid[sPix];
    dst.metalCoatTime[dPix] = src.metalCoatTime[sPix];
    dst.betaLambda[dPix] = src.betaLambda[sPix];
    if (dst.betaW != nullptr && src.betaW != nullptr) dst.betaW[dPix] = src.betaW[sPix];
    dst.matId[dPix] = src.matId[sPix];
    dst.valid[dPix] = validOverride;
}

PBRT_D void CopyDiReservoirSlot(DiReservoirBuffer::View src, uint32_t sIdx,
                                DiReservoirBuffer::View dst, uint32_t dIdx) {
    dst.lightTypeAndIdx[dIdx] = src.lightTypeAndIdx[sIdx];
    dst.sampleUV[dIdx] = src.sampleUV[sIdx];
    dst.weightSum[dIdx] = src.weightSum[sIdx];
    dst.targetPdf[dIdx] = src.targetPdf[sIdx];
    dst.M[dIdx] = src.M[sIdx];
}

PBRT_D void ZeroDiReservoirSlot(DiReservoirBuffer::View dst, uint32_t dIdx) {
    dst.lightTypeAndIdx[dIdx] = 0u;
    dst.sampleUV[dIdx] = make_float2(0.0f, 0.0f);
    dst.weightSum[dIdx] = 0.0f;
    dst.targetPdf[dIdx] = 0.0f;
    dst.M[dIdx] = 0u;
}

PBRT_D void CopyGiReservoirSlot(GiReservoirBuffer::View src, uint32_t sIdx,
                                GiReservoirBuffer::View dst, uint32_t dIdx) {
    dst.xsPad[dIdx] = src.xsPad[sIdx];
    dst.loW[dIdx] = src.loW[sIdx];
    dst.targetPdf[dIdx] = src.targetPdf[sIdx];
    dst.nsOct[dIdx] = src.nsOct[sIdx];
    dst.M[dIdx] = src.M[sIdx];
    dst.valid[dIdx] = src.valid[sIdx];
}

__global__ __launch_bounds__(128, 6) void PrepareRestirGBufferKernel(
    RenderTile tile, uint32_t width, bool adaptiveReuse, const uint8_t* pixelConverged,
    PrimaryGBuffer::View curGb, PrimaryGBuffer::View prevGb, DiReservoirBuffer::View prevDiRes,
    DiReservoirBuffer::View curDiRes, GiReservoirBuffer::View giCur, bool clearDiRes,
    bool clearGiCur) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;

    uint32_t pix = (tile.y + ly) * width + (tile.x + lx);
    if (adaptiveReuse && pixelConverged != nullptr && pixelConverged[pix] != 0u) {
        CopyPrimaryGBufferPixel(prevGb, pix, curGb, pix, prevGb.valid[pix] | kGbFlagConverged);
        if (clearDiRes) CopyDiReservoirSlot(prevDiRes, pix, curDiRes, pix);
    } else {
        if (pix < curGb.capacity) curGb.valid[pix] = 0u;
    }
    if (clearGiCur && pix < giCur.capacity) {
        giCur.valid[pix] = GiReservoirState::kInvalid;
        giCur.loW[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        giCur.targetPdf[pix] = 0.0f;
        giCur.M[pix] = 0u;
    }
}

__global__ __launch_bounds__(128, 6) void CopyGBufferTileKernel(RenderTile tile, uint32_t width,
                                                                PrimaryGBuffer::View srcGb,
                                                                PrimaryGBuffer::View dstGb) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;
    uint32_t pix = (tile.y + ly) * width + (tile.x + lx);
    if (pix < srcGb.capacity && pix < dstGb.capacity) {
        CopyPrimaryGBufferPixel(srcGb, pix, dstGb, pix, srcGb.valid[pix]);
    }
}

__global__ __launch_bounds__(128, 6) void CopyGiReservoirTileKernel(RenderTile tile, uint32_t width,
                                                                    GiReservoirBuffer::View srcGi,
                                                                    GiReservoirBuffer::View dstGi) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;
    uint32_t pix = (tile.y + ly) * width + (tile.x + lx);
    if (pix < srcGi.capacity && pix < dstGi.capacity) {
        CopyGiReservoirSlot(srcGi, pix, dstGi, pix);
    }
}

PBRT_D_NOINLINE float4 SampleRestirEnvOrSunCandidate(const DeviceSceneView& scene, float4 pe,
                                                     uint4 of, float4 pEnvSunPickU2x, float u2y) {
    float pEnv = pEnvSunPickU2x.x;
    float pSun = pEnvSunPickU2x.y;
    float uPick = pEnvSunPickU2x.z;
    Vec2f u2(pEnvSunPickU2x.w, u2y);
    uint32_t candLight = 0u;
    float2 candUV = make_float2(0.0f, 0.0f);
    float srcPdf = 0.0f;
    if (scene.infiniteLightCount > 0u && scene.infiniteLights != nullptr && pEnv > 0.0f &&
        uPick < pEnv) {
        Point3f p(pe.x, pe.y, pe.z);
        float errDist = pe.w;
        Normal3f ng = DecodeOctNormal(of.x);
        Normal3f ns = DecodeOctNormal(of.y);
        Vec3f wo = DecodeOctUnit(of.z);
        if (Dot(ng, wo) < 0.0f) ng = -ng;
        if (Dot(ns, wo) < 0.0f) ns = -ns;
        float uEnv = Clamp(uPick / fmaxf(pEnv, 1e-6f), 0.0f, 0.999999f);
        Point3f infOrig = OffsetRayOriginDist(p, errDist, ng, Vec3f(ns));
        Vec3f wi(0.0f);
        float envPdf = 0.0f;
        if (SampleInfiniteLightsWithPortalsList(scene.infiniteLights, scene.infiniteLightCount,
                                                scene.portals, scene.portalCount, infOrig, ns, true,
                                                uEnv, u2, &wi, nullptr, &envPdf) &&
            envPdf > 1e-8f) {
            candLight = PackRestirLight(kRestirLightEnv, 0u);
            candUV = EncodeOctUnitFloat2(wi);
            srcPdf = envPdf * pEnv;
        }
    } else if (scene.sunDisk != nullptr && scene.sunDisk->enabled != 0u && pSun > 0.0f) {
        float sunPdf = 0.0f;
        Vec3f wi = SampleSunDisk(*scene.sunDisk, u2, &sunPdf);
        if (sunPdf > 1e-8f) {
            candLight = PackRestirLight(kRestirLightEnv, 1u);
            candUV = EncodeOctUnitFloat2(wi);
            srcPdf = sunPdf * pSun;
        }
    }
    return make_float4(__uint_as_float(candLight), candUV.x, candUV.y, srcPdf);
}

PBRT_D_NOINLINE float4 SampleRestirBvhCandidate(const DeviceSceneView& scene, float4 pe, uint4 of,
                                                float pBvh, float uBvh, Vec2f u2) {
    Point3f p(pe.x, pe.y, pe.z);
    float errDist = pe.w;
    Normal3f ng = DecodeOctNormal(of.x);
    Normal3f ns = DecodeOctNormal(of.y);
    Vec3f wo = DecodeOctUnit(of.z);
    if (Dot(ng, wo) < 0.0f) ng = -ng;
    if (Dot(ns, wo) < 0.0f) ns = -ns;
    Point3f bvhOrig = OffsetRayOriginDist(p, errDist, ng, Vec3f(ns));
    LightSampleResult ls = SampleLightBVH(scene.lightNodes, scene.lights, scene.punctualLights,
                                          scene.lightAliasEntries, scene.lightAliasDescs,
                                          scene.textures, scene.textureCount, scene.lightNodeCount,
                                          bvhOrig, 0.0f, ng, ns, true, uBvh, u2);
    uint32_t candLight = 0u;
    float2 candUV = make_float2(0.0f, 0.0f);
    float srcPdf = 0.0f;
    if (ls.pmf > 1e-10f) {
        if (ls.isPunctual) {
            candLight = PackRestirLight(kRestirLightPunctual, ls.lightIdx);
            candUV = make_float2(u2.x, u2.y);
            srcPdf = pBvh * ls.pmf;
        } else if (ls.valid) {
            float area = fmaxf(scene.lights[ls.lightIdx].area, 1e-10f);
            candLight = PackRestirLight(kRestirLightArea, ls.lightIdx);
            candUV = make_float2(ls.b0, ls.b1);
            srcPdf = (pBvh * ls.pmf * ls.texPdf) / area;
        }
    }
    return make_float4(__uint_as_float(candLight), candUV.x, candUV.y, srcPdf);
}

__global__ __launch_bounds__(128, 3) void ReSTIRInitialCandidatesKernel(
    DeviceSceneView scene, PrimaryGBuffer::View gb, uint32_t pixelCount, uint32_t sampleIdx,
    uint32_t candidateCount, DiReservoirBuffer::View outRes, ShadowRayQueue::View shadowQ) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= pixelCount) return;

    uint8_t v = gb.valid[pix];
    if ((v & kGbFlagConverged) != 0u) return;
    if ((v & kGbFlagDiValid) == 0u) {
        ZeroDiReservoirSlot(outRes, pix);
        return;
    }

    float4 pe = gb.posErr[pix];
    uint4 of = gb.octFrames[pix];

    bool hasEnv =
        (scene.infiniteLightCount > 0u && scene.infiniteLights != nullptr && scene.probEnv > 0.0f);
    bool hasSun =
        (scene.sunDisk != nullptr && scene.sunDisk->enabled != 0u && scene.probSunDisk > 0.0f);
    bool hasBvh =
        (scene.lightNodeCount > 0u && scene.lightNodes != nullptr && scene.probLightBvh > 0.0f);
    bool hasDir = (scene.directionalCount > 0u && scene.directionalIndices != nullptr &&
                   scene.directionalCdf != nullptr && scene.directionalPmf != nullptr &&
                   scene.probDirectional > 0.0f);
    float pEnv = hasEnv ? scene.probEnv : 0.0f;
    float pSun = hasSun ? scene.probSunDisk : 0.0f;
    float pBvh = hasBvh ? scene.probLightBvh : 0.0f;
    float pDir = hasDir ? scene.probDirectional : 0.0f;
    float totalRestirProb = pEnv + pSun + pBvh + pDir;
    if (totalRestirProb <= 1e-12f) {
        ZeroDiReservoirSlot(outRes, pix);
        return;
    }
    float invTotal = 1.0f / totalRestirProb;
    pEnv *= invTotal;
    pSun *= invTotal;
    pBvh *= invTotal;
    pDir *= invTotal;

    uint32_t seed = HashCombine(pix, 0xA3C59AC3u);
    uint32_t cands = (candidateCount > 0u) ? candidateCount : 1u;

    uint32_t chosenLight = 0u;
    float2 chosenUV = make_float2(0.0f, 0.0f);
    float chosenTarget = 0.0f;
    float wSum = 0.0f;

    Vec3f tmpWi(0.0f);
    Vec3f tmpContrib(0.0f);
    float tmpTMax = 0.0f;
    Point3f tmpOrig(0.0f);

    for (uint32_t c = 0u; c < cands; ++c) {
        uint32_t qmcIdx = sampleIdx * cands + c;
        float uPick = SobolSample1D(qmcIdx, 24u, seed);
        Vec2f u2 = SobolSample2D(qmcIdx, 13u, seed);
        float uSel = SobolSample1D(qmcIdx, 28u, seed);
        uint32_t candLight = 0u;
        float2 candUV = make_float2(0.0f, 0.0f);
        float srcPdf = 0.0f;

        if ((hasEnv && uPick < pEnv) || (hasSun && uPick < (pEnv + pSun))) {
            float4 res = SampleRestirEnvOrSunCandidate(scene, pe, of,
                                                       make_float4(pEnv, pSun, uPick, u2.x), u2.y);
            candLight = __float_as_uint(res.x);
            candUV = make_float2(res.y, res.z);
            srcPdf = res.w;
        } else if (hasBvh && uPick < (pEnv + pSun + pBvh)) {
            float uBvh = Clamp((uPick - pEnv - pSun) / fmaxf(pBvh, 1e-6f), 0.0f, 0.999999f);
            float4 res = SampleRestirBvhCandidate(scene, pe, of, pBvh, uBvh, u2);
            candLight = __float_as_uint(res.x);
            candUV = make_float2(res.y, res.z);
            srcPdf = res.w;
        } else if (hasDir && uPick < (pEnv + pSun + pBvh + pDir + 1e-6f)) {
            float uDir = Clamp((uPick - pEnv - pSun - pBvh) / fmaxf(pDir, 1e-6f), 0.0f, 0.999999f);
            uint32_t dirSlot =
                SampleDirectionalIndex(scene.directionalCdf, scene.directionalCount, uDir);
            uint32_t pIdx = scene.directionalIndices[dirSlot];
            float dirPmf = scene.directionalPmf[dirSlot];
            candLight = PackRestirLight(kRestirLightPunctual, pIdx);
            candUV = make_float2(u2.x, u2.y);
            srcPdf = pDir * dirPmf;
        }

        if (candLight != 0u && srcPdf > 1e-12f) {
            float pHat = EvalReSTIRLightSample(scene, gb, pix, candLight, candUV, &tmpWi,
                                               &tmpContrib, &tmpTMax, &tmpOrig);
            float w = pHat / srcPdf;
            if (w > 0.0f && isfinite(w)) {
                wSum += w;
                if (uSel * wSum < w) {
                    chosenLight = candLight;
                    chosenUV = candUV;
                    chosenTarget = pHat;
                }
            }
        }
    }

    float W = (chosenTarget > 0.0f) ? (wSum / (static_cast<float>(cands) * chosenTarget)) : 0.0f;
    outRes.lightTypeAndIdx[pix] = chosenLight;
    outRes.sampleUV[pix] = chosenUV;
    outRes.weightSum[pix] = W;
    outRes.targetPdf[pix] = chosenTarget;
    outRes.M[pix] = 1u;

    if (W > 0.0f) {
        float rayTime = gb.metalCoatTime[pix].w;
        float pHat = EvalReSTIRLightSample(scene, gb, pix, chosenLight, chosenUV, &tmpWi,
                                           &tmpContrib, &tmpTMax, &tmpOrig);
        if (pHat > 0.0f) {
            PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), pix, rayTime);
        }
    }
}

__global__ __launch_bounds__(128, 6) void ReSTIRApplyInitialVisKernel(
    PrimaryGBuffer::View gb, DiReservoirBuffer::View res, uint32_t pixelCount,
    const uint8_t* occluded, uint32_t* shadowCount, uint32_t* shadowCursor) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix == 0u) {
        *shadowCount = 0u;
        if (shadowCursor != nullptr) *shadowCursor = 0u;
    }
    if (pix >= pixelCount) return;
    uint8_t v = gb.valid[pix];
    if ((v & kGbFlagDiValid) == 0u || (v & kGbFlagConverged) != 0u) return;
    if (res.weightSum[pix] > 0.0f && occluded[pix] != 0u) {
        res.weightSum[pix] = 0.0f;
        res.lightTypeAndIdx[pix] = 0u;
        res.targetPdf[pix] = 0.0f;
    }
}

__global__ __launch_bounds__(128, 3) void ReSTIRTemporalPrepKernel(
    DeviceSceneView scene, GpuCamera curCam, GpuCamera prevCam, uint32_t width, uint32_t height,
    PrimaryGBuffer::View gb, PrimaryGBuffer::View prevGb, const float* linearMotion,
    const float* objMotionX, const float* objMotionY, const uint32_t* hitSamples,
    DiReservoirBuffer::View curRes, DiReservoirBuffer::View prevRes, uint32_t* neighborPix,
    uint32_t* visMaskOut, ShadowRayQueue::View shadowQ) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t pixelCount = width * height;
    if (pix >= pixelCount) return;

    uint8_t v = gb.valid[pix];
    if ((v & kGbFlagDiValid) == 0u || (v & kGbFlagConverged) != 0u) {
        neighborPix[pix] = 0xFFFFFFFFu;
        visMaskOut[pix] = 0u;
        return;
    }

    float4 pe = gb.posErr[pix];
    Point3f p(pe.x, pe.y, pe.z);
    Normal3f curNg = DecodeOctNormal(gb.octFrames[pix].x);

    uint32_t prevPix = 0u;
    bool usedDynMotion = false;
    bool prevValid =
        ReprojectRestirPixel(curCam, prevCam, p, pix, width, height, linearMotion, objMotionX,
                             objMotionY, hitSamples, &prevPix, &usedDynMotion);
    if (prevValid) {
        if ((prevGb.valid[prevPix] & kGbFlagDiValid) == 0u ||
            gb.matId[pix] != prevGb.matId[prevPix]) {
            prevValid = false;
        } else {
            Normal3f prevNg = DecodeOctNormal(prevGb.octFrames[prevPix].x);
            float4 prevPe = prevGb.posErr[prevPix];
            Point3f prevP(prevPe.x, prevPe.y, prevPe.z);
            float depthCur = Length(p - curCam.pos);
            float depthPrev = Length(prevP - prevCam.pos);
            if (Dot(curNg, prevNg) <= 0.88f) {
                prevValid = false;
            } else if (usedDynMotion) {
                if (fabsf(depthCur - depthPrev) >= 0.08f * fmaxf(1.0f, depthCur)) {
                    prevValid = false;
                }
            } else {
                float sceneDiag = ComputeSceneDiag(scene.worldBoundsInvDiag);
                float distTol = fminf(0.05f * sceneDiag, 0.05f * fmaxf(1.0f, depthCur));
                if (Length(p - prevP) >= distTol) {
                    prevValid = false;
                }
            }
        }
    }

    if (!prevValid) {
        neighborPix[pix] = 0xFFFFFFFFu;
        visMaskOut[pix] = 0u;
        return;
    }

    neighborPix[pix] = prevPix;
    uint32_t mask = 0u;
    Vec3f tmpWi(0.0f);
    Vec3f tmpContrib(0.0f);
    float tmpTMax = 0.0f;
    Point3f tmpOrig(0.0f);

    uint32_t curLight = curRes.lightTypeAndIdx[pix];
    if (curRes.weightSum[pix] > 0.0f && curLight != 0u) {
        float pHatPrevC =
            EvalReSTIRLightSample(scene, prevGb, prevPix, curLight, curRes.sampleUV[pix], &tmpWi,
                                  &tmpContrib, &tmpTMax, &tmpOrig);
        if (pHatPrevC > 0.0f) {
            mask |= 1u;
            float prevTime = prevGb.metalCoatTime[prevPix].w;
            PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), pix * 2u + 0u,
                          prevTime);
        }
    }

    uint32_t prevLight = prevRes.lightTypeAndIdx[prevPix];
    if (prevRes.weightSum[prevPix] > 0.0f && prevLight != 0u) {
        float pHatCurrP =
            EvalReSTIRLightSample(scene, gb, pix, prevLight, prevRes.sampleUV[prevPix], &tmpWi,
                                  &tmpContrib, &tmpTMax, &tmpOrig);
        if (pHatCurrP > 0.0f) {
            mask |= 2u;
            float curTime = gb.metalCoatTime[pix].w;
            PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), pix * 2u + 1u,
                          curTime);
        }
    }

    visMaskOut[pix] = mask;
}

__global__ __launch_bounds__(128, 3) void ReSTIRTemporalCombineKernel(
    DeviceSceneView scene, uint32_t pixelCount, uint32_t sampleIdx, PrimaryGBuffer::View gb,
    PrimaryGBuffer::View prevGb, DiReservoirBuffer::View curRes, DiReservoirBuffer::View prevRes,
    DiReservoirBuffer::View outRes, const uint32_t* neighborPix, const uint32_t* visMaskIn,
    const uint8_t* occluded, uint32_t* shadowCount, uint32_t* shadowCursor) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix == 0u) {
        *shadowCount = 0u;
        if (shadowCursor != nullptr) *shadowCursor = 0u;
    }
    if (pix >= pixelCount) return;

    uint8_t v = gb.valid[pix];
    if ((v & kGbFlagDiValid) == 0u) {
        ZeroDiReservoirSlot(outRes, pix);
        return;
    }
    if ((v & kGbFlagConverged) != 0u) {
        CopyDiReservoirSlot(curRes, pix, outRes, pix);
        return;
    }

    uint32_t curLight = curRes.lightTypeAndIdx[pix];
    float2 curUV = curRes.sampleUV[pix];
    float curW = curRes.weightSum[pix];
    float curTarget = curRes.targetPdf[pix];
    uint32_t mC = curRes.M[pix];

    uint32_t prevPix = neighborPix[pix];
    if (prevPix == 0xFFFFFFFFu) {
        CopyDiReservoirSlot(curRes, pix, outRes, pix);
        return;
    }

    uint32_t mask = visMaskIn[pix];
    uint32_t mP =
        (prevRes.M[prevPix] < kRestirMaxTemporalM) ? prevRes.M[prevPix] : kRestirMaxTemporalM;
    uint32_t prevLight = prevRes.lightTypeAndIdx[prevPix];
    float2 prevUV = prevRes.sampleUV[prevPix];
    float prevW = prevRes.weightSum[prevPix];
    float prevTarget = prevRes.targetPdf[prevPix];

    Vec3f tmpWi(0.0f);
    Vec3f tmpContrib(0.0f);
    float tmpTMax = 0.0f;
    Point3f tmpOrig(0.0f);

    float pHatPrevVisC = 0.0f;
    if ((mask & 1u) != 0u && occluded[pix * 2u + 0u] == 0u) {
        pHatPrevVisC = EvalReSTIRLightSample(scene, prevGb, prevPix, curLight, curUV, &tmpWi,
                                             &tmpContrib, &tmpTMax, &tmpOrig);
    }

    float pHatCurrVisP = 0.0f;
    if ((mask & 2u) != 0u && occluded[pix * 2u + 1u] == 0u) {
        pHatCurrVisP = EvalReSTIRLightSample(scene, gb, pix, prevLight, prevUV, &tmpWi, &tmpContrib,
                                             &tmpTMax, &tmpOrig);
    }

    float fMc = static_cast<float>(mC);
    float fMp = static_cast<float>(mP);
    float denomC = fMc * curTarget + fMp * pHatPrevVisC;
    float misC = (denomC > 0.0f) ? ((fMc * curTarget) / denomC) : 0.0f;
    float wC = misC * curTarget * curW;

    float denomP = fMp * prevTarget + fMc * pHatCurrVisP;
    float misP = (denomP > 0.0f && pHatCurrVisP > 0.0f) ? ((fMp * prevTarget) / denomP) : 0.0f;
    float wP = misP * pHatCurrVisP * prevW;

    float wSum = wC + wP;
    float uSel = SobolSample1D(sampleIdx, 29u, HashCombine(pix, 0x5BF03635u));
    uint32_t chosen = (wSum > 0.0f && uSel * wSum < wP) ? 1u : 0u;

    uint32_t winLight = chosen ? prevLight : curLight;
    float2 winUV = chosen ? prevUV : curUV;
    float winTarget = chosen ? pHatCurrVisP : curTarget;

    if (wSum <= 0.0f || winTarget <= 0.0f || winLight == 0u) {
        outRes.lightTypeAndIdx[pix] = 0u;
        outRes.sampleUV[pix] = make_float2(0.0f, 0.0f);
        outRes.weightSum[pix] = 0.0f;
        outRes.targetPdf[pix] = 0.0f;
        outRes.M[pix] = mC + mP;
        return;
    }

    outRes.lightTypeAndIdx[pix] = winLight;
    outRes.sampleUV[pix] = winUV;
    outRes.weightSum[pix] = wSum / winTarget;
    outRes.targetPdf[pix] = winTarget;
    outRes.M[pix] = mC + mP;
}

__global__ __launch_bounds__(128, 3) void ReSTIRSpatialPrepKernel(
    DeviceSceneView scene, GpuCamera curCam, uint32_t width, uint32_t height, uint32_t sampleIdx,
    uint32_t passIdx, uint32_t spatialK, PrimaryGBuffer::View gb, DiReservoirBuffer::View inRes,
    uint32_t* neighborPix, uint32_t* visMaskOut, ShadowRayQueue::View shadowQ) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t pixelCount = width * height;
    if (pix >= pixelCount) return;

    uint8_t v = gb.valid[pix];
    if ((v & kGbFlagDiValid) == 0u || (v & kGbFlagConverged) != 0u) {
        visMaskOut[pix] = 0u;
        return;
    }

    uint32_t cx = pix % width;
    uint32_t cy = pix / width;
    float4 cPe = gb.posErr[pix];
    Point3f cP(cPe.x, cPe.y, cPe.z);
    Normal3f cNg = DecodeOctNormal(gb.octFrames[pix].x);
    uint32_t cMat = gb.matId[pix];
    float cDist = Length(cP - curCam.pos);
    float cRayTime = gb.metalCoatTime[pix].w;

    uint32_t K = (spatialK < kRestirMaxSpatialK) ? spatialK : kRestirMaxSpatialK;
    uint32_t qmcIdx = sampleIdx * 4u + passIdx;
    float maxDim = static_cast<float>((width > height) ? width : height);
    float radius = fminf(24.0f, fmaxf(4.0f, 0.08f * maxDim));

    uint32_t curLight = inRes.lightTypeAndIdx[pix];
    float2 curUV = inRes.sampleUV[pix];
    float curW = inRes.weightSum[pix];
    bool hasCenterSample = (curW > 0.0f && curLight != 0u);

    Vec3f tmpWi(0.0f);
    Vec3f tmpContrib(0.0f);
    float tmpTMax = 0.0f;
    Point3f tmpOrig(0.0f);

    uint32_t kAcc = 0u;
    uint32_t curVisMask = 0u;
    uint32_t neighVisMask = 0u;
    for (uint32_t k = 0u; k < K; ++k) {
        Vec2f uDisk = SobolSample2D(qmcIdx, 15u, HashCombine(pix, k * 0x9E3779B9u + 0x94D049BBu));
        float rad = radius * sqrtf(uDisk.x);
        float ang = 2.0f * kPi * uDisk.y;
        int32_t nx = static_cast<int32_t>(cx) + static_cast<int32_t>(rintf(rad * cosf(ang)));
        int32_t ny = static_cast<int32_t>(cy) + static_cast<int32_t>(rintf(rad * sinf(ang)));
        if (nx < 0) nx = 0;
        if (ny < 0) ny = 0;
        if (nx >= static_cast<int32_t>(width)) nx = static_cast<int32_t>(width) - 1;
        if (ny >= static_cast<int32_t>(height)) ny = static_cast<int32_t>(height) - 1;
        uint32_t nPix = static_cast<uint32_t>(ny) * width + static_cast<uint32_t>(nx);

        bool accept =
            (nPix != pix) && ((gb.valid[nPix] & kGbFlagDiValid) != 0u) && (gb.matId[nPix] == cMat);
        if (accept) {
            Normal3f nNg = DecodeOctNormal(gb.octFrames[nPix].x);
            float4 nPe = gb.posErr[nPix];
            Point3f nP(nPe.x, nPe.y, nPe.z);
            float nDist = Length(nP - curCam.pos);
            if (Dot(cNg, nNg) <= 0.9f || fabsf(cDist - nDist) >= 0.1f * fmaxf(cDist, 0.1f)) {
                accept = false;
            }
        }

        uint32_t nSlot = pix * K + k;
        neighborPix[nSlot] = accept ? nPix : 0xFFFFFFFFu;
        if (!accept) continue;

        ++kAcc;
        uint32_t visBase = nSlot * 2u;
        if (hasCenterSample) {
            float pHatN = EvalReSTIRLightSample(scene, gb, nPix, curLight, curUV, &tmpWi,
                                                &tmpContrib, &tmpTMax, &tmpOrig);
            if (pHatN > 0.0f) {
                curVisMask |= (1u << k);
                float nRayTime = gb.metalCoatTime[nPix].w;
                PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), visBase + 0u,
                              nRayTime);
            }
        }
        uint32_t nLight = inRes.lightTypeAndIdx[nPix];
        if (inRes.weightSum[nPix] > 0.0f && nLight != 0u && inRes.targetPdf[nPix] > 0.0f &&
            inRes.M[nPix] > 0u) {
            float pHatC = EvalReSTIRLightSample(scene, gb, pix, nLight, inRes.sampleUV[nPix],
                                                &tmpWi, &tmpContrib, &tmpTMax, &tmpOrig);
            if (pHatC > 0.0f) {
                neighVisMask |= (1u << k);
                PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), visBase + 1u,
                              cRayTime);
            }
        }
    }

    visMaskOut[pix] =
        (curVisMask & 0xFFu) | ((neighVisMask & 0xFFu) << 8u) | ((kAcc & 0xFFu) << 16u);
}

__global__ __launch_bounds__(128, 3) void ReSTIRSpatialCombineKernel(
    DeviceSceneView scene, uint32_t pixelCount, uint32_t sampleIdx, uint32_t passIdx,
    uint32_t spatialK, PrimaryGBuffer::View gb, DiReservoirBuffer::View inRes,
    DiReservoirBuffer::View outRes, const uint32_t* neighborPix, const uint32_t* visMaskIn,
    const uint8_t* occluded, uint32_t* shadowCount, uint32_t* shadowCursor) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix == 0u) {
        *shadowCount = 0u;
        if (shadowCursor != nullptr) *shadowCursor = 0u;
    }
    if (pix >= pixelCount) return;

    uint8_t v = gb.valid[pix];
    if ((v & kGbFlagDiValid) == 0u) {
        ZeroDiReservoirSlot(outRes, pix);
        return;
    }
    if ((v & kGbFlagConverged) != 0u) {
        CopyDiReservoirSlot(inRes, pix, outRes, pix);
        return;
    }

    uint32_t meta = visMaskIn[pix];
    uint32_t curVisMask = meta & 0xFFu;
    uint32_t neighVisMask = (meta >> 8u) & 0xFFu;
    uint32_t kAcc = (meta >> 16u) & 0xFFu;

    uint32_t curLight = inRes.lightTypeAndIdx[pix];
    float2 curUV = inRes.sampleUV[pix];
    float curW = inRes.weightSum[pix];
    float curTarget = inRes.targetPdf[pix];
    uint32_t mC = inRes.M[pix];

    if (kAcc == 0u) {
        CopyDiReservoirSlot(inRes, pix, outRes, pix);
        return;
    }

    uint32_t K = (spatialK < kRestirMaxSpatialK) ? spatialK : kRestirMaxSpatialK;
    float fKAcc = static_cast<float>(kAcc);
    float fMc = static_cast<float>((mC > 0u) ? mC : 1u);
    float fMcPerK = fMc / fKAcc;

    Vec3f tmpWi(0.0f);
    Vec3f tmpContrib(0.0f);
    float tmpTMax = 0.0f;
    Point3f tmpOrig(0.0f);

    float mCanonSum = 0.0f;
    uint32_t mSum = mC;
    for (uint32_t k = 0u; k < K; ++k) {
        uint32_t nSlot = pix * K + k;
        uint32_t nPix = neighborPix[nSlot];
        if (nPix == 0xFFFFFFFFu) continue;
        uint32_t mN = inRes.M[nPix];
        mSum += mN;
        if (curW > 0.0f && curTarget > 0.0f) {
            float pHatVisN = 0.0f;
            if ((curVisMask & (1u << k)) != 0u && occluded[nSlot * 2u + 0u] == 0u) {
                pHatVisN = EvalReSTIRLightSample(scene, gb, nPix, curLight, curUV, &tmpWi,
                                                 &tmpContrib, &tmpTMax, &tmpOrig);
            }
            float num = fMcPerK * curTarget;
            float denom = num + static_cast<float>(mN) * pHatVisN;
            mCanonSum += (denom > 0.0f) ? (num / denom) : 0.0f;
        }
    }

    float wSum =
        (curW > 0.0f && curTarget > 0.0f) ? ((mCanonSum / fKAcc) * curTarget * curW) : 0.0f;
    uint32_t winLight = curLight;
    float2 winUV = curUV;
    float winTarget = curTarget;

    for (uint32_t k = 0u; k < K; ++k) {
        uint32_t nSlot = pix * K + k;
        uint32_t nPix = neighborPix[nSlot];
        if (nPix == 0xFFFFFFFFu) continue;
        if ((neighVisMask & (1u << k)) == 0u || occluded[nSlot * 2u + 1u] != 0u) continue;
        uint32_t nLight = inRes.lightTypeAndIdx[nPix];
        float nW = inRes.weightSum[nPix];
        float nTarget = inRes.targetPdf[nPix];
        uint32_t mN = inRes.M[nPix];
        if (nW > 0.0f && nLight != 0u && nTarget > 0.0f && mN > 0u) {
            float2 nUV = inRes.sampleUV[nPix];
            float pHatVisC = EvalReSTIRLightSample(scene, gb, pix, nLight, nUV, &tmpWi, &tmpContrib,
                                                   &tmpTMax, &tmpOrig);
            if (pHatVisC > 0.0f) {
                float numN = static_cast<float>(mN) * nTarget;
                float denom = numN + fMcPerK * pHatVisC;
                float misK = (denom > 0.0f) ? (numN / (fKAcc * denom)) : 0.0f;
                float wK = misK * pHatVisC * nW;
                if (wK > 0.0f && isfinite(wK)) {
                    wSum += wK;
                    float uSel = SobolSample1D(sampleIdx * 4u + passIdx, 32u + (k & 7u),
                                               HashCombine(pix, k * 0x9E3779B9u + 0xD1B54A35u));
                    if (uSel * wSum < wK) {
                        winLight = nLight;
                        winUV = nUV;
                        winTarget = pHatVisC;
                    }
                }
            }
        }
    }

    uint32_t mMaxSpatial = kRestirMaxTemporalM * 4u;
    uint32_t mClamped = (mSum < mMaxSpatial) ? mSum : mMaxSpatial;
    if (wSum <= 0.0f || winTarget <= 0.0f || winLight == 0u) {
        outRes.lightTypeAndIdx[pix] = 0u;
        outRes.sampleUV[pix] = make_float2(0.0f, 0.0f);
        outRes.weightSum[pix] = 0.0f;
        outRes.targetPdf[pix] = 0.0f;
        outRes.M[pix] = mClamped;
        return;
    }

    outRes.lightTypeAndIdx[pix] = winLight;
    outRes.sampleUV[pix] = winUV;
    outRes.weightSum[pix] = wSum / winTarget;
    outRes.targetPdf[pix] = winTarget;
    outRes.M[pix] = mClamped;
}

__global__ __launch_bounds__(128, 4) void ReSTIRSpatialResolveAndShadeKernel(
    DeviceSceneView scene, uint32_t pixelCount, uint32_t sampleIdx, PrimaryGBuffer::View gb,
    DiReservoirBuffer::View outRes, FilmBuffer::View film) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= pixelCount) return;
    uint8_t v = gb.valid[pix];
    if ((v & kGbFlagDiValid) == 0u || (v & kGbFlagConverged) != 0u) return;

    float W = outRes.weightSum[pix];
    uint32_t winLight = outRes.lightTypeAndIdx[pix];
    if (W > 0.0f && winLight != 0u) {
        Vec3f wi(0.0f);
        Vec3f contrib(0.0f);
        float4 contrib4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float tMax = 0.0f;
        Point3f sOrig(0.0f);
        float pHat = EvalReSTIRLightSample(scene, gb, pix, winLight, outRes.sampleUV[pix], &wi,
                                           &contrib, &tMax, &sOrig, &contrib4);
        if (pHat > 0.0f) {
            float4 bl = gb.betaLambda[pix];
            Vec3f beta(bl.x, bl.y, bl.z);
            float heroLambda = bl.w;
            float betaW = (gb.betaW != nullptr) ? gb.betaW[pix] : 0.0f;
            float4 ld4 = (heroLambda != 0.0f) ? Scale4(Mul4(MakeBeta4(beta, betaW), contrib4), W)
                                              : MakeBeta4(beta * contrib * W, 0.0f);
            if (scene.mediumCount > 0u) {
                uint32_t alphaHash = HashCombine(pix, HashCombine(sampleIdx, 0x517CC1B7u));
                float rayTime = gb.metalCoatTime[pix].w;
                ld4 = Mul4(ld4, EvaluateMediaTransmittance4(scene, Ray(sOrig, wi, tMax), alphaHash,
                                                            heroLambda, rayTime));
            }
            if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
                Vec3f ld =
                    (heroLambda != 0.0f) ? SpectralToLinearRGB4(ld4, heroLambda) : BetaVec3(ld4);
                AddFilmRadiance(film, pix, ld, true);
            }
        }
    }
}

__global__ __launch_bounds__(128, 6) void UpdateAdaptiveVarianceKernel(FilmBuffer::View film,
                                                                       RenderTile tile,
                                                                       uint32_t minSpp,
                                                                       float threshold) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    bool justConverged = false;

    if (lx < tile.w && ly < tile.h) {
        uint32_t x = tile.x + lx;
        uint32_t y = tile.y + ly;
        if (x < film.activeWidth && y < film.activeHeight) {
            uint32_t pix = y * film.activeWidth + x;
            uint32_t n = film.pixelSamples[pix];
            if (film.pixelConverged[pix] == 0u && n > 0u) {
                float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
                Vec3f curA(film.accumR[pix], film.accumG[pix], film.accumB[pix]);
                Vec3f prevA(film.prevAccumR[pix], film.prevAccumG[pix], film.prevAccumB[pix]);
                film.prevAccumR[pix] = curA.x;
                film.prevAccumG[pix] = curA.y;
                film.prevAccumB[pix] = curA.z;

                Vec3f sampleRgb =
                    (fabsf(fw) > 1e-3f)
                        ? Max(Vec3f(0.0f), (curA - prevA) / fw)
                        : Vec3f(film.rgbMeanR[pix], film.rgbMeanG[pix], film.rgbMeanB[pix]);

                float invN = 1.0f / static_cast<float>(n);
                float dR = sampleRgb.x - film.rgbMeanR[pix];
                float dG = sampleRgb.y - film.rgbMeanG[pix];
                float dB = sampleRgb.z - film.rgbMeanB[pix];
                float mR = film.rgbMeanR[pix] + dR * invN;
                float mG = film.rgbMeanG[pix] + dG * invN;
                float mB = film.rgbMeanB[pix] + dB * invN;
                float m2R = film.rgbM2R[pix] + dR * (sampleRgb.x - mR);
                float m2G = film.rgbM2G[pix] + dG * (sampleRgb.y - mG);
                float m2B = film.rgbM2B[pix] + dB * (sampleRgb.z - mB);
                film.rgbMeanR[pix] = mR;
                film.rgbMeanG[pix] = mG;
                film.rgbMeanB[pix] = mB;
                film.rgbM2R[pix] = m2R;
                film.rgbM2G[pix] = m2G;
                film.rgbM2B[pix] = m2B;

                float normMean = sqrtf(mR * mR + mG * mG + mB * mB);
                float relErr = 1.0f;
                if (n >= 2u) {
                    float denom = static_cast<float>(n * (n - 1u));
                    float seR = sqrtf(fmaxf(0.0f, m2R) / denom);
                    float seG = sqrtf(fmaxf(0.0f, m2G) / denom);
                    float seB = sqrtf(fmaxf(0.0f, m2B) / denom);
                    float normSe = sqrtf(seR * seR + seG * seG + seB * seB);
                    relErr = normSe / fmaxf(normMean, 0.015f);
                }
                bool darkGeometry =
                    (film.hitSamples != nullptr && film.hitSamples[pix] > 0u && normMean < 0.003f);
                if (darkGeometry) {
                    // Laplace upper confidence bound for near-zero shadowed geometry:
                    // requires ~100 samples at threshold=0.05 before locking dark surfaces,
                    // eliminating false-converged black pinholes on indirect-lit faces.
                    relErr = fmaxf(relErr, 5.0f * invN);
                }
                if (film.linearError != nullptr) {
                    film.linearError[pix] = relErr;
                }

                uint32_t effMin = (minSpp >= 2u) ? minSpp : 2u;
                uint32_t cadence = (effMin >= 8u) ? 4u : 2u;
                uint32_t gateMin =
                    darkGeometry ? ((effMin * 8u > 64u) ? (effMin * 8u) : 64u) : effMin;
                if (n >= gateMin && (n % cadence == 0u) && relErr <= threshold) {
                    film.pixelConverged[pix] = 1u;
                    justConverged = true;
                }
            }
        }
    }

    uint32_t mask = __ballot_sync(0xFFFFFFFFu, justConverged);
    if (mask != 0u && film.convergedCount != nullptr) {
        int leader = __ffs(static_cast<int>(mask)) - 1;
        int lane = static_cast<int>((threadIdx.y * blockDim.x + threadIdx.x) & 31u);
        if (lane == leader) {
            atomicAdd(film.convergedCount, static_cast<uint32_t>(__popc(mask)));
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 5 / P1.3: Unbiased ReSTIR GI & Online vMF Path Guiding Kernels
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 6) void SnapshotFilmForGiKernel(FilmBuffer::View film,
                                                                  GiSnapshotBuffer::View snap,
                                                                  RenderTile tile, uint32_t width) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;
    uint32_t pix = (tile.y + ly) * width + (tile.x + lx);
    snap.snapR[pix] = film.accumR[pix];
    snap.snapG[pix] = film.accumG[pix];
    snap.snapB[pix] = film.accumB[pix];
    if (film.directR != nullptr) {
        snap.snapDirR[pix] = film.directR[pix];
        snap.snapDirG[pix] = film.directG[pix];
        snap.snapDirB[pix] = film.directB[pix];
    }
}

__global__ __launch_bounds__(128, 4) void CaptureRestirGiSecondaryKernel(DeviceSceneView scene,
                                                                         MaterialEvalQueue::View q,
                                                                         GiReservoirBuffer::View gi,
                                                                         bool hasMedia,
                                                                         bool skipSmoothSpecular) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t pix = q.pixelIdx[i];
        if (pix >= gi.capacity || gi.valid[pix] != GiReservoirState::kEmpty) continue;
        if (skipSmoothSpecular) {
            GpuMaterial mat = scene.materials[q.matIdFlags[i] & kMatIdMask];
            auto type = static_cast<MaterialType>(mat.type);
            auto cat = static_cast<MaterialCategory>(mat.category);
            if (type == MaterialType::kMirror ||
                (type == MaterialType::kGlass && mat.roughness < 0.05f && mat.roughnessV < 0.05f) ||
                (cat == MaterialCategory::kGlossy &&
                 (mat.roughness < 0.20f || mat.roughnessV < 0.20f || mat.clearcoat > 0.1f))) {
                continue;
            }
        }
        float sampleLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
        Normal3f ns = FaceForward(DecodeOctNormal(q.nsOct[i]), DecodeOctUnit(q.woOct[i]));
        gi.xsPad[pix] = make_float4(q.px[i], q.py[i], q.pz[i], sampleLambda);
        gi.nsOct[pix] = EncodeOctUnit(ns);
        gi.valid[pix] = GiReservoirState::kHasSample;
        if (hasMedia) {
            q.betaR[i] = 1.0f;
            q.betaG[i] = (sampleLambda < 0.0f) ? 0.0f : 1.0f;
            q.betaB[i] = (sampleLambda < 0.0f) ? 0.0f : 1.0f;
            if (q.betaW != nullptr) {
                q.betaW[i] = (sampleLambda > 0.0f) ? 1.0f : 0.0f;
            }
        }
    }
}

__global__ __launch_bounds__(128, 4) void HarvestRestirGiSampleKernel(
    DeviceSceneView scene, RenderTile tile, uint32_t width, FilmBuffer::View film,
    PrimaryGBuffer::View gb, GiSnapshotBuffer::View snap, GiReservoirBuffer::View gi) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;
    uint32_t pix = (tile.y + ly) * width + (tile.x + lx);

    uint8_t gbV = (pix < gb.capacity) ? gb.valid[pix] : 0u;
    if ((gbV & kGbFlagGiValid) == 0u || (gbV & kGbFlagConverged) != 0u) {
        if ((gbV & kGbFlagGiValid) == 0u) {
            gi.valid[pix] = GiReservoirState::kInvalid;
            gi.loW[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            gi.targetPdf[pix] = 0.0f;
            gi.M[pix] = 0u;
        }
        return;
    }

    Vec3f signedDiff(film.accumR[pix] - snap.snapR[pix], film.accumG[pix] - snap.snapG[pix],
                     film.accumB[pix] - snap.snapB[pix]);
    float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
    Vec3f rawDiff = (fabsf(fw) > 1e-4f) ? Max(Vec3f(0.0f), signedDiff / fw) : Vec3f(0.0f);
    float4 bbPdf = snap.bounceBetaPdf[pix];

    if (gi.valid[pix] == GiReservoirState::kHasSample) {
        film.accumR[pix] = snap.snapR[pix];
        film.accumG[pix] = snap.snapG[pix];
        film.accumB[pix] = snap.snapB[pix];
        if (film.directR != nullptr) {
            film.directR[pix] = snap.snapDirR[pix];
            film.directG[pix] = snap.snapDirG[pix];
            film.directB[pix] = snap.snapDirB[pix];
        }

        float4 xp = gi.xsPad[pix];
        Point3f xs(xp.x, xp.y, xp.z);
        float sampleLambda = xp.w;
        float effPdf = bbPdf.w;

        Vec3f wi(0.0f);
        Vec3f contrib(0.0f);
        float tMax = 0.0f;
        Point3f sOrig(0.0f);
        float pHat =
            EvalGiSample(scene, gb, pix, xs, rawDiff, sampleLambda, &wi, &contrib, &tMax, &sOrig);
        if (pHat > 0.0f && effPdf > 1e-6f && isfinite(pHat)) {
            gi.loW[pix] = make_float4(rawDiff.x, rawDiff.y, rawDiff.z, 1.0f / effPdf);
            gi.targetPdf[pix] = pHat;
            gi.M[pix] = 1u;
            gi.valid[pix] = GiReservoirState::kHasSample;
        } else {
            gi.loW[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            gi.targetPdf[pix] = 0.0f;
            gi.M[pix] = 1u;
            gi.valid[pix] = GiReservoirState::kEmpty;
        }
        return;
    }

    if (gi.valid[pix] == GiReservoirState::kEmpty) {
        Vec3f bounceBeta(bbPdf.x, bbPdf.y, bbPdf.z);
        film.accumR[pix] = snap.snapR[pix] + signedDiff.x * bounceBeta.x;
        film.accumG[pix] = snap.snapG[pix] + signedDiff.y * bounceBeta.y;
        film.accumB[pix] = snap.snapB[pix] + signedDiff.z * bounceBeta.z;
        if (film.directR != nullptr) {
            Vec3f dirDiff(film.directR[pix] - snap.snapDirR[pix],
                          film.directG[pix] - snap.snapDirG[pix],
                          film.directB[pix] - snap.snapDirB[pix]);
            film.directR[pix] = snap.snapDirR[pix] + dirDiff.x * bounceBeta.x;
            film.directG[pix] = snap.snapDirG[pix] + dirDiff.y * bounceBeta.y;
            film.directB[pix] = snap.snapDirB[pix] + dirDiff.z * bounceBeta.z;
        }
        gi.loW[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        gi.targetPdf[pix] = 0.0f;
        gi.M[pix] = 1u;
        gi.valid[pix] = GiReservoirState::kEmpty;
        return;
    }

    gi.valid[pix] = GiReservoirState::kInvalid;
    gi.loW[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    gi.targetPdf[pix] = 0.0f;
    gi.M[pix] = 0u;
}

__global__ __launch_bounds__(128, 4) void RestirGiTemporalPrepKernel(
    DeviceSceneView scene, RenderTile tile, uint32_t width, uint32_t height, GpuCamera curCam,
    GpuCamera prevCam, PrimaryGBuffer::View gb, PrimaryGBuffer::View prevGb,
    const float* linearMotion, const float* objMotionX, const float* objMotionY,
    const uint32_t* hitSamples, GiReservoirBuffer::View curRes, GiReservoirBuffer::View prevRes,
    uint32_t* neighborPix, uint32_t* visMaskOut, ShadowRayQueue::View shadowQ) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;

    uint32_t lIdx = ly * tile.w + lx;
    uint32_t pix = (tile.y + ly) * width + (tile.x + lx);

    uint8_t gbV = gb.valid[pix];
    if ((gbV & kGbFlagGiValid) == 0u || (gbV & kGbFlagConverged) != 0u ||
        curRes.valid[pix] == GiReservoirState::kInvalid) {
        neighborPix[lIdx] = 0xFFFFFFFFu;
        visMaskOut[lIdx] = 0u;
        return;
    }

    float4 pe = gb.posErr[pix];
    Point3f xv(pe.x, pe.y, pe.z);
    Normal3f curNg = DecodeOctNormal(gb.octFrames[pix].x);
    float curRough = gb.albedoRoughU[pix].w;
    float curMetal = gb.metalCoatTime[pix].x;

    uint32_t prevPix = 0u;
    bool usedDynMotion = false;
    bool prevValid =
        ReprojectRestirPixel(curCam, prevCam, xv, pix, width, height, linearMotion, objMotionX,
                             objMotionY, hitSamples, &prevPix, &usedDynMotion);
    if (prevValid) {
        if ((prevGb.valid[prevPix] & kGbFlagGiValid) == 0u ||
            prevRes.valid[prevPix] == GiReservoirState::kInvalid) {
            prevValid = false;
        } else {
            Normal3f prevNg = DecodeOctNormal(prevGb.octFrames[prevPix].x);
            float prevRough = prevGb.albedoRoughU[prevPix].w;
            float prevMetal = prevGb.metalCoatTime[prevPix].x;
            float4 prevPe = prevGb.posErr[prevPix];
            Point3f xvPrev(prevPe.x, prevPe.y, prevPe.z);
            float depthCur = Length(xv - curCam.pos);
            float depthPrev = Length(xvPrev - prevCam.pos);
            float minDot = (curRough < 0.15f) ? 0.95f : 0.85f;
            float roughTol = fminf(0.25f, 0.05f + 0.5f * fminf(curRough, prevRough));
            if (Dot(curNg, prevNg) <= minDot || fabsf(curRough - prevRough) > roughTol ||
                fabsf(curMetal - prevMetal) > 0.25f) {
                prevValid = false;
            } else if (usedDynMotion) {
                if (fabsf(depthCur - depthPrev) >= 0.08f * fmaxf(1.0f, depthCur)) {
                    prevValid = false;
                }
            } else {
                float sceneDiag = ComputeSceneDiag(scene.worldBoundsInvDiag);
                if (Length(xv - xvPrev) >= 0.05f * sceneDiag) {
                    prevValid = false;
                }
            }
        }
    }

    if (!prevValid) {
        neighborPix[lIdx] = 0xFFFFFFFFu;
        visMaskOut[lIdx] = 0u;
        return;
    }

    neighborPix[lIdx] = prevPix;
    uint32_t mask = 0u;
    Vec3f tmpWi(0.0f);
    Vec3f tmpContrib(0.0f);
    float tmpTMax = 0.0f;
    Point3f tmpOrig(0.0f);

    float4 prevPe = prevGb.posErr[prevPix];
    Point3f xvPrev(prevPe.x, prevPe.y, prevPe.z);

    if (curRes.valid[pix] == GiReservoirState::kHasSample && curRes.loW[pix].w > 0.0f &&
        curRes.targetPdf[pix] > 0.0f) {
        float4 xpC = curRes.xsPad[pix];
        Point3f xsC(xpC.x, xpC.y, xpC.z);
        Normal3f nsC = DecodeOctNormal(curRes.nsOct[pix]);
        float jCurToPrev = ComputeGiShiftJacobian(xvPrev, xv, xsC, nsC);
        if (jCurToPrev > 0.0f) {
            float4 lwC = curRes.loW[pix];
            float pHatPrevC = EvalGiSample(scene, prevGb, prevPix, xsC, Vec3f(lwC.x, lwC.y, lwC.z),
                                           xpC.w, &tmpWi, &tmpContrib, &tmpTMax, &tmpOrig);
            if (pHatPrevC > 0.0f) {
                mask |= 1u;
                float prevTime = prevGb.metalCoatTime[prevPix].w;
                PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), lIdx * 2u + 0u,
                              prevTime);
            }
        }
    }

    if (prevRes.valid[prevPix] == GiReservoirState::kHasSample && prevRes.loW[prevPix].w > 0.0f &&
        prevRes.targetPdf[prevPix] > 0.0f) {
        float4 xpP = prevRes.xsPad[prevPix];
        Point3f xsP(xpP.x, xpP.y, xpP.z);
        Normal3f nsP = DecodeOctNormal(prevRes.nsOct[prevPix]);
        float jPrevToCur = ComputeGiShiftJacobian(xv, xvPrev, xsP, nsP);
        if (jPrevToCur > 0.0f) {
            float4 lwP = prevRes.loW[prevPix];
            float pHatCurP = EvalGiSample(scene, gb, pix, xsP, Vec3f(lwP.x, lwP.y, lwP.z), xpP.w,
                                          &tmpWi, &tmpContrib, &tmpTMax, &tmpOrig);
            if (pHatCurP > 0.0f) {
                mask |= 2u;
                float curTime = gb.metalCoatTime[pix].w;
                PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), lIdx * 2u + 1u,
                              curTime);
            }
        }
    }

    visMaskOut[lIdx] = mask;
}

__global__ __launch_bounds__(128, 4) void RestirGiTemporalCombineKernel(
    DeviceSceneView scene, RenderTile tile, uint32_t width, uint32_t sampleIdx,
    PrimaryGBuffer::View gb, PrimaryGBuffer::View prevGb, GiReservoirBuffer::View curRes,
    GiReservoirBuffer::View prevRes, GiReservoirBuffer::View outRes, const uint32_t* neighborPix,
    const uint32_t* visMaskIn, const uint8_t* occluded, uint32_t* shadowCount,
    uint32_t* shadowCursor) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx == 0u && ly == 0u) {
        *shadowCount = 0u;
        if (shadowCursor != nullptr) *shadowCursor = 0u;
    }
    if (lx >= tile.w || ly >= tile.h) return;

    uint32_t lIdx = ly * tile.w + lx;
    uint32_t pix = (tile.y + ly) * width + (tile.x + lx);

    uint8_t gbV = gb.valid[pix];
    if ((gbV & kGbFlagGiValid) == 0u || curRes.valid[pix] == GiReservoirState::kInvalid) {
        outRes.valid[pix] = GiReservoirState::kInvalid;
        outRes.loW[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        outRes.targetPdf[pix] = 0.0f;
        outRes.M[pix] = 0u;
        return;
    }
    if ((gbV & kGbFlagConverged) != 0u) {
        CopyGiReservoirSlot(prevRes, pix, outRes, pix);
        return;
    }

    uint32_t qPix = neighborPix[lIdx];
    if (qPix == 0xFFFFFFFFu) {
        CopyGiReservoirSlot(curRes, pix, outRes, pix);
        return;
    }

    uint32_t mC = curRes.M[pix];
    uint32_t mP = (prevRes.M[qPix] < kRestirGiMaxM) ? prevRes.M[qPix] : kRestirGiMaxM;
    float fMc = static_cast<float>(mC);
    float fMp = static_cast<float>(mP);

    float curTarget =
        (curRes.valid[pix] == GiReservoirState::kHasSample) ? curRes.targetPdf[pix] : 0.0f;
    float curW = (curRes.valid[pix] == GiReservoirState::kHasSample) ? curRes.loW[pix].w : 0.0f;
    float prevTarget =
        (prevRes.valid[qPix] == GiReservoirState::kHasSample) ? prevRes.targetPdf[qPix] : 0.0f;
    float prevW =
        (prevRes.valid[qPix] == GiReservoirState::kHasSample) ? prevRes.loW[qPix].w : 0.0f;

    float4 pe = gb.posErr[pix];
    Point3f xv(pe.x, pe.y, pe.z);
    float4 prevPe = prevGb.posErr[qPix];
    Point3f xvPrev(prevPe.x, prevPe.y, prevPe.z);

    Vec3f tmpWi(0.0f);
    Vec3f tmpContrib(0.0f);
    float tmpTMax = 0.0f;
    Point3f tmpOrig(0.0f);
    uint32_t mask = visMaskIn[lIdx];

    float pHatPrevVisC = 0.0f;
    float jCurToPrev = 0.0f;
    if (curW > 0.0f && curTarget > 0.0f && (mask & 1u) != 0u && occluded[lIdx * 2u + 0u] == 0u) {
        float4 xpC = curRes.xsPad[pix];
        Point3f xsC(xpC.x, xpC.y, xpC.z);
        Normal3f nsC = DecodeOctNormal(curRes.nsOct[pix]);
        jCurToPrev = ComputeGiShiftJacobian(xvPrev, xv, xsC, nsC);
        if (jCurToPrev > 0.0f) {
            float4 lwC = curRes.loW[pix];
            pHatPrevVisC = EvalGiSample(scene, prevGb, qPix, xsC, Vec3f(lwC.x, lwC.y, lwC.z), xpC.w,
                                        &tmpWi, &tmpContrib, &tmpTMax, &tmpOrig);
        }
    }

    float pHatCurVisP = 0.0f;
    float jPrevToCur = 0.0f;
    if (prevW > 0.0f && prevTarget > 0.0f && (mask & 2u) != 0u && occluded[lIdx * 2u + 1u] == 0u) {
        float4 xpP = prevRes.xsPad[qPix];
        Point3f xsP(xpP.x, xpP.y, xpP.z);
        Normal3f nsP = DecodeOctNormal(prevRes.nsOct[qPix]);
        jPrevToCur = ComputeGiShiftJacobian(xv, xvPrev, xsP, nsP);
        if (jPrevToCur > 0.0f) {
            float4 lwP = prevRes.loW[qPix];
            pHatCurVisP = EvalGiSample(scene, gb, pix, xsP, Vec3f(lwP.x, lwP.y, lwP.z), xpP.w,
                                       &tmpWi, &tmpContrib, &tmpTMax, &tmpOrig);
        }
    }

    float wC = 0.0f;
    if (curW > 0.0f && curTarget > 0.0f) {
        float denomC = fMc * curTarget + fMp * pHatPrevVisC * jCurToPrev;
        float misC = (denomC > 0.0f) ? ((fMc * curTarget) / denomC) : 0.0f;
        wC = misC * curTarget * curW;
    }

    float wP = 0.0f;
    if (prevW > 0.0f && prevTarget > 0.0f && pHatCurVisP > 0.0f && jPrevToCur > 0.0f) {
        float denomP = fMp * prevTarget + fMc * pHatCurVisP * jPrevToCur;
        float misP = (denomP > 0.0f) ? ((fMp * prevTarget) / denomP) : 0.0f;
        wP = misP * pHatCurVisP * jPrevToCur * prevW;
    }

    float wSum = wC + wP;
    float uSel = SobolSample1D(sampleIdx, 33u, HashCombine(pix, 0x85EBCA6Bu));
    bool pickPrev = (wSum > 0.0f && uSel * wSum < wP);
    float winTarget = pickPrev ? pHatCurVisP : curTarget;
    uint32_t mOut = (mC + mP < kRestirGiMaxM) ? (mC + mP) : kRestirGiMaxM;

    if (wSum <= 0.0f || winTarget <= 0.0f || !isfinite(wSum)) {
        outRes.valid[pix] = GiReservoirState::kEmpty;
        outRes.loW[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        outRes.targetPdf[pix] = 0.0f;
        outRes.M[pix] = mOut;
        return;
    }

    if (pickPrev) {
        outRes.xsPad[pix] = prevRes.xsPad[qPix];
        float4 lwP = prevRes.loW[qPix];
        outRes.loW[pix] = make_float4(lwP.x, lwP.y, lwP.z, wSum / winTarget);
        outRes.nsOct[pix] = prevRes.nsOct[qPix];
    } else {
        outRes.xsPad[pix] = curRes.xsPad[pix];
        float4 lwC = curRes.loW[pix];
        outRes.loW[pix] = make_float4(lwC.x, lwC.y, lwC.z, wSum / winTarget);
        outRes.nsOct[pix] = curRes.nsOct[pix];
    }
    outRes.targetPdf[pix] = winTarget;
    outRes.M[pix] = mOut;
    outRes.valid[pix] = GiReservoirState::kHasSample;
}

__global__ __launch_bounds__(128, 3) void RestirGiSpatialPrepKernel(
    DeviceSceneView scene, RenderTile tile, uint32_t width, uint32_t height, uint32_t sampleIdx,
    uint32_t passIdx, uint32_t spatialK, PrimaryGBuffer::View gb, GiReservoirBuffer::View inRes,
    uint32_t* neighborPix, uint32_t* visMaskOut, ShadowRayQueue::View shadowQ) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;

    uint32_t lIdx = ly * tile.w + lx;
    uint32_t pix = (tile.y + ly) * width + (tile.x + lx);

    uint8_t gbV = gb.valid[pix];
    if ((gbV & kGbFlagGiValid) == 0u || (gbV & kGbFlagConverged) != 0u ||
        inRes.valid[pix] == GiReservoirState::kInvalid) {
        visMaskOut[lIdx] = 0u;
        return;
    }

    float4 cPe = gb.posErr[pix];
    Point3f xv(cPe.x, cPe.y, cPe.z);
    Normal3f cNg = DecodeOctNormal(gb.octFrames[pix].x);
    float cRough = gb.albedoRoughU[pix].w;
    float4 cMc = gb.metalCoatTime[pix];
    float cMetal = cMc.x;
    float cRayTime = cMc.w;
    float sceneDiag = ComputeSceneDiag(scene.worldBoundsInvDiag);
    float distThresh = 0.08f * sceneDiag;
    float maxDim = static_cast<float>((width > height) ? width : height);
    float radius = fminf(24.0f, fmaxf(4.0f, 0.08f * maxDim));

    uint32_t K = (spatialK < kRestirMaxSpatialK) ? spatialK : kRestirMaxSpatialK;
    uint32_t qmcIdx = sampleIdx * 4u + passIdx;

    bool hasCenterSample = (inRes.valid[pix] == GiReservoirState::kHasSample &&
                            inRes.loW[pix].w > 0.0f && inRes.targetPdf[pix] > 0.0f);
    float4 xpC = inRes.xsPad[pix];
    Point3f xsC(xpC.x, xpC.y, xpC.z);
    Normal3f nsC = DecodeOctNormal(inRes.nsOct[pix]);
    float4 lwC = inRes.loW[pix];
    Vec3f loC(lwC.x, lwC.y, lwC.z);

    Vec3f tmpWi(0.0f);
    Vec3f tmpContrib(0.0f);
    float tmpTMax = 0.0f;
    Point3f tmpOrig(0.0f);

    uint32_t kAcc = 0u;
    uint32_t curVisMask = 0u;
    uint32_t neighVisMask = 0u;
    for (uint32_t k = 0u; k < K; ++k) {
        Vec2f uDisk = SobolSample2D(qmcIdx, 18u, HashCombine(pix, k * 0x9E3779B9u + 73u));
        float rad = radius * sqrtf(uDisk.x);
        float ang = 2.0f * kPi * uDisk.y;
        int32_t nx =
            static_cast<int32_t>(tile.x + lx) + static_cast<int32_t>(rintf(rad * cosf(ang)));
        int32_t ny =
            static_cast<int32_t>(tile.y + ly) + static_cast<int32_t>(rintf(rad * sinf(ang)));
        bool inTile =
            (nx >= static_cast<int32_t>(tile.x) && nx < static_cast<int32_t>(tile.x + tile.w) &&
             ny >= static_cast<int32_t>(tile.y) && ny < static_cast<int32_t>(tile.y + tile.h));

        uint32_t qPix =
            inTile ? (static_cast<uint32_t>(ny) * width + static_cast<uint32_t>(nx)) : pix;
        bool accept = inTile && (qPix != pix) && ((gb.valid[qPix] & kGbFlagGiValid) != 0u) &&
                      (inRes.valid[qPix] != GiReservoirState::kInvalid);
        Point3f xvQ(0.0f);
        if (accept) {
            float4 nPe = gb.posErr[qPix];
            xvQ = Point3f(nPe.x, nPe.y, nPe.z);
            Normal3f nNg = DecodeOctNormal(gb.octFrames[qPix].x);
            float nRough = gb.albedoRoughU[qPix].w;
            float nMetal = gb.metalCoatTime[qPix].x;
            float minDot = (cRough < 0.15f) ? 0.95f : 0.85f;
            float roughTol = fminf(0.25f, 0.05f + 0.5f * fminf(cRough, nRough));
            if (Dot(cNg, nNg) <= minDot || fabsf(cRough - nRough) > roughTol ||
                fabsf(cMetal - nMetal) > 0.25f || Length(xv - xvQ) >= distThresh) {
                accept = false;
            }
        }

        uint32_t nSlot = lIdx * K + k;
        neighborPix[nSlot] = accept ? qPix : 0xFFFFFFFFu;
        if (!accept) continue;

        ++kAcc;
        uint32_t visBase = nSlot * 2u;
        if (hasCenterSample) {
            float jCurToQ = ComputeGiShiftJacobian(xvQ, xv, xsC, nsC);
            if (jCurToQ > 0.0f) {
                float pHatQ = EvalGiSample(scene, gb, qPix, xsC, loC, xpC.w, &tmpWi, &tmpContrib,
                                           &tmpTMax, &tmpOrig);
                if (pHatQ > 0.0f) {
                    curVisMask |= (1u << k);
                    float nRayTime = gb.metalCoatTime[qPix].w;
                    PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), visBase + 0u,
                                  nRayTime);
                }
            }
        }
        if (inRes.valid[qPix] == GiReservoirState::kHasSample && inRes.loW[qPix].w > 0.0f &&
            inRes.targetPdf[qPix] > 0.0f && inRes.M[qPix] > 0u) {
            float4 xpQ = inRes.xsPad[qPix];
            Point3f xsQ(xpQ.x, xpQ.y, xpQ.z);
            Normal3f nsQ = DecodeOctNormal(inRes.nsOct[qPix]);
            float jQToCur = ComputeGiShiftJacobian(xv, xvQ, xsQ, nsQ);
            if (jQToCur > 0.0f) {
                float4 lwQ = inRes.loW[qPix];
                float pHatC = EvalGiSample(scene, gb, pix, xsQ, Vec3f(lwQ.x, lwQ.y, lwQ.z), xpQ.w,
                                           &tmpWi, &tmpContrib, &tmpTMax, &tmpOrig);
                if (pHatC > 0.0f) {
                    neighVisMask |= (1u << k);
                    PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), visBase + 1u,
                                  cRayTime);
                }
            }
        }
    }

    visMaskOut[lIdx] =
        (curVisMask & 0xFFu) | ((neighVisMask & 0xFFu) << 8u) | ((kAcc & 0xFFu) << 16u);
}

__global__ __launch_bounds__(128, 3) void RestirGiSpatialCombineKernel(
    DeviceSceneView scene, RenderTile tile, uint32_t width, uint32_t sampleIdx, uint32_t passIdx,
    uint32_t spatialK, PrimaryGBuffer::View gb, GiReservoirBuffer::View inRes,
    GiReservoirBuffer::View outRes, const uint32_t* neighborPix, const uint32_t* visMaskIn,
    const uint8_t* occluded, uint32_t* shadowCount, uint32_t* shadowCursor) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx == 0u && ly == 0u) {
        *shadowCount = 0u;
        if (shadowCursor != nullptr) *shadowCursor = 0u;
    }
    if (lx >= tile.w || ly >= tile.h) return;

    uint32_t lIdx = ly * tile.w + lx;
    uint32_t pix = (tile.y + ly) * width + (tile.x + lx);

    uint8_t gbV = gb.valid[pix];
    if ((gbV & kGbFlagGiValid) == 0u || inRes.valid[pix] == GiReservoirState::kInvalid) {
        outRes.valid[pix] = GiReservoirState::kInvalid;
        outRes.loW[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        outRes.targetPdf[pix] = 0.0f;
        outRes.M[pix] = 0u;
        return;
    }
    if ((gbV & kGbFlagConverged) != 0u) {
        CopyGiReservoirSlot(inRes, pix, outRes, pix);
        return;
    }

    uint32_t meta = visMaskIn[lIdx];
    uint32_t curVisMask = meta & 0xFFu;
    uint32_t neighVisMask = (meta >> 8u) & 0xFFu;
    uint32_t kAcc = (meta >> 16u) & 0xFFu;
    if (kAcc == 0u) {
        CopyGiReservoirSlot(inRes, pix, outRes, pix);
        return;
    }

    uint32_t K = (spatialK < kRestirMaxSpatialK) ? spatialK : kRestirMaxSpatialK;
    float fKAcc = static_cast<float>(kAcc);
    uint32_t mC = inRes.M[pix];
    float fMc = static_cast<float>((mC > 0u) ? mC : 1u);
    float fMcPerK = fMc / fKAcc;

    bool hasCenter = (inRes.valid[pix] == GiReservoirState::kHasSample && inRes.loW[pix].w > 0.0f &&
                      inRes.targetPdf[pix] > 0.0f);
    float curTarget = hasCenter ? inRes.targetPdf[pix] : 0.0f;
    float curW = hasCenter ? inRes.loW[pix].w : 0.0f;

    float4 cPe = gb.posErr[pix];
    Point3f xv(cPe.x, cPe.y, cPe.z);
    float4 xpC = inRes.xsPad[pix];
    Point3f xsC(xpC.x, xpC.y, xpC.z);
    Normal3f nsC = DecodeOctNormal(inRes.nsOct[pix]);
    float4 lwC = inRes.loW[pix];
    Vec3f loC(lwC.x, lwC.y, lwC.z);

    Vec3f tmpWi(0.0f);
    Vec3f tmpContrib(0.0f);
    float tmpTMax = 0.0f;
    Point3f tmpOrig(0.0f);

    float mCanonSum = 0.0f;
    uint32_t mSum = mC;
    for (uint32_t k = 0u; k < K; ++k) {
        uint32_t nSlot = lIdx * K + k;
        uint32_t qPix = neighborPix[nSlot];
        if (qPix == 0xFFFFFFFFu) continue;
        uint32_t mN = inRes.M[qPix];
        mSum += mN;
        if (hasCenter) {
            float pHatVisN = 0.0f;
            float jCurToQ = 0.0f;
            if ((curVisMask & (1u << k)) != 0u && occluded[nSlot * 2u + 0u] == 0u) {
                float4 nPe = gb.posErr[qPix];
                jCurToQ = ComputeGiShiftJacobian(Point3f(nPe.x, nPe.y, nPe.z), xv, xsC, nsC);
                if (jCurToQ > 0.0f) {
                    pHatVisN = EvalGiSample(scene, gb, qPix, xsC, loC, xpC.w, &tmpWi, &tmpContrib,
                                            &tmpTMax, &tmpOrig);
                }
            }
            float num = fMcPerK * curTarget;
            float denom = num + static_cast<float>(mN) * pHatVisN * jCurToQ;
            mCanonSum += (denom > 0.0f) ? (num / denom) : 0.0f;
        }
    }

    float wSum = hasCenter ? ((mCanonSum / fKAcc) * curTarget * curW) : 0.0f;
    uint32_t winSrcPix = pix;
    bool winIsCenter = true;
    float winTarget = curTarget;

    for (uint32_t k = 0u; k < K; ++k) {
        uint32_t nSlot = lIdx * K + k;
        uint32_t qPix = neighborPix[nSlot];
        if (qPix == 0xFFFFFFFFu) continue;
        if ((neighVisMask & (1u << k)) == 0u || occluded[nSlot * 2u + 1u] != 0u) continue;
        if (inRes.valid[qPix] != GiReservoirState::kHasSample || inRes.loW[qPix].w <= 0.0f ||
            inRes.targetPdf[qPix] <= 0.0f || inRes.M[qPix] == 0u) {
            continue;
        }
        float4 nPe = gb.posErr[qPix];
        Point3f xvQ(nPe.x, nPe.y, nPe.z);
        float4 xpQ = inRes.xsPad[qPix];
        Point3f xsQ(xpQ.x, xpQ.y, xpQ.z);
        Normal3f nsQ = DecodeOctNormal(inRes.nsOct[qPix]);
        float jQToCur = ComputeGiShiftJacobian(xv, xvQ, xsQ, nsQ);
        if (jQToCur <= 0.0f) continue;

        float4 lwQ = inRes.loW[qPix];
        float pHatVisC = EvalGiSample(scene, gb, pix, xsQ, Vec3f(lwQ.x, lwQ.y, lwQ.z), xpQ.w,
                                      &tmpWi, &tmpContrib, &tmpTMax, &tmpOrig);
        if (pHatVisC > 0.0f) {
            float fMn = static_cast<float>(inRes.M[qPix]);
            float numN = fMn * inRes.targetPdf[qPix];
            float denom = numN + fMcPerK * pHatVisC * jQToCur;
            float misK = (denom > 0.0f) ? (numN / (fKAcc * denom)) : 0.0f;
            float wK = misK * pHatVisC * jQToCur * lwQ.w;
            if (wK > 0.0f && isfinite(wK)) {
                wSum += wK;
                float uSel = SobolSample1D(sampleIdx * 4u + passIdx, 40u + (k & 7u),
                                           HashCombine(pix, k * 0x85EBCA6Bu + 0x9E3779B9u));
                if (uSel * wSum < wK) {
                    winSrcPix = qPix;
                    winIsCenter = false;
                    winTarget = pHatVisC;
                }
            }
        }
    }

    uint32_t mOut = (mSum < kRestirGiMaxM) ? mSum : kRestirGiMaxM;
    if (wSum <= 0.0f || winTarget <= 0.0f || !isfinite(wSum) || (winIsCenter && !hasCenter)) {
        outRes.valid[pix] = GiReservoirState::kEmpty;
        outRes.loW[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        outRes.targetPdf[pix] = 0.0f;
        outRes.M[pix] = mOut;
        return;
    }

    outRes.xsPad[pix] = inRes.xsPad[winSrcPix];
    float4 lwW = inRes.loW[winSrcPix];
    outRes.loW[pix] = make_float4(lwW.x, lwW.y, lwW.z, wSum / winTarget);
    outRes.nsOct[pix] = inRes.nsOct[winSrcPix];
    outRes.targetPdf[pix] = winTarget;
    outRes.M[pix] = mOut;
    outRes.valid[pix] = GiReservoirState::kHasSample;
}

__global__ __launch_bounds__(128, 4) void RestirGiApplyKernel(
    DeviceSceneView scene, RenderTile tile, uint32_t width, uint32_t sampleIdx, float indirectClamp,
    PrimaryGBuffer::View gb, GiReservoirBuffer::View res, FilmBuffer::View film) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;
    uint32_t pix = (tile.y + ly) * width + (tile.x + lx);

    uint8_t gbV = gb.valid[pix];
    if ((gbV & kGbFlagGiValid) == 0u || (gbV & kGbFlagConverged) != 0u) return;
    float4 lw = res.loW[pix];
    if (res.valid[pix] != GiReservoirState::kHasSample || lw.w <= 0.0f) return;

    float4 xp = res.xsPad[pix];
    Point3f xs(xp.x, xp.y, xp.z);
    Vec3f lo(lw.x, lw.y, lw.z);
    Vec3f wi(0.0f);
    Vec3f contrib(0.0f);
    float tMax = 0.0f;
    Point3f sOrig(0.0f);
    float pHat = EvalGiSample(scene, gb, pix, xs, lo, xp.w, &wi, &contrib, &tMax, &sOrig);
    if (pHat <= 0.0f) return;

    float4 bl = gb.betaLambda[pix];
    Vec3f beta(bl.x, bl.y, bl.z);
    if (bl.w != 0.0f) {
        float bw = (gb.betaW != nullptr) ? gb.betaW[pix] : bl.x;
        float avgBeta = MeanActive4(make_float4(bl.x, bl.y, bl.z, bw), bl.w);
        beta = Vec3f(avgBeta);
    }
    Vec3f ld = beta * contrib * lw.w;
    if (scene.mediumCount > 0u) {
        uint32_t alphaHash = HashCombine(pix, HashCombine(sampleIdx, 0xA24BAED4u));
        float rayTime = gb.metalCoatTime[pix].w;
        Vec3f tr = EvaluateMediaTransmittance(scene.media, scene.mediumCount, scene.volumeRes,
                                              Ray(sOrig, wi, tMax), alphaHash, rayTime);
        ld *= tr;
    }
    if (IsFinite(ld) && (Luminance(ld) > 0.0f || MaxComponent(ld) > 0.0f)) {
        ld = ClampRadiance(ld, indirectClamp);
        AddFilmRadiance(film, pix, ld, false);
    }
}

__global__ __launch_bounds__(256, 4) void InitGuidingPathBufferKernel(FilmBuffer::View film,
                                                                      GuidingPathBuffer::View gp,
                                                                      uint32_t tilePixels) {
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t localPix = blockIdx.x * blockDim.x + threadIdx.x; localPix < tilePixels;
         localPix += stride) {
        uint32_t lx = localPix % gp.tileW;
        uint32_t ly = localPix / gp.tileW;
        uint32_t pix = (gp.tileY + ly) * gp.frameWidth + (gp.tileX + lx);
        gp.prevFilmLum[localPix] =
            Luminance(Vec3f(film.accumR[pix], film.accumG[pix], film.accumB[pix]));
        for (uint32_t d = 0u; d < kGuidingMaxTrainDepth; ++d) {
            size_t slot = static_cast<size_t>(d) * gp.capacity + localPix;
            gp.cellKey[slot] = 0u;
            gp.betaNextLum[slot] = 0.0f;
            gp.depthDeltaLum[slot] = 0.0f;
        }
        gp.depthDeltaLum[static_cast<size_t>(kGuidingMaxTrainDepth) * gp.capacity + localPix] =
            0.0f;
    }
}

__global__ __launch_bounds__(256, 4) void SnapshotGuidingDepthLumKernel(FilmBuffer::View film,
                                                                        GuidingPathBuffer::View gp,
                                                                        uint32_t depth,
                                                                        uint32_t tilePixels) {
    uint32_t dSlot = (depth < kGuidingMaxTrainDepth) ? depth : kGuidingMaxTrainDepth;
    size_t rowOff = static_cast<size_t>(dSlot) * gp.capacity;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t localPix = blockIdx.x * blockDim.x + threadIdx.x; localPix < tilePixels;
         localPix += stride) {
        uint32_t lx = localPix % gp.tileW;
        uint32_t ly = localPix / gp.tileW;
        uint32_t pix = (gp.tileY + ly) * gp.frameWidth + (gp.tileX + lx);
        float curLum = Luminance(Vec3f(film.accumR[pix], film.accumG[pix], film.accumB[pix]));
        float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
        float delta =
            (fabsf(fw) > 1e-4f) ? fmaxf(0.0f, (curLum - gp.prevFilmLum[localPix]) / fw) : 0.0f;
        gp.prevFilmLum[localPix] = curLum;
        gp.depthDeltaLum[rowOff + localPix] += delta;
    }
}

__global__ __launch_bounds__(128, 4) void CommitGuidingPathsKernel(GuidingCell* cells,
                                                                   GuidingPathBuffer::View gp,
                                                                   uint32_t tilePixels) {
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t localPix = blockIdx.x * blockDim.x + threadIdx.x; localPix < tilePixels;
         localPix += stride) {
        float suffixLum = 0.0f;
        for (int d = static_cast<int>(kGuidingMaxTrainDepth) - 1; d >= 0; --d) {
            suffixLum += gp.depthDeltaLum[static_cast<size_t>(d + 1) * gp.capacity + localPix];
            size_t vIdx = static_cast<size_t>(d) * gp.capacity + localPix;
            uint32_t key = gp.cellKey[vIdx];
            float bNext = gp.betaNextLum[vIdx];
            if (key != 0u && bNext > 1e-6f && suffixLum > 1e-6f) {
                uint32_t slot = ClaimOrFindGuidingCell(cells, key, gp.hashBase[vIdx]);
                if (slot != kGuidingInvalidCell) {
                    Vec3f wi = DecodeOctUnit(gp.wiOct[vIdx]);
                    RecordGuidingSampleAtomic(cells, slot, wi, suffixLum / bNext);
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 4) void FinalizeGuidingGridKernel(GuidingCell* cells,
                                                                    uint32_t cellCount) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cellCount) return;
    FinalizeGuidingCellStats(&cells[i]);
}

void LaunchPrepareRestirGBuffer(RenderTile tile, uint32_t width, bool preserveConverged,
                                const uint8_t* pixelConverged, PrimaryGBuffer::View curGb,
                                PrimaryGBuffer::View prevGb, DiReservoirBuffer::View prevRes,
                                DiReservoirBuffer::View curRes, GiReservoirBuffer::View curGiCap,
                                bool clearDi, bool clearGi, cudaStream_t stream) {
    dim3 blk(16, 8);
    dim3 grid((tile.w + blk.x - 1u) / blk.x, (tile.h + blk.y - 1u) / blk.y);
    PrepareRestirGBufferKernel<<<grid, blk, 0, stream>>>(tile, width, preserveConverged,
                                                         pixelConverged, curGb, prevGb, prevRes,
                                                         curRes, curGiCap, clearDi, clearGi);
    CUDA_CHECK_LAST();
}

void LaunchCopyGBufferTile(RenderTile tile, uint32_t width, PrimaryGBuffer::View srcGb,
                           PrimaryGBuffer::View dstGb, cudaStream_t stream) {
    dim3 blk(16, 8);
    dim3 grid((tile.w + blk.x - 1u) / blk.x, (tile.h + blk.y - 1u) / blk.y);
    CopyGBufferTileKernel<<<grid, blk, 0, stream>>>(tile, width, srcGb, dstGb);
    CUDA_CHECK_LAST();
}

void LaunchCopyGiReservoirTile(RenderTile tile, uint32_t width, GiReservoirBuffer::View src,
                               GiReservoirBuffer::View dst, cudaStream_t stream) {
    dim3 blk(16, 8);
    dim3 grid((tile.w + blk.x - 1u) / blk.x, (tile.h + blk.y - 1u) / blk.y);
    CopyGiReservoirTileKernel<<<grid, blk, 0, stream>>>(tile, width, src, dst);
    CUDA_CHECK_LAST();
}

void LaunchReSTIRInitialCandidates(uint32_t grid, DeviceSceneView scene,
                                   PrimaryGBuffer::View restirGb, uint32_t pixelCount,
                                   uint32_t sampleIdx, uint32_t numCandidates,
                                   DiReservoirBuffer::View resOut, ShadowRayQueue::View shadowQ,
                                   cudaStream_t stream) {
    ReSTIRInitialCandidatesKernel<<<grid, kBlockSize, 0, stream>>>(
        scene, restirGb, pixelCount, sampleIdx, numCandidates, resOut, shadowQ);
    CUDA_CHECK_LAST();
}

void LaunchReSTIRApplyInitialVis(uint32_t grid, PrimaryGBuffer::View restirGb,
                                 DiReservoirBuffer::View res, uint32_t pixelCount,
                                 const uint8_t* occluded, uint32_t* shadowCount,
                                 uint32_t* shadowCursor, cudaStream_t stream) {
    ReSTIRApplyInitialVisKernel<<<grid, kBlockSize, 0, stream>>>(
        restirGb, res, pixelCount, occluded, shadowCount, shadowCursor);
    CUDA_CHECK_LAST();
}

void LaunchReSTIRTemporalPrep(uint32_t grid, DeviceSceneView scene, const GpuCamera& curCam,
                              const GpuCamera& prevCam, uint32_t width, uint32_t height,
                              PrimaryGBuffer::View curGb, PrimaryGBuffer::View prevGb,
                              const float* linearMotion, const float* motionX, const float* motionY,
                              const uint32_t* hitSamples, DiReservoirBuffer::View curRes,
                              DiReservoirBuffer::View prevRes, uint32_t* neighborPixOut,
                              uint32_t* visMaskOut, ShadowRayQueue::View shadowQ,
                              cudaStream_t stream) {
    ReSTIRTemporalPrepKernel<<<grid, kBlockSize, 0, stream>>>(
        scene, curCam, prevCam, width, height, curGb, prevGb, linearMotion, motionX, motionY,
        hitSamples, curRes, prevRes, neighborPixOut, visMaskOut, shadowQ);
    CUDA_CHECK_LAST();
}

void LaunchReSTIRTemporalCombine(uint32_t grid, DeviceSceneView scene, uint32_t pixelCount,
                                 uint32_t sampleIdx, PrimaryGBuffer::View curGb,
                                 PrimaryGBuffer::View prevGb, DiReservoirBuffer::View curRes,
                                 DiReservoirBuffer::View prevRes, DiReservoirBuffer::View outRes,
                                 const uint32_t* neighborPix, const uint32_t* visMask,
                                 const uint8_t* occluded, uint32_t* shadowCount,
                                 uint32_t* shadowCursor, cudaStream_t stream) {
    ReSTIRTemporalCombineKernel<<<grid, kBlockSize, 0, stream>>>(
        scene, pixelCount, sampleIdx, curGb, prevGb, curRes, prevRes, outRes, neighborPix, visMask,
        occluded, shadowCount, shadowCursor);
    CUDA_CHECK_LAST();
}

void LaunchReSTIRSpatialPrep(uint32_t grid, DeviceSceneView scene, const GpuCamera& curCam,
                             uint32_t width, uint32_t height, uint32_t sampleIdx, uint32_t passIdx,
                             uint32_t spatialK, PrimaryGBuffer::View gb,
                             DiReservoirBuffer::View inRes, uint32_t* neighborPixOut,
                             uint32_t* visMaskOut, ShadowRayQueue::View shadowQ,
                             cudaStream_t stream) {
    ReSTIRSpatialPrepKernel<<<grid, kBlockSize, 0, stream>>>(
        scene, curCam, width, height, sampleIdx, passIdx, spatialK, gb, inRes, neighborPixOut,
        visMaskOut, shadowQ);
    CUDA_CHECK_LAST();
}

void LaunchReSTIRSpatialCombine(uint32_t grid, DeviceSceneView scene, uint32_t pixelCount,
                                uint32_t sampleIdx, uint32_t passIdx, uint32_t spatialK,
                                PrimaryGBuffer::View gb, DiReservoirBuffer::View inRes,
                                DiReservoirBuffer::View outRes, const uint32_t* neighborPix,
                                const uint32_t* visMask, const uint8_t* occluded,
                                uint32_t* shadowCount, uint32_t* shadowCursor,
                                cudaStream_t stream) {
    ReSTIRSpatialCombineKernel<<<grid, kBlockSize, 0, stream>>>(
        scene, pixelCount, sampleIdx, passIdx, spatialK, gb, inRes, outRes, neighborPix, visMask,
        occluded, shadowCount, shadowCursor);
    CUDA_CHECK_LAST();
}

void LaunchReSTIRSpatialResolveAndShade(uint32_t grid, DeviceSceneView scene, uint32_t pixelCount,
                                        uint32_t sampleIdx, PrimaryGBuffer::View gb,
                                        DiReservoirBuffer::View finalRes, FilmBuffer::View film,
                                        cudaStream_t stream) {
    ReSTIRSpatialResolveAndShadeKernel<<<grid, kBlockSize, 0, stream>>>(
        scene, pixelCount, sampleIdx, gb, finalRes, film);
    CUDA_CHECK_LAST();
}

void LaunchUpdateAdaptiveVariance(FilmBuffer::View film, RenderTile tile, uint32_t minSpp,
                                  float threshold, cudaStream_t stream) {
    dim3 blk(16, 8);
    dim3 grid((tile.w + blk.x - 1u) / blk.x, (tile.h + blk.y - 1u) / blk.y);
    UpdateAdaptiveVarianceKernel<<<grid, blk, 0, stream>>>(film, tile, minSpp, threshold);
    CUDA_CHECK_LAST();
}

void LaunchSnapshotFilmForGi(FilmBuffer::View film, GiSnapshotBuffer::View snap, RenderTile tile,
                             uint32_t frameWidth, cudaStream_t stream) {
    dim3 blk(16, 8);
    dim3 grid((tile.w + blk.x - 1u) / blk.x, (tile.h + blk.y - 1u) / blk.y);
    SnapshotFilmForGiKernel<<<grid, blk, 0, stream>>>(film, snap, tile, frameWidth);
    CUDA_CHECK_LAST();
}

void LaunchCaptureRestirGiSecondary(uint32_t grid, DeviceSceneView scene,
                                    MaterialEvalQueue::View matQ, GiReservoirBuffer::View giCur,
                                    bool hasMedia, bool specularRoughCheck, cudaStream_t stream) {
    CaptureRestirGiSecondaryKernel<<<grid, kBlockSize, 0, stream>>>(scene, matQ, giCur, hasMedia,
                                                                    specularRoughCheck);
    CUDA_CHECK_LAST();
}

void LaunchHarvestRestirGiSample(DeviceSceneView scene, RenderTile tile, uint32_t frameWidth,
                                 FilmBuffer::View film, PrimaryGBuffer::View curGb,
                                 GiSnapshotBuffer::View snap, GiReservoirBuffer::View giCur,
                                 cudaStream_t stream) {
    dim3 blk(16, 8);
    dim3 grid((tile.w + blk.x - 1u) / blk.x, (tile.h + blk.y - 1u) / blk.y);
    HarvestRestirGiSampleKernel<<<grid, blk, 0, stream>>>(scene, tile, frameWidth, film, curGb,
                                                          snap, giCur);
    CUDA_CHECK_LAST();
}

void LaunchRestirGiTemporalPrep(DeviceSceneView scene, RenderTile tile, uint32_t frameWidth,
                                uint32_t frameHeight, const GpuCamera& curCam,
                                const GpuCamera& prevCam, PrimaryGBuffer::View curGb,
                                PrimaryGBuffer::View prevGb, const float* linearMotion,
                                const float* motionX, const float* motionY,
                                const uint32_t* hitSamples, GiReservoirBuffer::View curRes,
                                GiReservoirBuffer::View prevRes, uint32_t* neighborPixOut,
                                uint32_t* visMaskOut, ShadowRayQueue::View shadowQ,
                                cudaStream_t stream) {
    dim3 blk(16, 8);
    dim3 grid((tile.w + blk.x - 1u) / blk.x, (tile.h + blk.y - 1u) / blk.y);
    RestirGiTemporalPrepKernel<<<grid, blk, 0, stream>>>(
        scene, tile, frameWidth, frameHeight, curCam, prevCam, curGb, prevGb, linearMotion, motionX,
        motionY, hitSamples, curRes, prevRes, neighborPixOut, visMaskOut, shadowQ);
    CUDA_CHECK_LAST();
}

void LaunchRestirGiTemporalCombine(DeviceSceneView scene, RenderTile tile, uint32_t frameWidth,
                                   uint32_t sampleIdx, PrimaryGBuffer::View curGb,
                                   PrimaryGBuffer::View prevGb, GiReservoirBuffer::View curRes,
                                   GiReservoirBuffer::View prevRes, GiReservoirBuffer::View outRes,
                                   const uint32_t* neighborPix, const uint32_t* visMask,
                                   const uint8_t* occluded, uint32_t* shadowCount,
                                   uint32_t* shadowCursor, cudaStream_t stream) {
    dim3 blk(16, 8);
    dim3 grid((tile.w + blk.x - 1u) / blk.x, (tile.h + blk.y - 1u) / blk.y);
    RestirGiTemporalCombineKernel<<<grid, blk, 0, stream>>>(
        scene, tile, frameWidth, sampleIdx, curGb, prevGb, curRes, prevRes, outRes, neighborPix,
        visMask, occluded, shadowCount, shadowCursor);
    CUDA_CHECK_LAST();
}

void LaunchRestirGiSpatialPrep(DeviceSceneView scene, RenderTile tile, uint32_t frameWidth,
                               uint32_t frameHeight, uint32_t sampleIdx, uint32_t passIdx,
                               uint32_t spatialK, PrimaryGBuffer::View gb,
                               GiReservoirBuffer::View inRes, uint32_t* neighborPixOut,
                               uint32_t* visMaskOut, ShadowRayQueue::View shadowQ,
                               cudaStream_t stream) {
    dim3 blk(16, 8);
    dim3 grid((tile.w + blk.x - 1u) / blk.x, (tile.h + blk.y - 1u) / blk.y);
    RestirGiSpatialPrepKernel<<<grid, blk, 0, stream>>>(scene, tile, frameWidth, frameHeight,
                                                        sampleIdx, passIdx, spatialK, gb, inRes,
                                                        neighborPixOut, visMaskOut, shadowQ);
    CUDA_CHECK_LAST();
}

void LaunchRestirGiSpatialCombine(DeviceSceneView scene, RenderTile tile, uint32_t frameWidth,
                                  uint32_t sampleIdx, uint32_t passIdx, uint32_t spatialK,
                                  PrimaryGBuffer::View gb, GiReservoirBuffer::View inRes,
                                  GiReservoirBuffer::View outRes, const uint32_t* neighborPix,
                                  const uint32_t* visMask, const uint8_t* occluded,
                                  uint32_t* shadowCount, uint32_t* shadowCursor,
                                  cudaStream_t stream) {
    dim3 blk(16, 8);
    dim3 grid((tile.w + blk.x - 1u) / blk.x, (tile.h + blk.y - 1u) / blk.y);
    RestirGiSpatialCombineKernel<<<grid, blk, 0, stream>>>(
        scene, tile, frameWidth, sampleIdx, passIdx, spatialK, gb, inRes, outRes, neighborPix,
        visMask, occluded, shadowCount, shadowCursor);
    CUDA_CHECK_LAST();
}

void LaunchRestirGiApply(DeviceSceneView scene, RenderTile tile, uint32_t frameWidth,
                         uint32_t sampleIdx, float indirectClamp, PrimaryGBuffer::View gb,
                         GiReservoirBuffer::View finalRes, FilmBuffer::View film,
                         cudaStream_t stream) {
    dim3 blk(16, 8);
    dim3 grid((tile.w + blk.x - 1u) / blk.x, (tile.h + blk.y - 1u) / blk.y);
    RestirGiApplyKernel<<<grid, blk, 0, stream>>>(scene, tile, frameWidth, sampleIdx, indirectClamp,
                                                  gb, finalRes, film);
    CUDA_CHECK_LAST();
}

void LaunchInitGuidingPathBuffer(uint32_t sortGrid, FilmBuffer::View film,
                                 GuidingPathBuffer::View paths, uint32_t tilePixels,
                                 cudaStream_t stream) {
    InitGuidingPathBufferKernel<<<sortGrid, 256, 0, stream>>>(film, paths, tilePixels);
    CUDA_CHECK_LAST();
}

void LaunchSnapshotGuidingDepthLum(uint32_t sortGrid, FilmBuffer::View film,
                                   GuidingPathBuffer::View paths, uint32_t depth,
                                   uint32_t tilePixels, cudaStream_t stream) {
    SnapshotGuidingDepthLumKernel<<<sortGrid, 256, 0, stream>>>(film, paths, depth, tilePixels);
    CUDA_CHECK_LAST();
}

void LaunchCommitGuidingPaths(uint32_t grid, GuidingCell* cells, GuidingPathBuffer::View paths,
                              uint32_t tilePixels, cudaStream_t stream) {
    CommitGuidingPathsKernel<<<grid, 128, 0, stream>>>(cells, paths, tilePixels);
    CUDA_CHECK_LAST();
}

void LaunchFinalizeGuidingGrid(GuidingCell* cells, uint32_t cellCount, cudaStream_t stream) {
    uint32_t gGrid = (cellCount + 255u) / 256u;
    FinalizeGuidingGridKernel<<<gGrid, 256, 0, stream>>>(cells, cellCount);
    CUDA_CHECK_LAST();
}

} // namespace kernels
} // namespace pbrt
