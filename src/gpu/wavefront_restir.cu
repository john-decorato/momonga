#include "gpu/path_guiding.cuh"
#include "gpu/restir_di.cuh"
#include "gpu/restir_gi.cuh"
#include "gpu/wavefront_closure.cuh"
#include "gpu/wavefront_common.cuh"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "media/medium.cuh"
#include "sampling/sampler.cuh"
#include "spectral/spectral_eval.cuh"

namespace pbrt {
namespace kernels {

PBRT_D void CopyPrimaryGBufferPixel(PrimaryGBuffer::View src, uint32_t sPix,
                                    PrimaryGBuffer::View dst, uint32_t dPix,
                                    uint8_t validOverride) {
    dst.valid[dPix] = validOverride;
    if ((validOverride & (kGbFlagDiValid | kGbFlagGiValid)) == 0u) return;
    dst.posErr[dPix] = src.posErr[sPix];
    dst.octFrames[dPix] = src.octFrames[sPix];
    dst.betaLambda[dPix] = src.betaLambda[sPix];
    dst.meta[dPix] = src.meta[sPix];
    if (dst.betaW != nullptr && src.betaW != nullptr) dst.betaW[dPix] = src.betaW[sPix];
    if (dst.topMedMatId != nullptr && src.topMedMatId != nullptr) {
        dst.topMedMatId[dPix] = src.topMedMatId[sPix];
    }
    if (src.closures != nullptr && dst.closures != nullptr) {
        StoreClosureActiveContigDev(&dst.closures[dPix], &src.closures[sPix]);
    }
}

PBRT_D void CopyDiReservoirSlot(DiReservoirBuffer::View src, uint32_t sIdx,
                                DiReservoirBuffer::View dst, uint32_t dIdx) {
    dst.lightTypeAndIdx[dIdx] = src.lightTypeAndIdx[sIdx];
    dst.sampleUV[dIdx] = src.sampleUV[sIdx];
    dst.weightSum[dIdx] = src.weightSum[sIdx];
    dst.targetPdf[dIdx] = src.targetPdf[sIdx];
    dst.M[dIdx] = src.M[sIdx];
}

PBRT_D void ZeroDiReservoirSlot(DiReservoirBuffer::View dst, uint32_t dIdx, uint32_t m = 0u) {
    dst.lightTypeAndIdx[dIdx] = 0u;
    dst.sampleUV[dIdx] = make_float2(0.0f, 0.0f);
    dst.weightSum[dIdx] = 0.0f;
    dst.targetPdf[dIdx] = 0.0f;
    dst.M[dIdx] = m;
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

PBRT_D void ZeroGiReservoirSlot(GiReservoirBuffer::View dst, uint32_t dIdx,
                                GiReservoirState state = GiReservoirState::kInvalid,
                                uint32_t m = 0u) {
    dst.valid[dIdx] = state;
    dst.loW[dIdx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    dst.targetPdf[dIdx] = 0.0f;
    dst.M[dIdx] = m;
}

PBRT_D uint32_t PackSpatialVisMask(uint32_t curVisMask, uint32_t neighVisMask, uint32_t kAcc) {
    return (curVisMask & 0xFFu) | ((neighVisMask & 0xFFu) << 8u) | ((kAcc & 0xFFu) << 16u);
}

PBRT_D void UnpackSpatialVisMask(uint32_t meta, uint32_t* curVisMask, uint32_t* neighVisMask,
                                 uint32_t* kAcc) {
    *curVisMask = meta & 0xFFu;
    *neighVisMask = (meta >> 8u) & 0xFFu;
    *kAcc = (meta >> 16u) & 0xFFu;
}

template <bool kClampToBounds>
PBRT_D bool SampleSpatialDiskNeighbor(uint32_t qmcIdx, QmcDim2D dim, uint32_t hashSeed, uint32_t cx,
                                      uint32_t cy, float radius, uint32_t minX, uint32_t maxX,
                                      uint32_t minY, uint32_t maxY, uint32_t frameWidth,
                                      uint32_t* outPix) {
    Vec2f uDisk = SobolSample2D(qmcIdx, dim, hashSeed);
    float rad = radius * sqrtf(uDisk.x);
    float ang = 2.0f * kPi * uDisk.y;
    int32_t nx = static_cast<int32_t>(cx) + static_cast<int32_t>(rintf(rad * cosf(ang)));
    int32_t ny = static_cast<int32_t>(cy) + static_cast<int32_t>(rintf(rad * sinf(ang)));
    if constexpr (kClampToBounds) {
        if (nx < static_cast<int32_t>(minX)) nx = static_cast<int32_t>(minX);
        if (ny < static_cast<int32_t>(minY)) ny = static_cast<int32_t>(minY);
        if (nx >= static_cast<int32_t>(maxX)) nx = static_cast<int32_t>(maxX) - 1;
        if (ny >= static_cast<int32_t>(maxY)) ny = static_cast<int32_t>(maxY) - 1;
        *outPix = static_cast<uint32_t>(ny) * frameWidth + static_cast<uint32_t>(nx);
        return true;
    } else {
        if (nx < static_cast<int32_t>(minX) || nx >= static_cast<int32_t>(maxX) ||
            ny < static_cast<int32_t>(minY) || ny >= static_cast<int32_t>(maxY)) {
            *outPix = cy * frameWidth + cx;
            return false;
        }
        *outPix = static_cast<uint32_t>(ny) * frameWidth + static_cast<uint32_t>(nx);
        return true;
    }
}

struct RestirDiReusePolicy {
    using ResView = DiReservoirBuffer::View;
    static constexpr uint8_t kGbValidFlag = kGbFlagDiValid;
    static constexpr bool kClampDiskToBounds = true;
    static constexpr uint32_t kMaxTemporalM = kRestirMaxTemporalM;
    static constexpr uint32_t kMaxSpatialM = kRestirMaxTemporalM * 4u;
    static constexpr QmcDim1D kTemporalSelDim = QmcRestirDims::kDiTemporalSel;
    static constexpr uint32_t kTemporalSelSalt = 0x5BF03635u;
    static constexpr QmcDim2D kSpatialDiskDim = QmcRestirDims::kDiSpatialDisk;
    static constexpr uint32_t kSpatialDiskMul = 0x9E3779B9u;
    static constexpr uint32_t kSpatialDiskAdd = 0x94D049BBu;
    PBRT_D static constexpr QmcDim1D SpatialSelDim(uint32_t k) {
        return QmcRestirDims::DiSpatialSel(k);
    }
    static constexpr uint32_t kSpatialSelMul = 0x9E3779B9u;
    static constexpr uint32_t kSpatialSelAdd = 0xD1B54A35u;

    PBRT_D static bool IsPixelValid(uint8_t gbV, const ResView&, uint32_t) {
        return (gbV & kGbValidFlag) != 0u;
    }

    PBRT_D static bool HasValidSample(const ResView& res, uint32_t idx, bool requireTargetAndM) {
        if (res.weightSum[idx] <= 0.0f || res.lightTypeAndIdx[idx] == 0u) return false;
        return !requireTargetAndM || (res.targetPdf[idx] > 0.0f && res.M[idx] > 0u);
    }

    PBRT_D static float TargetPdf(const ResView& res, uint32_t idx) { return res.targetPdf[idx]; }
    PBRT_D static float WeightSum(const ResView& res, uint32_t idx) { return res.weightSum[idx]; }

    PBRT_D static uint32_t ClampTemporalOutM(uint32_t mSum) { return mSum; }
    PBRT_D static uint32_t ClampSpatialOutM(uint32_t mSum) {
        return (mSum < kMaxSpatialM) ? mSum : kMaxSpatialM;
    }

    PBRT_D static void CopySlot(const ResView& src, uint32_t sIdx, ResView dst, uint32_t dIdx) {
        CopyDiReservoirSlot(src, sIdx, dst, dIdx);
    }

    PBRT_D static void CopyConvergedTemporal(const ResView& curRes, const ResView&, ResView outRes,
                                             uint32_t pix) {
        CopyDiReservoirSlot(curRes, pix, outRes, pix);
    }

    PBRT_D static void ZeroInvalid(ResView dst, uint32_t idx) { ZeroDiReservoirSlot(dst, idx, 0u); }
    PBRT_D static void ZeroEmpty(ResView dst, uint32_t idx, uint32_t mOut) {
        ZeroDiReservoirSlot(dst, idx, mOut);
    }

    PBRT_D static void WriteWinner(const ResView& src, uint32_t srcIdx, ResView dst,
                                   uint32_t dstIdx, float wSum, float winTarget, uint32_t mOut) {
        uint32_t winLight = src.lightTypeAndIdx[srcIdx];
        if (wSum <= 0.0f || winTarget <= 0.0f || winLight == 0u) {
            ZeroDiReservoirSlot(dst, dstIdx, mOut);
            return;
        }
        dst.lightTypeAndIdx[dstIdx] = winLight;
        dst.sampleUV[dstIdx] = src.sampleUV[srcIdx];
        dst.weightSum[dstIdx] = wSum / winTarget;
        dst.targetPdf[dstIdx] = winTarget;
        dst.M[dstIdx] = mOut;
    }

    PBRT_D static bool AcceptTemporalNeighbor(const DeviceSceneView& scene, const GpuCamera& curCam,
                                              const GpuCamera& prevCam,
                                              const PrimaryGBuffer::View& gb, uint32_t pix,
                                              const Point3f& p, const Normal3f& curNg,
                                              const PrimaryGBuffer::View& prevGb, uint32_t prevPix,
                                              const ResView&, bool usedDynMotion) {
        if ((prevGb.valid[prevPix] & kGbFlagDiValid) == 0u ||
            UnpackGbSourceMatId(gb.meta[pix]) != UnpackGbSourceMatId(prevGb.meta[prevPix])) {
            return false;
        }
        Normal3f prevNg = UnpackGbNg(prevGb.octFrames[prevPix]);
        float4 prevPe = prevGb.posErr[prevPix];
        Point3f prevP(prevPe.x, prevPe.y, prevPe.z);
        float depthCur = Length(p - curCam.pos);
        float depthPrev = Length(prevP - prevCam.pos);
        if (Dot(curNg, prevNg) <= 0.88f) return false;
        if (usedDynMotion) {
            return fabsf(depthCur - depthPrev) < 0.08f * fmaxf(1.0f, depthCur);
        }
        float sceneDiag = ComputeSceneDiag(scene.worldBoundsInvDiag);
        float distTol = fminf(0.05f * sceneDiag, 0.05f * fmaxf(1.0f, depthCur));
        return Length(p - prevP) < distTol;
    }

    PBRT_D static bool AcceptSpatialNeighbor(const DeviceSceneView&, const Point3f& curCamPos,
                                             const PrimaryGBuffer::View& gb, uint32_t pix,
                                             const Point3f& cP, const Normal3f& cNg, uint32_t nPix,
                                             const ResView&) {
        if ((gb.valid[nPix] & kGbFlagDiValid) == 0u) return false;
        uint4 cMeta = gb.meta[pix];
        uint4 nMeta = gb.meta[nPix];
        if (UnpackGbSourceMatId(nMeta) != UnpackGbSourceMatId(cMeta)) return false;
        float minRough = fminf(UnpackGbEffRough(cMeta), UnpackGbEffRough(nMeta));
        float minDot = (minRough < 0.35f) ? 0.96f : 0.9f;
        uint4 nOf = gb.octFrames[nPix];
        if (Dot(cNg, UnpackGbNg(nOf)) <= minDot) return false;
        if (minRough < 0.35f && Dot(UnpackGbNs(gb.octFrames[pix]), UnpackGbNs(nOf)) <= 0.96f) {
            return false;
        }
        float4 nPe = gb.posErr[nPix];
        Point3f nP(nPe.x, nPe.y, nPe.z);
        float cDist = Length(cP - curCamPos);
        float nDist = Length(nP - curCamPos);
        return fabsf(cDist - nDist) < 0.1f * fmaxf(cDist, 0.1f);
    }

    PBRT_D static float EvalShiftedTarget(const DeviceSceneView& scene,
                                          const PrimaryGBuffer::View& dstGb, uint32_t dstPix,
                                          const Point3f&, const Point3f&, const ResView& srcRes,
                                          uint32_t srcPix, Vec3f* outWi, float* outTMax,
                                          Point3f* outOrig, float* outJac) {
        *outJac = 1.0f;
        RestirLightSampleEval eval{};
        float pHat = EvalReSTIRLightSample(scene, dstGb, dstPix, srcRes.lightTypeAndIdx[srcPix],
                                           srcRes.sampleUV[srcPix], &eval);
        *outWi = eval.wi;
        *outTMax = eval.tMax;
        *outOrig = eval.shadowOrig;
        return pHat;
    }
};

struct RestirGiReusePolicy {
    using ResView = GiReservoirBuffer::View;
    static constexpr uint8_t kGbValidFlag = kGbFlagGiValid;
    static constexpr bool kClampDiskToBounds = false;
    static constexpr uint32_t kMaxTemporalM = kRestirGiMaxM;
    static constexpr uint32_t kMaxSpatialM = kRestirGiMaxM;
    static constexpr QmcDim1D kTemporalSelDim = QmcRestirDims::kGiTemporalSel;
    static constexpr uint32_t kTemporalSelSalt = 0x85EBCA6Bu;
    static constexpr QmcDim2D kSpatialDiskDim = QmcRestirDims::kGiSpatialDisk;
    static constexpr uint32_t kSpatialDiskMul = 0x9E3779B9u;
    static constexpr uint32_t kSpatialDiskAdd = 73u;
    PBRT_D static constexpr QmcDim1D SpatialSelDim(uint32_t k) {
        return QmcRestirDims::GiSpatialSel(k);
    }
    static constexpr uint32_t kSpatialSelMul = 0x85EBCA6Bu;
    static constexpr uint32_t kSpatialSelAdd = 0x9E3779B9u;

    PBRT_D static bool IsPixelValid(uint8_t gbV, const ResView& res, uint32_t pix) {
        return (gbV & kGbValidFlag) != 0u && res.valid[pix] != GiReservoirState::kInvalid;
    }

    PBRT_D static bool HasValidSample(const ResView& res, uint32_t idx, bool requireTargetAndM) {
        if (res.valid[idx] != GiReservoirState::kHasSample || res.loW[idx].w <= 0.0f ||
            res.targetPdf[idx] <= 0.0f) {
            return false;
        }
        return !requireTargetAndM || (res.M[idx] > 0u);
    }

    PBRT_D static float TargetPdf(const ResView& res, uint32_t idx) {
        return (res.valid[idx] == GiReservoirState::kHasSample) ? res.targetPdf[idx] : 0.0f;
    }

    PBRT_D static float WeightSum(const ResView& res, uint32_t idx) {
        return (res.valid[idx] == GiReservoirState::kHasSample) ? res.loW[idx].w : 0.0f;
    }

    PBRT_D static uint32_t ClampTemporalOutM(uint32_t mSum) {
        return (mSum < kRestirGiMaxM) ? mSum : kRestirGiMaxM;
    }

    PBRT_D static uint32_t ClampSpatialOutM(uint32_t mSum) {
        return (mSum < kRestirGiMaxM) ? mSum : kRestirGiMaxM;
    }

    PBRT_D static void CopySlot(const ResView& src, uint32_t sIdx, ResView dst, uint32_t dIdx) {
        CopyGiReservoirSlot(src, sIdx, dst, dIdx);
    }

    PBRT_D static void CopyConvergedTemporal(const ResView&, const ResView& prevRes, ResView outRes,
                                             uint32_t pix) {
        CopyGiReservoirSlot(prevRes, pix, outRes, pix);
    }

    PBRT_D static void ZeroInvalid(ResView dst, uint32_t idx) {
        ZeroGiReservoirSlot(dst, idx, GiReservoirState::kInvalid, 0u);
    }

    PBRT_D static void ZeroEmpty(ResView dst, uint32_t idx, uint32_t mOut) {
        ZeroGiReservoirSlot(dst, idx, GiReservoirState::kEmpty, mOut);
    }

    PBRT_D static void WriteWinner(const ResView& src, uint32_t srcIdx, ResView dst,
                                   uint32_t dstIdx, float wSum, float winTarget, uint32_t mOut) {
        if (wSum <= 0.0f || winTarget <= 0.0f || !isfinite(wSum)) {
            ZeroGiReservoirSlot(dst, dstIdx, GiReservoirState::kEmpty, mOut);
            return;
        }
        dst.xsPad[dstIdx] = src.xsPad[srcIdx];
        float4 lw = src.loW[srcIdx];
        dst.loW[dstIdx] = make_float4(lw.x, lw.y, lw.z, wSum / winTarget);
        dst.nsOct[dstIdx] = src.nsOct[srcIdx];
        dst.targetPdf[dstIdx] = winTarget;
        dst.M[dstIdx] = mOut;
        dst.valid[dstIdx] = GiReservoirState::kHasSample;
    }

    PBRT_D static bool AcceptTemporalNeighbor(const DeviceSceneView& scene, const GpuCamera& curCam,
                                              const GpuCamera& prevCam,
                                              const PrimaryGBuffer::View& gb, uint32_t pix,
                                              const Point3f& xv, const Normal3f& curNg,
                                              const PrimaryGBuffer::View& prevGb, uint32_t prevPix,
                                              const ResView& prevRes, bool usedDynMotion) {
        if ((prevGb.valid[prevPix] & kGbFlagGiValid) == 0u ||
            prevRes.valid[prevPix] == GiReservoirState::kInvalid) {
            return false;
        }
        uint4 curMeta = gb.meta[pix];
        float curRough = UnpackGbEffRough(curMeta);
        float curMetal = UnpackGbMetallic(curMeta);
        Normal3f prevNg = UnpackGbNg(prevGb.octFrames[prevPix]);
        uint4 prevMeta = prevGb.meta[prevPix];
        float prevRough = UnpackGbEffRough(prevMeta);
        float prevMetal = UnpackGbMetallic(prevMeta);
        float4 prevPe = prevGb.posErr[prevPix];
        Point3f xvPrev(prevPe.x, prevPe.y, prevPe.z);
        float depthCur = Length(xv - curCam.pos);
        float depthPrev = Length(xvPrev - prevCam.pos);
        float minDot = (curRough < 0.15f) ? 0.95f : 0.85f;
        float roughTol = fminf(0.25f, 0.05f + 0.5f * fminf(curRough, prevRough));
        if (Dot(curNg, prevNg) <= minDot || fabsf(curRough - prevRough) > roughTol ||
            fabsf(curMetal - prevMetal) > 0.25f) {
            return false;
        }
        if (usedDynMotion) {
            return fabsf(depthCur - depthPrev) < 0.08f * fmaxf(1.0f, depthCur);
        }
        float sceneDiag = ComputeSceneDiag(scene.worldBoundsInvDiag);
        return Length(xv - xvPrev) < 0.05f * sceneDiag;
    }

    PBRT_D static bool AcceptSpatialNeighbor(const DeviceSceneView& scene, const Point3f&,
                                             const PrimaryGBuffer::View& gb, uint32_t pix,
                                             const Point3f& xv, const Normal3f& cNg, uint32_t qPix,
                                             const ResView& inRes) {
        if ((gb.valid[qPix] & kGbFlagGiValid) == 0u ||
            inRes.valid[qPix] == GiReservoirState::kInvalid) {
            return false;
        }
        uint4 cMeta = gb.meta[pix];
        float cRough = UnpackGbEffRough(cMeta);
        float cMetal = UnpackGbMetallic(cMeta);
        float4 nPe = gb.posErr[qPix];
        Point3f xvQ(nPe.x, nPe.y, nPe.z);
        Normal3f nNg = UnpackGbNg(gb.octFrames[qPix]);
        uint4 nMeta = gb.meta[qPix];
        float nRough = UnpackGbEffRough(nMeta);
        float nMetal = UnpackGbMetallic(nMeta);
        float minDot = (cRough < 0.15f) ? 0.95f : 0.85f;
        float roughTol = fminf(0.25f, 0.05f + 0.5f * fminf(cRough, nRough));
        float distThresh = 0.08f * ComputeSceneDiag(scene.worldBoundsInvDiag);
        return Dot(cNg, nNg) > minDot && fabsf(cRough - nRough) <= roughTol &&
               fabsf(cMetal - nMetal) <= 0.25f && Length(xv - xvQ) < distThresh;
    }

    PBRT_D static float EvalShiftedTarget(const DeviceSceneView& scene,
                                          const PrimaryGBuffer::View& dstGb, uint32_t dstPix,
                                          const Point3f& dstP, const Point3f& srcP,
                                          const ResView& srcRes, uint32_t srcPix, Vec3f* outWi,
                                          float* outTMax, Point3f* outOrig, float* outJac) {
        float4 xp = srcRes.xsPad[srcPix];
        Point3f xs(xp.x, xp.y, xp.z);
        Normal3f ns = DecodeOctNormal(srcRes.nsOct[srcPix]);
        float j = ComputeGiShiftJacobian(dstP, srcP, xs, ns);
        *outJac = j;
        if (j <= 0.0f) return 0.0f;
        float4 lw = srcRes.loW[srcPix];
        Vec3f tmpContrib(0.0f);
        return EvalGiSample(scene, dstGb, dstPix, xs, Vec3f(lw.x, lw.y, lw.z), xp.w, outWi,
                            &tmpContrib, outTMax, outOrig);
    }
};

template <typename Policy>
__device__ __forceinline__ void RestirTemporalPrepImpl(
    const DeviceSceneView& scene, const GpuCamera& curCam, const GpuCamera& prevCam, uint32_t width,
    uint32_t height, uint32_t pix, uint32_t lIdx, const PrimaryGBuffer::View& gb,
    const PrimaryGBuffer::View& prevGb, const float* linearMotion, const float* objMotionX,
    const float* objMotionY, const uint32_t* hitSamples, const typename Policy::ResView& curRes,
    const typename Policy::ResView& prevRes, uint32_t* neighborPix, uint32_t* visMaskOut,
    ShadowRayQueue::View shadowQ) {
    uint8_t gbV = gb.valid[pix];
    if (!Policy::IsPixelValid(gbV, curRes, pix) || (gbV & kGbFlagConverged) != 0u) {
        neighborPix[lIdx] = 0xFFFFFFFFu;
        visMaskOut[lIdx] = 0u;
        return;
    }

    float4 pe = gb.posErr[pix];
    Point3f curP(pe.x, pe.y, pe.z);
    Normal3f curNg = UnpackGbNg(gb.octFrames[pix]);

    uint32_t prevPix = 0u;
    bool usedDynMotion = false;
    bool prevValid =
        ReprojectRestirPixel(curCam, prevCam, curP, pix, width, height, linearMotion, objMotionX,
                             objMotionY, hitSamples, &prevPix, &usedDynMotion);
    if (prevValid) {
        prevValid = Policy::AcceptTemporalNeighbor(scene, curCam, prevCam, gb, pix, curP, curNg,
                                                   prevGb, prevPix, prevRes, usedDynMotion);
    }

    if (!prevValid) {
        neighborPix[lIdx] = 0xFFFFFFFFu;
        visMaskOut[lIdx] = 0u;
        return;
    }

    neighborPix[lIdx] = prevPix;
    uint32_t mask = 0u;
    Vec3f tmpWi(0.0f);
    float tmpTMax = 0.0f;
    Point3f tmpOrig(0.0f);
    float tmpJac = 1.0f;

    float4 prevPe = prevGb.posErr[prevPix];
    Point3f prevP(prevPe.x, prevPe.y, prevPe.z);

    if (Policy::HasValidSample(curRes, pix, false)) {
        float pHatPrevC = Policy::EvalShiftedTarget(scene, prevGb, prevPix, prevP, curP, curRes,
                                                    pix, &tmpWi, &tmpTMax, &tmpOrig, &tmpJac);
        if (pHatPrevC > 0.0f) {
            mask |= 1u;
            float prevTime = UnpackGbRayTime(prevGb.meta[prevPix]);
            PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), lIdx * 2u + 0u,
                          prevTime);
        }
    }

    if (Policy::HasValidSample(prevRes, prevPix, false)) {
        float pHatCurP = Policy::EvalShiftedTarget(scene, gb, pix, curP, prevP, prevRes, prevPix,
                                                   &tmpWi, &tmpTMax, &tmpOrig, &tmpJac);
        if (pHatCurP > 0.0f) {
            mask |= 2u;
            float curTime = UnpackGbRayTime(gb.meta[pix]);
            PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), lIdx * 2u + 1u,
                          curTime);
        }
    }

    visMaskOut[lIdx] = mask;
}

template <typename Policy>
__device__ __forceinline__ void RestirTemporalCombineImpl(
    const DeviceSceneView& scene, uint32_t sampleIdx, uint32_t pix, uint32_t lIdx,
    const PrimaryGBuffer::View& gb, const PrimaryGBuffer::View& prevGb,
    const typename Policy::ResView& curRes, const typename Policy::ResView& prevRes,
    typename Policy::ResView outRes, const uint32_t* neighborPix, const uint32_t* visMaskIn,
    const uint8_t* occluded) {
    uint8_t gbV = gb.valid[pix];
    if (!Policy::IsPixelValid(gbV, curRes, pix)) {
        Policy::ZeroInvalid(outRes, pix);
        return;
    }
    if ((gbV & kGbFlagConverged) != 0u) {
        Policy::CopyConvergedTemporal(curRes, prevRes, outRes, pix);
        return;
    }

    uint32_t qPix = neighborPix[lIdx];
    if (qPix == 0xFFFFFFFFu) {
        Policy::CopySlot(curRes, pix, outRes, pix);
        return;
    }

    uint32_t mask = visMaskIn[lIdx];
    float pHatPrevVisC = 0.0f;
    float jCurToPrev = 0.0f;
    if ((mask & 1u) != 0u && occluded[lIdx * 2u + 0u] == 0u &&
        Policy::WeightSum(curRes, pix) > 0.0f && Policy::TargetPdf(curRes, pix) > 0.0f) {
        float4 pe = gb.posErr[pix];
        float4 prevPe = prevGb.posErr[qPix];
        Vec3f tmpWi(0.0f);
        float tmpTMax = 0.0f;
        Point3f tmpOrig(0.0f);
        pHatPrevVisC = Policy::EvalShiftedTarget(
            scene, prevGb, qPix, Point3f(prevPe.x, prevPe.y, prevPe.z), Point3f(pe.x, pe.y, pe.z),
            curRes, pix, &tmpWi, &tmpTMax, &tmpOrig, &jCurToPrev);
    }

    float pHatCurVisP = 0.0f;
    float jPrevToCur = 0.0f;
    if ((mask & 2u) != 0u && occluded[lIdx * 2u + 1u] == 0u &&
        Policy::WeightSum(prevRes, qPix) > 0.0f && Policy::TargetPdf(prevRes, qPix) > 0.0f) {
        float4 pe = gb.posErr[pix];
        float4 prevPe = prevGb.posErr[qPix];
        Vec3f tmpWi(0.0f);
        float tmpTMax = 0.0f;
        Point3f tmpOrig(0.0f);
        pHatCurVisP = Policy::EvalShiftedTarget(scene, gb, pix, Point3f(pe.x, pe.y, pe.z),
                                                Point3f(prevPe.x, prevPe.y, prevPe.z), prevRes,
                                                qPix, &tmpWi, &tmpTMax, &tmpOrig, &jPrevToCur);
    }

    uint32_t mC = curRes.M[pix];
    uint32_t mP =
        (prevRes.M[qPix] < Policy::kMaxTemporalM) ? prevRes.M[qPix] : Policy::kMaxTemporalM;
    float fMc = static_cast<float>(mC);
    float fMp = static_cast<float>(mP);
    float curTarget = Policy::TargetPdf(curRes, pix);
    float curW = Policy::WeightSum(curRes, pix);
    float prevTarget = Policy::TargetPdf(prevRes, qPix);
    float prevW = Policy::WeightSum(prevRes, qPix);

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
    float uSel = SobolSample1D(sampleIdx, Policy::kTemporalSelDim,
                               HashCombine(pix, Policy::kTemporalSelSalt));
    bool pickPrev = (wSum > 0.0f && uSel * wSum < wP);
    float winTarget = pickPrev ? pHatCurVisP : curTarget;
    uint32_t mOut = Policy::ClampTemporalOutM(mC + mP);

    if (pickPrev) {
        Policy::WriteWinner(prevRes, qPix, outRes, pix, wSum, winTarget, mOut);
    } else {
        Policy::WriteWinner(curRes, pix, outRes, pix, wSum, winTarget, mOut);
    }
}

template <typename Policy>
__device__ __forceinline__ void
RestirSpatialPrepImpl(const DeviceSceneView& scene, const Point3f& curCamPos, uint32_t width,
                      uint32_t height, uint32_t minX, uint32_t maxX, uint32_t minY, uint32_t maxY,
                      uint32_t sampleIdx, uint32_t passIdx, uint32_t spatialK, uint32_t cx,
                      uint32_t cy, uint32_t pix, uint32_t lIdx, const PrimaryGBuffer::View& gb,
                      const typename Policy::ResView& inRes, uint32_t* neighborPix,
                      uint32_t* visMaskOut, ShadowRayQueue::View shadowQ) {
    uint8_t gbV = gb.valid[pix];
    if (!Policy::IsPixelValid(gbV, inRes, pix) || (gbV & kGbFlagConverged) != 0u) {
        visMaskOut[lIdx] = 0u;
        return;
    }

    float4 cPe = gb.posErr[pix];
    Point3f cP(cPe.x, cPe.y, cPe.z);
    Normal3f cNg = UnpackGbNg(gb.octFrames[pix]);
    float cRayTime = UnpackGbRayTime(gb.meta[pix]);

    uint32_t K = (spatialK < kRestirMaxSpatialK) ? spatialK : kRestirMaxSpatialK;
    uint32_t qmcIdx = sampleIdx * 4u + passIdx;
    float maxDim = static_cast<float>((width > height) ? width : height);
    float radius = fminf(24.0f, fmaxf(4.0f, 0.08f * maxDim));

    bool hasCenterSample = Policy::HasValidSample(inRes, pix, false);

    Vec3f tmpWi(0.0f);
    float tmpTMax = 0.0f;
    Point3f tmpOrig(0.0f);
    float tmpJac = 1.0f;

    uint32_t kAcc = 0u;
    uint32_t curVisMask = 0u;
    uint32_t neighVisMask = 0u;
    for (uint32_t k = 0u; k < K; ++k) {
        uint32_t nPix = pix;
        bool inBounds = SampleSpatialDiskNeighbor<Policy::kClampDiskToBounds>(
            qmcIdx, Policy::kSpatialDiskDim,
            HashCombine(pix, k * Policy::kSpatialDiskMul + Policy::kSpatialDiskAdd), cx, cy, radius,
            minX, maxX, minY, maxY, width, &nPix);

        bool accept =
            inBounds && (nPix != pix) &&
            Policy::AcceptSpatialNeighbor(scene, curCamPos, gb, pix, cP, cNg, nPix, inRes);

        uint32_t nSlot = lIdx * K + k;
        neighborPix[nSlot] = accept ? nPix : 0xFFFFFFFFu;
        if (!accept) continue;

        ++kAcc;
        uint32_t visBase = nSlot * 2u;
        float4 nPe = gb.posErr[nPix];
        Point3f nP(nPe.x, nPe.y, nPe.z);

        if (hasCenterSample) {
            float pHatN = Policy::EvalShiftedTarget(scene, gb, nPix, nP, cP, inRes, pix, &tmpWi,
                                                    &tmpTMax, &tmpOrig, &tmpJac);
            if (pHatN > 0.0f) {
                curVisMask |= (1u << k);
                float nRayTime = UnpackGbRayTime(gb.meta[nPix]);
                PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), visBase + 0u,
                              nRayTime);
            }
        }
        if (Policy::HasValidSample(inRes, nPix, true)) {
            float pHatC = Policy::EvalShiftedTarget(scene, gb, pix, cP, nP, inRes, nPix, &tmpWi,
                                                    &tmpTMax, &tmpOrig, &tmpJac);
            if (pHatC > 0.0f) {
                neighVisMask |= (1u << k);
                PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), visBase + 1u,
                              cRayTime);
            }
        }
    }

    visMaskOut[lIdx] = PackSpatialVisMask(curVisMask, neighVisMask, kAcc);
}

template <typename Policy>
__device__ __forceinline__ void
RestirSpatialCombineImpl(const DeviceSceneView& scene, uint32_t sampleIdx, uint32_t passIdx,
                         uint32_t spatialK, uint32_t pix, uint32_t lIdx,
                         const PrimaryGBuffer::View& gb, const typename Policy::ResView& inRes,
                         typename Policy::ResView outRes, const uint32_t* neighborPix,
                         const uint32_t* visMaskIn, const uint8_t* occluded) {
    uint8_t gbV = gb.valid[pix];
    if (!Policy::IsPixelValid(gbV, inRes, pix)) {
        Policy::ZeroInvalid(outRes, pix);
        return;
    }
    if ((gbV & kGbFlagConverged) != 0u) {
        Policy::CopySlot(inRes, pix, outRes, pix);
        return;
    }

    uint32_t curVisMask = 0u;
    uint32_t neighVisMask = 0u;
    uint32_t kAcc = 0u;
    UnpackSpatialVisMask(visMaskIn[lIdx], &curVisMask, &neighVisMask, &kAcc);
    if (kAcc == 0u) {
        Policy::CopySlot(inRes, pix, outRes, pix);
        return;
    }

    uint32_t K = (spatialK < kRestirMaxSpatialK) ? spatialK : kRestirMaxSpatialK;
    float fKAcc = static_cast<float>(kAcc);
    uint32_t mC = inRes.M[pix];
    float fMc = static_cast<float>((mC > 0u) ? mC : 1u);
    float fMcPerK = fMc / fKAcc;

    bool hasCenter = Policy::HasValidSample(inRes, pix, false);
    float curTarget = hasCenter ? Policy::TargetPdf(inRes, pix) : 0.0f;
    float curW = hasCenter ? Policy::WeightSum(inRes, pix) : 0.0f;
    hasCenter = hasCenter && (curTarget > 0.0f) && (curW > 0.0f);

    float4 cPe = gb.posErr[pix];
    Point3f cP(cPe.x, cPe.y, cPe.z);

    Vec3f tmpWi(0.0f);
    float tmpTMax = 0.0f;
    Point3f tmpOrig(0.0f);

    float mCanonSum = 0.0f;
    uint32_t mSum = mC;
    for (uint32_t k = 0u; k < K; ++k) {
        uint32_t nSlot = lIdx * K + k;
        uint32_t nPix = neighborPix[nSlot];
        if (nPix == 0xFFFFFFFFu) continue;
        uint32_t mN = inRes.M[nPix];
        mSum += mN;
        if (hasCenter) {
            float pHatVisN = 0.0f;
            float jCurToN = 0.0f;
            if ((curVisMask & (1u << k)) != 0u && occluded[nSlot * 2u + 0u] == 0u) {
                float4 nPe = gb.posErr[nPix];
                pHatVisN =
                    Policy::EvalShiftedTarget(scene, gb, nPix, Point3f(nPe.x, nPe.y, nPe.z), cP,
                                              inRes, pix, &tmpWi, &tmpTMax, &tmpOrig, &jCurToN);
            }
            float num = fMcPerK * curTarget;
            float denom = num + static_cast<float>(mN) * pHatVisN * jCurToN;
            mCanonSum += (denom > 0.0f) ? (num / denom) : 0.0f;
        }
    }

    float wSum = hasCenter ? ((mCanonSum / fKAcc) * curTarget * curW) : 0.0f;
    uint32_t winSrcPix = pix;
    bool winIsCenter = true;
    float winTarget = curTarget;

    for (uint32_t k = 0u; k < K; ++k) {
        uint32_t nSlot = lIdx * K + k;
        uint32_t nPix = neighborPix[nSlot];
        if (nPix == 0xFFFFFFFFu) continue;
        if ((neighVisMask & (1u << k)) == 0u || occluded[nSlot * 2u + 1u] != 0u) continue;
        if (!Policy::HasValidSample(inRes, nPix, true)) continue;

        float4 nPe = gb.posErr[nPix];
        float jNToCur = 0.0f;
        float pHatVisC =
            Policy::EvalShiftedTarget(scene, gb, pix, cP, Point3f(nPe.x, nPe.y, nPe.z), inRes, nPix,
                                      &tmpWi, &tmpTMax, &tmpOrig, &jNToCur);
        if (pHatVisC > 0.0f && jNToCur > 0.0f) {
            float numN = static_cast<float>(inRes.M[nPix]) * Policy::TargetPdf(inRes, nPix);
            float denom = numN + fMcPerK * pHatVisC * jNToCur;
            float misK = (denom > 0.0f) ? (numN / (fKAcc * denom)) : 0.0f;
            float wK = misK * pHatVisC * jNToCur * Policy::WeightSum(inRes, nPix);
            if (wK > 0.0f && isfinite(wK)) {
                wSum += wK;
                float uSel = SobolSample1D(
                    sampleIdx * 4u + passIdx, Policy::SpatialSelDim(k),
                    HashCombine(pix, k * Policy::kSpatialSelMul + Policy::kSpatialSelAdd));
                if (uSel * wSum < wK) {
                    winSrcPix = nPix;
                    winIsCenter = false;
                    winTarget = pHatVisC;
                }
            }
        }
    }

    uint32_t mOut = Policy::ClampSpatialOutM(mSum);
    if (winIsCenter && !hasCenter) {
        Policy::ZeroEmpty(outRes, pix, mOut);
        return;
    }
    Policy::WriteWinner(inRes, winSrcPix, outRes, pix, wSum, winTarget, mOut);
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
        ZeroGiReservoirSlot(giCur, pix);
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
        Normal3f ng = UnpackGbNg(of);
        Normal3f ns = UnpackGbNs(of);
        Vec3f wo = UnpackGbWo(of);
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
    Normal3f ng = UnpackGbNg(of);
    Normal3f ns = UnpackGbNs(of);
    Vec3f wo = UnpackGbWo(of);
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
    const DeviceSceneView* __restrict__ scenePtr, PrimaryGBuffer::View gb, uint32_t pixelCount,
    uint32_t sampleIdx, uint32_t candidateCount, DiReservoirBuffer::View outRes,
    ShadowRayQueue::View shadowQ) {
    if (scenePtr == nullptr) return;
    const DeviceSceneView& scene = *scenePtr;
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= pixelCount) return;

    uint8_t v = gb.valid[pix];
    if ((v & kGbFlagConverged) != 0u) return;
    if ((v & kGbFlagDiValid) == 0u) {
        ZeroDiReservoirSlot(outRes, pix);
        return;
    }

    float pEnv =
        (scene.infiniteLightCount > 0u && scene.infiniteLights != nullptr && scene.probEnv > 0.0f)
            ? scene.probEnv
            : 0.0f;
    float pSun =
        (scene.sunDisk != nullptr && scene.sunDisk->enabled != 0u && scene.probSunDisk > 0.0f)
            ? scene.probSunDisk
            : 0.0f;
    float pBvh =
        (scene.lightNodeCount > 0u && scene.lightNodes != nullptr && scene.probLightBvh > 0.0f)
            ? scene.probLightBvh
            : 0.0f;
    float pDir = (scene.directionalCount > 0u && scene.directionalIndices != nullptr &&
                  scene.directionalCdf != nullptr && scene.directionalPmf != nullptr &&
                  scene.probDirectional > 0.0f)
                     ? scene.probDirectional
                     : 0.0f;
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

    for (uint32_t c = 0u; c < cands; ++c) {
        uint32_t qmcIdx = sampleIdx * cands + c;
        float uPick = SobolSample1D(qmcIdx, QmcRestirDims::kDiInitPick, seed);
        Vec2f u2 = SobolSample2D(qmcIdx, QmcRestirDims::kDiInitUv, seed);
        uint32_t candLight = 0u;
        float2 candUV = make_float2(0.0f, 0.0f);
        float srcPdf = 0.0f;

        if ((pEnv > 0.0f && uPick < pEnv) || (pSun > 0.0f && uPick < (pEnv + pSun))) {
            float4 res = SampleRestirEnvOrSunCandidate(scene, gb.posErr[pix], gb.octFrames[pix],
                                                       make_float4(pEnv, pSun, uPick, u2.x), u2.y);
            candLight = __float_as_uint(res.x);
            candUV = make_float2(res.y, res.z);
            srcPdf = res.w;
        } else if (pBvh > 0.0f && uPick < (pEnv + pSun + pBvh)) {
            float uBvh = Clamp((uPick - pEnv - pSun) / fmaxf(pBvh, 1e-6f), 0.0f, 0.999999f);
            float4 res =
                SampleRestirBvhCandidate(scene, gb.posErr[pix], gb.octFrames[pix], pBvh, uBvh, u2);
            candLight = __float_as_uint(res.x);
            candUV = make_float2(res.y, res.z);
            srcPdf = res.w;
        } else if (pDir > 0.0f && uPick < (pEnv + pSun + pBvh + pDir + 1e-6f)) {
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
            float pHat = EvalReSTIRLightSample(scene, gb, pix, candLight, candUV, nullptr);
            float w = pHat / srcPdf;
            if (w > 0.0f && isfinite(w)) {
                wSum += w;
                uint32_t selSeed = HashCombine(seed, c * 0x9E3779B9u + 0x517CC1B7u);
                float uSel = SobolSample1D(sampleIdx, QmcRestirDims::kDiInitSel, selSeed);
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
        float rayTime = UnpackGbRayTime(gb.meta[pix]);
        RestirLightSampleEval eval{};
        float pHat = EvalReSTIRLightSample(scene, gb, pix, chosenLight, chosenUV, &eval);
        if (pHat > 0.0f) {
            PushShadowRay(shadowQ, Ray(eval.shadowOrig, eval.wi, eval.tMax), Vec3f(0.0f), pix,
                          rayTime);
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
    const DeviceSceneView* __restrict__ scenePtr, GpuCamera curCam, GpuCamera prevCam,
    uint32_t width, uint32_t height, PrimaryGBuffer::View gb, PrimaryGBuffer::View prevGb,
    const float* linearMotion, const float* objMotionX, const float* objMotionY,
    const uint32_t* hitSamples, DiReservoirBuffer::View curRes, DiReservoirBuffer::View prevRes,
    uint32_t* neighborPix, uint32_t* visMaskOut, ShadowRayQueue::View shadowQ) {
    if (scenePtr == nullptr) return;
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= width * height) return;
    RestirTemporalPrepImpl<RestirDiReusePolicy>(
        *scenePtr, curCam, prevCam, width, height, pix, pix, gb, prevGb, linearMotion, objMotionX,
        objMotionY, hitSamples, curRes, prevRes, neighborPix, visMaskOut, shadowQ);
}

__global__ __launch_bounds__(128, 3) void ReSTIRTemporalCombineKernel(
    const DeviceSceneView* __restrict__ scenePtr, uint32_t pixelCount, uint32_t sampleIdx,
    PrimaryGBuffer::View gb, PrimaryGBuffer::View prevGb, DiReservoirBuffer::View curRes,
    DiReservoirBuffer::View prevRes, DiReservoirBuffer::View outRes, const uint32_t* neighborPix,
    const uint32_t* visMaskIn, const uint8_t* occluded, uint32_t* shadowCount,
    uint32_t* shadowCursor) {
    if (scenePtr == nullptr) return;
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix == 0u) {
        *shadowCount = 0u;
        if (shadowCursor != nullptr) *shadowCursor = 0u;
    }
    if (pix >= pixelCount) return;
    RestirTemporalCombineImpl<RestirDiReusePolicy>(*scenePtr, sampleIdx, pix, pix, gb, prevGb,
                                                   curRes, prevRes, outRes, neighborPix, visMaskIn,
                                                   occluded);
}

__global__ __launch_bounds__(128, 3) void ReSTIRSpatialPrepKernel(
    const DeviceSceneView* __restrict__ scenePtr, GpuCamera curCam, uint32_t width, uint32_t height,
    uint32_t sampleIdx, uint32_t passIdx, uint32_t spatialK, PrimaryGBuffer::View gb,
    DiReservoirBuffer::View inRes, uint32_t* neighborPix, uint32_t* visMaskOut,
    ShadowRayQueue::View shadowQ) {
    if (scenePtr == nullptr) return;
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= width * height) return;
    RestirSpatialPrepImpl<RestirDiReusePolicy>(
        *scenePtr, curCam.pos, width, height, 0u, width, 0u, height, sampleIdx, passIdx, spatialK,
        pix % width, pix / width, pix, pix, gb, inRes, neighborPix, visMaskOut, shadowQ);
}

__global__ __launch_bounds__(128, 3) void ReSTIRSpatialCombineKernel(
    const DeviceSceneView* __restrict__ scenePtr, uint32_t pixelCount, uint32_t sampleIdx,
    uint32_t passIdx, uint32_t spatialK, PrimaryGBuffer::View gb, DiReservoirBuffer::View inRes,
    DiReservoirBuffer::View outRes, const uint32_t* neighborPix, const uint32_t* visMaskIn,
    const uint8_t* occluded, uint32_t* shadowCount, uint32_t* shadowCursor) {
    if (scenePtr == nullptr) return;
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix == 0u) {
        *shadowCount = 0u;
        if (shadowCursor != nullptr) *shadowCursor = 0u;
    }
    if (pix >= pixelCount) return;
    RestirSpatialCombineImpl<RestirDiReusePolicy>(*scenePtr, sampleIdx, passIdx, spatialK, pix, pix,
                                                  gb, inRes, outRes, neighborPix, visMaskIn,
                                                  occluded);
}

__global__ __launch_bounds__(128, 4) void ReSTIRSpatialResolveAndShadeKernel(
    const DeviceSceneView* __restrict__ scenePtr, uint32_t pixelCount, uint32_t sampleIdx,
    PrimaryGBuffer::View gb, DiReservoirBuffer::View outRes, FilmBuffer::View film) {
    if (scenePtr == nullptr) return;
    const DeviceSceneView& scene = *scenePtr;
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= pixelCount) return;
    uint8_t v = gb.valid[pix];
    if ((v & kGbFlagDiValid) == 0u || (v & kGbFlagConverged) != 0u) return;

    float W = outRes.weightSum[pix];
    uint32_t winLight = outRes.lightTypeAndIdx[pix];
    if (W > 0.0f && winLight != 0u) {
        RestirLightSampleEval eval{};
        float pHat = EvalReSTIRLightSample(scene, gb, pix, winLight, outRes.sampleUV[pix], &eval);
        if (pHat > 0.0f) {
            float4 bl = gb.betaLambda[pix];
            Vec3f beta(bl.x, bl.y, bl.z);
            float heroLambda = bl.w;
            float betaW = (gb.betaW != nullptr) ? gb.betaW[pix] : 0.0f;
            float4 ld4 =
                (heroLambda != 0.0f)
                    ? Scale4(Mul4(MakeBeta4(beta, betaW), MakeBeta4(eval.contrib, eval.contribW)),
                             W)
                    : MakeBeta4(beta * eval.contrib * W, 0.0f);
            if (scene.mediumCount > 0u) {
                uint32_t alphaHash = HashCombine(pix, HashCombine(sampleIdx, 0x517CC1B7u));
                float rayTime = UnpackGbRayTime(gb.meta[pix]);
                ld4 = Mul4(ld4, EvaluateMediaTransmittance4(
                                    scene, Ray(eval.shadowOrig, eval.wi, eval.tMax), alphaHash,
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

PBRT_D_NOINLINE bool ShouldSkipGiSecondaryClosureDev(const ClosureQueue::View& q, uint32_t i) {
    SurfaceClosure c{};
    LoadClosureSoADev(q, i, &c);
    return ClassifyClosureForRestir(c).skipAsGiSecondary;
}

__global__ __launch_bounds__(128, 4) void CaptureRestirGiSecondaryKernel(ClosureQueue::View q,
                                                                         GiReservoirBuffer::View gi,
                                                                         bool hasMedia,
                                                                         bool skipSmoothSpecular) {
    if (q.count == nullptr || q.closureVecs == nullptr) return;
    uint32_t rawCount = q.count[kClosureCounterTotal];
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t pix = q.pixelIdx[i];
        if (pix >= gi.capacity || gi.valid[pix] != GiReservoirState::kEmpty) continue;
        if (skipSmoothSpecular && ShouldSkipGiSecondaryClosureDev(q, i)) {
            continue;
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
    const DeviceSceneView* __restrict__ scenePtr, RenderTile tile, uint32_t width,
    FilmBuffer::View film, PrimaryGBuffer::View gb, GiSnapshotBuffer::View snap,
    GiReservoirBuffer::View gi) {
    if (scenePtr == nullptr) return;
    const DeviceSceneView& scene = *scenePtr;
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;
    uint32_t pix = (tile.y + ly) * width + (tile.x + lx);

    uint8_t gbV = (pix < gb.capacity) ? gb.valid[pix] : 0u;
    if ((gbV & kGbFlagGiValid) == 0u || (gbV & kGbFlagConverged) != 0u) {
        if ((gbV & kGbFlagGiValid) == 0u) {
            ZeroGiReservoirSlot(gi, pix);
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
            ZeroGiReservoirSlot(gi, pix, GiReservoirState::kEmpty, 1u);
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
        ZeroGiReservoirSlot(gi, pix, GiReservoirState::kEmpty, 1u);
        return;
    }

    ZeroGiReservoirSlot(gi, pix);
}

__global__ __launch_bounds__(128, 4) void RestirGiTemporalPrepKernel(
    const DeviceSceneView* __restrict__ scenePtr, RenderTile tile, uint32_t width, uint32_t height,
    GpuCamera curCam, GpuCamera prevCam, PrimaryGBuffer::View gb, PrimaryGBuffer::View prevGb,
    const float* linearMotion, const float* objMotionX, const float* objMotionY,
    const uint32_t* hitSamples, GiReservoirBuffer::View curRes, GiReservoirBuffer::View prevRes,
    uint32_t* neighborPix, uint32_t* visMaskOut, ShadowRayQueue::View shadowQ) {
    if (scenePtr == nullptr) return;
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;
    uint32_t lIdx = ly * tile.w + lx;
    uint32_t pix = (tile.y + ly) * width + (tile.x + lx);
    RestirTemporalPrepImpl<RestirGiReusePolicy>(
        *scenePtr, curCam, prevCam, width, height, pix, lIdx, gb, prevGb, linearMotion, objMotionX,
        objMotionY, hitSamples, curRes, prevRes, neighborPix, visMaskOut, shadowQ);
}

PBRT_D bool ResolveRestirGiCombinePixel(const DeviceSceneView* scenePtr, RenderTile tile,
                                        uint32_t width, uint32_t* shadowCount,
                                        uint32_t* shadowCursor, uint32_t* lIdxOut,
                                        uint32_t* pixOut) {
    if (scenePtr == nullptr) return false;
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx == 0u && ly == 0u) {
        *shadowCount = 0u;
        if (shadowCursor != nullptr) *shadowCursor = 0u;
    }
    if (lx >= tile.w || ly >= tile.h) return false;
    *lIdxOut = ly * tile.w + lx;
    *pixOut = (tile.y + ly) * width + (tile.x + lx);
    return true;
}

__global__ __launch_bounds__(128, 4) void RestirGiTemporalCombineKernel(
    const DeviceSceneView* __restrict__ scenePtr, RenderTile tile, uint32_t width,
    uint32_t sampleIdx, PrimaryGBuffer::View gb, PrimaryGBuffer::View prevGb,
    GiReservoirBuffer::View curRes, GiReservoirBuffer::View prevRes, GiReservoirBuffer::View outRes,
    const uint32_t* neighborPix, const uint32_t* visMaskIn, const uint8_t* occluded,
    uint32_t* shadowCount, uint32_t* shadowCursor) {
    uint32_t lIdx = 0u;
    uint32_t pix = 0u;
    if (!ResolveRestirGiCombinePixel(scenePtr, tile, width, shadowCount, shadowCursor, &lIdx,
                                     &pix)) {
        return;
    }
    RestirTemporalCombineImpl<RestirGiReusePolicy>(*scenePtr, sampleIdx, pix, lIdx, gb, prevGb,
                                                   curRes, prevRes, outRes, neighborPix, visMaskIn,
                                                   occluded);
}

__global__ __launch_bounds__(128, 3) void RestirGiSpatialPrepKernel(
    const DeviceSceneView* __restrict__ scenePtr, RenderTile tile, uint32_t width, uint32_t height,
    uint32_t sampleIdx, uint32_t passIdx, uint32_t spatialK, PrimaryGBuffer::View gb,
    GiReservoirBuffer::View inRes, uint32_t* neighborPix, uint32_t* visMaskOut,
    ShadowRayQueue::View shadowQ) {
    if (scenePtr == nullptr) return;
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;
    uint32_t lIdx = ly * tile.w + lx;
    uint32_t cx = tile.x + lx;
    uint32_t cy = tile.y + ly;
    uint32_t pix = cy * width + cx;
    RestirSpatialPrepImpl<RestirGiReusePolicy>(*scenePtr, Point3f(0.0f), width, height, tile.x,
                                               tile.x + tile.w, tile.y, tile.y + tile.h, sampleIdx,
                                               passIdx, spatialK, cx, cy, pix, lIdx, gb, inRes,
                                               neighborPix, visMaskOut, shadowQ);
}

__global__ __launch_bounds__(128, 3) void RestirGiSpatialCombineKernel(
    const DeviceSceneView* __restrict__ scenePtr, RenderTile tile, uint32_t width,
    uint32_t sampleIdx, uint32_t passIdx, uint32_t spatialK, PrimaryGBuffer::View gb,
    GiReservoirBuffer::View inRes, GiReservoirBuffer::View outRes, const uint32_t* neighborPix,
    const uint32_t* visMaskIn, const uint8_t* occluded, uint32_t* shadowCount,
    uint32_t* shadowCursor) {
    uint32_t lIdx = 0u;
    uint32_t pix = 0u;
    if (!ResolveRestirGiCombinePixel(scenePtr, tile, width, shadowCount, shadowCursor, &lIdx,
                                     &pix)) {
        return;
    }
    RestirSpatialCombineImpl<RestirGiReusePolicy>(*scenePtr, sampleIdx, passIdx, spatialK, pix,
                                                  lIdx, gb, inRes, outRes, neighborPix, visMaskIn,
                                                  occluded);
}

__global__ __launch_bounds__(128, 4) void RestirGiApplyKernel(
    const DeviceSceneView* __restrict__ scenePtr, RenderTile tile, uint32_t width,
    uint32_t sampleIdx, float indirectClamp, PrimaryGBuffer::View gb, GiReservoirBuffer::View res,
    FilmBuffer::View film) {
    if (scenePtr == nullptr) return;
    const DeviceSceneView& scene = *scenePtr;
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
        float rayTime = UnpackGbRayTime(gb.meta[pix]);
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

void LaunchReSTIRInitialCandidates(uint32_t grid, const DeviceSceneView* dScene,
                                   PrimaryGBuffer::View restirGb, uint32_t pixelCount,
                                   uint32_t sampleIdx, uint32_t numCandidates,
                                   DiReservoirBuffer::View resOut, ShadowRayQueue::View shadowQ,
                                   cudaStream_t stream) {
    ReSTIRInitialCandidatesKernel<<<grid, kBlockSize, 0, stream>>>(
        dScene, restirGb, pixelCount, sampleIdx, numCandidates, resOut, shadowQ);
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

void LaunchReSTIRTemporalPrep(uint32_t grid, const DeviceSceneView* dScene, const GpuCamera& curCam,
                              const GpuCamera& prevCam, uint32_t width, uint32_t height,
                              PrimaryGBuffer::View curGb, PrimaryGBuffer::View prevGb,
                              const float* linearMotion, const float* motionX, const float* motionY,
                              const uint32_t* hitSamples, DiReservoirBuffer::View curRes,
                              DiReservoirBuffer::View prevRes, uint32_t* neighborPixOut,
                              uint32_t* visMaskOut, ShadowRayQueue::View shadowQ,
                              cudaStream_t stream) {
    ReSTIRTemporalPrepKernel<<<grid, kBlockSize, 0, stream>>>(
        dScene, curCam, prevCam, width, height, curGb, prevGb, linearMotion, motionX, motionY,
        hitSamples, curRes, prevRes, neighborPixOut, visMaskOut, shadowQ);
    CUDA_CHECK_LAST();
}

void LaunchReSTIRTemporalCombine(uint32_t grid, const DeviceSceneView* dScene, uint32_t pixelCount,
                                 uint32_t sampleIdx, PrimaryGBuffer::View curGb,
                                 PrimaryGBuffer::View prevGb, DiReservoirBuffer::View curRes,
                                 DiReservoirBuffer::View prevRes, DiReservoirBuffer::View outRes,
                                 const uint32_t* neighborPix, const uint32_t* visMask,
                                 const uint8_t* occluded, uint32_t* shadowCount,
                                 uint32_t* shadowCursor, cudaStream_t stream) {
    ReSTIRTemporalCombineKernel<<<grid, kBlockSize, 0, stream>>>(
        dScene, pixelCount, sampleIdx, curGb, prevGb, curRes, prevRes, outRes, neighborPix, visMask,
        occluded, shadowCount, shadowCursor);
    CUDA_CHECK_LAST();
}

void LaunchReSTIRSpatialPrep(uint32_t grid, const DeviceSceneView* dScene, const GpuCamera& curCam,
                             uint32_t width, uint32_t height, uint32_t sampleIdx, uint32_t passIdx,
                             uint32_t spatialK, PrimaryGBuffer::View gb,
                             DiReservoirBuffer::View inRes, uint32_t* neighborPixOut,
                             uint32_t* visMaskOut, ShadowRayQueue::View shadowQ,
                             cudaStream_t stream) {
    ReSTIRSpatialPrepKernel<<<grid, kBlockSize, 0, stream>>>(
        dScene, curCam, width, height, sampleIdx, passIdx, spatialK, gb, inRes, neighborPixOut,
        visMaskOut, shadowQ);
    CUDA_CHECK_LAST();
}

void LaunchReSTIRSpatialCombine(uint32_t grid, const DeviceSceneView* dScene, uint32_t pixelCount,
                                uint32_t sampleIdx, uint32_t passIdx, uint32_t spatialK,
                                PrimaryGBuffer::View gb, DiReservoirBuffer::View inRes,
                                DiReservoirBuffer::View outRes, const uint32_t* neighborPix,
                                const uint32_t* visMask, const uint8_t* occluded,
                                uint32_t* shadowCount, uint32_t* shadowCursor,
                                cudaStream_t stream) {
    ReSTIRSpatialCombineKernel<<<grid, kBlockSize, 0, stream>>>(
        dScene, pixelCount, sampleIdx, passIdx, spatialK, gb, inRes, outRes, neighborPix, visMask,
        occluded, shadowCount, shadowCursor);
    CUDA_CHECK_LAST();
}

void LaunchReSTIRSpatialResolveAndShade(uint32_t grid, const DeviceSceneView* dScene,
                                        uint32_t pixelCount, uint32_t sampleIdx,
                                        PrimaryGBuffer::View gb, DiReservoirBuffer::View finalRes,
                                        FilmBuffer::View film, cudaStream_t stream) {
    ReSTIRSpatialResolveAndShadeKernel<<<grid, kBlockSize, 0, stream>>>(
        dScene, pixelCount, sampleIdx, gb, finalRes, film);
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

void LaunchCaptureRestirGiSecondary(uint32_t grid, ClosureQueue::View closureQ,
                                    GiReservoirBuffer::View giCur, bool hasMedia,
                                    bool skipSmoothSpecular, cudaStream_t stream) {
    CaptureRestirGiSecondaryKernel<<<grid, kBlockSize, 0, stream>>>(closureQ, giCur, hasMedia,
                                                                    skipSmoothSpecular);
    CUDA_CHECK_LAST();
}

void LaunchHarvestRestirGiSample(const DeviceSceneView* dScene, RenderTile tile,
                                 uint32_t frameWidth, FilmBuffer::View film,
                                 PrimaryGBuffer::View curGb, GiSnapshotBuffer::View snap,
                                 GiReservoirBuffer::View giCur, cudaStream_t stream) {
    dim3 blk(16, 8);
    dim3 grid((tile.w + blk.x - 1u) / blk.x, (tile.h + blk.y - 1u) / blk.y);
    HarvestRestirGiSampleKernel<<<grid, blk, 0, stream>>>(dScene, tile, frameWidth, film, curGb,
                                                          snap, giCur);
    CUDA_CHECK_LAST();
}

void LaunchRestirGiTemporalPrep(const DeviceSceneView* dScene, RenderTile tile, uint32_t frameWidth,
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
        dScene, tile, frameWidth, frameHeight, curCam, prevCam, curGb, prevGb, linearMotion,
        motionX, motionY, hitSamples, curRes, prevRes, neighborPixOut, visMaskOut, shadowQ);
    CUDA_CHECK_LAST();
}

void LaunchRestirGiTemporalCombine(const DeviceSceneView* dScene, RenderTile tile,
                                   uint32_t frameWidth, uint32_t sampleIdx,
                                   PrimaryGBuffer::View curGb, PrimaryGBuffer::View prevGb,
                                   GiReservoirBuffer::View curRes, GiReservoirBuffer::View prevRes,
                                   GiReservoirBuffer::View outRes, const uint32_t* neighborPix,
                                   const uint32_t* visMask, const uint8_t* occluded,
                                   uint32_t* shadowCount, uint32_t* shadowCursor,
                                   cudaStream_t stream) {
    dim3 blk(16, 8);
    dim3 grid((tile.w + blk.x - 1u) / blk.x, (tile.h + blk.y - 1u) / blk.y);
    RestirGiTemporalCombineKernel<<<grid, blk, 0, stream>>>(
        dScene, tile, frameWidth, sampleIdx, curGb, prevGb, curRes, prevRes, outRes, neighborPix,
        visMask, occluded, shadowCount, shadowCursor);
    CUDA_CHECK_LAST();
}

void LaunchRestirGiSpatialPrep(const DeviceSceneView* dScene, RenderTile tile, uint32_t frameWidth,
                               uint32_t frameHeight, uint32_t sampleIdx, uint32_t passIdx,
                               uint32_t spatialK, PrimaryGBuffer::View gb,
                               GiReservoirBuffer::View inRes, uint32_t* neighborPixOut,
                               uint32_t* visMaskOut, ShadowRayQueue::View shadowQ,
                               cudaStream_t stream) {
    dim3 blk(16, 8);
    dim3 grid((tile.w + blk.x - 1u) / blk.x, (tile.h + blk.y - 1u) / blk.y);
    RestirGiSpatialPrepKernel<<<grid, blk, 0, stream>>>(dScene, tile, frameWidth, frameHeight,
                                                        sampleIdx, passIdx, spatialK, gb, inRes,
                                                        neighborPixOut, visMaskOut, shadowQ);
    CUDA_CHECK_LAST();
}

void LaunchRestirGiSpatialCombine(const DeviceSceneView* dScene, RenderTile tile,
                                  uint32_t frameWidth, uint32_t sampleIdx, uint32_t passIdx,
                                  uint32_t spatialK, PrimaryGBuffer::View gb,
                                  GiReservoirBuffer::View inRes, GiReservoirBuffer::View outRes,
                                  const uint32_t* neighborPix, const uint32_t* visMask,
                                  const uint8_t* occluded, uint32_t* shadowCount,
                                  uint32_t* shadowCursor, cudaStream_t stream) {
    dim3 blk(16, 8);
    dim3 grid((tile.w + blk.x - 1u) / blk.x, (tile.h + blk.y - 1u) / blk.y);
    RestirGiSpatialCombineKernel<<<grid, blk, 0, stream>>>(
        dScene, tile, frameWidth, sampleIdx, passIdx, spatialK, gb, inRes, outRes, neighborPix,
        visMask, occluded, shadowCount, shadowCursor);
    CUDA_CHECK_LAST();
}

void LaunchRestirGiApply(const DeviceSceneView* dScene, RenderTile tile, uint32_t frameWidth,
                         uint32_t sampleIdx, float indirectClamp, PrimaryGBuffer::View gb,
                         GiReservoirBuffer::View finalRes, FilmBuffer::View film,
                         cudaStream_t stream) {
    dim3 blk(16, 8);
    dim3 grid((tile.w + blk.x - 1u) / blk.x, (tile.h + blk.y - 1u) / blk.y);
    RestirGiApplyKernel<<<grid, blk, 0, stream>>>(dScene, tile, frameWidth, sampleIdx,
                                                  indirectClamp, gb, finalRes, film);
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
