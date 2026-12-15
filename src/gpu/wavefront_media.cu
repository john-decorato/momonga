#include "gpu/wavefront_common.cuh"
#include "gpu/wavefront_hit_shade.cuh"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "media/equiangular.cuh"
#include "media/medium.cuh"
#include "media/phase.cuh"
#include "sampling/sampler.cuh"

namespace pbrt {
namespace kernels {

PBRT_D void ComputeMillerChannelProbs(float4 beta4, float heroLambda, float4* probsOut,
                                      uint32_t* numChOut) {
    if (heroLambda < 0.0f) {
        *probsOut = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
        *numChOut = 1u;
        return;
    }
    if (heroLambda == 0.0f) {
        *numChOut = 3u;
        float w0 = fabsf(beta4.x);
        float w1 = fabsf(beta4.y);
        float w2 = fabsf(beta4.z);
        float sum = w0 + w1 + w2;
        if (sum <= 1e-12f) {
            constexpr float kThird = 1.0f / 3.0f;
            *probsOut = make_float4(kThird, kThird, kThird, 0.0f);
        } else {
            float invSum = 0.95f / sum;
            constexpr float kFloor = 0.05f / 3.0f;
            *probsOut =
                make_float4(w0 * invSum + kFloor, w1 * invSum + kFloor, w2 * invSum + kFloor, 0.0f);
        }
        return;
    }
    *numChOut = 4u;
    float w0 = fabsf(beta4.x);
    float w1 = fabsf(beta4.y);
    float w2 = fabsf(beta4.z);
    float w3 = fabsf(beta4.w);
    float sum = w0 + w1 + w2 + w3;
    if (sum <= 1e-12f) {
        *probsOut = make_float4(0.25f, 0.25f, 0.25f, 0.25f);
    } else {
        float invSum = 0.95f / sum;
        constexpr float kFloor = 0.05f * 0.25f;
        *probsOut = make_float4(w0 * invSum + kFloor, w1 * invSum + kFloor, w2 * invSum + kFloor,
                                w3 * invSum + kFloor);
    }
}

PBRT_D uint32_t SampleMillerChannel(float4 p, uint32_t numCh, float u) {
    if (numCh <= 1u) return 0u;
    if (u < p.x) return 0u;
    if (u < p.x + p.y) return 1u;
    if (numCh == 3u) return 2u;
    if (u < p.x + p.y + p.z) return 2u;
    return 3u;
}

PBRT_D float ChannelAt4(float4 v, uint32_t c) {
    if (c == 0u) return v.x;
    if (c == 1u) return v.y;
    if (c == 2u) return v.z;
    return v.w;
}

PBRT_D float MeanChannels4(float4 v, uint32_t numCh) {
    if (numCh <= 1u) return v.x;
    if (numCh == 3u) return (v.x + v.y + v.z) * (1.0f / 3.0f);
    return 0.25f * (v.x + v.y + v.z + v.w);
}

PBRT_D float4 SafeMediumExp4(float4 sigma4, float dist, float heroLambda) {
    float e0 = SafeMediumExp(fmaxf(0.0f, sigma4.x), dist);
    if (heroLambda < 0.0f) return make_float4(e0, 0.0f, 0.0f, 0.0f);
    float e1 = SafeMediumExp(fmaxf(0.0f, sigma4.y), dist);
    float e2 = SafeMediumExp(fmaxf(0.0f, sigma4.z), dist);
    float e3 = (heroLambda > 0.0f) ? SafeMediumExp(fmaxf(0.0f, sigma4.w), dist) : 0.0f;
    return make_float4(e0, e1, e2, e3);
}

PBRT_D float ComputeHomogeneousPdfTrans(float4 probs, uint32_t numCh, float4 sigmaT4, float4 tr4) {
    float pdf = probs.x * sigmaT4.x * tr4.x;
    if (numCh >= 3u) {
        pdf += probs.y * sigmaT4.y * tr4.y + probs.z * sigmaT4.z * tr4.z;
    }
    if (numCh == 4u) {
        pdf += probs.w * sigmaT4.w * tr4.w;
    }
    return pdf;
}

PBRT_D float ComputeHomogeneousMissProb(float4 probs, uint32_t numCh, float4 tr4) {
    float pm = probs.x * tr4.x;
    if (numCh >= 3u) {
        pm += probs.y * tr4.y + probs.z * tr4.z;
    }
    if (numCh == 4u) {
        pm += probs.w * tr4.w;
    }
    return pm;
}

PBRT_D bool LookupEmissiveVolCellPower(const GpuVolumeResources* vr, uint32_t medIdx,
                                       uint32_t cellIdx, float* outWorldVol, float* outPower) {
    if (vr == nullptr || vr->emissiveCells == nullptr || vr->emissiveCellCount == 0u) {
        return false;
    }
    uint64_t target = (static_cast<uint64_t>(medIdx) << 32u) | static_cast<uint64_t>(cellIdx);
    uint32_t lo = 0u;
    uint32_t hi = vr->emissiveCellCount;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1u);
        const GpuEmissiveVolCell c = vr->emissiveCells[mid];
        uint64_t key =
            (static_cast<uint64_t>(c.mediumIdx) << 32u) | static_cast<uint64_t>(c.cellIdx);
        if (key == target) {
            *outWorldVol = c.worldVolume;
            *outPower = c.power;
            return true;
        }
        if (key < target) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return false;
}

struct MediaTrackResult {
    float4 beta4;
    float4 emission4;
    float scatterT;
    float scatterG;
    uint32_t scatterMedIdx;
    float segT0;
    float segT1;
    float pdfTrans;
    bool scattered;
};

struct HetTrackResult {
    float4 weight4;
    float4 emit4;
    float eventT;
    float eventG;
    bool scattered;
    bool absorbed;
};

__device__ __noinline__ float4 EvalOtherHomAbsorbAndBeerLambert4(
    const DeviceSceneView& scene, const Ray& ray, int32_t stackMedId, uint32_t topDielId,
    uint32_t skipMedIdx, float tEnd, float heroLambda, const GpuMediumTransform* transforms) {
    float4 tr4 = UnitSpectrum4(heroLambda);
    if (tEnd <= 1e-6f) return tr4;
    if (topDielId != kAirMediumEntry) {
        tr4 = Mul4(tr4, EvalBeerLambertSpectral4(scene, topDielId, tEnd, heroLambda));
    }
    if (scene.mediumCount > 1u) {
        for (uint32_t hm = 0u; hm < scene.mediumCount; ++hm) {
            if (hm == skipMedIdx) continue;
            const GpuMedium& hmed = scene.media[hm];
            if (static_cast<MediumType>(hmed.type) != MediumType::kHomogeneous) continue;
            bool hStack = (static_cast<int32_t>(hm) == stackMedId);
            if (hmed.isMeshBounded != 0u && !hStack) continue;
            float ht0 = 0.0f;
            float ht1 = 0.0f;
            if (!IntersectActiveMediumInterval(ray.o, ray.d, tEnd, hmed, hStack, &ht0, &ht1,
                                               transforms)) {
                continue;
            }
            float hLen = ht1 - ht0;
            if (hLen <= 1e-6f) continue;
            float4 hsA4, hsS4, hsT4;
            EvalMediumSpectralParams4(scene, hmed, heroLambda, &hsA4, &hsS4, &hsT4);
            if (MaxComponent4(hsA4) > 1e-7f) {
                tr4 = Mul4(tr4, SafeMediumExp4(hsA4, hLen, heroLambda));
            }
        }
    }
    return tr4;
}

PBRT_D float4 EvalHetMediumTentativeEmission4(const DeviceSceneView& scene, const Ray& ray,
                                              const GpuMedium& med, uint32_t m, int32_t stackMedId,
                                              uint32_t topDielId, float t, const Point3f& pSample,
                                              float density, float tempVal, float4 sigmaA4,
                                              float4 curW, float4 tMaj4, float4 rU, float4 mu4,
                                              uint32_t numCh, float heroLambda, float prevPdf,
                                              float probVolNee, const GpuVolumeResources* vr,
                                              const GpuMediumTransform* transforms) {
    float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 leVol4 = zero4;
    if (tempVal > 0.0f && med.blackbodyIntensity > 0.0f && density > 0.0f) {
        float tempK = tempVal * med.blackbodyTempScale;
        if (tempK >= 600.0f) {
            float4 bb4 = EvalBlackbody4(tempK, heroLambda);
            leVol4 = Add4(leVol4, Scale4(Mul4(sigmaA4, bb4), med.blackbodyIntensity));
        }
    }
    if (Luminance(med.emission) > 0.0f && density > 0.0f) {
        float4 medEm4 = EvalRgbOrSpd4(scene, med.emission, -1, heroLambda);
        leVol4 = Add4(leVol4, Scale4(medEm4, density));
    }
    if (MaxComponent4(leVol4) <= 0.0f) return zero4;

    if (topDielId != kAirMediumEntry || scene.mediumCount > 1u) {
        leVol4 = Mul4(leVol4, EvalOtherHomAbsorbAndBeerLambert4(scene, ray, stackMedId, topDielId,
                                                                m, t, heroLambda, transforms));
    }
    float4 rEmit4 = Mul4(Mul4(rU, tMaj4), mu4);
    float emitDenom = MeanChannels4(rEmit4, numCh);
    if (emitDenom <= 1e-20f) return zero4;

    float volEmitMis = 1.0f;
    if (probVolNee > 1e-6f && prevPdf > 0.0f && vr->emissiveTotalPower > 0.0f) {
        Vec3f uvw = WorldToVolumeUVW(pSample, med, transforms);
        constexpr float kDimF = static_cast<float>(kMajorantGridDim);
        uint32_t cx = static_cast<uint32_t>(Clamp(floorf(uvw.x * kDimF), 0.0f, kDimF - 1.0f));
        uint32_t cy = static_cast<uint32_t>(Clamp(floorf(uvw.y * kDimF), 0.0f, kDimF - 1.0f));
        uint32_t cz = static_cast<uint32_t>(Clamp(floorf(uvw.z * kDimF), 0.0f, kDimF - 1.0f));
        uint32_t cIdx = (cz * kMajorantGridDim + cy) * kMajorantGridDim + cx;
        float cellVol = 0.0f;
        float cellPow = 0.0f;
        if (LookupEmissiveVolCellPower(vr, m, cIdx, &cellVol, &cellPow) && cellVol > 1e-12f &&
            cellPow > 0.0f) {
            float pVol = probVolNee * (cellPow / vr->emissiveTotalPower) / cellVol;
            float pNeeDir = pVol * t * t * cbrtf(cellVol);
            volEmitMis = PowerHeuristic(1, prevPdf, 1, pNeeDir);
        }
    }
    return Scale4(Mul4(Mul4(curW, tMaj4), leVol4), volEmitMis / emitDenom);
}

__device__ __noinline__ void
TrackSingleHetMedium(const DeviceSceneView& scene, const Ray& ray, uint32_t m, int32_t stackMedId,
                     uint32_t topDielId, float t0, float t1, uint32_t seed, float heroLambda,
                     float rayTime, float prevPdf, float probVolNee, float4 chanProbs,
                     uint32_t numCh, bool allowRealEvent, HetTrackResult* out) {
    float4 one4 = (heroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                      : ((heroLambda > 0.0f) ? make_float4(1.0f, 1.0f, 1.0f, 1.0f)
                                                             : make_float4(1.0f, 1.0f, 1.0f, 0.0f));
    float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    out->weight4 = one4;
    out->emit4 = zero4;
    out->eventT = t1;
    out->eventG = 0.0f;
    out->scattered = false;
    out->absorbed = false;

    const GpuVolumeResources* vr = scene.volumeRes;
    const GpuMedium& med = scene.media[m];
    const GpuMediumTransform* transforms =
        (vr != nullptr && vr->transformCount > 0u) ? vr->transforms : nullptr;

    float4 baseSigmaA4, baseSigmaS4, baseSigmaT4;
    EvalMediumSpectralParams4(scene, med, heroLambda, &baseSigmaA4, &baseSigmaS4, &baseSigmaT4);
    uint32_t rng = HashCombine(seed, m * 0x9E3779B9u + 1u) ^ 0x6C8E9CF5u;

    const GpuSparseVolumeDesc desc = vr->sparseVolumes[med.volumeIdx];
    float maxAlb = (desc.albedoTableOffset >= 0) ? fmaxf(1.0f, desc.albedoValScale) : 1.0f;
    float4 baseMaj4 =
        Scale4(Add4(baseSigmaA4, Scale4(baseSigmaS4, maxAlb)), med.densityScale * 1.02f);
    float maxBaseMaj = fmaxf(MaxComponent4(baseMaj4), med.majorantSigmaT);
    float floorMaj = 0.05f * maxBaseMaj;
    baseMaj4.x = fmaxf(baseMaj4.x, floorMaj);
    if (numCh >= 3u) {
        baseMaj4.y = fmaxf(baseMaj4.y, floorMaj);
        baseMaj4.z = fmaxf(baseMaj4.z, floorMaj);
    } else {
        baseMaj4.y = 0.0f;
        baseMaj4.z = 0.0f;
    }
    baseMaj4.w = (numCh == 4u) ? fmaxf(baseMaj4.w, floorMaj) : 0.0f;

    uint32_t driveCh = SampleMillerChannel(chanProbs, numCh, MediumRand01(rng));
    float4 rU = Scale4(chanProbs, static_cast<float>(numCh));
    float4 curW = one4;
    float4 candEmit4 = zero4;
    float t = t0;
    uint32_t steps = 0u;
    bool hitRealEvent = false;

    while (t < t1 - 1e-5f && steps < 16384u) {
        ++steps;
        float2 hdda = LookupMacroCellHDDA(ray.o, ray.d, t, t1, med, vr);
        float majNorm = hdda.x;
        float tCellEnd = hdda.y;
        if (majNorm <= 1e-6f || maxBaseMaj <= 1e-6f) {
            t = tCellEnd;
            continue;
        }
        float4 mu4 = Scale4(baseMaj4, majNorm);
        float muC = fmaxf(1e-6f, ChannelAt4(mu4, driveCh));
        float dt = -logf(fmaxf(1e-7f, 1.0f - MediumRand01(rng))) / muC;
        if (t + dt >= tCellEnd) {
            float segDt = tCellEnd - t;
            float4 tMaj4 = SafeMediumExp4(mu4, segDt, heroLambda);
            curW = Mul4(curW, tMaj4);
            rU = Mul4(rU, tMaj4);
            float avgRu = MeanChannels4(rU, numCh);
            if (avgRu <= 1e-30f) {
                out->weight4 = zero4;
                out->emit4 = candEmit4;
                out->eventT = tCellEnd;
                out->absorbed = allowRealEvent;
                return;
            }
            float invRu = 1.0f / avgRu;
            curW = Scale4(curW, invRu);
            rU = Scale4(rU, invRu);
            t = tCellEnd;
            continue;
        }

        t += dt;
        float4 tMaj4 = SafeMediumExp4(mu4, dt, heroLambda);
        Point3f pSample = ray.o + t * ray.d;
        float4 s = SampleSparseDensityAlbedo(vr, med, pSample, rayTime);
        float2 tg = SampleSparseTempAndG(vr, med, pSample, rayTime);

        float4 sigmaA4 = Scale4(baseSigmaA4, s.w);
        float4 sigmaS4 = Scale4(baseSigmaS4, s.w);
        if (s.x != 1.0f || s.y != 1.0f || s.z != 1.0f) {
            float4 alb4 = EvalRgbOrSpd4(scene, Vec3f(s.x, s.y, s.z), -1, heroLambda);
            sigmaS4 = Mul4(sigmaS4, alb4);
        }
        float4 sigmaT4 = Add4(sigmaA4, sigmaS4);
        mu4.x = fmaxf(mu4.x, sigmaT4.x);
        if (numCh >= 3u) {
            mu4.y = fmaxf(mu4.y, sigmaT4.y);
            mu4.z = fmaxf(mu4.z, sigmaT4.z);
        }
        if (numCh == 4u) {
            mu4.w = fmaxf(mu4.w, sigmaT4.w);
        }

        // Continuous tentative-collision volumetric emission:
        //   sigma_a(x) * Planck(T(x)) * blackbodyIntensity + med.emission * rho(x)
        if (s.w > 0.0f &&
            ((tg.x > 0.0f && med.blackbodyIntensity > 0.0f) || Luminance(med.emission) > 0.0f)) {
            candEmit4 = Add4(candEmit4, EvalHetMediumTentativeEmission4(
                                            scene, ray, med, m, stackMedId, topDielId, t, pSample,
                                            s.w, tg.x, sigmaA4, curW, tMaj4, rU, mu4, numCh,
                                            heroLambda, prevPdf, probVolNee, vr, transforms));
        }

        float sAc = ChannelAt4(sigmaA4, driveCh);
        float sSc = ChannelAt4(sigmaS4, driveCh);
        float muCNow = fmaxf(1e-6f, ChannelAt4(mu4, driveCh));
        float pS = Clamp(sSc / muCNow, 0.0f, 1.0f);
        float pA = Clamp(sAc / muCNow, 0.0f, 1.0f - pS);
        float uEvent = MediumRand01(rng);

        if (allowRealEvent) {
            if (uEvent < pS) {
                curW = Mul4(Mul4(curW, tMaj4), sigmaS4);
                rU = Mul4(Mul4(rU, tMaj4), sigmaS4);
                float denom = MeanChannels4(rU, numCh);
                out->weight4 = (denom > 1e-20f) ? Scale4(curW, 1.0f / denom) : zero4;
                out->emit4 = candEmit4;
                out->eventT = t;
                out->eventG = tg.y;
                out->scattered = true;
                out->absorbed = false;
                hitRealEvent = true;
                break;
            }
            if (uEvent < pS + pA) {
                out->weight4 = zero4;
                out->emit4 = candEmit4;
                out->eventT = t;
                out->scattered = false;
                out->absorbed = true;
                hitRealEvent = true;
                break;
            }
        }

        // Null collision
        float4 sigmaN4 = make_float4(fmaxf(0.0f, mu4.x - sigmaT4.x),
                                     (numCh >= 3u) ? fmaxf(0.0f, mu4.y - sigmaT4.y) : 0.0f,
                                     (numCh >= 3u) ? fmaxf(0.0f, mu4.z - sigmaT4.z) : 0.0f,
                                     (numCh == 4u) ? fmaxf(0.0f, mu4.w - sigmaT4.w) : 0.0f);
        curW = Mul4(Mul4(curW, tMaj4), sigmaN4);
        rU = Mul4(Mul4(rU, tMaj4), sigmaN4);
        float denom = MeanChannels4(rU, numCh);
        if (denom <= 1e-30f) {
            out->weight4 = zero4;
            out->emit4 = candEmit4;
            out->eventT = t;
            out->absorbed = allowRealEvent;
            return;
        }
        float invDenom = 1.0f / denom;
        curW = Scale4(curW, invDenom);
        rU = Scale4(rU, invDenom);

        // Unbiased Russian Roulette on very long low-throughput null walks
        if (steps > 64u && MaxComponent4(curW) < 0.05f) {
            float q = Clamp(MaxComponent4(curW), 0.05f, 0.95f);
            float uRr = MediumRand01(rng);
            if (allowRealEvent && uRr >= q) {
                out->weight4 = zero4;
                out->emit4 = candEmit4;
                out->eventT = t;
                out->scattered = false;
                out->absorbed = true;
                hitRealEvent = true;
                break;
            }
            curW = Scale4(curW, 1.0f / q);
        }
    }

    if (!hitRealEvent) {
        float denom = MeanChannels4(rU, numCh);
        out->weight4 = (denom > 1e-20f) ? Scale4(curW, 1.0f / denom) : zero4;
        out->emit4 = candEmit4;
    }
}

__device__ __noinline__ void TrackRayThroughMedia(const DeviceSceneView& scene, const Ray& ray,
                                                  int32_t stackMedId, uint32_t topDielId,
                                                  uint32_t seed, float heroLambda, float rayTime,
                                                  float prevPdf, bool applyEmissiveVolMis,
                                                  float4 origBeta4, MediaTrackResult* outRes) {
    float4 one4 = (heroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                      : ((heroLambda > 0.0f) ? make_float4(1.0f, 1.0f, 1.0f, 1.0f)
                                                             : make_float4(1.0f, 1.0f, 1.0f, 0.0f));
    float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float4 chanProbs{};
    uint32_t numCh = 3u;
    ComputeMillerChannelProbs(origBeta4, heroLambda, &chanProbs, &numCh);

    bool scattered = false;
    bool absorbed = false;
    float bestT = ray.tMax;
    uint32_t bestMed = 0xFFFFFFFFu;
    float bestG = 0.0f;
    float bestSegT0 = 0.0f;
    float bestSegT1 = ray.tMax;
    float bestPdfTrans = 0.0f;
    float4 bestWeight4 = one4;
    float4 bestEmit4 = zero4;
    float4 accumHetExitW4 = one4;
    float4 accumOtherEmit4 = zero4;

    const GpuVolumeResources* vr = scene.volumeRes;
    const GpuMediumTransform* transforms =
        (vr != nullptr && vr->transformCount > 0u) ? vr->transforms : nullptr;
    float probVolNee = applyEmissiveVolMis ? ComputeEmissiveVolProb(scene) : 0.0f;

    // Pass 1: find earliest interaction (bestT, bestMed) across all overlapping media.
    // Never fold earlier exiting media into accumHetExitW4 / accumOtherEmit4 when mediumCount > 1,
    // because a later medium may shorten bestT.
    for (uint32_t m = 0u; m < scene.mediumCount; ++m) {
        const GpuMedium& med = scene.media[m];
        bool isStackMed = (static_cast<int32_t>(m) == stackMedId);
        if (med.isMeshBounded != 0u && !isStackMed) continue;
        float fullT0 = 0.0f;
        float fullT1 = 0.0f;
        if (!IntersectActiveMediumInterval(ray.o, ray.d, ray.tMax, med, isStackMed, &fullT0,
                                           &fullT1, transforms)) {
            continue;
        }
        if (fullT0 >= bestT - 1e-5f) continue;
        float t0 = fullT0;
        float t1 = fminf(fullT1, bestT);
        if (t1 <= t0 + 1e-5f) continue;

        if (static_cast<MediumType>(med.type) == MediumType::kHomogeneous) {
            float4 baseSigmaA4, baseSigmaS4, baseSigmaT4;
            EvalMediumSpectralParams4(scene, med, heroLambda, &baseSigmaA4, &baseSigmaS4,
                                      &baseSigmaT4);
            if (MaxComponent4(baseSigmaS4) <= 1e-7f) {
                continue;
            }
            uint32_t rng = HashCombine(seed, m * 0x9E3779B9u + 1u) ^ 0x6C8E9CF5u;
            uint32_t driveCh = SampleMillerChannel(chanProbs, numCh, MediumRand01(rng));
            float ss = ChannelAt4(baseSigmaS4, driveCh);
            float dist =
                (ss > 1e-7f) ? (-logf(fmaxf(1e-7f, 1.0f - MediumRand01(rng))) / ss) : kInfinity;
            float tSample = t0 + dist;
            if (tSample < t1 && tSample < bestT) {
                float4 trS4 = SafeMediumExp4(baseSigmaS4, dist, heroLambda);
                float4 trT4 = SafeMediumExp4(baseSigmaT4, dist, heroLambda);
                float pdf = ComputeHomogeneousPdfTrans(chanProbs, numCh, baseSigmaS4, trS4);
                if (pdf > 1e-12f) {
                    bestT = tSample;
                    bestMed = m;
                    scattered = true;
                    absorbed = false;
                    bestG = med.g;
                    bestSegT0 = fullT0;
                    bestSegT1 = fullT1;
                    bestPdfTrans = pdf;
                    bestWeight4 = Scale4(Mul4(trT4, baseSigmaS4), 1.0f / pdf);
                    bestEmit4 = zero4;
                }
            }
        } else if (vr != nullptr && med.volumeIdx >= 0 &&
                   static_cast<uint32_t>(med.volumeIdx) < vr->sparseVolumeCount) {
            HetTrackResult hr{};
            TrackSingleHetMedium(scene, ray, m, stackMedId, topDielId, t0, t1, seed, heroLambda,
                                 rayTime, prevPdf, probVolNee, chanProbs, numCh, true, &hr);
            if (hr.scattered) {
                bestT = hr.eventT;
                bestMed = m;
                scattered = true;
                absorbed = false;
                bestG = hr.eventG;
                bestSegT0 = fullT0;
                bestSegT1 = fullT1;
                bestPdfTrans = 0.0f;
                bestWeight4 = hr.weight4;
                bestEmit4 = hr.emit4;
            } else if (hr.absorbed) {
                bestT = hr.eventT;
                bestMed = m;
                scattered = false;
                absorbed = true;
                bestWeight4 = zero4;
                bestEmit4 = hr.emit4;
            } else if (scene.mediumCount == 1u) {
                accumHetExitW4 = hr.weight4;
                accumOtherEmit4 = hr.emit4;
            }
        }
    }

    // Pass 2: with bestT finalized, integrate every overlapping medium strictly on [0, bestT].
    float4 homCorr4 = one4;
    float4 homEmit4 = zero4;
    float4 dielSigma4 = zero4;
    if (topDielId != kAirMediumEntry && scene.materials != nullptr) {
        const Vec3f dSig = scene.materials[topDielId].attenuationSigma;
        if (dSig.x > 0.0f || dSig.y > 0.0f || dSig.z > 0.0f) {
            dielSigma4 = EvalRgbOrSpd4(scene, dSig, -1, heroLambda);
        }
    }

    for (uint32_t m = 0u; m < scene.mediumCount; ++m) {
        const GpuMedium& med = scene.media[m];
        bool isStackMed = (static_cast<int32_t>(m) == stackMedId);
        if (med.isMeshBounded != 0u && !isStackMed) continue;

        float fullT0 = 0.0f;
        float fullT1 = 0.0f;
        if (!IntersectActiveMediumInterval(ray.o, ray.d, ray.tMax, med, isStackMed, &fullT0,
                                           &fullT1, transforms)) {
            continue;
        }
        if (fullT0 >= bestT - 1e-5f) continue;
        float segEnd = fminf(fullT1, bestT);
        float segLen = segEnd - fullT0;
        if (segLen <= 1e-5f) continue;

        if (static_cast<MediumType>(med.type) == MediumType::kHomogeneous) {
            float4 sA4, sS4, sigmaT4;
            EvalMediumSpectralParams4(scene, med, heroLambda, &sA4, &sS4, &sigmaT4);

            // Analytical homogeneous emission strictly on [fullT0, segEnd], including enclosing
            // dielectric Beer-Lambert absorption and any upstream homogeneous absorbers.
            if (Luminance(med.emission) > 0.0f) {
                float4 preTr4 = EvalOtherHomAbsorbAndBeerLambert4(
                    scene, ray, stackMedId, topDielId, m, fullT0, heroLambda, transforms);
                float4 effSigmaT4 = Add4(sigmaT4, dielSigma4);
                float4 trSeg = SafeMediumExp4(effSigmaT4, segLen, heroLambda);
                float4 medEm4 = Mul4(EvalRgbOrSpd4(scene, med.emission, -1, heroLambda), preTr4);
                auto emitComp = [&](float em, float st, float tr) -> float {
                    if (st > 1e-6f) return em * (1.0f - tr) / st;
                    return isfinite(segLen) ? (em * segLen) : 0.0f;
                };
                homEmit4.x += emitComp(medEm4.x, effSigmaT4.x, trSeg.x);
                if (numCh >= 3u) {
                    homEmit4.y += emitComp(medEm4.y, effSigmaT4.y, trSeg.y);
                    homEmit4.z += emitComp(medEm4.z, effSigmaT4.z, trSeg.z);
                }
                if (numCh == 4u) {
                    homEmit4.w += emitComp(medEm4.w, effSigmaT4.w, trSeg.w);
                }
            }

            if (m == bestMed) continue;
            float4 trM = SafeMediumExp4(sigmaT4, segLen, heroLambda);
            if (MaxComponent4(sS4) <= 1e-7f) {
                homCorr4 = Mul4(homCorr4, trM);
            } else {
                float4 trS = SafeMediumExp4(sS4, segLen, heroLambda);
                float pMiss = ComputeHomogeneousMissProb(chanProbs, numCh, trS);
                if (pMiss > 1e-12f) {
                    homCorr4 = Mul4(homCorr4, Scale4(trM, 1.0f / pMiss));
                } else {
                    homCorr4 = zero4;
                }
            }
        } else if (m != bestMed && scene.mediumCount > 1u && vr != nullptr && med.volumeIdx >= 0 &&
                   static_cast<uint32_t>(med.volumeIdx) < vr->sparseVolumeCount) {
            HetTrackResult hr{};
            TrackSingleHetMedium(scene, ray, m, stackMedId, topDielId, fullT0, segEnd, seed,
                                 heroLambda, rayTime, prevPdf, probVolNee, chanProbs, numCh, false,
                                 &hr);
            accumHetExitW4 = Mul4(accumHetExitW4, hr.weight4);
            accumOtherEmit4 = Add4(accumOtherEmit4, hr.emit4);
        }
    }

    float4 totalEmit4 = Add4(homEmit4, Add4(accumOtherEmit4, bestEmit4));
    outRes->emission4 = Mul4(origBeta4, totalEmit4);
    outRes->scatterT = bestT;
    outRes->scatterG = bestG;
    outRes->scatterMedIdx = bestMed;
    outRes->segT0 = bestSegT0;
    outRes->segT1 = bestSegT1;
    outRes->pdfTrans = bestPdfTrans;

    if (absorbed) {
        outRes->beta4 = zero4;
        outRes->scattered = false;
        return;
    }

    float4 combinedW = Mul4(homCorr4, accumHetExitW4);
    if (scattered) {
        combinedW = Mul4(combinedW, bestWeight4);
    }
    outRes->beta4 = Mul4(origBeta4, combinedW);
    outRes->scattered = scattered;
}

PBRT_D uint32_t SampleLightBvhLeafByPower(const LightBVHNode* lightNodes, float uPick) {
    uint32_t nodeIdx = 0u;
    float u = Clamp(uPick, 0.0f, 0.999999f);
    while (lightNodes[nodeIdx].isLeaf == 0u) {
        uint32_t leftIdx = nodeIdx + 1u;
        uint32_t rightIdx = lightNodes[nodeIdx].leftOrLight;
        float wL = fmaxf(0.0f, lightNodes[leftIdx].phi);
        float wR = fmaxf(0.0f, lightNodes[rightIdx].phi);
        float sum = wL + wR;
        float pL = (sum > 0.0f) ? (wL / sum) : 0.5f;
        if (pL >= 1.0f || (pL > 0.0f && u < pL)) {
            u = Clamp(u / fmaxf(pL, 1e-6f), 0.0f, 0.999999f);
            nodeIdx = leftIdx;
        } else {
            float pR = 1.0f - pL;
            u = Clamp((u - pL) / fmaxf(pR, 1e-6f), 0.0f, 0.999999f);
            nodeIdx = rightIdx;
        }
    }
    return nodeIdx;
}

struct EquiangularLightPoint {
    Point3f pos{0.0f};
    Vec2f triBary{0.0f};
    float triTexPdf = 1.0f;
    uint32_t lightIdx = 0u;
    bool isPunctual = false;
    bool isDelta = false;
};

PBRT_D bool SampleEquiangularLightPoint(const DeviceSceneView& scene, const LightBVHNode& leaf,
                                        const Vec2f& uPos, EquiangularLightPoint* out) {
    out->isPunctual = (leaf.isLeaf == 2u);
    out->lightIdx = leaf.leftOrLight;
    out->triBary = Vec2f(0.0f);
    out->triTexPdf = 1.0f;
    if (out->isPunctual) {
        if (scene.punctualLights == nullptr || out->lightIdx >= scene.punctualLightCount) {
            return false;
        }
        if (!IsPunctualLightVisible(scene.passRes, out->lightIdx, kVisVolume)) return false;
        const GpuPunctualLight pl = scene.punctualLights[out->lightIdx];
        auto pt = static_cast<PunctualLightType>(pl.type);
        if (pt != PunctualLightType::kPoint && pt != PunctualLightType::kSpot) {
            return false; // Analytic solid-angle lights handled by free-flight NEE (misFf = 1)
        }
        out->pos = pl.position;
        out->isDelta = true;
        return true;
    }
    if (scene.lights == nullptr || out->lightIdx >= scene.lightCount) return false;
    if (!IsAreaLightVisible(scene.passRes, out->lightIdx, kVisVolume)) return false;
    const GpuAreaLight light = scene.lights[out->lightIdx];
    Vec2f uTri = uPos;
    if (light.distId >= 0 && scene.lightAliasEntries != nullptr &&
        scene.lightAliasDescs != nullptr &&
        static_cast<uint32_t>(light.distId) < scene.lightAliasDescCount) {
        uTri = SampleAliasTable2D(scene.lightAliasEntries, scene.lightAliasDescs[light.distId],
                                  uPos, &out->triTexPdf);
    }
    out->triBary = SampleUniformTriangle(uTri);
    float b0 = out->triBary.x;
    float b1 = out->triBary.y;
    float b2 = 1.0f - b0 - b1;
    out->pos = b0 * light.v0 + b1 * light.v1 + b2 * light.v2;
    out->isDelta = false;
    return true;
}

struct EquiangularLightEval {
    Vec3f wi{0.0f};
    Vec3f rad{0.0f};
    Vec3f texCol{1.0f};
    bool hasTexCol = false;
    int32_t spdId = -1;
    float tShadowMax = 0.0f;
    float surfSolidPdf = 1.0f;
    float bvhPmf = 1.0f;
};

PBRT_D bool EvalEquiangularLightAtSample(const DeviceSceneView& scene,
                                         const EquiangularLightPoint& lp, const Point3f& pEq,
                                         const Vec2f& uPos, EquiangularLightEval* out) {
    *out = EquiangularLightEval{};
    if (lp.isPunctual) {
        const GpuPunctualLight pl = scene.punctualLights[lp.lightIdx];
        PunctualSampleResult ps = SamplePunctualLightDist(pl, pEq, 0.0f, Normal3f(0.0f, 1.0f, 0.0f),
                                                          uPos, scene.textures, scene.textureCount);
        if (!ps.valid) return false;
        out->wi = ps.wi;
        out->rad = ps.radiance;
        if (ps.profileScale.x != 1.0f || ps.profileScale.y != 1.0f || ps.profileScale.z != 1.0f) {
            out->texCol = ps.profileScale;
            out->hasTexCol = true;
        }
        out->spdId = pl.spdId;
        out->tShadowMax = ps.tMax;
        out->surfSolidPdf = 1.0f;
        out->bvhPmf =
            LightBVHPmfPunctual(scene.lightNodes, scene.punctualLights, scene.lightNodeCount, pEq,
                                Normal3f(0.0f, 1.0f, 0.0f), false, lp.lightIdx);
        return true;
    }
    const GpuAreaLight light = scene.lights[lp.lightIdx];
    Vec3f seg = lp.pos - pEq;
    float seg2 = LengthSquared(seg);
    if (seg2 <= 1e-8f) return false;
    float segLen = sqrtf(seg2);
    out->wi = seg / segLen;
    float dotL = Dot(light.normal, -out->wi);
    float cosL = light.IsDoubleSided() ? fabsf(dotL) : dotL;
    if (cosL <= 0.0f) return false;
    out->rad = light.radiance;
    out->spdId = light.spdId;
    if (light.emissiveTexId >= 0 &&
        static_cast<uint32_t>(light.emissiveTexId) < scene.textureCount) {
        float b0 = lp.triBary.x;
        float b1 = lp.triBary.y;
        float b2 = 1.0f - b0 - b1;
        Vec2f triUv = b0 * light.uv0 + b1 * light.uv1 + b2 * light.uv2;
        float4 emTex = SampleTexDev(scene, light.emissiveTexId, triUv.x, triUv.y);
        out->texCol = Vec3f(emTex.x, emTex.y, emTex.z);
        out->hasTexCol = true;
        out->rad *= out->texCol;
    }
    if (Luminance(out->rad) <= 0.0f && out->spdId < 0) return false;
    float areaPdf = lp.triTexPdf / fmaxf(light.area, 1e-10f);
    out->surfSolidPdf = areaPdf * seg2 / cosL;
    if (out->surfSolidPdf <= 1e-10f) return false;
    out->tShadowMax = segLen * 0.999f;
    out->bvhPmf = LightBVHPmf(scene.lightNodes, scene.lights, scene.lightNodeCount, pEq,
                              Normal3f(0.0f, 1.0f, 0.0f), false, lp.lightIdx);
    return true;
}

// ---------------------------------------------------------------------------
// Power-weighted LightBVH sampling + Equiangular NEE pass (Homogeneous media)
// ---------------------------------------------------------------------------
PBRT_D_NOINLINE void
EvalEquiangularMediaNEE(const DeviceSceneView& scene, const Ray& ray, int32_t stackMedId,
                        float4 origBeta4, uint4 meta, uint4 cfg, float4 scalars,
                        const MediumStackRef& medRef, ShadowRayQueue::View shadowQ,
                        const GpuPassFilmView* passFilm = nullptr, uint32_t curPathState = 0u) {
    uint32_t depth = meta.x;
    uint32_t sampleIdx = meta.y;
    uint32_t pix = meta.z;
    uint32_t seed = meta.w;
    uint32_t surfDepth = cfg.x;
    uint32_t volDepth = cfg.y;
    uint32_t activeWidth = cfg.z;
    uint32_t samplerCfg = cfg.w;
    float hitT = scalars.x;
    float indirectClamp = scalars.y;
    float rayTime = scalars.z;
    float heroLambda = scalars.w;
    if (scene.lightNodeCount == 0u || scene.lightNodes == nullptr || scene.probLightBvh <= 0.0f) {
        return;
    }
    float totalBvhPower = scene.lightNodes[0].phi;
    if (totalBvhPower <= 1e-12f) return;

    const GpuVolumeResources* vr = scene.volumeRes;
    const GpuMediumTransform* transforms =
        (vr != nullptr && vr->transformCount > 0u) ? vr->transforms : nullptr;

    float4 chanProbs{};
    uint32_t numCh = 3u;
    ComputeMillerChannelProbs(origBeta4, heroLambda, &chanProbs, &numCh);
    uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);
    QmcEquiangularDims eqQmc = QmcEquiangular(depth);
    Vec3f wo = -ray.d;
    bool isPrimaryScatter = (surfDepth == 0u && volDepth == 0u);
    uint32_t shadowFlags =
        kShadowFlagVolume |
        (isPrimaryScatter ? (kShadowFlagDirect | kShadowFlagPrimaryVolScatter) : 0u);

    for (uint32_t m = 0u; m < scene.mediumCount; ++m) {
        const GpuMedium& med = scene.media[m];
        if (static_cast<MediumType>(med.type) != MediumType::kHomogeneous) continue;
        bool isStackMed = (static_cast<int32_t>(m) == stackMedId);
        if (med.isMeshBounded != 0u && !isStackMed) continue;

        float t0 = 0.0f;
        float t1 = 0.0f;
        if (!IntersectActiveMediumInterval(ray.o, ray.d, hitT, med, isStackMed, &t0, &t1,
                                           transforms)) {
            continue;
        }
        float4 sA4, sS4, sigmaT4;
        EvalMediumSpectralParams4(scene, med, heroLambda, &sA4, &sS4, &sigmaT4);
        if (MaxComponent4(sS4) <= 1e-7f) continue;

        uint32_t mSeed = HashCombine(seed, m * 0x517CC1B7u + 0x2C1B3C6Du);
        float uPick = SampleQmc1D(sampleKey, eqQmc.LightPick(), mSeed, samplerCfg);
        Vec2f uPos = SampleQmc2D(sampleKey, eqQmc.LightPos(), mSeed, samplerCfg);
        float uEq =
            SampleQmc1D(sampleKey, eqQmc.Distance(), HashCombine(mSeed, 0x94D049BBu), samplerCfg);

        // Traverse LightBVH by pure node power so eqPmf == leaf.power / root.power
        uint32_t nodeIdx = SampleLightBvhLeafByPower(scene.lightNodes, uPick);
        const LightBVHNode leaf = scene.lightNodes[nodeIdx];
        float eqPmf = leaf.phi / totalBvhPower;
        if (eqPmf <= 1e-12f) continue;

        EquiangularLightPoint lp{};
        if (!SampleEquiangularLightPoint(scene, leaf, uPos, &lp)) continue;

        float tEq = 0.0f;
        float pdfEq = 0.0f;
        if (!SampleEquiangular(ray.o, ray.d, t0, t1, lp.pos, uEq, &tEq, &pdfEq)) {
            continue;
        }
        Point3f pEq = ray.o + tEq * ray.d;

        EquiangularLightEval le{};
        if (!EvalEquiangularLightAtSample(scene, lp, pEq, uPos, &le)) continue;

        PhaseParams phaseP = BuildPhaseParams(med, med.g);
        float phaseVal = EvalPhase(phaseP, wo, le.wi);
        if (phaseVal <= 0.0f) continue;

        float4 trM4 = SafeMediumExp4(sigmaT4, tEq - t0, heroLambda);
        float4 trS4 = SafeMediumExp4(sS4, tEq - t0, heroLambda);
        float pFf = ComputeHomogeneousPdfTrans(chanProbs, numCh, sS4, trS4);

        float pEqJoint = pdfEq * eqPmf;
        float pFfJoint = pFf * (scene.probLightBvh * le.bvhPmf);
        float misEq = PowerHeuristic(1, pEqJoint, 1, pFfJoint);
        float misLightPhase =
            lp.isDelta
                ? 1.0f
                : PowerHeuristic(1, scene.probLightBvh * le.bvhPmf * le.surfSolidPdf, 1, phaseVal);
        float denom = pEqJoint * le.surfSolidPdf;
        if (denom <= 1e-12f) continue;

        float4 scatterBeta4 = Mul4(origBeta4, Mul4(trM4, sS4));
        if (scene.mediumCount > 1u) {
            for (uint32_t om = 0u; om < scene.mediumCount; ++om) {
                if (om == m) continue;
                const GpuMedium omed = scene.media[om];
                bool oStack = (static_cast<int32_t>(om) == stackMedId);
                if (omed.isMeshBounded != 0u && !oStack) continue;
                scatterBeta4 =
                    Mul4(scatterBeta4, EvaluateSingleMediumTransmittance4(
                                           scene, om, Ray(ray.o, ray.d, tEq),
                                           mSeed ^ (om * 0x9E3779B9u), heroLambda, rayTime));
            }
        }
        scatterBeta4 = ApplyDielectricBeerLambert4(scene, medRef, tEq, heroLambda, scatterBeta4);

        float scalarW = (phaseVal * misEq * misLightPhase) / denom;
        bool isIndirect = (surfDepth > 0u || volDepth > 0u);
        bool useSpd = (heroLambda != 0.0f && le.spdId >= 0 && scene.spectralCurves != nullptr &&
                       static_cast<uint32_t>(le.spdId) < scene.spectralCurveCount);
        uint32_t eqPackedLight = PackShadowLinkLight(
            lp.isPunctual ? kShadowLightKindPunctual : kShadowLightKindArea, lp.lightIdx);
        PushScalarNeeShadow(scene, shadowQ, Ray(pEq, le.wi, le.tShadowMax),
                            (useSpd && le.hasTexCol) ? le.texCol : le.rad, 0.0f, le.spdId,
                            useSpd && le.hasTexCol, scatterBeta4, scalarW, isIndirect,
                            indirectClamp, pix | shadowFlags, rayTime, heroLambda, medRef,
                            eqPackedLight, passFilm, curPathState, kLpeVolume);
    }
}

struct VolumeNeeSample {
    UnifiedNeeSample base;
    Point3f lightPoint{0.0f};
    float bvhPmf = 0.0f;
    float eqPmf = 0.0f;
    bool eqEligible = false;
};

PBRT_D_NOINLINE void SampleVolumeLightBvhNEE(const DeviceSceneView& scene, const Point3f& p,
                                             float uBvh, const Vec2f& uLightPos, bool spectralMode,
                                             VolumeNeeSample* outPtr) {
    VolumeNeeSample out{};
    LightSampleResult ls = SampleLightBVH(
        scene.lightNodes, scene.lights, scene.punctualLights, scene.lightAliasEntries,
        scene.lightAliasDescs, scene.textures, scene.textureCount, scene.lightNodeCount, p, 0.0f,
        Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f), false, uBvh, uLightPos);
    PackLightBvhNeeSample(scene, ls, spectralMode, &out.base, kVisVolume);
    if (out.base.valid) {
        bool eqOk = false;
        float leafPower = 0.0f;
        if (ls.isPunctual) {
            if (scene.punctualLights != nullptr && ls.lightIdx < scene.punctualLightCount) {
                const GpuPunctualLight pl = scene.punctualLights[ls.lightIdx];
                auto pt = static_cast<PunctualLightType>(pl.type);
                if (pt == PunctualLightType::kPoint || pt == PunctualLightType::kSpot) {
                    eqOk = true;
                    leafPower = (pl.leafNodeIdx < scene.lightNodeCount)
                                    ? scene.lightNodes[pl.leafNodeIdx].phi
                                    : 0.0f;
                }
            }
        } else {
            eqOk = true;
            if (scene.lights != nullptr && ls.lightIdx < scene.lightCount) {
                uint32_t lnIdx = scene.lights[ls.lightIdx].leafNodeIdx;
                leafPower = (lnIdx < scene.lightNodeCount) ? scene.lightNodes[lnIdx].phi : 0.0f;
            }
        }
        out.lightPoint = ls.lightPoint;
        out.bvhPmf = ls.pmf;
        float rootPower = scene.lightNodes[0].phi;
        out.eqPmf = (eqOk && rootPower > 1e-12f) ? (leafPower / rootPower) : 0.0f;
        out.eqEligible = (eqOk && out.eqPmf > 1e-12f);
    }
    *outPtr = out;
}

PBRT_D_NOINLINE void SampleVolumeLightNonBvhNEE(const DeviceSceneView& scene, const Point3f& p,
                                                float uLightPick, const Vec2f& uLightPos,
                                                bool spectralMode, float rayTime, float heroLambda,
                                                UnifiedNeeSample* outPtr) {
    SampleNonBvhLightNEECore(scene, p, 0.0f, Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f),
                             false, uLightPick, uLightPos, spectralMode, rayTime, heroLambda,
                             outPtr, kVisVolume);
}

PBRT_D_NOINLINE void ShadeVolumeScatterNeeStep(const VolumeScatterViews* __restrict__ views,
                                               uint32_t i, float4 beta4, float heroLambda,
                                               uint32_t pix, uint32_t depthState,
                                               uint32_t sampleKey, QmcBounceDims qmc, uint32_t seed,
                                               float indirectClamp, bool enableEquiangular) {
    const DeviceSceneView& scene = views->scene;
    const VolumeScatterQueue::View& vq = views->volScatterQ;
    const ShadowRayQueue::View& shadowQ = views->shadowQ;
    const uint32_t samplerCfg = views->film.samplerCfg;
    const GpuPassFilmView* passFilm = views->film.passFilm;
    Vec2f uLightPos = SampleQmc2D(sampleKey, qmc.LightPos(), seed, samplerCfg);
    float uLightPick = SampleQmc1D(sampleKey, qmc.LightPick(), seed, samplerCfg);
    Point3f pScatter(vq.px[i], vq.py[i], vq.pz[i]);
    float rayTime = vq.rayTime[i];

    bool hasBvh =
        (scene.lightNodeCount > 0u && scene.lightNodes != nullptr && scene.probLightBvh > 0.0f);
    float bvhStart = scene.probEnv + scene.probSunDisk;
    VolumeNeeSample vnee{};
    if (hasBvh && uLightPick >= bvhStart && uLightPick < (bvhStart + scene.probLightBvh)) {
        float uBvh =
            Clamp((uLightPick - bvhStart) / fmaxf(scene.probLightBvh, 1e-6f), 0.0f, 0.999999f);
        SampleVolumeLightBvhNEE(scene, pScatter, uBvh, uLightPos, heroLambda != 0.0f, &vnee);
    } else {
        SampleVolumeLightNonBvhNEE(scene, pScatter, uLightPick, uLightPos, heroLambda != 0.0f,
                                   rayTime, heroLambda, &vnee.base);
    }
    if (!vnee.base.valid) return;

    uint32_t medIdx = vq.mediumIdx[i];
    float gLocal = vq.gLocal[i];
    PhaseParams phaseP{};
    if (scene.media != nullptr && medIdx < scene.mediumCount) {
        phaseP = BuildPhaseParams(scene.media[medIdx], gLocal);
    } else {
        phaseP.g = gLocal;
    }
    Vec3f wo(vq.wox[i], vq.woy[i], vq.woz[i]);
    float phaseVal = EvalPhase(phaseP, wo, vnee.base.wi);
    if (phaseVal <= 0.0f) return;

    float misWeight = vnee.base.isDelta ? 1.0f : PowerHeuristic(1, vnee.base.pdf, 1, phaseVal);
    float pdfTrans = vq.pdfTrans[i];
    if (enableEquiangular && vnee.eqEligible && pdfTrans > 0.0f) {
        Point3f segO(vq.segOx[i], vq.segOy[i], vq.segOz[i]);
        float pdfEq =
            PdfEquiangular(segO, -wo, vq.segT0[i], vq.segT1[i], vnee.lightPoint, vq.scatterT[i]);
        if (pdfEq > 0.0f) {
            float pFfJoint = pdfTrans * (scene.probLightBvh * vnee.bvhPmf);
            float pEqJoint = pdfEq * vnee.eqPmf;
            misWeight *= PowerHeuristic(1, pFfJoint, 1, pEqJoint);
        }
    }

    float scalarW = phaseVal * misWeight / vnee.base.pdf;
    bool isPrimaryScatter =
        (UnpackSurfaceDepth(depthState) == 0u && UnpackVolDepth(depthState) == 0u);
    bool isIndirect = !isPrimaryScatter;
    uint32_t shadowFlags =
        kShadowFlagVolume |
        (isPrimaryScatter ? (kShadowFlagDirect | kShadowFlagPrimaryVolScatter) : 0u);
    MediumStackRef medRef{vq.medStackIds, vq.medStackMeta, vq.capacity, i};
    uint32_t curPathState = (vq.pathState != nullptr) ? vq.pathState[i] : 0u;
    PushScalarNeeShadow(scene, shadowQ, Ray(vnee.base.shadowOrig, vnee.base.wi, vnee.base.tMax),
                        vnee.base.radiance, vnee.base.radianceW, vnee.base.spdId,
                        vnee.base.hasTexScale, beta4, scalarW, isIndirect, indirectClamp,
                        pix | shadowFlags, rayTime, heroLambda, medRef, vnee.base.packedShadowLight,
                        passFilm, curPathState, kLpeVolume);
}

PBRT_D_NOINLINE void ShadeVolumeScatterBounceStep(const VolumeScatterViews* __restrict__ views,
                                                  uint32_t i, float4 beta4, float heroLambda,
                                                  uint32_t pix, uint32_t depthState,
                                                  uint32_t sampleKey, QmcBounceDims qmc,
                                                  uint32_t seed, int rrStartDepth) {
    const DeviceSceneView& scene = views->scene;
    const VolumeScatterQueue::View& vq = views->volScatterQ;
    const RayQueue::View& nextRays = views->nextRays;
    const uint32_t samplerCfg = views->film.samplerCfg;
    const GpuPassFilmView* passFilm = views->film.passFilm;
    uint32_t volDepth = UnpackVolDepth(depthState);
    Vec2f uPhase = SampleQmc2D(sampleKey, qmc.Bsdf(), HashCombine(seed, 0x94D049BBu), samplerCfg);
    uint32_t medIdx = vq.mediumIdx[i];
    float gLocal = vq.gLocal[i];
    PhaseParams phaseP{};
    if (scene.media != nullptr && medIdx < scene.mediumCount) {
        phaseP = BuildPhaseParams(scene.media[medIdx], gLocal);
    } else {
        phaseP.g = gLocal;
    }
    Vec3f wo(vq.wox[i], vq.woy[i], vq.woz[i]);
    Vec3f wi(0.0f);
    float phasePdf = 0.0f;
    SamplePhase(phaseP, wo, uPhase, &wi, &phasePdf);
    if (phasePdf <= 1e-6f || !IsFinite(wi)) return;

    float4 newBeta4 = beta4;
    if (static_cast<int>(volDepth) + 1 >= rrStartDepth) {
        float qRR = Clamp(MaxComponent4(newBeta4), 0.05f, 0.95f);
        float uRR =
            SampleQmc1D(sampleKey, qmc.Choice(), HashCombine(seed, 0xBF58476Du), samplerCfg);
        if (uRR > qRR) return;
        newBeta4 = Scale4(newBeta4, 1.0f / qRR);
    }
    Point3f pScatter(vq.px[i], vq.py[i], vq.pz[i]);
    float coneSpread = vq.coneSpread[i];
    float nextConeWidth = vq.coneWidth[i] + vq.scatterT[i] * coneSpread;
    MediumStackRef medRef{vq.medStackIds, vq.medStackMeta, vq.capacity, i};
    uint32_t curPathState = (vq.pathState != nullptr) ? vq.pathState[i] : 0u;
    uint32_t nextPathState = SetPathNonSpecular(curPathState);
    if (passFilm != nullptr && (passFilm->passAovFlags & kPassAovLpe) != 0u &&
        passFilm->lpeDfa != nullptr) {
        nextPathState = WithLpeState(
            nextPathState, StepLpeDfa(passFilm->lpeDfa, UnpackLpeState(curPathState), kLpeVolume));
    }
    uint32_t dstIdx = PushNextRay(
        nextRays, Ray(pScatter, wi, kInfinity), BetaVec3(newBeta4), Normal3f(0.0f, 1.0f, 0.0f),
        phasePdf, pix, kPixelFlagMediumScatter, medRef,
        PackRayDepthState(UnpackSurfaceDepth(depthState), UnpackPassThroughCount(depthState),
                          volDepth + 1u, kVisVolume),
        nextConeWidth, coneSpread, vq.rayTime[i], heroLambda, newBeta4.w, nextPathState);
    if (nextRays.rayDiff != nullptr && dstIdx != 0xFFFFFFFFu) {
        StoreConeRayDiffDev(nextRays.rayDiff, dstIdx, pScatter, wi, nextConeWidth, coneSpread);
    }
}

__global__ __launch_bounds__(128, 4) void ShadeVolumeScatterKernel(
    const VolumeScatterViews* __restrict__ views, uint32_t depth, uint32_t sampleIdx,
    int volumeMaxDepth, int rrStartDepth, float indirectClamp, bool enableEquiangular) {
    if (views == nullptr) return;
    const DeviceSceneView& scene = views->scene;
    const VolumeScatterQueue::View& vq = views->volScatterQ;
    uint32_t rawCount = *vq.count;
    uint32_t count = (rawCount < vq.capacity) ? rawCount : vq.capacity;
    if (count == 0u) return;

    uint32_t activeWidth = views->film.activeWidth;
    uint32_t samplerCfg = views->film.samplerCfg;
    bool hasAnyLight = SceneHasAnyLight(scene);
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        float heroLambda = (vq.heroLambda != nullptr) ? vq.heroLambda[i] : 0.0f;
        float4 beta4 = make_float4(vq.betaR[i], vq.betaG[i], vq.betaB[i],
                                   (vq.betaW != nullptr) ? vq.betaW[i] : 0.0f);
        MediumStackRef medRef{vq.medStackIds, vq.medStackMeta, vq.capacity, i};

        beta4 = ApplyDielectricBeerLambert4(scene, medRef, vq.scatterT[i], heroLambda, beta4);
        if (MaxComponent4(beta4) <= 1e-6f || !IsFinite4(beta4)) continue;

        uint32_t pix = UnpackRayPixel(vq.pixelIdx[i]);
        uint32_t depthState = vq.rayDepthState[i];
        uint32_t seed = HashCombine(pix, HashCombine(sampleIdx * 0x9E3779B9u + depth, 0x85EBCA6Bu));
        uint32_t sampleKey = ComputeSampleKey(pix, activeWidth, sampleIdx, samplerCfg);
        QmcBounceDims qmc = QmcBounce(depth);

        if (hasAnyLight) {
            ShadeVolumeScatterNeeStep(views, i, beta4, heroLambda, pix, depthState, sampleKey, qmc,
                                      seed, indirectClamp, enableEquiangular);
        }

        if (static_cast<int>(UnpackVolDepth(depthState)) + 1 < volumeMaxDepth) {
            ShadeVolumeScatterBounceStep(views, i, beta4, heroLambda, pix, depthState, sampleKey,
                                         qmc, seed, rrStartDepth);
        }
    }
}

template <bool kTwoLevel>
PBRT_D_NOINLINE void ResolveMediumEndHitDev(const ClosestHitViews* __restrict__ views, uint32_t i,
                                            float hitT, float4 beta4, float rayTime,
                                            float heroLambda, uint32_t depthState,
                                            uint32_t rayFlags, uint32_t pix, uint32_t pathState) {
    const MediumRayQueue::View& mediumQ = views->mediumQ;
    Ray ray(Point3f(mediumQ.ox[i], mediumQ.oy[i], mediumQ.oz[i]),
            Vec3f(mediumQ.dx[i], mediumQ.dy[i], mediumQ.dz[i]), kInfinity);
    uint32_t prevNOct = mediumQ.prevNOct[i];
    float prevPdf = mediumQ.prevPdf[i];
    uint32_t triIdx = mediumQ.triIdx[i];
    uint32_t instIdx = mediumQ.instIdx[i];
    uint32_t prevObjId =
        (mediumQ.prevObjectId != nullptr) ? mediumQ.prevObjectId[i] : kNoLightLinkObjId;
    MediumStackRef medRef{mediumQ.medStackIds, mediumQ.medStackMeta, mediumQ.capacity, i};
    if (triIdx == 0xFFFFFFFFu) {
        PushMissItem(views->missQ, ray.d, BetaVec3(beta4), prevPdf, rayFlags, pix,
                     UnpackSurfaceDepth(depthState), heroLambda, beta4.w, ray.o, prevNOct,
                     UnpackVolDepth(depthState), GetRayVisMask(depthState), pathState, prevObjId);
    } else if (instIdx == kMediumHitAnalyticInst) {
        AnalyticLightHit ah{};
        ah.punctualIdx = triIdx;
        ah.t = hitT;
        ah.normal = Normal3f(mediumQ.errX[i], mediumQ.errY[i], mediumQ.errZ[i]);
        ah.uv = Vec2f(mediumQ.b1[i], mediumQ.b2[i]);
        ah.hit = true;
        ProcessAnalyticLightHit(views->scene, ray, prevNOct, prevPdf, rayFlags, BetaVec3(beta4),
                                pix, depthState, ah, medRef, views->lightQ, views->film, heroLambda,
                                beta4.w, pathState, prevObjId);
    } else {
        float coneWidth = mediumQ.coneWidth[i];
        float coneSpread = mediumQ.coneSpread[i];
        Vec3f pErr(mediumQ.errX[i], mediumQ.errY[i], mediumQ.errZ[i]);
        ClosestHitSurfaceGeom g{};
        if (!EvalClosestHitSurfaceGeomFromPtr<kTwoLevel>(&views->scene, ray, triIdx, instIdx, hitT,
                                                         mediumQ.b1[i], mediumQ.b2[i], pErr,
                                                         coneWidth, coneSpread, rayTime, &g)) {
            return;
        }
        FinalizeClosestHitSurfaceGeom<kTwoLevel, true>(
            views->scene, g, ray, prevNOct, prevPdf, rayFlags, BetaVec3(beta4), pix, depthState,
            triIdx, instIdx, mediumQ.b1[i], mediumQ.b2[i], medRef, coneSpread, views->lightQ,
            views->matteQ, views->glossyQ, views->glassMirrorQ, views->specialMatQ, views->film,
            rayTime, heroLambda, beta4.w, mediumQ.rayDiff, i, pathState, prevObjId);
    }
}

template <bool kTwoLevel>
__global__ __launch_bounds__(128, 2) void SampleMediumKernel(
    DeviceSceneView scene, const ClosestHitViews* __restrict__ views, uint32_t depth,
    uint32_t sampleIdx, float indirectClamp, bool enableEquiangular,
    VolumeScatterQueue::View volScatterQ, ShadowRayQueue::View shadowQ) {
    if (views == nullptr) return;
    const MediumRayQueue::View& mediumQ = views->mediumQ;
    const FilmBuffer::View& film = views->film;
    uint32_t rawCount = *mediumQ.count;
    uint32_t count = (rawCount < mediumQ.capacity) ? rawCount : mediumQ.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        Ray ray(Point3f(mediumQ.ox[i], mediumQ.oy[i], mediumQ.oz[i]),
                Vec3f(mediumQ.dx[i], mediumQ.dy[i], mediumQ.dz[i]), kInfinity);
        uint32_t packedPix = mediumQ.pixelIdx[i];
        uint32_t pix = UnpackRayPixel(packedPix);
        uint32_t rayFlags = UnpackRayFlags(packedPix);
        int32_t stackMedId = LoadTopMediumId(mediumQ.medStackIds, mediumQ.medStackMeta, i,
                                             scene.materials, scene.materialExt);
        float rayTime = (mediumQ.rayTime != nullptr) ? mediumQ.rayTime[i] : 0.0f;
        float heroLambda = (mediumQ.heroLambda != nullptr) ? mediumQ.heroLambda[i] : 0.0f;
        float4 origBeta4 = make_float4(mediumQ.betaR[i], mediumQ.betaG[i], mediumQ.betaB[i],
                                       (mediumQ.betaW != nullptr) ? mediumQ.betaW[i] : 0.0f);
        float hitT = mediumQ.hitT[i];
        float prevPdf = mediumQ.prevPdf[i];
        uint32_t depthState = (mediumQ.rayDepthState != nullptr) ? mediumQ.rayDepthState[i]
                                                                 : PackRayDepthState(depth, 0u);
        uint32_t surfDepth = UnpackSurfaceDepth(depthState);
        uint32_t volDepth = UnpackVolDepth(depthState);
        uint32_t pathState = (mediumQ.pathState != nullptr) ? mediumQ.pathState[i] : 0u;
        uint32_t seed = HashCombine(pix, HashCombine(sampleIdx * 0x9E3779B9u + depth, 0x85EBCA6Bu));
        MediumStackRef medRef{mediumQ.medStackIds, mediumQ.medStackMeta, mediumQ.capacity, i};

        if (enableEquiangular && scene.lightNodeCount > 0u) {
            EvalEquiangularMediaNEE(
                scene, ray, stackMedId, origBeta4, make_uint4(depth, sampleIdx, pix, seed),
                make_uint4(surfDepth, volDepth, film.activeWidth, film.samplerCfg),
                make_float4(hitT, indirectClamp, rayTime, heroLambda), medRef, shadowQ,
                film.passFilm, pathState);
        }

        bool isBounce =
            (surfDepth > 0u) || (volDepth > 0u) || ((rayFlags & kPixelFlagMediumScatter) != 0u);
        bool applyEmissiveVolMis = isBounce && ((rayFlags & kPixelFlagSpecular) == 0u) &&
                                   ((rayFlags & kPixelFlagRestirHandled) == 0u);

        MediaTrackResult tr{};
        uint32_t topDielId = LoadTopDielectricMatIdRef(medRef, scene.materials);
        TrackRayThroughMedia(scene, Ray(ray.o, ray.d, hitT), stackMedId, topDielId, seed,
                             heroLambda, rayTime, prevPdf, applyEmissiveVolMis, origBeta4, &tr);

        if (MeanActive4(tr.emission4, heroLambda) > 0.0f) {
            float4 em4 = isBounce ? ClampRadiance4(tr.emission4, indirectClamp) : tr.emission4;
            Vec3f em = (heroLambda != 0.0f) ? SpectralToLinearRGB4(em4, heroLambda) : BetaVec3(em4);
            AddFilmRadiance(film, pix, em, !isBounce);
            if (film.passFilm != nullptr &&
                (film.passFilm->passAovFlags & (kPassAovLightGroups | kPassAovLpe)) != 0u) {
                float fw = (film.curFilterWeight != nullptr) ? film.curFilterWeight[pix] : 1.0f;
                DepositPassRadianceFromPathDev(film.passFilm, fw, pix, em,
                                               UnpackLpeState(pathState), kLpeLightArea, 0u);
            }
            AddFilmVolumeRadiance(film, pix, em, false);
        }

        if (tr.scattered) {
            Point3f pScatter = ray.o + tr.scatterT * ray.d;
            PushVolumeScatterItem(volScatterQ, pScatter, -ray.d, BetaVec3(tr.beta4), tr.beta4.w,
                                  packedPix, depthState, tr.scatterMedIdx, tr.scatterG, rayTime,
                                  heroLambda, mediumQ.coneWidth[i], mediumQ.coneSpread[i], ray.o,
                                  tr.segT0, tr.segT1, tr.scatterT, tr.pdfTrans, medRef, pathState);
            continue;
        }

        if (MaxComponent4(tr.beta4) <= 1e-6f || !IsFinite4(tr.beta4)) continue;
        ResolveMediumEndHitDev<kTwoLevel>(views, i, hitT, tr.beta4, rayTime, heroLambda, depthState,
                                          rayFlags, pix, pathState);
    }
}

void LaunchSampleMedium(bool twoLevel, uint32_t grid, const DeviceSceneView& scene,
                        const ClosestHitViews* dViews, uint32_t depth, uint32_t sampleIdx,
                        float indirectClamp, bool enableEquiangular,
                        VolumeScatterQueue::View volScatterQ, ShadowRayQueue::View shadowQ,
                        cudaStream_t stream) {
    DispatchBool(twoLevel, [&](auto twoLevelTag) {
        constexpr bool kTwoLevel = decltype(twoLevelTag)::value;
        SampleMediumKernel<kTwoLevel>
            <<<grid, kBlockSize, 0, stream>>>(scene, dViews, depth, sampleIdx, indirectClamp,
                                              enableEquiangular, volScatterQ, shadowQ);
        CUDA_CHECK_LAST();
    });
}

void LaunchShadeVolumeScatter(uint32_t grid, const VolumeScatterViews* dViews, uint32_t depth,
                              uint32_t sampleIdx, int volumeMaxDepth, int rrStartDepth,
                              float indirectClamp, bool enableEquiangular, cudaStream_t stream) {
    ShadeVolumeScatterKernel<<<grid, kBlockSize, 0, stream>>>(
        dViews, depth, sampleIdx, volumeMaxDepth, rrStartDepth, indirectClamp, enableEquiangular);
    CUDA_CHECK_LAST();
}

} // namespace kernels
} // namespace pbrt
