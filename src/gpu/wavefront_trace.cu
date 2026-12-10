#include "accel/cwbvh_traversal.cuh"
#include "camera/realistic_camera.cuh"
#include "gpu/wavefront_common.cuh"
#include "gpu/wavefront_hit_shade.cuh"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "media/medium.cuh"
#include "sampling/pixel_filter.cuh"
#include "sampling/sampler.cuh"

namespace pbrt {
namespace kernels {

__global__ __launch_bounds__(1, 1) void ResetBounceQueuesKernel(
    uint32_t* missCount, uint32_t* hitLightCount, uint32_t* matteCount, uint32_t* glossyCount,
    uint32_t* glassMirrorCount, uint32_t* specialMatCount, uint32_t* sssRay0Count,
    uint32_t* mediumRayCount, uint32_t* shadowCount, uint32_t* nextRayCount, uint32_t* rayCursors) {
    *missCount = 0u;
    *hitLightCount = 0u;
    *matteCount = 0u;
    *glossyCount = 0u;
    *glassMirrorCount = 0u;
    if (specialMatCount != nullptr) *specialMatCount = 0u;
    if (sssRay0Count != nullptr) *sssRay0Count = 0u;
    if (mediumRayCount != nullptr) *mediumRayCount = 0u;
    *shadowCount = 0u;
    *nextRayCount = 0u;
    rayCursors[0] = 0u;
    rayCursors[1] = 0u;
    rayCursors[2] = 0u;
}

__global__ __launch_bounds__(1, 1) void ResetSssStepKernel(uint32_t* sssWalkCount,
                                                           uint32_t* nextSssRayCount,
                                                           uint32_t* sssRayCursor) {
    *sssWalkCount = 0u;
    *nextSssRayCount = 0u;
    *sssRayCursor = 0u;
}

__global__ __launch_bounds__(128, 6) void GenerateCameraRaysKernel(
    GpuCamera cam, RenderTile tile, uint32_t sampleIdx, PixelFilterType pixelFilter,
    float filterRadius, float filterSigma, float filterB, float filterC, RayQueue::View outRays,
    FilmBuffer::View film, bool adaptiveActive, bool enableSpectral) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;

    uint32_t x = tile.x + lx;
    uint32_t y = tile.y + ly;
    if (x >= cam.width || y >= cam.height) return;

    uint32_t pix = y * cam.width + x;
    if (adaptiveActive && film.pixelConverged != nullptr && film.pixelConverged[pix] != 0u) {
        return;
    }

    uint32_t raySlot = adaptiveActive ? WarpAtomicInc(outRays.count) : (ly * tile.w + lx);
    if (raySlot >= outRays.capacity) return;

    uint32_t seed = HashCombine(pix, 0x9E3779B9u);
    uint32_t sampleKey = ComputeSampleKey(pix, cam.width, sampleIdx, film.samplerCfg);
    Vec2f jitter = SampleQmc2D(sampleKey, 0u, seed, film.samplerCfg);
    FilterSample fs =
        SamplePixelFilterWeighted(pixelFilter, filterRadius, filterSigma, filterB, filterC, jitter);
    if (film.curFilterWeight != nullptr) film.curFilterWeight[pix] = fs.weight;
    if (film.filterWeightSum != nullptr) film.filterWeightSum[pix] += fs.weight;

    float uPx = (static_cast<float>(x) + 0.5f + fs.offset.x) / static_cast<float>(cam.width);
    float vPx = (static_cast<float>(y) + 0.5f + fs.offset.y) / static_cast<float>(cam.height);
    float sx = Lerp(uPx, cam.screenMinX, cam.screenMaxX);
    float sy = Lerp(vPx, cam.screenMaxY, cam.screenMinY);

    float rayTime = 0.0f;
    if (cam.hasMotion != 0u || cam.shutterClose > cam.shutterOpen) {
        rayTime = SampleQmc1D(sampleKey, 4u, HashCombine(seed, 0xA24BAED4u), film.samplerCfg);
    }
    Point3f camPos = (cam.hasMotion != 0u) ? Lerp(rayTime, cam.pos, cam.endPos) : cam.pos;
    Vec3f camFwd =
        (cam.hasMotion != 0u) ? Normalize(Lerp(rayTime, cam.forward, cam.endForward)) : cam.forward;
    Vec3f camRight =
        (cam.hasMotion != 0u) ? Normalize(Lerp(rayTime, cam.right, cam.endRight)) : cam.right;
    Vec3f camUp = (cam.hasMotion != 0u) ? Normalize(Lerp(rayTime, cam.up, cam.endUp)) : cam.up;

    Point3f orig = camPos;
    Vec3f dir(0.0f, 0.0f, -1.0f);
    float camWeight = 1.0f;
    auto camType = static_cast<CameraType>(cam.type);

    float heroLambda = 0.0f;
    bool lensDispersed = false;
    if (enableSpectral) {
        float uLambda = SampleQmc1D(sampleKey, 5u, HashCombine(seed, 0xD1B54A35u), film.samplerCfg);
        heroLambda = SampleVisibleWavelength(uLambda);
    }

    if (camType == CameraType::kRealistic || cam.lensPresetId > 0u) {
        uint32_t presetId = (cam.lensPresetId > 0u) ? cam.lensPresetId : 1u;
        Vec2f uLens = SampleQmc2D(sampleKey, 1u, HashCombine(seed, 0x517CC1B7u), film.samplerCfg);
        float aspect = static_cast<float>(cam.height) / fmaxf(1.0f, static_cast<float>(cam.width));
        Point3f locO(0.0f);
        Vec3f locD(0.0f, 0.0f, 1.0f);
        float lensW = 1.0f;
        if (GenerateRealisticCameraRay(presetId, cam.apertureBlades, cam.apertureRotation, 36.0f,
                                       aspect, uPx, vPx, uLens, &locO, &locD, &lensW, heroLambda,
                                       &lensDispersed)) {
            orig = camPos + camRight * locO.x + camUp * locO.y + camFwd * locO.z;
            dir = Normalize(camRight * locD.x + camUp * locD.y + camFwd * locD.z);
            camWeight = Lerp(Clamp(cam.vignetteStrength, 0.0f, 1.0f), 1.0f, lensW);
        } else {
            camWeight = 0.0f;
            float cx = sx * cam.tanHalfFov;
            float cy = sy * cam.tanHalfFov;
            dir = Normalize(camFwd + camRight * cx + camUp * cy);
        }
    } else if (camType == CameraType::kEnvironment) {
        float theta = kPi * vPx;
        float phi = 2.0f * kPi * uPx;
        float sinTheta = sinf(theta);
        dir = Normalize(camRight * (sinTheta * sinf(phi)) + camUp * cosf(theta) +
                        camFwd * (sinTheta * cosf(phi)));
    } else if (camType == CameraType::kOrthographic) {
        orig = camPos + camRight * sx + camUp * sy;
        dir = camFwd;
        if (cam.lensRadius > 0.0f) {
            Vec2f uLens =
                SampleQmc2D(sampleKey, 1u, HashCombine(seed, 0x517CC1B7u), film.samplerCfg);
            Vec2f pLens = cam.lensRadius *
                          SamplePolygonalAperture(uLens, cam.apertureBlades, cam.apertureRotation);
            Point3f pFocus = orig + camFwd * cam.focalDistance;
            orig = camPos + camRight * pLens.x + camUp * pLens.y;
            dir = Normalize(pFocus - orig);
        }
    } else {
        float cx = sx * cam.tanHalfFov;
        float cy = sy * cam.tanHalfFov;
        Vec3f rayCam = camFwd + camRight * cx + camUp * cy;
        dir = Normalize(rayCam);
        if (cam.vignetteStrength > 0.0f) {
            float cosAxis = Clamp(Dot(dir, camFwd), 0.0f, 1.0f);
            float cos4 = cosAxis * cosAxis;
            cos4 = cos4 * cos4;
            camWeight = Lerp(Clamp(cam.vignetteStrength, 0.0f, 1.0f), 1.0f, cos4);
        }
        if (cam.lensRadius > 0.0f) {
            Vec2f uLens =
                SampleQmc2D(sampleKey, 1u, HashCombine(seed, 0x517CC1B7u), film.samplerCfg);
            Vec2f pLens = cam.lensRadius *
                          SamplePolygonalAperture(uLens, cam.apertureBlades, cam.apertureRotation);
            Point3f pFocus = camPos + rayCam * cam.focalDistance;
            orig = camPos + camRight * pLens.x + camUp * pLens.y;
            dir = Normalize(pFocus - orig);
        }
    }

    outRays.ox[raySlot] = orig.x;
    outRays.oy[raySlot] = orig.y;
    outRays.oz[raySlot] = orig.z;
    outRays.dx[raySlot] = dir.x;
    outRays.dy[raySlot] = dir.y;
    outRays.dz[raySlot] = dir.z;
    outRays.betaR[raySlot] = camWeight;
    outRays.betaG[raySlot] = (enableSpectral && lensDispersed) ? 0.0f : camWeight;
    outRays.betaB[raySlot] = (enableSpectral && lensDispersed) ? 0.0f : camWeight;
    outRays.prevNOct[raySlot] = 0u;
    outRays.prevPdf[raySlot] = 1.0f;
    outRays.pixelIdx[raySlot] = PackRayPixelFlags(pix, kPixelFlagSpecular);
    if (outRays.mediumStack != nullptr) outRays.mediumStack[raySlot] = kEmptyMediumStack;
    if (outRays.coneWidth != nullptr) outRays.coneWidth[raySlot] = 0.0f;
    if (outRays.coneSpread != nullptr) {
        float pixAngle = atanf(2.0f * cam.tanHalfFov / fmaxf(1.0f, static_cast<float>(cam.height)));
        outRays.coneSpread[raySlot] = (camType == CameraType::kOrthographic) ? 0.0f : pixAngle;
    }
    if (outRays.rayTime != nullptr) outRays.rayTime[raySlot] = rayTime;
    if (enableSpectral) {
        float encodedLam = lensDispersed ? -heroLambda : heroLambda;
        if (outRays.heroLambda != nullptr) outRays.heroLambda[raySlot] = encodedLam;
        if (outRays.betaW != nullptr) {
            outRays.betaW[raySlot] = lensDispersed ? 0.0f : camWeight;
        }
    } else {
        if (outRays.heroLambda != nullptr) outRays.heroLambda[raySlot] = 0.0f;
        if (outRays.betaW != nullptr) outRays.betaW[raySlot] = 0.0f;
    }
    if (film.pixelSamples != nullptr) {
        film.pixelSamples[pix] += 1u;
    }
    if (!adaptiveActive && raySlot == 0u) {
        *outRays.count = tile.w * tile.h;
    }
}

PBRT_D uint32_t ComputeRayBucket10(const Point3f& o, const Vec3f& d, const Point3f& bMin,
                                   const Vec3f& invDiag) {
    uint32_t qx =
        static_cast<uint32_t>(Clamp(static_cast<int>((o.x - bMin.x) * invDiag.x * 4.0f), 0, 3));
    uint32_t qy =
        static_cast<uint32_t>(Clamp(static_cast<int>((o.y - bMin.y) * invDiag.y * 4.0f), 0, 3));
    uint32_t qz =
        static_cast<uint32_t>(Clamp(static_cast<int>((o.z - bMin.z) * invDiag.z * 4.0f), 0, 3));
    uint32_t morton6 = ((qx & 2u) << 4u) | ((qy & 2u) << 3u) | ((qz & 2u) << 2u) |
                       ((qx & 1u) << 2u) | ((qy & 1u) << 1u) | (qz & 1u);

    float l1 = fabsf(d.x) + fabsf(d.y) + fabsf(d.z);
    float invL1 = (l1 > 1e-8f) ? (1.0f / l1) : 1.0f;
    float ox = d.x * invL1;
    float oy = d.y * invL1;
    if (d.z < 0.0f) {
        float nx = (1.0f - fabsf(oy)) * ((ox >= 0.0f) ? 1.0f : -1.0f);
        float ny = (1.0f - fabsf(ox)) * ((oy >= 0.0f) ? 1.0f : -1.0f);
        ox = nx;
        oy = ny;
    }
    uint32_t du = static_cast<uint32_t>(Clamp(static_cast<int>((ox * 0.5f + 0.5f) * 4.0f), 0, 3));
    uint32_t dv = static_cast<uint32_t>(Clamp(static_cast<int>((oy * 0.5f + 0.5f) * 4.0f), 0, 3));
    return (morton6 << 4u) | (du << 2u) | dv;
}

__global__ __launch_bounds__(256, 4) void CountRayBucketsKernel(RayQueue::View rays, Point3f bMin,
                                                                Vec3f invDiag, uint32_t* rayBuckets,
                                                                uint32_t* bucketCounts) {
    __shared__ uint32_t sHist[kRaySortBuckets];
    for (uint32_t k = threadIdx.x; k < kRaySortBuckets; k += blockDim.x) {
        sHist[k] = 0u;
    }
    __syncthreads();

    uint32_t rawCount = *rays.count;
    uint32_t rayCount = (rawCount < rays.capacity) ? rawCount : rays.capacity;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rayCount; i += stride) {
        uint32_t b = ComputeRayBucket10(Point3f(rays.ox[i], rays.oy[i], rays.oz[i]),
                                        Vec3f(rays.dx[i], rays.dy[i], rays.dz[i]), bMin, invDiag);
        rayBuckets[i] = b;
        atomicAdd(&sHist[b], 1u);
    }
    __syncthreads();

    for (uint32_t k = threadIdx.x; k < kRaySortBuckets; k += blockDim.x) {
        uint32_t c = sHist[k];
        if (c > 0u) {
            atomicAdd(&bucketCounts[k], c);
        }
    }
}

__global__ void PrefixSumBucketsKernel(uint32_t* bucketCounts, uint32_t* bucketOffsets) {
    __shared__ uint32_t sWarpSums[32];
    uint32_t tid = threadIdx.x;
    uint32_t val = (tid < kRaySortBuckets) ? bucketCounts[tid] : 0u;
    if (tid < kRaySortBuckets) {
        bucketCounts[tid] = 0u;
    }

    uint32_t lane = tid & 31u;
    uint32_t warpId = tid >> 5u;
    uint32_t inc = val;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, static_cast<unsigned int>(offset));
        if (lane >= static_cast<uint32_t>(offset)) inc += n;
    }
    if (lane == 31u) {
        sWarpSums[warpId] = inc;
    }
    __syncthreads();

    if (warpId == 0u) {
        uint32_t origW = sWarpSums[lane];
        uint32_t w = origW;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w, static_cast<unsigned int>(offset));
            if (lane >= static_cast<uint32_t>(offset)) w += n;
        }
        sWarpSums[lane] = w - origW;
    }
    __syncthreads();

    if (tid < kRaySortBuckets) {
        bucketOffsets[tid] = (inc - val) + sWarpSums[warpId];
    }
}

__global__ __launch_bounds__(256, 4) void ScatterSortedRayIndicesKernel(RayQueue::View rays,
                                                                        const uint32_t* rayBuckets,
                                                                        uint32_t* bucketOffsets,
                                                                        uint32_t* sortedRayIdx) {
    uint32_t rawCount = *rays.count;
    uint32_t rayCount = (rawCount < rays.capacity) ? rawCount : rays.capacity;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rayCount; i += stride) {
        uint32_t b = rayBuckets[i];
        uint32_t dst = atomicAdd(&bucketOffsets[b], 1u);
        sortedRayIdx[dst] = i;
    }
}

template <bool kTwoLevel>
__device__ __forceinline__ void
TraceClosestHitImpl(DeviceSceneView scene, RayQueue::View rays, const uint32_t* sortedRayIdx,
                    uint32_t depth, uint32_t sampleIdx, MissQueue::View missQ,
                    HitAreaLightQueue::View lightQ, MaterialEvalQueue::View matteQ,
                    MaterialEvalQueue::View glossyQ, MaterialEvalQueue::View glassMirrorQ,
                    MaterialEvalQueue::View specialMatQ, MediumRayQueue::View mediumQ,
                    FilmBuffer::View film, unsigned long long* totalRays, uint32_t* rayCursor,
                    uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount,
                    uint32_t* sStackBase, uint16_t* sStackMask, uint16_t* sStackTMin) {
    uint32_t rawCount = *rays.count;
    uint32_t rayCount = (rawCount < rays.capacity) ? rawCount : rays.capacity;
    if (blockIdx.x == 0u && threadIdx.x == 0u && rayCount > 0u) {
        atomicAdd(totalRays, static_cast<unsigned long long>(rayCount));
    }
    if (rayCount == 0u) return;

    AlphaTestData alphaTest{scene.triShading, scene.materials, scene.textures, scene.textureCount};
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
            uint32_t rIdx = (sortedRayIdx != nullptr) ? sortedRayIdx[i] : i;
            Ray ray(Point3f(rays.ox[rIdx], rays.oy[rIdx], rays.oz[rIdx]),
                    Vec3f(rays.dx[rIdx], rays.dy[rIdx], rays.dz[rIdx]), kInfinity);
            Vec3f beta(rays.betaR[rIdx], rays.betaG[rIdx], rays.betaB[rIdx]);
            float betaW = (rays.betaW != nullptr) ? rays.betaW[rIdx] : 0.0f;
            uint32_t packedPix = rays.pixelIdx[rIdx];
            uint32_t pix = UnpackRayPixel(packedPix);
            uint32_t rayFlags = UnpackRayFlags(packedPix);
            float prevPdf = rays.prevPdf[rIdx];
            uint32_t prevNOct = rays.prevNOct[rIdx];
            uint64_t mediumStack =
                (rays.mediumStack != nullptr) ? rays.mediumStack[rIdx] : kEmptyMediumStack;
            float coneWidth = (rays.coneWidth != nullptr) ? rays.coneWidth[rIdx] : 0.0f;
            float coneSpread = (rays.coneSpread != nullptr) ? rays.coneSpread[rIdx] : 0.0f;
            float rayTime = (rays.rayTime != nullptr) ? rays.rayTime[rIdx] : 0.0f;
            float heroLambda = (rays.heroLambda != nullptr) ? rays.heroLambda[rIdx] : 0.0f;
            uint32_t alphaHash = HashCombine(pix, HashCombine(sampleIdx, depth * 0x9E3779B9u + 1u));

            RayHit hit;
            if constexpr (kTwoLevel) {
                hit = IntersectTLASShared(scene.tlasNodes, scene.instances, scene.bvhNodes,
                                          scene.triGeom, ray, sStackBase, sStackMask, kBlockSize,
                                          gOverflowBase, gOverflowMaskTMin, globalTid, stride,
                                          alphaTest, alphaHash, sStackTMin, scene.instanceMotion,
                                          rayTime, gOverflowCount);
            } else {
                hit = IntersectCWBVHShared(scene.bvhNodes, scene.triGeom, ray, sStackBase,
                                           sStackMask, kBlockSize, gOverflowBase, gOverflowMaskTMin,
                                           globalTid, stride, alphaTest, alphaHash, sStackTMin,
                                           scene.triMotion, rayTime, gOverflowCount);
            }
            float hitT = hit.hit ? hit.t : kInfinity;
            ExtraPrimHit eh{};
            if (scene.curveCount > 0u || scene.spherePrimCount > 0u) {
                Ray extRay(ray.o, ray.d, hitT);
                eh = IntersectExtraPrimitives(extRay, scene.curves, scene.curveCount,
                                              scene.spherePrims, scene.spherePrimCount);
            }
            float bestT = eh.hit ? eh.t : hitT;
            if (scene.hasAnalyticLights != 0u) {
                AnalyticLightHit ah{};
                if (IntersectAnalyticLightsBVH(scene, Ray(ray.o, ray.d, bestT), &ah)) {
                    if (scene.mediumCount > 0u && mediumQ.ox != nullptr &&
                        RayOverlapsAnyMedium(scene, ray, ah.t)) {
                        PushMediumRayItem(mediumQ, ray, prevNOct, prevPdf, packedPix, mediumStack,
                                          coneWidth, coneSpread, beta, ah.t, ah.punctualIdx,
                                          kMediumHitAnalyticInst, ah.uv.x, ah.uv.y,
                                          Vec3f(ah.normal.x, ah.normal.y, ah.normal.z), rayTime,
                                          heroLambda, betaW);
                    } else {
                        ProcessAnalyticLightHit(scene, ray, prevNOct, prevPdf, rayFlags, beta, pix,
                                                depth, ah, mediumStack, lightQ, film, heroLambda,
                                                betaW);
                    }
                    continue;
                }
            }
            if (eh.hit) {
                if (scene.mediumCount > 0u) {
                    float4 b4 = MakeBeta4(beta, betaW);
                    b4 = Mul4(b4, EvaluateMediaTransmittance4(scene, Ray(ray.o, ray.d, eh.t),
                                                              alphaHash, heroLambda));
                    beta = BetaVec3(b4);
                    betaW = b4.w;
                }
                if (MaxComponent4(MakeBeta4(beta, betaW)) > 1e-6f) {
                    ProcessExtraPrimitiveHit(scene, ray, beta, pix, depth, rayFlags, eh,
                                             mediumStack, coneWidth, coneSpread, matteQ, glossyQ,
                                             glassMirrorQ, specialMatQ, film, rayTime, heroLambda,
                                             betaW);
                }
                continue;
            }
            if (scene.mediumCount > 0u && mediumQ.ox != nullptr &&
                RayOverlapsAnyMedium(scene, ray, hitT)) {
                PushMediumRayItem(mediumQ, ray, prevNOct, prevPdf, packedPix, mediumStack,
                                  coneWidth, coneSpread, beta, hitT,
                                  hit.hit ? hit.triIdx : 0xFFFFFFFFu,
                                  hit.hit ? hit.instIdx : 0xFFFFFFFFu, hit.u, hit.v, hit.pError,
                                  rayTime, heroLambda, betaW);
            } else if (!hit.hit) {
                PushMissItem(missQ, ray.d, beta, prevPdf, rayFlags, pix, heroLambda, betaW, ray.o,
                             prevNOct);
            } else {
                ProcessClosestHitSurface<kTwoLevel>(
                    scene, ray, prevNOct, prevPdf, rayFlags, beta, pix, depth, hit.triIdx,
                    hit.instIdx, hit.t, hit.u, hit.v, hit.pError, mediumStack, coneWidth,
                    coneSpread, lightQ, matteQ, glossyQ, glassMirrorQ, specialMatQ, film, rayTime,
                    heroLambda, betaW);
            }
        }
    }
}

__global__ __launch_bounds__(128, 3) void TraceClosestHitKernel(
    DeviceSceneView scene, RayQueue::View rays, const uint32_t* sortedRayIdx, uint32_t depth,
    uint32_t sampleIdx, MissQueue::View missQ, HitAreaLightQueue::View lightQ,
    MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    MediumRayQueue::View mediumQ, FilmBuffer::View film, unsigned long long* totalRays,
    uint32_t* rayCursor, uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
    uint32_t* gOverflowCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];
    TraceClosestHitImpl<false>(scene, rays, sortedRayIdx, depth, sampleIdx, missQ, lightQ, matteQ,
                               glossyQ, glassMirrorQ, specialMatQ, mediumQ, film, totalRays,
                               rayCursor, gOverflowBase, gOverflowMaskTMin, gOverflowCount,
                               sStackBase, sStackMask, sStackTMin);
}

__global__ __launch_bounds__(128, 3) void TraceClosestHitTLASKernel(
    DeviceSceneView scene, RayQueue::View rays, const uint32_t* sortedRayIdx, uint32_t depth,
    uint32_t sampleIdx, MissQueue::View missQ, HitAreaLightQueue::View lightQ,
    MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    MediumRayQueue::View mediumQ, FilmBuffer::View film, unsigned long long* totalRays,
    uint32_t* rayCursor, uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
    uint32_t* gOverflowCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];
    TraceClosestHitImpl<true>(scene, rays, sortedRayIdx, depth, sampleIdx, missQ, lightQ, matteQ,
                              glossyQ, glassMirrorQ, specialMatQ, mediumQ, film, totalRays,
                              rayCursor, gOverflowBase, gOverflowMaskTMin, gOverflowCount,
                              sStackBase, sStackMask, sStackTMin);
}

template <bool kTwoLevel>
__device__ __forceinline__ void
TraceSssRaysImpl(DeviceSceneView scene, SssRayQueue::View sssRays, uint32_t sampleIdx,
                 SubsurfaceWalkQueue::View sssWalkQ, unsigned long long* totalRays,
                 uint32_t* rayCursor, uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
                 uint32_t* gOverflowCount, uint32_t* sStackBase, uint16_t* sStackMask,
                 uint16_t* sStackTMin) {
    uint32_t rawCount = *sssRays.count;
    uint32_t rayCount = (rawCount < sssRays.capacity) ? rawCount : sssRays.capacity;
    if (blockIdx.x == 0u && threadIdx.x == 0u && rayCount > 0u) {
        atomicAdd(totalRays, static_cast<unsigned long long>(rayCount));
    }
    if (rayCount == 0u) return;

    AlphaTestData alphaTest{scene.triShading, scene.materials, scene.textures, scene.textureCount};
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
            Ray ray(Point3f(sssRays.ox[i], sssRays.oy[i], sssRays.oz[i]),
                    Vec3f(sssRays.dx[i], sssRays.dy[i], sssRays.dz[i]), sssRays.tMax[i]);
            uint32_t targetObjId = sssRays.sssObjId[i];
            uint32_t sssMatId = sssRays.sssMatId[i];
            uint32_t sssFlags = sssRays.sssFlags[i];
            uint32_t pix = sssRays.pixelIdx[i];
            float rayTime = (sssRays.rayTime != nullptr) ? sssRays.rayTime[i] : 0.0f;
            uint32_t alphaHash = HashCombine(pix, HashCombine(sampleIdx, 0x517CC1B7u));

            RayHit hit;
            if constexpr (kTwoLevel) {
                hit = IntersectTLASShared<true>(
                    scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, ray,
                    sStackBase, sStackMask, kBlockSize, gOverflowBase, gOverflowMaskTMin, globalTid,
                    stride, alphaTest, alphaHash, sStackTMin, scene.instanceMotion, rayTime,
                    gOverflowCount, targetObjId);
            } else {
                hit = IntersectCWBVHShared<true>(
                    scene.bvhNodes, scene.triGeom, ray, sStackBase, sStackMask, kBlockSize,
                    gOverflowBase, gOverflowMaskTMin, globalTid, stride, alphaTest, alphaHash,
                    sStackTMin, scene.triMotion, rayTime, gOverflowCount, targetObjId);
            }

            float hitT = hit.hit ? hit.t : ray.tMax;
            float coneWidth = sssRays.coneWidth[i];
            float coneSpread = sssRays.coneSpread[i];
            Point3f entryP(sssRays.entryPx[i], sssRays.entryPy[i], sssRays.entryPz[i]);
            uint32_t entryNOct = sssRays.entryNOct[i];
            Vec3f alb(sssRays.albR[i], sssRays.albG[i], sssRays.albB[i]);
            Vec3f mfp(sssRays.mfpR[i], sssRays.mfpG[i], sssRays.mfpB[i]);
            Vec3f beta(sssRays.betaR[i], sssRays.betaG[i], sssRays.betaB[i]);
            uint64_t mediumStack = sssRays.mediumStack[i];
            float heroLambda = (sssRays.heroLambda != nullptr) ? sssRays.heroLambda[i] : 0.0f;
            float betaW = (sssRays.betaW != nullptr) ? sssRays.betaW[i] : 0.0f;

            if (scene.spherePrimCount > 0u) {
                Ray spRay(ray.o, ray.d, hitT);
                ExtraPrimHit bestSp{};
                bestSp.t = hitT;
                for (uint32_t s = 0u; s < scene.spherePrimCount; ++s) {
                    if ((scene.spherePrims[s].matId + 1u) != targetObjId) continue;
                    ExtraPrimHit cand{};
                    if (IntersectSpherePrim(spRay, scene.spherePrims[s], s, &cand)) {
                        bestSp = cand;
                        spRay.tMax = cand.t;
                    }
                }
                if (bestSp.hit) {
                    float hitConeWidth = coneWidth + bestSp.t * coneSpread;
                    PushSssWalkHit(sssWalkQ, bestSp.p, bestSp.t, bestSp.errDist, -ray.d, bestSp.ng,
                                   bestSp.ng, entryP, entryNOct, alb, mfp, bestSp.uv, hitConeWidth,
                                   beta, targetObjId, sssMatId, sssFlags, pix, mediumStack,
                                   hitConeWidth, coneSpread, rayTime, heroLambda, betaW);
                    continue;
                }
            }

            if (!hit.hit) continue;

            const TriShading ts = scene.triShading[hit.triIdx];
            TriGeom tg = scene.triGeom[hit.triIdx];
            if (scene.triMotion != nullptr && rayTime > 0.0f) {
                const TriGeomMotion& tm = scene.triMotion[hit.triIdx];
                tg.v0 += tm.dv0 * rayTime;
                tg.v1 += tm.dv1 * rayTime;
                tg.v2 += tm.dv2 * rayTime;
            }
            float b1 = hit.u;
            float b2 = hit.v;
            float b0 = 1.0f - b1 - b2;
            Point3f p = b0 * tg.v0 + b1 * tg.v1 + b2 * tg.v2;
            float triScale = fmaxf(MaxComponent(Abs(tg.v0)),
                                   fmaxf(MaxComponent(Abs(tg.v1)), MaxComponent(Abs(tg.v2))));
            float minErr = Gamma(7) * triScale;
            Vec3f pErr(fmaxf(hit.pError.x, minErr), fmaxf(hit.pError.y, minErr),
                       fmaxf(hit.pError.z, minErr));
            Normal3f ns = Normalize(b0 * ts.n0 + b1 * ts.n1 + b2 * ts.n2);
            Normal3f ng = ts.geomNormal;
            Vec2f uv = b0 * ts.uv0 + b1 * ts.uv1 + b2 * ts.uv2;
            Vec3f e0 = tg.v1 - tg.v0;
            Vec3f e1 = tg.v2 - tg.v0;

            if constexpr (kTwoLevel) {
                if (hit.instIdx != 0xFFFFFFFFu) {
                    const GpuInstance inst = scene.instances[hit.instIdx];
                    float o2w[12];
                    float w2o[12];
                    if (scene.instanceMotion != nullptr && rayTime > 0.0f) {
                        LerpMatrix3x4(inst.objToWorld,
                                      scene.instanceMotion[hit.instIdx].objToWorldEnd, rayTime,
                                      o2w);
                        InvertAffine3x4(o2w, w2o);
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
                    e0 = TransformVector3x4(o2w, e0);
                    e1 = TransformVector3x4(o2w, e1);
                }
            }
            if (Dot(ns, ng) < 0.0f) ns = -ns;

            float hitConeWidth = coneWidth + hit.t * coneSpread;
            float errDist = Dot(Abs(ng), pErr);
            float uvArea = fabsf((ts.uv1.x - ts.uv0.x) * (ts.uv2.y - ts.uv0.y) -
                                 (ts.uv1.y - ts.uv0.y) * (ts.uv2.x - ts.uv0.x));
            float worldArea = Length(Cross(e0, e1));
            float uvScale = sqrtf(fmaxf(1e-12f, uvArea) / fmaxf(1e-12f, worldArea));
            float coneFootprint = hitConeWidth * uvScale / fmaxf(0.15f, fabsf(Dot(ns, -ray.d)));

            PushSssWalkHit(sssWalkQ, p, hit.t, errDist, -ray.d, ng, ns, entryP, entryNOct, alb, mfp,
                           uv, coneFootprint, beta, targetObjId, sssMatId, sssFlags, pix,
                           mediumStack, hitConeWidth, coneSpread, rayTime, heroLambda, betaW);
        }
    }
}

__global__ __launch_bounds__(128, 3) void TraceSssRaysKernel(
    DeviceSceneView scene, SssRayQueue::View sssRays, uint32_t sampleIdx,
    SubsurfaceWalkQueue::View sssWalkQ, unsigned long long* totalRays, uint32_t* rayCursor,
    uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];
    TraceSssRaysImpl<false>(scene, sssRays, sampleIdx, sssWalkQ, totalRays, rayCursor,
                            gOverflowBase, gOverflowMaskTMin, gOverflowCount, sStackBase,
                            sStackMask, sStackTMin);
}

__global__ __launch_bounds__(128, 3) void TraceSssRaysTLASKernel(
    DeviceSceneView scene, SssRayQueue::View sssRays, uint32_t sampleIdx,
    SubsurfaceWalkQueue::View sssWalkQ, unsigned long long* totalRays, uint32_t* rayCursor,
    uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];
    TraceSssRaysImpl<true>(scene, sssRays, sampleIdx, sssWalkQ, totalRays, rayCursor, gOverflowBase,
                           gOverflowMaskTMin, gOverflowCount, sStackBase, sStackMask, sStackTMin);
}

PBRT_D void AccumulateMissEmission(const float* __restrict__ rgb2specLut, const Vec3f& le,
                                   float weight, float4 beta4, float heroLambda, uint32_t depth,
                                   float indirectClamp, uint32_t pix, bool isDirect,
                                   FilmBuffer::View film) {
    if (heroLambda != 0.0f) {
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLambda, &sw);
        float4 le4 = EvalRgbSpectrum4(rgb2specLut, le, sw.lambda);
        if (sw.secondaryTerminated) le4 = TerminateSecondary4(le4);
        float4 rad4 = Scale4(Mul4(beta4, le4), weight);
        if (depth > 0u) rad4 = ClampRadiance4(rad4, indirectClamp);
        AddFilmRadiance(film, pix, SpectralToLinearRGB4(rad4, heroLambda), isDirect);
    } else {
        Vec3f rad = BetaVec3(beta4) * le * weight;
        if (depth > 0u) rad = ClampRadiance(rad, indirectClamp);
        AddFilmRadiance(film, pix, rad, isDirect);
    }
}

PBRT_D_NOINLINE void EvalMissInfiniteAndSun(
    const GpuInfiniteLight* __restrict__ infiniteLights, uint32_t infiniteLightCount,
    const GpuPortalLight* __restrict__ portals, uint32_t portalCount,
    const GpuSunDisk* __restrict__ sunDisk, const float* __restrict__ rgb2specLut, float probEnv,
    float probSunDisk, const Vec3f& dir, const Point3f& prevO, const Normal3f& prevN,
    bool hasPrevNormal, bool applyMis, float prevPdf, float4 beta4, float heroLambda,
    uint32_t depth, float indirectClamp, uint32_t pix, bool isDirect, FilmBuffer::View film) {
    if (infiniteLights != nullptr && infiniteLightCount > 0u) {
        Vec3f le = EvalAllInfiniteLightsList(infiniteLights, infiniteLightCount, dir);
        if (MaxComponent(le) > 0.0f) {
            float weight = 1.0f;
            if (applyMis && probEnv > 0.0f) {
                float envPdf = (portalCount > 0u && portals != nullptr)
                                   ? InfiniteLightsPdfWithPortalsList(
                                         infiniteLights, infiniteLightCount, portals, portalCount,
                                         prevO, prevN, hasPrevNormal, dir)
                                   : InfiniteLightsPdfList(infiniteLights, infiniteLightCount, dir);
                weight = PowerHeuristic(1, prevPdf, 1, envPdf * probEnv);
            }
            AccumulateMissEmission(rgb2specLut, le, weight, beta4, heroLambda, depth, indirectClamp,
                                   pix, isDirect, film);
        }
    }
    if (sunDisk != nullptr && sunDisk->enabled != 0u) {
        Vec3f sunLe = EvalSunDiskRadiance(*sunDisk, dir);
        if (MaxComponent(sunLe) > 0.0f) {
            float weight = 1.0f;
            if (applyMis && probSunDisk > 0.0f) {
                float sunPdf = SunDiskPdf(*sunDisk, dir) * probSunDisk;
                weight = PowerHeuristic(1, prevPdf, 1, sunPdf);
            }
            AccumulateMissEmission(rgb2specLut, sunLe, weight, beta4, heroLambda, depth,
                                   indirectClamp, pix, isDirect, film);
        }
    }
}

__global__ __launch_bounds__(128, 6) void HandleMissRaysKernel(DeviceSceneView scene,
                                                               MissQueue::View missQ,
                                                               uint32_t depth, float indirectClamp,
                                                               FilmBuffer::View film) {
    if (!SceneHasInfiniteOrSunLight(scene)) return;
    uint32_t rawCount = *missQ.count;
    uint32_t count = (rawCount < missQ.capacity) ? rawCount : missQ.capacity;
    if (count == 0u) return;

    bool isDirect = (depth <= 1u);
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t flags = missQ.flags[i];
        if (depth > 0u && (flags & kPixelFlagRestirHandled) != 0u) continue;
        Vec3f dir(missQ.dx[i], missQ.dy[i], missQ.dz[i]);
        Vec3f beta(missQ.betaR[i], missQ.betaG[i], missQ.betaB[i]);
        float betaW = (missQ.betaW != nullptr) ? missQ.betaW[i] : 0.0f;
        float heroLambda = (missQ.heroLambda != nullptr) ? missQ.heroLambda[i] : 0.0f;
        float4 beta4 = MakeBeta4(beta, betaW);
        bool isSpec = (flags & kPixelFlagSpecular) != 0u;
        bool applyMis = (depth > 0u) && !isSpec;
        Point3f prevO(0.0f);
        Normal3f prevN(0.0f, 1.0f, 0.0f);
        bool hasPrevNormal = false;
        if (missQ.prevOx != nullptr) {
            prevO = Point3f(missQ.prevOx[i], missQ.prevOy[i], missQ.prevOz[i]);
            hasPrevNormal = (flags & (kPixelFlagMediumScatter | kPixelFlagTwoSided)) == 0u;
            if (hasPrevNormal) {
                prevN = DecodeOctUnit(missQ.prevNOct[i]);
            }
        }
        EvalMissInfiniteAndSun(scene.infiniteLights, scene.infiniteLightCount, scene.portals,
                               scene.portalCount, scene.sunDisk, scene.rgb2specLut, scene.probEnv,
                               scene.probSunDisk, dir, prevO, prevN, hasPrevNormal, applyMis,
                               missQ.prevPdf[i], beta4, heroLambda, depth, indirectClamp,
                               missQ.pixelIdx[i], isDirect, film);
    }
}

__global__ __launch_bounds__(128, 6) void HandleAreaLightHitsKernel(DeviceSceneView scene,
                                                                    HitAreaLightQueue::View lightQ,
                                                                    uint32_t depth,
                                                                    float indirectClamp,
                                                                    FilmBuffer::View film) {
    uint32_t rawCount = *lightQ.count;
    uint32_t count = (rawCount < lightQ.capacity) ? rawCount : lightQ.capacity;
    if (count == 0u) return;

    float pArea = scene.probLightBvh;
    bool isDirect = (depth <= 1u);
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t flags = lightQ.flags[i];
        if (depth > 0u && (flags & kPixelFlagRestirHandled) != 0u) continue;
        if (depth >= 2u && (flags & kPixelFlagSpecular) != 0u && lightQ.prevPdf[i] < 0.0f) continue;
        uint32_t lid = lightQ.lightId[i];

        Vec3f rad(0.0f);
        Vec3f texCol(1.0f);
        bool hasTexCol = false;
        bool isScalarTex = false;
        int32_t lightSpdId = -1;
        float weight = 1.0f;

        if ((lid & kHitLightAnalyticFlag) != 0u) {
            uint32_t pIdx = lid & ~kHitLightAnalyticFlag;
            if (pIdx >= scene.punctualLightCount || scene.punctualLights == nullptr) continue;
            const GpuPunctualLight pl = scene.punctualLights[pIdx];
            auto type = static_cast<PunctualLightType>(pl.type);
            Vec3f wi(lightQ.dirX[i], lightQ.dirY[i], lightQ.dirZ[i]);
            if (type == PunctualLightType::kDisk || type == PunctualLightType::kQuad) {
                Normal3f ln = (type == PunctualLightType::kQuad) ? QuadLightNormal(pl)
                                                                 : Normalize(pl.direction);
                bool doubleSided = (pl.flags & kPunctualFlagDoubleSided) != 0u;
                float dotL = Dot(ln, -wi);
                if (!doubleSided && dotL <= 0.0f) continue;
            }
            if (pl.ProfileTexId() >= 0 &&
                static_cast<uint32_t>(pl.ProfileTexId()) < scene.textureCount) {
                if (type == PunctualLightType::kSphere || type == PunctualLightType::kDisk) {
                    texCol = EvalPhotometricProfile(pl, -wi, scene.textures, scene.textureCount);
                    hasTexCol = true;
                    isScalarTex = ((pl.flags & kPunctualFlagScalarProfile) != 0u);
                } else if (type == PunctualLightType::kQuad) {
                    int32_t tid = pl.ProfileTexId();
                    if ((pl.flags & kPunctualFlagScalarProfile) != 0u) {
                        texCol =
                            Vec3f(tex2D<float>(scene.textures[tid], lightQ.uvX[i], lightQ.uvY[i]));
                        isScalarTex = true;
                    } else {
                        float4 c = tex2D<float4>(scene.textures[tid], lightQ.uvX[i], lightQ.uvY[i]);
                        texCol = Vec3f(c.x, c.y, c.z);
                    }
                    hasTexCol = true;
                }
            }
            rad = pl.colorIntensity * texCol;
            lightSpdId = pl.spdId;
            if (Luminance(rad) <= 0.0f && (lightSpdId < 0 || Luminance(texCol) <= 0.0f)) continue;

            if (depth > 0u && (flags & kPixelFlagSpecular) == 0u && scene.lightNodeCount > 0u) {
                Point3f prevO(lightQ.prevOx[i], lightQ.prevOy[i], lightQ.prevOz[i]);
                Normal3f prevN(lightQ.prevNx[i], lightQ.prevNy[i], lightQ.prevNz[i]);
                bool hasPrevNormal = (flags & (kPixelFlagMediumScatter | kPixelFlagTwoSided)) == 0u;
                float pmf =
                    LightBVHPmfPunctual(scene.lightNodes, scene.punctualLights,
                                        scene.lightNodeCount, prevO, prevN, hasPrevNormal, pIdx);
                float solidPdf = AnalyticLightSolidAnglePdf(pl, prevO, wi);
                float lightPdf = pmf * pArea * solidPdf;
                weight = PowerHeuristic(1, lightQ.prevPdf[i], 1, lightPdf);
            }
        } else {
            if (lid >= scene.lightCount || scene.lights == nullptr) continue;
            const GpuAreaLight light = scene.lights[lid];
            Vec3f wi(lightQ.dirX[i], lightQ.dirY[i], lightQ.dirZ[i]);
            float dotLight = Dot(light.normal, -wi);
            float cosLight = light.IsDoubleSided() ? fabsf(dotLight) : dotLight;
            if (cosLight <= 0.0f) continue;

            float b1 = lightQ.uvX[i];
            float b2 = lightQ.uvY[i];
            float b0 = 1.0f - b1 - b2;
            Vec2f triUv = b0 * light.uv0 + b1 * light.uv1 + b2 * light.uv2;

            rad = light.radiance;
            lightSpdId = light.spdId;
            if (light.emissiveTexId >= 0 &&
                static_cast<uint32_t>(light.emissiveTexId) < scene.textureCount) {
                float4 emTex = tex2D<float4>(scene.textures[light.emissiveTexId], triUv.x, triUv.y);
                texCol = Vec3f(emTex.x, emTex.y, emTex.z);
                hasTexCol = true;
                rad *= texCol;
            }
            if (Luminance(rad) <= 0.0f && lightSpdId < 0) continue;

            if (depth > 0u && (flags & kPixelFlagSpecular) == 0u && scene.lightNodeCount > 0u) {
                Point3f prevO(lightQ.prevOx[i], lightQ.prevOy[i], lightQ.prevOz[i]);
                Normal3f prevN(lightQ.prevNx[i], lightQ.prevNy[i], lightQ.prevNz[i]);
                bool hasPrevNormal = (flags & (kPixelFlagMediumScatter | kPixelFlagTwoSided)) == 0u;
                float pmf = LightBVHPmf(scene.lightNodes, scene.lights, scene.lightNodeCount, prevO,
                                        prevN, hasPrevNormal, lid);
                float texPdf = 1.0f;
                if (light.distId >= 0 && scene.lightAliasEntries != nullptr &&
                    scene.lightAliasDescs != nullptr &&
                    static_cast<uint32_t>(light.distId) < scene.lightAliasDescCount) {
                    Vec2f uSquare = InvertUniformTriangle(b0, b1);
                    texPdf = AliasTable2DPdf(scene.lightAliasEntries,
                                             scene.lightAliasDescs[light.distId], uSquare);
                }
                float dist = lightQ.hitDist[i];
                float lightPdf =
                    pmf * pArea * (texPdf * dist * dist) / (fmaxf(light.area, 1e-10f) * cosLight);
                weight = PowerHeuristic(1, lightQ.prevPdf[i], 1, lightPdf);
            }
        }

        Vec3f beta(lightQ.betaR[i], lightQ.betaG[i], lightQ.betaB[i]);
        float betaW = (lightQ.betaW != nullptr) ? lightQ.betaW[i] : 0.0f;
        float heroLambda = (lightQ.heroLambda != nullptr) ? lightQ.heroLambda[i] : 0.0f;
        if (heroLambda != 0.0f) {
            float4 le4 = EvalRgbOrSpd4(scene, rad, lightSpdId, heroLambda);
            if (lightSpdId >= 0 && hasTexCol) {
                le4 = isScalarTex ? Scale4(le4, texCol.x)
                                  : Mul4(le4, EvalRgbOrSpd4(scene, texCol, -1, heroLambda));
            }
            float4 contrib4 = Scale4(Mul4(MakeBeta4(beta, betaW), le4), weight);
            if (depth > 0u) contrib4 = ClampRadiance4(contrib4, indirectClamp);
            AddFilmRadiance(film, lightQ.pixelIdx[i], SpectralToLinearRGB4(contrib4, heroLambda),
                            isDirect);
        } else {
            Vec3f contrib = beta * rad * weight;
            if (depth > 0u) contrib = ClampRadiance(contrib, indirectClamp);
            AddFilmRadiance(film, lightQ.pixelIdx[i], contrib, isDirect);
        }
    }
}

template <bool kTwoLevel>
__device__ __forceinline__ void
TraceShadowRaysImpl(DeviceSceneView scene, ShadowRayQueue::View shadowQ, uint32_t sampleIdx,
                    FilmBuffer::View film, unsigned long long* totalRays, uint32_t* rayCursor,
                    uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount,
                    uint32_t* sStackBase, uint16_t* sStackMask, uint8_t* restirOccluded) {
    uint32_t rawCount = *shadowQ.count;
    uint32_t count = (rawCount < shadowQ.capacity) ? rawCount : shadowQ.capacity;
    if (blockIdx.x == 0u && threadIdx.x == 0u && count > 0u) {
        atomicAdd(totalRays, static_cast<unsigned long long>(count));
    }
    if (count == 0u) return;

    AlphaTestData alphaTest{scene.triShading, scene.materials, scene.textures, scene.textureCount};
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
        if (warpBase >= count) break;

        uint32_t i = warpBase + laneId;
        if (i < count) {
            Ray ray(Point3f(shadowQ.ox[i], shadowQ.oy[i], shadowQ.oz[i]),
                    Vec3f(shadowQ.dx[i], shadowQ.dy[i], shadowQ.dz[i]), shadowQ.tMax[i]);
            float rayTime = (shadowQ.rayTime != nullptr) ? shadowQ.rayTime[i] : 0.0f;
            uint32_t alphaHash =
                HashCombine(shadowQ.pixelIdx[i], HashCombine(sampleIdx, 0x9E3779B9u));
            bool occ = false;
            if constexpr (kTwoLevel) {
                occ = OccludedTLASShared(
                    scene.tlasNodes, scene.instances, scene.bvhNodes, scene.triGeom, ray,
                    sStackBase, sStackMask, kBlockSize, gOverflowBase, gOverflowMaskTMin, globalTid,
                    stride, alphaTest, alphaHash, scene.instanceMotion, rayTime, gOverflowCount);
            } else {
                occ = OccludedCWBVHShared(scene.bvhNodes, scene.triGeom, ray, sStackBase,
                                          sStackMask, kBlockSize, gOverflowBase, gOverflowMaskTMin,
                                          globalTid, stride, alphaTest, alphaHash, scene.triMotion,
                                          rayTime, gOverflowCount);
            }
            if (!occ && (scene.curveCount > 0u || scene.spherePrimCount > 0u)) {
                occ = OccludedExtraPrimitives(ray, scene.curves, scene.curveCount,
                                              scene.spherePrims, scene.spherePrimCount);
            }
            if (!occ && scene.hasAnalyticLights != 0u) {
                occ = OccludedAnalyticLightsBVH(scene, ray);
            }
            if (restirOccluded != nullptr) {
                restirOccluded[shadowQ.pixelIdx[i]] = occ ? 1u : 0u;
            } else if (!occ) {
                uint32_t rawPix = shadowQ.pixelIdx[i];
                uint32_t pix = UnpackRayPixel(rawPix);
                bool isDirect = (rawPix & kShadowFlagDirect) != 0u;
                Vec3f ld(shadowQ.ldR[i], shadowQ.ldG[i], shadowQ.ldB[i]);
                float heroLambda = (shadowQ.heroLambda != nullptr) ? shadowQ.heroLambda[i] : 0.0f;
                float ldW = (shadowQ.ldW != nullptr) ? shadowQ.ldW[i] : 0.0f;
                float4 ld4 = MakeBeta4(ld, ldW);
                if (scene.mediumCount > 0u) {
                    ld4 = Mul4(ld4, EvaluateMediaTransmittance4(scene, ray, alphaHash, heroLambda));
                }
                if (scene.aerialPerspective != nullptr && ray.tMax < 1e20f) {
                    ld4 = ApplyAerialPerspectiveShadow(scene.aerialPerspective, scene.rgb2specLut,
                                                       ray.o, ray.d, ray.tMax, heroLambda, ld4);
                }
                if (MeanActive4(ld4, heroLambda) > 0.0f) {
                    Vec3f rgb = (heroLambda != 0.0f) ? SpectralToLinearRGB4(ld4, heroLambda)
                                                     : BetaVec3(ld4);
                    AddFilmRadiance(film, pix, rgb, isDirect);
                }
            }
        }
    }
}

__global__ __launch_bounds__(128, 5) void TraceShadowRaysKernel(
    DeviceSceneView scene, ShadowRayQueue::View shadowQ, uint32_t sampleIdx, FilmBuffer::View film,
    unsigned long long* totalRays, uint32_t* rayCursor, uint32_t* gOverflowBase,
    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount, uint8_t* restirOccluded) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    TraceShadowRaysImpl<false>(scene, shadowQ, sampleIdx, film, totalRays, rayCursor, gOverflowBase,
                               gOverflowMaskTMin, gOverflowCount, sStackBase, sStackMask,
                               restirOccluded);
}

__global__ __launch_bounds__(128, 4) void TraceShadowRaysTLASKernel(
    DeviceSceneView scene, ShadowRayQueue::View shadowQ, uint32_t sampleIdx, FilmBuffer::View film,
    unsigned long long* totalRays, uint32_t* rayCursor, uint32_t* gOverflowBase,
    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount, uint8_t* restirOccluded) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    TraceShadowRaysImpl<true>(scene, shadowQ, sampleIdx, film, totalRays, rayCursor, gOverflowBase,
                              gOverflowMaskTMin, gOverflowCount, sStackBase, sStackMask,
                              restirOccluded);
}

// ---------------------------------------------------------------------------
// Participating Media & Volumetrics (Homogeneous + Heterogeneous 3D DDA)
// ---------------------------------------------------------------------------
__device__ __noinline__ void TrackRayThroughMedia(const DeviceSceneView& scene, const Ray& ray,
                                                  float hitT, uint32_t seed, float heroLambda,
                                                  float4* beta4IO, bool* scatteredOut,
                                                  float* scatterTOut, float* scatterGOut,
                                                  float4* emission4Out) {
    float4 origBeta4 = *beta4IO;
    bool scattered = false;
    bool absorbed = false;
    float bestT = hitT;
    uint32_t bestMed = 0xFFFFFFFFu;
    float bestG = 0.0f;
    float4 one4 = (heroLambda < 0.0f) ? make_float4(1.0f, 0.0f, 0.0f, 0.0f)
                                      : ((heroLambda > 0.0f) ? make_float4(1.0f, 1.0f, 1.0f, 1.0f)
                                                             : make_float4(1.0f, 1.0f, 1.0f, 0.0f));
    float4 bestWeight4 = one4;
    float4 bestEmit4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Pass 1: find earliest scatter/absorption event across all overlapping media independently
    for (uint32_t m = 0u; m < scene.mediumCount; ++m) {
        const GpuMedium med = scene.media[m];
        float t0 = 0.0f;
        float t1 = 0.0f;
        if (!IntersectMediumAABB(ray.o, ray.d, bestT, med, &t0, &t1)) {
            continue;
        }
        float4 baseSigmaA4, baseSigmaS4, baseSigmaT4;
        EvalMediumSpectralParams4(scene, med, heroLambda, &baseSigmaA4, &baseSigmaS4, &baseSigmaT4);
        uint32_t rng = HashCombine(seed, m * 0x9E3779B9u + 1u) ^ 0x6C8E9CF5u;
        if (static_cast<MediumType>(med.type) == MediumType::kHomogeneous) {
            if (MaxComponent4(baseSigmaS4) <= 1e-6f) continue;
            float uCh = MediumRand01(rng);
            float st = 1e-6f;
            if (heroLambda == 0.0f) {
                uint32_t chan = static_cast<uint32_t>(uCh * 3.0f);
                if (chan > 2u) chan = 2u;
                st = fmaxf(1e-6f, (chan == 0u) ? baseSigmaT4.x
                                               : ((chan == 1u) ? baseSigmaT4.y : baseSigmaT4.z));
            } else if (heroLambda < 0.0f) {
                st = fmaxf(1e-6f, baseSigmaT4.x);
            } else {
                st = fmaxf(1e-6f,
                           (uCh < 0.25f)
                               ? baseSigmaT4.x
                               : ((uCh < 0.50f) ? baseSigmaT4.y
                                                : ((uCh < 0.75f) ? baseSigmaT4.z : baseSigmaT4.w)));
            }
            float dist = -logf(fmaxf(1e-7f, 1.0f - MediumRand01(rng))) / st;
            float tSample = t0 + dist;
            if (tSample < t1 && tSample < bestT) {
                float4 tr4 = make_float4(
                    expf(-baseSigmaT4.x * dist),
                    (heroLambda < 0.0f) ? 0.0f : expf(-baseSigmaT4.y * dist),
                    (heroLambda < 0.0f) ? 0.0f : expf(-baseSigmaT4.z * dist),
                    (heroLambda == 0.0f || heroLambda < 0.0f) ? 0.0f : expf(-baseSigmaT4.w * dist));
                float4 dens4 = Mul4(baseSigmaT4, tr4);
                float pdf =
                    (heroLambda == 0.0f)
                        ? fmaxf(1e-7f, (dens4.x + dens4.y + dens4.z) * (1.0f / 3.0f))
                        : ((heroLambda < 0.0f)
                               ? fmaxf(1e-7f, dens4.x)
                               : fmaxf(1e-7f, 0.25f * (dens4.x + dens4.y + dens4.z + dens4.w)));
                bestT = tSample;
                bestMed = m;
                scattered = true;
                absorbed = false;
                bestG = med.g;
                bestWeight4 = Scale4(Mul4(tr4, baseSigmaS4), 1.0f / pdf);
                bestEmit4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (Luminance(med.emission) > 0.0f) {
                    float4 medEm4 = EvalRgbOrSpd4(scene, med.emission, -1, heroLambda);
                    bestEmit4 =
                        make_float4(medEm4.x * (1.0f - tr4.x) / fmaxf(1e-6f, baseSigmaT4.x),
                                    medEm4.y * (1.0f - tr4.y) / fmaxf(1e-6f, baseSigmaT4.y),
                                    medEm4.z * (1.0f - tr4.z) / fmaxf(1e-6f, baseSigmaT4.z),
                                    (heroLambda > 0.0f)
                                        ? (medEm4.w * (1.0f - tr4.w) / fmaxf(1e-6f, baseSigmaT4.w))
                                        : 0.0f);
                }
            }
        } else {
            float rgbMaxSig = fmaxf(1e-6f, MaxComponent(med.sigmaA + med.sigmaS));
            float ratioScale =
                (heroLambda != 0.0f) ? fmaxf(1.0f, MaxComponent4(baseSigmaT4) / rgbMaxSig) : 1.0f;
            float t = t0;
            uint32_t steps = 0u;
            float4 candEmit4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 candWeight4 = one4;
            while (t < t1 - 1e-5f && steps < 256u) {
                ++steps;
                float muCell = 0.0f;
                float tCellEnd = t1;
                LookupMacroCellDDA(ray.o, ray.d, t, t1, med, scene.volumeMajorants, &muCell,
                                   &tCellEnd);
                muCell *= ratioScale;
                if (muCell <= 1e-6f) {
                    t = tCellEnd;
                    continue;
                }
                float dt = -logf(fmaxf(1e-7f, 1.0f - MediumRand01(rng))) / muCell;
                if (t + dt >= tCellEnd) {
                    t = tCellEnd;
                    continue;
                }
                t += dt;
                Point3f p = ray.o + t * ray.d;
                Vec3f uvw = WorldToVolumeUVW(p, med);
                float rho =
                    SampleVolTex3D(scene.volumeTextures, med.densityTexId, uvw) * med.densityScale;
                if (med.temperatureTexId >= 0 && med.blackbodyIntensity > 0.0f) {
                    float tNorm = SampleVolTex3D(scene.volumeTextures, med.temperatureTexId, uvw);
                    if (tNorm > 0.05f) {
                        float4 bb4 = EvalBlackbody4(tNorm * med.blackbodyTempScale, heroLambda);
                        candEmit4 =
                            Add4(candEmit4, Scale4(Mul4(candWeight4, bb4),
                                                   med.blackbodyIntensity * tNorm / muCell));
                    }
                }
                float4 sigmaA4 = Scale4(baseSigmaA4, rho);
                float4 sigmaS4 = Scale4(baseSigmaS4, rho);
                float avgS = MeanActive4(sigmaS4, heroLambda);
                float avgA = MeanActive4(sigmaA4, heroLambda);
                if (heroLambda == 0.0f) {
                    avgS = (sigmaS4.x + sigmaS4.y + sigmaS4.z) * (1.0f / 3.0f);
                    avgA = (sigmaA4.x + sigmaA4.y + sigmaA4.z) * (1.0f / 3.0f);
                }
                float pS = Clamp(avgS / muCell, 0.0f, 0.999f);
                float pA = Clamp(avgA / muCell, 0.0f, 0.999f - pS);
                float uEvent = MediumRand01(rng);
                if (uEvent < pS) {
                    if (avgS > 1e-7f) {
                        candWeight4 = Scale4(Mul4(candWeight4, sigmaS4), 1.0f / avgS);
                    }
                    bestT = t;
                    bestMed = m;
                    scattered = true;
                    absorbed = false;
                    bestG = med.g;
                    bestWeight4 = candWeight4;
                    bestEmit4 = candEmit4;
                    break;
                } else if (uEvent < pS + pA) {
                    bestT = t;
                    bestMed = m;
                    scattered = false;
                    absorbed = true;
                    bestWeight4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    bestEmit4 = candEmit4;
                    break;
                } else {
                    float4 sigmaN4 = make_float4(
                        fmaxf(0.0f, muCell - sigmaA4.x - sigmaS4.x),
                        fmaxf(0.0f, muCell - sigmaA4.y - sigmaS4.y),
                        fmaxf(0.0f, muCell - sigmaA4.z - sigmaS4.z),
                        (heroLambda > 0.0f) ? fmaxf(0.0f, muCell - sigmaA4.w - sigmaS4.w) : 0.0f);
                    float avgN = (heroLambda == 0.0f)
                                     ? ((sigmaN4.x + sigmaN4.y + sigmaN4.z) * (1.0f / 3.0f))
                                     : MeanActive4(sigmaN4, heroLambda);
                    if (avgN > 1e-7f) {
                        candWeight4 = Scale4(Mul4(candWeight4, sigmaN4), 1.0f / avgN);
                    }
                }
            }
            if (!scattered && !absorbed && MeanActive4(candEmit4, heroLambda) > 0.0f) {
                bestEmit4 = Add4(bestEmit4, candEmit4);
            }
        }
    }

    // Pass 2: combine transmittance/emission of all other media along [0, bestT]
    float4 otherTr4 = one4;
    float4 otherEmit4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t m = 0u; m < scene.mediumCount; ++m) {
        if (m == bestMed) continue;
        const GpuMedium med = scene.media[m];
        float t0 = 0.0f;
        float t1 = 0.0f;
        if (!IntersectMediumAABB(ray.o, ray.d, bestT, med, &t0, &t1)) {
            continue;
        }
        if (static_cast<MediumType>(med.type) == MediumType::kHomogeneous) {
            float4 sA4, sS4, sigmaT4;
            EvalMediumSpectralParams4(scene, med, heroLambda, &sA4, &sS4, &sigmaT4);
            float segLen = t1 - t0;
            float4 trM = make_float4(expf(-sigmaT4.x * segLen),
                                     (heroLambda < 0.0f) ? 0.0f : expf(-sigmaT4.y * segLen),
                                     (heroLambda < 0.0f) ? 0.0f : expf(-sigmaT4.z * segLen),
                                     (heroLambda > 0.0f) ? expf(-sigmaT4.w * segLen) : 0.0f);
            if (Luminance(med.emission) > 0.0f) {
                float4 medEm4 = EvalRgbOrSpd4(scene, med.emission, -1, heroLambda);
                otherEmit4.x += medEm4.x * (1.0f - trM.x) / fmaxf(1e-6f, sigmaT4.x);
                otherEmit4.y += medEm4.y * (1.0f - trM.y) / fmaxf(1e-6f, sigmaT4.y);
                otherEmit4.z += medEm4.z * (1.0f - trM.z) / fmaxf(1e-6f, sigmaT4.z);
                if (heroLambda > 0.0f) {
                    otherEmit4.w += medEm4.w * (1.0f - trM.w) / fmaxf(1e-6f, sigmaT4.w);
                }
            }
            otherTr4 = Mul4(otherTr4, trM);
        } else {
            uint32_t trSeed = HashCombine(seed, m * 0x517CC1B7u + 3u);
            DeviceSceneView singleM = scene;
            singleM.media = &med;
            singleM.mediumCount = 1u;
            otherTr4 = Mul4(otherTr4, EvaluateMediaTransmittance4(singleM, Ray(ray.o, ray.d, bestT),
                                                                  trSeed, heroLambda));
        }
        if (MaxComponent4(otherTr4) < 1e-6f) break;
    }

    if (absorbed) {
        *beta4IO = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *scatteredOut = false;
        *scatterTOut = bestT;
        *scatterGOut = 0.0f;
        *emission4Out = Mul4(origBeta4, Add4(otherEmit4, Mul4(bestEmit4, otherTr4)));
        return;
    }

    if (!scattered && bestMed == 0xFFFFFFFFu) {
        *beta4IO = Mul4(origBeta4, otherTr4);
    } else {
        *beta4IO = Mul4(Mul4(origBeta4, otherTr4), bestWeight4);
    }
    *scatteredOut = scattered;
    *scatterTOut = bestT;
    *scatterGOut = bestG;
    *emission4Out = Mul4(origBeta4, Add4(otherEmit4, Mul4(bestEmit4, otherTr4)));
}

__device__ __noinline__ void EvalVolumeNEE(const DeviceSceneView& scene, const Point3f& p,
                                           const Vec3f& wo, float g, float4 beta4, uint32_t depth,
                                           uint32_t sampleKey, uint32_t pix, uint32_t seed,
                                           uint32_t samplerCfg, float indirectClamp, float rayTime,
                                           float heroLambda, ShadowRayQueue::View shadowQ) {
    if (!SceneHasAnyLight(scene)) return;

    uint32_t basePair = 4u + depth * 8u;
    Vec2f uLightPos = SampleQmc2D(sampleKey, basePair, seed, samplerCfg);
    float uLightPick = SampleQmc1D(sampleKey, basePair * 2u + 2u, seed, samplerCfg);

    UnifiedNeeSample nee = SampleUnifiedLightNEE(scene, p, 0.0f, Normal3f(0.0f, 1.0f, 0.0f),
                                                 Normal3f(0.0f, 1.0f, 0.0f), false, uLightPick,
                                                 uLightPos, heroLambda != 0.0f);

    if (nee.valid) {
        float phase = EvalHenyeyGreenstein(Dot(wo, nee.wi), g);
        if (phase > 0.0f) {
            float misWeight = nee.isDelta ? 1.0f : PowerHeuristic(1, nee.pdf, 1, phase);
            float scalarW = phase * misWeight / nee.pdf;
            if (heroLambda != 0.0f) {
                float4 rad4 = EvalRgbOrSpd4(scene, nee.radiance, nee.spdId, heroLambda);
                if (nee.hasTexScale) {
                    rad4 = Mul4(rad4, EvalRgbOrSpd4(scene, nee.radiance, -1, heroLambda));
                }
                float4 ld4 = Scale4(Mul4(beta4, rad4), scalarW);
                if (depth > 0u) ld4 = ClampRadiance4(ld4, indirectClamp);
                if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
                    uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                    PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), BetaVec3(ld4),
                                  shadowPix, rayTime, heroLambda, ld4.w);
                }
            } else {
                Vec3f ld = BetaVec3(beta4) * nee.radiance * scalarW;
                if (depth > 0u) ld = ClampRadiance(ld, indirectClamp);
                if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                    uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                    PushShadowRay(shadowQ, Ray(nee.shadowOrig, nee.wi, nee.tMax), ld, shadowPix,
                                  rayTime, heroLambda);
                }
            }
        }
    }
}

template <bool kTwoLevel>
__device__ __forceinline__ void
SampleMediumImpl(DeviceSceneView scene, MediumRayQueue::View mediumQ, uint32_t depth,
                 uint32_t sampleIdx, int maxDepth, int rrStartDepth, float indirectClamp,
                 MissQueue::View missQ, HitAreaLightQueue::View lightQ,
                 MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
                 MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
                 RayQueue::View nextRays, ShadowRayQueue::View shadowQ, FilmBuffer::View film) {
    uint32_t rawCount = *mediumQ.count;
    uint32_t count = (rawCount < mediumQ.capacity) ? rawCount : mediumQ.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        Ray ray(Point3f(mediumQ.ox[i], mediumQ.oy[i], mediumQ.oz[i]),
                Vec3f(mediumQ.dx[i], mediumQ.dy[i], mediumQ.dz[i]), kInfinity);
        Vec3f beta(mediumQ.betaR[i], mediumQ.betaG[i], mediumQ.betaB[i]);
        float betaW = (mediumQ.betaW != nullptr) ? mediumQ.betaW[i] : 0.0f;
        uint32_t packedPix = mediumQ.pixelIdx[i];
        uint32_t pix = UnpackRayPixel(packedPix);
        uint32_t rayFlags = UnpackRayFlags(packedPix);
        float prevPdf = mediumQ.prevPdf[i];
        uint32_t prevNOct = mediumQ.prevNOct[i];
        uint64_t mediumStack = mediumQ.mediumStack[i];
        float coneWidth = mediumQ.coneWidth[i];
        float coneSpread = mediumQ.coneSpread[i];
        float rayTime = (mediumQ.rayTime != nullptr) ? mediumQ.rayTime[i] : 0.0f;
        float heroLambda = (mediumQ.heroLambda != nullptr) ? mediumQ.heroLambda[i] : 0.0f;
        float4 beta4 = MakeBeta4(beta, betaW);
        float hitT = mediumQ.hitT[i];
        uint32_t seed = HashCombine(pix, HashCombine(sampleIdx * 0x9E3779B9u + depth, 0x85EBCA6Bu));

        bool scattered = false;
        float scatterT = hitT;
        float scatterG = 0.0f;
        float4 volEmission4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        TrackRayThroughMedia(scene, ray, hitT, seed, heroLambda, &beta4, &scattered, &scatterT,
                             &scatterG, &volEmission4);

        if (MeanActive4(volEmission4, heroLambda) > 0.0f) {
            float4 em4 = (depth > 0u) ? ClampRadiance4(volEmission4, indirectClamp) : volEmission4;
            Vec3f em = (heroLambda != 0.0f) ? SpectralToLinearRGB4(em4, heroLambda) : BetaVec3(em4);
            AddFilmRadiance(film, pix, em, depth == 0u);
        }

        if (scattered) {
            if (MaxComponent4(beta4) <= 1e-6f || !IsFinite4(beta4)) continue;
            Point3f pScatter = ray.o + scatterT * ray.d;
            Vec3f wo = -ray.d;
            uint32_t sampleKey =
                ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);
            EvalVolumeNEE(scene, pScatter, wo, scatterG, beta4, depth, sampleKey, pix, seed,
                          film.samplerCfg, indirectClamp, rayTime, heroLambda, shadowQ);

            if (static_cast<int>(depth) + 1 < maxDepth) {
                uint32_t basePair = 4u + depth * 8u;
                Vec2f uPhase = SampleQmc2D(sampleKey, basePair + 2u, HashCombine(seed, 0x94D049BBu),
                                           film.samplerCfg);
                float phasePdf = 0.0f;
                Vec3f wi = SampleHenyeyGreenstein(wo, scatterG, uPhase, &phasePdf);
                if (phasePdf > 1e-6f && IsFinite(wi)) {
                    float4 newBeta4 = beta4;
                    if (static_cast<int>(depth) + 1 >= rrStartDepth) {
                        float qRR = Clamp(MaxComponent4(newBeta4), 0.05f, 0.95f);
                        float uRR = SampleQmc1D(sampleKey, basePair * 2u + 6u,
                                                HashCombine(seed, 0xBF58476Du), film.samplerCfg);
                        if (uRR > qRR) continue;
                        newBeta4 = Scale4(newBeta4, 1.0f / qRR);
                    }
                    float nextConeWidth = coneWidth + scatterT * coneSpread;
                    PushNextRay(nextRays, Ray(pScatter, wi, kInfinity), BetaVec3(newBeta4),
                                Normal3f(0.0f, 1.0f, 0.0f), phasePdf, pix, kPixelFlagMediumScatter,
                                mediumStack, nextConeWidth, coneSpread, rayTime, heroLambda,
                                newBeta4.w);
                }
            }
            continue;
        }

        if (MaxComponent4(beta4) <= 1e-6f || !IsFinite4(beta4)) continue;
        uint32_t triIdx = mediumQ.triIdx[i];
        uint32_t instIdx = mediumQ.instIdx[i];
        if (triIdx == 0xFFFFFFFFu) {
            PushMissItem(missQ, ray.d, BetaVec3(beta4), prevPdf, rayFlags, pix, heroLambda, beta4.w,
                         ray.o, prevNOct);
        } else if (instIdx == kMediumHitAnalyticInst) {
            AnalyticLightHit ah{};
            ah.punctualIdx = triIdx;
            ah.t = hitT;
            ah.normal = Normal3f(mediumQ.errX[i], mediumQ.errY[i], mediumQ.errZ[i]);
            ah.uv = Vec2f(mediumQ.b1[i], mediumQ.b2[i]);
            ah.hit = true;
            ProcessAnalyticLightHit(scene, ray, prevNOct, prevPdf, rayFlags, BetaVec3(beta4), pix,
                                    depth, ah, mediumStack, lightQ, film, heroLambda, beta4.w);
        } else {
            Vec3f pErr(mediumQ.errX[i], mediumQ.errY[i], mediumQ.errZ[i]);
            ProcessClosestHitSurface<kTwoLevel>(
                scene, ray, prevNOct, prevPdf, rayFlags, BetaVec3(beta4), pix, depth, triIdx,
                instIdx, hitT, mediumQ.b1[i], mediumQ.b2[i], pErr, mediumStack, coneWidth,
                coneSpread, lightQ, matteQ, glossyQ, glassMirrorQ, specialMatQ, film, rayTime,
                heroLambda, beta4.w);
        }
    }
}

__global__ __launch_bounds__(128, 3) void SampleMediumFlatKernel(
    DeviceSceneView scene, MediumRayQueue::View mediumQ, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, MissQueue::View missQ,
    HitAreaLightQueue::View lightQ, MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    RayQueue::View nextRays, ShadowRayQueue::View shadowQ, FilmBuffer::View film) {
    SampleMediumImpl<false>(scene, mediumQ, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp,
                            missQ, lightQ, matteQ, glossyQ, glassMirrorQ, specialMatQ, nextRays,
                            shadowQ, film);
}

__global__ __launch_bounds__(128, 3) void SampleMediumTLASKernel(
    DeviceSceneView scene, MediumRayQueue::View mediumQ, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, MissQueue::View missQ,
    HitAreaLightQueue::View lightQ, MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    RayQueue::View nextRays, ShadowRayQueue::View shadowQ, FilmBuffer::View film) {
    SampleMediumImpl<true>(scene, mediumQ, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp,
                           missQ, lightQ, matteQ, glossyQ, glassMirrorQ, specialMatQ, nextRays,
                           shadowQ, film);
}

void ConfigureTraceKernels() {
    CUDA_CHECK(cudaFuncSetAttribute(TraceClosestHitKernel,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(TraceClosestHitTLASKernel,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(TraceSssRaysKernel,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(TraceSssRaysTLASKernel,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(TraceShadowRaysKernel,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(TraceShadowRaysTLASKernel,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared));
}

uint32_t CWBVHSharedStackDepth() {
    return static_cast<uint32_t>(kCWBVHSharedStackDepth);
}

uint32_t CWBVHOverflowDepth() {
    return static_cast<uint32_t>(kCWBVHOverflowDepth);
}

void LaunchResetBounceQueues(uint32_t* missCount, uint32_t* hitLightCount, uint32_t* matteCount,
                             uint32_t* glossyCount, uint32_t* glassMirrorCount,
                             uint32_t* specialMatCount, uint32_t* sssRay0Count,
                             uint32_t* mediumRayCount, uint32_t* shadowCount,
                             uint32_t* nextRayCount, uint32_t* rayCursors, cudaStream_t stream) {
    ResetBounceQueuesKernel<<<1, 1, 0, stream>>>(
        missCount, hitLightCount, matteCount, glossyCount, glassMirrorCount, specialMatCount,
        sssRay0Count, mediumRayCount, shadowCount, nextRayCount, rayCursors);
    CUDA_CHECK_LAST();
}

void LaunchResetSssStep(uint32_t* sssWalkCount, uint32_t* nextSssRayCount, uint32_t* sssRayCursor,
                        cudaStream_t stream) {
    ResetSssStepKernel<<<1, 1, 0, stream>>>(sssWalkCount, nextSssRayCount, sssRayCursor);
    CUDA_CHECK_LAST();
}

void LaunchGenerateCameraRays(const GpuCamera& cam, RenderTile tile, uint32_t sampleIdx,
                              PixelFilterType pixelFilter, float filterRadius, float filterSigma,
                              float filterB, float filterC, RayQueue::View outRays,
                              FilmBuffer::View film, bool adaptiveActive, bool enableSpectral,
                              cudaStream_t stream) {
    dim3 block2D(16, 8);
    dim3 grid2D((tile.w + block2D.x - 1u) / block2D.x, (tile.h + block2D.y - 1u) / block2D.y);
    GenerateCameraRaysKernel<<<grid2D, block2D, 0, stream>>>(
        cam, tile, sampleIdx, pixelFilter, filterRadius, filterSigma, filterB, filterC, outRays,
        film, adaptiveActive, enableSpectral);
    CUDA_CHECK_LAST();
}

void LaunchSortRays(uint32_t sortGrid, RayQueue::View rays, Point3f bMin, Vec3f invDiag,
                    uint32_t* rayBuckets, uint32_t* bucketCounts, uint32_t* bucketOffsets,
                    uint32_t* sortedRayIdx, cudaStream_t stream) {
    CountRayBucketsKernel<<<sortGrid, 256, 0, stream>>>(rays, bMin, invDiag, rayBuckets,
                                                        bucketCounts);
    CUDA_CHECK_LAST();
    PrefixSumBucketsKernel<<<1, kRaySortBuckets, 0, stream>>>(bucketCounts, bucketOffsets);
    CUDA_CHECK_LAST();
    ScatterSortedRayIndicesKernel<<<sortGrid, 256, 0, stream>>>(rays, rayBuckets, bucketOffsets,
                                                                sortedRayIdx);
    CUDA_CHECK_LAST();
}

void LaunchTraceClosestHit(bool twoLevel, uint32_t grid, DeviceSceneView scene, RayQueue::View rays,
                           const uint32_t* sortedRayIdx, uint32_t depth, uint32_t sampleIdx,
                           MissQueue::View missQ, HitAreaLightQueue::View lightQ,
                           MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
                           MaterialEvalQueue::View glassMirrorQ,
                           MaterialEvalQueue::View specialMatQ, MediumRayQueue::View mediumQ,
                           FilmBuffer::View film, unsigned long long* totalRays,
                           uint32_t* rayCursor, uint32_t* gOverflowBase,
                           uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount,
                           cudaStream_t stream) {
    if (twoLevel) {
        TraceClosestHitTLASKernel<<<grid, kBlockSize, 0, stream>>>(
            scene, rays, sortedRayIdx, depth, sampleIdx, missQ, lightQ, matteQ, glossyQ,
            glassMirrorQ, specialMatQ, mediumQ, film, totalRays, rayCursor, gOverflowBase,
            gOverflowMaskTMin, gOverflowCount);
    } else {
        TraceClosestHitKernel<<<grid, kBlockSize, 0, stream>>>(
            scene, rays, sortedRayIdx, depth, sampleIdx, missQ, lightQ, matteQ, glossyQ,
            glassMirrorQ, specialMatQ, mediumQ, film, totalRays, rayCursor, gOverflowBase,
            gOverflowMaskTMin, gOverflowCount);
    }
    CUDA_CHECK_LAST();
}

void LaunchTraceSssRays(bool twoLevel, uint32_t grid, DeviceSceneView scene,
                        SssRayQueue::View sssRays, uint32_t sampleIdx,
                        SubsurfaceWalkQueue::View sssWalkQ, unsigned long long* totalRays,
                        uint32_t* rayCursor, uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
                        uint32_t* gOverflowCount, cudaStream_t stream) {
    if (twoLevel) {
        TraceSssRaysTLASKernel<<<grid, kBlockSize, 0, stream>>>(scene, sssRays, sampleIdx, sssWalkQ,
                                                                totalRays, rayCursor, gOverflowBase,
                                                                gOverflowMaskTMin, gOverflowCount);
    } else {
        TraceSssRaysKernel<<<grid, kBlockSize, 0, stream>>>(scene, sssRays, sampleIdx, sssWalkQ,
                                                            totalRays, rayCursor, gOverflowBase,
                                                            gOverflowMaskTMin, gOverflowCount);
    }
    CUDA_CHECK_LAST();
}

void LaunchHandleMissRays(uint32_t grid, DeviceSceneView scene, MissQueue::View missQ,
                          uint32_t depth, float indirectClamp, FilmBuffer::View film,
                          cudaStream_t stream) {
    HandleMissRaysKernel<<<grid, kBlockSize, 0, stream>>>(scene, missQ, depth, indirectClamp, film);
    CUDA_CHECK_LAST();
}

void LaunchHandleAreaLightHits(uint32_t grid, DeviceSceneView scene, HitAreaLightQueue::View lightQ,
                               uint32_t depth, float indirectClamp, FilmBuffer::View film,
                               cudaStream_t stream) {
    HandleAreaLightHitsKernel<<<grid, kBlockSize, 0, stream>>>(scene, lightQ, depth, indirectClamp,
                                                               film);
    CUDA_CHECK_LAST();
}

void LaunchTraceShadowRays(bool twoLevel, uint32_t grid, DeviceSceneView scene,
                           ShadowRayQueue::View shadowQ, uint32_t sampleIdx, FilmBuffer::View film,
                           unsigned long long* totalRays, uint32_t* rayCursor,
                           uint32_t* gOverflowBase, uint32_t* gOverflowMaskTMin,
                           uint32_t* gOverflowCount, uint8_t* restirOccluded, cudaStream_t stream) {
    if (twoLevel) {
        TraceShadowRaysTLASKernel<<<grid, kBlockSize, 0, stream>>>(
            scene, shadowQ, sampleIdx, film, totalRays, rayCursor, gOverflowBase, gOverflowMaskTMin,
            gOverflowCount, restirOccluded);
    } else {
        TraceShadowRaysKernel<<<grid, kBlockSize, 0, stream>>>(
            scene, shadowQ, sampleIdx, film, totalRays, rayCursor, gOverflowBase, gOverflowMaskTMin,
            gOverflowCount, restirOccluded);
    }
    CUDA_CHECK_LAST();
}

void LaunchSampleMedium(bool twoLevel, uint32_t grid, DeviceSceneView scene,
                        MediumRayQueue::View mediumQ, uint32_t depth, uint32_t sampleIdx,
                        int maxDepth, int rrStartDepth, float indirectClamp, MissQueue::View missQ,
                        HitAreaLightQueue::View lightQ, MaterialEvalQueue::View matteQ,
                        MaterialEvalQueue::View glossyQ, MaterialEvalQueue::View glassMirrorQ,
                        MaterialEvalQueue::View specialMatQ, RayQueue::View nextRays,
                        ShadowRayQueue::View shadowQ, FilmBuffer::View film, cudaStream_t stream) {
    if (twoLevel) {
        SampleMediumTLASKernel<<<grid, kBlockSize, 0, stream>>>(
            scene, mediumQ, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, missQ, lightQ,
            matteQ, glossyQ, glassMirrorQ, specialMatQ, nextRays, shadowQ, film);
    } else {
        SampleMediumFlatKernel<<<grid, kBlockSize, 0, stream>>>(
            scene, mediumQ, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp, missQ, lightQ,
            matteQ, glossyQ, glassMirrorQ, specialMatQ, nextRays, shadowQ, film);
    }
    CUDA_CHECK_LAST();
}

} // namespace kernels
} // namespace pbrt
