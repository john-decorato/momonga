#include "accel/cwbvh_traversal.cuh"
#include "accel/optix_launch_params.cuh"
#include "camera/realistic_camera.cuh"
#include "core/cuda_check.cuh"
#include "core/math.cuh"
#include "gpu/caustics_sms.cuh"
#include "gpu/path_guiding.cuh"
#include "gpu/postprocess.cuh"
#include "gpu/restir_gi.cuh"
#include "gpu/wavefront_hit_shade.cuh"
#include "gpu/wavefront_integrator.hpp"
#include "lights/env_map.cuh"
#include "lights/light_eval.cuh"
#include "materials/bsdf_eval.cuh"
#include "materials/hair_bsdf.cuh"
#include "materials/layered_bsdf.cuh"
#include "materials/medium_stack.cuh"
#include "materials/sss.cuh"
#include "media/medium.cuh"
#include "sampling/pixel_filter.cuh"
#include "sampling/sampler.cuh"
#include "spectral/spectrum.cuh"

#include <algorithm>
#include <cstdint>

namespace pbrt {

namespace kernels {

constexpr uint32_t kBlockSize = 128u;
constexpr uint32_t kRaySortBuckets = 1024u;

inline GpuCamera BuildGpuCamera(const CameraParams& cam, uint32_t width, uint32_t height) {
    GpuCamera g{};
    g.pos = cam.position;
    Vec3f fwd = cam.lookAt - cam.position;
    g.forward = (LengthSquared(fwd) > 1e-12f) ? Normalize(fwd) : Vec3f(0.0f, 0.0f, -1.0f);
    Vec3f upRef = (LengthSquared(cam.up) > 1e-12f) ? Normalize(cam.up) : Vec3f(0.0f, 1.0f, 0.0f);
    Vec3f r = Cross(g.forward, upRef);
    if (LengthSquared(r) < 1e-8f) {
        Vec3f fallback =
            (fabsf(g.forward.y) > 0.9f) ? Vec3f(0.0f, 0.0f, -1.0f) : Vec3f(0.0f, 1.0f, 0.0f);
        r = Cross(g.forward, fallback);
    }
    g.right = Normalize(r);
    g.up = Normalize(Cross(g.right, g.forward));
    if (cam.flipX) {
        g.right = -g.right;
    }

    float aspect = static_cast<float>(width) / static_cast<float>(std::max(1u, height));
    if (cam.hasScreenWindow) {
        g.screenMinX = cam.screenWindow[0];
        g.screenMaxX = cam.screenWindow[1];
        g.screenMinY = cam.screenWindow[2];
        g.screenMaxY = cam.screenWindow[3];
    } else if (cam.fovShorterAxis && aspect < 1.0f) {
        g.screenMinX = -1.0f;
        g.screenMaxX = 1.0f;
        g.screenMinY = -1.0f / aspect;
        g.screenMaxY = 1.0f / aspect;
    } else {
        g.screenMinX = -aspect;
        g.screenMaxX = aspect;
        g.screenMinY = -1.0f;
        g.screenMaxY = 1.0f;
    }

    g.tanHalfFov = tanf(0.5f * Radians(Clamp(cam.vfovDeg, 1.0f, 179.0f)));
    g.lensRadius = fmaxf(0.0f, cam.lensRadius);
    g.focalDistance = fmaxf(1e-4f, cam.focalDistance);
    g.width = width;
    g.height = height;
    g.type = static_cast<uint32_t>(cam.type);
    g.shutterOpen = cam.shutterOpen;
    g.shutterClose = cam.shutterClose;
    g.hasMotion = cam.hasEndPose ? 1u : 0u;
    if (cam.hasEndPose) {
        g.endPos = cam.endPosition;
        Vec3f eFwd = cam.endLookAt - cam.endPosition;
        g.endForward = (LengthSquared(eFwd) > 1e-12f) ? Normalize(eFwd) : g.forward;
        Vec3f eUpRef = (LengthSquared(cam.endUp) > 1e-12f) ? Normalize(cam.endUp) : g.up;
        Vec3f eR = Cross(g.endForward, eUpRef);
        g.endRight = (LengthSquared(eR) > 1e-8f) ? Normalize(eR) : g.right;
        if (cam.flipX) g.endRight = -g.endRight;
        g.endUp = Normalize(Cross(g.endRight, g.endForward));
    } else {
        g.endPos = g.pos;
        g.endForward = g.forward;
        g.endRight = g.right;
        g.endUp = g.up;
    }
    g.apertureBlades = cam.apertureBlades;
    g.apertureRotation = cam.apertureRotation;
    g.vignetteStrength = cam.vignetteStrength;
    g.lensPresetId = cam.lensPresetId;
    g.focalLengthMm = cam.focalLengthMm;
    return g;
}

PBRT_D void PushNextRay(RayQueue::View q, const Ray& ray, const Vec3f& beta, const Normal3f& prevN,
                        float prevPdf, uint32_t pix, uint32_t flags,
                        uint64_t mediumStack = kEmptyMediumStack, float coneWidth = 0.0f,
                        float coneSpread = 0.0f, float rayTime = 0.0f, float heroLambda = 0.0f) {
    uint32_t idx = WarpAtomicInc(q.count);
    if (idx >= q.capacity) return;
    q.ox[idx] = ray.o.x;
    q.oy[idx] = ray.o.y;
    q.oz[idx] = ray.o.z;
    q.dx[idx] = ray.d.x;
    q.dy[idx] = ray.d.y;
    q.dz[idx] = ray.d.z;
    q.betaR[idx] = beta.x;
    q.betaG[idx] = beta.y;
    q.betaB[idx] = beta.z;
    q.prevNOct[idx] = EncodeOctUnit(prevN);
    q.prevPdf[idx] = prevPdf;
    q.pixelIdx[idx] = PackRayPixelFlags(pix, flags);
    if (q.mediumStack != nullptr) q.mediumStack[idx] = mediumStack;
    if (q.coneWidth != nullptr) q.coneWidth[idx] = coneWidth;
    if (q.coneSpread != nullptr) q.coneSpread[idx] = coneSpread;
    if (q.rayTime != nullptr) q.rayTime[idx] = rayTime;
    if (q.heroLambda != nullptr) q.heroLambda[idx] = heroLambda;
}

PBRT_D void PushShadowRay(ShadowRayQueue::View q, const Ray& ray, const Vec3f& ld, uint32_t pix,
                          float rayTime = 0.0f, float heroLambda = 0.0f) {
    uint32_t idx = WarpAtomicInc(q.count);
    if (idx >= q.capacity) return;
    q.ox[idx] = ray.o.x;
    q.oy[idx] = ray.o.y;
    q.oz[idx] = ray.o.z;
    q.dx[idx] = ray.d.x;
    q.dy[idx] = ray.d.y;
    q.dz[idx] = ray.d.z;
    q.tMax[idx] = ray.tMax;
    q.ldR[idx] = ld.x;
    q.ldG[idx] = ld.y;
    q.ldB[idx] = ld.z;
    if (q.rayTime != nullptr) q.rayTime[idx] = rayTime;
    if (q.heroLambda != nullptr) q.heroLambda[idx] = heroLambda;
    q.pixelIdx[idx] = pix;
}

__global__ __launch_bounds__(1, 1) void ResetBounceQueuesKernel(
    uint32_t* missCount, uint32_t* hitLightCount, uint32_t* matteCount, uint32_t* glossyCount,
    uint32_t* glassMirrorCount, uint32_t* specialMatCount, uint32_t* sssWalkCount,
    uint32_t* mediumRayCount, uint32_t* shadowCount, uint32_t* nextRayCount, uint32_t* rayCursors) {
    *missCount = 0u;
    *hitLightCount = 0u;
    *matteCount = 0u;
    *glossyCount = 0u;
    *glassMirrorCount = 0u;
    if (specialMatCount != nullptr) *specialMatCount = 0u;
    if (sssWalkCount != nullptr) *sssWalkCount = 0u;
    if (mediumRayCount != nullptr) *mediumRayCount = 0u;
    *shadowCount = 0u;
    *nextRayCount = 0u;
    rayCursors[0] = 0u;
    rayCursors[1] = 0u;
}

__global__ __launch_bounds__(128, 6) void GenerateCameraRaysKernel(
    GpuCamera cam, RenderTile tile, uint32_t sampleIdx, PixelFilterType pixelFilter,
    float filterRadius, RayQueue::View outRays, uint32_t* pixelSamples,
    const uint8_t* pixelConverged, bool adaptiveActive, bool enableSpectral) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;

    uint32_t x = tile.x + lx;
    uint32_t y = tile.y + ly;
    if (x >= cam.width || y >= cam.height) return;

    uint32_t pix = y * cam.width + x;
    if (adaptiveActive && pixelConverged != nullptr && pixelConverged[pix] != 0u) {
        return;
    }

    uint32_t raySlot = adaptiveActive ? WarpAtomicInc(outRays.count) : (ly * tile.w + lx);
    if (raySlot >= outRays.capacity) return;

    uint32_t seed = HashCombine(pix, 0x9E3779B9u);
    uint32_t qmcIdx = ZSobolSampleIndex(x, y, sampleIdx, 8u, seed);
    Vec2f jitter = SobolSample2D(qmcIdx, 0u, seed);
    Vec2f fOff = SamplePixelFilter(pixelFilter, filterRadius, jitter);

    float uPx = (static_cast<float>(x) + 0.5f + fOff.x) / static_cast<float>(cam.width);
    float vPx = (static_cast<float>(y) + 0.5f + fOff.y) / static_cast<float>(cam.height);
    float sx = Lerp(uPx, cam.screenMinX, cam.screenMaxX);
    float sy = Lerp(vPx, cam.screenMaxY, cam.screenMinY);

    float rayTime = 0.0f;
    if (cam.hasMotion != 0u || cam.shutterClose > cam.shutterOpen) {
        rayTime = SobolSample1D(sampleIdx, 2u, HashCombine(seed, 0xA24BAED4u));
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

    if (camType == CameraType::kRealistic || cam.lensPresetId > 0u) {
        uint32_t presetId = (cam.lensPresetId > 0u) ? cam.lensPresetId : 1u;
        Vec2f uLens = SobolSample2D(qmcIdx, 1u, HashCombine(seed, 0x517CC1B7u));
        float aspect = static_cast<float>(cam.height) / fmaxf(1.0f, static_cast<float>(cam.width));
        Point3f locO(0.0f);
        Vec3f locD(0.0f, 0.0f, 1.0f);
        float lensW = 1.0f;
        if (GenerateRealisticCameraRay(presetId, cam.apertureBlades, cam.apertureRotation, 36.0f,
                                       aspect, uPx, vPx, uLens, &locO, &locD, &lensW)) {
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
            Vec2f uLens = SobolSample2D(sampleIdx, 1u, HashCombine(seed, 0x517CC1B7u));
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
            Vec2f uLens = SobolSample2D(sampleIdx, 1u, HashCombine(seed, 0x517CC1B7u));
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
    outRays.betaG[raySlot] = camWeight;
    outRays.betaB[raySlot] = camWeight;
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
    if (enableSpectral && outRays.heroLambda != nullptr) {
        float uLambda = SobolSample1D(qmcIdx, 14u, HashCombine(seed, 0xD1B54A35u));
        outRays.heroLambda[raySlot] = kLambdaMin + uLambda * kLambdaSpan;
    }
    if (pixelSamples != nullptr) {
        pixelSamples[pix] += 1u;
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
                    MaterialEvalQueue::View specialMatQ, SubsurfaceWalkQueue::View sssWalkQ,
                    MediumRayQueue::View mediumQ, FilmBuffer::View film,
                    unsigned long long* totalRays, uint32_t* rayCursor, uint32_t* gOverflowBase,
                    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount, uint32_t* sStackBase,
                    uint16_t* sStackMask, uint16_t* sStackTMin) {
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
            if (scene.curveCount > 0u || scene.spherePrimCount > 0u) {
                Ray extRay(ray.o, ray.d, hitT);
                ExtraPrimHit eh =
                    IntersectExtraPrimitives(extRay, scene.curves, scene.curveCount,
                                             scene.spherePrims, scene.spherePrimCount);
                if (eh.hit) {
                    if (scene.mediumCount > 0u) {
                        beta *= EvaluateMediaTransmittance(
                            scene.media, scene.mediumCount, scene.volumeTextures,
                            scene.volumeMajorants, Ray(ray.o, ray.d, eh.t), alphaHash);
                    }
                    if (MaxComponent(beta) > 1e-6f) {
                        ProcessExtraPrimitiveHit(scene, ray, beta, pix, depth, rayFlags, eh,
                                                 mediumStack, coneWidth, coneSpread, matteQ,
                                                 glossyQ, glassMirrorQ, specialMatQ, sssWalkQ, film,
                                                 rayTime, heroLambda);
                    }
                    continue;
                }
            }
            if (scene.mediumCount > 0u && mediumQ.ox != nullptr &&
                RayOverlapsAnyMedium(scene, ray, hitT)) {
                PushMediumRayItem(mediumQ, ray, prevNOct, prevPdf, packedPix, mediumStack,
                                  coneWidth, coneSpread, beta, hitT,
                                  hit.hit ? hit.triIdx : 0xFFFFFFFFu,
                                  hit.hit ? hit.instIdx : 0xFFFFFFFFu, hit.u, hit.v, hit.pError,
                                  rayTime, heroLambda);
            } else if (!hit.hit) {
                PushMissItem(missQ, ray.d, beta, prevPdf, rayFlags, pix, heroLambda);
            } else {
                ProcessClosestHitSurface<kTwoLevel>(
                    scene, ray, prevNOct, prevPdf, rayFlags, beta, pix, depth, hit.triIdx,
                    hit.instIdx, hit.t, hit.u, hit.v, hit.pError, mediumStack, coneWidth,
                    coneSpread, lightQ, matteQ, glossyQ, glassMirrorQ, specialMatQ, sssWalkQ, film,
                    rayTime, heroLambda);
            }
        }
    }
}

__global__ __launch_bounds__(128, 4) void TraceClosestHitKernel(
    DeviceSceneView scene, RayQueue::View rays, const uint32_t* sortedRayIdx, uint32_t depth,
    uint32_t sampleIdx, MissQueue::View missQ, HitAreaLightQueue::View lightQ,
    MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    SubsurfaceWalkQueue::View sssWalkQ, MediumRayQueue::View mediumQ, FilmBuffer::View film,
    unsigned long long* totalRays, uint32_t* rayCursor, uint32_t* gOverflowBase,
    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];
    TraceClosestHitImpl<false>(scene, rays, sortedRayIdx, depth, sampleIdx, missQ, lightQ, matteQ,
                               glossyQ, glassMirrorQ, specialMatQ, sssWalkQ, mediumQ, film,
                               totalRays, rayCursor, gOverflowBase, gOverflowMaskTMin,
                               gOverflowCount, sStackBase, sStackMask, sStackTMin);
}

__global__ __launch_bounds__(128, 4) void TraceClosestHitTLASKernel(
    DeviceSceneView scene, RayQueue::View rays, const uint32_t* sortedRayIdx, uint32_t depth,
    uint32_t sampleIdx, MissQueue::View missQ, HitAreaLightQueue::View lightQ,
    MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    SubsurfaceWalkQueue::View sssWalkQ, MediumRayQueue::View mediumQ, FilmBuffer::View film,
    unsigned long long* totalRays, uint32_t* rayCursor, uint32_t* gOverflowBase,
    uint32_t* gOverflowMaskTMin, uint32_t* gOverflowCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * kBlockSize];
    __shared__ uint16_t sStackTMin[kCWBVHSharedStackDepth * kBlockSize];
    TraceClosestHitImpl<true>(scene, rays, sortedRayIdx, depth, sampleIdx, missQ, lightQ, matteQ,
                              glossyQ, glassMirrorQ, specialMatQ, sssWalkQ, mediumQ, film,
                              totalRays, rayCursor, gOverflowBase, gOverflowMaskTMin,
                              gOverflowCount, sStackBase, sStackMask, sStackTMin);
}

PBRT_HD float LightCategoryProb(const DeviceSceneView& scene) {
    int n = (scene.envMap.valid ? 1 : 0) + (scene.lightCount > 0u ? 1 : 0) +
            (scene.punctualLightCount > 0u ? 1 : 0);
    return (n > 0) ? (1.0f / static_cast<float>(n)) : 0.0f;
}

PBRT_D Vec3f ClampRadiance(const Vec3f& c, float maxLum) {
    if (maxLum <= 0.0f) return c;
    float lum = Luminance(c);
    if (lum > maxLum) {
        return c * (maxLum / lum);
    }
    return c;
}

__global__ __launch_bounds__(128, 6) void HandleMissRaysKernel(DeviceSceneView scene,
                                                               MissQueue::View missQ,
                                                               uint32_t depth, float indirectClamp,
                                                               FilmBuffer::View film) {
    if (!scene.envMap.valid && !scene.enableSky) return;
    uint32_t rawCount = *missQ.count;
    uint32_t count = (rawCount < missQ.capacity) ? rawCount : missQ.capacity;
    if (count == 0u) return;

    float pEnv = LightCategoryProb(scene);
    bool isDirect = (depth <= 1u);
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t flags = missQ.flags[i];
        if (depth > 0u && (flags & kPixelFlagRestirHandled) != 0u) continue;
        Vec3f dir(missQ.dx[i], missQ.dy[i], missQ.dz[i]);
        Vec3f beta(missQ.betaR[i], missQ.betaG[i], missQ.betaB[i]);
        float heroLambda = (missQ.heroLambda != nullptr) ? missQ.heroLambda[i] : 0.0f;
        if (scene.envMap.valid) {
            Vec3f le = EvalEnvMap(scene.envMap, dir);
            bool isSpec = (flags & kPixelFlagSpecular) != 0u;
            float weight = 1.0f;
            if (depth > 0u && !isSpec) {
                float envPdf = EnvMapPdf(scene.envMap, dir) * pEnv;
                weight = PowerHeuristic(1, missQ.prevPdf[i], 1, envPdf);
            }
            Vec3f rad = beta * le * weight;
            if (depth > 0u) rad = ClampRadiance(rad, indirectClamp);
            if (heroLambda > 0.0f) {
                rad = SpectralSampleToLinearRGB(EvalRgbSpectrum(rad, heroLambda), heroLambda);
            }
            AddFilmRadiance(film, missQ.pixelIdx[i], rad, isDirect);
        } else {
            Vec3f le = EvaluateEnvLight(dir, scene.enableSky, scene.skyIntensity);
            Vec3f rad = beta * le;
            if (depth > 0u) rad = ClampRadiance(rad, indirectClamp);
            if (heroLambda > 0.0f) {
                rad = SpectralSampleToLinearRGB(EvalRgbSpectrum(rad, heroLambda), heroLambda);
            }
            AddFilmRadiance(film, missQ.pixelIdx[i], rad, isDirect);
        }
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

    float pArea = LightCategoryProb(scene);
    bool isDirect = (depth <= 1u);
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t flags = lightQ.flags[i];
        if (depth > 0u && (flags & kPixelFlagRestirHandled) != 0u) continue;
        uint32_t lid = lightQ.lightId[i];
        const GpuAreaLight light = scene.lights[lid];
        Vec3f wi(lightQ.dirX[i], lightQ.dirY[i], lightQ.dirZ[i]);
        float dotLight = Dot(light.normal, -wi);
        float cosLight = light.IsDoubleSided() ? fabsf(dotLight) : dotLight;
        if (cosLight <= 0.0f) continue;

        Vec3f rad = light.radiance;
        if (light.emissiveTexId >= 0 &&
            static_cast<uint32_t>(light.emissiveTexId) < scene.textureCount) {
            float4 emTex =
                tex2D<float4>(scene.textures[light.emissiveTexId], lightQ.uvX[i], lightQ.uvY[i]);
            rad *= Vec3f(emTex.x, emTex.y, emTex.z);
        }
        if (Luminance(rad) <= 0.0f) continue;

        Vec3f beta(lightQ.betaR[i], lightQ.betaG[i], lightQ.betaB[i]);
        float weight = 1.0f;

        if (depth > 0u && (flags & kPixelFlagSpecular) == 0u && scene.lightCount > 0u) {
            Point3f prevO(lightQ.prevOx[i], lightQ.prevOy[i], lightQ.prevOz[i]);
            Normal3f prevN(lightQ.prevNx[i], lightQ.prevNy[i], lightQ.prevNz[i]);
            bool hasPrevNormal = (flags & kPixelFlagMediumScatter) == 0u;
            float pmf = LightBVHPmf(scene.lightNodes, scene.lights, scene.lightNodeCount, prevO,
                                    prevN, hasPrevNormal, lid);
            float dist = lightQ.hitDist[i];
            float lightPdf = pmf * pArea * (dist * dist) / (fmaxf(light.area, 1e-10f) * cosLight);
            weight = PowerHeuristic(1, lightQ.prevPdf[i], 1, lightPdf);
        }

        Vec3f contrib = beta * rad * weight;
        if (depth > 0u) contrib = ClampRadiance(contrib, indirectClamp);
        float heroLambda = (lightQ.heroLambda != nullptr) ? lightQ.heroLambda[i] : 0.0f;
        if (heroLambda > 0.0f) {
            contrib = SpectralSampleToLinearRGB(EvalRgbSpectrum(contrib, heroLambda), heroLambda);
        }
        AddFilmRadiance(film, lightQ.pixelIdx[i], contrib, isDirect);
    }
}

__device__ __noinline__ void PushGuidingTrain(GuidingTrainQueue::View q, uint32_t cellIdx,
                                              const Vec3f& wi, float w) {
    if (q.cellIdx == nullptr || w <= 1e-5f || !isfinite(w)) return;
    uint32_t idx = WarpAtomicInc(q.count);
    if (idx >= q.capacity) return;
    q.cellIdx[idx] = cellIdx;
    q.wx[idx] = wi.x;
    q.wy[idx] = wi.y;
    q.wz[idx] = wi.z;
    q.weight[idx] = w;
}

__device__ __noinline__ void ApplySpectralMaterialParams(GpuMaterial* mat, float heroLambda,
                                                         float cosThetaI) {
    if (mat->dispersionAbbe > 0.0f) {
        mat->eta = CauchyIOR(mat->eta, mat->dispersionAbbe, heroLambda);
    }
    mat->albedo = Vec3f(EvalRgbSpectrum(mat->albedo, heroLambda));
    mat->specular = Vec3f(EvalRgbSpectrum(mat->specular, heroLambda));
    mat->k = Vec3f(EvalRgbSpectrum(mat->k, heroLambda));
    mat->sheenColor = Vec3f(EvalRgbSpectrum(mat->sheenColor, heroLambda));
    mat->attenuationSigma = Vec3f(EvalRgbSpectrum(mat->attenuationSigma, heroLambda));
    if (mat->iridescence > 0.0f) {
        float tf = EvalThinFilmSpectral(cosThetaI, 1.0f, mat->iridescenceIor, mat->eta,
                                        mat->iridescenceThicknessNm, heroLambda);
        mat->specular *= Lerp(mat->iridescence, 1.0f, tf);
        mat->iridescence = 0.0f;
    }
}

template <int kCategoryMode, bool kRestirMode>
__device__ void
ShadeMaterialItem(uint32_t i, DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth,
                  uint32_t sampleIdx, int maxDepth, int rrStartDepth, float indirectClamp,
                  RayQueue::View nextRays, ShadowRayQueue::View shadowQ, FilmBuffer::View film,
                  PrimaryGBuffer::View restirGb, const GuidingCell* guidingCells = nullptr,
                  GuidingTrainQueue::View guidingTrain = {}, bool enableSmsCaustics = false) {
    uint32_t pix = q.pixelIdx[i];
    Point3f p(q.px[i], q.py[i], q.pz[i]);
    float errDist = q.errDist[i];
    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    Normal3f ng = DecodeOctUnit(q.ngOct[i]);
    Normal3f ns = DecodeOctUnit(q.nsOct[i]);
    uint32_t matIdFlags = q.matIdFlags[i];
    uint32_t matId = matIdFlags & kMatIdMask;
    bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;

    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    Vec2f uv(q.uvX[i], q.uvY[i]);
    float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
    GpuMaterial mat = scene.materials[matId];

    bool isTranslucent = false;
    if constexpr (kCategoryMode == 0) {
        isTranslucent = (static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent);
    }

    Vec3f mirrorAlbTex(1.0f);
    float footprint = (q.coneFootprint != nullptr) ? q.coneFootprint[i] : 0.0f;
    auto sampleTexLod = [&](int32_t texId, float u, float v) -> float4 {
        float lod = 0.0f;
        if (scene.textureDims != nullptr && footprint > 0.0f) {
            lod = Clamp(log2f(fmaxf(1e-6f, footprint * scene.textureDims[texId])), 0.0f, 10.0f);
        }
        return tex2DLod<float4>(scene.textures[texId], u, v, lod);
    };
    if (scene.textureCount > 0u) {
        if (mat.normalTexId >= 0 || mat.bumpTexId >= 0) {
            float bitangentSign = ((matIdFlags & kMatFlagBitangentSignNeg) != 0u) ? -1.0f : 1.0f;
            Vec3f dpdu = hasTangent ? DecodeOctUnit(q.dpduOct[i]) : Vec3f(0.0f);
            if (mat.normalTexId >= 0 &&
                static_cast<uint32_t>(mat.normalTexId) < scene.textureCount) {
                Frame nFrame = Frame::FromZAndTangent(ns, dpdu);
                float4 nTex = sampleTexLod(mat.normalTexId, uv.x, uv.y);
                float nx = nTex.x * 2.0f - 1.0f;
                float ny = nTex.y * 2.0f - 1.0f;
                float nz = (((mat.flags & kMatFlagNormalTwoChannel) != 0u) || (nTex.z == 0.0f))
                               ? sqrtf(fmaxf(0.0f, 1.0f - nx * nx - ny * ny))
                               : (nTex.z * 2.0f - 1.0f);
                Vec3f nTS(nx * mat.normalScale, ny * mat.normalScale, nz);
                if (LengthSquared(nTS) > 1e-8f) {
                    nTS = Normalize(nTS);
                    Normal3f nsMapped = Normalize(
                        nFrame.x * nTS.x + (nFrame.y * bitangentSign) * nTS.y + nFrame.z * nTS.z);
                    if (Dot(nsMapped, ng) * Dot(ns, ng) > 0.0f) {
                        ns = nsMapped;
                    }
                }
            }
            if (mat.bumpTexId >= 0 && static_cast<uint32_t>(mat.bumpTexId) < scene.textureCount) {
                Frame bumpFrame = Frame::FromZAndTangent(ns, dpdu);
                constexpr float kBumpEps = 0.002f;
                float h0 = sampleTexLod(mat.bumpTexId, uv.x, uv.y).x;
                float hU = sampleTexLod(mat.bumpTexId, uv.x + kBumpEps, uv.y).x;
                float hV = sampleTexLod(mat.bumpTexId, uv.x, uv.y + kBumpEps).x;
                float dHdU = Clamp((hU - h0) / kBumpEps, -8.0f, 8.0f);
                float dHdV = Clamp((hV - h0) / kBumpEps, -8.0f, 8.0f);
                Normal3f nsBumped = Normalize(ns - dHdU * bumpFrame.x - dHdV * bumpFrame.y);
                if (Dot(nsBumped, ng) * Dot(ns, ng) > 0.0f) {
                    ns = nsBumped;
                }
            }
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
        if constexpr (kCategoryMode != 0) {
            if (mat.specularTexId >= 0 &&
                static_cast<uint32_t>(mat.specularTexId) < scene.textureCount) {
                float4 texel = sampleTexLod(mat.specularTexId, uv.x, uv.y);
                mat.specular *= Vec3f(texel.x, texel.y, texel.z);
            }
            if (mat.roughMetalTexId >= 0 &&
                static_cast<uint32_t>(mat.roughMetalTexId) < scene.textureCount) {
                float4 rm = sampleTexLod(mat.roughMetalTexId, uv.x, uv.y);
                if ((mat.flags & kMatFlagAnisoRoughTex) != 0u) {
                    mat.roughness = fmaxf(0.02f, mat.roughness * rm.y);
                    mat.roughnessV = fmaxf(0.02f, mat.roughnessV * rm.x);
                } else {
                    mat.roughness = fmaxf(0.02f, mat.roughness * rm.y);
                    mat.roughnessV = fmaxf(0.02f, mat.roughnessV * rm.y);
                    mat.metallic = Clamp(mat.metallic * rm.z, 0.0f, 1.0f);
                }
            }
            if (mat.extraTexId >= 0 && static_cast<uint32_t>(mat.extraTexId) < scene.textureCount) {
                if constexpr (kCategoryMode == 1) {
                    if ((mat.flags & kMatFlagClearcoatTex) != 0u) {
                        float ccTex = sampleTexLod(mat.extraTexId, uv.x, uv.y).x;
                        mat.clearcoat = Clamp(mat.clearcoat * ccTex, 0.0f, 1.0f);
                    }
                } else if constexpr (kCategoryMode == 2) {
                    if ((mat.flags & kMatFlagTransmissionTex) != 0u) {
                        float trTex = sampleTexLod(mat.extraTexId, uv.x, uv.y).x;
                        mat.albedo *= trTex;
                    }
                }
            }
        }
    }
    float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
    if ((mat.flags & kMatFlagProcedural) != 0u && mat.proceduralNodeIdx >= 0 &&
        scene.proceduralNodeCount > 0u) {
        Vec3f procCol =
            EvalProceduralNode(scene.proceduralNodes, scene.proceduralNodeCount,
                               mat.proceduralNodeIdx, p, ns, scene.textures, scene.textureCount);
        mat.albedo *= procCol;
    }
    if (heroLambda > 0.0f) {
        ApplySpectralMaterialParams(&mat, heroLambda, fabsf(Dot(ns, wo)));
    }

    if (depth == 0u) {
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
    uint64_t mediumStack = (q.mediumStack != nullptr) ? q.mediumStack[i] : kEmptyMediumStack;
    uint64_t nextTransmittedStack = mediumStack;
    float etaIOver = -1.0f;
    float etaTOver = -1.0f;
    float nextConeWidth = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
    float nextConeSpread = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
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
            if ((mat.flags & kMatFlagThinWalled) == 0u) {
                bool entering = (Dot(ng, wo) > 0.0f);
                DielectricInterfaceInfo di =
                    ResolveDielectricInterface(mediumStack, matId, entering, scene.materials);
                if (di.isFalseInterface) {
                    if (static_cast<int>(depth) + 1 < maxDepth) {
                        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, -wo);
                        PushNextRay(nextRays, Ray(nextOrig, -wo, kInfinity), beta, ns, 1.0f, pix,
                                    kPixelFlagSpecular, di.transmittedStack, nextConeWidth,
                                    nextConeSpread, rayTime, heroLambda);
                    }
                    return;
                }
                etaIOver = di.etaI;
                etaTOver = di.etaT;
                nextTransmittedStack = di.transmittedStack;
            }
        }
    } else {
        if (Dot(ng, wo) < 0.0f) ng = -ng;
        if (Dot(ns, wo) < 0.0f) ns = -ns;
    }

    Frame frame = Frame::FromZ(ns);
    if constexpr (kCategoryMode != 0) {
        if (fabsf(mat.roughness - mat.roughnessV) > 1e-4f) {
            Vec3f dpduAniso = hasTangent ? DecodeOctUnit(q.dpduOct[i]) : Vec3f(0.0f);
            frame = Frame::FromZAndTangent(ns, dpduAniso);
        }
    }
    Vec3f woLocal = frame.ToLocal(wo);

    uint32_t basePair = 1u + depth * 4u;
    uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);

    // 1. Direct Lighting (ReSTIR DI at depth 0 if active, else NEE via Light BVH / Env / Punctual)
    bool hasArea = (scene.lightCount > 0u);
    bool hasEnv = scene.envMap.valid;
    bool hasPunctual = (scene.punctualLightCount > 0u);
    bool handleByRestir = false;
    if constexpr (kCategoryMode != 2 && kRestirMode) {
        bool roughEnoughForRestir = true;
        if constexpr (kCategoryMode == 1) {
            roughEnoughForRestir =
                (mat.roughness >= 0.22f && mat.roughnessV >= 0.22f && mat.clearcoat <= 0.1f);
        }
        if (!isTranslucent && roughEnoughForRestir && (hasArea || hasEnv || hasPunctual) &&
            pix < restirGb.capacity) {
            handleByRestir = true;
            restirGb.px[pix] = p.x;
            restirGb.py[pix] = p.y;
            restirGb.pz[pix] = p.z;
            restirGb.errDist[pix] = errDist;
            restirGb.ngOct[pix] = EncodeOctUnit(ng);
            restirGb.nsOct[pix] = EncodeOctUnit(ns);
            restirGb.woOct[pix] = EncodeOctUnit(wo);
            restirGb.dpduOct[pix] = EncodeOctUnit(frame.x);
            restirGb.albedoR[pix] = mat.albedo.x;
            restirGb.albedoG[pix] = mat.albedo.y;
            restirGb.albedoB[pix] = mat.albedo.z;
            restirGb.specR[pix] = mat.specular.x;
            restirGb.specG[pix] = mat.specular.y;
            restirGb.specB[pix] = mat.specular.z;
            restirGb.roughU[pix] = mat.roughness;
            restirGb.roughV[pix] = mat.roughnessV;
            restirGb.metallic[pix] = mat.metallic;
            restirGb.clearcoat[pix] = mat.clearcoat;
            restirGb.matId[pix] = matId;
            restirGb.valid[pix] = 1u;
        }
    }
    if (!handleByRestir && !isSmoothDelta && (hasArea || hasEnv || hasPunctual)) {
        Vec2f uLightPos = SobolSample2D(sampleIdx, basePair, seed);
        float uLightPick = SobolSample1D(sampleIdx, basePair * 2u + 4u, seed);
        float pCat = LightCategoryProb(scene);
        float pEnv = hasEnv ? pCat : 0.0f;
        float pArea = hasArea ? pCat : 0.0f;
        float pPunct = hasPunctual ? pCat : 0.0f;

        bool neeValid = false;
        bool neeIsDelta = false;
        Vec3f neeWi(0.0f);
        Vec3f neeRad(0.0f);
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
                        if (ls.emissiveTexId >= 0 &&
                            static_cast<uint32_t>(ls.emissiveTexId) < scene.textureCount) {
                            float4 emTex =
                                tex2D<float4>(scene.textures[ls.emissiveTexId], ls.uv.x, ls.uv.y);
                            rad *= Vec3f(emTex.x, emTex.y, emTex.z);
                        }
                        if (Luminance(rad) > 0.0f) {
                            neeValid = true;
                            neeWi = seg / segLen;
                            neeRad = rad;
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
                neePdf =
                    (pPunct / static_cast<float>(scene.punctualLightCount)) * fmaxf(ps.pdf, 1e-8f);
                neeTMax = ps.tMax;
                shadowOrig = ps.shadowOrig;
            }
        }

        if (neeValid) {
            Vec3f wiLocal = frame.ToLocal(neeWi);
            float bsdfPdf = 0.0f;
            Vec3f f(0.0f);
            if constexpr (kCategoryMode == 0) {
                f = EvalMatteBSDF(mat, woLocal, wiLocal, &bsdfPdf);
            } else if constexpr (kCategoryMode == 1) {
                f = EvalGlossyBSDF(mat, woLocal, wiLocal, &bsdfPdf);
            } else {
                f = EvalGlassMirrorBSDF(mat, woLocal, wiLocal, &bsdfPdf, etaIOver, etaTOver);
            }
            float cosSurf = fabsf(Dot(ns, neeWi));
            if ((neeIsDelta || bsdfPdf > 1e-6f) && cosSurf > 0.0f && Luminance(f) > 0.0f) {
                float misWeight = neeIsDelta ? 1.0f : PowerHeuristic(1, neePdf, 1, bsdfPdf);
                Vec3f ld = beta * f * neeRad * (cosSurf * misWeight / neePdf);
                if (depth > 0u) ld = ClampRadiance(ld, indirectClamp);
                if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                    uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                    PushShadowRay(shadowQ, Ray(shadowOrig, neeWi, neeTMax), ld, shadowPix, rayTime,
                                  heroLambda);
                    if constexpr (kCategoryMode < 2) {
                        if (guidingTrain.cellIdx != nullptr) {
                            uint32_t gCell =
                                HashGuidingCell(p, scene.worldBoundsMin, scene.worldBoundsInvDiag);
                            PushGuidingTrain(guidingTrain, gCell, neeWi, Luminance(ld));
                        }
                    }
                }
            }
        }
        if constexpr (kCategoryMode < 2) {
            if (enableSmsCaustics && scene.specularTriCount > 0u) {
                Ray smsRay;
                Vec3f smsRad(0.0f);
                if (TrySmsCausticShadowRay(scene, p, ng, ns, mat, wo, sampleIdx, seed, &smsRay,
                                           &smsRad)) {
                    Vec3f ld = beta * smsRad;
                    if (depth > 0u) ld = ClampRadiance(ld, indirectClamp);
                    if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                        uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                        PushShadowRay(shadowQ, smsRay, ld, shadowPix, rayTime, heroLambda);
                    }
                }
            }
        }
    }

    // 2. Indirect Bounce Sample
    if (static_cast<int>(depth) + 1 >= maxDepth) {
        return;
    }

    Vec2f uBsdf = SobolSample2D(sampleIdx, basePair + 1u, seed);
    BSDFSample bs;
    Vec3f wiWorld(0.0f);
    if constexpr (kCategoryMode < 2) {
        if (guidingCells != nullptr) {
            uint32_t gCell = HashGuidingCell(p, scene.worldBoundsMin, scene.worldBoundsInvDiag);
            float uBranch =
                SobolSample1D(sampleIdx, basePair * 2u + 7u, HashCombine(seed, 0x7F4A7C15u));
            if (uBranch < 0.5f) {
                float uPick =
                    SobolSample1D(sampleIdx, basePair * 2u + 5u, HashCombine(seed, 0x94D049BBu));
                float guidePdf = 0.0f;
                wiWorld = SampleGuidingMixture(guidingCells, gCell, uBsdf, uPick, &guidePdf);
                Vec3f wiLoc = frame.ToLocal(wiWorld);
                if (wiLoc.z > 1e-4f || isTranslucent) {
                    float bsdfPdf = 0.0f;
                    Vec3f f = (kCategoryMode == 0) ? EvalMatteBSDF(mat, woLocal, wiLoc, &bsdfPdf)
                                                   : EvalGlossyBSDF(mat, woLocal, wiLoc, &bsdfPdf);
                    float combPdf = 0.5f * bsdfPdf + 0.5f * guidePdf;
                    if (combPdf > 1e-6f && Luminance(f) > 0.0f) {
                        bs.valid = true;
                        bs.f = f;
                        bs.wiLocal = wiLoc;
                        bs.pdf = combPdf;
                        bs.isDelta = false;
                        bs.isTransmission = false;
                    }
                }
            } else {
                float uChoice =
                    SobolSample1D(sampleIdx, basePair * 2u + 5u, HashCombine(seed, 0x27D4EB2Du));
                bs = (kCategoryMode == 0) ? SampleMatteBSDF(mat, woLocal, uBsdf, uChoice)
                                          : SampleGlossyBSDF(mat, woLocal, uBsdf, uChoice);
                if (bs.valid && bs.pdf > 1e-6f) {
                    wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
                    float guidePdf = EvalGuidingCellPdf(guidingCells[gCell], wiWorld);
                    bs.pdf = 0.5f * bs.pdf + 0.5f * guidePdf;
                }
            }
        } else {
            float uChoice =
                (kCategoryMode == 1 || isTranslucent)
                    ? SobolSample1D(sampleIdx, basePair * 2u + 5u, HashCombine(seed, 0x27D4EB2Du))
                    : 0.5f;
            bs = (kCategoryMode == 0) ? SampleMatteBSDF(mat, woLocal, uBsdf, uChoice)
                                      : SampleGlossyBSDF(mat, woLocal, uBsdf, uChoice);
            if (bs.valid) wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
        }
    } else {
        float uChoice =
            SobolSample1D(sampleIdx, basePair * 2u + 5u, HashCombine(seed, 0x27D4EB2Du));
        bs = SampleGlassMirrorBSDF(mat, woLocal, uBsdf, uChoice, etaIOver, etaTOver);
        if (bs.valid) wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
    }
    if (!bs.valid || bs.pdf <= 1e-6f) {
        return;
    }

    float cosTerm = bs.isDelta ? fabsf(bs.wiLocal.z) : fabsf(Dot(ns, wiWorld));
    Vec3f newBeta = beta * bs.f * (cosTerm / bs.pdf);
    if (!IsFinite(newBeta) || MaxComponent(newBeta) <= 0.0f) {
        return;
    }
    if constexpr (kCategoryMode < 2) {
        if (guidingTrain.cellIdx != nullptr) {
            uint32_t gCell = HashGuidingCell(p, scene.worldBoundsMin, scene.worldBoundsInvDiag);
            PushGuidingTrain(guidingTrain, gCell, wiWorld, MaxComponent(newBeta) * 0.25f);
        }
    }

    // Russian Roulette
    if (static_cast<int>(depth) >= rrStartDepth) {
        float qProb = fminf(0.95f, MaxComponent(newBeta));
        float uRR = SobolSample1D(sampleIdx, basePair * 2u + 6u, HashCombine(seed, 0x165667B1u));
        if (uRR >= qProb) {
            return;
        }
        newBeta = newBeta / fmaxf(qProb, 1e-4f);
    }

    Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
    uint32_t nextFlags =
        (bs.isDelta ? kPixelFlagSpecular : 0u) | (handleByRestir ? kPixelFlagRestirHandled : 0u);
    uint64_t outStack = bs.isTransmission ? nextTransmittedStack : mediumStack;
    float outSpread = nextConeSpread + (bs.isDelta ? 0.0f : (mat.roughness * 0.25f));
    PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), newBeta, ns, bs.pdf, pix, nextFlags,
                outStack, nextConeWidth, outSpread, rayTime, heroLambda);
}

__global__ __launch_bounds__(128, 4) void EvalMatteKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, RayQueue::View nextRays,
    ShadowRayQueue::View shadowQ, FilmBuffer::View film, const GuidingCell* guidingCells,
    GuidingTrainQueue::View guidingTrain, bool enableSmsCaustics) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    PrimaryGBuffer::View unusedGb{};
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        ShadeMaterialItem<0, false>(i, scene, q, depth, sampleIdx, maxDepth, rrStartDepth,
                                    indirectClamp, nextRays, shadowQ, film, unusedGb, guidingCells,
                                    guidingTrain, enableSmsCaustics);
    }
}

__global__ __launch_bounds__(128, 4) void EvalMatteRestirKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, RayQueue::View nextRays,
    ShadowRayQueue::View shadowQ, FilmBuffer::View film, PrimaryGBuffer::View restirGb,
    const GuidingCell* guidingCells, GuidingTrainQueue::View guidingTrain, bool enableSmsCaustics) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        ShadeMaterialItem<0, true>(i, scene, q, depth, sampleIdx, maxDepth, rrStartDepth,
                                   indirectClamp, nextRays, shadowQ, film, restirGb, guidingCells,
                                   guidingTrain, enableSmsCaustics);
    }
}

__global__ __launch_bounds__(128, 4) void EvalGlossyKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, RayQueue::View nextRays,
    ShadowRayQueue::View shadowQ, FilmBuffer::View film, const GuidingCell* guidingCells,
    GuidingTrainQueue::View guidingTrain, bool enableSmsCaustics) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    PrimaryGBuffer::View unusedGb{};
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        ShadeMaterialItem<1, false>(i, scene, q, depth, sampleIdx, maxDepth, rrStartDepth,
                                    indirectClamp, nextRays, shadowQ, film, unusedGb, guidingCells,
                                    guidingTrain, enableSmsCaustics);
    }
}

__global__ __launch_bounds__(128, 4) void EvalGlossyRestirKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, RayQueue::View nextRays,
    ShadowRayQueue::View shadowQ, FilmBuffer::View film, PrimaryGBuffer::View restirGb,
    const GuidingCell* guidingCells, GuidingTrainQueue::View guidingTrain, bool enableSmsCaustics) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        ShadeMaterialItem<1, true>(i, scene, q, depth, sampleIdx, maxDepth, rrStartDepth,
                                   indirectClamp, nextRays, shadowQ, film, restirGb, guidingCells,
                                   guidingTrain, enableSmsCaustics);
    }
}

__global__ __launch_bounds__(128, 4) void EvalGlassMirrorKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, RayQueue::View nextRays,
    ShadowRayQueue::View shadowQ, FilmBuffer::View film) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    PrimaryGBuffer::View unusedGb{};
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        ShadeMaterialItem<2, false>(i, scene, q, depth, sampleIdx, maxDepth, rrStartDepth,
                                    indirectClamp, nextRays, shadowQ, film, unusedGb);
    }
}

__global__ __launch_bounds__(128, 3) void EvalSpecialMaterialsKernel(
    DeviceSceneView scene, MaterialEvalQueue::View q, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, RayQueue::View nextRays,
    ShadowRayQueue::View shadowQ, FilmBuffer::View film) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t pix = q.pixelIdx[i];
        Point3f p(q.px[i], q.py[i], q.pz[i]);
        float errDist = q.errDist[i];
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        Normal3f ng = DecodeOctUnit(q.ngOct[i]);
        Normal3f ns = DecodeOctUnit(q.nsOct[i]);
        uint32_t matIdFlags = q.matIdFlags[i];
        uint32_t matId = matIdFlags & kMatIdMask;
        Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
        Vec2f uv(q.uvX[i], q.uvY[i]);
        GpuMaterial mat = scene.materials[matId];
        uint64_t mediumStack = (q.mediumStack != nullptr) ? q.mediumStack[i] : kEmptyMediumStack;
        float coneWidth = (q.coneWidth != nullptr) ? q.coneWidth[i] : 0.0f;
        float coneSpread = (q.coneSpread != nullptr) ? q.coneSpread[i] : 0.0f;
        float footprint = (q.coneFootprint != nullptr) ? q.coneFootprint[i] : 0.0f;
        float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
        float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;

        if (mat.albedoTexId >= 0 && static_cast<uint32_t>(mat.albedoTexId) < scene.textureCount) {
            float lod =
                (scene.textureDims != nullptr && footprint > 0.0f)
                    ? Clamp(log2f(fmaxf(1e-6f, footprint * scene.textureDims[mat.albedoTexId])),
                            0.0f, 10.0f)
                    : 0.0f;
            float4 t = tex2DLod<float4>(scene.textures[mat.albedoTexId], uv.x, uv.y, lod);
            mat.albedo *= Vec3f(t.x, t.y, t.z);
        }
        if (heroLambda > 0.0f) {
            ApplySpectralMaterialParams(&mat, heroLambda, fabsf(Dot(ns, wo)));
        }

        if (depth == 0u) {
            Vec3f alb = ClampVec(mat.albedo, 0.0f, 1.0f);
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

        if (Dot(ng, wo) < 0.0f) ng = -ng;
        if (Dot(ns, wo) < 0.0f) ns = -ns;

        auto mType = static_cast<MaterialType>(mat.type);
        bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
        Frame frame = (mType == MaterialType::kHair && hasTangent)
                          ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i]))
                          : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);

        uint32_t baseDim = 1u + depth * 3u;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);

        // NEE for Hair & Layered (Subsurface handles Fresnel entry then exits via NEE)
        bool hasArea = (scene.lightCount > 0u);
        bool hasEnv = scene.envMap.valid;
        bool hasPunctual = (scene.punctualLightCount > 0u);
        if (mType != MaterialType::kSubsurface && (hasArea || hasEnv || hasPunctual)) {
            Vec2f uLightPos = SobolSample2D(sampleIdx, baseDim, seed);
            float uLightPick = SobolSample1D(sampleIdx, baseDim * 2u + 2u, seed);
            float pCat = LightCategoryProb(scene);
            float pEnv = hasEnv ? pCat : 0.0f;
            float pArea = hasArea ? pCat : 0.0f;
            float pPunct = hasPunctual ? pCat : 0.0f;

            bool neeValid = false;
            bool neeIsDelta = false;
            Vec3f neeWi(0.0f);
            Vec3f neeRad(0.0f);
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
                    shadowOrig = OffsetRayOriginDist(p, errDist, ng, neeWi);
                }
            } else if (hasArea && uLightPick < (pEnv + pArea)) {
                float uArea = Clamp((uLightPick - pEnv) / fmaxf(pArea, 1e-6f), 0.0f, 0.999999f);
                Point3f bvhOrig = OffsetRayOriginDist(p, errDist, ng, ns);
                LightSampleResult ls =
                    SampleLightBVH(scene.lightNodes, scene.lights, scene.lightNodeCount, bvhOrig,
                                   ns, mType != MaterialType::kHair, uArea, uLightPos);
                float lightPdf = ls.areaPdf * pArea;
                if (ls.valid && lightPdf > 1e-6f) {
                    Vec3f toLight = ls.lightPoint - bvhOrig;
                    float dist = Length(toLight);
                    if (dist > 1e-4f) {
                        shadowOrig = OffsetRayOriginDist(p, errDist, ng, toLight / dist);
                        Vec3f seg = ls.lightPoint - shadowOrig;
                        float segLen = Length(seg);
                        if (segLen > 1e-4f) {
                            neeValid = true;
                            neeWi = seg / segLen;
                            neeRad = ls.radiance;
                            neePdf = lightPdf;
                            neeTMax = segLen * 0.999f;
                        }
                    }
                }
            } else if (hasPunctual) {
                float uPunct =
                    Clamp((uLightPick - pEnv - pArea) / fmaxf(pPunct, 1e-6f), 0.0f, 0.999999f);
                uint32_t pIdx =
                    static_cast<uint32_t>(uPunct * static_cast<float>(scene.punctualLightCount));
                if (pIdx >= scene.punctualLightCount) pIdx = scene.punctualLightCount - 1u;
                PunctualSampleResult ps =
                    SamplePunctualLightDist(scene.punctualLights[pIdx], p, errDist, ng, uLightPos,
                                            scene.textures, scene.textureCount);
                if (ps.valid) {
                    neeValid = true;
                    neeIsDelta = true;
                    neeWi = ps.wi;
                    neeRad = ps.radiance;
                    neePdf = (pPunct / static_cast<float>(scene.punctualLightCount)) *
                             fmaxf(ps.pdf, 1e-8f);
                    neeTMax = ps.tMax;
                    shadowOrig = ps.shadowOrig;
                }
            }

            if (neeValid) {
                Vec3f wiLocal = frame.ToLocal(neeWi);
                float bsdfPdf = 0.0f;
                Vec3f f =
                    (mType == MaterialType::kHair)
                        ? EvalHairBSDF(mat, woLocal, wiLocal, &bsdfPdf)
                        : EvalLayeredBSDF(mat, scene.materials, woLocal, wiLocal, seed, &bsdfPdf);
                float cosSurf = fabsf(Dot(ns, neeWi));
                if ((neeIsDelta || bsdfPdf > 1e-6f) && cosSurf > 0.0f && Luminance(f) > 0.0f) {
                    float misW = neeIsDelta ? 1.0f : PowerHeuristic(1, neePdf, 1, bsdfPdf);
                    Vec3f ld = beta * f * neeRad * (cosSurf * misW / neePdf);
                    if (depth > 0u) ld = ClampRadiance(ld, indirectClamp);
                    if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                        uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                        PushShadowRay(shadowQ, Ray(shadowOrig, neeWi, neeTMax), ld, shadowPix,
                                      rayTime, heroLambda);
                    }
                }
            }
        }

        if (static_cast<int>(depth) + 1 >= maxDepth) continue;

        Vec2f uBsdf = SobolSample2D(sampleIdx, baseDim + 1u, seed);
        float uChoice = SobolSample1D(sampleIdx, baseDim * 2u + 3u, HashCombine(seed, 0x27D4EB2Du));

        if (mType == MaterialType::kSubsurface) {
            float F = FresnelDielectric(fabsf(woLocal.z), 1.0f, mat.eta);
            if (uChoice < F) {
                Vec3f wiLocal(-woLocal.x, -woLocal.y, woLocal.z);
                Vec3f wiWorld = Normalize(frame.ToWorld(wiLocal));
                Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
                PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), beta, ns, 1.0f, pix,
                            kPixelFlagSpecular, mediumStack, coneWidth, coneSpread, rayTime,
                            heroLambda);
            } else {
                Vec3f wiLocal;
                if (Refract(woLocal, Normal3f(0.0f, 0.0f, 1.0f), 1.0f / mat.eta, &wiLocal)) {
                    Vec3f wiWorld = Normalize(frame.ToWorld(wiLocal));
                    Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
                    uint64_t nextStack = PushMediumPriority(
                        mediumStack, static_cast<uint16_t>(matId), scene.materials);
                    PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), beta, ns, 1.0f, pix,
                                kPixelFlagSubsurface, nextStack, coneWidth, coneSpread, rayTime,
                                heroLambda);
                }
            }
            continue;
        }

        BSDFSample bs =
            (mType == MaterialType::kHair)
                ? SampleHairBSDF(mat, woLocal, uBsdf, uChoice)
                : SampleLayeredBSDF(mat, scene.materials, woLocal, uBsdf, uChoice, seed);
        if (!bs.valid || bs.pdf <= 1e-6f) continue;

        Vec3f wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
        float cosTerm = bs.isDelta ? fabsf(bs.wiLocal.z) : fabsf(Dot(ns, wiWorld));
        Vec3f newBeta = beta * bs.f * (cosTerm / bs.pdf);
        if (!IsFinite(newBeta) || MaxComponent(newBeta) <= 0.0f) continue;

        if (static_cast<int>(depth) >= rrStartDepth) {
            float qProb = fminf(0.95f, MaxComponent(newBeta));
            float uRR = SobolSample1D(sampleIdx, baseDim * 2u + 4u, HashCombine(seed, 0x165667B1u));
            if (uRR >= qProb) continue;
            newBeta = newBeta / fmaxf(qProb, 1e-4f);
        }

        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
        PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), newBeta, ns, bs.pdf, pix,
                    bs.isDelta ? kPixelFlagSpecular : 0u, mediumStack, coneWidth,
                    coneSpread + mat.roughness * 0.25f, rayTime, heroLambda);
    }
}

__global__ __launch_bounds__(128, 4) void StepSubsurfaceKernel(
    DeviceSceneView scene, SubsurfaceWalkQueue::View sq, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, RayQueue::View nextRays,
    ShadowRayQueue::View shadowQ) {
    uint32_t rawCount = *sq.count;
    uint32_t count = (rawCount < sq.capacity) ? rawCount : sq.capacity;
    if (count == 0u || static_cast<int>(depth) + 1 >= maxDepth) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t pix = sq.pixelIdx[i];
        Point3f p(sq.px[i], sq.py[i], sq.pz[i]);
        float hitT = sq.hitDist[i];
        float errDist = sq.errDist[i];
        Vec3f wo = DecodeOctUnit(sq.woOct[i]);
        Normal3f ng = DecodeOctUnit(sq.ngOct[i]);
        Normal3f ns = DecodeOctUnit(sq.nsOct[i]);
        Vec3f beta(sq.betaR[i], sq.betaG[i], sq.betaB[i]);
        uint64_t mediumStack = sq.mediumStack[i];
        float rayTime = (sq.rayTime != nullptr) ? sq.rayTime[i] : 0.0f;
        float heroLambda = (sq.heroLambda != nullptr) ? sq.heroLambda[i] : 0.0f;
        uint16_t sssMatId = TopMediumMatId(mediumStack);
        if (sssMatId == kAirMediumMatId) sssMatId = static_cast<uint16_t>(sq.matId[i]);
        const GpuMaterial& mat = scene.materials[sssMatId];

        Vec3f mfp = Max(mat.sssMeanFreePath, Vec3f(1e-4f));
        Vec3f sigmaT = Vec3f(1.0f) / mfp;
        // Chiang et al. (2016) multi-scatter albedo -> single-scatter albedo inversion
        auto invertAlbedo = [](float a) -> float {
            float c = Clamp(a, 0.0f, 1.0f);
            return Clamp(1.0f - expf(-5.09406f * c + 2.61188f * c * c - 4.31805f * c * c * c), 0.0f,
                         0.999f);
        };
        Vec3f alphaSss(invertAlbedo(mat.albedo.x), invertAlbedo(mat.albedo.y),
                       invertAlbedo(mat.albedo.z));
        Vec3f sigmaS = alphaSss * sigmaT;

        uint32_t seed = HashCombine(pix, depth * 0x9E3779B9u + 0x517CC1B7u);
        uint32_t sssPair = (depth * 4u) & 28u;
        uint32_t sssBase = sssPair * 2u;
        float uChan = SobolSample1D(sampleIdx, sssBase + 0u, seed);
        float uDist = SobolSample1D(sampleIdx, sssBase + 1u, seed);
        float uExitF = SobolSample1D(sampleIdx, sssBase + 3u, HashCombine(seed, 0x27D4EB2Du));
        Vec2f uNeeDir = SobolSample2D(sampleIdx, sssPair + 2u, HashCombine(seed, 0xA24BAED4u));
        Vec2f uBounceDir = SobolSample2D(sampleIdx, sssPair + 3u, HashCombine(seed, 0x7F4A7C15u));

        float sigChan =
            (uChan < 0.333333f) ? sigmaT.x : ((uChan < 0.666667f) ? sigmaT.y : sigmaT.z);
        float ts = -logf(fmaxf(1e-6f, 1.0f - uDist)) / fmaxf(1e-5f, sigChan);

        if (ts < hitT) {
            Point3f pWalk = p + wo * (hitT - ts);
            Vec3f tr(expf(-sigmaT.x * ts), expf(-sigmaT.y * ts), expf(-sigmaT.z * ts));
            float avgPdf = (sigmaT.x * tr.x + sigmaT.y * tr.y + sigmaT.z * tr.z) * (1.0f / 3.0f);
            Vec3f newBeta = beta * (sigmaS * tr / fmaxf(1e-8f, avgPdf));
            if (!IsFinite(newBeta) || MaxComponent(newBeta) <= 0.0f) continue;

            if (static_cast<int>(depth) >= rrStartDepth) {
                float qProb = fminf(0.95f, MaxComponent(newBeta));
                float uRR = SobolSample1D(sampleIdx, sssBase + 2u, HashCombine(seed, 0x165667B1u));
                if (uRR >= qProb) continue;
                newBeta = newBeta / fmaxf(qProb, 1e-4f);
            }

            Vec3f wiWorld = SampleHenyeyGreenstein(-wo, mat.sssAnisotropy, uBounceDir, nullptr);
            PushNextRay(nextRays, Ray(pWalk, wiWorld, kInfinity), newBeta, ns, 1.0f, pix,
                        kPixelFlagSubsurface, mediumStack, sq.coneWidth[i], sq.coneSpread[i],
                        rayTime, heroLambda);
        } else {
            Vec3f tr(expf(-sigmaT.x * hitT), expf(-sigmaT.y * hitT), expf(-sigmaT.z * hitT));
            float avgTr = (tr.x + tr.y + tr.z) * (1.0f / 3.0f);
            Vec3f exitBeta = beta * (tr / fmaxf(1e-8f, avgTr));
            if (!IsFinite(exitBeta) || MaxComponent(exitBeta) <= 0.0f) continue;

            Normal3f nOut = (Dot(ng, wo) < 0.0f) ? -ng : ng;
            Normal3f nsOut = (Dot(ns, nOut) < 0.0f) ? -ns : ns;
            float cosO = fabsf(Dot(nsOut, wo));
            float F = FresnelDielectric(cosO, mat.eta, 1.0f);

            if (uExitF < F) {
                Vec3f wiWorld = Normalize(Reflect(wo, nsOut));
                Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
                PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), exitBeta, nsOut, 1.0f, pix,
                            kPixelFlagSubsurface, mediumStack, sq.coneWidth[i], sq.coneSpread[i],
                            rayTime, heroLambda);
            } else {
                uint64_t outStack = RemoveMediumMatId(mediumStack, sssMatId);
                // Outside normal points away from interior (-nOut)
                Normal3f nSurf = -nsOut;
                Normal3f ngSurf = -nOut;
                Frame frame = Frame::FromZ(nSurf);

                // Direct lighting at exit point
                bool hasArea = (scene.lightCount > 0u);
                bool hasEnv = scene.envMap.valid;
                bool hasPunctual = (scene.punctualLightCount > 0u);
                if (hasArea || hasEnv || hasPunctual) {
                    float pCat = LightCategoryProb(scene);
                    float pEnv = hasEnv ? pCat : 0.0f;
                    float pArea = hasArea ? pCat : 0.0f;
                    float pPunct = hasPunctual ? pCat : 0.0f;
                    float uPick =
                        SobolSample1D(sampleIdx, sssBase + 2u, HashCombine(seed, 0x9E3779B9u));

                    bool neeValid = false;
                    bool neeIsDelta = false;
                    Vec3f neeWi(0.0f);
                    Vec3f neeRad(0.0f);
                    float neePdf = 0.0f;
                    float neeTMax = kInfinity;
                    Point3f shadowOrig(0.0f);
                    if (hasEnv && uPick < pEnv) {
                        EnvMapSample es = SampleEnvMap(scene.envMap, uNeeDir);
                        if (es.valid && es.pdf * pEnv > 1e-6f) {
                            neeValid = true;
                            neeWi = es.wi;
                            neeRad = es.radiance;
                            neePdf = es.pdf * pEnv;
                            shadowOrig = OffsetRayOriginDist(p, errDist, ngSurf, neeWi);
                        }
                    } else if (hasArea && uPick < (pEnv + pArea)) {
                        float uArea = Clamp((uPick - pEnv) / fmaxf(pArea, 1e-6f), 0.0f, 0.999999f);
                        Point3f bvhOrig = OffsetRayOriginDist(p, errDist, ngSurf, nSurf);
                        LightSampleResult ls =
                            SampleLightBVH(scene.lightNodes, scene.lights, scene.lightNodeCount,
                                           bvhOrig, nSurf, true, uArea, uNeeDir);
                        if (ls.valid && ls.areaPdf * pArea > 1e-6f) {
                            Vec3f toL = ls.lightPoint - bvhOrig;
                            float d = Length(toL);
                            if (d > 1e-4f) {
                                shadowOrig = OffsetRayOriginDist(p, errDist, ngSurf, toL / d);
                                Vec3f seg = ls.lightPoint - shadowOrig;
                                float segLen = Length(seg);
                                if (segLen > 1e-4f) {
                                    neeValid = true;
                                    neeWi = seg / segLen;
                                    neeRad = ls.radiance;
                                    neePdf = ls.areaPdf * pArea;
                                    neeTMax = segLen * 0.999f;
                                }
                            }
                        }
                    } else if (hasPunctual) {
                        float uPunct =
                            Clamp((uPick - pEnv - pArea) / fmaxf(pPunct, 1e-6f), 0.0f, 0.999999f);
                        uint32_t pIdx = static_cast<uint32_t>(
                            uPunct * static_cast<float>(scene.punctualLightCount));
                        if (pIdx >= scene.punctualLightCount) pIdx = scene.punctualLightCount - 1u;
                        PunctualSampleResult ps =
                            SamplePunctualLightDist(scene.punctualLights[pIdx], p, errDist, ngSurf,
                                                    uNeeDir, scene.textures, scene.textureCount);
                        if (ps.valid) {
                            neeValid = true;
                            neeIsDelta = true;
                            neeWi = ps.wi;
                            neeRad = ps.radiance;
                            neePdf = (pPunct / static_cast<float>(scene.punctualLightCount)) *
                                     fmaxf(ps.pdf, 1e-8f);
                            neeTMax = ps.tMax;
                            shadowOrig = ps.shadowOrig;
                        }
                    }
                    if (neeValid) {
                        float cosSurf = fmaxf(0.0f, Dot(nSurf, neeWi));
                        if (cosSurf > 0.0f) {
                            float misW = neeIsDelta ? 1.0f
                                                    : PowerHeuristic(1, neePdf, 1,
                                                                     CosineHemispherePdf(cosSurf));
                            Vec3f ld = exitBeta * neeRad * (kInvPi * cosSurf * misW / neePdf);
                            if (depth > 0u) ld = ClampRadiance(ld, indirectClamp);
                            if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                                uint32_t shadowPix =
                                    (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                                PushShadowRay(shadowQ, Ray(shadowOrig, neeWi, neeTMax), ld,
                                              shadowPix, rayTime, heroLambda);
                            }
                        }
                    }
                }

                Vec3f wiLocal = SampleCosineHemisphere(uBounceDir);
                Vec3f wiWorld = Normalize(frame.ToWorld(wiLocal));
                Point3f nextOrig = OffsetRayOriginDist(p, errDist, ngSurf, wiWorld);
                PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), exitBeta, nSurf,
                            CosineHemispherePdf(wiLocal.z), pix, 0u, outStack, sq.coneWidth[i],
                            sq.coneSpread[i] + 0.15f, rayTime, heroLambda);
            }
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
                HashCombine(shadowQ.pixelIdx[i], HashCombine(sampleIdx, i * 0x9E3779B9u + 7u));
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
            if (restirOccluded != nullptr) {
                restirOccluded[shadowQ.pixelIdx[i]] = occ ? 1u : 0u;
            } else if (!occ) {
                uint32_t rawPix = shadowQ.pixelIdx[i];
                uint32_t pix = UnpackRayPixel(rawPix);
                bool isDirect = (rawPix & kShadowFlagDirect) != 0u;
                Vec3f ld(shadowQ.ldR[i], shadowQ.ldG[i], shadowQ.ldB[i]);
                if (scene.mediumCount > 0u) {
                    ld *= EvaluateMediaTransmittance(scene.media, scene.mediumCount,
                                                     scene.volumeTextures, scene.volumeMajorants,
                                                     ray, alphaHash);
                }
                if (Luminance(ld) > 0.0f) {
                    float heroLambda =
                        (shadowQ.heroLambda != nullptr) ? shadowQ.heroLambda[i] : 0.0f;
                    if (heroLambda > 0.0f) {
                        ld = SpectralSampleToLinearRGB(EvalRgbSpectrum(ld, heroLambda), heroLambda);
                    }
                    AddFilmRadiance(film, pix, ld, isDirect);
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
                                                  float hitT, uint32_t seed, Vec3f* betaIO,
                                                  bool* scatteredOut, float* scatterTOut,
                                                  float* scatterGOut, Vec3f* emissionOut) {
    Vec3f origBeta = *betaIO;
    bool scattered = false;
    bool absorbed = false;
    float bestT = hitT;
    uint32_t bestMed = 0xFFFFFFFFu;
    float bestG = 0.0f;
    Vec3f bestWeight(1.0f);
    Vec3f bestEmit(0.0f);

    // Pass 1: find earliest scatter/absorption event across all overlapping media independently
    for (uint32_t m = 0u; m < scene.mediumCount; ++m) {
        const GpuMedium med = scene.media[m];
        float t0 = 0.0f;
        float t1 = 0.0f;
        if (!IntersectMediumAABB(ray.o, ray.d, bestT, med, &t0, &t1)) {
            continue;
        }
        uint32_t rng = HashCombine(seed, m * 0x9E3779B9u + 1u) ^ 0x6C8E9CF5u;
        if (static_cast<MediumType>(med.type) == MediumType::kHomogeneous) {
            if (MaxComponent(med.sigmaS) <= 1e-6f) continue;
            Vec3f sigmaT = med.sigmaA + med.sigmaS;
            uint32_t chan = static_cast<uint32_t>(MediumRand01(rng) * 3.0f);
            if (chan > 2u) chan = 2u;
            float st = fmaxf(1e-6f, sigmaT[chan]);
            float dist = -logf(fmaxf(1e-7f, 1.0f - MediumRand01(rng))) / st;
            float tSample = t0 + dist;
            if (tSample < t1 && tSample < bestT) {
                Vec3f tr(expf(-sigmaT.x * dist), expf(-sigmaT.y * dist), expf(-sigmaT.z * dist));
                Vec3f dens = sigmaT * tr;
                float pdf = fmaxf(1e-7f, (dens.x + dens.y + dens.z) * (1.0f / 3.0f));
                bestT = tSample;
                bestMed = m;
                scattered = true;
                absorbed = false;
                bestG = med.g;
                bestWeight = (tr * med.sigmaS) * (1.0f / pdf);
                bestEmit = Vec3f(0.0f);
                if (Luminance(med.emission) > 0.0f) {
                    bestEmit = med.emission * ((Vec3f(1.0f) - tr) / Max(Vec3f(1e-6f), sigmaT));
                }
            }
        } else {
            float t = t0;
            uint32_t steps = 0u;
            Vec3f candEmit(0.0f);
            Vec3f candWeight(1.0f);
            while (t < t1 - 1e-5f && steps < 256u) {
                ++steps;
                float muCell = 0.0f;
                float tCellEnd = t1;
                LookupMacroCellDDA(ray.o, ray.d, t, t1, med, scene.volumeMajorants, &muCell,
                                   &tCellEnd);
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
                        Vec3f bb = BlackbodyRGB(tNorm * med.blackbodyTempScale);
                        candEmit += candWeight * bb * (med.blackbodyIntensity * tNorm / muCell);
                    }
                }
                Vec3f sigmaA = med.sigmaA * rho;
                Vec3f sigmaS = med.sigmaS * rho;
                float avgS = (sigmaS.x + sigmaS.y + sigmaS.z) * (1.0f / 3.0f);
                float avgA = (sigmaA.x + sigmaA.y + sigmaA.z) * (1.0f / 3.0f);
                float pS = Clamp(avgS / muCell, 0.0f, 0.999f);
                float pA = Clamp(avgA / muCell, 0.0f, 0.999f - pS);
                float uEvent = MediumRand01(rng);
                if (uEvent < pS) {
                    if (avgS > 1e-7f) {
                        candWeight *= sigmaS * (1.0f / avgS);
                    }
                    bestT = t;
                    bestMed = m;
                    scattered = true;
                    absorbed = false;
                    bestG = med.g;
                    bestWeight = candWeight;
                    bestEmit = candEmit;
                    break;
                } else if (uEvent < pS + pA) {
                    bestT = t;
                    bestMed = m;
                    scattered = false;
                    absorbed = true;
                    bestWeight = Vec3f(0.0f);
                    bestEmit = candEmit;
                    break;
                } else {
                    Vec3f sigmaN = Max(Vec3f(0.0f), Vec3f(muCell) - sigmaA - sigmaS);
                    float avgN = (sigmaN.x + sigmaN.y + sigmaN.z) * (1.0f / 3.0f);
                    if (avgN > 1e-7f) {
                        candWeight *= sigmaN * (1.0f / avgN);
                    }
                }
            }
            if (!scattered && !absorbed && Luminance(candEmit) > 0.0f) {
                bestEmit += candEmit;
            }
        }
    }

    // Pass 2: combine transmittance/emission of all other media along [0, bestT]
    Vec3f otherTr(1.0f);
    Vec3f otherEmit(0.0f);
    for (uint32_t m = 0u; m < scene.mediumCount; ++m) {
        if (m == bestMed) continue;
        const GpuMedium med = scene.media[m];
        float t0 = 0.0f;
        float t1 = 0.0f;
        if (!IntersectMediumAABB(ray.o, ray.d, bestT, med, &t0, &t1)) {
            continue;
        }
        if (static_cast<MediumType>(med.type) == MediumType::kHomogeneous) {
            Vec3f sigmaT = med.sigmaA + med.sigmaS;
            float segLen = t1 - t0;
            Vec3f trM(expf(-sigmaT.x * segLen), expf(-sigmaT.y * segLen), expf(-sigmaT.z * segLen));
            if (Luminance(med.emission) > 0.0f) {
                otherEmit += med.emission * ((Vec3f(1.0f) - trM) / Max(Vec3f(1e-6f), sigmaT));
            }
            otherTr *= trM;
        } else {
            uint32_t trSeed = HashCombine(seed, m * 0x517CC1B7u + 3u);
            otherTr *=
                EvaluateMediaTransmittance(&med, 1u, scene.volumeTextures, scene.volumeMajorants,
                                           Ray(ray.o, ray.d, bestT), trSeed);
        }
        if (MaxComponent(otherTr) < 1e-6f) break;
    }

    if (absorbed) {
        *betaIO = Vec3f(0.0f);
        *scatteredOut = false;
        *scatterTOut = bestT;
        *scatterGOut = 0.0f;
        *emissionOut = origBeta * (otherEmit + bestEmit * otherTr);
        return;
    }

    if (!scattered && bestMed == 0xFFFFFFFFu) {
        *betaIO = origBeta * otherTr;
    } else {
        *betaIO = origBeta * otherTr * bestWeight;
    }
    *scatteredOut = scattered;
    *scatterTOut = bestT;
    *scatterGOut = bestG;
    *emissionOut = origBeta * (otherEmit + bestEmit * otherTr);
}

__device__ __noinline__ void EvalVolumeNEE(const DeviceSceneView& scene, const Point3f& p,
                                           const Vec3f& wo, float g, const Vec3f& beta,
                                           uint32_t depth, uint32_t sampleIdx, uint32_t pix,
                                           uint32_t seed, float indirectClamp, float rayTime,
                                           float heroLambda, ShadowRayQueue::View shadowQ) {
    bool hasArea = (scene.lightCount > 0u && scene.lightNodes != nullptr);
    bool hasEnv = scene.envMap.valid;
    bool hasPunctual = (scene.punctualLightCount > 0u && scene.punctualLights != nullptr);
    if (!hasArea && !hasEnv && !hasPunctual) return;

    uint32_t baseDim = 6u + depth * 6u;
    Vec2f uLightPos = SobolSample2D(sampleIdx, baseDim, seed);
    float uLightPick = SobolSample1D(sampleIdx, baseDim * 2u + 2u, seed);
    float pCat = LightCategoryProb(scene);
    float pEnv = hasEnv ? pCat : 0.0f;
    float pArea = hasArea ? pCat : 0.0f;
    float pPunct = hasPunctual ? pCat : 0.0f;

    bool neeValid = false;
    bool neeIsDelta = false;
    Vec3f neeWi(0.0f);
    Vec3f neeRad(0.0f);
    float neePdf = 0.0f;
    float neeTMax = kInfinity;

    if (hasEnv && uLightPick < pEnv) {
        EnvMapSample es = SampleEnvMap(scene.envMap, uLightPos);
        float lightPdf = es.pdf * pEnv;
        if (es.valid && lightPdf > 1e-6f) {
            neeValid = true;
            neeWi = es.wi;
            neeRad = es.radiance;
            neePdf = lightPdf;
            neeTMax = kInfinity;
        }
    } else if (hasArea && uLightPick < (pEnv + pArea)) {
        float uArea = Clamp((uLightPick - pEnv) / fmaxf(pArea, 1e-6f), 0.0f, 0.999999f);
        LightSampleResult ls =
            SampleLightBVH(scene.lightNodes, scene.lights, scene.lightNodeCount, p,
                           Normal3f(0.0f, 1.0f, 0.0f), false, uArea, uLightPos);
        float lightPdf = ls.areaPdf * pArea;
        if (ls.valid && lightPdf > 1e-6f) {
            Vec3f seg = ls.lightPoint - p;
            float segLen = Length(seg);
            if (segLen > 1e-4f) {
                Vec3f rad = ls.radiance;
                if (ls.emissiveTexId >= 0 &&
                    static_cast<uint32_t>(ls.emissiveTexId) < scene.textureCount) {
                    float4 emTex =
                        tex2D<float4>(scene.textures[ls.emissiveTexId], ls.uv.x, ls.uv.y);
                    rad *= Vec3f(emTex.x, emTex.y, emTex.z);
                }
                if (Luminance(rad) > 0.0f) {
                    neeValid = true;
                    neeWi = seg / segLen;
                    neeRad = rad;
                    neePdf = lightPdf;
                    neeTMax = segLen * 0.999f;
                }
            }
        }
    } else if (hasPunctual) {
        float uPunct = Clamp((uLightPick - pEnv - pArea) / fmaxf(pPunct, 1e-6f), 0.0f, 0.999999f);
        uint32_t pIdx =
            static_cast<uint32_t>(uPunct * static_cast<float>(scene.punctualLightCount));
        if (pIdx >= scene.punctualLightCount) pIdx = scene.punctualLightCount - 1u;
        PunctualSampleResult ps =
            SamplePunctualLightDist(scene.punctualLights[pIdx], p, 0.0f, Normal3f(0.0f, 1.0f, 0.0f),
                                    uLightPos, scene.textures, scene.textureCount);
        if (ps.valid) {
            neeValid = true;
            neeIsDelta = true;
            neeWi = ps.wi;
            neeRad = ps.radiance;
            neePdf = (pPunct / static_cast<float>(scene.punctualLightCount)) * fmaxf(ps.pdf, 1e-8f);
            neeTMax = ps.tMax;
        }
    }

    if (neeValid) {
        float phase = EvalHenyeyGreenstein(Dot(wo, neeWi), g);
        if (phase > 0.0f) {
            float misWeight = neeIsDelta ? 1.0f : PowerHeuristic(1, neePdf, 1, phase);
            Vec3f ld = beta * neeRad * (phase * misWeight / neePdf);
            if (depth > 0u) ld = ClampRadiance(ld, indirectClamp);
            if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                PushShadowRay(shadowQ, Ray(p, neeWi, neeTMax), ld, shadowPix, rayTime, heroLambda);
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
                 SubsurfaceWalkQueue::View sssWalkQ, RayQueue::View nextRays,
                 ShadowRayQueue::View shadowQ, FilmBuffer::View film) {
    uint32_t rawCount = *mediumQ.count;
    uint32_t count = (rawCount < mediumQ.capacity) ? rawCount : mediumQ.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        Ray ray(Point3f(mediumQ.ox[i], mediumQ.oy[i], mediumQ.oz[i]),
                Vec3f(mediumQ.dx[i], mediumQ.dy[i], mediumQ.dz[i]), kInfinity);
        Vec3f beta(mediumQ.betaR[i], mediumQ.betaG[i], mediumQ.betaB[i]);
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
        float hitT = mediumQ.hitT[i];
        uint32_t seed =
            HashCombine(pix, HashCombine(sampleIdx * 0x9E3779B9u + depth, i * 0x85EBCA6Bu + 17u));

        bool scattered = false;
        float scatterT = hitT;
        float scatterG = 0.0f;
        Vec3f volEmission(0.0f);
        TrackRayThroughMedia(scene, ray, hitT, seed, &beta, &scattered, &scatterT, &scatterG,
                             &volEmission);

        if (Luminance(volEmission) > 0.0f) {
            Vec3f em = (depth > 0u) ? ClampRadiance(volEmission, indirectClamp) : volEmission;
            if (heroLambda > 0.0f) {
                em = SpectralSampleToLinearRGB(EvalRgbSpectrum(em, heroLambda), heroLambda);
            }
            AddFilmRadiance(film, pix, em, depth == 0u);
        }

        if (scattered) {
            if (MaxComponent(beta) <= 1e-6f || !IsFinite(beta)) continue;
            Point3f pScatter = ray.o + scatterT * ray.d;
            Vec3f wo = -ray.d;
            EvalVolumeNEE(scene, pScatter, wo, scatterG, beta, depth, sampleIdx, pix, seed,
                          indirectClamp, rayTime, heroLambda, shadowQ);

            if (static_cast<int>(depth) + 1 < maxDepth) {
                uint32_t baseDim = 6u + depth * 6u;
                Vec2f uPhase =
                    SobolSample2D(sampleIdx, baseDim + 1u, HashCombine(seed, 0x94D049BBu));
                float phasePdf = 0.0f;
                Vec3f wi = SampleHenyeyGreenstein(wo, scatterG, uPhase, &phasePdf);
                if (phasePdf > 1e-6f && IsFinite(wi)) {
                    Vec3f newBeta = beta;
                    if (static_cast<int>(depth) + 1 >= rrStartDepth) {
                        float qRR = Clamp(MaxComponent(newBeta), 0.05f, 0.95f);
                        float uRR =
                            SobolSample1D(sampleIdx, baseDim + 2u, HashCombine(seed, 0xBF58476Du));
                        if (uRR > qRR) continue;
                        newBeta *= (1.0f / qRR);
                    }
                    float nextConeWidth = coneWidth + scatterT * coneSpread;
                    PushNextRay(nextRays, Ray(pScatter, wi, kInfinity), newBeta,
                                Normal3f(0.0f, 1.0f, 0.0f), phasePdf, pix, kPixelFlagMediumScatter,
                                mediumStack, nextConeWidth, coneSpread, rayTime, heroLambda);
                }
            }
            continue;
        }

        if (MaxComponent(beta) <= 1e-6f || !IsFinite(beta)) continue;
        uint32_t triIdx = mediumQ.triIdx[i];
        if (triIdx == 0xFFFFFFFFu) {
            PushMissItem(missQ, ray.d, beta, prevPdf, rayFlags, pix, heroLambda);
        } else {
            Vec3f pErr(mediumQ.errX[i], mediumQ.errY[i], mediumQ.errZ[i]);
            ProcessClosestHitSurface<kTwoLevel>(
                scene, ray, prevNOct, prevPdf, rayFlags, beta, pix, depth, triIdx,
                mediumQ.instIdx[i], hitT, mediumQ.b1[i], mediumQ.b2[i], pErr, mediumStack,
                coneWidth, coneSpread, lightQ, matteQ, glossyQ, glassMirrorQ, specialMatQ, sssWalkQ,
                film, rayTime, heroLambda);
        }
    }
}

__global__ __launch_bounds__(128, 4) void SampleMediumFlatKernel(
    DeviceSceneView scene, MediumRayQueue::View mediumQ, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, MissQueue::View missQ,
    HitAreaLightQueue::View lightQ, MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    SubsurfaceWalkQueue::View sssWalkQ, RayQueue::View nextRays, ShadowRayQueue::View shadowQ,
    FilmBuffer::View film) {
    SampleMediumImpl<false>(scene, mediumQ, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp,
                            missQ, lightQ, matteQ, glossyQ, glassMirrorQ, specialMatQ, sssWalkQ,
                            nextRays, shadowQ, film);
}

__global__ __launch_bounds__(128, 4) void SampleMediumTLASKernel(
    DeviceSceneView scene, MediumRayQueue::View mediumQ, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, MissQueue::View missQ,
    HitAreaLightQueue::View lightQ, MaterialEvalQueue::View matteQ, MaterialEvalQueue::View glossyQ,
    MaterialEvalQueue::View glassMirrorQ, MaterialEvalQueue::View specialMatQ,
    SubsurfaceWalkQueue::View sssWalkQ, RayQueue::View nextRays, ShadowRayQueue::View shadowQ,
    FilmBuffer::View film) {
    SampleMediumImpl<true>(scene, mediumQ, depth, sampleIdx, maxDepth, rrStartDepth, indirectClamp,
                           missQ, lightQ, matteQ, glossyQ, glassMirrorQ, specialMatQ, sssWalkQ,
                           nextRays, shadowQ, film);
}

// ---------------------------------------------------------------------------
// Unbiased Wavefront ReSTIR DI & GPU Adaptive Sampling Kernels
// ---------------------------------------------------------------------------
PBRT_D uint32_t RestirNextState(uint32_t& state) {
    state = state * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

PBRT_D float RestirRand(uint32_t& state) {
    return static_cast<float>(RestirNextState(state) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

__global__ __launch_bounds__(128, 4) void ReSTIRInitialCandidatesKernel(
    DeviceSceneView scene, PrimaryGBuffer::View gb, uint32_t pixelCount, uint32_t sampleIdx,
    uint32_t candidateCount, DiReservoirBuffer::View outRes, ShadowRayQueue::View shadowQ) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= pixelCount) return;

    if (gb.valid[pix] == 0u) {
        outRes.lightTypeAndIdx[pix] = 0u;
        outRes.packedUV[pix] = 0u;
        outRes.weightSum[pix] = 0.0f;
        outRes.targetPdf[pix] = 0.0f;
        outRes.M[pix] = 0u;
        return;
    }

    Point3f p(gb.px[pix], gb.py[pix], gb.pz[pix]);
    float errDist = gb.errDist[pix];
    Normal3f ng = DecodeOctUnit(gb.ngOct[pix]);
    Normal3f ns = DecodeOctUnit(gb.nsOct[pix]);

    bool hasArea = (scene.lightCount > 0u);
    bool hasEnv = scene.envMap.valid;
    bool hasPunctual = (scene.punctualLightCount > 0u);
    float pCat = LightCategoryProbRestir(scene);
    float pEnv = hasEnv ? pCat : 0.0f;
    float pArea = hasArea ? pCat : 0.0f;
    float pPunct = hasPunctual ? pCat : 0.0f;

    uint32_t rng = HashCombine(pix, HashCombine(sampleIdx, 0xA3C59AC3u));
    uint32_t cands = (candidateCount > 0u) ? candidateCount : 1u;

    uint32_t chosenLight = 0u;
    uint32_t chosenUV = 0u;
    float chosenTarget = 0.0f;
    float wSum = 0.0f;

    Vec3f tmpWi(0.0f);
    Vec3f tmpContrib(0.0f);
    float tmpTMax = 0.0f;
    Point3f tmpOrig(0.0f);

    for (uint32_t c = 0u; c < cands; ++c) {
        float uPick = RestirRand(rng);
        Vec2f u2(RestirRand(rng), RestirRand(rng));
        uint32_t candLight = 0u;
        uint32_t candUV = 0u;
        float srcPdf = 0.0f;

        if (hasEnv && uPick < pEnv) {
            EnvMapSample es = SampleEnvMapDir(scene.envMap, u2);
            if (es.valid && es.pdf > 1e-8f) {
                candLight = PackRestirLight(kRestirLightEnv, 0u);
                candUV = EncodeOctUnit(es.wi);
                srcPdf = es.pdf * pEnv;
            }
        } else if (hasArea && uPick < (pEnv + pArea)) {
            float uArea = Clamp((uPick - pEnv) / fmaxf(pArea, 1e-6f), 0.0f, 0.999999f);
            Point3f bvhOrig = OffsetRayOriginDist(p, errDist, ng, ns);
            LightSampleResult ls = SampleLightBVH(
                scene.lightNodes, scene.lights, scene.lightNodeCount, bvhOrig, ns, true, uArea, u2);
            if (ls.valid && ls.pmf > 1e-10f) {
                float area = fmaxf(scene.lights[ls.lightIdx].area, 1e-10f);
                Vec2f bary = SampleUniformTriangle(u2);
                candLight = PackRestirLight(kRestirLightArea, ls.lightIdx);
                candUV = PackUV16(bary.x, bary.y);
                srcPdf = (pArea * ls.pmf) / area;
            }
        } else if (hasPunctual) {
            float uPunct = Clamp((uPick - pEnv - pArea) / fmaxf(pPunct, 1e-6f), 0.0f, 0.999999f);
            uint32_t pIdx =
                static_cast<uint32_t>(uPunct * static_cast<float>(scene.punctualLightCount));
            if (pIdx >= scene.punctualLightCount) {
                pIdx = scene.punctualLightCount - 1u;
            }
            candLight = PackRestirLight(kRestirLightPunctual, pIdx);
            candUV = PackUV16(u2.x, u2.y);
            srcPdf = pPunct / static_cast<float>(scene.punctualLightCount);
        }

        if (candLight != 0u && srcPdf > 1e-12f) {
            float pHat = EvalReSTIRLightSample(scene, gb, pix, candLight, candUV, &tmpWi,
                                               &tmpContrib, &tmpTMax, &tmpOrig);
            float w = pHat / srcPdf;
            if (w > 0.0f && isfinite(w)) {
                wSum += w;
                if (RestirRand(rng) * wSum < w) {
                    chosenLight = candLight;
                    chosenUV = candUV;
                    chosenTarget = pHat;
                }
            }
        }
    }

    float W = (chosenTarget > 0.0f) ? (wSum / (static_cast<float>(cands) * chosenTarget)) : 0.0f;
    outRes.lightTypeAndIdx[pix] = chosenLight;
    outRes.packedUV[pix] = chosenUV;
    outRes.weightSum[pix] = W;
    outRes.targetPdf[pix] = chosenTarget;
    outRes.M[pix] = 1u;

    if (W > 0.0f) {
        float pHat = EvalReSTIRLightSample(scene, gb, pix, chosenLight, chosenUV, &tmpWi,
                                           &tmpContrib, &tmpTMax, &tmpOrig);
        if (pHat > 0.0f) {
            PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), pix);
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
    if (pix >= pixelCount || gb.valid[pix] == 0u) return;
    if (res.weightSum[pix] > 0.0f && occluded[pix] != 0u) {
        res.weightSum[pix] = 0.0f;
        res.lightTypeAndIdx[pix] = 0u;
        res.targetPdf[pix] = 0.0f;
    }
}

__global__ __launch_bounds__(128, 4) void ReSTIRTemporalPrepKernel(
    DeviceSceneView scene, GpuCamera curCam, GpuCamera prevCam, uint32_t width, uint32_t height,
    PrimaryGBuffer::View gb, PrimaryGBuffer::View prevGb, DiReservoirBuffer::View curRes,
    DiReservoirBuffer::View prevRes, uint32_t* neighborPix, uint8_t* visMaskOut,
    ShadowRayQueue::View shadowQ) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t pixelCount = width * height;
    if (pix >= pixelCount) return;

    if (gb.valid[pix] == 0u) {
        neighborPix[pix] = 0xFFFFFFFFu;
        visMaskOut[pix] = 0u;
        return;
    }

    Point3f p(gb.px[pix], gb.py[pix], gb.pz[pix]);
    Normal3f curNg = DecodeOctUnit(gb.ngOct[pix]);

    int32_t px = 0;
    int32_t py = 0;
    bool prevValid = ProjectWorldToPixel(prevCam, p, width, height, &px, &py);
    uint32_t prevPix = 0u;
    if (prevValid) {
        prevPix = static_cast<uint32_t>(py) * width + static_cast<uint32_t>(px);
        if (prevGb.valid[prevPix] == 0u || gb.matId[pix] != prevGb.matId[prevPix]) {
            prevValid = false;
        } else {
            Normal3f prevNg = DecodeOctUnit(prevGb.ngOct[prevPix]);
            Point3f prevP(prevGb.px[prevPix], prevGb.py[prevPix], prevGb.pz[prevPix]);
            float distTol = 0.05f * fmaxf(1.0f, Length(p - curCam.pos));
            if (Dot(curNg, prevNg) <= 0.9f || Length(p - prevP) >= distTol) {
                prevValid = false;
            }
        }
    }

    if (!prevValid) {
        neighborPix[pix] = 0xFFFFFFFFu;
        visMaskOut[pix] = 0u;
        return;
    }

    neighborPix[pix] = prevPix;
    uint8_t mask = 0u;
    Vec3f tmpWi(0.0f);
    Vec3f tmpContrib(0.0f);
    float tmpTMax = 0.0f;
    Point3f tmpOrig(0.0f);

    uint32_t curLight = curRes.lightTypeAndIdx[pix];
    if (curRes.weightSum[pix] > 0.0f && curLight != 0u) {
        float pHatPrevC =
            EvalReSTIRLightSample(scene, prevGb, prevPix, curLight, curRes.packedUV[pix], &tmpWi,
                                  &tmpContrib, &tmpTMax, &tmpOrig);
        if (pHatPrevC > 0.0f) {
            mask |= 1u;
            PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), pix * 2u + 0u);
        }
    }

    uint32_t prevLight = prevRes.lightTypeAndIdx[prevPix];
    if (prevRes.weightSum[prevPix] > 0.0f && prevLight != 0u) {
        float pHatCurrP =
            EvalReSTIRLightSample(scene, gb, pix, prevLight, prevRes.packedUV[prevPix], &tmpWi,
                                  &tmpContrib, &tmpTMax, &tmpOrig);
        if (pHatCurrP > 0.0f) {
            mask |= 2u;
            PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), pix * 2u + 1u);
        }
    }

    visMaskOut[pix] = mask;
}

__global__ __launch_bounds__(128, 4) void ReSTIRTemporalCombineKernel(
    DeviceSceneView scene, uint32_t pixelCount, uint32_t sampleIdx, PrimaryGBuffer::View gb,
    PrimaryGBuffer::View prevGb, DiReservoirBuffer::View curRes, DiReservoirBuffer::View prevRes,
    DiReservoirBuffer::View outRes, const uint32_t* neighborPix, const uint8_t* visMaskIn,
    const uint8_t* occluded, uint32_t* shadowCount, uint32_t* shadowCursor) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix == 0u) {
        *shadowCount = 0u;
        if (shadowCursor != nullptr) *shadowCursor = 0u;
    }
    if (pix >= pixelCount) return;

    if (gb.valid[pix] == 0u) {
        outRes.lightTypeAndIdx[pix] = 0u;
        outRes.packedUV[pix] = 0u;
        outRes.weightSum[pix] = 0.0f;
        outRes.targetPdf[pix] = 0.0f;
        outRes.M[pix] = 0u;
        return;
    }

    uint32_t curLight = curRes.lightTypeAndIdx[pix];
    uint32_t curUV = curRes.packedUV[pix];
    float curW = curRes.weightSum[pix];
    float curTarget = curRes.targetPdf[pix];
    uint32_t mC = curRes.M[pix];

    uint32_t prevPix = neighborPix[pix];
    if (prevPix == 0xFFFFFFFFu) {
        outRes.lightTypeAndIdx[pix] = curLight;
        outRes.packedUV[pix] = curUV;
        outRes.weightSum[pix] = curW;
        outRes.targetPdf[pix] = curTarget;
        outRes.M[pix] = mC;
        return;
    }

    uint8_t mask = visMaskIn[pix];
    uint32_t mP =
        (prevRes.M[prevPix] < kRestirMaxTemporalM) ? prevRes.M[prevPix] : kRestirMaxTemporalM;
    uint32_t prevLight = prevRes.lightTypeAndIdx[prevPix];
    uint32_t prevUV = prevRes.packedUV[prevPix];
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
    uint32_t rng = HashCombine(pix, HashCombine(sampleIdx, 0x5BF03635u));
    uint32_t chosen = (wSum > 0.0f && RestirRand(rng) * wSum < wP) ? 1u : 0u;

    uint32_t winLight = chosen ? prevLight : curLight;
    uint32_t winUV = chosen ? prevUV : curUV;
    float winTarget = chosen ? pHatCurrVisP : curTarget;

    if (wSum <= 0.0f || winTarget <= 0.0f || winLight == 0u) {
        outRes.lightTypeAndIdx[pix] = 0u;
        outRes.packedUV[pix] = 0u;
        outRes.weightSum[pix] = 0.0f;
        outRes.targetPdf[pix] = 0.0f;
        outRes.M[pix] = mC + mP;
        return;
    }

    outRes.lightTypeAndIdx[pix] = winLight;
    outRes.packedUV[pix] = winUV;
    outRes.weightSum[pix] = wSum / winTarget;
    outRes.targetPdf[pix] = winTarget;
    outRes.M[pix] = mC + mP;
}

__global__ __launch_bounds__(128, 4) void ReSTIRSpatialPrepKernel(
    DeviceSceneView scene, GpuCamera curCam, uint32_t width, uint32_t height, uint32_t sampleIdx,
    uint32_t spatialK, PrimaryGBuffer::View gb, DiReservoirBuffer::View inRes,
    uint32_t* neighborPix, uint8_t* metaOut, ShadowRayQueue::View shadowQ) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t pixelCount = width * height;
    if (pix >= pixelCount) return;

    if (gb.valid[pix] == 0u) {
        metaOut[pix] = 0u;
        return;
    }

    uint32_t cx = pix % width;
    uint32_t cy = pix / width;
    Point3f cP(gb.px[pix], gb.py[pix], gb.pz[pix]);
    Normal3f cNg = DecodeOctUnit(gb.ngOct[pix]);
    uint32_t cMat = gb.matId[pix];
    float cDist = Length(cP - curCam.pos);

    uint32_t K = (spatialK < kRestirMaxSpatialK) ? spatialK : kRestirMaxSpatialK;
    uint32_t rng = HashCombine(pix, HashCombine(sampleIdx, 0x94D049BBu));
    float maxDim = static_cast<float>((width > height) ? width : height);
    float radius = fminf(24.0f, fmaxf(4.0f, 0.08f * maxDim));

    uint32_t curLight = inRes.lightTypeAndIdx[pix];
    uint32_t curUV = inRes.packedUV[pix];
    float curW = inRes.weightSum[pix];
    bool hasCenterSample = (curW > 0.0f && curLight != 0u);

    Vec3f tmpWi(0.0f);
    Vec3f tmpContrib(0.0f);
    float tmpTMax = 0.0f;
    Point3f tmpOrig(0.0f);

    uint32_t kAcc = 0u;
    uint32_t visMask = 0u;
    for (uint32_t k = 1u; k <= K; ++k) {
        float rad = radius * sqrtf(RestirRand(rng));
        float ang = 2.0f * kPi * RestirRand(rng);
        int32_t nx = static_cast<int32_t>(cx) + static_cast<int32_t>(rintf(rad * cosf(ang)));
        int32_t ny = static_cast<int32_t>(cy) + static_cast<int32_t>(rintf(rad * sinf(ang)));
        if (nx < 0) nx = 0;
        if (ny < 0) ny = 0;
        if (nx >= static_cast<int32_t>(width)) nx = static_cast<int32_t>(width) - 1;
        if (ny >= static_cast<int32_t>(height)) ny = static_cast<int32_t>(height) - 1;
        uint32_t nPix = static_cast<uint32_t>(ny) * width + static_cast<uint32_t>(nx);

        bool accept = (nPix != pix) && (gb.valid[nPix] != 0u) && (gb.matId[nPix] == cMat);
        if (accept) {
            Normal3f nNg = DecodeOctUnit(gb.ngOct[nPix]);
            Point3f nP(gb.px[nPix], gb.py[nPix], gb.pz[nPix]);
            float nDist = Length(nP - curCam.pos);
            if (Dot(cNg, nNg) <= 0.9f || fabsf(cDist - nDist) >= 0.1f * fmaxf(cDist, 0.1f)) {
                accept = false;
            }
        }

        uint32_t slot = pix * kRestirVisStride + k;
        neighborPix[slot] = accept ? nPix : 0xFFFFFFFFu;
        if (!accept) continue;

        ++kAcc;
        if (hasCenterSample) {
            float pHatN = EvalReSTIRLightSample(scene, gb, nPix, curLight, curUV, &tmpWi,
                                                &tmpContrib, &tmpTMax, &tmpOrig);
            if (pHatN > 0.0f) {
                visMask |= (1u << k);
                PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), slot);
            }
        }
    }

    metaOut[pix] = static_cast<uint8_t>((kAcc & 0x3u) | ((visMask & 0xEu) << 1u));
}

__global__ __launch_bounds__(128, 4) void ReSTIRSpatialCombineKernel(
    DeviceSceneView scene, uint32_t pixelCount, uint32_t sampleIdx, uint32_t spatialK,
    PrimaryGBuffer::View gb, DiReservoirBuffer::View inRes, DiReservoirBuffer::View outRes,
    const uint32_t* neighborPix, uint8_t* metaInOut, const uint8_t* occluded,
    ShadowRayQueue::View shadowQ, uint32_t* shadowCount, uint32_t* shadowCursor) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix == 0u) {
        *shadowCount = 0u;
        if (shadowCursor != nullptr) *shadowCursor = 0u;
    }
    if (pix >= pixelCount) return;

    if (gb.valid[pix] == 0u) {
        outRes.lightTypeAndIdx[pix] = 0u;
        outRes.packedUV[pix] = 0u;
        outRes.weightSum[pix] = 0.0f;
        outRes.targetPdf[pix] = 0.0f;
        outRes.M[pix] = 0u;
        metaInOut[pix] = 0xFFu;
        return;
    }

    uint8_t meta = metaInOut[pix];
    uint32_t kAcc = meta & 0x3u;
    uint32_t visMask = (meta >> 1u) & 0xEu;

    uint32_t curLight = inRes.lightTypeAndIdx[pix];
    uint32_t curUV = inRes.packedUV[pix];
    float curW = inRes.weightSum[pix];
    float curTarget = inRes.targetPdf[pix];
    uint32_t mC = inRes.M[pix];

    if (kAcc == 0u) {
        outRes.lightTypeAndIdx[pix] = curLight;
        outRes.packedUV[pix] = curUV;
        outRes.weightSum[pix] = curW;
        outRes.targetPdf[pix] = curTarget;
        outRes.M[pix] = mC;
        metaInOut[pix] = (curW > 0.0f && curLight != 0u) ? 0u : 0xFFu;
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
    for (uint32_t k = 1u; k <= K; ++k) {
        uint32_t slot = pix * kRestirVisStride + k;
        uint32_t nPix = neighborPix[slot];
        if (nPix == 0xFFFFFFFFu) continue;
        uint32_t mN = inRes.M[nPix];
        mSum += mN;
        if (curW > 0.0f && curTarget > 0.0f) {
            float pHatVisN = 0.0f;
            if ((visMask & (1u << k)) != 0u && occluded[slot] == 0u) {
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
    uint32_t winUV = curUV;
    float winTarget = curTarget;
    uint32_t chosenK = 0u;

    uint32_t rng = HashCombine(pix, HashCombine(sampleIdx, 0xD1B54A35u));
    for (uint32_t k = 1u; k <= K; ++k) {
        uint32_t slot = pix * kRestirVisStride + k;
        uint32_t nPix = neighborPix[slot];
        if (nPix == 0xFFFFFFFFu) continue;
        uint32_t nLight = inRes.lightTypeAndIdx[nPix];
        float nW = inRes.weightSum[nPix];
        float nTarget = inRes.targetPdf[nPix];
        uint32_t mN = inRes.M[nPix];
        if (nW > 0.0f && nLight != 0u && nTarget > 0.0f && mN > 0u) {
            uint32_t nUV = inRes.packedUV[nPix];
            float pHatC = EvalReSTIRLightSample(scene, gb, pix, nLight, nUV, &tmpWi, &tmpContrib,
                                                &tmpTMax, &tmpOrig);
            if (pHatC > 0.0f) {
                float numN = static_cast<float>(mN) * nTarget;
                float denom = numN + fMcPerK * pHatC;
                float misK = (denom > 0.0f) ? (numN / (fKAcc * denom)) : 0.0f;
                float wK = misK * pHatC * nW;
                if (wK > 0.0f && isfinite(wK)) {
                    wSum += wK;
                    if (RestirRand(rng) * wSum < wK) {
                        winLight = nLight;
                        winUV = nUV;
                        winTarget = pHatC;
                        chosenK = k;
                    }
                }
            }
        }
    }

    if (wSum <= 0.0f || winTarget <= 0.0f || winLight == 0u) {
        outRes.lightTypeAndIdx[pix] = 0u;
        outRes.packedUV[pix] = 0u;
        outRes.weightSum[pix] = 0.0f;
        outRes.targetPdf[pix] = 0.0f;
        outRes.M[pix] = mSum;
        metaInOut[pix] = 0xFFu;
        return;
    }

    outRes.lightTypeAndIdx[pix] = winLight;
    outRes.packedUV[pix] = winUV;
    outRes.weightSum[pix] = wSum / winTarget;
    outRes.targetPdf[pix] = winTarget;
    outRes.M[pix] = mSum;

    if (chosenK != 0u) {
        EvalReSTIRLightSample(scene, gb, pix, winLight, winUV, &tmpWi, &tmpContrib, &tmpTMax,
                              &tmpOrig);
        PushShadowRay(shadowQ, Ray(tmpOrig, tmpWi, tmpTMax), Vec3f(0.0f), pix);
        metaInOut[pix] = 1u;
    } else {
        metaInOut[pix] = 0u;
    }
}

__global__ __launch_bounds__(128, 4) void ReSTIRSpatialResolveAndShadeKernel(
    DeviceSceneView scene, uint32_t pixelCount, PrimaryGBuffer::View gb,
    DiReservoirBuffer::View outRes, const uint8_t* chosenSlot, const uint8_t* occluded,
    FilmBuffer::View film, uint32_t* shadowCount, uint32_t* shadowCursor) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix == 0u) {
        *shadowCount = 0u;
        if (shadowCursor != nullptr) *shadowCursor = 0u;
    }
    if (pix >= pixelCount || gb.valid[pix] == 0u) return;

    uint8_t meta = chosenSlot[pix];
    if (meta == 0xFFu) return;

    if (meta == 1u && occluded[pix] != 0u) {
        outRes.weightSum[pix] = 0.0f;
        outRes.lightTypeAndIdx[pix] = 0u;
        outRes.targetPdf[pix] = 0.0f;
        return;
    }

    float W = outRes.weightSum[pix];
    if (W > 0.0f) {
        Vec3f wi(0.0f);
        Vec3f contrib(0.0f);
        float tMax = 0.0f;
        Point3f sOrig(0.0f);
        EvalReSTIRLightSample(scene, gb, pix, outRes.lightTypeAndIdx[pix], outRes.packedUV[pix],
                              &wi, &contrib, &tMax, &sOrig);
        AddFilmRadiance(film, pix, contrib * W, true);
    }
}

__global__ __launch_bounds__(256, 4) void UpdateAdaptiveVarianceKernel(FilmBuffer::View film,
                                                                       uint32_t minSpp,
                                                                       float threshold) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = film.activeWidth * film.activeHeight;
    if (pix >= total || film.pixelConverged[pix] != 0u) return;

    uint32_t n = film.pixelSamples[pix];
    if (n == 0u) return;

    float totalLum = Luminance(Vec3f(film.accumR[pix], film.accumG[pix], film.accumB[pix]));
    float sampleLum = fmaxf(0.0f, totalLum - film.prevLumSum[pix]);
    film.prevLumSum[pix] = totalLum;

    float mean = film.lumMean[pix];
    float delta = sampleLum - mean;
    mean += delta / static_cast<float>(n);
    float delta2 = sampleLum - mean;
    film.lumMean[pix] = mean;
    film.lumM2[pix] += delta * delta2;

    uint32_t effMin = (minSpp >= 2u) ? minSpp : 2u;
    if (n >= effMin) {
        float var = film.lumM2[pix] / static_cast<float>(n - 1u);
        float stdErr = sqrtf(fmaxf(0.0f, var) / static_cast<float>(n));
        if (stdErr <= threshold * fmaxf(mean, 0.05f)) {
            film.pixelConverged[pix] = 1u;
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 5: ReSTIR GI & Online vMF Path Guiding Kernels
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 4) void CaptureRestirGiPrimaryKernel(DeviceSceneView scene,
                                                                       MaterialEvalQueue::View q,
                                                                       GiReservoirBuffer::View gi) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t pix = q.pixelIdx[i];
        if (pix >= gi.capacity) continue;
        uint32_t matId = q.matIdFlags[i] & kMatIdMask;
        Vec3f alb = scene.materials[matId].albedo;
        gi.xvX[pix] = q.px[i];
        gi.xvY[pix] = q.py[i];
        gi.xvZ[pix] = q.pz[i];
        gi.nvOct[pix] = q.nsOct[i];
        gi.albR[pix] = Clamp(alb.x, 0.02f, 1.0f);
        gi.albG[pix] = Clamp(alb.y, 0.02f, 1.0f);
        gi.albB[pix] = Clamp(alb.z, 0.02f, 1.0f);
        gi.valid[pix] = 1u;
    }
}

__global__ __launch_bounds__(256, 4) void SnapshotFilmForGiKernel(FilmBuffer::View film,
                                                                  GiSnapshotBuffer::View snap,
                                                                  uint32_t pixelCount) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= pixelCount) return;
    snap.snapR[pix] = film.accumR[pix];
    snap.snapG[pix] = film.accumG[pix];
    snap.snapB[pix] = film.accumB[pix];
}

__global__ __launch_bounds__(128,
                             4) void CaptureRestirGiSecondaryKernel(MaterialEvalQueue::View q,
                                                                    GiReservoirBuffer::View gi) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint32_t pix = q.pixelIdx[i];
        if (pix >= gi.capacity || gi.valid[pix] != 1u) continue;
        gi.xsX[pix] = q.px[i];
        gi.xsY[pix] = q.py[i];
        gi.xsZ[pix] = q.pz[i];
        gi.nsOct[pix] = q.nsOct[i];
        gi.valid[pix] = 2u;
    }
}

__global__ __launch_bounds__(256, 4) void HarvestRestirGiSampleKernel(FilmBuffer::View film,
                                                                      GiSnapshotBuffer::View snap,
                                                                      GiReservoirBuffer::View gi,
                                                                      uint32_t pixelCount) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= pixelCount) return;
    if (gi.valid[pix] != 2u) {
        gi.valid[pix] = 0u;
        gi.W[pix] = 0.0f;
        gi.M[pix] = 0u;
        return;
    }
    Vec3f rawDiff(fmaxf(0.0f, film.accumR[pix] - snap.snapR[pix]),
                  fmaxf(0.0f, film.accumG[pix] - snap.snapG[pix]),
                  fmaxf(0.0f, film.accumB[pix] - snap.snapB[pix]));
    film.accumR[pix] = snap.snapR[pix];
    film.accumG[pix] = snap.snapG[pix];
    film.accumB[pix] = snap.snapB[pix];

    Vec3f alb(gi.albR[pix], gi.albG[pix], gi.albB[pix]);
    Vec3f Lo = ClampVec(Vec3f(rawDiff.x / fmaxf(0.02f, alb.x), rawDiff.y / fmaxf(0.02f, alb.y),
                              rawDiff.z / fmaxf(0.02f, alb.z)),
                        0.0f, 100.0f);
    Point3f xv(gi.xvX[pix], gi.xvY[pix], gi.xvZ[pix]);
    Point3f xs(gi.xsX[pix], gi.xsY[pix], gi.xsZ[pix]);
    Normal3f nv = DecodeOctUnit(gi.nvOct[pix]);
    Vec3f dir = xs - xv;
    float d2 = LengthSquared(dir);
    if (d2 < 1e-6f) {
        gi.valid[pix] = 0u;
        gi.W[pix] = 0.0f;
        gi.M[pix] = 0u;
        return;
    }
    Vec3f wi = dir / sqrtf(d2);
    float cosTheta = fmaxf(1e-4f, Dot(nv, wi));
    float genPdf = cosTheta * kInvPi;
    gi.loR[pix] = Lo.x;
    gi.loG[pix] = Lo.y;
    gi.loB[pix] = Lo.z;
    gi.sourcePdf[pix] = genPdf;
    gi.W[pix] = 1.0f / fmaxf(1e-4f, genPdf);
    gi.M[pix] = 1u;
}

__global__ __launch_bounds__(128, 4) void RestirGiTemporalReuseKernel(
    uint32_t pixelCount, uint32_t width, uint32_t height, uint32_t sampleIdx, GpuCamera prevCam,
    bool hasPrevFrame, GiReservoirBuffer::View curRes, GiReservoirBuffer::View prevRes,
    GiReservoirBuffer::View outRes) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= pixelCount) return;

    uint32_t rng = HashCombine(pix, sampleIdx * 0x85EBCA6Bu + 19u);
    auto copySlot = [&](GiReservoirBuffer::View src, uint32_t sIdx, GiReservoirBuffer::View dst,
                        uint32_t dIdx, float wOverride, uint32_t mOverride) {
        dst.xvX[dIdx] = src.xvX[sIdx];
        dst.xvY[dIdx] = src.xvY[sIdx];
        dst.xvZ[dIdx] = src.xvZ[sIdx];
        dst.nvOct[dIdx] = src.nvOct[sIdx];
        dst.albR[dIdx] = src.albR[sIdx];
        dst.albG[dIdx] = src.albG[sIdx];
        dst.albB[dIdx] = src.albB[sIdx];
        dst.xsX[dIdx] = src.xsX[sIdx];
        dst.xsY[dIdx] = src.xsY[sIdx];
        dst.xsZ[dIdx] = src.xsZ[sIdx];
        dst.nsOct[dIdx] = src.nsOct[sIdx];
        dst.loR[dIdx] = src.loR[sIdx];
        dst.loG[dIdx] = src.loG[sIdx];
        dst.loB[dIdx] = src.loB[sIdx];
        dst.sourcePdf[dIdx] = src.sourcePdf[sIdx];
        dst.W[dIdx] = wOverride;
        dst.M[dIdx] = mOverride;
        dst.valid[dIdx] = src.valid[sIdx];
    };

    if (curRes.valid[pix] < 2u) {
        outRes.valid[pix] = 0u;
        outRes.W[pix] = 0.0f;
        outRes.M[pix] = 0u;
        return;
    }

    Point3f xv(curRes.xvX[pix], curRes.xvY[pix], curRes.xvZ[pix]);
    Normal3f nv = DecodeOctUnit(curRes.nvOct[pix]);
    Vec3f alb(curRes.albR[pix], curRes.albG[pix], curRes.albB[pix]);
    Point3f xs(curRes.xsX[pix], curRes.xsY[pix], curRes.xsZ[pix]);
    Vec3f Lo(curRes.loR[pix], curRes.loG[pix], curRes.loB[pix]);

    float curTarget = EvalGiTargetPdf(nv, alb, xv, xs, Lo);
    float wSum = curTarget * curRes.W[pix];
    uint32_t mTotal = curRes.M[pix];
    bool pickPrev = false;
    uint32_t prevPixSel = pix;

    if (hasPrevFrame && static_cast<CameraType>(prevCam.type) == CameraType::kPerspective) {
        Vec3f rel = xv - prevCam.pos;
        float z = Dot(rel, prevCam.forward);
        if (z > 1e-4f) {
            float sx = Dot(rel, prevCam.right) / (z * prevCam.tanHalfFov);
            float sy = Dot(rel, prevCam.up) / (z * prevCam.tanHalfFov);
            float u = (sx - prevCam.screenMinX) / (prevCam.screenMaxX - prevCam.screenMinX);
            float v = (prevCam.screenMaxY - sy) / (prevCam.screenMaxY - prevCam.screenMinY);
            int px = static_cast<int>(floorf(u * static_cast<float>(width)));
            int py = static_cast<int>(floorf(v * static_cast<float>(height)));
            if (px >= 0 && px < static_cast<int>(width) && py >= 0 &&
                py < static_cast<int>(height)) {
                uint32_t qPix = static_cast<uint32_t>(py) * width + static_cast<uint32_t>(px);
                if (prevRes.valid[qPix] >= 2u) {
                    Point3f xvPrev(prevRes.xvX[qPix], prevRes.xvY[qPix], prevRes.xvZ[qPix]);
                    Normal3f nvPrev = DecodeOctUnit(prevRes.nvOct[qPix]);
                    if (Dot(nv, nvPrev) > 0.85f && LengthSquared(xv - xvPrev) < 0.25f) {
                        Point3f xsP(prevRes.xsX[qPix], prevRes.xsY[qPix], prevRes.xsZ[qPix]);
                        Normal3f nsP = DecodeOctUnit(prevRes.nsOct[qPix]);
                        Vec3f loP(prevRes.loR[qPix], prevRes.loG[qPix], prevRes.loB[qPix]);
                        float j = ComputeGiShiftJacobian(xv, xvPrev, xsP, nsP);
                        if (j > 0.0f) {
                            uint32_t mP =
                                (prevRes.M[qPix] < kRestirGiMaxM) ? prevRes.M[qPix] : kRestirGiMaxM;
                            float tP = EvalGiTargetPdf(nv, alb, xv, xsP, loP);
                            float wP = tP * j * prevRes.W[qPix] * static_cast<float>(mP);
                            if (wP > 0.0f && isfinite(wP)) {
                                wSum += wP;
                                mTotal += mP;
                                if (RestirRand(rng) * fmaxf(1e-8f, wSum) < wP) {
                                    pickPrev = true;
                                    prevPixSel = qPix;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (pickPrev) {
        Point3f xsP(prevRes.xsX[prevPixSel], prevRes.xsY[prevPixSel], prevRes.xsZ[prevPixSel]);
        Vec3f loP(prevRes.loR[prevPixSel], prevRes.loG[prevPixSel], prevRes.loB[prevPixSel]);
        float tSel = EvalGiTargetPdf(nv, alb, xv, xsP, loP);
        float outW = (tSel > 1e-6f) ? (wSum / (static_cast<float>(mTotal) * tSel)) : 0.0f;
        copySlot(prevRes, prevPixSel, outRes, pix, outW, mTotal);
        outRes.xvX[pix] = xv.x;
        outRes.xvY[pix] = xv.y;
        outRes.xvZ[pix] = xv.z;
        outRes.nvOct[pix] = curRes.nvOct[pix];
        outRes.albR[pix] = alb.x;
        outRes.albG[pix] = alb.y;
        outRes.albB[pix] = alb.z;
    } else {
        float outW = (curTarget > 1e-6f) ? (wSum / (static_cast<float>(mTotal) * curTarget)) : 0.0f;
        copySlot(curRes, pix, outRes, pix, outW, mTotal);
    }
}

__global__ __launch_bounds__(128, 4) void RestirGiSpatialPrepKernel(
    uint32_t pixelCount, uint32_t width, uint32_t height, uint32_t sampleIdx,
    GiReservoirBuffer::View inRes, GiReservoirBuffer::View outRes, ShadowRayQueue::View shadowQ,
    uint32_t* shadowCount, uint32_t* shadowCursor) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix == 0u) {
        *shadowCount = 0u;
        if (shadowCursor != nullptr) *shadowCursor = 0u;
    }
    if (pix >= pixelCount) return;

    if (inRes.valid[pix] < 2u) {
        outRes.valid[pix] = 0u;
        outRes.W[pix] = 0.0f;
        outRes.M[pix] = 0u;
        return;
    }

    uint32_t rng = HashCombine(pix, sampleIdx * 0x9E3779B9u + 73u);
    Point3f xv(inRes.xvX[pix], inRes.xvY[pix], inRes.xvZ[pix]);
    Normal3f nv = DecodeOctUnit(inRes.nvOct[pix]);
    Vec3f alb(inRes.albR[pix], inRes.albG[pix], inRes.albB[pix]);
    Point3f xsBest(inRes.xsX[pix], inRes.xsY[pix], inRes.xsZ[pix]);
    Normal3f nsBest = DecodeOctUnit(inRes.nsOct[pix]);
    Vec3f loBest(inRes.loR[pix], inRes.loG[pix], inRes.loB[pix]);

    float curTarget = EvalGiTargetPdf(nv, alb, xv, xsBest, loBest);
    float wSum = curTarget * inRes.W[pix] * static_cast<float>(inRes.M[pix]);
    uint32_t mTotal = inRes.M[pix];
    float chosenTarget = curTarget;

    int cx = static_cast<int>(pix % width);
    int cy = static_cast<int>(pix / width);
    for (int s = 0; s < 3; ++s) {
        int ox = static_cast<int>(roundf((RestirRand(rng) * 2.0f - 1.0f) * 16.0f));
        int oy = static_cast<int>(roundf((RestirRand(rng) * 2.0f - 1.0f) * 16.0f));
        int nx = cx + ox;
        int ny = cy + oy;
        if (nx < 0 || nx >= static_cast<int>(width) || ny < 0 || ny >= static_cast<int>(height)) {
            continue;
        }
        uint32_t qPix = static_cast<uint32_t>(ny) * width + static_cast<uint32_t>(nx);
        if (qPix == pix || inRes.valid[qPix] < 2u) continue;
        Point3f xvQ(inRes.xvX[qPix], inRes.xvY[qPix], inRes.xvZ[qPix]);
        Normal3f nvQ = DecodeOctUnit(inRes.nvOct[qPix]);
        if (Dot(nv, nvQ) < 0.85f || LengthSquared(xv - xvQ) > 0.5f) continue;

        Point3f xsQ(inRes.xsX[qPix], inRes.xsY[qPix], inRes.xsZ[qPix]);
        Normal3f nsQ = DecodeOctUnit(inRes.nsOct[qPix]);
        Vec3f loQ(inRes.loR[qPix], inRes.loG[qPix], inRes.loB[qPix]);
        float j = ComputeGiShiftJacobian(xv, xvQ, xsQ, nsQ);
        if (j <= 0.0f) continue;
        float tQ = EvalGiTargetPdf(nv, alb, xv, xsQ, loQ);
        float wQ = tQ * j * inRes.W[qPix] * static_cast<float>(inRes.M[qPix]);
        if (wQ > 0.0f && isfinite(wQ)) {
            wSum += wQ;
            mTotal += inRes.M[qPix];
            if (RestirRand(rng) * fmaxf(1e-8f, wSum) < wQ) {
                xsBest = xsQ;
                nsBest = nsQ;
                loBest = loQ;
                chosenTarget = tQ;
            }
        }
    }

    float outW =
        (chosenTarget > 1e-6f) ? (wSum / (static_cast<float>(mTotal) * chosenTarget)) : 0.0f;
    outRes.xvX[pix] = xv.x;
    outRes.xvY[pix] = xv.y;
    outRes.xvZ[pix] = xv.z;
    outRes.nvOct[pix] = inRes.nvOct[pix];
    outRes.albR[pix] = alb.x;
    outRes.albG[pix] = alb.y;
    outRes.albB[pix] = alb.z;
    outRes.xsX[pix] = xsBest.x;
    outRes.xsY[pix] = xsBest.y;
    outRes.xsZ[pix] = xsBest.z;
    outRes.nsOct[pix] = EncodeOctUnit(nsBest);
    outRes.loR[pix] = loBest.x;
    outRes.loG[pix] = loBest.y;
    outRes.loB[pix] = loBest.z;
    outRes.W[pix] = outW;
    outRes.M[pix] = (mTotal < kRestirGiMaxM) ? mTotal : kRestirGiMaxM;
    outRes.valid[pix] = 2u;

    Vec3f seg = xsBest - xv;
    float d = Length(seg);
    if (d > 1e-4f && outW > 0.0f) {
        Vec3f dir = seg / d;
        Point3f orig = OffsetRayOrigin(xv, Vec3f(1e-4f), nv, dir);
        PushShadowRay(shadowQ, Ray(orig, dir, d * 0.998f), Vec3f(0.0f), pix);
    }
}

__global__ __launch_bounds__(256, 4) void RestirGiApplyKernel(uint32_t pixelCount,
                                                              GiReservoirBuffer::View res,
                                                              const uint8_t* occluded,
                                                              FilmBuffer::View film) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= pixelCount || res.valid[pix] < 2u || res.W[pix] <= 0.0f) return;
    if (occluded != nullptr && occluded[pix] != 0u) return;

    Point3f xv(res.xvX[pix], res.xvY[pix], res.xvZ[pix]);
    Point3f xs(res.xsX[pix], res.xsY[pix], res.xsZ[pix]);
    Normal3f nv = DecodeOctUnit(res.nvOct[pix]);
    Vec3f dir = xs - xv;
    float d2 = LengthSquared(dir);
    if (d2 < 1e-6f) return;
    Vec3f wi = dir / sqrtf(d2);
    float cosTheta = fmaxf(0.0f, Dot(nv, wi));
    if (cosTheta <= 0.0f) return;

    Vec3f alb(res.albR[pix], res.albG[pix], res.albB[pix]);
    Vec3f lo(res.loR[pix], res.loG[pix], res.loB[pix]);
    Vec3f contrib = lo * alb * (kInvPi * cosTheta * res.W[pix]);
    AddFilmRadiance(film, pix, contrib, false);
}

__global__ __launch_bounds__(128, 4) void ApplyGuidingTrainKernel(GuidingCell* cells,
                                                                  GuidingTrainQueue::View q) {
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        RecordGuidingSampleAtomic(cells, q.cellIdx[i], Vec3f(q.wx[i], q.wy[i], q.wz[i]),
                                  q.weight[i]);
    }
}

__global__ __launch_bounds__(256, 4) void FinalizeGuidingGridKernel(GuidingCell* cells,
                                                                    uint32_t cellCount) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cellCount) return;
    FinalizeGuidingCellStats(&cells[i]);
}

PBRT_D void ResolvePixelAOV(FilmBuffer::View film, uint32_t pix, const GpuCamera& curCam,
                            const GpuCamera& prevCam, bool hasPrevCam) {
    uint32_t spp = (film.pixelSamples != nullptr) ? film.pixelSamples[pix] : film.sampleCount;
    float invSpp = (spp > 0u) ? (1.0f / static_cast<float>(spp)) : 0.0f;
    uint32_t hits = (film.hitSamples != nullptr) ? film.hitSamples[pix] : spp;
    float invHits = (hits > 0u) ? (1.0f / static_cast<float>(hits)) : 0.0f;
    uint32_t base = pix * 3u;

    float totR = fmaxf(0.0f, film.accumR[pix] * invSpp);
    float totG = fmaxf(0.0f, film.accumG[pix] * invSpp);
    float totB = fmaxf(0.0f, film.accumB[pix] * invSpp);
    film.linearColor[base + 0u] = totR;
    film.linearColor[base + 1u] = totG;
    film.linearColor[base + 2u] = totB;

    if (film.linearDirect != nullptr && film.directR != nullptr) {
        float dirR = fmaxf(0.0f, film.directR[pix] * invSpp);
        float dirG = fmaxf(0.0f, film.directG[pix] * invSpp);
        float dirB = fmaxf(0.0f, film.directB[pix] * invSpp);
        film.linearDirect[base + 0u] = dirR;
        film.linearDirect[base + 1u] = dirG;
        film.linearDirect[base + 2u] = dirB;
        if (film.linearIndirect != nullptr) {
            film.linearIndirect[base + 0u] = fmaxf(0.0f, totR - dirR);
            film.linearIndirect[base + 1u] = fmaxf(0.0f, totG - dirG);
            film.linearIndirect[base + 2u] = fmaxf(0.0f, totB - dirB);
        }
    }

    film.linearAlbedo[base + 0u] = Clamp(film.albedoR[pix] * invHits, 0.0f, 1.0f);
    film.linearAlbedo[base + 1u] = Clamp(film.albedoG[pix] * invHits, 0.0f, 1.0f);
    film.linearAlbedo[base + 2u] = Clamp(film.albedoB[pix] * invHits, 0.0f, 1.0f);

    Vec3f n(film.normalX[pix] * invHits, film.normalY[pix] * invHits, film.normalZ[pix] * invHits);
    float nLen = Length(n);
    if (nLen > 1e-6f) {
        n = n / nLen;
    }
    film.linearNormal[base + 0u] = n.x;
    film.linearNormal[base + 1u] = n.y;
    film.linearNormal[base + 2u] = n.z;

    if (film.linearPos != nullptr && film.posX != nullptr) {
        film.linearPos[base + 0u] = film.posX[pix] * invHits;
        film.linearPos[base + 1u] = film.posY[pix] * invHits;
        film.linearPos[base + 2u] = film.posZ[pix] * invHits;
    }
    if (film.linearDepth != nullptr && film.depthAccum != nullptr) {
        film.linearDepth[pix] = film.depthAccum[pix] * invHits;
    }
    if (film.linearRoughness != nullptr && film.roughAccum != nullptr) {
        film.linearRoughness[pix] = Clamp(film.roughAccum[pix] * invHits, 0.0f, 1.0f);
    }
    if (film.linearMetallic != nullptr && film.metalAccum != nullptr) {
        film.linearMetallic[pix] = Clamp(film.metalAccum[pix] * invHits, 0.0f, 1.0f);
    }
    if (film.linearObjectId != nullptr && film.objectId != nullptr) {
        film.linearObjectId[pix] = (hits > 0u) ? static_cast<float>(film.objectId[pix]) : 0.0f;
    }
    if (film.linearMotion != nullptr) {
        float mvX = (film.motionX != nullptr) ? (film.motionX[pix] * invHits) : 0.0f;
        float mvY = (film.motionY != nullptr) ? (film.motionY[pix] * invHits) : 0.0f;
        if (hits > 0u && hasPrevCam && film.posX != nullptr) {
            Point3f pWorld(film.posX[pix] * invHits, film.posY[pix] * invHits,
                           film.posZ[pix] * invHits);
            float curPx = 0.0f;
            float curPy = 0.0f;
            float prevPx = 0.0f;
            float prevPy = 0.0f;
            if (ProjectWorldToPixelFloat(curCam, pWorld, film.activeWidth, film.activeHeight,
                                         &curPx, &curPy) &&
                ProjectWorldToPixelFloat(prevCam, pWorld, film.activeWidth, film.activeHeight,
                                         &prevPx, &prevPy)) {
                mvX += curPx - prevPx;
                mvY += curPy - prevPy;
            }
        }
        film.linearMotion[pix * 2u + 0u] = mvX;
        film.linearMotion[pix * 2u + 1u] = mvY;
    }
}

__global__ __launch_bounds__(256, 4) void ResolveAOVsKernel(FilmBuffer::View film, GpuCamera curCam,
                                                            GpuCamera prevCam, bool hasPrevCam) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = film.activeWidth * film.activeHeight;
    if (i >= total) return;
    ResolvePixelAOV(film, i, curCam, prevCam, hasPrevCam);
}

__global__ __launch_bounds__(128, 6) void ResolveAOVsTileKernel(FilmBuffer::View film,
                                                                RenderTile tile, GpuCamera curCam,
                                                                GpuCamera prevCam,
                                                                bool hasPrevCam) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;

    uint32_t x = tile.x + lx;
    uint32_t y = tile.y + ly;
    if (x >= film.activeWidth || y >= film.activeHeight) return;

    ResolvePixelAOV(film, y * film.activeWidth + x, curCam, prevCam, hasPrevCam);
}

PBRT_D Vec3f ACESFitted(const Vec3f& x) {
    Vec3f a = x * (x + Vec3f(0.0245786f)) - Vec3f(0.000090537f);
    Vec3f b = x * (0.983729f * x + Vec3f(0.4329510f)) + Vec3f(0.238081f);
    return ClampVec(a / b, 0.0f, 1.0f);
}

PBRT_D Vec3f AgxDefaultContrastApprox(const Vec3f& x) {
    Vec3f x2 = x * x;
    Vec3f x4 = x2 * x2;
    return 15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4 - 6.868f * x2 * x + 0.4298f * x2 +
           0.1191f * x - Vec3f(0.00232f);
}

PBRT_D Vec3f AgXTonemap(const Vec3f& c) {
    Vec3f v = Max(c, Vec3f(0.0f));
    // AgX inset matrix (column-major -> row dot products)
    Vec3f inset(0.84247906f * v.x + 0.07843360f * v.y + 0.07922375f * v.z,
                0.04232824f * v.x + 0.87846864f * v.y + 0.07916613f * v.z,
                0.04237565f * v.x + 0.07843360f * v.y + 0.87914297f * v.z);
    constexpr float kMinEv = -12.47393f;
    constexpr float kMaxEv = 4.026069f;
    Vec3f logV(Clamp((log2f(fmaxf(1e-10f, inset.x)) - kMinEv) / (kMaxEv - kMinEv), 0.0f, 1.0f),
               Clamp((log2f(fmaxf(1e-10f, inset.y)) - kMinEv) / (kMaxEv - kMinEv), 0.0f, 1.0f),
               Clamp((log2f(fmaxf(1e-10f, inset.z)) - kMinEv) / (kMaxEv - kMinEv), 0.0f, 1.0f));
    Vec3f sig = AgxDefaultContrastApprox(logV);
    Vec3f outset(1.19687900f * sig.x - 0.09802088f * sig.y - 0.09902974f * sig.z,
                 -0.05289685f * sig.x + 1.15190313f * sig.y - 0.09896118f * sig.z,
                 -0.05297164f * sig.x - 0.09804345f * sig.y + 1.15107367f * sig.z);
    outset = ClampVec(outset, 0.0f, 1.0f);
    // AgxDefaultContrastApprox outputs gamma-encoded (~2.2) values; linearize before LinearToSRGB
    return Vec3f(powf(outset.x, 2.2f), powf(outset.y, 2.2f), powf(outset.z, 2.2f));
}

PBRT_D Vec3f PBRNeutralTonemap(Vec3f col) {
    col = Max(col, Vec3f(0.0f));
    constexpr float kStartComp = 0.76f;
    constexpr float kDesat = 0.15f;
    float x = fminf(col.x, fminf(col.y, col.z));
    float offset = (x < 0.08f) ? (x - 6.25f * x * x) : 0.04f;
    col -= Vec3f(offset);
    float peak = fmaxf(col.x, fmaxf(col.y, col.z));
    if (peak >= kStartComp) {
        constexpr float d = 1.0f - kStartComp;
        float newPeak = 1.0f - (d * d) / (peak + d - kStartComp);
        col *= newPeak / fmaxf(1e-6f, peak);
        float g = 1.0f - 1.0f / (kDesat * (peak - newPeak) + 1.0f);
        col = Lerp(g, col, Vec3f(newPeak));
    }
    return ClampVec(col, 0.0f, 1.0f);
}

PBRT_D float LinearToSRGB(float c) {
    c = Clamp(c, 0.0f, 1.0f);
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * powf(c, 1.0f / 2.4f) - 0.055f);
}

PBRT_D Vec3f FetchFilmAOV(const FilmBuffer::View& film, uint32_t pix, AOVViewMode aovMode,
                          bool hasDenoised) {
    uint32_t base = pix * 3u;
    if (aovMode == AOVViewMode::kAlbedo) {
        return Vec3f(film.linearAlbedo[base], film.linearAlbedo[base + 1u],
                     film.linearAlbedo[base + 2u]);
    }
    if (aovMode == AOVViewMode::kNormal) {
        return Vec3f(film.linearNormal[base], film.linearNormal[base + 1u],
                     film.linearNormal[base + 2u]) *
                   0.5f +
               Vec3f(0.5f);
    }
    if (aovMode == AOVViewMode::kDepth) {
        float d = (film.linearDepth != nullptr) ? film.linearDepth[pix] : 0.0f;
        float v = 1.0f / (1.0f + 0.1f * fmaxf(0.0f, d));
        return Vec3f(v);
    }
    if (aovMode == AOVViewMode::kWorldPos && film.linearPos != nullptr) {
        Vec3f p(film.linearPos[base], film.linearPos[base + 1u], film.linearPos[base + 2u]);
        return Vec3f(0.5f + 0.5f * sinf(p.x), 0.5f + 0.5f * sinf(p.y), 0.5f + 0.5f * sinf(p.z));
    }
    if (aovMode == AOVViewMode::kRoughness && film.linearRoughness != nullptr) {
        return Vec3f(film.linearRoughness[pix]);
    }
    if (aovMode == AOVViewMode::kMetallic && film.linearMetallic != nullptr) {
        return Vec3f(film.linearMetallic[pix]);
    }
    if (aovMode == AOVViewMode::kObjectId && film.linearObjectId != nullptr) {
        uint32_t oid = static_cast<uint32_t>(film.linearObjectId[pix]);
        if (oid == 0u) return Vec3f(0.0f);
        uint32_t h = HashU32(oid);
        return Vec3f(static_cast<float>(h & 0xFFu) / 255.0f,
                     static_cast<float>((h >> 8u) & 0xFFu) / 255.0f,
                     static_cast<float>((h >> 16u) & 0xFFu) / 255.0f);
    }
    if (aovMode == AOVViewMode::kDirect && film.linearDirect != nullptr) {
        return Vec3f(film.linearDirect[base], film.linearDirect[base + 1u],
                     film.linearDirect[base + 2u]);
    }
    if (aovMode == AOVViewMode::kIndirect && film.linearIndirect != nullptr) {
        return Vec3f(film.linearIndirect[base], film.linearIndirect[base + 1u],
                     film.linearIndirect[base + 2u]);
    }
    if (aovMode == AOVViewMode::kMotionVec && film.linearMotion != nullptr) {
        float mx = film.linearMotion[pix * 2u + 0u];
        float my = film.linearMotion[pix * 2u + 1u];
        return Vec3f(Clamp(0.5f + mx * (1.0f / 16.0f), 0.0f, 1.0f),
                     Clamp(0.5f + my * (1.0f / 16.0f), 0.0f, 1.0f), 0.5f);
    }
    if (aovMode == AOVViewMode::kDenoised && hasDenoised) {
        return Vec3f(film.denoisedColor[base], film.denoisedColor[base + 1u],
                     film.denoisedColor[base + 2u]);
    }
    return Vec3f(film.linearColor[base], film.linearColor[base + 1u], film.linearColor[base + 2u]);
}

PBRT_D uchar4 ApplyTonemapRGBA8(Vec3f col, TonemapMode tonemap, AOVViewMode aovMode,
                                float exposure) {
    bool isRadiometricAov = (aovMode == AOVViewMode::kBeauty || aovMode == AOVViewMode::kDenoised ||
                             aovMode == AOVViewMode::kDirect || aovMode == AOVViewMode::kIndirect);
    if (isRadiometricAov) {
        col *= exp2f(exposure);
        if (tonemap == TonemapMode::kACES) {
            col = ACESFitted(col);
        } else if (tonemap == TonemapMode::kReinhard) {
            col = col / (Vec3f(1.0f) + col);
        } else if (tonemap == TonemapMode::kAgX) {
            col = AgXTonemap(col);
        } else if (tonemap == TonemapMode::kPBRNeutral) {
            col = PBRNeutralTonemap(col);
        } else {
            col = ClampVec(col, 0.0f, 1.0f);
        }
    }

    uint8_t r = static_cast<uint8_t>(LinearToSRGB(col.x) * 255.0f + 0.5f);
    uint8_t g = static_cast<uint8_t>(LinearToSRGB(col.y) * 255.0f + 0.5f);
    uint8_t b = static_cast<uint8_t>(LinearToSRGB(col.z) * 255.0f + 0.5f);
    return make_uchar4(r, g, b, 255u);
}

__global__ __launch_bounds__(256, 4) void TonemapKernel(
    FilmBuffer::View film, uchar4* outRgba, uint32_t outWidth, uint32_t outHeight,
    TonemapMode tonemap, AOVViewMode aovMode, float exposure, bool hasDenoised,
    bool preserveEmptyPixels, const float* bloomBuf, float bloomStrength) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = outWidth * outHeight;
    if (i >= total || film.activeWidth == 0u || film.activeHeight == 0u) return;

    bool isRadiometricAov = (aovMode == AOVViewMode::kBeauty || aovMode == AOVViewMode::kDenoised);
    if (film.activeWidth == outWidth && film.activeHeight == outHeight) {
        if (preserveEmptyPixels && film.pixelSamples != nullptr && film.pixelSamples[i] == 0u) {
            return;
        }
        Vec3f col = FetchFilmAOV(film, i, aovMode, hasDenoised);
        if (isRadiometricAov && bloomBuf != nullptr && bloomStrength > 0.0f) {
            uint32_t base = i * 3u;
            col += Vec3f(bloomBuf[base + 0u], bloomBuf[base + 1u], bloomBuf[base + 2u]) *
                   bloomStrength;
        }
        outRgba[i] = ApplyTonemapRGBA8(col, tonemap, aovMode, exposure);
        return;
    }

    uint32_t ox = i % outWidth;
    uint32_t oy = i / outWidth;
    float fx = (static_cast<float>(ox) + 0.5f) *
                   (static_cast<float>(film.activeWidth) / static_cast<float>(outWidth)) -
               0.5f;
    float fy = (static_cast<float>(oy) + 0.5f) *
                   (static_cast<float>(film.activeHeight) / static_cast<float>(outHeight)) -
               0.5f;
    float fxClamped = Clamp(fx, 0.0f, static_cast<float>(film.activeWidth - 1u));
    float fyClamped = Clamp(fy, 0.0f, static_cast<float>(film.activeHeight - 1u));

    uint32_t x0 = static_cast<uint32_t>(floorf(fxClamped));
    uint32_t y0 = static_cast<uint32_t>(floorf(fyClamped));
    uint32_t x1 = (x0 + 1u < film.activeWidth) ? (x0 + 1u) : x0;
    uint32_t y1 = (y0 + 1u < film.activeHeight) ? (y0 + 1u) : y0;
    float tx = fxClamped - static_cast<float>(x0);
    float ty = fyClamped - static_cast<float>(y0);

    Vec3f c00 = FetchFilmAOV(film, y0 * film.activeWidth + x0, aovMode, hasDenoised);
    Vec3f c10 = FetchFilmAOV(film, y0 * film.activeWidth + x1, aovMode, hasDenoised);
    Vec3f c01 = FetchFilmAOV(film, y1 * film.activeWidth + x0, aovMode, hasDenoised);
    Vec3f c11 = FetchFilmAOV(film, y1 * film.activeWidth + x1, aovMode, hasDenoised);

    Vec3f c0 = c00 * (1.0f - tx) + c10 * tx;
    Vec3f c1 = c01 * (1.0f - tx) + c11 * tx;
    Vec3f col = c0 * (1.0f - ty) + c1 * ty;
    if (isRadiometricAov && bloomBuf != nullptr && bloomStrength > 0.0f) {
        uint32_t bIdx = (y0 * film.activeWidth + x0) * 3u;
        col += Vec3f(bloomBuf[bIdx + 0u], bloomBuf[bIdx + 1u], bloomBuf[bIdx + 2u]) * bloomStrength;
    }
    outRgba[i] = ApplyTonemapRGBA8(col, tonemap, aovMode, exposure);
}

__global__ __launch_bounds__(128, 6) void TonemapTileKernel(FilmBuffer::View film, uchar4* outRgba,
                                                            RenderTile tile, TonemapMode tonemap,
                                                            AOVViewMode aovMode, float exposure,
                                                            bool hasDenoised) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;

    uint32_t x = tile.x + lx;
    uint32_t y = tile.y + ly;
    if (x >= film.activeWidth || y >= film.activeHeight) return;

    uint32_t pix = y * film.activeWidth + x;
    Vec3f col = FetchFilmAOV(film, pix, aovMode, hasDenoised);
    outRgba[pix] = ApplyTonemapRGBA8(col, tonemap, aovMode, exposure);
}

} // namespace kernels

using namespace kernels;

namespace {

RenderTile ClampTile(const RenderTile& tile, uint32_t maxW, uint32_t maxH) {
    if (maxW == 0u || maxH == 0u || tile.x >= maxW || tile.y >= maxH || tile.w == 0u ||
        tile.h == 0u) {
        return RenderTile{0u, 0u, 0u, 0u};
    }
    RenderTile out = tile;
    out.w = std::min(tile.w, maxW - tile.x);
    out.h = std::min(tile.h, maxH - tile.y);
    return out;
}

} // namespace

WavefrontIntegrator::~WavefrontIntegrator() {
    if (eventsCreated_) {
        CUDA_CHECK(cudaEventDestroy(evStart_));
        CUDA_CHECK(cudaEventDestroy(evStop_));
    }
    if (hPinnedRays_ != nullptr) {
        CUDA_CHECK(cudaFreeHost(hPinnedRays_));
        hPinnedRays_ = nullptr;
    }
}

void WavefrontIntegrator::Initialize(uint32_t width, uint32_t height) {
    if (!eventsCreated_) {
        CUDA_CHECK(cudaEventCreate(&evStart_));
        CUDA_CHECK(cudaEventCreateWithFlags(&evStop_, cudaEventBlockingSync));
        CUDA_CHECK(cudaHostAlloc(&hPinnedRays_, sizeof(unsigned long long), cudaHostAllocDefault));
        *hPinnedRays_ = 0ull;
        eventsCreated_ = true;

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        fixedGrid_ = static_cast<uint32_t>(std::max(1, prop.multiProcessorCount)) * 8u;
        dTotalRaysTraced_.Resize(1);
        dTotalRaysTraced_.Zero();
        dRayCursor_.Resize(2);
        dRayCursor_.Zero();
        dBvhOverflowCount_.Resize(1);
        dBvhOverflowCount_.Zero();

        CUDA_CHECK(cudaFuncSetAttribute(TraceClosestHitKernel,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(TraceClosestHitTLASKernel,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(TraceShadowRaysKernel,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(TraceShadowRaysTLASKernel,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
        dBucketCounts_.Resize(kRaySortBuckets);
        dBucketOffsets_.Resize(kRaySortBuckets);
        dBucketCounts_.Zero();
    }
    Resize(width, height);
}

void WavefrontIntegrator::Resize(uint32_t width, uint32_t height) {
    uint32_t pixelCount = width * height;
    rayQueues_[0].Resize(pixelCount);
    rayQueues_[1].Resize(pixelCount);
    dRayBuckets_.Resize(pixelCount);
    dSortedRayIdx_.Resize(pixelCount);
    missQueue_.Resize(pixelCount);
    hitLightQueue_.Resize(pixelCount);
    matteQueue_.Resize(pixelCount);
    glossyQueue_.Resize(pixelCount);
    glassMirrorQueue_.Resize(pixelCount);
    specialMatQueue_.Resize(pixelCount);
    sssWalkQueue_.Resize(pixelCount);
    shadowQueue_.Resize(pixelCount);
    film_.Resize(width, height);
    hasPrevRestirFrame_ = false;
    hasPrevFrameCam_ = false;
    hasLastFrameCam_ = false;
    lastRestirW_ = 0u;
    lastRestirH_ = 0u;
}

void WavefrontIntegrator::EnsureRestirAllocated(uint32_t pixelCount) {
    if (pixelCount <= restirAllocatedPixels_) return;
    restirAllocatedPixels_ = pixelCount;
    shadowQueue_.Resize(pixelCount * kRestirVisStride);
    restirGb_[0].Resize(pixelCount);
    restirGb_[1].Resize(pixelCount);
    for (int i = 0; i < 4; ++i) {
        restirRes_[i].Resize(pixelCount);
    }
    dRestirOccluded_.Resize(pixelCount * kRestirVisStride);
    dRestirNeighborPix_.Resize(pixelCount * kRestirVisStride);
    dRestirChosenSlot_.Resize(pixelCount);
}

void WavefrontIntegrator::EnsureRestirGiAllocated(uint32_t pixelCount) {
    if (pixelCount <= restirGiAllocatedPixels_) return;
    restirGiAllocatedPixels_ = pixelCount;
    shadowQueue_.Resize(std::max(shadowQueue_.capacity, pixelCount * kRestirVisStride));
    dRestirOccluded_.Resize(std::max<uint32_t>(static_cast<uint32_t>(dRestirOccluded_.Size()),
                                               pixelCount * kRestirVisStride));
    restirGiRes_[0].Resize(pixelCount);
    restirGiRes_[1].Resize(pixelCount);
    giCurCapture_.Resize(pixelCount);
    giSnap_.Resize(pixelCount);
}

void WavefrontIntegrator::EnsureGuidingAllocated(uint32_t tilePixels) {
    guidingGrid_.EnsureAllocated();
    guidingTrainQueue_.Resize(tilePixels * 2u);
}

void WavefrontIntegrator::EnsureSpectralAllocated() {
    rayQueues_[0].EnsureSpectral();
    rayQueues_[1].EnsureSpectral();
    missQueue_.EnsureSpectral();
    hitLightQueue_.EnsureSpectral();
    matteQueue_.EnsureSpectral();
    glossyQueue_.EnsureSpectral();
    glassMirrorQueue_.EnsureSpectral();
    specialMatQueue_.EnsureSpectral();
    sssWalkQueue_.EnsureSpectral();
    mediumRayQueue_.EnsureSpectral();
    shadowQueue_.EnsureSpectral();
}

void WavefrontIntegrator::EnsureBloomAllocated(uint32_t pixelCount) {
    if (pixelCount <= bloomAllocatedPixels_) return;
    bloomAllocatedPixels_ = pixelCount;
    bloomBufA_.Resize(static_cast<size_t>(pixelCount) * 3u);
    bloomBufB_.Resize(static_cast<size_t>(pixelCount) * 3u);
}

void WavefrontIntegrator::SetActiveResolution(uint32_t width, uint32_t height) {
    if (film_.activeWidth != width || film_.activeHeight != height) {
        hasPrevRestirFrame_ = false;
        hasPrevGiFrame_ = false;
    }
    film_.SetActiveResolution(width, height);
}

void WavefrontIntegrator::ResetFilm() {
    if (hasLastFrameCam_) {
        prevFrameCam_ = lastFrameCam_;
        hasPrevFrameCam_ = true;
    }
    film_.Reset();
    hasPrevRestirFrame_ = false;
    hasPrevGiFrame_ = false;
    guidingGrid_.Reset();
}

void WavefrontIntegrator::ResetFilmAsync() {
    if (hasLastFrameCam_) {
        prevFrameCam_ = lastFrameCam_;
        hasPrevFrameCam_ = true;
    }
    film_.ResetAsync(stream_);
}

void WavefrontIntegrator::EnqueueTileBounceRange(const SceneResource& scene,
                                                 const CameraParams& cam,
                                                 const RenderSettings& settings,
                                                 const RenderTile& tile, uint32_t sampleIdx,
                                                 int startDepth, int endDepth) {
    uint32_t width = film_.activeWidth;
    uint32_t height = film_.activeHeight;
    int clampedStart = std::max(0, startDepth);
    int clampedEnd = std::min(endDepth, settings.maxDepth);
    if (width == 0u || height == 0u || tile.w == 0u || tile.h == 0u || clampedStart >= clampedEnd) {
        return;
    }
    DeviceSceneView sceneView = scene.View();
    FilmBuffer::View filmView = film_.GetView();

    const uint32_t framePixels = width * height;
    const bool isFullFrame = (tile.x == 0u && tile.y == 0u && tile.w == width && tile.h == height);
    const bool adaptiveActive = isFullFrame && (settings.adaptiveThreshold > 0.0f);
    const bool hasAnyLight =
        (sceneView.lightCount > 0u || sceneView.punctualLightCount > 0u || sceneView.envMap.valid);
    const bool restirActive = settings.enableRestirDI && isFullFrame && hasAnyLight;
    const uint32_t tilePixels = tile.w * tile.h;
    const bool hasMedia = scene.HasMedia();
    const bool restirGiActive =
        settings.enableRestirGI && isFullFrame && clampedStart == 0 && clampedEnd > 1;
    const bool guidingActive = settings.enablePathGuiding;

    if (!settings.enableRestirDI) {
        hasPrevRestirFrame_ = false;
    } else if (lastRestirW_ != width || lastRestirH_ != height) {
        hasPrevRestirFrame_ = false;
        lastRestirW_ = width;
        lastRestirH_ = height;
    }

    PrimaryGBuffer::View activeGbView{};
    if (restirActive) {
        EnsureRestirAllocated(framePixels);
        if (clampedStart == 0) {
            restirGb_[curRestirGb_].ZeroValidAsync(stream_);
        }
        activeGbView = restirGb_[curRestirGb_].GetView();
    }
    if (settings.enableSmsCaustics && shadowQueue_.capacity < tilePixels * 2u) {
        shadowQueue_.Resize(tilePixels * 2u);
    }
    if (hasMedia) {
        mediumRayQueue_.Resize(tilePixels);
    }
    if (!settings.enableRestirGI) {
        hasPrevGiFrame_ = false;
    } else if (restirGiActive) {
        EnsureRestirGiAllocated(framePixels);
        giCurCapture_.ZeroAsync(stream_);
    }
    if (guidingActive) {
        EnsureGuidingAllocated(tilePixels);
    }

    if (settings.enableSpectral) {
        EnsureSpectralAllocated();
    }

    GpuCamera gpuCam = BuildGpuCamera(cam, width, height);
    if (clampedStart == 0) {
        lastFrameCam_ = gpuCam;
        hasLastFrameCam_ = true;
        if (adaptiveActive) {
            rayQueues_[0].count.ZeroAsync(stream_);
        }
        dim3 block2D(16, 8);
        dim3 grid2D((tile.w + block2D.x - 1u) / block2D.x, (tile.h + block2D.y - 1u) / block2D.y);
        GenerateCameraRaysKernel<<<grid2D, block2D, 0, stream_>>>(
            gpuCam, tile, sampleIdx, settings.pixelFilter, settings.filterRadius,
            rayQueues_[0].GetView(), filmView.pixelSamples, filmView.pixelConverged, adaptiveActive,
            settings.enableSpectral);
        CUDA_CHECK_LAST();
    }

    uint32_t tileGrid =
        std::max(1u, std::min(fixedGrid_, (tilePixels + kBlockSize - 1u) / kBlockSize));
    uint32_t sortGrid = std::max(1u, std::min(fixedGrid_, (tilePixels + 255u) / 256u));

    bool useOptix = scene.UsingOptix();
    bool twoLevel = scene.IsTwoLevel();
    const GuidingCell* guidingCellsPtr = guidingActive ? guidingGrid_.Data() : nullptr;

    for (int depth = clampedStart; depth < clampedEnd; ++depth) {
        int cur = depth & 1;
        int next = 1 - cur;
        bool restirThisBounce = restirActive && (depth == 0);

        ResetBounceQueuesKernel<<<1, 1, 0, stream_>>>(
            missQueue_.count.Data(), hitLightQueue_.count.Data(), matteQueue_.count.Data(),
            glossyQueue_.count.Data(), glassMirrorQueue_.count.Data(),
            specialMatQueue_.count.Data(), sssWalkQueue_.count.Data(),
            hasMedia ? mediumRayQueue_.count.Data() : nullptr, shadowQueue_.count.Data(),
            rayQueues_[next].count.Data(), dRayCursor_.Data());
        CUDA_CHECK_LAST();
        if (guidingActive) {
            guidingTrainQueue_.count.ZeroAsync(stream_);
        }

        const uint32_t* sortedIdxPtr = nullptr;
        if (depth > 0 && settings.sortRays && tilePixels > 4096u &&
            (!useOptix || (!twoLevel && sceneView.textureCount > 8u))) {
            CountRayBucketsKernel<<<sortGrid, 256, 0, stream_>>>(
                rayQueues_[cur].GetView(), sceneView.worldBoundsMin, sceneView.worldBoundsInvDiag,
                dRayBuckets_.Data(), dBucketCounts_.Data());
            CUDA_CHECK_LAST();
            PrefixSumBucketsKernel<<<1, kRaySortBuckets, 0, stream_>>>(dBucketCounts_.Data(),
                                                                       dBucketOffsets_.Data());
            CUDA_CHECK_LAST();
            ScatterSortedRayIndicesKernel<<<sortGrid, 256, 0, stream_>>>(
                rayQueues_[cur].GetView(), dRayBuckets_.Data(), dBucketOffsets_.Data(),
                dSortedRayIdx_.Data());
            CUDA_CHECK_LAST();
            sortedIdxPtr = dSortedRayIdx_.Data();
        }

        OptixLaunchParams optixParams{};
        if (useOptix) {
#if defined(PBRT_HAS_OPTIX)
            optixParams.traversable = scene.Optix().TraversableHandle();
            optixParams.scene = sceneView;
            optixParams.rays = rayQueues_[cur].GetView();
            optixParams.sortedRayIdx = sortedIdxPtr;
            optixParams.depth = static_cast<uint32_t>(depth);
            optixParams.sampleIdx = sampleIdx;
            optixParams.twoLevel = twoLevel ? 1u : 0u;
            optixParams.hasHwExtraPrims = scene.Optix().HasHwExtraPrims() ? 1u : 0u;
            optixParams.missQ = missQueue_.GetView();
            optixParams.lightQ = hitLightQueue_.GetView();
            optixParams.matteQ = matteQueue_.GetView();
            optixParams.glossyQ = glossyQueue_.GetView();
            optixParams.glassMirrorQ = glassMirrorQueue_.GetView();
            optixParams.specialMatQ = specialMatQueue_.GetView();
            optixParams.sssWalkQ = sssWalkQueue_.GetView();
            optixParams.mediumQ = hasMedia ? mediumRayQueue_.GetView() : MediumRayQueue::View{};
            optixParams.shadowQ = shadowQueue_.GetView();
            optixParams.film = filmView;
            optixParams.totalRays = dTotalRaysTraced_.Data();
            optixParams.restirOccluded = nullptr;
            scene.Optix().LaunchClosestHit(optixParams, tilePixels, stream_);
#endif
        } else {
            MediumRayQueue::View mediumView =
                hasMedia ? mediumRayQueue_.GetView() : MediumRayQueue::View{};
            if (twoLevel) {
                TraceClosestHitTLASKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                    sceneView, rayQueues_[cur].GetView(), sortedIdxPtr,
                    static_cast<uint32_t>(depth), sampleIdx, missQueue_.GetView(),
                    hitLightQueue_.GetView(), matteQueue_.GetView(), glossyQueue_.GetView(),
                    glassMirrorQueue_.GetView(), specialMatQueue_.GetView(),
                    sssWalkQueue_.GetView(), mediumView, filmView, dTotalRaysTraced_.Data(),
                    dRayCursor_.Data() + 0, dBvhOverflowBase_.Data(), dBvhOverflowMask_.Data(),
                    dBvhOverflowCount_.Data());
            } else {
                TraceClosestHitKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                    sceneView, rayQueues_[cur].GetView(), sortedIdxPtr,
                    static_cast<uint32_t>(depth), sampleIdx, missQueue_.GetView(),
                    hitLightQueue_.GetView(), matteQueue_.GetView(), glossyQueue_.GetView(),
                    glassMirrorQueue_.GetView(), specialMatQueue_.GetView(),
                    sssWalkQueue_.GetView(), mediumView, filmView, dTotalRaysTraced_.Data(),
                    dRayCursor_.Data() + 0, dBvhOverflowBase_.Data(), dBvhOverflowMask_.Data(),
                    dBvhOverflowCount_.Data());
            }
            CUDA_CHECK_LAST();
        }

        if (hasMedia) {
            if (twoLevel) {
                SampleMediumTLASKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                    sceneView, mediumRayQueue_.GetView(), static_cast<uint32_t>(depth), sampleIdx,
                    settings.maxDepth, settings.rrStartDepth, settings.indirectClamp,
                    missQueue_.GetView(), hitLightQueue_.GetView(), matteQueue_.GetView(),
                    glossyQueue_.GetView(), glassMirrorQueue_.GetView(), specialMatQueue_.GetView(),
                    sssWalkQueue_.GetView(), rayQueues_[next].GetView(), shadowQueue_.GetView(),
                    filmView);
            } else {
                SampleMediumFlatKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                    sceneView, mediumRayQueue_.GetView(), static_cast<uint32_t>(depth), sampleIdx,
                    settings.maxDepth, settings.rrStartDepth, settings.indirectClamp,
                    missQueue_.GetView(), hitLightQueue_.GetView(), matteQueue_.GetView(),
                    glossyQueue_.GetView(), glassMirrorQueue_.GetView(), specialMatQueue_.GetView(),
                    sssWalkQueue_.GetView(), rayQueues_[next].GetView(), shadowQueue_.GetView(),
                    filmView);
            }
            CUDA_CHECK_LAST();
        }

        if (sceneView.envMap.valid || sceneView.enableSky) {
            HandleMissRaysKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                sceneView, missQueue_.GetView(), static_cast<uint32_t>(depth),
                settings.indirectClamp, filmView);
            CUDA_CHECK_LAST();
        }

        if (sceneView.lightCount > 0u) {
            HandleAreaLightHitsKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                sceneView, hitLightQueue_.GetView(), static_cast<uint32_t>(depth),
                settings.indirectClamp, filmView);
            CUDA_CHECK_LAST();
        }

        if (restirGiActive && depth == 0) {
            CaptureRestirGiPrimaryKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                sceneView, matteQueue_.GetView(), giCurCapture_.GetView());
            CaptureRestirGiPrimaryKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                sceneView, glossyQueue_.GetView(), giCurCapture_.GetView());
            CUDA_CHECK_LAST();
        }
        if (restirGiActive && depth == 1) {
            CaptureRestirGiSecondaryKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                matteQueue_.GetView(), giCurCapture_.GetView());
            CaptureRestirGiSecondaryKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                glossyQueue_.GetView(), giCurCapture_.GetView());
            CUDA_CHECK_LAST();
        }

        GuidingTrainQueue::View guidingTrainView =
            guidingActive ? guidingTrainQueue_.GetView() : GuidingTrainQueue::View{};

        if (scene.HasMatte()) {
            if (restirThisBounce) {
                EvalMatteRestirKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                    sceneView, matteQueue_.GetView(), static_cast<uint32_t>(depth), sampleIdx,
                    settings.maxDepth, settings.rrStartDepth, settings.indirectClamp,
                    rayQueues_[next].GetView(), shadowQueue_.GetView(), filmView, activeGbView,
                    guidingCellsPtr, guidingTrainView, settings.enableSmsCaustics);
            } else {
                EvalMatteKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                    sceneView, matteQueue_.GetView(), static_cast<uint32_t>(depth), sampleIdx,
                    settings.maxDepth, settings.rrStartDepth, settings.indirectClamp,
                    rayQueues_[next].GetView(), shadowQueue_.GetView(), filmView, guidingCellsPtr,
                    guidingTrainView, settings.enableSmsCaustics);
            }
            CUDA_CHECK_LAST();
        }

        if (scene.HasGlossy()) {
            if (restirThisBounce) {
                EvalGlossyRestirKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                    sceneView, glossyQueue_.GetView(), static_cast<uint32_t>(depth), sampleIdx,
                    settings.maxDepth, settings.rrStartDepth, settings.indirectClamp,
                    rayQueues_[next].GetView(), shadowQueue_.GetView(), filmView, activeGbView,
                    guidingCellsPtr, guidingTrainView, settings.enableSmsCaustics);
            } else {
                EvalGlossyKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                    sceneView, glossyQueue_.GetView(), static_cast<uint32_t>(depth), sampleIdx,
                    settings.maxDepth, settings.rrStartDepth, settings.indirectClamp,
                    rayQueues_[next].GetView(), shadowQueue_.GetView(), filmView, guidingCellsPtr,
                    guidingTrainView, settings.enableSmsCaustics);
            }
            CUDA_CHECK_LAST();
        }

        if (guidingActive) {
            ApplyGuidingTrainKernel<<<tileGrid, kBlockSize, 0, stream_>>>(guidingGrid_.Data(),
                                                                          guidingTrainView);
            CUDA_CHECK_LAST();
        }

        if (scene.HasGlassMirror()) {
            EvalGlassMirrorKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                sceneView, glassMirrorQueue_.GetView(), static_cast<uint32_t>(depth), sampleIdx,
                settings.maxDepth, settings.rrStartDepth, settings.indirectClamp,
                rayQueues_[next].GetView(), shadowQueue_.GetView(), filmView);
            CUDA_CHECK_LAST();
        }

        if (scene.HasSpecial()) {
            EvalSpecialMaterialsKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                sceneView, specialMatQueue_.GetView(), static_cast<uint32_t>(depth), sampleIdx,
                settings.maxDepth, settings.rrStartDepth, settings.indirectClamp,
                rayQueues_[next].GetView(), shadowQueue_.GetView(), filmView);
            CUDA_CHECK_LAST();
            StepSubsurfaceKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                sceneView, sssWalkQueue_.GetView(), static_cast<uint32_t>(depth), sampleIdx,
                settings.maxDepth, settings.rrStartDepth, settings.indirectClamp,
                rayQueues_[next].GetView(), shadowQueue_.GetView());
            CUDA_CHECK_LAST();
        }

        auto traceShadows = [&](uint32_t launchW, uint8_t* restirOccPtr) {
            if (useOptix) {
#if defined(PBRT_HAS_OPTIX)
                optixParams.shadowQ = shadowQueue_.GetView();
                optixParams.restirOccluded = restirOccPtr;
                scene.Optix().LaunchShadowRays(optixParams, launchW, stream_);
#endif
            } else {
                if (twoLevel) {
                    TraceShadowRaysTLASKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                        sceneView, shadowQueue_.GetView(), sampleIdx, filmView,
                        dTotalRaysTraced_.Data(), dRayCursor_.Data() + 1, dBvhOverflowBase_.Data(),
                        dBvhOverflowMask_.Data(), dBvhOverflowCount_.Data(), restirOccPtr);
                } else {
                    TraceShadowRaysKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                        sceneView, shadowQueue_.GetView(), sampleIdx, filmView,
                        dTotalRaysTraced_.Data(), dRayCursor_.Data() + 1, dBvhOverflowBase_.Data(),
                        dBvhOverflowMask_.Data(), dBvhOverflowCount_.Data(), restirOccPtr);
                }
                CUDA_CHECK_LAST();
            }
        };

        // Trace any non-ReSTIR shadow rays queued during this bounce (glass/translucent or depth>0)
        traceShadows(tilePixels, nullptr);

        if (restirThisBounce) {
            shadowQueue_.count.ZeroAsync(stream_);
            uint32_t* shadowCurPtr = dRayCursor_.Data() + 1;
            CUDA_CHECK(cudaMemsetAsync(shadowCurPtr, 0, sizeof(uint32_t), stream_));

            uint32_t restirGrid = (framePixels + kBlockSize - 1u) / kBlockSize;
            size_t visFrameBytes = static_cast<size_t>(framePixels);
            uint32_t prevGbIdx = 1u - curRestirGb_;
            uint32_t prevResIdx = prevRestirRes_;
            uint32_t outResIdx = (prevResIdx == 2u) ? 3u : 2u;

            // 1. Draw initial candidates & trace initial visibility
            ReSTIRInitialCandidatesKernel<<<restirGrid, kBlockSize, 0, stream_>>>(
                sceneView, activeGbView, framePixels, sampleIdx, settings.restirCandidates,
                restirRes_[0].GetView(), shadowQueue_.GetView());
            CUDA_CHECK_LAST();

            CUDA_CHECK(cudaMemsetAsync(dRestirOccluded_.Data(), 0, visFrameBytes, stream_));
            traceShadows(framePixels, dRestirOccluded_.Data());

            ReSTIRApplyInitialVisKernel<<<restirGrid, kBlockSize, 0, stream_>>>(
                activeGbView, restirRes_[0].GetView(), framePixels, dRestirOccluded_.Data(),
                shadowQueue_.count.Data(), dRayCursor_.Data() + 1);
            CUDA_CHECK_LAST();

            uint32_t spatialInputIdx = 0u;
            // 2. Unbiased 2-sample balance heuristic temporal reuse
            if (hasPrevRestirFrame_) {
                ReSTIRTemporalPrepKernel<<<restirGrid, kBlockSize, 0, stream_>>>(
                    sceneView, gpuCam, prevRestirCam_, width, height, activeGbView,
                    restirGb_[prevGbIdx].GetView(), restirRes_[0].GetView(),
                    restirRes_[prevResIdx].GetView(), dRestirNeighborPix_.Data(),
                    dRestirChosenSlot_.Data(), shadowQueue_.GetView());
                CUDA_CHECK_LAST();

                size_t visTempBytes = static_cast<size_t>(framePixels) * 2u;
                CUDA_CHECK(cudaMemsetAsync(dRestirOccluded_.Data(), 0, visTempBytes, stream_));
                traceShadows(framePixels * 2u, dRestirOccluded_.Data());

                ReSTIRTemporalCombineKernel<<<restirGrid, kBlockSize, 0, stream_>>>(
                    sceneView, framePixels, sampleIdx, activeGbView, restirGb_[prevGbIdx].GetView(),
                    restirRes_[0].GetView(), restirRes_[prevResIdx].GetView(),
                    restirRes_[1].GetView(), dRestirNeighborPix_.Data(), dRestirChosenSlot_.Data(),
                    dRestirOccluded_.Data(), shadowQueue_.count.Data(), dRayCursor_.Data() + 1);
                CUDA_CHECK_LAST();
                spatialInputIdx = 1u;
            }

            // 3. Unbiased pairwise MIS spatial reuse + direct film shading
            ReSTIRSpatialPrepKernel<<<restirGrid, kBlockSize, 0, stream_>>>(
                sceneView, gpuCam, width, height, sampleIdx, settings.restirSpatialSamples,
                activeGbView, restirRes_[spatialInputIdx].GetView(), dRestirNeighborPix_.Data(),
                dRestirChosenSlot_.Data(), shadowQueue_.GetView());
            CUDA_CHECK_LAST();

            size_t visSpatialBytes = static_cast<size_t>(framePixels) * kRestirVisStride;
            CUDA_CHECK(cudaMemsetAsync(dRestirOccluded_.Data(), 0, visSpatialBytes, stream_));
            traceShadows(framePixels * kRestirVisStride, dRestirOccluded_.Data());

            ReSTIRSpatialCombineKernel<<<restirGrid, kBlockSize, 0, stream_>>>(
                sceneView, framePixels, sampleIdx, settings.restirSpatialSamples, activeGbView,
                restirRes_[spatialInputIdx].GetView(), restirRes_[outResIdx].GetView(),
                dRestirNeighborPix_.Data(), dRestirChosenSlot_.Data(), dRestirOccluded_.Data(),
                shadowQueue_.GetView(), shadowQueue_.count.Data(), dRayCursor_.Data() + 1);
            CUDA_CHECK_LAST();

            CUDA_CHECK(cudaMemsetAsync(dRestirOccluded_.Data(), 0, visFrameBytes, stream_));
            traceShadows(framePixels, dRestirOccluded_.Data());

            ReSTIRSpatialResolveAndShadeKernel<<<restirGrid, kBlockSize, 0, stream_>>>(
                sceneView, framePixels, activeGbView, restirRes_[outResIdx].GetView(),
                dRestirChosenSlot_.Data(), dRestirOccluded_.Data(), filmView,
                shadowQueue_.count.Data(), dRayCursor_.Data() + 1);
            CUDA_CHECK_LAST();

            prevRestirCam_ = gpuCam;
            prevRestirRes_ = outResIdx;
            curRestirGb_ = prevGbIdx;
            hasPrevRestirFrame_ = true;
        }

        if (restirGiActive && depth == 0) {
            uint32_t snapGrid = (framePixels + 255u) / 256u;
            SnapshotFilmForGiKernel<<<snapGrid, 256, 0, stream_>>>(filmView, giSnap_.GetView(),
                                                                   framePixels);
            CUDA_CHECK_LAST();
        }
    }

    if (guidingActive) {
        uint32_t gGrid = (kGuidingGridCells + 255u) / 256u;
        FinalizeGuidingGridKernel<<<gGrid, 256, 0, stream_>>>(guidingGrid_.Data(),
                                                              kGuidingGridCells);
        CUDA_CHECK_LAST();
    }

    if (restirGiActive && clampedEnd >= settings.maxDepth) {
        uint32_t pixGrid256 = (framePixels + 255u) / 256u;
        uint32_t giGrid = (framePixels + kBlockSize - 1u) / kBlockSize;
        uint32_t prevIdx = prevGiResIdx_;
        uint32_t outIdx = 1u - prevIdx;
        uint32_t* shadowCurPtr = dRayCursor_.Data() + 1;

        HarvestRestirGiSampleKernel<<<pixGrid256, 256, 0, stream_>>>(
            filmView, giSnap_.GetView(), giCurCapture_.GetView(), framePixels);
        CUDA_CHECK_LAST();

        RestirGiTemporalReuseKernel<<<giGrid, kBlockSize, 0, stream_>>>(
            framePixels, width, height, sampleIdx, prevGiCam_, hasPrevGiFrame_,
            giCurCapture_.GetView(), restirGiRes_[prevIdx].GetView(),
            restirGiRes_[outIdx].GetView());
        CUDA_CHECK_LAST();

        CUDA_CHECK(cudaMemsetAsync(dRestirOccluded_.Data(), 0, framePixels, stream_));
        RestirGiSpatialPrepKernel<<<giGrid, kBlockSize, 0, stream_>>>(
            framePixels, width, height, sampleIdx, restirGiRes_[outIdx].GetView(),
            restirGiRes_[prevIdx].GetView(), shadowQueue_.GetView(), shadowQueue_.count.Data(),
            shadowCurPtr);
        CUDA_CHECK_LAST();

        if (useOptix) {
#if defined(PBRT_HAS_OPTIX)
            OptixLaunchParams giOptixParams{};
            giOptixParams.traversable = scene.Optix().TraversableHandle();
            giOptixParams.scene = sceneView;
            giOptixParams.twoLevel = twoLevel ? 1u : 0u;
            giOptixParams.hasHwExtraPrims = scene.Optix().HasHwExtraPrims() ? 1u : 0u;
            giOptixParams.shadowQ = shadowQueue_.GetView();
            giOptixParams.film = filmView;
            giOptixParams.totalRays = dTotalRaysTraced_.Data();
            giOptixParams.restirOccluded = dRestirOccluded_.Data();
            giOptixParams.sampleIdx = sampleIdx;
            scene.Optix().LaunchShadowRays(giOptixParams, framePixels, stream_);
#endif
        } else {
            if (twoLevel) {
                TraceShadowRaysTLASKernel<<<giGrid, kBlockSize, 0, stream_>>>(
                    sceneView, shadowQueue_.GetView(), sampleIdx, filmView,
                    dTotalRaysTraced_.Data(), shadowCurPtr, dBvhOverflowBase_.Data(),
                    dBvhOverflowMask_.Data(), dBvhOverflowCount_.Data(), dRestirOccluded_.Data());
            } else {
                TraceShadowRaysKernel<<<giGrid, kBlockSize, 0, stream_>>>(
                    sceneView, shadowQueue_.GetView(), sampleIdx, filmView,
                    dTotalRaysTraced_.Data(), shadowCurPtr, dBvhOverflowBase_.Data(),
                    dBvhOverflowMask_.Data(), dBvhOverflowCount_.Data(), dRestirOccluded_.Data());
            }
            CUDA_CHECK_LAST();
        }

        RestirGiApplyKernel<<<pixGrid256, 256, 0, stream_>>>(
            framePixels, restirGiRes_[prevIdx].GetView(), dRestirOccluded_.Data(), filmView);
        CUDA_CHECK_LAST();

        prevGiResIdx_ = prevIdx;
        prevGiCam_ = gpuCam;
        hasPrevGiFrame_ = true;
    }

    if (adaptiveActive && clampedEnd >= settings.maxDepth) {
        uint32_t adaptGrid = (framePixels + 255u) / 256u;
        UpdateAdaptiveVarianceKernel<<<adaptGrid, 256, 0, stream_>>>(
            filmView, settings.adaptiveMinSpp, settings.adaptiveThreshold);
        CUDA_CHECK_LAST();
    }
}

SampleStats WavefrontIntegrator::RenderSample(const SceneResource& scene, const CameraParams& cam,
                                              const RenderSettings& settings) {
    return RenderSamples(scene, cam, settings, 1u);
}

SampleStats WavefrontIntegrator::RenderSamples(const SceneResource& scene, const CameraParams& cam,
                                               const RenderSettings& settings,
                                               uint32_t numSamples) {
    RenderTile fullTile{0u, 0u, film_.activeWidth, film_.activeHeight};
    SampleStats stats =
        RenderTileSamples(scene, cam, settings, fullTile, film_.sampleCount, numSamples);
    film_.sampleCount += numSamples;
    return stats;
}

SampleStats WavefrontIntegrator::RenderTileSamples(const SceneResource& scene,
                                                   const CameraParams& cam,
                                                   const RenderSettings& settings,
                                                   const RenderTile& tile, uint32_t startSampleIdx,
                                                   uint32_t numSamples) {
    SampleStats stats{};
    RenderTile clamped = ClampTile(tile, film_.activeWidth, film_.activeHeight);
    if (clamped.w == 0u || clamped.h == 0u || numSamples == 0u) return stats;

    if (scene.MaxTraversalDepth() > static_cast<uint32_t>(kCWBVHSharedStackDepth)) {
        size_t overflowCount = static_cast<size_t>(fixedGrid_) * kBlockSize * kCWBVHOverflowDepth;
        if (dBvhOverflowBase_.Size() < overflowCount) {
            dBvhOverflowBase_.Resize(overflowCount);
            dBvhOverflowMask_.Resize(overflowCount);
        }
    }

    dTotalRaysTraced_.ZeroAsync(stream_);

    CUDA_CHECK(cudaEventRecord(evStart_, stream_));
    for (uint32_t s = 0; s < numSamples; ++s) {
        EnqueueTileBounceRange(scene, cam, settings, clamped, startSampleIdx + s, 0,
                               settings.maxDepth);
    }
    dTotalRaysTraced_.DownloadAsync(hPinnedRays_, 1, stream_);
    CUDA_CHECK(cudaEventRecord(evStop_, stream_));
    CUDA_CHECK(cudaEventSynchronize(evStop_));
    CUDA_CHECK(cudaEventElapsedTime(&stats.gpuTimeMs, evStart_, evStop_));

    stats.raysTraced = static_cast<uint64_t>(*hPinnedRays_);
    if (stats.gpuTimeMs > 0.0f) {
        stats.mraysPerSec = static_cast<float>(stats.raysTraced) / (stats.gpuTimeMs * 1000.0f);
    }
    return stats;
}

SampleStats WavefrontIntegrator::RenderTileBounceRange(const SceneResource& scene,
                                                       const CameraParams& cam,
                                                       const RenderSettings& settings,
                                                       const RenderTile& tile, uint32_t sampleIdx,
                                                       int startDepth, int endDepth) {
    SampleStats stats{};
    RenderTile clamped = ClampTile(tile, film_.activeWidth, film_.activeHeight);
    int clampedStart = std::max(0, startDepth);
    int clampedEnd = std::min(endDepth, settings.maxDepth);
    if (clamped.w == 0u || clamped.h == 0u || clampedStart >= clampedEnd) return stats;

    if (scene.MaxTraversalDepth() > static_cast<uint32_t>(kCWBVHSharedStackDepth)) {
        size_t overflowCount = static_cast<size_t>(fixedGrid_) * kBlockSize * kCWBVHOverflowDepth;
        if (dBvhOverflowBase_.Size() < overflowCount) {
            dBvhOverflowBase_.Resize(overflowCount);
            dBvhOverflowMask_.Resize(overflowCount);
        }
    }

    dTotalRaysTraced_.ZeroAsync(stream_);

    CUDA_CHECK(cudaEventRecord(evStart_, stream_));
    EnqueueTileBounceRange(scene, cam, settings, clamped, sampleIdx, clampedStart, clampedEnd);
    dTotalRaysTraced_.DownloadAsync(hPinnedRays_, 1, stream_);
    CUDA_CHECK(cudaEventRecord(evStop_, stream_));
    CUDA_CHECK(cudaEventSynchronize(evStop_));
    CUDA_CHECK(cudaEventElapsedTime(&stats.gpuTimeMs, evStart_, evStop_));

    stats.raysTraced = static_cast<uint64_t>(*hPinnedRays_);
    if (stats.gpuTimeMs > 0.0f) {
        stats.mraysPerSec = static_cast<float>(stats.raysTraced) / (stats.gpuTimeMs * 1000.0f);
    }
    return stats;
}

void WavefrontIntegrator::ResolveAOVsAsync() {
    uint32_t total = film_.activeWidth * film_.activeHeight;
    if (total == 0u) return;
    uint32_t g = (total + 255u) / 256u;
    ResolveAOVsKernel<<<g, 256, 0, stream_>>>(film_.GetView(), lastFrameCam_, prevFrameCam_,
                                              hasPrevFrameCam_ && hasLastFrameCam_);
    CUDA_CHECK_LAST();
}

void WavefrontIntegrator::ResolveAOVs() {
    ResolveAOVsAsync();
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void WavefrontIntegrator::ResolveAOVsTileAsync(const RenderTile& tile) {
    RenderTile clamped = ClampTile(tile, film_.activeWidth, film_.activeHeight);
    if (clamped.w == 0u || clamped.h == 0u) return;
    dim3 block2D(16, 8);
    dim3 grid2D((clamped.w + block2D.x - 1u) / block2D.x, (clamped.h + block2D.y - 1u) / block2D.y);
    ResolveAOVsTileKernel<<<grid2D, block2D, 0, stream_>>>(film_.GetView(), clamped, lastFrameCam_,
                                                           prevFrameCam_,
                                                           hasPrevFrameCam_ && hasLastFrameCam_);
    CUDA_CHECK_LAST();
}

void WavefrontIntegrator::TonemapToRGBA8Async(uchar4* deviceOutRgba8, uint32_t outWidth,
                                              uint32_t outHeight, const RenderSettings& settings,
                                              bool hasDenoised, bool preserveEmptyPixels) {
    uint32_t total = outWidth * outHeight;
    if (total == 0u || deviceOutRgba8 == nullptr || film_.activeWidth == 0u ||
        film_.activeHeight == 0u) {
        return;
    }
    const float* bloomPtr = nullptr;
    if (settings.bloomStrength > 0.0f &&
        (settings.aovMode == AOVViewMode::kBeauty || settings.aovMode == AOVViewMode::kDenoised)) {
        uint32_t activePix = film_.activeWidth * film_.activeHeight;
        EnsureBloomAllocated(activePix);
        const float* srcCol = (settings.aovMode == AOVViewMode::kDenoised && hasDenoised)
                                  ? film_.denoisedColor.Data()
                                  : film_.linearColor.Data();
        uint32_t bGrid = (activePix + 255u) / 256u;
        BloomBrightPassKernel<<<bGrid, 256, 0, stream_>>>(srcCol, bloomBufA_.Data(), activePix,
                                                          settings.bloomThreshold);
        BloomBlurSeparableKernel<<<bGrid, 256, 0, stream_>>>(
            bloomBufA_.Data(), bloomBufB_.Data(), film_.activeWidth, film_.activeHeight, true, 1);
        BloomBlurSeparableKernel<<<bGrid, 256, 0, stream_>>>(
            bloomBufB_.Data(), bloomBufA_.Data(), film_.activeWidth, film_.activeHeight, false, 1);
        BloomBlurSeparableKernel<<<bGrid, 256, 0, stream_>>>(
            bloomBufA_.Data(), bloomBufB_.Data(), film_.activeWidth, film_.activeHeight, true, 2);
        BloomBlurSeparableKernel<<<bGrid, 256, 0, stream_>>>(
            bloomBufB_.Data(), bloomBufA_.Data(), film_.activeWidth, film_.activeHeight, false, 2);
        CUDA_CHECK_LAST();
        bloomPtr = bloomBufA_.Data();
    }
    uint32_t g = (total + 255u) / 256u;
    TonemapKernel<<<g, 256, 0, stream_>>>(
        film_.GetView(), deviceOutRgba8, outWidth, outHeight, settings.tonemap, settings.aovMode,
        settings.exposure, hasDenoised, preserveEmptyPixels, bloomPtr, settings.bloomStrength);
    CUDA_CHECK_LAST();
}

void WavefrontIntegrator::TonemapToRGBA8(uchar4* deviceOutRgba8, const RenderSettings& settings,
                                         bool hasDenoised) {
    TonemapToRGBA8Async(deviceOutRgba8, film_.width, film_.height, settings, hasDenoised, false);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void WavefrontIntegrator::TonemapTileToRGBA8Async(uchar4* deviceOutRgba8, const RenderTile& tile,
                                                  const RenderSettings& settings,
                                                  bool hasDenoised) {
    if (deviceOutRgba8 == nullptr) return;
    RenderTile clamped = ClampTile(tile, film_.activeWidth, film_.activeHeight);
    if (clamped.w == 0u || clamped.h == 0u) return;
    dim3 block2D(16, 8);
    dim3 grid2D((clamped.w + block2D.x - 1u) / block2D.x, (clamped.h + block2D.y - 1u) / block2D.y);
    TonemapTileKernel<<<grid2D, block2D, 0, stream_>>>(film_.GetView(), deviceOutRgba8, clamped,
                                                       settings.tonemap, settings.aovMode,
                                                       settings.exposure, hasDenoised);
    CUDA_CHECK_LAST();
}

} // namespace pbrt
