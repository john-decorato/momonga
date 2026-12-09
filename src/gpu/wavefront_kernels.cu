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
#include "spectral/spectral_bsdf.cuh"
#include "spectral/spectral_eval.cuh"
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
                        float coneSpread = 0.0f, float rayTime = 0.0f, float heroLambda = 0.0f,
                        float betaW = 0.0f) {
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
    if (q.betaW != nullptr) q.betaW[idx] = betaW;
}

PBRT_D uint32_t PushShadowRaySlot(ShadowRayQueue::View q, const Ray& ray, const Vec3f& ld,
                                  uint32_t pix, float rayTime = 0.0f, float heroLambda = 0.0f,
                                  float ldW = 0.0f) {
    uint32_t idx = WarpAtomicInc(q.count);
    if (idx >= q.capacity) return 0xFFFFFFFFu;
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
    if (q.ldW != nullptr) q.ldW[idx] = ldW;
    q.pixelIdx[idx] = pix;
    return idx;
}

PBRT_D void PushShadowRay(ShadowRayQueue::View q, const Ray& ray, const Vec3f& ld, uint32_t pix,
                          float rayTime = 0.0f, float heroLambda = 0.0f, float ldW = 0.0f) {
    PushShadowRaySlot(q, ray, ld, pix, rayTime, heroLambda, ldW);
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
            if (scene.curveCount > 0u || scene.spherePrimCount > 0u) {
                Ray extRay(ray.o, ray.d, hitT);
                ExtraPrimHit eh =
                    IntersectExtraPrimitives(extRay, scene.curves, scene.curveCount,
                                             scene.spherePrims, scene.spherePrimCount);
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
                                                 mediumStack, coneWidth, coneSpread, matteQ,
                                                 glossyQ, glassMirrorQ, specialMatQ, sssWalkQ, film,
                                                 rayTime, heroLambda, betaW);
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
                                  rayTime, heroLambda, betaW);
            } else if (!hit.hit) {
                PushMissItem(missQ, ray.d, beta, prevPdf, rayFlags, pix, heroLambda, betaW);
            } else {
                ProcessClosestHitSurface<kTwoLevel>(
                    scene, ray, prevNOct, prevPdf, rayFlags, beta, pix, depth, hit.triIdx,
                    hit.instIdx, hit.t, hit.u, hit.v, hit.pError, mediumStack, coneWidth,
                    coneSpread, lightQ, matteQ, glossyQ, glassMirrorQ, specialMatQ, sssWalkQ, film,
                    rayTime, heroLambda, betaW);
            }
        }
    }
}

__global__ __launch_bounds__(128, 3) void TraceClosestHitKernel(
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

__global__ __launch_bounds__(128, 3) void TraceClosestHitTLASKernel(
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

PBRT_D float4 ClampRadiance4(float4 c, float maxComp) {
    if (maxComp <= 0.0f) return c;
    float m = MaxComponent4(c);
    if (m > maxComp) {
        return Scale4(c, maxComp / m);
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
        float betaW = (missQ.betaW != nullptr) ? missQ.betaW[i] : 0.0f;
        float heroLambda = (missQ.heroLambda != nullptr) ? missQ.heroLambda[i] : 0.0f;
        float4 beta4 = MakeBeta4(beta, betaW);
        if (scene.envMap.valid) {
            Vec3f le = EvalEnvMap(scene.envMap, dir);
            bool isSpec = (flags & kPixelFlagSpecular) != 0u;
            float weight = 1.0f;
            if (depth > 0u && !isSpec) {
                float envPdf = EnvMapPdf(scene.envMap, dir) * pEnv;
                weight = PowerHeuristic(1, missQ.prevPdf[i], 1, envPdf);
            }
            if (heroLambda != 0.0f) {
                float4 le4 = EvalRgbOrSpd4(scene, le, -1, heroLambda);
                float4 rad4 = Scale4(Mul4(beta4, le4), weight);
                if (depth > 0u) rad4 = ClampRadiance4(rad4, indirectClamp);
                AddFilmRadiance(film, missQ.pixelIdx[i], SpectralToLinearRGB4(rad4, heroLambda),
                                isDirect);
            } else {
                Vec3f rad = beta * le * weight;
                if (depth > 0u) rad = ClampRadiance(rad, indirectClamp);
                AddFilmRadiance(film, missQ.pixelIdx[i], rad, isDirect);
            }
        } else {
            Vec3f le = EvaluateEnvLight(dir, scene.enableSky, scene.skyIntensity);
            if (heroLambda != 0.0f) {
                float4 le4 = EvalRgbOrSpd4(scene, le, -1, heroLambda);
                float4 rad4 = Mul4(beta4, le4);
                if (depth > 0u) rad4 = ClampRadiance4(rad4, indirectClamp);
                AddFilmRadiance(film, missQ.pixelIdx[i], SpectralToLinearRGB4(rad4, heroLambda),
                                isDirect);
            } else {
                Vec3f rad = beta * le;
                if (depth > 0u) rad = ClampRadiance(rad, indirectClamp);
                AddFilmRadiance(film, missQ.pixelIdx[i], rad, isDirect);
            }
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
        if (depth >= 2u && (flags & kPixelFlagSpecular) != 0u && lightQ.prevPdf[i] < 0.0f) continue;
        uint32_t lid = lightQ.lightId[i];
        const GpuAreaLight light = scene.lights[lid];
        Vec3f wi(lightQ.dirX[i], lightQ.dirY[i], lightQ.dirZ[i]);
        float dotLight = Dot(light.normal, -wi);
        float cosLight = light.IsDoubleSided() ? fabsf(dotLight) : dotLight;
        if (cosLight <= 0.0f) continue;

        Vec3f rad = light.radiance;
        Vec3f texCol(1.0f);
        if (light.emissiveTexId >= 0 &&
            static_cast<uint32_t>(light.emissiveTexId) < scene.textureCount) {
            float4 emTex =
                tex2D<float4>(scene.textures[light.emissiveTexId], lightQ.uvX[i], lightQ.uvY[i]);
            texCol = Vec3f(emTex.x, emTex.y, emTex.z);
            rad *= texCol;
        }
        if (Luminance(rad) <= 0.0f && light.spdId < 0) continue;

        Vec3f beta(lightQ.betaR[i], lightQ.betaG[i], lightQ.betaB[i]);
        float betaW = (lightQ.betaW != nullptr) ? lightQ.betaW[i] : 0.0f;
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

        float heroLambda = (lightQ.heroLambda != nullptr) ? lightQ.heroLambda[i] : 0.0f;
        if (heroLambda != 0.0f) {
            float4 le4 = EvalRgbOrSpd4(scene, rad, light.spdId, heroLambda);
            if (light.spdId >= 0 && light.emissiveTexId >= 0 &&
                static_cast<uint32_t>(light.emissiveTexId) < scene.textureCount) {
                le4 = Mul4(le4, EvalRgbOrSpd4(scene, texCol, -1, heroLambda));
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

__device__ inline float ShadowTerminatorTerm(const Normal3f& ng, const Normal3f& ns,
                                             const Vec3f& wiWorld) {
    float cosD = Dot(ng, ns);
    if (cosD >= 0.9999f || cosD <= 1e-4f) return 1.0f;
    float cosI_ns = Dot(wiWorld, ns);
    if (cosI_ns <= 1e-5f) return 1.0f;
    float cosI_ng = Dot(wiWorld, ng);
    if (cosI_ng <= 0.0f) return 0.0f;
    float g = fminf(1.0f, cosI_ng / fmaxf(1e-6f, cosI_ns * cosD));
    if (g >= 1.0f) return 1.0f;
    return -g * g + 2.0f * g;
}

__device__ inline float4 SampleTexLodDev(const DeviceSceneView& scene, int32_t texId, float u,
                                         float v, float footprint) {
    float lod = 0.0f;
    if (scene.textureDims != nullptr && footprint > 0.0f) {
        lod = Clamp(log2f(fmaxf(1e-6f, footprint * scene.textureDims[texId])), 0.0f, 10.0f);
    }
    return tex2DLod<float4>(scene.textures[texId], u, v, lod);
}

__device__ __noinline__ void
ApplySurfaceNormalAndBump(const DeviceSceneView& scene, const GpuMaterial& mat,
                          const GpuMaterialExt* matExt, uint32_t matIdFlags, const Vec2f& uv,
                          float footprint, const Normal3f& ng, uint32_t dpduOct, Normal3f* nsOut) {
    if (scene.textureCount == 0u) return;
    Normal3f ns = *nsOut;
    Vec3f dpdu = ((matIdFlags & kMatFlagHasTangent) != 0u) ? DecodeOctUnit(dpduOct) : Vec3f(0.0f);
    float bitangentSign = ((matIdFlags & kMatFlagBitangentSignNeg) != 0u) ? -1.0f : 1.0f;
    if (mat.normalTexId >= 0 && static_cast<uint32_t>(mat.normalTexId) < scene.textureCount) {
        Frame nFrame = Frame::FromZAndTangent(ns, dpdu);
        float4 nTex = SampleTexLodDev(scene, mat.normalTexId, uv.x, uv.y, footprint);
        float nx = nTex.x * 2.0f - 1.0f;
        float ny = nTex.y * 2.0f - 1.0f;
        float nz = (((mat.flags & kMatFlagNormalTwoChannel) != 0u) || (nTex.z == 0.0f))
                       ? sqrtf(fmaxf(0.0f, 1.0f - nx * nx - ny * ny))
                       : (nTex.z * 2.0f - 1.0f);
        Vec3f nTS(nx * mat.normalScale, ny * mat.normalScale, nz);
        if (LengthSquared(nTS) > 1e-8f) {
            nTS = Normalize(nTS);
            Normal3f nsMapped =
                Normalize(nFrame.x * nTS.x + (nFrame.y * bitangentSign) * nTS.y + nFrame.z * nTS.z);
            if (Dot(nsMapped, ng) * Dot(ns, ng) > 0.0f) {
                ns = nsMapped;
            }
        }
    }
    if (matExt != nullptr && mat.clearcoat > 0.0f && matExt->coatNormalTexId >= 0 &&
        static_cast<uint32_t>(matExt->coatNormalTexId) < scene.textureCount) {
        Frame nFrame = Frame::FromZAndTangent(ns, dpdu);
        float4 cTex = SampleTexLodDev(scene, matExt->coatNormalTexId, uv.x, uv.y, footprint);
        float nx = cTex.x * 2.0f - 1.0f;
        float ny = cTex.y * 2.0f - 1.0f;
        float nz = (((mat.flags & kMatFlagNormalTwoChannel) != 0u) || (cTex.z == 0.0f))
                       ? sqrtf(fmaxf(0.0f, 1.0f - nx * nx - ny * ny))
                       : (cTex.z * 2.0f - 1.0f);
        Vec3f nTS(nx * matExt->coatNormalScale, ny * matExt->coatNormalScale, nz);
        if (LengthSquared(nTS) > 1e-8f) {
            nTS = Normalize(nTS);
            Normal3f nsCoat =
                Normalize(nFrame.x * nTS.x + (nFrame.y * bitangentSign) * nTS.y + nFrame.z * nTS.z);
            if (Dot(nsCoat, ng) * Dot(ns, ng) > 0.0f) {
                ns = Normalize(Lerp(Clamp(mat.clearcoat, 0.0f, 1.0f) * 0.5f, ns, nsCoat));
            }
        }
    }
    if (mat.bumpTexId >= 0 && static_cast<uint32_t>(mat.bumpTexId) < scene.textureCount) {
        Frame bumpFrame = Frame::FromZAndTangent(ns, dpdu);
        float texDim =
            (scene.textureDims != nullptr) ? fmaxf(1.0f, scene.textureDims[mat.bumpTexId]) : 512.0f;
        float bumpEps = 1.0f / texDim;
        float scale = (mat.normalScale > 0.0f) ? mat.normalScale : 1.0f;
        float h0 = SampleTexLodDev(scene, mat.bumpTexId, uv.x, uv.y, footprint).x;
        float hU = SampleTexLodDev(scene, mat.bumpTexId, uv.x + bumpEps, uv.y, footprint).x;
        float hV = SampleTexLodDev(scene, mat.bumpTexId, uv.x, uv.y + bumpEps, footprint).x;
        float dHdU = Clamp((hU - h0) * scale / bumpEps, -8.0f, 8.0f);
        float dHdV = Clamp((hV - h0) * scale / bumpEps, -8.0f, 8.0f);
        Normal3f nsBumped =
            Normalize(ns - dHdU * bumpFrame.x - (dHdV * bitangentSign) * bumpFrame.y);
        if (Dot(nsBumped, ng) * Dot(ns, ng) > 0.0f) {
            ns = nsBumped;
        }
    }
    *nsOut = ns;
}

__device__ __noinline__ void ApplyMaterialExtTextures(const DeviceSceneView& scene,
                                                      const GpuMaterialExt* matExt, const Vec2f& uv,
                                                      float footprint, const Normal3f& ns,
                                                      GpuMaterial* matOut, uint32_t* dpduOctOut,
                                                      GpuMaterialExt* extOut = nullptr) {
    if (matExt == nullptr || scene.textureCount == 0u) return;
    if (matExt->coatTexId >= 0 && static_cast<uint32_t>(matExt->coatTexId) < scene.textureCount) {
        float4 t = SampleTexLodDev(scene, matExt->coatTexId, uv.x, uv.y, footprint);
        matOut->clearcoat = Clamp(matOut->clearcoat * t.x, 0.0f, 1.0f);
    }
    if (matExt->coatRoughTexId >= 0 &&
        static_cast<uint32_t>(matExt->coatRoughTexId) < scene.textureCount) {
        float4 t = SampleTexLodDev(scene, matExt->coatRoughTexId, uv.x, uv.y, footprint);
        matOut->clearcoatRoughness = Clamp(matOut->clearcoatRoughness * t.y, 0.01f, 1.0f);
    }
    if (matExt->sheenColorTexId >= 0 &&
        static_cast<uint32_t>(matExt->sheenColorTexId) < scene.textureCount) {
        float4 t = SampleTexLodDev(scene, matExt->sheenColorTexId, uv.x, uv.y, footprint);
        matOut->sheenColor *= Vec3f(t.x, t.y, t.z);
    }
    if (matExt->sheenRoughTexId >= 0 &&
        static_cast<uint32_t>(matExt->sheenRoughTexId) < scene.textureCount) {
        float4 t = SampleTexLodDev(scene, matExt->sheenRoughTexId, uv.x, uv.y, footprint);
        matOut->sheenRoughness = Clamp(matOut->sheenRoughness * t.w, 0.01f, 1.0f);
    }
    if (matExt->thicknessTexId >= 0 &&
        static_cast<uint32_t>(matExt->thicknessTexId) < scene.textureCount) {
        float4 t = SampleTexLodDev(scene, matExt->thicknessTexId, uv.x, uv.y, footprint);
        float thickScale = fmaxf(0.0f, t.y);
        matOut->layerThickness *= thickScale;
        matOut->attenuationSigma *= thickScale;
    }
    if (matExt->iridescenceTexId >= 0 &&
        static_cast<uint32_t>(matExt->iridescenceTexId) < scene.textureCount) {
        float4 t = SampleTexLodDev(scene, matExt->iridescenceTexId, uv.x, uv.y, footprint);
        matOut->iridescence = Clamp(matOut->iridescence * t.x, 0.0f, 1.0f);
    }
    if (matExt->iridescenceThickTexId >= 0 &&
        static_cast<uint32_t>(matExt->iridescenceThickTexId) < scene.textureCount) {
        float4 t = SampleTexLodDev(scene, matExt->iridescenceThickTexId, uv.x, uv.y, footprint);
        matOut->iridescenceThicknessNm = fmaxf(0.0f, matOut->iridescenceThicknessNm * t.y);
    }
    if (matExt->roughnessUTexId >= 0 &&
        static_cast<uint32_t>(matExt->roughnessUTexId) < scene.textureCount) {
        float4 t = SampleTexLodDev(scene, matExt->roughnessUTexId, uv.x, uv.y, footprint);
        matOut->roughness = fmaxf(0.02f, matOut->roughness * t.y);
    }
    if (matExt->roughnessVTexId >= 0 &&
        static_cast<uint32_t>(matExt->roughnessVTexId) < scene.textureCount) {
        float4 t = SampleTexLodDev(scene, matExt->roughnessVTexId, uv.x, uv.y, footprint);
        matOut->roughnessV = fmaxf(0.02f, matOut->roughnessV * t.y);
    }
    if (matExt->anisotropyTexId >= 0 &&
        static_cast<uint32_t>(matExt->anisotropyTexId) < scene.textureCount &&
        dpduOctOut != nullptr) {
        float4 t = SampleTexLodDev(scene, matExt->anisotropyTexId, uv.x, uv.y, footprint);
        Vec2f dir(t.x * 2.0f - 1.0f, t.y * 2.0f - 1.0f);
        float len = sqrtf(dir.x * dir.x + dir.y * dir.y);
        if (len > 1e-5f) {
            dir.x /= len;
            dir.y /= len;
            Frame tf = Frame::FromZAndTangent(ns, DecodeOctUnit(*dpduOctOut));
            *dpduOctOut = EncodeOctUnit(Normalize(dir.x * tf.x + dir.y * tf.y));
        }
    } else if (matExt->anisotropyRotation != 0.0f && dpduOctOut != nullptr) {
        Frame tf = Frame::FromZAndTangent(ns, DecodeOctUnit(*dpduOctOut));
        float c = cosf(matExt->anisotropyRotation);
        float s = sinf(matExt->anisotropyRotation);
        *dpduOctOut = EncodeOctUnit(Normalize(c * tf.x + s * tf.y));
    }
    if (extOut != nullptr && matExt->transmissionTexId >= 0 &&
        static_cast<uint32_t>(matExt->transmissionTexId) < scene.textureCount) {
        float4 t = SampleTexLodDev(scene, matExt->transmissionTexId, uv.x, uv.y, footprint);
        extOut->transmissionWeight = Clamp(extOut->transmissionWeight * t.x, 0.0f, 1.0f);
    }
}

__device__ inline void ApplyVertexColorModulation(const MaterialEvalQueue::View& q, uint32_t i,
                                                  GpuMaterial* mat, bool isTranslucent) {
    if (q.vcolPacked == nullptr) return;
    uint32_t vp = q.vcolPacked[i];
    if (vp == 0xFFFFFFFFu) return;
    Vec3f vc(static_cast<float>(vp & 0xFFu) * (1.0f / 255.0f),
             static_cast<float>((vp >> 8u) & 0xFFu) * (1.0f / 255.0f),
             static_cast<float>((vp >> 16u) & 0xFFu) * (1.0f / 255.0f));
    mat->albedo *= vc;
    if (isTranslucent) mat->k *= vc;
}

__device__ __noinline__ void
EmitMaterialSurfaceRadiance(const DeviceSceneView& scene, const GpuMaterial& mat,
                            const GpuMaterialExt* matExtPtr, const Vec2f& uv, float footprint,
                            const Vec3f& beta, float betaW, float heroLambda, uint32_t depth,
                            uint32_t pix, FilmBuffer::View film) {
    Vec3f emitCol = matExtPtr->emissionColor * matExtPtr->emissionScale;
    if (mat.emissiveTexId >= 0 && static_cast<uint32_t>(mat.emissiveTexId) < scene.textureCount) {
        float4 t = SampleTexLodDev(scene, mat.emissiveTexId, uv.x, uv.y, footprint);
        emitCol *= Vec3f(t.x, t.y, t.z);
    }
    if (Luminance(emitCol) <= 0.0f) return;
    bool isDirect = (depth == 0u);
    if (heroLambda != 0.0f) {
        float4 le4 = EvalRgbOrSpd4(scene, emitCol, -1, heroLambda);
        float4 contrib4 = Mul4(MakeBeta4(beta, betaW), le4);
        AddFilmRadiance(film, pix, SpectralToLinearRGB4(contrib4, heroLambda), isDirect);
    } else {
        AddFilmRadiance(film, pix, beta * emitCol, isDirect);
    }
}

__device__ __noinline__ void
PopulateRestirGBuffer(PrimaryGBuffer::View restirGb, uint32_t pix, const Point3f& p, float errDist,
                      const Vec3f& wo, const Normal3f& ng, const Normal3f& ns,
                      const GpuMaterial& mat, const Vec3f& beta, float betaW, float heroLambda,
                      float rayTime, uint32_t matId, bool hasTangent, uint32_t dpduOct,
                      bool anisoFrame, bool canDi, bool canGi) {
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

    Vec3f beta(q.betaR[i], q.betaG[i], q.betaB[i]);
    float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
    Vec2f uv(q.uvX[i], q.uvY[i]);
    float rayTime = (q.rayTime != nullptr) ? q.rayTime[i] : 0.0f;
    GpuMaterial mat = scene.materials[matId];
    const GpuMaterialExt* matExtPtr =
        (scene.materialExt != nullptr && (mat.flags & kMatFlagHasExt) != 0u)
            ? &scene.materialExt[matId]
            : nullptr;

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
        if (mat.normalTexId >= 0 || mat.bumpTexId >= 0 ||
            (matExtPtr != nullptr && matExtPtr->coatNormalTexId >= 0)) {
            ApplySurfaceNormalAndBump(scene, mat, matExtPtr, matIdFlags, uv, footprint, ng, dpduOct,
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
        if (matExtPtr != nullptr) {
            ApplyMaterialExtTextures(scene, matExtPtr, uv, footprint, ns, &mat,
                                     hasTangent ? &dpduOct : nullptr, nullptr);
        }
    }
    float heroLambda = (q.heroLambda != nullptr) ? q.heroLambda[i] : 0.0f;
    float4 beta4 = MakeBeta4(beta, betaW);
    if ((mat.flags & kMatFlagProcedural) != 0u && mat.proceduralNodeIdx >= 0 &&
        scene.proceduralNodeCount > 0u) {
        Vec3f procCol =
            EvalProceduralNode(scene.proceduralNodes, scene.proceduralNodeCount,
                               mat.proceduralNodeIdx, p, ns, scene.textures, scene.textureCount);
        mat.albedo *= procCol;
    }
    ApplyVertexColorModulation(q, i, &mat, isTranslucent);
    if ((matIdFlags & kMatFlagFromAreaLight) == 0u && matExtPtr != nullptr &&
        matExtPtr->emissionScale > 0.0f && Luminance(matExtPtr->emissionColor) > 0.0f) {
        EmitMaterialSurfaceRadiance(scene, mat, matExtPtr, uv, footprint, beta, betaW, heroLambda,
                                    depth, pix, film);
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
                                  heroLambda, rayTime, matId, hasTangent, dpduOct,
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
            enteringGlass = (Dot(ng, wo) > 0.0f);
            if ((mat.flags & kMatFlagThinWalled) == 0u) {
                DielectricInterfaceInfo di =
                    (heroLambda != 0.0f)
                        ? ResolveDielectricInterfaceSpectral(
                              mediumStack, matId, enteringGlass, scene.materials,
                              scene.spectralCurves, scene.spectralCurveCount, scene.spdSamples,
                              scene.materialSpectral, scene.materialSpectralCount,
                              fabsf(heroLambda), &isDispersive)
                        : ResolveDielectricInterface(mediumStack, matId, enteringGlass,
                                                     scene.materials);
                if (di.isFalseInterface) {
                    if (static_cast<int>(depth) + 1 < maxDepth) {
                        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, -wo);
                        uint32_t ifaceFlags =
                            kPixelFlagSpecular |
                            (((matIdFlags & kMatFlagPrimaryAov) != 0u) ? kPixelFlagPrimaryAov : 0u);
                        PushNextRay(nextRays, Ray(nextOrig, -wo, kInfinity), beta, ns, 1.0f, pix,
                                    ifaceFlags, di.transmittedStack, nextConeWidth, nextConeSpread,
                                    rayTime, heroLambda, betaW);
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
                etaIOver = 1.0f;
                etaTOver = eLam;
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
                float4 f4 = EvalMaterialBsdfSpectral4<kCategoryMode>(
                    scene, mat, matId, woLocal, wiLocal, heroLambda, 0u, etaIOver, etaTOver,
                    mediumStack, enteringGlass, &bsdfPdf);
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
                                      shadowPix, rayTime, heroLambda, ld4.w);
                    }
                }
            } else if (cosSurf > 0.0f) {
                float bsdfPdf = 0.0f;
                Vec3f f(0.0f);
                if constexpr (kCategoryMode == 0) {
                    f = EvalMatteBSDF(mat, woLocal, wiLocal, &bsdfPdf);
                } else if constexpr (kCategoryMode == 1) {
                    f = EvalGlossyBSDF(mat, woLocal, wiLocal, &bsdfPdf, matExtPtr,
                                       scene.sheenLtcLut);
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
                                      rayTime, heroLambda);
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
        if (alphaGuide > 0.0f) {
            float uBranch = SampleQmc1D(sampleKey, basePair * 2u + 7u,
                                        HashCombine(seed, 0x7F4A7C15u), film.samplerCfg);
            if (uBranch < alphaGuide) {
                float uPick = SampleQmc1D(sampleKey, basePair * 2u + 8u,
                                          HashCombine(seed, 0x94D049BBu), film.samplerCfg);
                float guidePdf = 0.0f;
                wiWorld = SampleGuidingMixtureHemisphere(guidingCells[gSlot], ns, isTranslucent,
                                                         uBsdf, uPick, &guidePdf);
                Vec3f wiLoc = frame.ToLocal(wiWorld);
                if (wiLoc.z > 1e-4f || (isTranslucent && fabsf(wiLoc.z) > 1e-4f)) {
                    float bsdfPdf = 0.0f;
                    Vec3f f = (kCategoryMode == 0) ? EvalMatteBSDF(mat, woLocal, wiLoc, &bsdfPdf)
                                                   : EvalGlossyBSDF(mat, woLocal, wiLoc, &bsdfPdf,
                                                                    matExtPtr, scene.sheenLtcLut);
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
            } else {
                float uChoice = SampleQmc1D(sampleKey, basePair * 2u + 6u,
                                            HashCombine(seed, 0x27D4EB2Du), film.samplerCfg);
                bs = (kCategoryMode == 0) ? SampleMatteBSDF(mat, woLocal, uBsdf, uChoice)
                                          : SampleGlossyBSDF(mat, woLocal, uBsdf, uChoice,
                                                             matExtPtr, scene.sheenLtcLut);
                if (bs.valid && bs.pdf > 1e-6f) {
                    wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
                    float guidePdf = EvalGuidingCellPdfHemisphere(guidingCells[gSlot], ns,
                                                                  isTranslucent, wiWorld);
                    bs.pdf = (1.0f - alphaGuide) * bs.pdf + alphaGuide * guidePdf;
                }
            }
        } else {
            float uChoice = (kCategoryMode == 1 || isTranslucent)
                                ? SampleQmc1D(sampleKey, basePair * 2u + 6u,
                                              HashCombine(seed, 0x27D4EB2Du), film.samplerCfg)
                                : 0.5f;
            bs = (kCategoryMode == 0)
                     ? SampleMatteBSDF(mat, woLocal, uBsdf, uChoice)
                     : SampleGlossyBSDF(mat, woLocal, uBsdf, uChoice, matExtPtr, scene.sheenLtcLut);
            if (bs.valid) wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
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
            scene, mat, matId, woLocal, bs, mediumStack, enteringGlass, isDispersive, etaIOver,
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

    if constexpr (kCategoryMode < 2) {
        if (guidingPaths.cellKey != nullptr && depth < kGuidingMaxTrainDepth &&
            guidingPaths.frameWidth > 0u && guidingPaths.tileW > 0u) {
            uint32_t gx = pix % guidingPaths.frameWidth;
            uint32_t gy = pix / guidingPaths.frameWidth;
            if (gx >= guidingPaths.tileX && gy >= guidingPaths.tileY) {
                uint32_t lx = gx - guidingPaths.tileX;
                uint32_t ly = gy - guidingPaths.tileY;
                uint32_t localPix = ly * guidingPaths.tileW + lx;
                if (lx < guidingPaths.tileW && localPix < guidingPaths.capacity) {
                    uint32_t gKey = 0u;
                    uint32_t gSlotBase = 0u;
                    HashGuidingKeyAndSlot(p, scene.worldBoundsMin, scene.worldBoundsInvDiag, &gKey,
                                          &gSlotBase);
                    float bEnterLum =
                        (heroLambda != 0.0f) ? MeanActive4(beta4, heroLambda) : Luminance(beta);
                    size_t vIdx = static_cast<size_t>(depth) * guidingPaths.capacity + localPix;
                    guidingPaths.cellKey[vIdx] = gKey;
                    guidingPaths.hashBase[vIdx] = gSlotBase;
                    guidingPaths.wiOct[vIdx] = EncodeOctUnit(wiWorld);
                    guidingPaths.betaNextLum[vIdx] = bEnterLum;
                }
            }
        }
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

    Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
    uint32_t nextFlags =
        (bs.isDelta ? kPixelFlagSpecular : 0u) | (handleByRestir ? kPixelFlagRestirHandled : 0u);
    uint64_t outStack = bs.isTransmission ? nextTransmittedStack : mediumStack;
    float outSpread = nextConeSpread + (bs.isDelta ? 0.0f : (mat.roughness * 0.25f));
    float outPrevPdf = bs.pdf;
    if constexpr (kCategoryMode == 2) {
        if (bs.isDelta && enableSmsCaustics && scene.specularPrimCount > 0u && depth >= 1u &&
            (matIdFlags & kMatFlagFromNonSms) == 0u && mat.roughness < 0.05f) {
            outPrevPdf = -1.0f;
        }
    }
    PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(outBeta4), ns, outPrevPdf,
                pix, nextFlags, outStack, nextConeWidth, outSpread, rayTime, heroLambda,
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

__global__ __launch_bounds__(128, 2) void EvalSpecialMaterialsKernel(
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
        float betaW = (q.betaW != nullptr) ? q.betaW[i] : 0.0f;
        float4 beta4 = MakeBeta4(beta, betaW);

        uint32_t basePair = 4u + depth * 8u;
        uint32_t seed = HashCombine(pix, depth * 0x85EBCA6Bu + 0xC2B2AE35u);
        uint32_t sampleKey = ComputeSampleKey(pix, film.activeWidth, sampleIdx, film.samplerCfg);

        for (int mixDepth = 0;
             mixDepth < 4 && static_cast<MaterialType>(mat.type) == MaterialType::kMix;
             ++mixDepth) {
            if (scene.materialExt == nullptr) break;
            GpuMaterialExt mixExt = scene.materialExt[matId];
            float wMix = Clamp(mixExt.mixAmount, 0.0f, 1.0f);
            if (mixExt.mixAmountTexId >= 0 &&
                static_cast<uint32_t>(mixExt.mixAmountTexId) < scene.textureCount) {
                wMix = Clamp(
                    wMix * SampleTexLodDev(scene, mixExt.mixAmountTexId, uv.x, uv.y, footprint).x,
                    0.0f, 1.0f);
            }
            float uMix =
                SampleQmc1D(sampleKey, basePair * 2u + 10u + static_cast<uint32_t>(mixDepth), seed,
                            film.samplerCfg);
            matId = (uMix < wMix) ? mixExt.mixMatId1 : mixExt.mixMatId0;
            mat = scene.materials[matId];
        }

        auto mType = static_cast<MaterialType>(mat.type);
        if (mType == MaterialType::kInterface) {
            if (static_cast<int>(depth) + 1 < maxDepth) {
                Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, -wo);
                uint32_t ifaceFlags =
                    kPixelFlagSpecular |
                    (((matIdFlags & kMatFlagPrimaryAov) != 0u) ? kPixelFlagPrimaryAov : 0u);
                PushNextRay(nextRays, Ray(nextOrig, -wo, kInfinity), beta, ns, 1.0f, pix,
                            ifaceFlags, mediumStack, coneWidth, coneSpread, rayTime, heroLambda,
                            betaW);
            }
            continue;
        }

        const GpuMaterialExt* matExtPtr =
            (scene.materialExt != nullptr && (mat.flags & kMatFlagHasExt) != 0u)
                ? &scene.materialExt[matId]
                : nullptr;
        GpuMaterialExt matExtLoc{};
        if (matExtPtr != nullptr) {
            matExtLoc = *matExtPtr;
        } else {
            InitDefaultMaterialExt(&matExtLoc);
        }

        bool hasTangent = (matIdFlags & kMatFlagHasTangent) != 0u;
        uint32_t dpduOct = hasTangent ? q.dpduOct[i] : 0u;

        if (scene.textureCount > 0u) {
            if (mat.normalTexId >= 0 || mat.bumpTexId >= 0 ||
                (matExtPtr != nullptr && matExtPtr->coatNormalTexId >= 0)) {
                ApplySurfaceNormalAndBump(scene, mat, matExtPtr, matIdFlags, uv, footprint, ng,
                                          dpduOct, &ns);
            }
            if (mat.albedoTexId >= 0 &&
                static_cast<uint32_t>(mat.albedoTexId) < scene.textureCount) {
                float4 t = SampleTexLodDev(scene, mat.albedoTexId, uv.x, uv.y, footprint);
                mat.albedo *= Vec3f(t.x, t.y, t.z);
                if (static_cast<MaterialType>(mat.type) == MaterialType::kTranslucent) {
                    mat.k *= Vec3f(t.x, t.y, t.z);
                }
            }
            if (mat.specularTexId >= 0 &&
                static_cast<uint32_t>(mat.specularTexId) < scene.textureCount) {
                float4 t = SampleTexLodDev(scene, mat.specularTexId, uv.x, uv.y, footprint);
                mat.specular *= Vec3f(t.x, t.y, t.z);
            }
            if (mat.roughMetalTexId >= 0 &&
                static_cast<uint32_t>(mat.roughMetalTexId) < scene.textureCount) {
                float4 rm = SampleTexLodDev(scene, mat.roughMetalTexId, uv.x, uv.y, footprint);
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
                if ((mat.flags & kMatFlagTransmissionTex) != 0u) {
                    float trTex = SampleTexLodDev(scene, mat.extraTexId, uv.x, uv.y, footprint).x;
                    if (static_cast<MaterialType>(mat.type) == MaterialType::kPrincipled) {
                        matExtLoc.transmissionWeight =
                            Clamp(matExtLoc.transmissionWeight * trTex, 0.0f, 1.0f);
                    } else {
                        mat.albedo *= trTex;
                    }
                } else if ((mat.flags & kMatFlagClearcoatTex) != 0u) {
                    float ccTex = SampleTexLodDev(scene, mat.extraTexId, uv.x, uv.y, footprint).x;
                    mat.clearcoat = Clamp(mat.clearcoat * ccTex, 0.0f, 1.0f);
                }
            }
            if (matExtPtr != nullptr) {
                ApplyMaterialExtTextures(scene, matExtPtr, uv, footprint, ns, &mat,
                                         hasTangent ? &dpduOct : nullptr, &matExtLoc);
            }
        }
        if ((mat.flags & kMatFlagProcedural) != 0u && mat.proceduralNodeIdx >= 0 &&
            scene.proceduralNodeCount > 0u) {
            Vec3f procCol = EvalProceduralNode(scene.proceduralNodes, scene.proceduralNodeCount,
                                               mat.proceduralNodeIdx, p, ns, scene.textures,
                                               scene.textureCount);
            mat.albedo *= procCol;
        }
        ApplyVertexColorModulation(q, i, &mat, mType == MaterialType::kTranslucent);
        if ((matIdFlags & kMatFlagFromAreaLight) == 0u && matExtPtr != nullptr &&
            matExtPtr->emissionScale > 0.0f && Luminance(matExtPtr->emissionColor) > 0.0f) {
            EmitMaterialSurfaceRadiance(scene, mat, matExtPtr, uv, footprint, beta, betaW,
                                        heroLambda, depth, pix, film);
        }

        if ((matIdFlags & kMatFlagPrimaryAov) != 0u) {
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

        bool isTransDielectric =
            (mType == MaterialType::kGlass) ||
            (mType == MaterialType::kPrincipled && matExtLoc.transmissionWeight > 1e-5f);
        bool enteringGlass = true;
        bool isDispersive = false;
        uint64_t nextTransmittedStack = mediumStack;
        float etaIOver = -1.0f;
        float etaTOver = -1.0f;

        if (!isTransDielectric) {
            if ((mat.flags & kMatFlagSingleSided) != 0u && mType != MaterialType::kTranslucent &&
                mType != MaterialType::kSubsurface && Dot(ng, wo) < 0.0f) {
                continue;
            }
            if (Dot(ng, wo) < 0.0f) ng = -ng;
            if (Dot(ns, wo) < 0.0f) ns = -ns;
        } else {
            if (Dot(ng, ns) < 0.0f) ns = -ns;
            enteringGlass = (Dot(ng, wo) > 0.0f);
            if ((mat.flags & kMatFlagThinWalled) == 0u) {
                DielectricInterfaceInfo di =
                    (heroLambda != 0.0f)
                        ? ResolveDielectricInterfaceSpectral(
                              mediumStack, matId, enteringGlass, scene.materials,
                              scene.spectralCurves, scene.spectralCurveCount, scene.spdSamples,
                              scene.materialSpectral, scene.materialSpectralCount,
                              fabsf(heroLambda), &isDispersive)
                        : ResolveDielectricInterface(mediumStack, matId, enteringGlass,
                                                     scene.materials);
                if (di.isFalseInterface) {
                    if (static_cast<int>(depth) + 1 < maxDepth) {
                        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, -wo);
                        uint32_t ifaceFlags =
                            kPixelFlagSpecular |
                            (((matIdFlags & kMatFlagPrimaryAov) != 0u) ? kPixelFlagPrimaryAov : 0u);
                        PushNextRay(nextRays, Ray(nextOrig, -wo, kInfinity), beta, ns, 1.0f, pix,
                                    ifaceFlags, di.transmittedStack, coneWidth, coneSpread, rayTime,
                                    heroLambda, betaW);
                    }
                    continue;
                }
                etaIOver = di.etaI;
                etaTOver = di.etaT;
                nextTransmittedStack = di.transmittedStack;
            }
        }

        Frame frame =
            hasTangent ? Frame::FromZAndTangent(ns, DecodeOctUnit(dpduOct)) : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);

        // NEE for Hair, Layered, Uber-Principled, & Mix-resolved materials
        bool hasArea = (scene.lightCount > 0u);
        bool hasEnv = scene.envMap.valid;
        bool hasPunctual = (scene.punctualLightCount > 0u);
        bool isSmoothGlass =
            isTransDielectric && (mat.roughness < 0.005f && mat.roughnessV < 0.005f) &&
            (mType == MaterialType::kGlass || matExtLoc.transmissionWeight >= 0.999f);
        if (mType != MaterialType::kSubsurface && mType != MaterialType::kMirror &&
            !isSmoothGlass && (hasArea || hasEnv || hasPunctual)) {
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
                Normal3f nRef = isTransDielectric ? FaceForward(ns, wo) : ns;
                Point3f bvhOrig = OffsetRayOriginDist(p, errDist, ng, nRef);
                bool twoSidedCull = (mType != MaterialType::kHair) && !isTransDielectric &&
                                    (mType != MaterialType::kTranslucent);
                LightSampleResult ls =
                    SampleLightBVH(scene.lightNodes, scene.lights, scene.lightNodeCount, bvhOrig,
                                   nRef, twoSidedCull, uArea, uLightPos);
                float lightPdf = ls.areaPdf * pArea;
                if (ls.valid && lightPdf > 1e-6f) {
                    Vec3f toLight = ls.lightPoint - bvhOrig;
                    float dist = Length(toLight);
                    if (dist > 1e-4f) {
                        shadowOrig = OffsetRayOriginDist(p, errDist, ng, toLight / dist);
                        Vec3f seg = ls.lightPoint - shadowOrig;
                        float segLen = Length(seg);
                        if (segLen > 1e-4f) {
                            Vec3f rad = ls.radiance;
                            if (ls.emissiveTexId >= 0 &&
                                static_cast<uint32_t>(ls.emissiveTexId) < scene.textureCount) {
                                float4 emTex = tex2D<float4>(scene.textures[ls.emissiveTexId],
                                                             ls.uv.x, ls.uv.y);
                                rad *= Vec3f(emTex.x, emTex.y, emTex.z);
                            }
                            if (Luminance(rad) > 0.0f || scene.lights[ls.lightIdx].spdId >= 0) {
                                neeValid = true;
                                neeWi = seg / segLen;
                                neeRad = rad;
                                neeSpdId = scene.lights[ls.lightIdx].spdId;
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
                if (pIdx >= scene.punctualLightCount) pIdx = scene.punctualLightCount - 1u;
                PunctualSampleResult ps =
                    SamplePunctualLightDist(scene.punctualLights[pIdx], p, errDist, ng, uLightPos,
                                            scene.textures, scene.textureCount);
                if (ps.valid) {
                    neeValid = true;
                    neeIsDelta = true;
                    neeWi = ps.wi;
                    neeRad = ps.radiance;
                    neeSpdId = scene.punctualLights[pIdx].spdId;
                    neePdf = (pPunct / static_cast<float>(scene.punctualLightCount)) *
                             fmaxf(ps.pdf, 1e-8f);
                    neeTMax = ps.tMax;
                    shadowOrig = ps.shadowOrig;
                }
            }

            if (neeValid) {
                Vec3f wiLocal = frame.ToLocal(neeWi);
                float cosSurf = fabsf(Dot(ns, neeWi));
                float stTerm = (!isTransDielectric && mType != MaterialType::kHair &&
                                mType != MaterialType::kTranslucent && Dot(ns, neeWi) > 0.0f)
                                   ? ShadowTerminatorTerm(ng, ns, neeWi)
                                   : 1.0f;
                if (heroLambda != 0.0f && cosSurf > 0.0f) {
                    float bsdfPdf = 0.0f;
                    float4 f4 = EvalMaterialBsdfSpectral4<-1>(
                        scene, mat, matId, woLocal, wiLocal, heroLambda, seed, etaIOver, etaTOver,
                        mediumStack, enteringGlass, &bsdfPdf, &matExtLoc);
                    if ((neeIsDelta || bsdfPdf > 1e-6f) && MaxComponent4(f4) > 0.0f) {
                        float misW = neeIsDelta ? 1.0f : PowerHeuristic(1, neePdf, 1, bsdfPdf);
                        float4 rad4 = EvalRgbOrSpd4(scene, neeRad, neeSpdId, heroLambda);
                        float4 ld4 =
                            Scale4(Mul4(Mul4(beta4, f4), rad4), cosSurf * stTerm * misW / neePdf);
                        if (depth > 0u) ld4 = ClampRadiance4(ld4, indirectClamp);
                        if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
                            uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                            PushShadowRay(shadowQ, Ray(shadowOrig, neeWi, neeTMax), BetaVec3(ld4),
                                          shadowPix, rayTime, heroLambda, ld4.w);
                        }
                    }
                } else if (cosSurf > 0.0f) {
                    float bsdfPdf = 0.0f;
                    Vec3f f(0.0f);
                    if (mType == MaterialType::kHair) {
                        f = EvalHairBSDF(mat, woLocal, wiLocal, &bsdfPdf);
                    } else if (mType == MaterialType::kLayered) {
                        f = EvalLayeredBSDF(mat, scene.materials, woLocal, wiLocal, seed, &bsdfPdf);
                    } else if (mType == MaterialType::kPrincipled) {
                        f = EvalPrincipledUberBSDF(mat, matExtLoc, woLocal, wiLocal, &bsdfPdf,
                                                   etaIOver, etaTOver, scene.dielectricELut,
                                                   scene.dielectricEAvgLut, scene.sheenLtcLut);
                    } else {
                        f = EvalBSDF(mat, woLocal, wiLocal, &bsdfPdf, &matExtLoc,
                                     scene.dielectricELut, scene.dielectricEAvgLut,
                                     scene.sheenLtcLut);
                    }
                    if ((neeIsDelta || bsdfPdf > 1e-6f) && Luminance(f) > 0.0f) {
                        float misW = neeIsDelta ? 1.0f : PowerHeuristic(1, neePdf, 1, bsdfPdf);
                        Vec3f ld = beta * f * neeRad * (cosSurf * stTerm * misW / neePdf);
                        if (depth > 0u) ld = ClampRadiance(ld, indirectClamp);
                        if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                            uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                            PushShadowRay(shadowQ, Ray(shadowOrig, neeWi, neeTMax), ld, shadowPix,
                                          rayTime, heroLambda);
                        }
                    }
                }
            }
        }

        if (static_cast<int>(depth) + 1 >= maxDepth) continue;

        Vec2f uBsdf = SampleQmc2D(sampleKey, basePair + 2u, seed, film.samplerCfg);
        float uChoice = SampleQmc1D(sampleKey, basePair * 2u + 6u, HashCombine(seed, 0x27D4EB2Du),
                                    film.samplerCfg);

        if (mType == MaterialType::kSubsurface) {
            float F = FresnelDielectric(fabsf(woLocal.z), 1.0f, mat.eta);
            if (uChoice < F) {
                Vec3f wiLocal(-woLocal.x, -woLocal.y, woLocal.z);
                Vec3f wiWorld = Normalize(frame.ToWorld(wiLocal));
                Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
                PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), beta, ns, 1.0f, pix,
                            kPixelFlagSpecular, mediumStack, coneWidth, coneSpread, rayTime,
                            heroLambda, betaW);
            } else {
                Vec3f wiLocal;
                if (Refract(woLocal, Normal3f(0.0f, 0.0f, 1.0f), 1.0f / mat.eta, &wiLocal)) {
                    Vec3f wiWorld = Normalize(frame.ToWorld(wiLocal));
                    Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
                    uint64_t nextStack = PushMediumPriority(
                        mediumStack, static_cast<uint16_t>(matId), scene.materials);
                    PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), beta, ns, 1.0f, pix,
                                kPixelFlagSubsurface, nextStack, coneWidth, coneSpread, rayTime,
                                heroLambda, betaW);
                }
            }
            continue;
        }

        BSDFSample bs{};
        if (mType == MaterialType::kHair) {
            bs = SampleHairBSDF(mat, woLocal, uBsdf, uChoice);
        } else if (mType == MaterialType::kLayered) {
            bs = SampleLayeredBSDF(mat, scene.materials, woLocal, uBsdf, uChoice, seed);
        } else if (mType == MaterialType::kPrincipled) {
            bs = SamplePrincipledUberBSDF(mat, matExtLoc, woLocal, uBsdf, uChoice, etaIOver,
                                          etaTOver, scene.dielectricELut, scene.dielectricEAvgLut,
                                          scene.sheenLtcLut);
        } else if (static_cast<MaterialCategory>(mat.category) == MaterialCategory::kGlassMirror) {
            bs = SampleGlassMirrorBSDF(mat, woLocal, uBsdf, uChoice, etaIOver, etaTOver,
                                       scene.dielectricELut, scene.dielectricEAvgLut);
        } else {
            bs = SampleBSDF(mat, woLocal, uBsdf, uChoice, &matExtLoc, scene.dielectricELut,
                            scene.dielectricEAvgLut, scene.sheenLtcLut);
        }
        if (!bs.valid || bs.pdf <= 1e-6f) continue;

        Vec3f wiWorld = Normalize(frame.ToWorld(bs.wiLocal));
        float cosTerm = bs.isDelta ? fabsf(bs.wiLocal.z) : fabsf(Dot(ns, wiWorld));
        float4 newBeta4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (heroLambda != 0.0f) {
            bool termSec = false;
            float4 w4 = EvalSampledBsdfWeight4<-1>(scene, mat, matId, woLocal, bs, mediumStack,
                                                   enteringGlass, isDispersive, etaIOver, etaTOver,
                                                   heroLambda, seed, &termSec, &matExtLoc);
            newBeta4 = Mul4(beta4, w4);
            if (termSec && heroLambda > 0.0f) {
                heroLambda = -heroLambda;
                newBeta4 = TerminateSecondary4(newBeta4);
            }
        } else {
            Vec3f nb = beta * bs.f * (cosTerm / bs.pdf);
            newBeta4 = make_float4(nb.x, nb.y, nb.z, 0.0f);
        }
        if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 0.0f) continue;

        if (static_cast<int>(depth) >= rrStartDepth) {
            float qProb = fminf(0.95f, MaxComponent4(newBeta4));
            float uRR = SampleQmc1D(sampleKey, basePair * 2u + 8u, HashCombine(seed, 0x165667B1u),
                                    film.samplerCfg);
            if (uRR >= qProb) continue;
            newBeta4 = Scale4(newBeta4, 1.0f / fmaxf(qProb, 1e-4f));
        }

        Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
        uint64_t outStack = bs.isTransmission ? nextTransmittedStack : mediumStack;
        PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(newBeta4), ns, bs.pdf,
                    pix, bs.isDelta ? kPixelFlagSpecular : 0u, outStack, coneWidth,
                    coneSpread + (bs.isDelta ? 0.0f : mat.roughness * 0.25f), rayTime, heroLambda,
                    newBeta4.w);
    }
}

__global__ __launch_bounds__(128, 4) void StepSubsurfaceKernel(
    DeviceSceneView scene, SubsurfaceWalkQueue::View sq, uint32_t depth, uint32_t sampleIdx,
    int maxDepth, int rrStartDepth, float indirectClamp, RayQueue::View nextRays,
    ShadowRayQueue::View shadowQ, uint32_t frameWidth, uint32_t samplerCfg) {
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
        float betaW = (sq.betaW != nullptr) ? sq.betaW[i] : 0.0f;
        float4 beta4 = MakeBeta4(beta, betaW);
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

        float4 sigmaT4 = make_float4(sigmaT.x, sigmaT.y, sigmaT.z, 0.0f);
        float4 sigmaS4 = make_float4(sigmaS.x, sigmaS.y, sigmaS.z, 0.0f);
        if (heroLambda != 0.0f) {
            float4 alb4 = EvalRgbOrSpd4(scene, mat.albedo, -1, heroLambda);
            float4 mfp4 = EvalRgbOrSpd4(scene, mfp, -1, heroLambda);
            sigmaT4 = make_float4(1.0f / fmaxf(1e-4f, mfp4.x),
                                  (heroLambda < 0.0f) ? 0.0f : (1.0f / fmaxf(1e-4f, mfp4.y)),
                                  (heroLambda < 0.0f) ? 0.0f : (1.0f / fmaxf(1e-4f, mfp4.z)),
                                  (heroLambda < 0.0f) ? 0.0f : (1.0f / fmaxf(1e-4f, mfp4.w)));
            float4 a4 =
                make_float4(invertAlbedo(alb4.x), (heroLambda < 0.0f) ? 0.0f : invertAlbedo(alb4.y),
                            (heroLambda < 0.0f) ? 0.0f : invertAlbedo(alb4.z),
                            (heroLambda < 0.0f) ? 0.0f : invertAlbedo(alb4.w));
            sigmaS4 = Mul4(a4, sigmaT4);
        }

        uint32_t seed = HashCombine(pix, depth * 0x9E3779B9u + 0x517CC1B7u);
        uint32_t sampleKey = ComputeSampleKey(pix, frameWidth, sampleIdx, samplerCfg);
        uint32_t sssPair = 4u + depth * 8u;
        uint32_t sssBase = sssPair * 2u;
        float uChan = SampleQmc1D(sampleKey, sssBase + 9u, seed, samplerCfg);
        float uDist = SampleQmc1D(sampleKey, sssBase + 10u, seed, samplerCfg);
        float uExitF =
            SampleQmc1D(sampleKey, sssBase + 12u, HashCombine(seed, 0x27D4EB2Du), samplerCfg);
        Vec2f uNeeDir =
            SampleQmc2D(sampleKey, sssPair + 0u, HashCombine(seed, 0xA24BAED4u), samplerCfg);
        Vec2f uBounceDir =
            SampleQmc2D(sampleKey, sssPair + 2u, HashCombine(seed, 0x7F4A7C15u), samplerCfg);

        float sigChan = 1e-5f;
        if (heroLambda == 0.0f) {
            sigChan = (uChan < 0.333333f) ? sigmaT.x : ((uChan < 0.666667f) ? sigmaT.y : sigmaT.z);
        } else if (heroLambda < 0.0f) {
            sigChan = sigmaT4.x;
        } else {
            sigChan =
                (uChan < 0.25f)
                    ? sigmaT4.x
                    : ((uChan < 0.50f) ? sigmaT4.y : ((uChan < 0.75f) ? sigmaT4.z : sigmaT4.w));
        }
        float ts = -logf(fmaxf(1e-6f, 1.0f - uDist)) / fmaxf(1e-5f, sigChan);

        if (ts < hitT) {
            Point3f pWalk = p + wo * (hitT - ts);
            float4 newBeta4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (heroLambda != 0.0f) {
                float4 tr4 = make_float4(expf(-sigmaT4.x * ts),
                                         (heroLambda < 0.0f) ? 0.0f : expf(-sigmaT4.y * ts),
                                         (heroLambda < 0.0f) ? 0.0f : expf(-sigmaT4.z * ts),
                                         (heroLambda < 0.0f) ? 0.0f : expf(-sigmaT4.w * ts));
                float avgPdf = (heroLambda < 0.0f)
                                   ? (sigmaT4.x * tr4.x)
                                   : (0.25f * (sigmaT4.x * tr4.x + sigmaT4.y * tr4.y +
                                               sigmaT4.z * tr4.z + sigmaT4.w * tr4.w));
                newBeta4 = Scale4(Mul4(beta4, Mul4(sigmaS4, tr4)), 1.0f / fmaxf(1e-8f, avgPdf));
            } else {
                Vec3f tr(expf(-sigmaT.x * ts), expf(-sigmaT.y * ts), expf(-sigmaT.z * ts));
                float avgPdf =
                    (sigmaT.x * tr.x + sigmaT.y * tr.y + sigmaT.z * tr.z) * (1.0f / 3.0f);
                Vec3f nb = beta * (sigmaS * tr / fmaxf(1e-8f, avgPdf));
                newBeta4 = make_float4(nb.x, nb.y, nb.z, 0.0f);
            }
            if (!IsFinite4(newBeta4) || MaxComponent4(newBeta4) <= 0.0f) continue;

            if (static_cast<int>(depth) >= rrStartDepth) {
                float qProb = fminf(0.95f, MaxComponent4(newBeta4));
                float uRR = SampleQmc1D(sampleKey, sssBase + 11u, HashCombine(seed, 0x165667B1u),
                                        samplerCfg);
                if (uRR >= qProb) continue;
                newBeta4 = Scale4(newBeta4, 1.0f / fmaxf(qProb, 1e-4f));
            }

            Vec3f wiWorld = SampleHenyeyGreenstein(-wo, mat.sssAnisotropy, uBounceDir, nullptr);
            PushNextRay(nextRays, Ray(pWalk, wiWorld, kInfinity), BetaVec3(newBeta4), ns, 1.0f, pix,
                        kPixelFlagSubsurface, mediumStack, sq.coneWidth[i], sq.coneSpread[i],
                        rayTime, heroLambda, newBeta4.w);
        } else {
            float4 exitBeta4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (heroLambda != 0.0f) {
                float4 tr4 = make_float4(expf(-sigmaT4.x * hitT),
                                         (heroLambda < 0.0f) ? 0.0f : expf(-sigmaT4.y * hitT),
                                         (heroLambda < 0.0f) ? 0.0f : expf(-sigmaT4.z * hitT),
                                         (heroLambda < 0.0f) ? 0.0f : expf(-sigmaT4.w * hitT));
                float avgTr =
                    (heroLambda < 0.0f) ? tr4.x : (0.25f * (tr4.x + tr4.y + tr4.z + tr4.w));
                exitBeta4 = Scale4(Mul4(beta4, tr4), 1.0f / fmaxf(1e-8f, avgTr));
            } else {
                Vec3f tr(expf(-sigmaT.x * hitT), expf(-sigmaT.y * hitT), expf(-sigmaT.z * hitT));
                float avgTr = (tr.x + tr.y + tr.z) * (1.0f / 3.0f);
                Vec3f eb = beta * (tr / fmaxf(1e-8f, avgTr));
                exitBeta4 = make_float4(eb.x, eb.y, eb.z, 0.0f);
            }
            if (!IsFinite4(exitBeta4) || MaxComponent4(exitBeta4) <= 0.0f) continue;

            Normal3f nOut = (Dot(ng, wo) < 0.0f) ? -ng : ng;
            Normal3f nsOut = (Dot(ns, nOut) < 0.0f) ? -ns : ns;
            float cosO = fabsf(Dot(nsOut, wo));
            float F = FresnelDielectric(cosO, mat.eta, 1.0f);

            if (uExitF < F) {
                Vec3f wiWorld = Normalize(Reflect(wo, nsOut));
                Point3f nextOrig = OffsetRayOriginDist(p, errDist, ng, wiWorld);
                PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(exitBeta4), nsOut,
                            1.0f, pix, kPixelFlagSubsurface, mediumStack, sq.coneWidth[i],
                            sq.coneSpread[i], rayTime, heroLambda, exitBeta4.w);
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
                    float uPick = SampleQmc1D(sampleKey, sssBase + 2u,
                                              HashCombine(seed, 0x9E3779B9u), samplerCfg);

                    bool neeValid = false;
                    bool neeIsDelta = false;
                    Vec3f neeWi(0.0f);
                    Vec3f neeRad(0.0f);
                    int32_t neeSpdId = -1;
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
                                    neeSpdId = scene.lights[ls.lightIdx].spdId;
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
                            neeSpdId = scene.punctualLights[pIdx].spdId;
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
                            float scalarW = kInvPi * cosSurf * misW / neePdf;
                            float4 ld4 =
                                (heroLambda != 0.0f)
                                    ? Scale4(Mul4(exitBeta4, EvalRgbOrSpd4(scene, neeRad, neeSpdId,
                                                                           heroLambda)),
                                             scalarW)
                                    : Scale4(MakeBeta4(BetaVec3(exitBeta4) * neeRad, 0.0f),
                                             scalarW);
                            if (depth > 0u) ld4 = ClampRadiance4(ld4, indirectClamp);
                            if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
                                uint32_t shadowPix =
                                    (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                                PushShadowRay(shadowQ, Ray(shadowOrig, neeWi, neeTMax),
                                              BetaVec3(ld4), shadowPix, rayTime, heroLambda, ld4.w);
                            }
                        }
                    }
                }

                Vec3f wiLocal = SampleCosineHemisphere(uBounceDir);
                Vec3f wiWorld = Normalize(frame.ToWorld(wiLocal));
                Point3f nextOrig = OffsetRayOriginDist(p, errDist, ngSurf, wiWorld);
                PushNextRay(nextRays, Ray(nextOrig, wiWorld, kInfinity), BetaVec3(exitBeta4), nSurf,
                            CosineHemispherePdf(wiLocal.z), pix, 0u, outStack, sq.coneWidth[i],
                            sq.coneSpread[i] + 0.15f, rayTime, heroLambda, exitBeta4.w);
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
    bool hasArea = (scene.lightCount > 0u && scene.lightNodes != nullptr);
    bool hasEnv = scene.envMap.valid;
    bool hasPunctual = (scene.punctualLightCount > 0u && scene.punctualLights != nullptr);
    if (!hasArea && !hasEnv && !hasPunctual) return;

    uint32_t basePair = 4u + depth * 8u;
    Vec2f uLightPos = SampleQmc2D(sampleKey, basePair, seed, samplerCfg);
    float uLightPick = SampleQmc1D(sampleKey, basePair * 2u + 2u, seed, samplerCfg);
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
            neeSpdId = scene.punctualLights[pIdx].spdId;
            neePdf = (pPunct / static_cast<float>(scene.punctualLightCount)) * fmaxf(ps.pdf, 1e-8f);
            neeTMax = ps.tMax;
        }
    }

    if (neeValid) {
        float phase = EvalHenyeyGreenstein(Dot(wo, neeWi), g);
        if (phase > 0.0f) {
            float misWeight = neeIsDelta ? 1.0f : PowerHeuristic(1, neePdf, 1, phase);
            float scalarW = phase * misWeight / neePdf;
            if (heroLambda != 0.0f) {
                float4 rad4 = EvalRgbOrSpd4(scene, neeRad, neeSpdId, heroLambda);
                if (neeSpdId >= 0 && neeHasTex) {
                    rad4 = Mul4(rad4, EvalRgbOrSpd4(scene, neeTexScale, -1, heroLambda));
                }
                float4 ld4 = Scale4(Mul4(beta4, rad4), scalarW);
                if (depth > 0u) ld4 = ClampRadiance4(ld4, indirectClamp);
                if (IsFinite4(ld4) && MeanActive4(ld4, heroLambda) > 0.0f) {
                    uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                    PushShadowRay(shadowQ, Ray(p, neeWi, neeTMax), BetaVec3(ld4), shadowPix,
                                  rayTime, heroLambda, ld4.w);
                }
            } else {
                Vec3f ld = BetaVec3(beta4) * neeRad * scalarW;
                if (depth > 0u) ld = ClampRadiance(ld, indirectClamp);
                if (IsFinite(ld) && Luminance(ld) > 0.0f) {
                    uint32_t shadowPix = (depth == 0u) ? (pix | kShadowFlagDirect) : pix;
                    PushShadowRay(shadowQ, Ray(p, neeWi, neeTMax), ld, shadowPix, rayTime,
                                  heroLambda);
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
        if (triIdx == 0xFFFFFFFFu) {
            PushMissItem(missQ, ray.d, BetaVec3(beta4), prevPdf, rayFlags, pix, heroLambda,
                         beta4.w);
        } else {
            Vec3f pErr(mediumQ.errX[i], mediumQ.errY[i], mediumQ.errZ[i]);
            ProcessClosestHitSurface<kTwoLevel>(
                scene, ray, prevNOct, prevPdf, rayFlags, BetaVec3(beta4), pix, depth, triIdx,
                mediumQ.instIdx[i], hitT, mediumQ.b1[i], mediumQ.b2[i], pErr, mediumStack,
                coneWidth, coneSpread, lightQ, matteQ, glossyQ, glassMirrorQ, specialMatQ, sssWalkQ,
                film, rayTime, heroLambda, beta4.w);
        }
    }
}

__global__ __launch_bounds__(128, 3) void SampleMediumFlatKernel(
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

__global__ __launch_bounds__(128, 3) void SampleMediumTLASKernel(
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
        giCur.valid[pix] = 0u;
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
    Point3f p(pe.x, pe.y, pe.z);
    float errDist = pe.w;
    uint4 of = gb.octFrames[pix];
    Normal3f ng = DecodeOctUnit(of.x);
    Normal3f ns = DecodeOctUnit(of.y);
    Vec3f wo = DecodeOctUnit(of.z);
    if (Dot(ng, wo) < 0.0f) ng = -ng;
    if (Dot(ns, wo) < 0.0f) ns = -ns;
    float rayTime = gb.metalCoatTime[pix].w;

    bool hasArea = (scene.lightCount > 0u);
    bool hasEnv = scene.envMap.valid;
    bool hasPunctual = (scene.punctualLightCount > 0u);
    float pCat = LightCategoryProbRestir(scene);
    float pEnv = hasEnv ? pCat : 0.0f;
    float pArea = hasArea ? pCat : 0.0f;
    float pPunct = hasPunctual ? pCat : 0.0f;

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

        if (hasEnv && uPick < pEnv) {
            EnvMapSample es = SampleEnvMapDir(scene.envMap, u2);
            if (es.valid && es.pdf > 1e-8f) {
                candLight = PackRestirLight(kRestirLightEnv, 0u);
                candUV = EncodeOctUnitFloat2(es.wi);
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
                candUV = make_float2(bary.x, bary.y);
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
            candUV = make_float2(u2.x, u2.y);
            srcPdf = pPunct / static_cast<float>(scene.punctualLightCount);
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
    Normal3f curNg = DecodeOctUnit(gb.octFrames[pix].x);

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
            Normal3f prevNg = DecodeOctUnit(prevGb.octFrames[prevPix].x);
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
    Normal3f cNg = DecodeOctUnit(gb.octFrames[pix].x);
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
            Normal3f nNg = DecodeOctUnit(gb.octFrames[nPix].x);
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
                ld4 = Mul4(ld4, EvaluateMediaTransmittance4(scene, Ray(sOrig, wi, tMax), alphaHash,
                                                            heroLambda));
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
        if (pix >= gi.capacity || gi.valid[pix] != 1u) continue;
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
        Normal3f ns = FaceForward(DecodeOctUnit(q.nsOct[i]), DecodeOctUnit(q.woOct[i]));
        gi.xsPad[pix] = make_float4(q.px[i], q.py[i], q.pz[i], sampleLambda);
        gi.nsOct[pix] = EncodeOctUnit(ns);
        gi.valid[pix] = 2u;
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
            gi.valid[pix] = 0u;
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

    if (gi.valid[pix] == 2u) {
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
            gi.valid[pix] = 2u;
        } else {
            gi.loW[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            gi.targetPdf[pix] = 0.0f;
            gi.M[pix] = 1u;
            gi.valid[pix] = 1u;
        }
        return;
    }

    if (gi.valid[pix] == 1u) {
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
        gi.valid[pix] = 1u;
        return;
    }

    gi.valid[pix] = 0u;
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
    if ((gbV & kGbFlagGiValid) == 0u || (gbV & kGbFlagConverged) != 0u || curRes.valid[pix] == 0u) {
        neighborPix[lIdx] = 0xFFFFFFFFu;
        visMaskOut[lIdx] = 0u;
        return;
    }

    float4 pe = gb.posErr[pix];
    Point3f xv(pe.x, pe.y, pe.z);
    Normal3f curNg = DecodeOctUnit(gb.octFrames[pix].x);
    float curRough = gb.albedoRoughU[pix].w;
    float curMetal = gb.metalCoatTime[pix].x;

    uint32_t prevPix = 0u;
    bool usedDynMotion = false;
    bool prevValid =
        ReprojectRestirPixel(curCam, prevCam, xv, pix, width, height, linearMotion, objMotionX,
                             objMotionY, hitSamples, &prevPix, &usedDynMotion);
    if (prevValid) {
        if ((prevGb.valid[prevPix] & kGbFlagGiValid) == 0u || prevRes.valid[prevPix] == 0u) {
            prevValid = false;
        } else {
            Normal3f prevNg = DecodeOctUnit(prevGb.octFrames[prevPix].x);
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

    if (curRes.valid[pix] == 2u && curRes.loW[pix].w > 0.0f && curRes.targetPdf[pix] > 0.0f) {
        float4 xpC = curRes.xsPad[pix];
        Point3f xsC(xpC.x, xpC.y, xpC.z);
        Normal3f nsC = DecodeOctUnit(curRes.nsOct[pix]);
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

    if (prevRes.valid[prevPix] == 2u && prevRes.loW[prevPix].w > 0.0f &&
        prevRes.targetPdf[prevPix] > 0.0f) {
        float4 xpP = prevRes.xsPad[prevPix];
        Point3f xsP(xpP.x, xpP.y, xpP.z);
        Normal3f nsP = DecodeOctUnit(prevRes.nsOct[prevPix]);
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
    if ((gbV & kGbFlagGiValid) == 0u || curRes.valid[pix] == 0u) {
        outRes.valid[pix] = 0u;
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

    float curTarget = (curRes.valid[pix] == 2u) ? curRes.targetPdf[pix] : 0.0f;
    float curW = (curRes.valid[pix] == 2u) ? curRes.loW[pix].w : 0.0f;
    float prevTarget = (prevRes.valid[qPix] == 2u) ? prevRes.targetPdf[qPix] : 0.0f;
    float prevW = (prevRes.valid[qPix] == 2u) ? prevRes.loW[qPix].w : 0.0f;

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
        Normal3f nsC = DecodeOctUnit(curRes.nsOct[pix]);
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
        Normal3f nsP = DecodeOctUnit(prevRes.nsOct[qPix]);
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
        outRes.valid[pix] = 1u;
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
    outRes.valid[pix] = 2u;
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
    if ((gbV & kGbFlagGiValid) == 0u || (gbV & kGbFlagConverged) != 0u || inRes.valid[pix] == 0u) {
        visMaskOut[lIdx] = 0u;
        return;
    }

    float4 cPe = gb.posErr[pix];
    Point3f xv(cPe.x, cPe.y, cPe.z);
    Normal3f cNg = DecodeOctUnit(gb.octFrames[pix].x);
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

    bool hasCenterSample =
        (inRes.valid[pix] == 2u && inRes.loW[pix].w > 0.0f && inRes.targetPdf[pix] > 0.0f);
    float4 xpC = inRes.xsPad[pix];
    Point3f xsC(xpC.x, xpC.y, xpC.z);
    Normal3f nsC = DecodeOctUnit(inRes.nsOct[pix]);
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
                      (inRes.valid[qPix] >= 1u);
        Point3f xvQ(0.0f);
        if (accept) {
            float4 nPe = gb.posErr[qPix];
            xvQ = Point3f(nPe.x, nPe.y, nPe.z);
            Normal3f nNg = DecodeOctUnit(gb.octFrames[qPix].x);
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
        if (inRes.valid[qPix] == 2u && inRes.loW[qPix].w > 0.0f && inRes.targetPdf[qPix] > 0.0f &&
            inRes.M[qPix] > 0u) {
            float4 xpQ = inRes.xsPad[qPix];
            Point3f xsQ(xpQ.x, xpQ.y, xpQ.z);
            Normal3f nsQ = DecodeOctUnit(inRes.nsOct[qPix]);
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
    if ((gbV & kGbFlagGiValid) == 0u || inRes.valid[pix] == 0u) {
        outRes.valid[pix] = 0u;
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

    bool hasCenter =
        (inRes.valid[pix] == 2u && inRes.loW[pix].w > 0.0f && inRes.targetPdf[pix] > 0.0f);
    float curTarget = hasCenter ? inRes.targetPdf[pix] : 0.0f;
    float curW = hasCenter ? inRes.loW[pix].w : 0.0f;

    float4 cPe = gb.posErr[pix];
    Point3f xv(cPe.x, cPe.y, cPe.z);
    float4 xpC = inRes.xsPad[pix];
    Point3f xsC(xpC.x, xpC.y, xpC.z);
    Normal3f nsC = DecodeOctUnit(inRes.nsOct[pix]);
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
        if (inRes.valid[qPix] != 2u || inRes.loW[qPix].w <= 0.0f || inRes.targetPdf[qPix] <= 0.0f ||
            inRes.M[qPix] == 0u) {
            continue;
        }
        float4 nPe = gb.posErr[qPix];
        Point3f xvQ(nPe.x, nPe.y, nPe.z);
        float4 xpQ = inRes.xsPad[qPix];
        Point3f xsQ(xpQ.x, xpQ.y, xpQ.z);
        Normal3f nsQ = DecodeOctUnit(inRes.nsOct[qPix]);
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
        outRes.valid[pix] = 1u;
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
    outRes.valid[pix] = 2u;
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
    if (res.valid[pix] < 2u || lw.w <= 0.0f) return;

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
        Vec3f tr =
            EvaluateMediaTransmittance(scene.media, scene.mediumCount, scene.volumeTextures,
                                       scene.volumeMajorants, Ray(sOrig, wi, tMax), alphaHash);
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

PBRT_D void ResolvePixelAOV(FilmBuffer::View film, uint32_t pix, const GpuCamera& curCam,
                            const GpuCamera& prevCam, bool hasPrevCam) {
    uint32_t spp = (film.pixelSamples != nullptr) ? film.pixelSamples[pix] : film.sampleCount;
    float invSpp = (spp > 0u) ? (1.0f / static_cast<float>(spp)) : 0.0f;
    float wSum = (film.filterWeightSum != nullptr) ? film.filterWeightSum[pix] : 0.0f;
    float invW = (fabsf(wSum) > 1e-4f) ? (1.0f / wSum) : invSpp;
    uint32_t hits = (film.hitSamples != nullptr) ? film.hitSamples[pix] : spp;
    float invHits = (hits > 0u) ? (1.0f / static_cast<float>(hits)) : 0.0f;
    uint32_t base = pix * 3u;

    float totR = fmaxf(0.0f, film.accumR[pix] * invW);
    float totG = fmaxf(0.0f, film.accumG[pix] * invW);
    float totB = fmaxf(0.0f, film.accumB[pix] * invW);
    film.linearColor[base + 0u] = totR;
    film.linearColor[base + 1u] = totG;
    film.linearColor[base + 2u] = totB;

    if (film.linearDirect != nullptr && film.directR != nullptr) {
        float dirR = fmaxf(0.0f, film.directR[pix] * invW);
        float dirG = fmaxf(0.0f, film.directG[pix] * invW);
        float dirB = fmaxf(0.0f, film.directB[pix] * invW);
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

PBRT_D Vec3f ViridisColormap(float t) {
    t = Clamp(t, 0.0f, 1.0f);
    if (t < 0.25f) {
        return Lerp(t * 4.0f, Vec3f(0.267f, 0.005f, 0.329f), Vec3f(0.230f, 0.322f, 0.545f));
    }
    if (t < 0.50f) {
        return Lerp((t - 0.25f) * 4.0f, Vec3f(0.230f, 0.322f, 0.545f),
                    Vec3f(0.129f, 0.569f, 0.549f));
    }
    if (t < 0.75f) {
        return Lerp((t - 0.50f) * 4.0f, Vec3f(0.129f, 0.569f, 0.549f),
                    Vec3f(0.369f, 0.788f, 0.384f));
    }
    return Lerp((t - 0.75f) * 4.0f, Vec3f(0.369f, 0.788f, 0.384f), Vec3f(0.992f, 0.906f, 0.145f));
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
    if (aovMode == AOVViewMode::kSampleCount && film.pixelSamples != nullptr) {
        float t = static_cast<float>(film.pixelSamples[pix]) /
                  fmaxf(1.0f, static_cast<float>(film.sampleCount));
        return ViridisColormap(t);
    }
    if (aovMode == AOVViewMode::kAdaptiveError && film.linearError != nullptr) {
        float t = film.linearError[pix] / 0.08f;
        return ViridisColormap(t);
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
    if (hPinnedConverged_ != nullptr) {
        CUDA_CHECK(cudaFreeHost(hPinnedConverged_));
        hPinnedConverged_ = nullptr;
    }
}

void WavefrontIntegrator::Initialize(uint32_t width, uint32_t height) {
    if (!eventsCreated_) {
        CUDA_CHECK(cudaEventCreate(&evStart_));
        CUDA_CHECK(cudaEventCreateWithFlags(&evStop_, cudaEventBlockingSync));
        CUDA_CHECK(cudaHostAlloc(&hPinnedRays_, sizeof(unsigned long long), cudaHostAllocDefault));
        *hPinnedRays_ = 0ull;
        CUDA_CHECK(cudaHostAlloc(&hPinnedConverged_, sizeof(uint32_t), cudaHostAllocDefault));
        *hPinnedConverged_ = 0u;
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
    hasPrevGiFrame_ = false;
    hasPrevFrameCam_ = false;
    hasLastFrameCam_ = false;
    restirGiSampleActive_ = false;
    restirGbWrittenThisSample_ = false;
    lastRestirW_ = 0u;
    lastRestirH_ = 0u;
}

void WavefrontIntegrator::EnsureRestirScratchAllocated(uint32_t pixelCount,
                                                       uint32_t visSlotsPerPixel) {
    uint32_t needVis = std::max(restirAllocatedVisSlots_, std::max(2u, visSlotsPerPixel));
    uint32_t curCapPix = std::max(restirAllocatedPixels_, restirGiAllocatedPixels_);
    uint32_t needPix = std::max(curCapPix, pixelCount);
    size_t visElems = static_cast<size_t>(needPix) * needVis;
    if (dRestirOccluded_.Size() < visElems) dRestirOccluded_.Resize(visElems);
    if (dRestirNeighborPix_.Size() < visElems) dRestirNeighborPix_.Resize(visElems);
    if (dRestirVisMask_.Size() < needPix) dRestirVisMask_.Resize(needPix);
    if (shadowQueue_.capacity < visElems) shadowQueue_.Resize(static_cast<uint32_t>(visElems));
    restirAllocatedVisSlots_ = needVis;
}

void WavefrontIntegrator::EnsureRestirAllocated(uint32_t pixelCount, uint32_t visSlotsPerPixel) {
    EnsureRestirScratchAllocated(pixelCount, visSlotsPerPixel);
    if (pixelCount <= restirAllocatedPixels_) return;
    restirAllocatedPixels_ = pixelCount;
    restirGb_[0].Resize(pixelCount);
    restirGb_[1].Resize(pixelCount);
    for (int i = 0; i < 4; ++i) {
        restirRes_[i].Resize(pixelCount);
    }
}

void WavefrontIntegrator::EnsureRestirGiAllocated(uint32_t pixelCount, uint32_t visSlotsPerPixel) {
    EnsureRestirScratchAllocated(pixelCount, visSlotsPerPixel);
    if (pixelCount <= restirGiAllocatedPixels_) return;
    restirGiAllocatedPixels_ = pixelCount;
    restirGb_[0].Resize(pixelCount);
    restirGb_[1].Resize(pixelCount);
    restirGiRes_[0].Resize(pixelCount);
    restirGiRes_[1].Resize(pixelCount);
    giCurCapture_.Resize(pixelCount);
    giSnap_.Resize(pixelCount);
}

void WavefrontIntegrator::EnsureGuidingAllocated(uint32_t tilePixels) {
    guidingGrid_.EnsureAllocated();
    guidingPathBuf_.Resize(tilePixels);
}

void WavefrontIntegrator::EnsureSmsAllocated(uint32_t tilePixels) {
    smsBuf_.Resize(tilePixels);
    uint32_t occNeed = tilePixels * 2u;
    if (dSmsOccluded_.Size() < occNeed) dSmsOccluded_.Resize(occNeed);
    if (shadowQueue_.capacity < occNeed) shadowQueue_.Resize(occNeed);
    smsAllocatedPixels_ = tilePixels;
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
    restirGb_[0].EnsureSpectral(restirGb_[0].capacity);
    restirGb_[1].EnsureSpectral(restirGb_[1].capacity);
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
    restirGiSampleActive_ = false;
    restirGbWrittenThisSample_ = false;
    guidingGrid_.Reset();
}

void WavefrontIntegrator::ResetFilmAsync() {
    if (hasLastFrameCam_) {
        prevFrameCam_ = lastFrameCam_;
        hasPrevFrameCam_ = true;
    }
    film_.ResetAsync(stream_);
    guidingGrid_.ResetAsync(stream_);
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
    uint32_t effLog2 =
        (settings.targetSpp > 0u) ? CeilLog2U32(settings.targetSpp) : film_.zSobolLog2Spp;
    film_.samplerCfg = PackSamplerConfig(settings.samplerType, effLog2);
    DeviceSceneView sceneView = scene.View();
    FilmBuffer::View filmView = film_.GetView();

    const uint32_t framePixels = width * height;
    const bool isFullFrame = (tile.x == 0u && tile.y == 0u && tile.w == width && tile.h == height);
    const bool adaptiveActive = (settings.adaptiveThreshold > 0.0f);
    const bool hasAnyLight =
        (sceneView.lightCount > 0u || sceneView.punctualLightCount > 0u || sceneView.envMap.valid);
    const bool restirActive = settings.enableRestirDI && isFullFrame && hasAnyLight;
    const uint32_t tilePixels = tile.w * tile.h;
    const bool hasMedia = scene.HasMedia();
    const bool guidingActive = settings.enablePathGuiding;
    const uint32_t spatialK = std::min(settings.restirSpatialSamples, kRestirMaxSpatialK);
    const uint32_t spatialPasses =
        (spatialK > 0u) ? std::max(1u, std::min(settings.restirSpatialPasses, 4u)) : 0u;
    const uint32_t visSlotsPerPixel = std::max(2u, spatialK * 2u);

    if (!settings.enableRestirDI) {
        hasPrevRestirFrame_ = false;
    }
    if (!settings.enableRestirGI) {
        hasPrevGiFrame_ = false;
    }
    if (lastRestirW_ != width || lastRestirH_ != height) {
        hasPrevRestirFrame_ = false;
        hasPrevGiFrame_ = false;
        lastRestirW_ = width;
        lastRestirH_ = height;
    }

    if (clampedStart == 0) {
        restirGiSampleActive_ = settings.enableRestirGI && (settings.maxDepth > 1);
        restirGbWrittenThisSample_ = restirActive || restirGiSampleActive_;
        if (restirGiSampleActive_) restirGiActiveTile_ = tile;
    }
    const bool restirGiActive = restirGiSampleActive_;

    if (restirActive) {
        EnsureRestirAllocated(framePixels, visSlotsPerPixel);
    }
    if (restirGiActive) {
        EnsureRestirGiAllocated(framePixels, visSlotsPerPixel);
    }
    const bool smsActive = settings.enableSmsCaustics && (sceneView.specularPrimCount > 0u) &&
                           (sceneView.lightCount > 0u || sceneView.punctualLightCount > 0u);
    if (smsActive) {
        EnsureSmsAllocated(tilePixels);
    }
    if (hasMedia) {
        mediumRayQueue_.Resize(tilePixels);
    }
    if (guidingActive) {
        EnsureGuidingAllocated(tilePixels);
    }
    if (settings.enableSpectral) {
        EnsureSpectralAllocated();
    }

    PrimaryGBuffer::View activeGbView = (restirActive || restirGiActive)
                                            ? restirGb_[curRestirGb_].GetView()
                                            : PrimaryGBuffer::View{};
    GiSnapshotBuffer::CaptureView giCapView =
        restirGiActive ? GiSnapshotBuffer::CaptureView{giSnap_.bounceBetaPdf.Data(),
                                                       giCurCapture_.valid.Data(), giSnap_.capacity}
                       : GiSnapshotBuffer::CaptureView{};

    if (clampedStart == 0 && (restirActive || restirGiActive)) {
        uint32_t prevGbIdx = 1u - curRestirGb_;
        uint32_t prevResIdx = prevRestirRes_;
        dim3 prepBlk(16, 8);
        dim3 prepGrid((tile.w + prepBlk.x - 1u) / prepBlk.x, (tile.h + prepBlk.y - 1u) / prepBlk.y);
        PrepareRestirGBufferKernel<<<prepGrid, prepBlk, 0, stream_>>>(
            tile, width, adaptiveActive && (hasPrevRestirFrame_ || hasPrevGiFrame_),
            filmView.pixelConverged, activeGbView, restirGb_[prevGbIdx].GetView(),
            restirRes_[prevResIdx].GetView(), restirRes_[0].GetView(), giCurCapture_.GetView(),
            restirActive, restirGiActive);
        CUDA_CHECK_LAST();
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
            settings.filterSigma, settings.filterB, settings.filterC, rayQueues_[0].GetView(),
            filmView, adaptiveActive, settings.enableSpectral);
        CUDA_CHECK_LAST();
    }

    uint32_t tileGrid =
        std::max(1u, std::min(fixedGrid_, (tilePixels + kBlockSize - 1u) / kBlockSize));
    uint32_t sortGrid = std::max(1u, std::min(fixedGrid_, (tilePixels + 255u) / 256u));

    bool useOptix = scene.UsingOptix();
    bool twoLevel = scene.IsTwoLevel();
    const GuidingCell* guidingCellsPtr = guidingActive ? guidingGrid_.Data() : nullptr;
    GuidingPathBuffer::View guidingPathView =
        guidingActive ? guidingPathBuf_.GetView(tile.x, tile.y, tile.w, width)
                      : GuidingPathBuffer::View{};
    if (guidingActive && clampedStart == 0) {
        InitGuidingPathBufferKernel<<<sortGrid, 256, 0, stream_>>>(filmView, guidingPathView,
                                                                   tilePixels);
        CUDA_CHECK_LAST();
    }

    for (int depth = clampedStart; depth < clampedEnd; ++depth) {
        int cur = depth & 1;
        int next = 1 - cur;
        bool restirDiThisBounce = restirActive && (depth == 0);
        bool restirGbThisBounce = (restirActive || restirGiActive) && (depth == 0);
        uint32_t restirBounceFlags =
            (restirDiThisBounce ? 1u : 0u) | ((restirGiActive && depth == 0) ? 2u : 0u);

        ResetBounceQueuesKernel<<<1, 1, 0, stream_>>>(
            missQueue_.count.Data(), hitLightQueue_.count.Data(), matteQueue_.count.Data(),
            glossyQueue_.count.Data(), glassMirrorQueue_.count.Data(),
            specialMatQueue_.count.Data(), sssWalkQueue_.count.Data(),
            hasMedia ? mediumRayQueue_.count.Data() : nullptr, shadowQueue_.count.Data(),
            rayQueues_[next].count.Data(), dRayCursor_.Data());
        CUDA_CHECK_LAST();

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

        if (restirGiActive && depth == 1) {
            CaptureRestirGiSecondaryKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                sceneView, matteQueue_.GetView(), giCurCapture_.GetView(), hasMedia, false);
            CaptureRestirGiSecondaryKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                sceneView, glossyQueue_.GetView(), giCurCapture_.GetView(), hasMedia, true);
            CaptureRestirGiSecondaryKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                sceneView, glassMirrorQueue_.GetView(), giCurCapture_.GetView(), hasMedia, true);
            CaptureRestirGiSecondaryKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                sceneView, specialMatQueue_.GetView(), giCurCapture_.GetView(), hasMedia, false);
            CUDA_CHECK_LAST();
        }

        if (scene.HasMatte()) {
            if (restirGbThisBounce) {
                EvalMatteRestirKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                    sceneView, matteQueue_.GetView(), static_cast<uint32_t>(depth), sampleIdx,
                    settings.maxDepth, settings.rrStartDepth, settings.indirectClamp,
                    rayQueues_[next].GetView(), shadowQueue_.GetView(), filmView, activeGbView,
                    restirBounceFlags, giCapView, guidingCellsPtr, guidingPathView, smsActive);
            } else {
                EvalMatteKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                    sceneView, matteQueue_.GetView(), static_cast<uint32_t>(depth), sampleIdx,
                    settings.maxDepth, settings.rrStartDepth, settings.indirectClamp,
                    rayQueues_[next].GetView(), shadowQueue_.GetView(), filmView, guidingCellsPtr,
                    guidingPathView, smsActive);
            }
            CUDA_CHECK_LAST();
        }

        if (scene.HasGlossy()) {
            if (restirGbThisBounce) {
                EvalGlossyRestirKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                    sceneView, glossyQueue_.GetView(), static_cast<uint32_t>(depth), sampleIdx,
                    settings.maxDepth, settings.rrStartDepth, settings.indirectClamp,
                    rayQueues_[next].GetView(), shadowQueue_.GetView(), filmView, activeGbView,
                    restirBounceFlags, giCapView, guidingCellsPtr, guidingPathView, smsActive);
            } else {
                EvalGlossyKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                    sceneView, glossyQueue_.GetView(), static_cast<uint32_t>(depth), sampleIdx,
                    settings.maxDepth, settings.rrStartDepth, settings.indirectClamp,
                    rayQueues_[next].GetView(), shadowQueue_.GetView(), filmView, guidingCellsPtr,
                    guidingPathView, smsActive);
            }
            CUDA_CHECK_LAST();
        }

        if (scene.HasGlassMirror()) {
            EvalGlassMirrorKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                sceneView, glassMirrorQueue_.GetView(), static_cast<uint32_t>(depth), sampleIdx,
                settings.maxDepth, settings.rrStartDepth, settings.indirectClamp,
                rayQueues_[next].GetView(), shadowQueue_.GetView(), filmView, smsActive);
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
                rayQueues_[next].GetView(), shadowQueue_.GetView(), filmView.activeWidth,
                filmView.samplerCfg);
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

        // Trace regular NEE shadow rays queued during this bounce
        traceShadows(tilePixels, nullptr);

        if (smsActive) {
            shadowQueue_.count.ZeroAsync(stream_);
            uint32_t* shadowCurPtr = dRayCursor_.Data() + 1;
            CUDA_CHECK(cudaMemsetAsync(shadowCurPtr, 0, sizeof(uint32_t), stream_));
            smsBuf_.count.ZeroAsync(stream_);
            CUDA_CHECK(cudaMemsetAsync(dSmsOccluded_.Data(), 0,
                                       static_cast<size_t>(tilePixels) * 2u, stream_));

            if (scene.HasMatte()) {
                EvalSmsCausticsKernel<0><<<tileGrid, kBlockSize, 0, stream_>>>(
                    sceneView, matteQueue_.GetView(), static_cast<uint32_t>(depth), sampleIdx,
                    settings.indirectClamp, shadowQueue_.GetView(), smsBuf_.GetView());
                CUDA_CHECK_LAST();
            }
            if (scene.HasGlossy()) {
                EvalSmsCausticsKernel<1><<<tileGrid, kBlockSize, 0, stream_>>>(
                    sceneView, glossyQueue_.GetView(), static_cast<uint32_t>(depth), sampleIdx,
                    settings.indirectClamp, shadowQueue_.GetView(), smsBuf_.GetView());
                CUDA_CHECK_LAST();
            }

            traceShadows(tilePixels * 2u, dSmsOccluded_.Data());

            ApplySmsCausticsKernel<<<tileGrid, kBlockSize, 0, stream_>>>(
                sceneView, smsBuf_.GetView(), shadowQueue_.GetView(), dSmsOccluded_.Data(),
                sampleIdx, filmView);
            CUDA_CHECK_LAST();
        }

        if (restirDiThisBounce) {
            shadowQueue_.count.ZeroAsync(stream_);
            uint32_t* shadowCurPtr = dRayCursor_.Data() + 1;
            CUDA_CHECK(cudaMemsetAsync(shadowCurPtr, 0, sizeof(uint32_t), stream_));

            uint32_t restirGrid = (framePixels + kBlockSize - 1u) / kBlockSize;
            size_t visFrameBytes = static_cast<size_t>(framePixels);
            uint32_t prevGbIdx = 1u - curRestirGb_;
            uint32_t prevResIdx = prevRestirRes_;
            uint32_t outResIdx = (prevResIdx == 2u) ? 3u : 2u;

            // 1. Draw QMC initial candidates & trace initial visibility
            ReSTIRInitialCandidatesKernel<<<restirGrid, kBlockSize, 0, stream_>>>(
                sceneView, activeGbView, framePixels, sampleIdx, settings.restirCandidates,
                restirRes_[0].GetView(), shadowQueue_.GetView());
            CUDA_CHECK_LAST();

            CUDA_CHECK(cudaMemsetAsync(dRestirOccluded_.Data(), 0, visFrameBytes, stream_));
            traceShadows(framePixels, dRestirOccluded_.Data());

            ReSTIRApplyInitialVisKernel<<<restirGrid, kBlockSize, 0, stream_>>>(
                activeGbView, restirRes_[0].GetView(), framePixels, dRestirOccluded_.Data(),
                shadowQueue_.count.Data(), shadowCurPtr);
            CUDA_CHECK_LAST();

            uint32_t spatialInputIdx = 0u;
            // 2. Unbiased 2-sample balance heuristic temporal reuse (with motion vector AOV)
            if (hasPrevRestirFrame_) {
                ReSTIRTemporalPrepKernel<<<restirGrid, kBlockSize, 0, stream_>>>(
                    sceneView, gpuCam, prevRestirCam_, width, height, activeGbView,
                    restirGb_[prevGbIdx].GetView(), filmView.linearMotion, filmView.motionX,
                    filmView.motionY, filmView.hitSamples, restirRes_[0].GetView(),
                    restirRes_[prevResIdx].GetView(), dRestirNeighborPix_.Data(),
                    dRestirVisMask_.Data(), shadowQueue_.GetView());
                CUDA_CHECK_LAST();

                size_t visTempBytes = static_cast<size_t>(framePixels) * 2u;
                CUDA_CHECK(cudaMemsetAsync(dRestirOccluded_.Data(), 0, visTempBytes, stream_));
                traceShadows(framePixels * 2u, dRestirOccluded_.Data());

                ReSTIRTemporalCombineKernel<<<restirGrid, kBlockSize, 0, stream_>>>(
                    sceneView, framePixels, sampleIdx, activeGbView, restirGb_[prevGbIdx].GetView(),
                    restirRes_[0].GetView(), restirRes_[prevResIdx].GetView(),
                    restirRes_[1].GetView(), dRestirNeighborPix_.Data(), dRestirVisMask_.Data(),
                    dRestirOccluded_.Data(), shadowQueue_.count.Data(), shadowCurPtr);
                CUDA_CHECK_LAST();
                spatialInputIdx = 1u;
            }

            // 3. Unbiased symmetric visibility-tested pairwise MIS spatial reuse (1..4 passes)
            uint32_t curSpatialIn = spatialInputIdx;
            if (spatialPasses > 0u) {
                uint32_t spatialShadowLaunch = framePixels * (spatialK * 2u);
                size_t visSpatialBytes = static_cast<size_t>(spatialShadowLaunch);
                for (uint32_t passIdx = 0u; passIdx < spatialPasses; ++passIdx) {
                    uint32_t spatialOut = (passIdx + 1u == spatialPasses)
                                              ? outResIdx
                                              : ((curSpatialIn == 1u) ? 0u : 1u);
                    ReSTIRSpatialPrepKernel<<<restirGrid, kBlockSize, 0, stream_>>>(
                        sceneView, gpuCam, width, height, sampleIdx, passIdx, spatialK,
                        activeGbView, restirRes_[curSpatialIn].GetView(),
                        dRestirNeighborPix_.Data(), dRestirVisMask_.Data(), shadowQueue_.GetView());
                    CUDA_CHECK_LAST();

                    uint8_t* occPtr = dRestirOccluded_.Data();
                    CUDA_CHECK(cudaMemsetAsync(occPtr, 0, visSpatialBytes, stream_));
                    traceShadows(spatialShadowLaunch, occPtr);

                    ReSTIRSpatialCombineKernel<<<restirGrid, kBlockSize, 0, stream_>>>(
                        sceneView, framePixels, sampleIdx, passIdx, spatialK, activeGbView,
                        restirRes_[curSpatialIn].GetView(), restirRes_[spatialOut].GetView(),
                        dRestirNeighborPix_.Data(), dRestirVisMask_.Data(), dRestirOccluded_.Data(),
                        shadowQueue_.count.Data(), shadowCurPtr);
                    CUDA_CHECK_LAST();
                    curSpatialIn = spatialOut;
                }
            }

            // 4. Direct film shading (with camera vignetting, media transmittance, and spectral
            // RGB)
            ReSTIRSpatialResolveAndShadeKernel<<<restirGrid, kBlockSize, 0, stream_>>>(
                sceneView, framePixels, sampleIdx, activeGbView, restirRes_[curSpatialIn].GetView(),
                filmView);
            CUDA_CHECK_LAST();

            prevRestirCam_ = gpuCam;
            prevRestirRes_ = curSpatialIn;
            hasPrevRestirFrame_ = true;
        }

        if (guidingActive) {
            SnapshotGuidingDepthLumKernel<<<sortGrid, 256, 0, stream_>>>(
                filmView, guidingPathView, static_cast<uint32_t>(depth), tilePixels);
            CUDA_CHECK_LAST();
        }

        if (restirGiActive && depth == 0) {
            dim3 snapBlk(16, 8);
            dim3 snapGrid((tile.w + snapBlk.x - 1u) / snapBlk.x,
                          (tile.h + snapBlk.y - 1u) / snapBlk.y);
            SnapshotFilmForGiKernel<<<snapGrid, snapBlk, 0, stream_>>>(filmView, giSnap_.GetView(),
                                                                       tile, width);
            CUDA_CHECK_LAST();
        }
    }

    if (guidingActive && clampedEnd >= settings.maxDepth) {
        uint32_t cGrid = std::max(1u, std::min(fixedGrid_, (tilePixels + 127u) / 128u));
        CommitGuidingPathsKernel<<<cGrid, 128, 0, stream_>>>(guidingGrid_.Data(), guidingPathView,
                                                             tilePixels);
        CUDA_CHECK_LAST();
        uint32_t gGrid = (kGuidingGridCells + 255u) / 256u;
        FinalizeGuidingGridKernel<<<gGrid, 256, 0, stream_>>>(guidingGrid_.Data(),
                                                              kGuidingGridCells);
        CUDA_CHECK_LAST();
    }

    if (restirGiActive && clampedEnd >= settings.maxDepth) {
        const RenderTile giTile = restirGiActiveTile_;
        const uint32_t giTilePixels = giTile.w * giTile.h;
        dim3 giBlk(16, 8);
        dim3 giGrid2D((giTile.w + giBlk.x - 1u) / giBlk.x, (giTile.h + giBlk.y - 1u) / giBlk.y);
        uint32_t* shadowCurPtr = dRayCursor_.Data() + 1;
        shadowQueue_.count.ZeroAsync(stream_);
        CUDA_CHECK(cudaMemsetAsync(shadowCurPtr, 0, sizeof(uint32_t), stream_));

        HarvestRestirGiSampleKernel<<<giGrid2D, giBlk, 0, stream_>>>(
            sceneView, giTile, width, filmView, activeGbView, giSnap_.GetView(),
            giCurCapture_.GetView());
        CUDA_CHECK_LAST();

        auto traceGiShadows = [&](uint32_t launchW) {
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
                scene.Optix().LaunchShadowRays(giOptixParams, launchW, stream_);
#endif
            } else {
                uint32_t giGrid1D = std::max(
                    1u, std::min(fixedGrid_, (giTilePixels + kBlockSize - 1u) / kBlockSize));
                if (twoLevel) {
                    TraceShadowRaysTLASKernel<<<giGrid1D, kBlockSize, 0, stream_>>>(
                        sceneView, shadowQueue_.GetView(), sampleIdx, filmView,
                        dTotalRaysTraced_.Data(), shadowCurPtr, dBvhOverflowBase_.Data(),
                        dBvhOverflowMask_.Data(), dBvhOverflowCount_.Data(),
                        dRestirOccluded_.Data());
                } else {
                    TraceShadowRaysKernel<<<giGrid1D, kBlockSize, 0, stream_>>>(
                        sceneView, shadowQueue_.GetView(), sampleIdx, filmView,
                        dTotalRaysTraced_.Data(), shadowCurPtr, dBvhOverflowBase_.Data(),
                        dBvhOverflowMask_.Data(), dBvhOverflowCount_.Data(),
                        dRestirOccluded_.Data());
                }
                CUDA_CHECK_LAST();
            }
        };

        GiReservoirBuffer* spatialInBuf = &giCurCapture_;
        if (hasPrevGiFrame_) {
            uint32_t prevGbIdx = 1u - curRestirGb_;
            RestirGiTemporalPrepKernel<<<giGrid2D, giBlk, 0, stream_>>>(
                sceneView, giTile, width, height, gpuCam, prevGiCam_, activeGbView,
                restirGb_[prevGbIdx].GetView(), filmView.linearMotion, filmView.motionX,
                filmView.motionY, filmView.hitSamples, giCurCapture_.GetView(),
                restirGiRes_[0].GetView(), dRestirNeighborPix_.Data(), dRestirVisMask_.Data(),
                shadowQueue_.GetView());
            CUDA_CHECK_LAST();

            size_t visTempBytes = static_cast<size_t>(giTilePixels) * 2u;
            CUDA_CHECK(cudaMemsetAsync(dRestirOccluded_.Data(), 0, visTempBytes, stream_));
            traceGiShadows(giTilePixels * 2u);

            RestirGiTemporalCombineKernel<<<giGrid2D, giBlk, 0, stream_>>>(
                sceneView, giTile, width, sampleIdx, activeGbView, restirGb_[prevGbIdx].GetView(),
                giCurCapture_.GetView(), restirGiRes_[0].GetView(), restirGiRes_[1].GetView(),
                dRestirNeighborPix_.Data(), dRestirVisMask_.Data(), dRestirOccluded_.Data(),
                shadowQueue_.count.Data(), shadowCurPtr);
            CUDA_CHECK_LAST();
            spatialInBuf = &restirGiRes_[1];
        }

        if (spatialPasses > 0u) {
            uint32_t giSpatialLaunch = giTilePixels * (spatialK * 2u);
            size_t visSpatialBytes = static_cast<size_t>(giSpatialLaunch);
            for (uint32_t passIdx = 0u; passIdx < spatialPasses; ++passIdx) {
                GiReservoirBuffer* spatialOutBuf =
                    (passIdx + 1u == spatialPasses)
                        ? &restirGiRes_[0]
                        : ((spatialInBuf == &restirGiRes_[1]) ? &giCurCapture_ : &restirGiRes_[1]);
                RestirGiSpatialPrepKernel<<<giGrid2D, giBlk, 0, stream_>>>(
                    sceneView, giTile, width, height, sampleIdx, passIdx, spatialK, activeGbView,
                    spatialInBuf->GetView(), dRestirNeighborPix_.Data(), dRestirVisMask_.Data(),
                    shadowQueue_.GetView());
                CUDA_CHECK_LAST();

                CUDA_CHECK(cudaMemsetAsync(dRestirOccluded_.Data(), 0, visSpatialBytes, stream_));
                traceGiShadows(giSpatialLaunch);

                RestirGiSpatialCombineKernel<<<giGrid2D, giBlk, 0, stream_>>>(
                    sceneView, giTile, width, sampleIdx, passIdx, spatialK, activeGbView,
                    spatialInBuf->GetView(), spatialOutBuf->GetView(), dRestirNeighborPix_.Data(),
                    dRestirVisMask_.Data(), dRestirOccluded_.Data(), shadowQueue_.count.Data(),
                    shadowCurPtr);
                CUDA_CHECK_LAST();
                spatialInBuf = spatialOutBuf;
            }
        } else {
            CopyGiReservoirTileKernel<<<giGrid2D, giBlk, 0, stream_>>>(
                giTile, width, spatialInBuf->GetView(), restirGiRes_[0].GetView());
            CUDA_CHECK_LAST();
        }

        RestirGiApplyKernel<<<giGrid2D, giBlk, 0, stream_>>>(sceneView, giTile, width, sampleIdx,
                                                             settings.indirectClamp, activeGbView,
                                                             restirGiRes_[0].GetView(), filmView);
        CUDA_CHECK_LAST();

        prevGiCam_ = gpuCam;
        hasPrevGiFrame_ = true;
    }

    if (clampedEnd >= settings.maxDepth) {
        if (restirGbWrittenThisSample_) {
            if (isFullFrame) {
                curRestirGb_ = 1u - curRestirGb_;
            } else {
                uint32_t prevGbIdx = 1u - curRestirGb_;
                dim3 cpyBlk(16, 8);
                dim3 cpyGrid((tile.w + cpyBlk.x - 1u) / cpyBlk.x,
                             (tile.h + cpyBlk.y - 1u) / cpyBlk.y);
                CopyGBufferTileKernel<<<cpyGrid, cpyBlk, 0, stream_>>>(
                    tile, width, activeGbView, restirGb_[prevGbIdx].GetView());
                CUDA_CHECK_LAST();
            }
            restirGbWrittenThisSample_ = false;
        }
        restirGiSampleActive_ = false;
    }

    if (adaptiveActive && clampedEnd >= settings.maxDepth) {
        dim3 adaptBlk(16, 8);
        dim3 adaptGrid((tile.w + adaptBlk.x - 1u) / adaptBlk.x,
                       (tile.h + adaptBlk.y - 1u) / adaptBlk.y);
        UpdateAdaptiveVarianceKernel<<<adaptGrid, adaptBlk, 0, stream_>>>(
            filmView, tile, settings.adaptiveMinSpp, settings.adaptiveThreshold);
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
    if (film_.sampleCount == 0u) {
        film_.zSobolLog2Spp = (settings.targetSpp > 0u) ? CeilLog2U32(settings.targetSpp) : 8u;
    }
    RenderTile fullTile{0u, 0u, film_.activeWidth, film_.activeHeight};
    SampleStats stats =
        RenderTileSamples(scene, cam, settings, fullTile, film_.sampleCount, numSamples);
    film_.sampleCount += stats.completedSamples;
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

    const uint32_t framePixels = film_.activeWidth * film_.activeHeight;
    const bool isFullFrame = (clamped.x == 0u && clamped.y == 0u &&
                              clamped.w == film_.activeWidth && clamped.h == film_.activeHeight);
    const bool adaptiveActive = (settings.adaptiveThreshold > 0.0f);

    dTotalRaysTraced_.ZeroAsync(stream_);

    uint32_t completedSpp = 0u;
    CUDA_CHECK(cudaEventRecord(evStart_, stream_));
    for (uint32_t s = 0; s < numSamples; ++s) {
        uint32_t curSampleIdx = startSampleIdx + s;
        if (adaptiveActive && isFullFrame && curSampleIdx >= settings.adaptiveMinSpp &&
            (s == 0u || (s % 4u) == 0u)) {
            film_.dConvergedCount.DownloadAsync(hPinnedConverged_, 1, stream_);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            if (*hPinnedConverged_ >= framePixels) {
                break;
            }
        }
        EnqueueTileBounceRange(scene, cam, settings, clamped, curSampleIdx, 0, settings.maxDepth);
        ++completedSpp;
    }
    if (adaptiveActive) {
        film_.dConvergedCount.DownloadAsync(hPinnedConverged_, 1, stream_);
    } else {
        *hPinnedConverged_ = 0u;
    }
    dTotalRaysTraced_.DownloadAsync(hPinnedRays_, 1, stream_);
    CUDA_CHECK(cudaEventRecord(evStop_, stream_));
    CUDA_CHECK(cudaEventSynchronize(evStop_));
    CUDA_CHECK(cudaEventElapsedTime(&stats.gpuTimeMs, evStart_, evStop_));

    stats.raysTraced = static_cast<uint64_t>(*hPinnedRays_);
    if (stats.gpuTimeMs > 0.0f) {
        stats.mraysPerSec = static_cast<float>(stats.raysTraced) / (stats.gpuTimeMs * 1000.0f);
    }
    stats.completedSamples = completedSpp;
    stats.totalPixels = framePixels;
    stats.convergedPixels = adaptiveActive ? std::min(*hPinnedConverged_, framePixels) : 0u;
    stats.allConverged =
        (adaptiveActive && framePixels > 0u && stats.convergedPixels >= framePixels);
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

    const uint32_t framePixels = film_.activeWidth * film_.activeHeight;
    const bool adaptiveActive = (settings.adaptiveThreshold > 0.0f);
    dTotalRaysTraced_.ZeroAsync(stream_);

    CUDA_CHECK(cudaEventRecord(evStart_, stream_));
    EnqueueTileBounceRange(scene, cam, settings, clamped, sampleIdx, clampedStart, clampedEnd);
    if (adaptiveActive && clampedEnd >= settings.maxDepth) {
        film_.dConvergedCount.DownloadAsync(hPinnedConverged_, 1, stream_);
    }
    dTotalRaysTraced_.DownloadAsync(hPinnedRays_, 1, stream_);
    CUDA_CHECK(cudaEventRecord(evStop_, stream_));
    CUDA_CHECK(cudaEventSynchronize(evStop_));
    CUDA_CHECK(cudaEventElapsedTime(&stats.gpuTimeMs, evStart_, evStop_));

    stats.raysTraced = static_cast<uint64_t>(*hPinnedRays_);
    if (stats.gpuTimeMs > 0.0f) {
        stats.mraysPerSec = static_cast<float>(stats.raysTraced) / (stats.gpuTimeMs * 1000.0f);
    }
    stats.completedSamples = (clampedEnd >= settings.maxDepth) ? 1u : 0u;
    stats.totalPixels = framePixels;
    stats.convergedPixels = adaptiveActive ? std::min(*hPinnedConverged_, framePixels) : 0u;
    stats.allConverged =
        (adaptiveActive && framePixels > 0u && stats.convergedPixels >= framePixels);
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
