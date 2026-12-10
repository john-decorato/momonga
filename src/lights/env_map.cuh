#pragma once

#include "core/math.cuh"
#include "sampling/alias_table.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kInfLightTexEnv = 1u << 0u;
inline constexpr uint32_t kInfLightProceduralSky = 1u << 1u;
inline constexpr uint32_t kInfLightPhysicalSky = 1u << 2u;

struct alignas(16) GpuInfiniteLight {
    cudaTextureObject_t texObj = 0;
    const AliasEntry* aliasTable = nullptr;
    uint32_t sampleW = 0u;
    uint32_t sampleH = 0u;
    Vec3f tint{1.0f, 1.0f, 1.0f};
    float selectionPmf = 0.0f;
    float worldToLight[12]{
        1.0f, 0.0f, 0.0f, 0.0f, //
        0.0f, 1.0f, 0.0f, 0.0f, //
        0.0f, 0.0f, 1.0f, 0.0f, //
    };
    uint32_t flags = 0u;
    float skyIntensity = 1.0f;
    float power = 0.0f; // gpu-lint: allow-host-only
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(GpuInfiniteLight) == 112, "GpuInfiniteLight must be 112 bytes");
static_assert(alignof(GpuInfiniteLight) == 16, "GpuInfiniteLight must be 16-byte aligned");

struct alignas(16) GpuPortalLight {
    Point3f p0{0.0f};
    float area = 0.0f;
    Vec3f edgeU{0.0f};
    uint32_t flags = 0u;
    Vec3f edgeV{0.0f};
    float pad0 = 0.0f;
    Vec3f normal{0.0f};
    float pad1 = 0.0f;
};
static_assert(sizeof(GpuPortalLight) == 64, "GpuPortalLight must be 64 bytes");
static_assert(alignof(GpuPortalLight) == 16, "GpuPortalLight must be 16-byte aligned");

PBRT_HD GpuPortalLight MakePortalLight(const Point3f& v0, const Point3f& v1, const Point3f& v2,
                                       const Point3f& v3) {
    (void)v2;
    GpuPortalLight portal{};
    portal.p0 = v0;
    portal.edgeU = v1 - v0;
    portal.edgeV = v3 - v0;
    Vec3f c = Cross(portal.edgeU, portal.edgeV);
    float area = Length(c);
    portal.area = area;
    portal.normal = (area > 1e-10f) ? (c / area) : Vec3f(0.0f, 1.0f, 0.0f);
    return portal;
}

struct DeviceEnvMapView {
    cudaTextureObject_t texObj = 0;
    const AliasEntry* aliasTable = nullptr;
    uint32_t sampleW = 0u;
    uint32_t sampleH = 0u;
    Vec3f tint{1.0f, 1.0f, 1.0f};
    float worldToLight[12]{
        1.0f, 0.0f, 0.0f, 0.0f, //
        0.0f, 1.0f, 0.0f, 0.0f, //
        0.0f, 0.0f, 1.0f, 0.0f, //
    };
    bool valid = false;
};

struct EnvMapSample {
    Vec3f wi{0.0f};
    Vec3f radiance{0.0f};
    float pdf = 0.0f;
    bool valid = false;
};

PBRT_HD Vec3f EnvTransformWorldToLight(const float w2l[12], const Vec3f& dir) {
    return {w2l[0] * dir.x + w2l[1] * dir.y + w2l[2] * dir.z,
            w2l[4] * dir.x + w2l[5] * dir.y + w2l[6] * dir.z,
            w2l[8] * dir.x + w2l[9] * dir.y + w2l[10] * dir.z};
}

PBRT_HD Vec3f EnvTransformLightToWorld(const float w2l[12], const Vec3f& localDir) {
    return {w2l[0] * localDir.x + w2l[4] * localDir.y + w2l[8] * localDir.z,
            w2l[1] * localDir.x + w2l[5] * localDir.y + w2l[9] * localDir.z,
            w2l[2] * localDir.x + w2l[6] * localDir.y + w2l[10] * localDir.z};
}

PBRT_HD Vec2f DirToEnvUV(const float worldToLight[12], const Vec3f& dir,
                         float* sinThetaOut = nullptr) {
    Vec3f local = Normalize(EnvTransformWorldToLight(worldToLight, dir));
    float phi = atan2f(local.z, local.x);
    if (phi < 0.0f) phi += 2.0f * kPi;
    if (phi >= 2.0f * kPi) phi = 0.0f;
    float cosT = Clamp(local.y, -1.0f, 1.0f);
    float theta = acosf(cosT);
    if (sinThetaOut != nullptr) {
        *sinThetaOut = sqrtf(fmaxf(0.0f, 1.0f - cosT * cosT));
    }
    return {phi * kInv2Pi, theta * kInvPi};
}

PBRT_HD Vec3f EnvUVToDir(const float worldToLight[12], const Vec2f& uv,
                         float* sinThetaOut = nullptr) {
    float phi = uv.x * 2.0f * kPi;
    float theta = uv.y * kPi;
    float sinT = sinf(theta);
    if (sinThetaOut != nullptr) *sinThetaOut = sinT;
    Vec3f local(sinT * cosf(phi), cosf(theta), sinT * sinf(phi));
    return Normalize(EnvTransformLightToWorld(worldToLight, local));
}

PBRT_HD float EnvAliasPdf(const AliasEntry* aliasTable, uint32_t sampleW, uint32_t sampleH,
                          const float worldToLight[12], const Vec3f& dir) {
    if (aliasTable == nullptr || sampleW == 0u || sampleH == 0u) return 0.0f;
    float sinTheta = 0.0f;
    Vec2f uv = DirToEnvUV(worldToLight, dir, &sinTheta);
    if (sinTheta <= 1e-6f) return 0.0f;
    float u = Clamp(uv.x, 0.0f, 0.999999f);
    float v = Clamp(uv.y, 0.0f, 0.999999f);
    uint32_t ix = static_cast<uint32_t>(u * static_cast<float>(sampleW));
    uint32_t iy = static_cast<uint32_t>(v * static_cast<float>(sampleH));
    if (ix >= sampleW) ix = sampleW - 1u;
    if (iy >= sampleH) iy = sampleH - 1u;
    uint32_t n = sampleW * sampleH;
    float pdf2D = aliasTable[iy * sampleW + ix].pmf * static_cast<float>(n);
    return pdf2D / (2.0f * kPi * kPi * sinTheta);
}

PBRT_HD EnvMapSample SampleEnvAliasDir(const AliasEntry* aliasTable, uint32_t sampleW,
                                       uint32_t sampleH, const float worldToLight[12],
                                       const Vec2f& u2) {
    EnvMapSample res;
    if (aliasTable == nullptr || sampleW == 0u || sampleH == 0u) return res;
    uint32_t n = sampleW * sampleH;
    float remappedU = 0.0f;
    float pmf = 0.0f;
    uint32_t idx = SampleAliasTable1D(aliasTable, n, u2.x, &remappedU, &pmf);
    uint32_t ix = idx % sampleW;
    uint32_t iy = idx / sampleW;
    float u =
        (static_cast<float>(ix) + Clamp(remappedU, 5e-4f, 0.9995f)) / static_cast<float>(sampleW);
    float v = (static_cast<float>(iy) + Clamp(u2.y, 5e-4f, 0.9995f)) / static_cast<float>(sampleH);
    float sinTheta = 0.0f;
    res.wi = EnvUVToDir(worldToLight, {u, v}, &sinTheta);
    if (sinTheta <= 1e-6f) return res;
    float pdf2D = pmf * static_cast<float>(n);
    res.pdf = pdf2D / (2.0f * kPi * kPi * sinTheta);
    res.valid = (res.pdf > 1e-8f);
    return res;
}

PBRT_HD float EnvMapPdf(const DeviceEnvMapView& env, const Vec3f& dir) {
    if (!env.valid) return 0.0f;
    return EnvAliasPdf(env.aliasTable, env.sampleW, env.sampleH, env.worldToLight, dir);
}

PBRT_HD EnvMapSample SampleEnvMapDir(const DeviceEnvMapView& env, const Vec2f& u2) {
    if (!env.valid) return EnvMapSample{};
    return SampleEnvAliasDir(env.aliasTable, env.sampleW, env.sampleH, env.worldToLight, u2);
}

PBRT_D Vec3f EvalEnvMap(const DeviceEnvMapView& env, const Vec3f& dir) {
    if (!env.valid) return Vec3f(0.0f);
#if defined(__CUDA_ARCH__)
    Vec2f uv = DirToEnvUV(env.worldToLight, dir);
    float4 c = tex2D<float4>(env.texObj, uv.x, uv.y);
    return Vec3f(c.x, c.y, c.z) * env.tint;
#else
    (void)dir;
    return Vec3f(0.0f);
#endif
}

PBRT_D EnvMapSample SampleEnvMap(const DeviceEnvMapView& env, const Vec2f& u2) {
    EnvMapSample res = SampleEnvMapDir(env, u2);
#if defined(__CUDA_ARCH__)
    if (res.valid) {
        Vec2f uv = DirToEnvUV(env.worldToLight, res.wi);
        float4 c = tex2D<float4>(env.texObj, uv.x, uv.y);
        res.radiance = Vec3f(c.x, c.y, c.z) * env.tint;
    }
#endif
    return res;
}

// Smooth physically-inspired gradient studio/sky environment light
PBRT_HD Vec3f EvaluateEnvLight(const Vec3f& dir, bool enableSky, float intensity) {
    if (!enableSky) return Vec3f(0.0f);
    float t = Clamp(0.5f * (dir.y + 1.0f), 0.0f, 1.0f);
    Vec3f ground(0.06f, 0.06f, 0.07f);
    Vec3f horizon(0.55f, 0.62f, 0.72f);
    Vec3f zenith(0.18f, 0.34f, 0.65f);
    Vec3f sky =
        (t < 0.5f) ? Lerp(t * 2.0f, ground, horizon) : Lerp((t - 0.5f) * 2.0f, horizon, zenith);
    return sky * intensity;
}

PBRT_HD float ProceduralSkyIntegral() {
    float lg = Luminance(Vec3f(0.06f, 0.06f, 0.07f));
    float lh = Luminance(Vec3f(0.55f, 0.62f, 0.72f));
    float lz = Luminance(Vec3f(0.18f, 0.34f, 0.65f));
    return 0.25f * (lg + 2.0f * lh + lz);
}

PBRT_HD float ProceduralSkyPdf(const Vec3f& dir) {
    float lg = Luminance(Vec3f(0.06f, 0.06f, 0.07f));
    float lh = Luminance(Vec3f(0.55f, 0.62f, 0.72f));
    float lz = Luminance(Vec3f(0.18f, 0.34f, 0.65f));
    float integral = 0.25f * (lg + 2.0f * lh + lz);
    float t = Clamp(0.5f * (dir.y + 1.0f), 0.0f, 1.0f);
    float lum = (t < 0.5f) ? Lerp(t * 2.0f, lg, lh) : Lerp((t - 0.5f) * 2.0f, lh, lz);
    return lum / (4.0f * kPi * integral);
}

PBRT_HD Vec3f SampleProceduralSkyDir(const Vec2f& u2, float* outPdf) {
    float lg = Luminance(Vec3f(0.06f, 0.06f, 0.07f));
    float lh = Luminance(Vec3f(0.55f, 0.62f, 0.72f));
    float lz = Luminance(Vec3f(0.18f, 0.34f, 0.65f));
    float i0 = 0.25f * (lg + lh);
    float i1 = 0.25f * (lh + lz);
    float integral = i0 + i1;
    float p0 = i0 / integral;

    float u = Clamp(u2.y, 0.0f, 1.0f);
    float t = 0.0f;
    if (u < p0) {
        float uSeg = Clamp(u / p0, 0.0f, 1.0f);
        float r = sqrtf(fmaxf(0.0f, lg * lg * (1.0f - uSeg) + lh * lh * uSeg));
        float s = ((lg + lh) * uSeg) / fmaxf(1e-12f, lg + r);
        t = 0.5f * Clamp(s, 0.0f, 1.0f);
    } else {
        float uSeg = Clamp((u - p0) / (1.0f - p0), 0.0f, 1.0f);
        float r = sqrtf(fmaxf(0.0f, lh * lh * (1.0f - uSeg) + lz * lz * uSeg));
        float s = ((lh + lz) * uSeg) / fmaxf(1e-12f, lh + r);
        t = 0.5f + 0.5f * Clamp(s, 0.0f, 1.0f);
    }

    float dirY = Clamp(2.0f * t - 1.0f, -1.0f, 1.0f);
    float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - dirY * dirY));
    float phi = 2.0f * kPi * u2.x;
    Vec3f dir(sinTheta * cosf(phi), dirY, sinTheta * sinf(phi));
    if (outPdf != nullptr) {
        *outPdf = ProceduralSkyPdf(dir);
    }
    return dir;
}

PBRT_HD Vec3f EvalSingleInfiniteLight(const GpuInfiniteLight& il, const Vec3f& dir) {
    if ((il.flags & kInfLightProceduralSky) != 0u) {
        Vec3f localDir = Normalize(EnvTransformWorldToLight(il.worldToLight, dir));
        return EvaluateEnvLight(localDir, true, il.skyIntensity) * il.tint;
    }
#if defined(__CUDA_ARCH__)
    if (il.texObj == 0) return Vec3f(0.0f);
    Vec2f uv = DirToEnvUV(il.worldToLight, dir);
    float4 c = tex2D<float4>(il.texObj, uv.x, uv.y);
    return Vec3f(c.x, c.y, c.z) * il.tint;
#else
    (void)dir;
    return il.tint * il.skyIntensity;
#endif
}

PBRT_HD float SingleInfiniteLightPdf(const GpuInfiniteLight& il, const Vec3f& dir) {
    if ((il.flags & kInfLightProceduralSky) != 0u) {
        Vec3f localDir = Normalize(EnvTransformWorldToLight(il.worldToLight, dir));
        return ProceduralSkyPdf(localDir);
    }
    return EnvAliasPdf(il.aliasTable, il.sampleW, il.sampleH, il.worldToLight, dir);
}

PBRT_HD EnvMapSample SampleSingleInfiniteLight(const GpuInfiniteLight& il, const Vec2f& u2) {
    EnvMapSample res;
    if ((il.flags & kInfLightProceduralSky) != 0u) {
        float p = 0.0f;
        Vec3f localWi = SampleProceduralSkyDir(u2, &p);
        res.wi = Normalize(EnvTransformLightToWorld(il.worldToLight, localWi));
        res.pdf = p * il.selectionPmf;
        res.valid = (res.pdf > 1e-10f);
    } else {
        res = SampleEnvAliasDir(il.aliasTable, il.sampleW, il.sampleH, il.worldToLight, u2);
        res.pdf *= il.selectionPmf;
    }
    if (res.valid) {
        res.radiance = EvalSingleInfiniteLight(il, res.wi);
    }
    return res;
}

PBRT_HD Vec3f EvalAllInfiniteLightsList(const GpuInfiniteLight* __restrict__ infLights,
                                        uint32_t infCount, const Vec3f& dir) {
    Vec3f total(0.0f);
    if (infLights == nullptr || infCount == 0u) return total;
    for (uint32_t i = 0u; i < infCount; ++i) {
        total += EvalSingleInfiniteLight(infLights[i], dir);
    }
    return total;
}

PBRT_HD float InfiniteLightsPdfList(const GpuInfiniteLight* __restrict__ infLights,
                                    uint32_t infCount, const Vec3f& dir) {
    if (infLights == nullptr || infCount == 0u) return 0.0f;
    float sumPdf = 0.0f;
    for (uint32_t i = 0u; i < infCount; ++i) {
        if (infLights[i].selectionPmf > 0.0f) {
            sumPdf += infLights[i].selectionPmf * SingleInfiniteLightPdf(infLights[i], dir);
        }
    }
    return sumPdf;
}

PBRT_HD bool SampleInfiniteLightsList(const GpuInfiniteLight* __restrict__ infLights,
                                      uint32_t infCount, float uPick, const Vec2f& u2, Vec3f* outWi,
                                      Vec3f* outRad, float* outPdf) {
    if (infLights == nullptr || infCount == 0u) return false;
    uint32_t chosen = 0u;
    if (infCount > 1u) {
        float u = Clamp(uPick, 0.0f, 0.999999f);
        float cdf = 0.0f;
        chosen = infCount - 1u;
        for (uint32_t i = 0u; i < infCount; ++i) {
            cdf += infLights[i].selectionPmf;
            if (u < cdf) {
                chosen = i;
                break;
            }
        }
    }
    const GpuInfiniteLight il = infLights[chosen];
    Vec3f wi(0.0f, 1.0f, 0.0f);
    float singlePdf = 0.0f;
    if ((il.flags & kInfLightProceduralSky) != 0u) {
        Vec3f localWi = SampleProceduralSkyDir(u2, &singlePdf);
        wi = Normalize(EnvTransformLightToWorld(il.worldToLight, localWi));
    } else {
        EnvMapSample es =
            SampleEnvAliasDir(il.aliasTable, il.sampleW, il.sampleH, il.worldToLight, u2);
        if (!es.valid) return false;
        wi = es.wi;
        singlePdf = es.pdf;
    }
    float totalPdf = (infCount == 1u) ? (il.selectionPmf * singlePdf)
                                      : InfiniteLightsPdfList(infLights, infCount, wi);
    if (totalPdf <= 1e-10f) return false;
    *outWi = wi;
    *outPdf = totalPdf;
    if (outRad != nullptr) {
        *outRad = (infCount == 1u) ? EvalSingleInfiniteLight(il, wi)
                                   : EvalAllInfiniteLightsList(infLights, infCount, wi);
    }
    return true;
}

template <typename SceneT>
PBRT_HD Vec3f EvalAllInfiniteLights(const SceneT& scene, const Vec3f& dir) {
    return EvalAllInfiniteLightsList(scene.infiniteLights, scene.infiniteLightCount, dir);
}

template <typename SceneT> PBRT_HD float InfiniteLightsPdf(const SceneT& scene, const Vec3f& dir) {
    return InfiniteLightsPdfList(scene.infiniteLights, scene.infiniteLightCount, dir);
}

template <typename SceneT>
PBRT_HD EnvMapSample SampleInfiniteLights(const SceneT& scene, float uPick, const Vec2f& u2) {
    EnvMapSample res;
    res.valid = SampleInfiniteLightsList(scene.infiniteLights, scene.infiniteLightCount, uPick, u2,
                                         &res.wi, &res.radiance, &res.pdf);
    return res;
}

} // namespace pbrt
