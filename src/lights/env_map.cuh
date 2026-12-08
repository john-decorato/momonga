#pragma once

#include "core/math.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace pbrt {

struct DeviceEnvMapView {
    cudaTextureObject_t texObj = 0;
    const float* marginalCdf = nullptr; // size: height + 1
    const float* condCdf = nullptr;     // size: height * (width + 1)
    uint32_t width = 0;
    uint32_t height = 0;
    float intensity = 1.0f;
    float rotRad = 0.0f;
    bool valid = false;
};

struct EnvMapSample {
    Vec3f wi;
    Vec3f radiance;
    float pdf = 0.0f;
    bool valid = false;
};

PBRT_HD Vec2f DirToEnvUV(const Vec3f& dir, float rotRad) {
    float phi = atan2f(dir.z, dir.x) + rotRad;
    phi = fmodf(phi, 2.0f * kPi);
    if (phi < 0.0f) phi += 2.0f * kPi;
    float theta = acosf(Clamp(dir.y, -1.0f, 1.0f));
    return {phi * kInv2Pi, theta * kInvPi};
}

PBRT_HD Vec3f EnvUVToDir(const Vec2f& uv, float rotRad, float* sinThetaOut = nullptr) {
    float phi = uv.x * 2.0f * kPi - rotRad;
    float theta = uv.y * kPi;
    float sinT = sinf(theta);
    if (sinThetaOut != nullptr) *sinThetaOut = sinT;
    return {sinT * cosf(phi), cosf(theta), sinT * sinf(phi)};
}

PBRT_HD uint32_t LowerBoundCdf(const float* cdf, uint32_t nBins, float u) {
    uint32_t lo = 0u;
    uint32_t hi = nBins;
    while (lo + 1u < hi) {
        uint32_t mid = (lo + hi) >> 1u;
        if (cdf[mid] <= u) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

PBRT_HD float EnvMapPdf(const DeviceEnvMapView& env, const Vec3f& dir) {
    if (!env.valid || env.width == 0u || env.height == 0u) return 0.0f;
    Vec2f uv = DirToEnvUV(dir, env.rotRad);
    uint32_t x = static_cast<uint32_t>(uv.x * static_cast<float>(env.width));
    uint32_t y = static_cast<uint32_t>(uv.y * static_cast<float>(env.height));
    if (x >= env.width) x = env.width - 1u;
    if (y >= env.height) y = env.height - 1u;

    float pV = (env.marginalCdf[y + 1u] - env.marginalCdf[y]) * static_cast<float>(env.height);
    const float* condRow = env.condCdf + static_cast<size_t>(y) * (env.width + 1u);
    float pU = (condRow[x + 1u] - condRow[x]) * static_cast<float>(env.width);

    float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - dir.y * dir.y));
    if (sinTheta <= 1e-6f) return 0.0f;
    return (pU * pV) / (2.0f * kPi * kPi * sinTheta);
}

PBRT_HD EnvMapSample SampleEnvMapDir(const DeviceEnvMapView& env, const Vec2f& u2) {
    EnvMapSample res;
    if (!env.valid || env.width == 0u || env.height == 0u) return res;

    uint32_t y = LowerBoundCdf(env.marginalCdf, env.height, u2.y);
    float dy0 = env.marginalCdf[y];
    float dySpan = fmaxf(1e-12f, env.marginalCdf[y + 1u] - dy0);
    float dv = Clamp((u2.y - dy0) / dySpan, 0.0f, 0.999999f);
    float v = (static_cast<float>(y) + dv) / static_cast<float>(env.height);
    float pV = dySpan * static_cast<float>(env.height);

    const float* condRow = env.condCdf + static_cast<size_t>(y) * (env.width + 1u);
    uint32_t x = LowerBoundCdf(condRow, env.width, u2.x);
    float dx0 = condRow[x];
    float dxSpan = fmaxf(1e-12f, condRow[x + 1u] - dx0);
    float du = Clamp((u2.x - dx0) / dxSpan, 0.0f, 0.999999f);
    float u = (static_cast<float>(x) + du) / static_cast<float>(env.width);
    float pU = dxSpan * static_cast<float>(env.width);

    float sinTheta = 0.0f;
    res.wi = EnvUVToDir({u, v}, env.rotRad, &sinTheta);
    if (sinTheta <= 1e-6f) return res;

    res.pdf = (pU * pV) / (2.0f * kPi * kPi * sinTheta);
    res.valid = (res.pdf > 1e-8f);
    return res;
}

PBRT_D Vec3f EvalEnvMap(const DeviceEnvMapView& env, const Vec3f& dir) {
    if (!env.valid) return Vec3f(0.0f);
#if defined(__CUDA_ARCH__)
    Vec2f uv = DirToEnvUV(dir, env.rotRad);
    float4 c = tex2D<float4>(env.texObj, uv.x, uv.y);
    return Vec3f(c.x, c.y, c.z) * env.intensity;
#else
    (void)dir;
    return Vec3f(0.0f);
#endif
}

PBRT_D EnvMapSample SampleEnvMap(const DeviceEnvMapView& env, const Vec2f& u2) {
    EnvMapSample res = SampleEnvMapDir(env, u2);
#if defined(__CUDA_ARCH__)
    if (res.valid) {
        Vec2f uv = DirToEnvUV(res.wi, env.rotRad);
        float4 c = tex2D<float4>(env.texObj, uv.x, uv.y);
        res.radiance = Vec3f(c.x, c.y, c.z) * env.intensity;
    }
#endif
    return res;
}

} // namespace pbrt
