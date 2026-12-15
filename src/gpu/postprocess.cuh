#pragma once

#include "color/color_spaces.cuh"
#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"

#include <cstdint>

namespace pbrt {
namespace kernels {

PBRT_D_NOINLINE Vec3f SampleBilinearClampedRgb(const float* src, uint32_t w, uint32_t h, float u,
                                               float v) {
    float fx = Clamp(u * static_cast<float>(w) - 0.5f, 0.0f, static_cast<float>(w - 1u));
    float fy = Clamp(v * static_cast<float>(h) - 0.5f, 0.0f, static_cast<float>(h - 1u));
    uint32_t x0 = static_cast<uint32_t>(floorf(fx));
    uint32_t y0 = static_cast<uint32_t>(floorf(fy));
    uint32_t x1 = (x0 + 1u < w) ? (x0 + 1u) : x0;
    uint32_t y1 = (y0 + 1u < h) ? (y0 + 1u) : y0;
    float tx = fx - static_cast<float>(x0);
    float ty = fy - static_cast<float>(y0);

    uint32_t i00 = (y0 * w + x0) * 3u;
    uint32_t i10 = (y0 * w + x1) * 3u;
    uint32_t i01 = (y1 * w + x0) * 3u;
    uint32_t i11 = (y1 * w + x1) * 3u;

    Vec3f c00(src[i00 + 0u], src[i00 + 1u], src[i00 + 2u]);
    Vec3f c10(src[i10 + 0u], src[i10 + 1u], src[i10 + 2u]);
    Vec3f c01(src[i01 + 0u], src[i01 + 1u], src[i01 + 2u]);
    Vec3f c11(src[i11 + 0u], src[i11 + 1u], src[i11 + 2u]);

    Vec3f c0 = c00 * (1.0f - tx) + c10 * tx;
    Vec3f c1 = c01 * (1.0f - tx) + c11 * tx;
    return c0 * (1.0f - ty) + c1 * ty;
}

__global__ __launch_bounds__(256, 4) void BloomBrightPassKernel(const float* linearColor,
                                                                float* outBright,
                                                                uint32_t pixelCount,
                                                                float exposureScale,
                                                                float threshold, float knee) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixelCount) return;
    uint32_t base = i * 3u;
    Vec3f c(linearColor[base + 0u], linearColor[base + 1u], linearColor[base + 2u]);
    if (!IsFinite(c)) {
        outBright[base + 0u] = 0.0f;
        outBright[base + 1u] = 0.0f;
        outBright[base + 2u] = 0.0f;
        return;
    }
    c = Max(c, Vec3f(0.0f)) * fmaxf(0.0f, exposureScale);
    float lum = Luminance(c);
    float thr = fmaxf(0.0f, threshold);
    float kneeVal = fmaxf(0.0f, thr * Clamp(knee, 0.0f, 1.0f));
    float rq = Clamp(lum - thr + kneeVal, 0.0f, 2.0f * kneeVal);
    rq = (kneeVal > 1e-6f) ? ((rq * rq) / (4.0f * kneeVal)) : 0.0f;
    float contrib = fmaxf(rq, lum - thr);
    float scale = (lum > 1e-6f) ? fmaxf(0.0f, contrib / lum) : 0.0f;
    outBright[base + 0u] = c.x * scale;
    outBright[base + 1u] = c.y * scale;
    outBright[base + 2u] = c.z * scale;
}

__global__ __launch_bounds__(256, 4) void BloomDownsample13TapKernel(const float* src,
                                                                     uint32_t srcW, uint32_t srcH,
                                                                     float* dst, uint32_t dstW,
                                                                     uint32_t dstH,
                                                                     bool useKarisAverage) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = dstW * dstH;
    if (i >= total || srcW == 0u || srcH == 0u) return;

    uint32_t dx = i % dstW;
    uint32_t dy = i / dstW;
    float u = (static_cast<float>(dx) + 0.5f) / static_cast<float>(dstW);
    float v = (static_cast<float>(dy) + 0.5f) / static_cast<float>(dstH);
    float x = 1.0f / static_cast<float>(srcW);
    float y = 1.0f / static_cast<float>(srcH);

    Vec3f g0 = (SampleBilinearClampedRgb(src, srcW, srcH, u - x, v - y) +
                SampleBilinearClampedRgb(src, srcW, srcH, u + x, v - y) +
                SampleBilinearClampedRgb(src, srcW, srcH, u - x, v + y) +
                SampleBilinearClampedRgb(src, srcW, srcH, u + x, v + y)) *
               0.25f;

    Vec3f g1(0.0f);
    Vec3f g2(0.0f);
    Vec3f g3(0.0f);
    Vec3f g4(0.0f);
    Vec3f t = SampleBilinearClampedRgb(src, srcW, srcH, u - 2.0f * x, v - 2.0f * y);
    g1 += t;
    t = SampleBilinearClampedRgb(src, srcW, srcH, u, v - 2.0f * y);
    g1 += t;
    g2 += t;
    t = SampleBilinearClampedRgb(src, srcW, srcH, u + 2.0f * x, v - 2.0f * y);
    g2 += t;

    t = SampleBilinearClampedRgb(src, srcW, srcH, u - 2.0f * x, v);
    g1 += t;
    g3 += t;
    t = SampleBilinearClampedRgb(src, srcW, srcH, u, v);
    g1 += t;
    g2 += t;
    g3 += t;
    g4 += t;
    t = SampleBilinearClampedRgb(src, srcW, srcH, u + 2.0f * x, v);
    g2 += t;
    g4 += t;

    t = SampleBilinearClampedRgb(src, srcW, srcH, u - 2.0f * x, v + 2.0f * y);
    g3 += t;
    t = SampleBilinearClampedRgb(src, srcW, srcH, u, v + 2.0f * y);
    g3 += t;
    g4 += t;
    t = SampleBilinearClampedRgb(src, srcW, srcH, u + 2.0f * x, v + 2.0f * y);
    g4 += t;

    g1 *= 0.25f;
    g2 *= 0.25f;
    g3 *= 0.25f;
    g4 *= 0.25f;

    Vec3f out(0.0f);
    if (useKarisAverage) {
        float w0 = 0.5f / (1.0f + fmaxf(0.0f, Luminance(g0)));
        float w1 = 0.125f / (1.0f + fmaxf(0.0f, Luminance(g1)));
        float w2 = 0.125f / (1.0f + fmaxf(0.0f, Luminance(g2)));
        float w3 = 0.125f / (1.0f + fmaxf(0.0f, Luminance(g3)));
        float w4 = 0.125f / (1.0f + fmaxf(0.0f, Luminance(g4)));
        float wSum = w0 + w1 + w2 + w3 + w4;
        if (wSum > 1e-8f) {
            out = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / wSum;
        }
    } else {
        out = g0 * 0.5f + (g1 + g2 + g3 + g4) * 0.125f;
    }
    out = Max(out, Vec3f(0.0f));
    uint32_t outBase = i * 3u;
    dst[outBase + 0u] = out.x;
    dst[outBase + 1u] = out.y;
    dst[outBase + 2u] = out.z;
}

__global__ __launch_bounds__(256, 4) void BloomUpsampleTent9TapKernel(
    const float* srcLow, uint32_t lowW, uint32_t lowH, float* dstHigh, uint32_t highW,
    uint32_t highH, float filterRadius, float scatter) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = highW * highH;
    if (i >= total || lowW == 0u || lowH == 0u) return;

    uint32_t hx = i % highW;
    uint32_t hy = i / highW;
    float u = (static_cast<float>(hx) + 0.5f) / static_cast<float>(highW);
    float v = (static_cast<float>(hy) + 0.5f) / static_cast<float>(highH);
    float rad = fmaxf(0.0f, filterRadius);
    float x = rad / static_cast<float>(lowW);
    float y = rad / static_cast<float>(lowH);

    Vec3f up(0.0f);
    up += SampleBilinearClampedRgb(srcLow, lowW, lowH, u - x, v - y);
    up += SampleBilinearClampedRgb(srcLow, lowW, lowH, u, v - y) * 2.0f;
    up += SampleBilinearClampedRgb(srcLow, lowW, lowH, u + x, v - y);
    up += SampleBilinearClampedRgb(srcLow, lowW, lowH, u - x, v) * 2.0f;
    up += SampleBilinearClampedRgb(srcLow, lowW, lowH, u, v) * 4.0f;
    up += SampleBilinearClampedRgb(srcLow, lowW, lowH, u + x, v) * 2.0f;
    up += SampleBilinearClampedRgb(srcLow, lowW, lowH, u - x, v + y);
    up += SampleBilinearClampedRgb(srcLow, lowW, lowH, u, v + y) * 2.0f;
    up += SampleBilinearClampedRgb(srcLow, lowW, lowH, u + x, v + y);
    up *= (1.0f / 16.0f);

    uint32_t base = i * 3u;
    Vec3f cur(dstHigh[base + 0u], dstHigh[base + 1u], dstHigh[base + 2u]);
    float s = Clamp(scatter, 0.05f, 1.0f);
    Vec3f blended = Max(Lerp(s, cur, up), Vec3f(0.0f));
    dstHigh[base + 0u] = blended.x;
    dstHigh[base + 1u] = blended.y;
    dstHigh[base + 2u] = blended.z;
}

__global__ __launch_bounds__(256, 4) void BakeBloomToLinearKernel(
    const float* srcLinear, const float* bloomMip0, float* outBakedLinear, uint32_t pixelCount,
    float bloomStrength, float invExposureScale) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixelCount) return;

    uint32_t base = i * 3u;
    Vec3f src(srcLinear[base + 0u], srcLinear[base + 1u], srcLinear[base + 2u]);
    if (!IsFinite(src)) {
        src = Vec3f(0.0f);
    }
    Vec3f bloomAdd(0.0f);
    if (bloomMip0 != nullptr && bloomStrength > 0.0f) {
        Vec3f b(bloomMip0[base + 0u], bloomMip0[base + 1u], bloomMip0[base + 2u]);
        if (IsFinite(b)) {
            bloomAdd = b * (bloomStrength * fmaxf(0.0f, invExposureScale));
        }
    }
    Vec3f out = Max(src + bloomAdd, Vec3f(0.0f));
    outBakedLinear[base + 0u] = out.x;
    outBakedLinear[base + 1u] = out.y;
    outBakedLinear[base + 2u] = out.z;
}

} // namespace kernels
} // namespace pbrt
