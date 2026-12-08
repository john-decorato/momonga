#pragma once

#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"

#include <cstdint>

namespace pbrt {
namespace kernels {

__global__ __launch_bounds__(256, 4) void BloomBrightPassKernel(const float* linearColor,
                                                                float* outBright,
                                                                uint32_t pixelCount,
                                                                float threshold) {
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
    float lum = Luminance(c);
    float excess = fmaxf(0.0f, lum - threshold);
    float scale = (lum > 1e-6f) ? (excess / lum) : 0.0f;
    // Soft knee compression for smooth bloom highlights
    scale = Clamp(scale, 0.0f, 8.0f);
    outBright[base + 0u] = c.x * scale;
    outBright[base + 1u] = c.y * scale;
    outBright[base + 2u] = c.z * scale;
}

__global__ __launch_bounds__(256, 4) void BloomBlurSeparableKernel(const float* inRgb,
                                                                   float* outRgb, uint32_t width,
                                                                   uint32_t height, bool horizontal,
                                                                   int radiusStep) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = width * height;
    if (i >= total) return;

    int x = static_cast<int>(i % width);
    int y = static_cast<int>(i / width);

    constexpr float kWeights[7] = {0.19648255f, 0.17466632f, 0.12098536f, 0.06559061f,
                                   0.02783468f, 0.00924472f, 0.00343703f};
    Vec3f sum(0.0f);
    for (int k = -6; k <= 6; ++k) {
        int sx = horizontal ? Clamp(x + k * radiusStep, 0, static_cast<int>(width) - 1) : x;
        int sy = horizontal ? y : Clamp(y + k * radiusStep, 0, static_cast<int>(height) - 1);
        uint32_t idx = (static_cast<uint32_t>(sy) * width + static_cast<uint32_t>(sx)) * 3u;
        float w = kWeights[(k < 0) ? -k : k];
        sum.x += inRgb[idx + 0u] * w;
        sum.y += inRgb[idx + 1u] * w;
        sum.z += inRgb[idx + 2u] * w;
    }
    uint32_t outBase = i * 3u;
    outRgb[outBase + 0u] = sum.x;
    outRgb[outBase + 1u] = sum.y;
    outRgb[outBase + 2u] = sum.z;
}

} // namespace kernels
} // namespace pbrt
