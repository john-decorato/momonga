#pragma once

#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace pbrt {

struct FilmBuffer;

struct ExrLayer {
    std::string prefix; // e.g. "" for beauty, "albedo", "normal", "depth"
    const float* data = nullptr;
    uint32_t channels = 3u;
};

struct ExrStringAttr {
    std::string name;
    std::string value;
};

bool SavePNG(const std::string& path, uint32_t width, uint32_t height, const uint8_t* rgba8);
bool SaveEXR(const std::string& path, uint32_t width, uint32_t height, const float* rgbFloat);
bool SaveMultiLayerEXR(const std::string& path, uint32_t width, uint32_t height,
                       const std::vector<ExrLayer>& layers,
                       const std::vector<ExrStringAttr>& stringAttrs = {});

template <typename IntegratorT, typename SettingsT>
inline bool ExportFilmPng(const std::string& path, IntegratorT& integrator, uint32_t width,
                          uint32_t height, const SettingsT& settings, bool hasDenoised) {
    if (width == 0u || height == 0u) return false;
    const size_t pixelCount = static_cast<size_t>(width) * height;
    DeviceBuffer<uchar4> deviceRgba(pixelCount);
    integrator.TonemapToRGBA8Async(deviceRgba.Data(), width, height, settings, hasDenoised, false);
    CUDA_CHECK(cudaStreamSynchronize(integrator.Stream()));
    std::vector<uchar4> hostRgba(pixelCount);
    deviceRgba.Download(hostRgba.data(), pixelCount);
    return SavePNG(path, width, height, reinterpret_cast<const uint8_t*>(hostRgba.data()));
}

bool ExportFilmExr(const std::string& path, const FilmBuffer& film, uint32_t width, uint32_t height,
                   bool useDenoised, bool multilayer, cudaStream_t stream = nullptr);

} // namespace pbrt
