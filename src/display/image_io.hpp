#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace pbrt {

struct ExrLayer {
    std::string prefix; // e.g. "" for beauty, "albedo", "normal", "depth"
    const float* data = nullptr;
    uint32_t channels = 3u; // 1 or 3
};

bool SavePNG(const std::string& path, uint32_t width, uint32_t height, const uint8_t* rgba8);
bool SaveEXR(const std::string& path, uint32_t width, uint32_t height, const float* rgbFloat);
bool SaveMultiLayerEXR(const std::string& path, uint32_t width, uint32_t height,
                       const std::vector<ExrLayer>& layers);

} // namespace pbrt
