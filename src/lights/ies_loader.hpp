#pragma once

#include "scene/texture.hpp"

#include <string>

namespace pbrt {

bool LoadIESProfileFromMemory(const std::string& text, HostTexture* outTex,
                              float* outPeakCandela = nullptr);
bool LoadIESProfileFromFile(const std::string& path, HostTexture* outTex,
                            float* outPeakCandela = nullptr);

} // namespace pbrt
