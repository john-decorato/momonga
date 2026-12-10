#pragma once

#include "scene/texture.hpp"

#include <string>

namespace pbrt {

struct IESProfileInfo {
    float peakCandela = 0.0f;
    float fluxScale = 1.0f;
    float cosThetaE = -1.0f;
    int photometricType = 1;
    float tiltMultiplier = 1.0f;
};

bool LoadIESProfileFromMemory(const std::string& text, HostTexture* outTex,
                              float* outPeakCandela = nullptr, IESProfileInfo* outInfo = nullptr,
                              float tiltDeg = 0.0f, const std::string& baseDir = "");
bool LoadIESProfileFromFile(const std::string& path, HostTexture* outTex,
                            float* outPeakCandela = nullptr, IESProfileInfo* outInfo = nullptr,
                            float tiltDeg = 0.0f, const std::string& baseDir = "");

} // namespace pbrt
