#pragma once

#include "scene/texture.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace pbrt {

bool IsDdsMemory(const uint8_t* bytes, size_t byteLen);
bool LoadDdsFromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB, HostTexture* out);
bool LoadDdsFromFile(const std::string& path, bool isSRGB, HostTexture* out);

} // namespace pbrt
