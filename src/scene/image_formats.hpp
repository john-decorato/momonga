#pragma once

#include "scene/texture.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace pbrt {

bool IsKtx2Memory(const uint8_t* bytes, size_t byteLen);
bool LoadKtx2FromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB, HostTexture* out);
bool LoadKtx2FromFile(const std::string& path, bool isSRGB, HostTexture* out);

bool IsTiffMemory(const uint8_t* bytes, size_t byteLen);
bool LoadTiffFromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB, HostTexture* out);
bool LoadTiffFromFile(const std::string& path, bool isSRGB, HostTexture* out);

bool IsWebpMemory(const uint8_t* bytes, size_t byteLen);
bool LoadWebpFromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB, HostTexture* out);
bool LoadWebpFromFile(const std::string& path, bool isSRGB, HostTexture* out);

} // namespace pbrt
