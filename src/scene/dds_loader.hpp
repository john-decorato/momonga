#pragma once

#include "scene/texture.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace pbrt {

bool IsDdsMemory(const uint8_t* bytes, size_t byteLen);
bool LoadDdsFromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB, HostTexture* out);
bool LoadDdsFromFile(const std::string& path, bool isSRGB, HostTexture* out);

uint32_t CompressedTexFormatToDxgi(CompressedTexFormat fmt);
bool DecodeBCnTexel(uint32_t dxgiFormat, const uint8_t* mipData, uint32_t mipWidth,
                    uint32_t mipHeight, uint32_t x, uint32_t y, Vec4f* outRgba);

} // namespace pbrt
