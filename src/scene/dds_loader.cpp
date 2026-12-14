#include "scene/dds_loader.hpp"

#include "core/io_utils.hpp"
#include "scene/texture_format_utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace pbrt {

namespace {

constexpr uint32_t kDdsMagic = 0x20534444u; // "DDS "
constexpr uint32_t kDdpfAlphaPixels = 0x00000001u;
constexpr uint32_t kDdpfAlpha = 0x00000002u;
constexpr uint32_t kDdpfFourCC = 0x00000004u;
constexpr uint32_t kDdpfRgb = 0x00000040u;
constexpr uint32_t kDdpfLuminance = 0x00020000u;
constexpr uint32_t kDdsdMipMapCount = 0x00020000u;
constexpr uint32_t kDdsCaps2Cubemap = 0x00000200u;
constexpr uint32_t kDx10MiscTextureCube = 0x00000004u;

constexpr uint32_t MakeFourCC(char a, char b, char c, char d) {
    return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24u);
}

float DecodeUnsignedSmallFloat(uint32_t val, uint32_t mantBits) {
    const uint32_t exp = (val >> mantBits) & 0x1Fu;
    const uint32_t mant = val & ((1u << mantBits) - 1u);
    const uint32_t mantShift = 23u - mantBits;
    uint32_t fBits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            return 0.0f;
        }
        uint32_t m = mant;
        uint32_t e = 127u - 14u;
        const uint32_t leadBit = 1u << mantBits;
        while ((m & leadBit) == 0u) {
            m <<= 1u;
            --e;
        }
        m &= (leadBit - 1u);
        fBits = (e << 23u) | (m << mantShift);
    } else if (exp == 31u) {
        fBits = 0x7F800000u | (mant << mantShift);
    } else {
        fBits = ((exp + (127u - 15u)) << 23u) | (mant << mantShift);
    }
    float out = 0.0f;
    std::memcpy(&out, &fBits, sizeof(float));
    return out;
}

float DecodeSharedExpChannel(uint32_t mant, uint32_t exp) {
    const int32_t unbiasedExp = static_cast<int32_t>(exp) - 15 - 9;
    return std::ldexp(static_cast<float>(mant), unbiasedExp);
}

enum class DxgiFormat : uint8_t {
    kUnknown = 0u,
    kR32G32B32A32Float = 2u,
    kR32G32B32Float = 6u,
    kR16G16B16A16Float = 10u,
    kR16G16B16A16Unorm = 11u,
    kR16G16B16A16Snorm = 13u,
    kR32G32Float = 16u,
    kR10G10B10A2Unorm = 24u,
    kR11G11B10Float = 26u,
    kR8G8B8A8Unorm = 28u,
    kR8G8B8A8UnormSrgb = 29u,
    kR8G8B8A8Snorm = 31u,
    kR16G16Float = 34u,
    kR16G16Unorm = 35u,
    kR32Float = 41u,
    kR8G8Unorm = 49u,
    kR16Float = 54u,
    kR16Unorm = 56u,
    kR8Unorm = 61u,
    kA8Unorm = 65u,
    kR9G9B9E5SharedExp = 67u,
    kBC1Typeless = 70u,
    kBC1Unorm = 71u,
    kBC1UnormSrgb = 72u,
    kBC2Typeless = 73u,
    kBC2Unorm = 74u,
    kBC2UnormSrgb = 75u,
    kBC3Typeless = 76u,
    kBC3Unorm = 77u,
    kBC3UnormSrgb = 78u,
    kBC4Typeless = 79u,
    kBC4Unorm = 80u,
    kBC4Snorm = 81u,
    kBC5Typeless = 82u,
    kBC5Unorm = 83u,
    kBC5Snorm = 84u,
    kB8G8R8A8Unorm = 87u,
    kB8G8R8X8Unorm = 88u,
    kB8G8R8A8UnormSrgb = 91u,
    kB8G8R8X8UnormSrgb = 93u,
    kBC6HTypeless = 94u,
    kBC6HUF16 = 95u,
    kBC6HSF16 = 96u,
    kBC7Typeless = 97u,
    kBC7Unorm = 98u,
    kBC7UnormSrgb = 99u,
};

constexpr std::array<FormatTableEntry, 45u> kDxgiFormatTable = {{
    {static_cast<uint32_t>(DxgiFormat::kBC1Typeless), CompressedTexFormat::kBC1,
     CompressedTexFormat::kBC1SRGB, UncompressedPixelKind::kNone, SrgbPolicy::kCallerSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kBC1Unorm), CompressedTexFormat::kBC1,
     CompressedTexFormat::kBC1SRGB, UncompressedPixelKind::kNone, SrgbPolicy::kCallerSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kBC1UnormSrgb), CompressedTexFormat::kBC1SRGB,
     CompressedTexFormat::kBC1SRGB, UncompressedPixelKind::kNone, SrgbPolicy::kForceSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kBC2Typeless), CompressedTexFormat::kBC2,
     CompressedTexFormat::kBC2SRGB, UncompressedPixelKind::kNone, SrgbPolicy::kCallerSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kBC2Unorm), CompressedTexFormat::kBC2,
     CompressedTexFormat::kBC2SRGB, UncompressedPixelKind::kNone, SrgbPolicy::kCallerSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kBC2UnormSrgb), CompressedTexFormat::kBC2SRGB,
     CompressedTexFormat::kBC2SRGB, UncompressedPixelKind::kNone, SrgbPolicy::kForceSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kBC3Typeless), CompressedTexFormat::kBC3,
     CompressedTexFormat::kBC3SRGB, UncompressedPixelKind::kNone, SrgbPolicy::kCallerSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kBC3Unorm), CompressedTexFormat::kBC3,
     CompressedTexFormat::kBC3SRGB, UncompressedPixelKind::kNone, SrgbPolicy::kCallerSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kBC3UnormSrgb), CompressedTexFormat::kBC3SRGB,
     CompressedTexFormat::kBC3SRGB, UncompressedPixelKind::kNone, SrgbPolicy::kForceSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kBC4Typeless), CompressedTexFormat::kBC4,
     CompressedTexFormat::kNone, UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kBC4Unorm), CompressedTexFormat::kBC4,
     CompressedTexFormat::kNone, UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kBC4Snorm), CompressedTexFormat::kBC4S,
     CompressedTexFormat::kNone, UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kBC5Typeless), CompressedTexFormat::kBC5,
     CompressedTexFormat::kNone, UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kBC5Unorm), CompressedTexFormat::kBC5,
     CompressedTexFormat::kNone, UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kBC5Snorm), CompressedTexFormat::kBC5S,
     CompressedTexFormat::kNone, UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kBC6HTypeless), CompressedTexFormat::kBC6H_UF16,
     CompressedTexFormat::kNone, UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kBC6HUF16), CompressedTexFormat::kBC6H_UF16,
     CompressedTexFormat::kNone, UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kBC6HSF16), CompressedTexFormat::kBC6H_SF16,
     CompressedTexFormat::kNone, UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kBC7Typeless), CompressedTexFormat::kBC7,
     CompressedTexFormat::kBC7SRGB, UncompressedPixelKind::kNone, SrgbPolicy::kCallerSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kBC7Unorm), CompressedTexFormat::kBC7,
     CompressedTexFormat::kBC7SRGB, UncompressedPixelKind::kNone, SrgbPolicy::kCallerSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kBC7UnormSrgb), CompressedTexFormat::kBC7SRGB,
     CompressedTexFormat::kBC7SRGB, UncompressedPixelKind::kNone, SrgbPolicy::kForceSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kR8G8B8A8Unorm), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kRgba8, SrgbPolicy::kCallerSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kR8G8B8A8UnormSrgb), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kRgba8, SrgbPolicy::kForceSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kR8G8B8A8Snorm), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kRgba8Snorm, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kB8G8R8A8Unorm), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kBgra8, SrgbPolicy::kCallerSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kB8G8R8X8Unorm), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kBgra8, SrgbPolicy::kCallerSRGB, true},
    {static_cast<uint32_t>(DxgiFormat::kB8G8R8A8UnormSrgb), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kBgra8, SrgbPolicy::kForceSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kB8G8R8X8UnormSrgb), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kBgra8, SrgbPolicy::kForceSRGB, true},
    {static_cast<uint32_t>(DxgiFormat::kR8G8Unorm), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kRg8, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kR8Unorm), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kR8, SrgbPolicy::kCallerSRGB, false},
    {static_cast<uint32_t>(DxgiFormat::kA8Unorm), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kA8, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kR10G10B10A2Unorm), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kR10G10B10A2Unorm, SrgbPolicy::kCallerSRGB,
     false},
    {static_cast<uint32_t>(DxgiFormat::kR11G11B10Float), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kR11G11B10Float, SrgbPolicy::kLinear,
     false},
    {static_cast<uint32_t>(DxgiFormat::kR9G9B9E5SharedExp), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kR9G9B9E5SharedExp, SrgbPolicy::kLinear,
     false},
    {static_cast<uint32_t>(DxgiFormat::kR16Unorm), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kR16Unorm, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kR16G16Unorm), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kRg16Unorm, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kR16G16B16A16Unorm), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kRgba16Unorm, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kR16G16B16A16Snorm), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kRgba16Snorm, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kR16Float), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kR16F, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kR16G16Float), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kRg16F, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kR16G16B16A16Float), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kRgba16F, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kR32Float), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kR32F, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kR32G32Float), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kRg32F, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kR32G32B32Float), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kRgb32F, SrgbPolicy::kLinear, false},
    {static_cast<uint32_t>(DxgiFormat::kR32G32B32A32Float), CompressedTexFormat::kNone,
     CompressedTexFormat::kNone, UncompressedPixelKind::kRgba32F, SrgbPolicy::kLinear, false},
}};

constexpr std::array<FormatTableEntry, 19u> kLegacyFourCcTable = {{
    {MakeFourCC('D', 'X', 'T', '1'), CompressedTexFormat::kBC1, CompressedTexFormat::kBC1SRGB,
     UncompressedPixelKind::kNone, SrgbPolicy::kCallerSRGB, false},
    {MakeFourCC('D', 'X', 'T', '2'), CompressedTexFormat::kBC2, CompressedTexFormat::kBC2SRGB,
     UncompressedPixelKind::kNone, SrgbPolicy::kCallerSRGB, false},
    {MakeFourCC('D', 'X', 'T', '3'), CompressedTexFormat::kBC2, CompressedTexFormat::kBC2SRGB,
     UncompressedPixelKind::kNone, SrgbPolicy::kCallerSRGB, false},
    {MakeFourCC('D', 'X', 'T', '4'), CompressedTexFormat::kBC3, CompressedTexFormat::kBC3SRGB,
     UncompressedPixelKind::kNone, SrgbPolicy::kCallerSRGB, false},
    {MakeFourCC('D', 'X', 'T', '5'), CompressedTexFormat::kBC3, CompressedTexFormat::kBC3SRGB,
     UncompressedPixelKind::kNone, SrgbPolicy::kCallerSRGB, false},
    {MakeFourCC('A', 'T', 'I', '1'), CompressedTexFormat::kBC4, CompressedTexFormat::kNone,
     UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {MakeFourCC('B', 'C', '4', 'U'), CompressedTexFormat::kBC4, CompressedTexFormat::kNone,
     UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {MakeFourCC('B', 'C', '4', 'S'), CompressedTexFormat::kBC4S, CompressedTexFormat::kNone,
     UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {MakeFourCC('A', 'T', 'I', '2'), CompressedTexFormat::kBC5, CompressedTexFormat::kNone,
     UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {MakeFourCC('B', 'C', '5', 'U'), CompressedTexFormat::kBC5, CompressedTexFormat::kNone,
     UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {MakeFourCC('B', 'C', '5', 'S'), CompressedTexFormat::kBC5S, CompressedTexFormat::kNone,
     UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {36u, CompressedTexFormat::kNone, CompressedTexFormat::kNone,
     UncompressedPixelKind::kRgba16Unorm, SrgbPolicy::kLinear, false},
    {110u, CompressedTexFormat::kNone, CompressedTexFormat::kNone,
     UncompressedPixelKind::kRgba16Snorm, SrgbPolicy::kLinear, false},
    {111u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kR16F,
     SrgbPolicy::kLinear, false},
    {112u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kRg16F,
     SrgbPolicy::kLinear, false},
    {113u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kRgba16F,
     SrgbPolicy::kLinear, false},
    {114u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kR32F,
     SrgbPolicy::kLinear, false},
    {115u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kRg32F,
     SrgbPolicy::kLinear, false},
    {116u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kRgba32F,
     SrgbPolicy::kLinear, false},
}};

void DecodeUncompressedSliceToRgba8(const uint8_t* src, size_t pixelCount,
                                    UncompressedPixelKind kind, bool forceOpaqueAlpha,
                                    uint8_t* dst) {
    const uint32_t stride = GetUncompressedPixelMeta(kind).bytesPerPixel;
    for (size_t i = 0u; i < pixelCount; ++i) {
        const uint8_t* p = src + i * stride;
        uint8_t r = 0u;
        uint8_t g = 0u;
        uint8_t b = 0u;
        uint8_t a = 255u;
        switch (kind) {
        case UncompressedPixelKind::kRgba8:
            r = p[0];
            g = p[1];
            b = p[2];
            a = forceOpaqueAlpha ? 255u : p[3];
            break;
        case UncompressedPixelKind::kBgra8:
            r = p[2];
            g = p[1];
            b = p[0];
            a = forceOpaqueAlpha ? 255u : p[3];
            break;
        case UncompressedPixelKind::kRgb24:
            r = p[0];
            g = p[1];
            b = p[2];
            break;
        case UncompressedPixelKind::kBgr24:
            r = p[2];
            g = p[1];
            b = p[0];
            break;
        case UncompressedPixelKind::kRg8:
            r = p[0];
            g = p[1];
            b = 0u;
            break;
        case UncompressedPixelKind::kR8:
            r = p[0];
            g = p[0];
            b = p[0];
            break;
        case UncompressedPixelKind::kA8:
            a = p[0];
            break;
        case UncompressedPixelKind::kL8A8:
            r = p[0];
            g = p[0];
            b = p[0];
            a = p[1];
            break;
        default:
            break;
        }
        dst[i * 4u + 0u] = r;
        dst[i * 4u + 1u] = g;
        dst[i * 4u + 2u] = b;
        dst[i * 4u + 3u] = a;
    }
}

void DecodeUncompressedSliceToLinear(const uint8_t* src, size_t pixelCount,
                                     const TextureFormatMapping& fmt, float* dst) {
    for (size_t i = 0u; i < pixelCount; ++i) {
        const uint8_t* p = src + i * fmt.bytesPerPixel;
        float r = 0.0f;
        float g = 0.0f;
        float b = 0.0f;
        float a = 1.0f;
        switch (fmt.pixelKind) {
        case UncompressedPixelKind::kRgba8Snorm:
            r = Snorm8ToFloat(static_cast<int8_t>(p[0]));
            g = Snorm8ToFloat(static_cast<int8_t>(p[1]));
            b = Snorm8ToFloat(static_cast<int8_t>(p[2]));
            a = Snorm8ToFloat(static_cast<int8_t>(p[3]));
            break;
        case UncompressedPixelKind::kR16Unorm:
            r = Unorm16ToFloat(ReadU16Le(p));
            g = r;
            b = r;
            break;
        case UncompressedPixelKind::kRg16Unorm:
            r = Unorm16ToFloat(ReadU16Le(p + 0u));
            g = Unorm16ToFloat(ReadU16Le(p + 2u));
            break;
        case UncompressedPixelKind::kRgba16Unorm:
            r = Unorm16ToFloat(ReadU16Le(p + 0u));
            g = Unorm16ToFloat(ReadU16Le(p + 2u));
            b = Unorm16ToFloat(ReadU16Le(p + 4u));
            a = Unorm16ToFloat(ReadU16Le(p + 6u));
            break;
        case UncompressedPixelKind::kRgba16Snorm:
            r = Snorm16ToFloat(ReadI16Le(p + 0u));
            g = Snorm16ToFloat(ReadI16Le(p + 2u));
            b = Snorm16ToFloat(ReadI16Le(p + 4u));
            a = Snorm16ToFloat(ReadI16Le(p + 6u));
            break;
        case UncompressedPixelKind::kR10G10B10A2Unorm: {
            const uint32_t w = ReadU32Le(p);
            r = static_cast<float>(w & 0x3FFu) / 1023.0f;
            g = static_cast<float>((w >> 10u) & 0x3FFu) / 1023.0f;
            b = static_cast<float>((w >> 20u) & 0x3FFu) / 1023.0f;
            a = static_cast<float>((w >> 30u) & 0x3u) / 3.0f;
            if (fmt.isSRGB) {
                ApplySrgbToLinearRgb(r, g, b);
            }
            break;
        }
        case UncompressedPixelKind::kR11G11B10Float: {
            const uint32_t w = ReadU32Le(p);
            r = DecodeUnsignedSmallFloat(w & 0x7FFu, 6u);
            g = DecodeUnsignedSmallFloat((w >> 11u) & 0x7FFu, 6u);
            b = DecodeUnsignedSmallFloat((w >> 22u) & 0x3FFu, 5u);
            break;
        }
        case UncompressedPixelKind::kR9G9B9E5SharedExp: {
            const uint32_t w = ReadU32Le(p);
            const uint32_t exp = (w >> 27u) & 0x1Fu;
            r = DecodeSharedExpChannel(w & 0x1FFu, exp);
            g = DecodeSharedExpChannel((w >> 9u) & 0x1FFu, exp);
            b = DecodeSharedExpChannel((w >> 18u) & 0x1FFu, exp);
            break;
        }
        case UncompressedPixelKind::kR16F:
            r = HalfToFloat(ReadU16Le(p));
            g = r;
            b = r;
            break;
        case UncompressedPixelKind::kRg16F:
            r = HalfToFloat(ReadU16Le(p + 0u));
            g = HalfToFloat(ReadU16Le(p + 2u));
            break;
        case UncompressedPixelKind::kRgba16F:
            r = HalfToFloat(ReadU16Le(p + 0u));
            g = HalfToFloat(ReadU16Le(p + 2u));
            b = HalfToFloat(ReadU16Le(p + 4u));
            a = HalfToFloat(ReadU16Le(p + 6u));
            break;
        case UncompressedPixelKind::kR32F:
            r = ReadF32Le(p);
            g = r;
            b = r;
            break;
        case UncompressedPixelKind::kRg32F:
            r = ReadF32Le(p + 0u);
            g = ReadF32Le(p + 4u);
            break;
        case UncompressedPixelKind::kRgb32F:
            r = ReadF32Le(p + 0u);
            g = ReadF32Le(p + 4u);
            b = ReadF32Le(p + 8u);
            break;
        case UncompressedPixelKind::kRgba32F:
            r = ReadF32Le(p + 0u);
            g = ReadF32Le(p + 4u);
            b = ReadF32Le(p + 8u);
            a = ReadF32Le(p + 12u);
            break;
        default:
            break;
        }
        dst[i * 4u + 0u] = r;
        dst[i * 4u + 1u] = g;
        dst[i * 4u + 2u] = b;
        dst[i * 4u + 3u] = a;
    }
}

} // namespace

void DecodeUncompressedTextureLayers(const uint8_t* src, uint32_t width, uint32_t height,
                                     uint32_t totalLayers, size_t layerByteStride,
                                     const TextureFormatMapping& fmt, HostTexture* out) {
    const size_t pixelCount = static_cast<size_t>(width) * height;
    if (GetUncompressedPixelMeta(fmt.pixelKind).usesRgba8Storage) {
        out->rgba8.resize(static_cast<size_t>(totalLayers) * pixelCount * 4u);
        for (uint32_t layer = 0u; layer < totalLayers; ++layer) {
            const uint8_t* layerSrc = src + static_cast<size_t>(layer) * layerByteStride;
            uint8_t* layerDst = out->rgba8.data() + static_cast<size_t>(layer) * pixelCount * 4u;
            DecodeUncompressedSliceToRgba8(layerSrc, pixelCount, fmt.pixelKind,
                                           fmt.forceOpaqueAlpha, layerDst);
        }
        return;
    }
    out->rgbaLinear.resize(static_cast<size_t>(totalLayers) * pixelCount * 4u);
    if (fmt.pixelKind == UncompressedPixelKind::kR10G10B10A2Unorm && fmt.isSRGB) {
        out->isSRGB = false;
    }
    for (uint32_t layer = 0u; layer < totalLayers; ++layer) {
        const uint8_t* layerSrc = src + static_cast<size_t>(layer) * layerByteStride;
        float* layerDst = out->rgbaLinear.data() + static_cast<size_t>(layer) * pixelCount * 4u;
        DecodeUncompressedSliceToLinear(layerSrc, pixelCount, fmt, layerDst);
    }
}

bool IsDdsMemory(const uint8_t* bytes, size_t byteLen) {
    return bytes != nullptr && byteLen >= 128u && ReadU32Le(bytes) == kDdsMagic;
}

bool LoadDdsFromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB, HostTexture* out) {
    if (out == nullptr || !IsDdsMemory(bytes, byteLen)) return false;

    const uint8_t* hdr = bytes + 4u;
    const uint32_t hdrSize = ReadU32Le(hdr + 0u);
    const uint32_t flags = ReadU32Le(hdr + 4u);
    const uint32_t height = ReadU32Le(hdr + 8u);
    const uint32_t width = ReadU32Le(hdr + 12u);
    uint32_t mipCount = ((flags & kDdsdMipMapCount) != 0u) ? ReadU32Le(hdr + 24u) : 1u;
    const uint32_t dwCaps2 = ReadU32Le(hdr + 108u);
    if (hdrSize != 124u || width == 0u || height == 0u || width > 65536u || height > 65536u) {
        return false;
    }
    mipCount = std::clamp(mipCount, 1u, 32u);

    const uint8_t* ddspf = hdr + 72u;
    const uint32_t pfSize = ReadU32Le(ddspf + 0u);
    const uint32_t pfFlags = ReadU32Le(ddspf + 4u);
    const uint32_t pfFourCC = ReadU32Le(ddspf + 8u);
    const uint32_t pfRgbBits = ReadU32Le(ddspf + 12u);
    const uint32_t pfRMask = ReadU32Le(ddspf + 16u);
    const uint32_t pfGMask = ReadU32Le(ddspf + 20u);
    const uint32_t pfBMask = ReadU32Le(ddspf + 24u);
    const uint32_t pfAMask = ReadU32Le(ddspf + 28u);
    if (pfSize != 32u) return false;

    size_t payloadOffset = 128u;
    TextureFormatMapping fmt{};
    bool isCubemap = (dwCaps2 & kDdsCaps2Cubemap) != 0u;
    uint32_t totalLayers = isCubemap ? 6u : 1u;

    if ((pfFlags & kDdpfFourCC) != 0u) {
        if (pfFourCC == MakeFourCC('D', 'X', '1', '0')) {
            if (byteLen < 148u) return false;
            const uint8_t* dx10 = bytes + 128u;
            const uint32_t dxgiFormat = ReadU32Le(dx10 + 0u);
            const uint32_t resourceDimension = ReadU32Le(dx10 + 4u);
            const uint32_t miscFlag = ReadU32Le(dx10 + 8u);
            const uint32_t arraySize = ReadU32Le(dx10 + 12u);
            if (resourceDimension != 0u && resourceDimension != 3u) {
                return false;
            }
            payloadOffset = 148u;
            fmt = ResolveFormatTable(kDxgiFormatTable.data(), kDxgiFormatTable.size(), dxgiFormat,
                                     isSRGB);
            isCubemap = (miscFlag & kDx10MiscTextureCube) != 0u;
            const uint32_t effArray = std::max(1u, arraySize);
            if (effArray > 65536u) return false;
            totalLayers = isCubemap ? (effArray * 6u) : effArray;
        } else {
            fmt = ResolveFormatTable(kLegacyFourCcTable.data(), kLegacyFourCcTable.size(), pfFourCC,
                                     isSRGB);
        }
    } else if ((pfFlags & kDdpfRgb) != 0u && pfRgbBits == 32u) {
        if (pfRMask == 0x000000FFu && pfGMask == 0x0000FF00u && pfBMask == 0x00FF0000u) {
            fmt = MakeUncompressedMapping(UncompressedPixelKind::kRgba8, isSRGB, pfAMask == 0u);
        } else if (pfRMask == 0x00FF0000u && pfGMask == 0x0000FF00u && pfBMask == 0x000000FFu) {
            fmt = MakeUncompressedMapping(UncompressedPixelKind::kBgra8, isSRGB, pfAMask == 0u);
        }
    } else if ((pfFlags & kDdpfRgb) != 0u && pfRgbBits == 24u) {
        if (pfRMask == 0x000000FFu && pfGMask == 0x0000FF00u && pfBMask == 0x00FF0000u) {
            fmt = MakeUncompressedMapping(UncompressedPixelKind::kRgb24, isSRGB);
        } else if (pfRMask == 0x00FF0000u && pfGMask == 0x0000FF00u && pfBMask == 0x000000FFu) {
            fmt = MakeUncompressedMapping(UncompressedPixelKind::kBgr24, isSRGB);
        }
    } else if ((pfFlags & kDdpfLuminance) != 0u && pfRgbBits == 8u) {
        fmt = MakeUncompressedMapping(UncompressedPixelKind::kR8, isSRGB);
    } else if ((pfFlags & kDdpfLuminance) != 0u && (pfFlags & kDdpfAlphaPixels) != 0u &&
               pfRgbBits == 16u) {
        fmt = MakeUncompressedMapping(UncompressedPixelKind::kL8A8, isSRGB);
    } else if ((pfFlags & kDdpfLuminance) != 0u && pfRgbBits == 16u && pfRMask == 0xFFFFu) {
        fmt = MakeUncompressedMapping(UncompressedPixelKind::kR16Unorm);
    } else if ((pfFlags & kDdpfAlpha) != 0u && pfRgbBits == 8u) {
        fmt = MakeUncompressedMapping(UncompressedPixelKind::kA8);
    }

    if (!fmt.Valid()) {
        return false;
    }

    *out = HostTexture{};
    out->width = width;
    out->height = height;
    out->isSRGB = fmt.isSRGB;
    out->isHDR = fmt.isHDR;
    out->isCubemap = isCubemap;
    out->arrayLayers = totalLayers;

    if (fmt.bcFormat != CompressedTexFormat::kNone) {
        out->bcFormat = fmt.bcFormat;
        size_t cur = 0u;
        const size_t totalAvailable = byteLen - payloadOffset;
        for (uint32_t layer = 0u; layer < totalLayers; ++layer) {
            for (uint32_t m = 0u; m < mipCount; ++m) {
                const uint32_t mw = MipDim(width, m);
                const uint32_t mh = MipDim(height, m);
                const size_t sliceBytes = BlockSliceBytes(mw, mh, fmt.blockBytes);
                if (cur + sliceBytes > totalAvailable) {
                    if (totalLayers == 1u && m > 0u) {
                        break;
                    }
                    return false;
                }
                out->bcMips.push_back(CompressedMipSlice{mw, mh, cur, sliceBytes});
                cur += sliceBytes;
            }
        }
        out->bcData.assign(bytes + payloadOffset, bytes + payloadOffset + cur);
        return !out->bcMips.empty();
    }

    const size_t pixelCount = static_cast<size_t>(width) * height;
    const uint8_t* src = bytes + payloadOffset;
    const size_t avail = byteLen - payloadOffset;

    size_t layerByteStride = pixelCount * fmt.bytesPerPixel;
    if (totalLayers > 1u) {
        layerByteStride = 0u;
        for (uint32_t m = 0u; m < mipCount; ++m) {
            layerByteStride +=
                static_cast<size_t>(MipDim(width, m)) * MipDim(height, m) * fmt.bytesPerPixel;
        }
    }
    if (avail < static_cast<size_t>(totalLayers) * layerByteStride ||
        avail < pixelCount * fmt.bytesPerPixel) {
        return false;
    }

    DecodeUncompressedTextureLayers(src, width, height, totalLayers, layerByteStride, fmt, out);
    return true;
}

bool LoadDdsFromFile(const std::string& path, bool isSRGB, HostTexture* out) {
    std::vector<uint8_t> bytes;
    if (!ReadBinaryFile(path, &bytes) || bytes.size() < 128u) {
        return false;
    }
    return LoadDdsFromMemory(bytes.data(), bytes.size(), isSRGB, out);
}

namespace {

void UnpackRgb565(uint16_t c, float outRgb[3]) {
    uint32_t r = (static_cast<uint32_t>(c) >> 11u) & 31u;
    uint32_t g = (static_cast<uint32_t>(c) >> 5u) & 63u;
    uint32_t b = static_cast<uint32_t>(c) & 31u;
    outRgb[0] = static_cast<float>(r) / 31.0f;
    outRgb[1] = static_cast<float>(g) / 63.0f;
    outRgb[2] = static_cast<float>(b) / 31.0f;
}

Vec4f DecodeBc1Block(const uint8_t* blk, uint32_t pIdx, bool forceOpaque4Color, bool isSRGB) {
    uint16_t c0 = ReadU16Le(blk);
    uint16_t c1 = ReadU16Le(blk + 2);
    uint32_t bits = ReadU32Le(blk + 4);
    uint32_t code = (bits >> (pIdx * 2u)) & 3u;

    float rgb0[3]{};
    float rgb1[3]{};
    UnpackRgb565(c0, rgb0);
    UnpackRgb565(c1, rgb1);

    Vec4f res{0.0f, 0.0f, 0.0f, 1.0f};
    if (forceOpaque4Color || c0 > c1) {
        if (code == 0u) {
            res = {rgb0[0], rgb0[1], rgb0[2], 1.0f};
        } else if (code == 1u) {
            res = {rgb1[0], rgb1[1], rgb1[2], 1.0f};
        } else if (code == 2u) {
            res = {(2.0f * rgb0[0] + rgb1[0]) / 3.0f, (2.0f * rgb0[1] + rgb1[1]) / 3.0f,
                   (2.0f * rgb0[2] + rgb1[2]) / 3.0f, 1.0f};
        } else {
            res = {(rgb0[0] + 2.0f * rgb1[0]) / 3.0f, (rgb0[1] + 2.0f * rgb1[1]) / 3.0f,
                   (rgb0[2] + 2.0f * rgb1[2]) / 3.0f, 1.0f};
        }
    } else {
        if (code == 0u) {
            res = {rgb0[0], rgb0[1], rgb0[2], 1.0f};
        } else if (code == 1u) {
            res = {rgb1[0], rgb1[1], rgb1[2], 1.0f};
        } else if (code == 2u) {
            res = {0.5f * (rgb0[0] + rgb1[0]), 0.5f * (rgb0[1] + rgb1[1]),
                   0.5f * (rgb0[2] + rgb1[2]), 1.0f};
        } else {
            res = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    if (isSRGB) {
        ApplySrgbToLinearRgb(res);
    }
    return res;
}

float DecodeBc4Channel(const uint8_t* blk, uint32_t pIdx, float e0, float e1, float invScale,
                       float code6Val) {
    uint64_t idxBits = 0ull;
    for (uint32_t b = 0u; b < 6u; ++b) {
        idxBits |= static_cast<uint64_t>(blk[2u + b]) << (b * 8u);
    }
    uint32_t code = static_cast<uint32_t>((idxBits >> (pIdx * 3u)) & 7ull);
    if (code == 0u) return e0 * invScale;
    if (code == 1u) return e1 * invScale;
    if (e0 > e1) {
        return Lerp(static_cast<float>(code - 1u) / 7.0f, e0, e1) * invScale;
    }
    if (code == 6u) return code6Val;
    if (code == 7u) return 1.0f;
    return Lerp(static_cast<float>(code - 1u) / 5.0f, e0, e1) * invScale;
}

float DecodeBc4UnormBlock(const uint8_t* blk, uint32_t pIdx) {
    return DecodeBc4Channel(blk, pIdx, static_cast<float>(blk[0]), static_cast<float>(blk[1]),
                            1.0f / 255.0f, 0.0f);
}

float DecodeBc4SnormBlock(const uint8_t* blk, uint32_t pIdx) {
    int32_t s0 =
        (blk[0] >= 128u) ? (static_cast<int32_t>(blk[0]) - 256) : static_cast<int32_t>(blk[0]);
    int32_t s1 =
        (blk[1] >= 128u) ? (static_cast<int32_t>(blk[1]) - 256) : static_cast<int32_t>(blk[1]);
    if (s0 == -128) s0 = -127;
    if (s1 == -128) s1 = -127;
    return DecodeBc4Channel(blk, pIdx, static_cast<float>(s0), static_cast<float>(s1),
                            1.0f / 127.0f, -1.0f);
}

struct BcBitReader {
    const uint8_t* data = nullptr;
    uint32_t bitPos = 0u;

    uint32_t Read(uint32_t count) {
        uint32_t out = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            uint32_t byteIdx = bitPos >> 3u;
            uint32_t bitIdx = bitPos & 7u;
            uint32_t b = (static_cast<uint32_t>(data[byteIdx]) >> bitIdx) & 1u;
            out |= (b << i);
            ++bitPos;
        }
        return out;
    }
};

uint32_t Bc7Unquantize(uint32_t val, uint32_t bits) {
    if (bits >= 8u) return val & 0xFFu;
    uint32_t shifted = val << (8u - bits);
    return (shifted | (shifted >> bits)) & 0xFFu;
}

uint32_t Bc7Weight(uint32_t idx, uint32_t idxBits) {
    static constexpr uint32_t kW2[4] = {0u, 21u, 43u, 64u};
    static constexpr uint32_t kW3[8] = {0u, 9u, 18u, 27u, 37u, 46u, 55u, 64u};
    static constexpr uint32_t kW4[16] = {0u,  4u,  9u,  13u, 17u, 21u, 26u, 30u,
                                         34u, 38u, 43u, 47u, 51u, 55u, 60u, 64u};
    if (idxBits == 2u) {
        return kW2[idx & 3u];
    }
    if (idxBits == 3u) {
        return kW3[idx & 7u];
    }
    return kW4[idx & 15u];
}

uint32_t Bc7Interp(uint32_t e0, uint32_t e1, uint32_t idx, uint32_t idxBits) {
    const uint32_t w = Bc7Weight(idx, idxBits);
    return ((64u - w) * e0 + w * e1 + 32u) >> 6u;
}

static constexpr uint16_t kBc7PartitionTable2[64] = {
    0xCCCCu, 0x8888u, 0xEEEEu, 0xECC8u, 0xC880u, 0xFEECu, 0xFEC8u, 0xEC80u, 0xC800u, 0xFFECu,
    0xFE80u, 0xE800u, 0xFFE8u, 0xFF00u, 0xFFF0u, 0xF000u, 0xF710u, 0x008Eu, 0x7100u, 0x08CEu,
    0x008Cu, 0x7310u, 0x3100u, 0x8CCEu, 0x088Cu, 0x3110u, 0x6666u, 0x366Cu, 0x17E8u, 0x0FF0u,
    0x718Eu, 0x399Cu, 0xAAAAu, 0xF0F0u, 0x5A5Au, 0x33CCu, 0x3C3Cu, 0x55AAu, 0x9696u, 0xA55Au,
    0x73CEu, 0x13C8u, 0x324Cu, 0x3BDCu, 0x6996u, 0xC33Cu, 0x9966u, 0x0660u, 0x0272u, 0x04E4u,
    0x4E40u, 0x2720u, 0xC936u, 0x936Cu, 0x39C6u, 0x639Cu, 0x9336u, 0x9CC6u, 0x817Eu, 0xE718u,
    0xCCF0u, 0x0FCCu, 0x7744u, 0xEE22u,
};

static constexpr uint8_t kBc7AnchorIndex2[64] = {
    15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u,
    15u, 2u,  8u,  2u,  2u,  8u,  8u,  15u, 2u,  8u,  2u,  2u,  8u,  8u,  2u,  2u,
    15u, 15u, 6u,  8u,  2u,  8u,  15u, 15u, 2u,  8u,  2u,  2u,  2u,  15u, 15u, 6u,
    6u,  2u,  6u,  8u,  15u, 15u, 2u,  2u,  15u, 15u, 15u, 15u, 15u, 2u,  2u,  15u,
};

static constexpr uint32_t kBc7PartitionTable3[64] = {
    0xAA685050u, 0x6A5A5040u, 0x5A5A4200u, 0x5450A0A8u, 0xA5A50000u, 0xA0A05050u, 0x5555A0A0u,
    0x5A5A5050u, 0xAA550000u, 0xAA555500u, 0xAAAA5500u, 0x90909090u, 0x94949494u, 0xA4A4A4A4u,
    0xA9A59450u, 0x2A0A4250u, 0xA5945040u, 0x0A425054u, 0xA5A5A500u, 0x55A0A0A0u, 0xA8A85454u,
    0x6A6A4040u, 0xA4A45000u, 0x1A1A0500u, 0x0050A4A4u, 0xAAA59090u, 0x14696914u, 0x69691400u,
    0xA08585A0u, 0xAA821414u, 0x50A4A450u, 0x6A5A0200u, 0xA9A58000u, 0x5090A0A8u, 0xA8A09050u,
    0x24242424u, 0x00AA5500u, 0x24924924u, 0x24499224u, 0x50A50A50u, 0x500AA550u, 0xAAAA4444u,
    0x66660000u, 0xA5A0A5A0u, 0x50A050A0u, 0x69286928u, 0x44AAAA44u, 0x66666600u, 0xAA444444u,
    0x54A854A8u, 0x95809580u, 0x96969600u, 0xA85454A8u, 0x80959580u, 0xAA141414u, 0x96960000u,
    0xAAAA1414u, 0xA05050A0u, 0xA0A5A5A0u, 0x96000000u, 0x40804080u, 0xA9A8A9A8u, 0xAAAAAA44u,
    0x2A4A5254u,
};

static constexpr uint8_t kBc7AnchorIndex3a[64] = {
    3u, 3u,  15u, 15u, 8u, 3u,  15u, 15u, 8u,  8u,  6u,  6u,  6u,  5u,  3u,  3u,
    3u, 3u,  8u,  15u, 3u, 3u,  6u,  10u, 5u,  8u,  8u,  6u,  8u,  5u,  15u, 15u,
    8u, 15u, 3u,  5u,  6u, 10u, 8u,  15u, 15u, 3u,  15u, 5u,  15u, 15u, 15u, 15u,
    3u, 15u, 5u,  5u,  5u, 8u,  5u,  10u, 5u,  10u, 8u,  13u, 15u, 12u, 3u,  3u,
};

static constexpr uint8_t kBc7AnchorIndex3b[64] = {
    15u, 8u, 8u,  3u,  15u, 15u, 3u,  8u,  15u, 15u, 15u, 15u, 15u, 15u, 15u, 8u,
    15u, 8u, 15u, 3u,  15u, 8u,  15u, 8u,  3u,  15u, 6u,  10u, 15u, 15u, 10u, 8u,
    15u, 3u, 15u, 10u, 10u, 8u,  9u,  10u, 6u,  15u, 8u,  15u, 3u,  6u,  6u,  8u,
    15u, 3u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u, 3u,  15u, 15u, 8u,
};

uint32_t ReadBlkBits(const uint8_t* blk, uint32_t pos, uint32_t count) {
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        uint32_t p = pos + i;
        uint32_t b = (static_cast<uint32_t>(blk[p >> 3u]) >> (p & 7u)) & 1u;
        out |= (b << i);
    }
    return out;
}

uint32_t ReadBlkBitsRev(const uint8_t* blk, uint32_t pos, uint32_t count) {
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        uint32_t p = pos + i;
        uint32_t b = (static_cast<uint32_t>(blk[p >> 3u]) >> (p & 7u)) & 1u;
        out |= (b << (count - 1u - i));
    }
    return out;
}

int32_t Bc6hSignExtend(uint32_t val, uint32_t bits) {
    uint32_t signBit = 1u << (bits - 1u);
    if ((val & signBit) != 0u) {
        return static_cast<int32_t>(val | (~0u << bits));
    }
    return static_cast<int32_t>(val);
}

uint32_t Bc6hUnquantizeUF16(uint32_t val, uint32_t bits) {
    if (bits >= 15u) return val;
    if (val == 0u) return 0u;
    if (val == ((1u << bits) - 1u)) return 0xFFFFu;
    return ((val << 15u) + 0x4000u) >> (bits - 1u);
}

int32_t Bc6hUnquantizeSF16(int32_t val, uint32_t bits) {
    if (bits >= 16u) return val;
    const bool neg = (val < 0);
    const uint32_t mag = static_cast<uint32_t>(neg ? -val : val);
    const uint32_t maxVal = (1u << (bits - 1u)) - 1u;
    uint32_t unq = 0u;
    if (mag == 0u) {
        unq = 0u;
    } else if (mag >= maxVal) {
        unq = 0x7FFFu;
    } else {
        unq = ((mag << 15u) + 0x4000u) >> (bits - 1u);
    }
    return neg ? -static_cast<int32_t>(unq) : static_cast<int32_t>(unq);
}

Vec4f DecodeBc6hBlock(const uint8_t* blk, uint32_t pIdx, bool isSigned) {
    uint32_t m2 = blk[0] & 0x03u;
    uint32_t m5 = blk[0] & 0x1Fu;
    int modeId = -1;
    if (m2 == 0u) {
        modeId = 0;
    } else if (m2 == 1u) {
        modeId = 1;
    } else {
        switch (m5) {
        case 2u:
            modeId = 2;
            break;
        case 6u:
            modeId = 3;
            break;
        case 10u:
            modeId = 4;
            break;
        case 14u:
            modeId = 5;
            break;
        case 18u:
            modeId = 6;
            break;
        case 22u:
            modeId = 7;
            break;
        case 26u:
            modeId = 8;
            break;
        case 30u:
            modeId = 9;
            break;
        case 3u:
            modeId = 10;
            break;
        case 7u:
            modeId = 11;
            break;
        case 11u:
            modeId = 12;
            break;
        case 15u:
            modeId = 13;
            break;
        default:
            return {0.0f, 0.0f, 0.0f, 1.0f};
        }
    }

    uint32_t r[4]{};
    uint32_t g[4]{};
    uint32_t b[4]{};
    uint32_t epBits = 0u;
    uint32_t dBits[3]{};
    bool transformed = true;
    const bool twoRegion = (modeId <= 9);
    const uint32_t part = twoRegion ? ReadBlkBits(blk, 77u, 5u) : 0u;

    switch (modeId) {
    case 0:
        epBits = 10u;
        dBits[0] = 5u;
        dBits[1] = 5u;
        dBits[2] = 5u;
        r[0] = ReadBlkBits(blk, 5u, 10u);
        g[0] = ReadBlkBits(blk, 15u, 10u);
        b[0] = ReadBlkBits(blk, 25u, 10u);
        r[1] = ReadBlkBits(blk, 35u, 5u);
        g[1] = ReadBlkBits(blk, 45u, 5u);
        b[1] = ReadBlkBits(blk, 55u, 5u);
        r[2] = ReadBlkBits(blk, 65u, 5u);
        g[2] = ReadBlkBits(blk, 41u, 4u) | (ReadBlkBits(blk, 2u, 1u) << 4u);
        b[2] = ReadBlkBits(blk, 61u, 4u) | (ReadBlkBits(blk, 3u, 1u) << 4u);
        r[3] = ReadBlkBits(blk, 71u, 5u);
        g[3] = ReadBlkBits(blk, 51u, 4u) | (ReadBlkBits(blk, 40u, 1u) << 4u);
        b[3] = ReadBlkBits(blk, 50u, 1u) | (ReadBlkBits(blk, 60u, 1u) << 1u) |
               (ReadBlkBits(blk, 70u, 1u) << 2u) | (ReadBlkBits(blk, 76u, 1u) << 3u) |
               (ReadBlkBits(blk, 4u, 1u) << 4u);
        break;
    case 1:
        epBits = 7u;
        dBits[0] = 6u;
        dBits[1] = 6u;
        dBits[2] = 6u;
        r[0] = ReadBlkBits(blk, 5u, 7u);
        g[0] = ReadBlkBits(blk, 15u, 7u);
        b[0] = ReadBlkBits(blk, 25u, 7u);
        r[1] = ReadBlkBits(blk, 35u, 6u);
        g[1] = ReadBlkBits(blk, 45u, 6u);
        b[1] = ReadBlkBits(blk, 55u, 6u);
        r[2] = ReadBlkBits(blk, 65u, 6u);
        g[2] = ReadBlkBits(blk, 41u, 4u) | (ReadBlkBits(blk, 24u, 1u) << 4u) |
               (ReadBlkBits(blk, 2u, 1u) << 5u);
        b[2] = ReadBlkBits(blk, 61u, 4u) | (ReadBlkBits(blk, 14u, 1u) << 4u) |
               (ReadBlkBits(blk, 22u, 1u) << 5u);
        r[3] = ReadBlkBits(blk, 71u, 6u);
        g[3] = ReadBlkBits(blk, 51u, 4u) | (ReadBlkBits(blk, 3u, 2u) << 4u);
        b[3] = ReadBlkBits(blk, 12u, 2u) | (ReadBlkBits(blk, 23u, 1u) << 2u) |
               (ReadBlkBits(blk, 32u, 1u) << 3u) | (ReadBlkBits(blk, 34u, 1u) << 4u) |
               (ReadBlkBits(blk, 33u, 1u) << 5u);
        break;
    case 2:
        epBits = 11u;
        dBits[0] = 5u;
        dBits[1] = 4u;
        dBits[2] = 4u;
        r[0] = ReadBlkBits(blk, 5u, 10u) | (ReadBlkBits(blk, 40u, 1u) << 10u);
        g[0] = ReadBlkBits(blk, 15u, 10u) | (ReadBlkBits(blk, 49u, 1u) << 10u);
        b[0] = ReadBlkBits(blk, 25u, 10u) | (ReadBlkBits(blk, 59u, 1u) << 10u);
        r[1] = ReadBlkBits(blk, 35u, 5u);
        g[1] = ReadBlkBits(blk, 45u, 4u);
        b[1] = ReadBlkBits(blk, 55u, 4u);
        r[2] = ReadBlkBits(blk, 65u, 5u);
        g[2] = ReadBlkBits(blk, 41u, 4u);
        b[2] = ReadBlkBits(blk, 61u, 4u);
        r[3] = ReadBlkBits(blk, 71u, 5u);
        g[3] = ReadBlkBits(blk, 51u, 4u);
        b[3] = ReadBlkBits(blk, 50u, 1u) | (ReadBlkBits(blk, 60u, 1u) << 1u) |
               (ReadBlkBits(blk, 70u, 1u) << 2u) | (ReadBlkBits(blk, 76u, 1u) << 3u);
        break;
    case 3:
        epBits = 11u;
        dBits[0] = 4u;
        dBits[1] = 5u;
        dBits[2] = 4u;
        r[0] = ReadBlkBits(blk, 5u, 10u) | (ReadBlkBits(blk, 39u, 1u) << 10u);
        g[0] = ReadBlkBits(blk, 15u, 10u) | (ReadBlkBits(blk, 50u, 1u) << 10u);
        b[0] = ReadBlkBits(blk, 25u, 10u) | (ReadBlkBits(blk, 59u, 1u) << 10u);
        r[1] = ReadBlkBits(blk, 35u, 4u);
        g[1] = ReadBlkBits(blk, 45u, 5u);
        b[1] = ReadBlkBits(blk, 55u, 4u);
        r[2] = ReadBlkBits(blk, 65u, 4u);
        g[2] = ReadBlkBits(blk, 41u, 4u) | (ReadBlkBits(blk, 75u, 1u) << 4u);
        b[2] = ReadBlkBits(blk, 61u, 4u);
        r[3] = ReadBlkBits(blk, 71u, 4u);
        g[3] = ReadBlkBits(blk, 51u, 4u) | (ReadBlkBits(blk, 40u, 1u) << 4u);
        b[3] = ReadBlkBits(blk, 69u, 1u) | (ReadBlkBits(blk, 60u, 1u) << 1u) |
               (ReadBlkBits(blk, 70u, 1u) << 2u) | (ReadBlkBits(blk, 76u, 1u) << 3u);
        break;
    case 4:
        epBits = 11u;
        dBits[0] = 4u;
        dBits[1] = 4u;
        dBits[2] = 5u;
        r[0] = ReadBlkBits(blk, 5u, 10u) | (ReadBlkBits(blk, 39u, 1u) << 10u);
        g[0] = ReadBlkBits(blk, 15u, 10u) | (ReadBlkBits(blk, 49u, 1u) << 10u);
        b[0] = ReadBlkBits(blk, 25u, 10u) | (ReadBlkBits(blk, 60u, 1u) << 10u);
        r[1] = ReadBlkBits(blk, 35u, 4u);
        g[1] = ReadBlkBits(blk, 45u, 4u);
        b[1] = ReadBlkBits(blk, 55u, 5u);
        r[2] = ReadBlkBits(blk, 65u, 4u);
        g[2] = ReadBlkBits(blk, 41u, 4u);
        b[2] = ReadBlkBits(blk, 61u, 4u) | (ReadBlkBits(blk, 40u, 1u) << 4u);
        r[3] = ReadBlkBits(blk, 71u, 4u);
        g[3] = ReadBlkBits(blk, 51u, 4u);
        b[3] = ReadBlkBits(blk, 50u, 1u) | (ReadBlkBits(blk, 69u, 1u) << 1u) |
               (ReadBlkBits(blk, 70u, 1u) << 2u) | (ReadBlkBits(blk, 76u, 1u) << 3u) |
               (ReadBlkBits(blk, 75u, 1u) << 4u);
        break;
    case 5:
        epBits = 9u;
        dBits[0] = 5u;
        dBits[1] = 5u;
        dBits[2] = 5u;
        r[0] = ReadBlkBits(blk, 5u, 9u);
        g[0] = ReadBlkBits(blk, 15u, 9u);
        b[0] = ReadBlkBits(blk, 25u, 9u);
        r[1] = ReadBlkBits(blk, 35u, 5u);
        g[1] = ReadBlkBits(blk, 45u, 5u);
        b[1] = ReadBlkBits(blk, 55u, 5u);
        r[2] = ReadBlkBits(blk, 65u, 5u);
        g[2] = ReadBlkBits(blk, 41u, 4u) | (ReadBlkBits(blk, 24u, 1u) << 4u);
        b[2] = ReadBlkBits(blk, 61u, 4u) | (ReadBlkBits(blk, 14u, 1u) << 4u);
        r[3] = ReadBlkBits(blk, 71u, 5u);
        g[3] = ReadBlkBits(blk, 51u, 4u) | (ReadBlkBits(blk, 40u, 1u) << 4u);
        b[3] = ReadBlkBits(blk, 50u, 1u) | (ReadBlkBits(blk, 60u, 1u) << 1u) |
               (ReadBlkBits(blk, 70u, 1u) << 2u) | (ReadBlkBits(blk, 76u, 1u) << 3u) |
               (ReadBlkBits(blk, 34u, 1u) << 4u);
        break;
    case 6:
        epBits = 8u;
        dBits[0] = 6u;
        dBits[1] = 5u;
        dBits[2] = 5u;
        r[0] = ReadBlkBits(blk, 5u, 8u);
        g[0] = ReadBlkBits(blk, 15u, 8u);
        b[0] = ReadBlkBits(blk, 25u, 8u);
        r[1] = ReadBlkBits(blk, 35u, 6u);
        g[1] = ReadBlkBits(blk, 45u, 5u);
        b[1] = ReadBlkBits(blk, 55u, 5u);
        r[2] = ReadBlkBits(blk, 65u, 6u);
        g[2] = ReadBlkBits(blk, 41u, 4u) | (ReadBlkBits(blk, 24u, 1u) << 4u);
        b[2] = ReadBlkBits(blk, 61u, 4u) | (ReadBlkBits(blk, 14u, 1u) << 4u);
        r[3] = ReadBlkBits(blk, 71u, 6u);
        g[3] = ReadBlkBits(blk, 51u, 4u) | (ReadBlkBits(blk, 13u, 1u) << 4u);
        b[3] = ReadBlkBits(blk, 50u, 1u) | (ReadBlkBits(blk, 60u, 1u) << 1u) |
               (ReadBlkBits(blk, 23u, 1u) << 2u) | (ReadBlkBits(blk, 33u, 1u) << 3u) |
               (ReadBlkBits(blk, 34u, 1u) << 4u);
        break;
    case 7:
        epBits = 8u;
        dBits[0] = 5u;
        dBits[1] = 6u;
        dBits[2] = 5u;
        r[0] = ReadBlkBits(blk, 5u, 8u);
        g[0] = ReadBlkBits(blk, 15u, 8u);
        b[0] = ReadBlkBits(blk, 25u, 8u);
        r[1] = ReadBlkBits(blk, 35u, 5u);
        g[1] = ReadBlkBits(blk, 45u, 6u);
        b[1] = ReadBlkBits(blk, 55u, 5u);
        r[2] = ReadBlkBits(blk, 65u, 5u);
        g[2] = ReadBlkBits(blk, 41u, 4u) | (ReadBlkBits(blk, 24u, 1u) << 4u) |
               (ReadBlkBits(blk, 23u, 1u) << 5u);
        b[2] = ReadBlkBits(blk, 61u, 4u) | (ReadBlkBits(blk, 14u, 1u) << 4u);
        r[3] = ReadBlkBits(blk, 71u, 5u);
        g[3] = ReadBlkBits(blk, 51u, 4u) | (ReadBlkBits(blk, 40u, 1u) << 4u) |
               (ReadBlkBits(blk, 33u, 1u) << 5u);
        b[3] = ReadBlkBits(blk, 13u, 1u) | (ReadBlkBits(blk, 60u, 1u) << 1u) |
               (ReadBlkBits(blk, 70u, 1u) << 2u) | (ReadBlkBits(blk, 76u, 1u) << 3u) |
               (ReadBlkBits(blk, 34u, 1u) << 4u);
        break;
    case 8:
        epBits = 8u;
        dBits[0] = 5u;
        dBits[1] = 5u;
        dBits[2] = 6u;
        r[0] = ReadBlkBits(blk, 5u, 8u);
        g[0] = ReadBlkBits(blk, 15u, 8u);
        b[0] = ReadBlkBits(blk, 25u, 8u);
        r[1] = ReadBlkBits(blk, 35u, 5u);
        g[1] = ReadBlkBits(blk, 45u, 5u);
        b[1] = ReadBlkBits(blk, 55u, 6u);
        r[2] = ReadBlkBits(blk, 65u, 5u);
        g[2] = ReadBlkBits(blk, 41u, 4u) | (ReadBlkBits(blk, 24u, 1u) << 4u);
        b[2] = ReadBlkBits(blk, 61u, 4u) | (ReadBlkBits(blk, 14u, 1u) << 4u) |
               (ReadBlkBits(blk, 23u, 1u) << 5u);
        r[3] = ReadBlkBits(blk, 71u, 5u);
        g[3] = ReadBlkBits(blk, 51u, 4u) | (ReadBlkBits(blk, 40u, 1u) << 4u);
        b[3] = ReadBlkBits(blk, 50u, 1u) | (ReadBlkBits(blk, 13u, 1u) << 1u) |
               (ReadBlkBits(blk, 70u, 1u) << 2u) | (ReadBlkBits(blk, 76u, 1u) << 3u) |
               (ReadBlkBits(blk, 34u, 1u) << 4u) | (ReadBlkBits(blk, 33u, 1u) << 5u);
        break;
    case 9:
        epBits = 6u;
        transformed = false;
        r[0] = ReadBlkBits(blk, 5u, 6u);
        g[0] = ReadBlkBits(blk, 15u, 6u);
        b[0] = ReadBlkBits(blk, 25u, 6u);
        r[1] = ReadBlkBits(blk, 35u, 6u);
        g[1] = ReadBlkBits(blk, 45u, 6u);
        b[1] = ReadBlkBits(blk, 55u, 6u);
        r[2] = ReadBlkBits(blk, 65u, 6u);
        g[2] = ReadBlkBits(blk, 41u, 4u) | (ReadBlkBits(blk, 24u, 1u) << 4u) |
               (ReadBlkBits(blk, 21u, 1u) << 5u);
        b[2] = ReadBlkBits(blk, 61u, 4u) | (ReadBlkBits(blk, 14u, 1u) << 4u) |
               (ReadBlkBits(blk, 22u, 1u) << 5u);
        r[3] = ReadBlkBits(blk, 71u, 6u);
        g[3] = ReadBlkBits(blk, 51u, 4u) | (ReadBlkBits(blk, 11u, 1u) << 4u) |
               (ReadBlkBits(blk, 31u, 1u) << 5u);
        b[3] = ReadBlkBits(blk, 12u, 2u) | (ReadBlkBits(blk, 23u, 1u) << 2u) |
               (ReadBlkBits(blk, 32u, 1u) << 3u) | (ReadBlkBits(blk, 34u, 1u) << 4u) |
               (ReadBlkBits(blk, 33u, 1u) << 5u);
        break;
    case 10:
        epBits = 10u;
        transformed = false;
        r[0] = ReadBlkBits(blk, 5u, 10u);
        g[0] = ReadBlkBits(blk, 15u, 10u);
        b[0] = ReadBlkBits(blk, 25u, 10u);
        r[1] = ReadBlkBits(blk, 35u, 10u);
        g[1] = ReadBlkBits(blk, 45u, 10u);
        b[1] = ReadBlkBits(blk, 55u, 10u);
        break;
    case 11:
        epBits = 11u;
        dBits[0] = 9u;
        dBits[1] = 9u;
        dBits[2] = 9u;
        r[0] = ReadBlkBits(blk, 5u, 10u) | (ReadBlkBits(blk, 44u, 1u) << 10u);
        g[0] = ReadBlkBits(blk, 15u, 10u) | (ReadBlkBits(blk, 54u, 1u) << 10u);
        b[0] = ReadBlkBits(blk, 25u, 10u) | (ReadBlkBits(blk, 64u, 1u) << 10u);
        r[1] = ReadBlkBits(blk, 35u, 9u);
        g[1] = ReadBlkBits(blk, 45u, 9u);
        b[1] = ReadBlkBits(blk, 55u, 9u);
        break;
    case 12:
        epBits = 12u;
        dBits[0] = 8u;
        dBits[1] = 8u;
        dBits[2] = 8u;
        r[0] = ReadBlkBits(blk, 5u, 10u) | (ReadBlkBitsRev(blk, 43u, 2u) << 10u);
        g[0] = ReadBlkBits(blk, 15u, 10u) | (ReadBlkBitsRev(blk, 53u, 2u) << 10u);
        b[0] = ReadBlkBits(blk, 25u, 10u) | (ReadBlkBitsRev(blk, 63u, 2u) << 10u);
        r[1] = ReadBlkBits(blk, 35u, 8u);
        g[1] = ReadBlkBits(blk, 45u, 8u);
        b[1] = ReadBlkBits(blk, 55u, 8u);
        break;
    case 13:
        epBits = 16u;
        dBits[0] = 4u;
        dBits[1] = 4u;
        dBits[2] = 4u;
        r[0] = ReadBlkBits(blk, 5u, 10u) | (ReadBlkBitsRev(blk, 39u, 6u) << 10u);
        g[0] = ReadBlkBits(blk, 15u, 10u) | (ReadBlkBitsRev(blk, 49u, 6u) << 10u);
        b[0] = ReadBlkBits(blk, 25u, 10u) | (ReadBlkBitsRev(blk, 59u, 6u) << 10u);
        r[1] = ReadBlkBits(blk, 35u, 4u);
        g[1] = ReadBlkBits(blk, 45u, 4u);
        b[1] = ReadBlkBits(blk, 55u, 4u);
        break;
    default:
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }

    const uint32_t epCount = twoRegion ? 4u : 2u;
    int32_t rs[4]{};
    int32_t gs[4]{};
    int32_t bs[4]{};
    rs[0] = isSigned ? Bc6hSignExtend(r[0], epBits) : static_cast<int32_t>(r[0]);
    gs[0] = isSigned ? Bc6hSignExtend(g[0], epBits) : static_cast<int32_t>(g[0]);
    bs[0] = isSigned ? Bc6hSignExtend(b[0], epBits) : static_cast<int32_t>(b[0]);
    if (transformed) {
        const uint32_t mask = (epBits >= 16u) ? 0xFFFFu : ((1u << epBits) - 1u);
        for (uint32_t i = 1u; i < epCount; ++i) {
            const uint32_t mr =
                static_cast<uint32_t>(rs[0] + Bc6hSignExtend(r[i], dBits[0])) & mask;
            const uint32_t mg =
                static_cast<uint32_t>(gs[0] + Bc6hSignExtend(g[i], dBits[1])) & mask;
            const uint32_t mb =
                static_cast<uint32_t>(bs[0] + Bc6hSignExtend(b[i], dBits[2])) & mask;
            rs[i] = isSigned ? Bc6hSignExtend(mr, epBits) : static_cast<int32_t>(mr);
            gs[i] = isSigned ? Bc6hSignExtend(mg, epBits) : static_cast<int32_t>(mg);
            bs[i] = isSigned ? Bc6hSignExtend(mb, epBits) : static_cast<int32_t>(mb);
        }
    } else {
        for (uint32_t i = 1u; i < epCount; ++i) {
            rs[i] = isSigned ? Bc6hSignExtend(r[i], epBits) : static_cast<int32_t>(r[i]);
            gs[i] = isSigned ? Bc6hSignExtend(g[i], epBits) : static_cast<int32_t>(g[i]);
            bs[i] = isSigned ? Bc6hSignExtend(b[i], epBits) : static_cast<int32_t>(b[i]);
        }
    }
    for (uint32_t i = 0u; i < epCount; ++i) {
        if (isSigned) {
            rs[i] = Bc6hUnquantizeSF16(rs[i], epBits);
            gs[i] = Bc6hUnquantizeSF16(gs[i], epBits);
            bs[i] = Bc6hUnquantizeSF16(bs[i], epBits);
        } else {
            rs[i] = static_cast<int32_t>(Bc6hUnquantizeUF16(static_cast<uint32_t>(rs[i]), epBits));
            gs[i] = static_cast<int32_t>(Bc6hUnquantizeUF16(static_cast<uint32_t>(gs[i]), epBits));
            bs[i] = static_cast<int32_t>(Bc6hUnquantizeUF16(static_cast<uint32_t>(bs[i]), epBits));
        }
    }

    const uint32_t subset = twoRegion ? ((kBc7PartitionTable2[part] >> pIdx) & 1u) : 0u;
    const uint32_t anchor1 =
        twoRegion ? static_cast<uint32_t>(kBc7AnchorIndex2[part]) : 0xFFFFFFFFu;
    const uint32_t idxBits = twoRegion ? 3u : 4u;
    uint32_t bitPos = twoRegion ? 82u : 65u;
    uint32_t colorIdx = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        uint32_t cnt = (i == 0u || (twoRegion && i == anchor1)) ? (idxBits - 1u) : idxBits;
        uint32_t v = ReadBlkBits(blk, bitPos, cnt);
        bitPos += cnt;
        if (i == pIdx) colorIdx = v;
    }

    const uint32_t e0 = subset * 2u;
    const uint32_t e1 = e0 + 1u;
    const uint32_t w = Bc7Weight(colorIdx, idxBits);
    auto finishComp = [&](int32_t a, int32_t bVal) -> float {
        if (!isSigned) {
            const uint32_t interp =
                ((64u - w) * static_cast<uint32_t>(a) + w * static_cast<uint32_t>(bVal) + 32u) >>
                6u;
            const uint16_t h = static_cast<uint16_t>((interp * 31u) >> 6u);
            return HalfToFloat(h);
        }
        const int32_t interp =
            (static_cast<int32_t>(64u - w) * a + static_cast<int32_t>(w) * bVal + 32) >> 6;
        uint32_t sign = 0u;
        int32_t mag = interp;
        if (mag < 0) {
            sign = 0x8000u;
            mag = -mag;
        }
        uint32_t hMag = (static_cast<uint32_t>(mag) * 31u) >> 5u;
        if (hMag > 0x7BFFu) {
            hMag = 0x7BFFu;
        }
        return HalfToFloat(static_cast<uint16_t>(sign | hMag));
    };
    return {finishComp(rs[e0], rs[e1]), finishComp(gs[e0], gs[e1]), finishComp(bs[e0], bs[e1]),
            1.0f};
}

Vec4f DecodeBc6hUf16Block(const uint8_t* blk, uint32_t pIdx) {
    return DecodeBc6hBlock(blk, pIdx, false);
}

Vec4f DecodeBc6hSf16Block(const uint8_t* blk, uint32_t pIdx) {
    return DecodeBc6hBlock(blk, pIdx, true);
}

Vec4f DecodeBc7Block(const uint8_t* blk, uint32_t pIdx, bool isSRGB) {
    struct ModeDesc {
        uint32_t ns;
        uint32_t pb;
        uint32_t rb;
        uint32_t isb;
        uint32_t cb;
        uint32_t ab;
        uint32_t epb;
        uint32_t spb;
        uint32_t ib;
        uint32_t ib2;
    };
    static constexpr ModeDesc kModes[8] = {
        {3u, 4u, 0u, 0u, 4u, 0u, 1u, 0u, 3u, 0u}, {2u, 6u, 0u, 0u, 6u, 0u, 0u, 1u, 3u, 0u},
        {3u, 6u, 0u, 0u, 5u, 0u, 0u, 0u, 2u, 0u}, {2u, 6u, 0u, 0u, 7u, 0u, 1u, 0u, 2u, 0u},
        {1u, 0u, 2u, 1u, 5u, 6u, 0u, 0u, 2u, 3u}, {1u, 0u, 2u, 0u, 7u, 8u, 0u, 0u, 2u, 2u},
        {1u, 0u, 0u, 0u, 7u, 7u, 1u, 0u, 4u, 0u}, {2u, 6u, 0u, 0u, 5u, 5u, 1u, 0u, 2u, 0u},
    };

    uint32_t mode = 0u;
    while (mode < 8u && ((blk[0] >> mode) & 1u) == 0u) {
        ++mode;
    }
    if (mode >= 8u) return {0.0f, 0.0f, 0.0f, 0.0f};

    const ModeDesc& m = kModes[mode];
    BcBitReader br{blk, mode + 1u};

    uint32_t partition = (m.pb > 0u) ? br.Read(m.pb) : 0u;
    uint32_t rotation = (m.rb > 0u) ? br.Read(m.rb) : 0u;
    uint32_t idxSel = (m.isb > 0u) ? br.Read(m.isb) : 0u;

    uint32_t epCount = m.ns * 2u;
    uint32_t epR[6]{};
    uint32_t epG[6]{};
    uint32_t epB[6]{};
    uint32_t epA[6]{255u, 255u, 255u, 255u, 255u, 255u};
    for (uint32_t i = 0u; i < epCount; ++i)
        epR[i] = br.Read(m.cb);
    for (uint32_t i = 0u; i < epCount; ++i)
        epG[i] = br.Read(m.cb);
    for (uint32_t i = 0u; i < epCount; ++i)
        epB[i] = br.Read(m.cb);
    if (m.ab > 0u) {
        for (uint32_t i = 0u; i < epCount; ++i)
            epA[i] = br.Read(m.ab);
    }

    uint32_t colorBits = m.cb;
    uint32_t alphaBits = m.ab;
    if (m.epb > 0u) {
        for (uint32_t i = 0u; i < epCount; ++i) {
            uint32_t p = br.Read(1u);
            epR[i] = (epR[i] << 1u) | p;
            epG[i] = (epG[i] << 1u) | p;
            epB[i] = (epB[i] << 1u) | p;
            if (m.ab > 0u) epA[i] = (epA[i] << 1u) | p;
        }
        ++colorBits;
        if (m.ab > 0u) ++alphaBits;
    } else if (m.spb > 0u) {
        for (uint32_t s = 0u; s < m.ns; ++s) {
            uint32_t p = br.Read(1u);
            for (uint32_t e = 0u; e < 2u; ++e) {
                uint32_t idx = s * 2u + e;
                epR[idx] = (epR[idx] << 1u) | p;
                epG[idx] = (epG[idx] << 1u) | p;
                epB[idx] = (epB[idx] << 1u) | p;
            }
        }
        ++colorBits;
    }

    for (uint32_t i = 0u; i < epCount; ++i) {
        epR[i] = Bc7Unquantize(epR[i], colorBits);
        epG[i] = Bc7Unquantize(epG[i], colorBits);
        epB[i] = Bc7Unquantize(epB[i], colorBits);
        if (m.ab > 0u) {
            epA[i] = Bc7Unquantize(epA[i], alphaBits);
        } else {
            epA[i] = 255u;
        }
    }

    uint32_t subset = 0u;
    uint32_t anchor1 = 0xFFFFFFFFu;
    uint32_t anchor2 = 0xFFFFFFFFu;
    if (m.ns == 2u) {
        uint32_t p = partition & 63u;
        subset = (static_cast<uint32_t>(kBc7PartitionTable2[p]) >> pIdx) & 1u;
        anchor1 = kBc7AnchorIndex2[p];
    } else if (m.ns == 3u) {
        uint32_t p = partition & 63u;
        subset = (kBc7PartitionTable3[p] >> (pIdx * 2u)) & 3u;
        anchor1 = kBc7AnchorIndex3a[p];
        anchor2 = kBc7AnchorIndex3b[p];
    }

    uint32_t colorIdx = 0u;
    uint32_t alphaIdx = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        bool isAnchor = (i == 0u) || (m.ns >= 2u && i == anchor1) || (m.ns >= 3u && i == anchor2);
        uint32_t bits = isAnchor ? (m.ib - 1u) : m.ib;
        uint32_t v = br.Read(bits);
        if (i == pIdx) colorIdx = v;
    }
    if (m.ib2 > 0u) {
        for (uint32_t i = 0u; i < 16u; ++i) {
            uint32_t bits = (i == 0u) ? (m.ib2 - 1u) : m.ib2;
            uint32_t v = br.Read(bits);
            if (i == pIdx) alphaIdx = v;
        }
    } else {
        alphaIdx = colorIdx;
    }

    uint32_t cBits = m.ib;
    uint32_t aBits = (m.ib2 > 0u) ? m.ib2 : m.ib;
    if (idxSel != 0u) {
        std::swap(colorIdx, alphaIdx);
        std::swap(cBits, aBits);
    }

    uint32_t e0 = subset * 2u;
    uint32_t e1 = e0 + 1u;
    uint32_t r = Bc7Interp(epR[e0], epR[e1], colorIdx, cBits);
    uint32_t g = Bc7Interp(epG[e0], epG[e1], colorIdx, cBits);
    uint32_t b = Bc7Interp(epB[e0], epB[e1], colorIdx, cBits);
    uint32_t a = Bc7Interp(epA[e0], epA[e1], alphaIdx, aBits);

    if (rotation == 1u) {
        std::swap(r, a);
    } else if (rotation == 2u) {
        std::swap(g, a);
    } else if (rotation == 3u) {
        std::swap(b, a);
    }

    Vec4f res{Unorm8ToFloat(static_cast<uint8_t>(r)), Unorm8ToFloat(static_cast<uint8_t>(g)),
              Unorm8ToFloat(static_cast<uint8_t>(b)), Unorm8ToFloat(static_cast<uint8_t>(a))};
    if (isSRGB) {
        ApplySrgbToLinearRgb(res);
    }
    return res;
}

} // namespace

uint32_t CompressedTexFormatToDxgi(CompressedTexFormat fmt) {
    return GetCompressedFormatInfo(fmt).dxgiFormat;
}

bool DecodeBCnTexel(uint32_t dxgiFormat, const uint8_t* mipData, uint32_t mipWidth,
                    uint32_t mipHeight, uint32_t x, uint32_t y, Vec4f* outRgba) {
    if (mipData == nullptr || outRgba == nullptr || mipWidth == 0u || mipHeight == 0u ||
        dxgiFormat > 255u) {
        return false;
    }
    uint32_t cx = std::min(x, mipWidth - 1u);
    uint32_t cy = std::min(y, mipHeight - 1u);
    uint32_t bx = cx >> 2u;
    uint32_t by = cy >> 2u;
    uint32_t lx = cx & 3u;
    uint32_t ly = cy & 3u;
    uint32_t pIdx = ly * 4u + lx;
    uint32_t blocksX = BlockDim4(mipWidth);
    size_t blockIdx = static_cast<size_t>(by) * blocksX + bx;

    const auto fmt = static_cast<DxgiFormat>(dxgiFormat);
    switch (fmt) {
    case DxgiFormat::kBC1Typeless:
    case DxgiFormat::kBC1Unorm:
    case DxgiFormat::kBC1UnormSrgb:
        *outRgba =
            DecodeBc1Block(mipData + blockIdx * 8u, pIdx, false, fmt == DxgiFormat::kBC1UnormSrgb);
        return true;
    case DxgiFormat::kBC2Typeless:
    case DxgiFormat::kBC2Unorm:
    case DxgiFormat::kBC2UnormSrgb: {
        const uint8_t* blk = mipData + blockIdx * 16u;
        Vec4f c = DecodeBc1Block(blk + 8u, pIdx, true, fmt == DxgiFormat::kBC2UnormSrgb);
        uint16_t rowA = ReadU16Le(blk + static_cast<size_t>(ly) * 2u);
        uint32_t a4 = (static_cast<uint32_t>(rowA) >> (lx * 4u)) & 0xFu;
        c.w = static_cast<float>(a4) / 15.0f;
        *outRgba = c;
        return true;
    }
    case DxgiFormat::kBC3Typeless:
    case DxgiFormat::kBC3Unorm:
    case DxgiFormat::kBC3UnormSrgb: {
        const uint8_t* blk = mipData + blockIdx * 16u;
        Vec4f c = DecodeBc1Block(blk + 8u, pIdx, true, fmt == DxgiFormat::kBC3UnormSrgb);
        c.w = DecodeBc4UnormBlock(blk, pIdx);
        *outRgba = c;
        return true;
    }
    case DxgiFormat::kBC4Typeless:
    case DxgiFormat::kBC4Unorm: {
        float r = DecodeBc4UnormBlock(mipData + blockIdx * 8u, pIdx);
        *outRgba = {r, r, r, 1.0f};
        return true;
    }
    case DxgiFormat::kBC4Snorm: {
        float r = DecodeBc4SnormBlock(mipData + blockIdx * 8u, pIdx);
        *outRgba = {r, r, r, 1.0f};
        return true;
    }
    case DxgiFormat::kBC5Typeless:
    case DxgiFormat::kBC5Unorm: {
        const uint8_t* blk = mipData + blockIdx * 16u;
        float r = DecodeBc4UnormBlock(blk, pIdx);
        float g = DecodeBc4UnormBlock(blk + 8u, pIdx);
        *outRgba = {r, g, 0.0f, 1.0f};
        return true;
    }
    case DxgiFormat::kBC5Snorm: {
        const uint8_t* blk = mipData + blockIdx * 16u;
        float r = DecodeBc4SnormBlock(blk, pIdx);
        float g = DecodeBc4SnormBlock(blk + 8u, pIdx);
        *outRgba = {r, g, 0.0f, 1.0f};
        return true;
    }
    case DxgiFormat::kBC6HTypeless:
    case DxgiFormat::kBC6HUF16:
        *outRgba = DecodeBc6hUf16Block(mipData + blockIdx * 16u, pIdx);
        return true;
    case DxgiFormat::kBC6HSF16:
        *outRgba = DecodeBc6hSf16Block(mipData + blockIdx * 16u, pIdx);
        return true;
    case DxgiFormat::kBC7Typeless:
    case DxgiFormat::kBC7Unorm:
    case DxgiFormat::kBC7UnormSrgb:
        *outRgba = DecodeBc7Block(mipData + blockIdx * 16u, pIdx, fmt == DxgiFormat::kBC7UnormSrgb);
        return true;
    default:
        return false;
    }
}

} // namespace pbrt
