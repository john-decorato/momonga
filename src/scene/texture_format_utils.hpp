#pragma once

#include "scene/texture.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace pbrt {

inline uint16_t ReadU16Le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

inline int16_t ReadI16Le(const uint8_t* p) {
    const uint16_t bits = ReadU16Le(p);
    int16_t v = 0;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

inline uint16_t ReadU16Be(const uint8_t* p) {
    return (static_cast<uint16_t>(p[0]) << 8u) | static_cast<uint16_t>(p[1]);
}

inline uint32_t ReadU32Le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

inline uint32_t ReadU32Be(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24u) | (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u) | static_cast<uint32_t>(p[3]);
}

inline uint64_t ReadU64Le(const uint8_t* p) {
    return static_cast<uint64_t>(ReadU32Le(p)) | (static_cast<uint64_t>(ReadU32Le(p + 4u)) << 32u);
}

inline float ReadF32Le(const uint8_t* p) {
    const uint32_t bits = ReadU32Le(p);
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

inline float Unorm8ToFloat(uint8_t v) {
    return static_cast<float>(v) * (1.0f / 255.0f);
}

inline float Unorm16ToFloat(uint16_t v) {
    return static_cast<float>(v) * (1.0f / 65535.0f);
}

inline float Unorm32ToFloat(uint32_t v) {
    return static_cast<float>(static_cast<double>(v) / 4294967295.0);
}

inline float Snorm8ToFloat(int8_t v) {
    return std::max(-1.0f, static_cast<float>(v) / 127.0f);
}

inline float Snorm16ToFloat(int16_t v) {
    return std::max(-1.0f, static_cast<float>(v) / 32767.0f);
}

inline void ApplySrgbToLinearRgb(float& r, float& g, float& b) {
    r = SRGBToLinear(r);
    g = SRGBToLinear(g);
    b = SRGBToLinear(b);
}

inline void ApplySrgbToLinearRgb(Vec4f& c) {
    ApplySrgbToLinearRgb(c.x, c.y, c.z);
}

inline Vec4f DecodeRgba8PixelToLinear(const uint8_t* px, bool isSRGB) {
    Vec4f c{Unorm8ToFloat(px[0]), Unorm8ToFloat(px[1]), Unorm8ToFloat(px[2]), Unorm8ToFloat(px[3])};
    if (isSRGB) {
        ApplySrgbToLinearRgb(c);
    }
    return c;
}

inline uint32_t MipDim(uint32_t baseDim, uint32_t level) {
    return std::max(1u, baseDim >> level);
}

inline uint32_t BlockDim4(uint32_t dim) {
    return std::max(1u, (dim + 3u) >> 2u);
}

inline size_t BlockRowPitch(uint32_t width, uint32_t blockBytes) {
    return static_cast<size_t>(BlockDim4(width)) * blockBytes;
}

inline size_t BlockSliceBytes(uint32_t width, uint32_t height, uint32_t blockBytes) {
    return static_cast<size_t>(BlockDim4(width)) * BlockDim4(height) * blockBytes;
}

inline bool IsBlockAligned4(uint32_t width, uint32_t height) {
    return width >= 4u && height >= 4u && (width & 3u) == 0u && (height & 3u) == 0u;
}

inline uint32_t CountMipLevels(uint32_t w, uint32_t h) {
    uint32_t lv = 1u;
    while (w > 1u || h > 1u) {
        w = MipDim(w, 1u);
        h = MipDim(h, 1u);
        ++lv;
    }
    return lv;
}

struct CompressedFormatInfo {
    uint32_t dxgiFormat = 0u;
    uint32_t blockBytes = 0u;
    bool isSRGB = false;
    bool isHDR = false;
    bool isSingleOrDualChannel = false;
};

inline const CompressedFormatInfo& GetCompressedFormatInfo(CompressedTexFormat fmt) {
    static constexpr std::array<CompressedFormatInfo, 15u> kTable = {{
        {0u, 0u, false, false, false},
        {71u, 8u, false, false, false},
        {72u, 8u, true, false, false},
        {74u, 16u, false, false, false},
        {75u, 16u, true, false, false},
        {77u, 16u, false, false, false},
        {78u, 16u, true, false, false},
        {80u, 8u, false, false, true},
        {83u, 16u, false, false, true},
        {95u, 16u, false, true, false},
        {98u, 16u, false, false, false},
        {99u, 16u, true, false, false},
        {81u, 8u, false, false, true},
        {84u, 16u, false, false, true},
        {96u, 16u, false, true, false},
    }};
    const size_t idx = static_cast<size_t>(fmt);
    return (idx < kTable.size()) ? kTable[idx] : kTable[0];
}

enum class UncompressedPixelKind : uint8_t {
    kNone = 0,
    kRgba8 = 1,
    kBgra8 = 2,
    kRgb24 = 3,
    kBgr24 = 4,
    kRg8 = 5,
    kR8 = 6,
    kA8 = 7,
    kL8A8 = 8,
    kRgba8Snorm = 9,
    kR16Unorm = 10,
    kRg16Unorm = 11,
    kRgba16Unorm = 12,
    kRgba16Snorm = 13,
    kR10G10B10A2Unorm = 14,
    kR11G11B10Float = 15,
    kR9G9B9E5SharedExp = 16,
    kR16F = 17,
    kRg16F = 18,
    kRgba16F = 19,
    kR32F = 20,
    kRg32F = 21,
    kRgb32F = 22,
    kRgba32F = 23,
};

struct UncompressedPixelMeta {
    uint32_t bytesPerPixel = 0u;
    bool usesRgba8Storage = false;
    bool isHDR = false;
};

inline const UncompressedPixelMeta& GetUncompressedPixelMeta(UncompressedPixelKind kind) {
    static constexpr std::array<UncompressedPixelMeta, 24u> kTable = {{
        {0u, false, false}, {4u, true, false},  {4u, true, false},  {3u, true, false},
        {3u, true, false},  {2u, true, false},  {1u, true, false},  {1u, true, false},
        {2u, true, false},  {4u, false, false}, {2u, false, false}, {4u, false, false},
        {8u, false, false}, {8u, false, false}, {4u, false, false}, {4u, false, true},
        {4u, false, true},  {2u, false, true},  {4u, false, true},  {8u, false, true},
        {4u, false, true},  {8u, false, true},  {12u, false, true}, {16u, false, true},
    }};
    const size_t idx = static_cast<size_t>(kind);
    return (idx < kTable.size()) ? kTable[idx] : kTable[0];
}

enum class SrgbPolicy : uint8_t {
    kLinear = 0,
    kForceSRGB = 1,
    kCallerSRGB = 2,
    kCallerOrDfdSRGB = 3,
};

struct FormatTableEntry {
    uint32_t formatCode = 0u;
    CompressedTexFormat bcLinear = CompressedTexFormat::kNone;
    CompressedTexFormat bcSrgb = CompressedTexFormat::kNone;
    UncompressedPixelKind pixelKind = UncompressedPixelKind::kNone;
    SrgbPolicy srgbPolicy = SrgbPolicy::kLinear;
    bool forceOpaqueAlpha = false;
};

struct TextureFormatMapping {
    CompressedTexFormat bcFormat = CompressedTexFormat::kNone;
    UncompressedPixelKind pixelKind = UncompressedPixelKind::kNone;
    uint32_t blockBytes = 0u;
    uint32_t bytesPerPixel = 0u;
    bool isSRGB = false;
    bool isHDR = false;
    bool forceOpaqueAlpha = false;

    bool Valid() const {
        return bcFormat != CompressedTexFormat::kNone || pixelKind != UncompressedPixelKind::kNone;
    }
};

inline TextureFormatMapping MakeBcMapping(CompressedTexFormat bcLinear, CompressedTexFormat bcSrgb,
                                          bool useSRGB) {
    const CompressedTexFormat chosen =
        (useSRGB && bcSrgb != CompressedTexFormat::kNone) ? bcSrgb : bcLinear;
    const CompressedFormatInfo& info = GetCompressedFormatInfo(chosen);
    TextureFormatMapping out{};
    out.bcFormat = chosen;
    out.blockBytes = info.blockBytes;
    out.isSRGB = info.isSRGB || useSRGB;
    out.isHDR = info.isHDR;
    return out;
}

inline TextureFormatMapping MakeUncompressedMapping(UncompressedPixelKind kind, bool isSRGB = false,
                                                    bool forceOpaqueAlpha = false) {
    const UncompressedPixelMeta& meta = GetUncompressedPixelMeta(kind);
    TextureFormatMapping out{};
    out.pixelKind = kind;
    out.bytesPerPixel = meta.bytesPerPixel;
    out.isSRGB = isSRGB;
    out.isHDR = meta.isHDR;
    out.forceOpaqueAlpha = forceOpaqueAlpha;
    return out;
}

inline TextureFormatMapping ResolveFormatTable(const FormatTableEntry* table, size_t count,
                                               uint32_t formatCode, bool callerSRGB,
                                               bool dfdSRGB = false) {
    for (size_t i = 0u; i < count; ++i) {
        const FormatTableEntry& e = table[i];
        if (e.formatCode != formatCode) {
            continue;
        }
        bool srgb = false;
        if (e.srgbPolicy == SrgbPolicy::kForceSRGB) {
            srgb = true;
        } else if (e.srgbPolicy == SrgbPolicy::kCallerSRGB) {
            srgb = callerSRGB;
        } else if (e.srgbPolicy == SrgbPolicy::kCallerOrDfdSRGB) {
            srgb = callerSRGB || dfdSRGB;
        }
        if (e.bcLinear != CompressedTexFormat::kNone || e.bcSrgb != CompressedTexFormat::kNone) {
            return MakeBcMapping(e.bcLinear, e.bcSrgb, srgb);
        }
        return MakeUncompressedMapping(e.pixelKind, srgb, e.forceOpaqueAlpha);
    }
    return {};
}

void DecodeUncompressedTextureLayers(const uint8_t* src, uint32_t width, uint32_t height,
                                     uint32_t totalLayers, size_t layerByteStride,
                                     const TextureFormatMapping& fmt, HostTexture* out);

} // namespace pbrt
