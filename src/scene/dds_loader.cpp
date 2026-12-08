#include "scene/dds_loader.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <vector>

namespace pbrt {

namespace {

constexpr uint32_t kDdsMagic = 0x20534444u; // "DDS "
constexpr uint32_t kDdpfFourCC = 0x00000004u;
constexpr uint32_t kDdpfRgb = 0x00000040u;
constexpr uint32_t kDdsdMipMapCount = 0x00020000u;

constexpr uint32_t MakeFourCC(char a, char b, char c, char d) {
    return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

uint32_t ReadU32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint16_t ReadU16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

float ReadF32(const uint8_t* p) {
    float v = 0.0f;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

float HalfToFloat(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

enum class UncompressedPixelKind : uint8_t {
    kNone = 0,
    kRgba8 = 1,
    kBgra8 = 2,
    kRgba16F = 3,
    kRgba32F = 4,
};

struct DdsFormatMapping {
    CompressedTexFormat bcFormat = CompressedTexFormat::kNone;
    uint32_t blockBytes = 0;
    bool isSRGB = false;
    bool isHDR = false;
    UncompressedPixelKind uncompressed = UncompressedPixelKind::kNone;
};

DdsFormatMapping MapDxgiFormat(uint32_t dxgi, bool callerSRGB) {
    DdsFormatMapping m{};
    switch (dxgi) {
    case 70: // DXGI_FORMAT_BC1_TYPELESS
    case 71: // DXGI_FORMAT_BC1_UNORM
        m.bcFormat = callerSRGB ? CompressedTexFormat::kBC1SRGB : CompressedTexFormat::kBC1;
        m.blockBytes = 8;
        m.isSRGB = callerSRGB;
        break;
    case 72: // DXGI_FORMAT_BC1_UNORM_SRGB
        m.bcFormat = CompressedTexFormat::kBC1SRGB;
        m.blockBytes = 8;
        m.isSRGB = true;
        break;
    case 73: // DXGI_FORMAT_BC2_TYPELESS
    case 74: // DXGI_FORMAT_BC2_UNORM
        m.bcFormat = callerSRGB ? CompressedTexFormat::kBC2SRGB : CompressedTexFormat::kBC2;
        m.blockBytes = 16;
        m.isSRGB = callerSRGB;
        break;
    case 75: // DXGI_FORMAT_BC2_UNORM_SRGB
        m.bcFormat = CompressedTexFormat::kBC2SRGB;
        m.blockBytes = 16;
        m.isSRGB = true;
        break;
    case 76: // DXGI_FORMAT_BC3_TYPELESS
    case 77: // DXGI_FORMAT_BC3_UNORM
        m.bcFormat = callerSRGB ? CompressedTexFormat::kBC3SRGB : CompressedTexFormat::kBC3;
        m.blockBytes = 16;
        m.isSRGB = callerSRGB;
        break;
    case 78: // DXGI_FORMAT_BC3_UNORM_SRGB
        m.bcFormat = CompressedTexFormat::kBC3SRGB;
        m.blockBytes = 16;
        m.isSRGB = true;
        break;
    case 79: // DXGI_FORMAT_BC4_TYPELESS
    case 80: // DXGI_FORMAT_BC4_UNORM
        m.bcFormat = CompressedTexFormat::kBC4;
        m.blockBytes = 8;
        break;
    case 82: // DXGI_FORMAT_BC5_TYPELESS
    case 83: // DXGI_FORMAT_BC5_UNORM
        m.bcFormat = CompressedTexFormat::kBC5;
        m.blockBytes = 16;
        break;
    case 94: // DXGI_FORMAT_BC6H_TYPELESS
    case 95: // DXGI_FORMAT_BC6H_UF16
        m.bcFormat = CompressedTexFormat::kBC6H_UF16;
        m.blockBytes = 16;
        m.isHDR = true;
        break;
    case 97: // DXGI_FORMAT_BC7_TYPELESS
    case 98: // DXGI_FORMAT_BC7_UNORM
        m.bcFormat = callerSRGB ? CompressedTexFormat::kBC7SRGB : CompressedTexFormat::kBC7;
        m.blockBytes = 16;
        m.isSRGB = callerSRGB;
        break;
    case 99: // DXGI_FORMAT_BC7_UNORM_SRGB
        m.bcFormat = CompressedTexFormat::kBC7SRGB;
        m.blockBytes = 16;
        m.isSRGB = true;
        break;
    case 28: // DXGI_FORMAT_R8G8B8A8_UNORM
        m.uncompressed = UncompressedPixelKind::kRgba8;
        m.isSRGB = callerSRGB;
        break;
    case 29: // DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        m.uncompressed = UncompressedPixelKind::kRgba8;
        m.isSRGB = true;
        break;
    case 87: // DXGI_FORMAT_B8G8R8A8_UNORM
        m.uncompressed = UncompressedPixelKind::kBgra8;
        m.isSRGB = callerSRGB;
        break;
    case 91: // DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        m.uncompressed = UncompressedPixelKind::kBgra8;
        m.isSRGB = true;
        break;
    case 10: // DXGI_FORMAT_R16G16B16A16_FLOAT
        m.uncompressed = UncompressedPixelKind::kRgba16F;
        m.isHDR = true;
        break;
    case 2: // DXGI_FORMAT_R32G32B32A32_FLOAT
        m.uncompressed = UncompressedPixelKind::kRgba32F;
        m.isHDR = true;
        break;
    default:
        break;
    }
    return m;
}

} // namespace

bool IsDdsMemory(const uint8_t* bytes, size_t byteLen) {
    return bytes != nullptr && byteLen >= 128 && ReadU32(bytes) == kDdsMagic;
}

bool LoadDdsFromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB, HostTexture* out) {
    if (out == nullptr || !IsDdsMemory(bytes, byteLen)) return false;

    const uint8_t* hdr = bytes + 4;
    uint32_t hdrSize = ReadU32(hdr + 0);
    uint32_t flags = ReadU32(hdr + 4);
    uint32_t height = ReadU32(hdr + 8);
    uint32_t width = ReadU32(hdr + 12);
    uint32_t mipCount = ((flags & kDdsdMipMapCount) != 0u) ? ReadU32(hdr + 24) : 1u;
    if (hdrSize != 124u || width == 0u || height == 0u) return false;
    mipCount = std::max(1u, mipCount);

    const uint8_t* ddspf = hdr + 72;
    uint32_t pfSize = ReadU32(ddspf + 0);
    uint32_t pfFlags = ReadU32(ddspf + 4);
    uint32_t pfFourCC = ReadU32(ddspf + 8);
    uint32_t pfRgbBits = ReadU32(ddspf + 12);
    uint32_t pfRMask = ReadU32(ddspf + 16);
    uint32_t pfGMask = ReadU32(ddspf + 20);
    uint32_t pfBMask = ReadU32(ddspf + 24);
    uint32_t pfAMask = ReadU32(ddspf + 28);
    if (pfSize != 32u) return false;

    size_t payloadOffset = 128u;
    DdsFormatMapping fmt{};
    bool forceOpaqueAlpha = false;

    if ((pfFlags & kDdpfFourCC) != 0u) {
        if (pfFourCC == MakeFourCC('D', 'X', '1', '0')) {
            if (byteLen < 148u) return false;
            const uint8_t* dx10 = bytes + 128;
            uint32_t dxgiFormat = ReadU32(dx10 + 0);
            payloadOffset = 148u;
            fmt = MapDxgiFormat(dxgiFormat, isSRGB);
        } else if (pfFourCC == MakeFourCC('D', 'X', 'T', '1')) {
            fmt.bcFormat = isSRGB ? CompressedTexFormat::kBC1SRGB : CompressedTexFormat::kBC1;
            fmt.blockBytes = 8;
            fmt.isSRGB = isSRGB;
        } else if (pfFourCC == MakeFourCC('D', 'X', 'T', '2') ||
                   pfFourCC == MakeFourCC('D', 'X', 'T', '3')) {
            fmt.bcFormat = isSRGB ? CompressedTexFormat::kBC2SRGB : CompressedTexFormat::kBC2;
            fmt.blockBytes = 16;
            fmt.isSRGB = isSRGB;
        } else if (pfFourCC == MakeFourCC('D', 'X', 'T', '4') ||
                   pfFourCC == MakeFourCC('D', 'X', 'T', '5')) {
            fmt.bcFormat = isSRGB ? CompressedTexFormat::kBC3SRGB : CompressedTexFormat::kBC3;
            fmt.blockBytes = 16;
            fmt.isSRGB = isSRGB;
        } else if (pfFourCC == MakeFourCC('A', 'T', 'I', '1') ||
                   pfFourCC == MakeFourCC('B', 'C', '4', 'U')) {
            fmt.bcFormat = CompressedTexFormat::kBC4;
            fmt.blockBytes = 8;
        } else if (pfFourCC == MakeFourCC('A', 'T', 'I', '2') ||
                   pfFourCC == MakeFourCC('B', 'C', '5', 'U')) {
            fmt.bcFormat = CompressedTexFormat::kBC5;
            fmt.blockBytes = 16;
        } else if (pfFourCC == 113u) { // D3DFMT_A16B16G16R16F
            fmt.uncompressed = UncompressedPixelKind::kRgba16F;
            fmt.isHDR = true;
        } else if (pfFourCC == 116u) { // D3DFMT_A32B32G32R32F
            fmt.uncompressed = UncompressedPixelKind::kRgba32F;
            fmt.isHDR = true;
        }
    } else if ((pfFlags & kDdpfRgb) != 0u && pfRgbBits == 32u) {
        if (pfRMask == 0x000000FFu && pfGMask == 0x0000FF00u && pfBMask == 0x00FF0000u) {
            fmt.uncompressed = UncompressedPixelKind::kRgba8;
            fmt.isSRGB = isSRGB;
            forceOpaqueAlpha = (pfAMask == 0u);
        } else if (pfRMask == 0x00FF0000u && pfGMask == 0x0000FF00u && pfBMask == 0x000000FFu) {
            fmt.uncompressed = UncompressedPixelKind::kBgra8;
            fmt.isSRGB = isSRGB;
            forceOpaqueAlpha = (pfAMask == 0u);
        }
    }

    if (fmt.bcFormat == CompressedTexFormat::kNone &&
        fmt.uncompressed == UncompressedPixelKind::kNone) {
        return false;
    }

    *out = HostTexture{};
    out->width = width;
    out->height = height;
    out->isSRGB = fmt.isSRGB;
    out->isHDR = fmt.isHDR;

    if (fmt.bcFormat != CompressedTexFormat::kNone) {
        out->bcFormat = fmt.bcFormat;
        size_t cur = 0;
        size_t totalAvailable = byteLen - payloadOffset;
        for (uint32_t m = 0; m < mipCount; ++m) {
            uint32_t mw = std::max(1u, width >> m);
            uint32_t mh = std::max(1u, height >> m);
            uint32_t bw = std::max(1u, (mw + 3u) / 4u);
            uint32_t bh = std::max(1u, (mh + 3u) / 4u);
            size_t sliceBytes = static_cast<size_t>(bw) * bh * fmt.blockBytes;
            if (cur + sliceBytes > totalAvailable) {
                if (m == 0) return false;
                break;
            }
            out->bcMips.push_back(CompressedMipSlice{mw, mh, cur, sliceBytes});
            cur += sliceBytes;
        }
        out->bcData.assign(bytes + payloadOffset, bytes + payloadOffset + cur);
        return !out->bcMips.empty();
    }

    size_t pixelCount = static_cast<size_t>(width) * height;
    const uint8_t* src = bytes + payloadOffset;
    size_t avail = byteLen - payloadOffset;

    if (fmt.uncompressed == UncompressedPixelKind::kRgba8 ||
        fmt.uncompressed == UncompressedPixelKind::kBgra8) {
        if (avail < pixelCount * 4u) return false;
        out->rgba8.resize(pixelCount * 4u);
        if (fmt.uncompressed == UncompressedPixelKind::kRgba8 && !forceOpaqueAlpha) {
            std::memcpy(out->rgba8.data(), src, pixelCount * 4u);
        } else {
            bool swapBR = (fmt.uncompressed == UncompressedPixelKind::kBgra8);
            for (size_t i = 0; i < pixelCount; ++i) {
                uint8_t c0 = src[i * 4 + 0];
                uint8_t c1 = src[i * 4 + 1];
                uint8_t c2 = src[i * 4 + 2];
                uint8_t c3 = forceOpaqueAlpha ? 255u : src[i * 4 + 3];
                out->rgba8[i * 4 + 0] = swapBR ? c2 : c0;
                out->rgba8[i * 4 + 1] = c1;
                out->rgba8[i * 4 + 2] = swapBR ? c0 : c2;
                out->rgba8[i * 4 + 3] = c3;
            }
        }
        return true;
    }

    if (fmt.uncompressed == UncompressedPixelKind::kRgba16F) {
        if (avail < pixelCount * 8u) return false;
        out->rgbaLinear.resize(pixelCount * 4u);
        for (size_t i = 0; i < pixelCount * 4u; ++i) {
            out->rgbaLinear[i] = HalfToFloat(ReadU16(src + i * 2u));
        }
        return true;
    }

    if (fmt.uncompressed == UncompressedPixelKind::kRgba32F) {
        if (avail < pixelCount * 16u) return false;
        out->rgbaLinear.resize(pixelCount * 4u);
        for (size_t i = 0; i < pixelCount * 4u; ++i) {
            out->rgbaLinear[i] = ReadF32(src + i * 4u);
        }
        return true;
    }

    return false;
}

bool LoadDdsFromFile(const std::string& path, bool isSRGB, HostTexture* out) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    std::streamsize sz = in.tellg();
    if (sz < 128) return false;
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    if (!in.read(reinterpret_cast<char*>(bytes.data()), sz)) {
        return false;
    }
    return LoadDdsFromMemory(bytes.data(), bytes.size(), isSRGB, out);
}

} // namespace pbrt
