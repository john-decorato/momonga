#include "scene/image_formats.hpp"

#include "core/io_utils.hpp"
#include "scene/dds_loader.hpp"

#include <basisu_transcoder.h>
#include <miniz.h>
#include <webp/decode.h>
#include <zstd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace pbrt {

namespace {

uint16_t ReadU16Le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

uint16_t ReadU16Be(const uint8_t* p) {
    return (static_cast<uint16_t>(p[0]) << 8u) | static_cast<uint16_t>(p[1]);
}

uint32_t ReadU32Le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

uint32_t ReadU32Be(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24u) | (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u) | static_cast<uint32_t>(p[3]);
}

uint64_t ReadU64Le(const uint8_t* p) {
    return static_cast<uint64_t>(ReadU32Le(p)) | (static_cast<uint64_t>(ReadU32Le(p + 4)) << 32u);
}

uint64_t ReadU64Be(const uint8_t* p) {
    return (static_cast<uint64_t>(ReadU32Be(p)) << 32u) | static_cast<uint64_t>(ReadU32Be(p + 4));
}

bool ZlibDecompressExact(const uint8_t* src, size_t srcLen, size_t expectedLen,
                         std::vector<uint8_t>* outDst) {
    if (src == nullptr || outDst == nullptr ||
        srcLen > static_cast<size_t>(std::numeric_limits<mz_ulong>::max()) ||
        expectedLen > static_cast<size_t>(std::numeric_limits<mz_ulong>::max())) {
        return false;
    }
    outDst->assign(expectedLen, 0u);
    if (expectedLen == 0u) {
        return true;
    }
    mz_ulong dstLen = static_cast<mz_ulong>(expectedLen);
    const int status = mz_uncompress(outDst->data(), &dstLen, src, static_cast<mz_ulong>(srcLen));
    if (status != MZ_OK || static_cast<size_t>(dstLen) != expectedLen) {
        outDst->clear();
        return false;
    }
    return true;
}

bool ZstdDecompressExact(const uint8_t* src, size_t srcLen, size_t expectedLen,
                         std::vector<uint8_t>* outDst) {
    if (src == nullptr || outDst == nullptr) {
        return false;
    }
    outDst->assign(expectedLen, 0u);
    if (expectedLen == 0u) {
        return true;
    }
    const size_t rc = ZSTD_decompress(outDst->data(), expectedLen, src, srcLen);
    if (ZSTD_isError(rc) != 0u || rc != expectedLen) {
        outDst->clear();
        return false;
    }
    return true;
}

constexpr uint8_t kKtx2Magic[12] = {0xABu, 0x4Bu, 0x54u, 0x58u, 0x20u, 0x32u,
                                    0x30u, 0xBBu, 0x0Du, 0x0Au, 0x1Au, 0x0Au};

struct Ktx2LevelEntry {
    uint64_t byteOffset = 0u;
    uint64_t byteLength = 0u;
    uint64_t uncompressedByteLength = 0u;
};

enum class Ktx2PixelKind : uint8_t {
    kNone = 0,
    kR8 = 1,
    kRg8 = 2,
    kRgb8 = 3,
    kRgba8 = 4,
    kBgra8 = 5,
    kR16Unorm = 6,
    kR16F = 7,
    kRg16F = 8,
    kRgba16F = 9,
    kR32F = 10,
    kRg32F = 11,
    kRgb32F = 12,
    kRgba32F = 13,
    kEtc2Rgb = 14,
};

struct Ktx2FormatInfo {
    CompressedTexFormat bcFormat = CompressedTexFormat::kNone;
    Ktx2PixelKind pixelKind = Ktx2PixelKind::kNone;
    uint32_t blockBytes = 0u;
    uint32_t bytesPerPixel = 0u;
    bool isSRGB = false;
    bool isHDR = false;
};

uint8_t ClampByte(int32_t v) {
    return static_cast<uint8_t>(std::clamp(v, 0, 255));
}

uint8_t Extend4To8(uint32_t v) {
    return static_cast<uint8_t>((v << 4u) | v);
}

uint8_t Extend5To8(uint32_t v) {
    return static_cast<uint8_t>((v << 3u) | (v >> 2u));
}

uint8_t Extend6To8(uint32_t v) {
    return static_cast<uint8_t>((v << 2u) | (v >> 4u));
}

uint8_t Extend7To8(uint32_t v) {
    return static_cast<uint8_t>((v << 1u) | (v >> 6u));
}

int32_t SignExtend3(uint32_t v) {
    return ((v & 4u) != 0u) ? (static_cast<int32_t>(v) - 8) : static_cast<int32_t>(v);
}

void DecodeEtc2Block(const uint8_t* blk, uint32_t lx, uint32_t ly, uint8_t outRgba[4]) {
    static constexpr int32_t kEtcModifierTable[8][4] = {
        {2, 8, -2, -8},     {5, 17, -5, -17},   {9, 29, -9, -29},     {13, 42, -13, -42},
        {18, 60, -18, -60}, {24, 80, -24, -80}, {33, 106, -33, -106}, {47, 183, -47, -183},
    };
    static constexpr int32_t kEtc2DistTable[8] = {3, 6, 11, 16, 23, 32, 41, 64};

    const uint32_t wordHi = ReadU32Be(blk);
    const uint32_t wordLo = ReadU32Be(blk + 4u);
    const uint64_t u64 = (static_cast<uint64_t>(wordHi) << 32u) | static_cast<uint64_t>(wordLo);

    const uint32_t pIdx = lx * 4u + ly;
    const uint32_t lsb = (wordLo >> pIdx) & 1u;
    const uint32_t msb = (wordLo >> (pIdx + 16u)) & 1u;
    const uint32_t modIdx = (msb << 1u) | lsb;

    const bool diffBit = ((blk[3] >> 1u) & 1u) != 0u;
    const bool flipBit = (blk[3] & 1u) != 0u;

    if (!diffBit) {
        const uint32_t sub = flipBit ? (ly >= 2u ? 1u : 0u) : (lx >= 2u ? 1u : 0u);
        const uint32_t r4 = (sub == 0u) ? (blk[0] >> 4u) : (blk[0] & 0x0Fu);
        const uint32_t g4 = (sub == 0u) ? (blk[1] >> 4u) : (blk[1] & 0x0Fu);
        const uint32_t b4 = (sub == 0u) ? (blk[2] >> 4u) : (blk[2] & 0x0Fu);
        const uint32_t tbl = (sub == 0u) ? ((blk[3] >> 5u) & 7u) : ((blk[3] >> 2u) & 7u);
        const int32_t delta = kEtcModifierTable[tbl][modIdx];
        outRgba[0] = ClampByte(static_cast<int32_t>(Extend4To8(r4)) + delta);
        outRgba[1] = ClampByte(static_cast<int32_t>(Extend4To8(g4)) + delta);
        outRgba[2] = ClampByte(static_cast<int32_t>(Extend4To8(b4)) + delta);
        outRgba[3] = 255u;
        return;
    }

    const int32_t rBase = static_cast<int32_t>(blk[0] >> 3u);
    const int32_t gBase = static_cast<int32_t>(blk[1] >> 3u);
    const int32_t bBase = static_cast<int32_t>(blk[2] >> 3u);
    const int32_t r2Sum = rBase + SignExtend3(blk[0] & 7u);
    const int32_t g2Sum = gBase + SignExtend3(blk[1] & 7u);
    const int32_t b2Sum = bBase + SignExtend3(blk[2] & 7u);

    if (r2Sum < 0 || r2Sum > 31) {
        const uint32_t r1 = static_cast<uint32_t>(((u64 >> 59u) & 0x3ull) << 2u) |
                            static_cast<uint32_t>((u64 >> 56u) & 0x3ull);
        const uint32_t g1 = static_cast<uint32_t>((u64 >> 52u) & 0xFull);
        const uint32_t b1 = static_cast<uint32_t>((u64 >> 48u) & 0xFull);
        const uint32_t r2 = static_cast<uint32_t>((u64 >> 44u) & 0xFull);
        const uint32_t g2 = static_cast<uint32_t>((u64 >> 40u) & 0xFull);
        const uint32_t b2 = static_cast<uint32_t>((u64 >> 36u) & 0xFull);
        const uint32_t da = static_cast<uint32_t>((u64 >> 34u) & 0x3ull);
        const uint32_t db = static_cast<uint32_t>((u64 >> 32u) & 0x1ull);
        const int32_t d = kEtc2DistTable[(da << 1u) | db];
        const uint8_t p0[3] = {Extend4To8(r1), Extend4To8(g1), Extend4To8(b1)};
        const uint8_t p2[3] = {Extend4To8(r2), Extend4To8(g2), Extend4To8(b2)};
        if (modIdx == 0u) {
            outRgba[0] = p0[0];
            outRgba[1] = p0[1];
            outRgba[2] = p0[2];
        } else if (modIdx == 2u) {
            outRgba[0] = p2[0];
            outRgba[1] = p2[1];
            outRgba[2] = p2[2];
        } else {
            const int32_t signD = (modIdx == 1u) ? d : -d;
            outRgba[0] = ClampByte(static_cast<int32_t>(p2[0]) + signD);
            outRgba[1] = ClampByte(static_cast<int32_t>(p2[1]) + signD);
            outRgba[2] = ClampByte(static_cast<int32_t>(p2[2]) + signD);
        }
        outRgba[3] = 255u;
        return;
    }

    if (g2Sum < 0 || g2Sum > 31) {
        const uint32_t r1 = static_cast<uint32_t>((u64 >> 59u) & 0xFull);
        const uint32_t g1 = static_cast<uint32_t>(((u64 >> 56u) & 0x7ull) << 1u) |
                            static_cast<uint32_t>((u64 >> 52u) & 0x1ull);
        const uint32_t b1 = static_cast<uint32_t>(((u64 >> 51u) & 0x1ull) << 3u) |
                            static_cast<uint32_t>((u64 >> 47u) & 0x7ull);
        const uint32_t r2 = static_cast<uint32_t>((u64 >> 43u) & 0xFull);
        const uint32_t g2 = static_cast<uint32_t>((u64 >> 39u) & 0xFull);
        const uint32_t b2 = static_cast<uint32_t>((u64 >> 35u) & 0xFull);
        const uint32_t da = static_cast<uint32_t>((u64 >> 34u) & 0x1ull);
        const uint32_t db = static_cast<uint32_t>((u64 >> 32u) & 0x1ull);
        const uint32_t c1Packed = (r1 << 8u) | (g1 << 4u) | b1;
        const uint32_t c2Packed = (r2 << 8u) | (g2 << 4u) | b2;
        const uint32_t dc = (c1Packed >= c2Packed) ? 1u : 0u;
        const int32_t d = kEtc2DistTable[(da << 2u) | (db << 1u) | dc];
        const uint8_t baseC[3] = {(modIdx < 2u) ? Extend4To8(r1) : Extend4To8(r2),
                                  (modIdx < 2u) ? Extend4To8(g1) : Extend4To8(g2),
                                  (modIdx < 2u) ? Extend4To8(b1) : Extend4To8(b2)};
        const int32_t signD = ((modIdx & 1u) == 0u) ? d : -d;
        outRgba[0] = ClampByte(static_cast<int32_t>(baseC[0]) + signD);
        outRgba[1] = ClampByte(static_cast<int32_t>(baseC[1]) + signD);
        outRgba[2] = ClampByte(static_cast<int32_t>(baseC[2]) + signD);
        outRgba[3] = 255u;
        return;
    }

    if (b2Sum < 0 || b2Sum > 31) {
        const int32_t ro =
            static_cast<int32_t>(Extend6To8(static_cast<uint32_t>((u64 >> 57u) & 0x3Full)));
        const int32_t go =
            static_cast<int32_t>(Extend7To8(static_cast<uint32_t>(((u64 >> 56u) & 0x1ull) << 6u) |
                                            static_cast<uint32_t>((u64 >> 49u) & 0x3Full)));
        const int32_t bo =
            static_cast<int32_t>(Extend6To8(static_cast<uint32_t>(((u64 >> 48u) & 0x1ull) << 5u) |
                                            static_cast<uint32_t>(((u64 >> 43u) & 0x3ull) << 3u) |
                                            static_cast<uint32_t>((u64 >> 39u) & 0x7ull)));
        const int32_t rh =
            static_cast<int32_t>(Extend6To8(static_cast<uint32_t>(((u64 >> 34u) & 0x1Full) << 1u) |
                                            static_cast<uint32_t>((u64 >> 32u) & 0x1ull)));
        const int32_t gh =
            static_cast<int32_t>(Extend7To8(static_cast<uint32_t>((u64 >> 25u) & 0x7Full)));
        const int32_t bh =
            static_cast<int32_t>(Extend6To8(static_cast<uint32_t>((u64 >> 19u) & 0x3Full)));
        const int32_t rv =
            static_cast<int32_t>(Extend6To8(static_cast<uint32_t>((u64 >> 13u) & 0x3Full)));
        const int32_t gv =
            static_cast<int32_t>(Extend7To8(static_cast<uint32_t>((u64 >> 6u) & 0x7Full)));
        const int32_t bv = static_cast<int32_t>(Extend6To8(static_cast<uint32_t>(u64 & 0x3Full)));
        const int32_t xi = static_cast<int32_t>(lx);
        const int32_t yi = static_cast<int32_t>(ly);
        outRgba[0] = ClampByte((xi * (rh - ro) + yi * (rv - ro) + 4 * ro + 2) >> 2);
        outRgba[1] = ClampByte((xi * (gh - go) + yi * (gv - go) + 4 * go + 2) >> 2);
        outRgba[2] = ClampByte((xi * (bh - bo) + yi * (bv - bo) + 4 * bo + 2) >> 2);
        outRgba[3] = 255u;
        return;
    }

    const uint32_t sub = flipBit ? (ly >= 2u ? 1u : 0u) : (lx >= 2u ? 1u : 0u);
    const uint32_t r5 = static_cast<uint32_t>((sub == 0u) ? rBase : r2Sum);
    const uint32_t g5 = static_cast<uint32_t>((sub == 0u) ? gBase : g2Sum);
    const uint32_t b5 = static_cast<uint32_t>((sub == 0u) ? bBase : b2Sum);
    const uint32_t tbl = (sub == 0u) ? ((blk[3] >> 5u) & 7u) : ((blk[3] >> 2u) & 7u);
    const int32_t delta = kEtcModifierTable[tbl][modIdx];
    outRgba[0] = ClampByte(static_cast<int32_t>(Extend5To8(r5)) + delta);
    outRgba[1] = ClampByte(static_cast<int32_t>(Extend5To8(g5)) + delta);
    outRgba[2] = ClampByte(static_cast<int32_t>(Extend5To8(b5)) + delta);
    outRgba[3] = 255u;
}

enum class Ktx2VkFormat : uint32_t {
    kUndefined = 0u,
    kR8Unorm = 9u,
    kR8Srgb = 15u,
    kR8G8Unorm = 16u,
    kR8G8Srgb = 22u,
    kR8G8B8Unorm = 23u,
    kR8G8B8Srgb = 29u,
    kR8G8B8A8Unorm = 37u,
    kR8G8B8A8Srgb = 43u,
    kB8G8R8A8Unorm = 44u,
    kB8G8R8A8Srgb = 50u,
    kR16Unorm = 70u,
    kR16Sfloat = 76u,
    kR16G16Sfloat = 83u,
    kR16G16B16A16Sfloat = 97u,
    kR32Sfloat = 100u,
    kR32G32Sfloat = 103u,
    kR32G32B32Sfloat = 106u,
    kR32G32B32A32Sfloat = 109u,
    kBc1RgbUnormBlock = 131u,
    kBc1RgbSrgbBlock = 132u,
    kBc1RgbaUnormBlock = 133u,
    kBc1RgbaSrgbBlock = 134u,
    kBc2UnormBlock = 135u,
    kBc2SrgbBlock = 136u,
    kBc3UnormBlock = 137u,
    kBc3SrgbBlock = 138u,
    kBc4UnormBlock = 139u,
    kBc4SnormBlock = 140u,
    kBc5UnormBlock = 141u,
    kBc5SnormBlock = 142u,
    kBc6hUfloatBlock = 143u,
    kBc6hSfloatBlock = 144u,
    kBc7UnormBlock = 145u,
    kBc7SrgbBlock = 146u,
    kEtc2R8G8B8UnormBlock = 147u,
    kEtc2R8G8B8SrgbBlock = 148u,
    kMaxEnum = 0x7FFFFFFFu,
};

Ktx2FormatInfo MapKtx2Format(uint32_t vkFormat, uint8_t dfdTransfer, bool callerSRGB) {
    Ktx2FormatInfo info{};
    const bool dfdSRGB = (dfdTransfer == 2u);
    switch (static_cast<Ktx2VkFormat>(vkFormat)) {
    case Ktx2VkFormat::kR8Unorm:
        info.pixelKind = Ktx2PixelKind::kR8;
        info.bytesPerPixel = 1u;
        info.isSRGB = callerSRGB || dfdSRGB;
        break;
    case Ktx2VkFormat::kR8Srgb:
        info.pixelKind = Ktx2PixelKind::kR8;
        info.bytesPerPixel = 1u;
        info.isSRGB = true;
        break;
    case Ktx2VkFormat::kR8G8Unorm:
        info.pixelKind = Ktx2PixelKind::kRg8;
        info.bytesPerPixel = 2u;
        break;
    case Ktx2VkFormat::kR8G8Srgb:
        info.pixelKind = Ktx2PixelKind::kRg8;
        info.bytesPerPixel = 2u;
        info.isSRGB = true;
        break;
    case Ktx2VkFormat::kR8G8B8Unorm:
        info.pixelKind = Ktx2PixelKind::kRgb8;
        info.bytesPerPixel = 3u;
        info.isSRGB = callerSRGB || dfdSRGB;
        break;
    case Ktx2VkFormat::kR8G8B8Srgb:
        info.pixelKind = Ktx2PixelKind::kRgb8;
        info.bytesPerPixel = 3u;
        info.isSRGB = true;
        break;
    case Ktx2VkFormat::kR8G8B8A8Unorm:
        info.pixelKind = Ktx2PixelKind::kRgba8;
        info.bytesPerPixel = 4u;
        info.isSRGB = callerSRGB || dfdSRGB;
        break;
    case Ktx2VkFormat::kR8G8B8A8Srgb:
        info.pixelKind = Ktx2PixelKind::kRgba8;
        info.bytesPerPixel = 4u;
        info.isSRGB = true;
        break;
    case Ktx2VkFormat::kB8G8R8A8Unorm:
        info.pixelKind = Ktx2PixelKind::kBgra8;
        info.bytesPerPixel = 4u;
        info.isSRGB = callerSRGB || dfdSRGB;
        break;
    case Ktx2VkFormat::kB8G8R8A8Srgb:
        info.pixelKind = Ktx2PixelKind::kBgra8;
        info.bytesPerPixel = 4u;
        info.isSRGB = true;
        break;
    case Ktx2VkFormat::kR16Unorm:
        info.pixelKind = Ktx2PixelKind::kR16Unorm;
        info.bytesPerPixel = 2u;
        break;
    case Ktx2VkFormat::kR16Sfloat:
        info.pixelKind = Ktx2PixelKind::kR16F;
        info.bytesPerPixel = 2u;
        info.isHDR = true;
        break;
    case Ktx2VkFormat::kR16G16Sfloat:
        info.pixelKind = Ktx2PixelKind::kRg16F;
        info.bytesPerPixel = 4u;
        info.isHDR = true;
        break;
    case Ktx2VkFormat::kR16G16B16A16Sfloat:
        info.pixelKind = Ktx2PixelKind::kRgba16F;
        info.bytesPerPixel = 8u;
        info.isHDR = true;
        break;
    case Ktx2VkFormat::kR32Sfloat:
        info.pixelKind = Ktx2PixelKind::kR32F;
        info.bytesPerPixel = 4u;
        info.isHDR = true;
        break;
    case Ktx2VkFormat::kR32G32Sfloat:
        info.pixelKind = Ktx2PixelKind::kRg32F;
        info.bytesPerPixel = 8u;
        info.isHDR = true;
        break;
    case Ktx2VkFormat::kR32G32B32Sfloat:
        info.pixelKind = Ktx2PixelKind::kRgb32F;
        info.bytesPerPixel = 12u;
        info.isHDR = true;
        break;
    case Ktx2VkFormat::kR32G32B32A32Sfloat:
        info.pixelKind = Ktx2PixelKind::kRgba32F;
        info.bytesPerPixel = 16u;
        info.isHDR = true;
        break;
    case Ktx2VkFormat::kBc1RgbUnormBlock:
    case Ktx2VkFormat::kBc1RgbaUnormBlock:
        info.bcFormat = callerSRGB ? CompressedTexFormat::kBC1SRGB : CompressedTexFormat::kBC1;
        info.blockBytes = 8u;
        info.isSRGB = callerSRGB;
        break;
    case Ktx2VkFormat::kBc1RgbSrgbBlock:
    case Ktx2VkFormat::kBc1RgbaSrgbBlock:
        info.bcFormat = CompressedTexFormat::kBC1SRGB;
        info.blockBytes = 8u;
        info.isSRGB = true;
        break;
    case Ktx2VkFormat::kBc2UnormBlock:
        info.bcFormat = callerSRGB ? CompressedTexFormat::kBC2SRGB : CompressedTexFormat::kBC2;
        info.blockBytes = 16u;
        info.isSRGB = callerSRGB;
        break;
    case Ktx2VkFormat::kBc2SrgbBlock:
        info.bcFormat = CompressedTexFormat::kBC2SRGB;
        info.blockBytes = 16u;
        info.isSRGB = true;
        break;
    case Ktx2VkFormat::kBc3UnormBlock:
        info.bcFormat = callerSRGB ? CompressedTexFormat::kBC3SRGB : CompressedTexFormat::kBC3;
        info.blockBytes = 16u;
        info.isSRGB = callerSRGB;
        break;
    case Ktx2VkFormat::kBc3SrgbBlock:
        info.bcFormat = CompressedTexFormat::kBC3SRGB;
        info.blockBytes = 16u;
        info.isSRGB = true;
        break;
    case Ktx2VkFormat::kBc4UnormBlock:
        info.bcFormat = CompressedTexFormat::kBC4;
        info.blockBytes = 8u;
        break;
    case Ktx2VkFormat::kBc4SnormBlock:
        info.bcFormat = CompressedTexFormat::kBC4S;
        info.blockBytes = 8u;
        break;
    case Ktx2VkFormat::kBc5UnormBlock:
        info.bcFormat = CompressedTexFormat::kBC5;
        info.blockBytes = 16u;
        break;
    case Ktx2VkFormat::kBc5SnormBlock:
        info.bcFormat = CompressedTexFormat::kBC5S;
        info.blockBytes = 16u;
        break;
    case Ktx2VkFormat::kBc6hUfloatBlock:
        info.bcFormat = CompressedTexFormat::kBC6H_UF16;
        info.blockBytes = 16u;
        info.isHDR = true;
        break;
    case Ktx2VkFormat::kBc6hSfloatBlock:
        info.bcFormat = CompressedTexFormat::kBC6H_SF16;
        info.blockBytes = 16u;
        info.isHDR = true;
        break;
    case Ktx2VkFormat::kBc7UnormBlock:
        info.bcFormat = callerSRGB ? CompressedTexFormat::kBC7SRGB : CompressedTexFormat::kBC7;
        info.blockBytes = 16u;
        info.isSRGB = callerSRGB;
        break;
    case Ktx2VkFormat::kBc7SrgbBlock:
        info.bcFormat = CompressedTexFormat::kBC7SRGB;
        info.blockBytes = 16u;
        info.isSRGB = true;
        break;
    case Ktx2VkFormat::kEtc2R8G8B8UnormBlock:
        info.pixelKind = Ktx2PixelKind::kEtc2Rgb;
        info.blockBytes = 8u;
        info.isSRGB = callerSRGB;
        break;
    case Ktx2VkFormat::kEtc2R8G8B8SrgbBlock:
        info.pixelKind = Ktx2PixelKind::kEtc2Rgb;
        info.blockBytes = 8u;
        info.isSRGB = true;
        break;
    default:
        break;
    }
    return info;
}

bool DecodeKtx2SliceRgba8(const uint8_t* src, uint32_t w, uint32_t h, Ktx2PixelKind kind,
                          uint8_t* dst) {
    const size_t pixels = static_cast<size_t>(w) * h;
    if (kind == Ktx2PixelKind::kEtc2Rgb) {
        const uint32_t bxCount = std::max(1u, (w + 3u) >> 2u);
        for (uint32_t y = 0u; y < h; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                const size_t blkIdx = static_cast<size_t>(y >> 2u) * bxCount + (x >> 2u);
                uint8_t rgba[4]{};
                DecodeEtc2Block(src + blkIdx * 8u, x & 3u, y & 3u, rgba);
                const size_t dIdx = (static_cast<size_t>(y) * w + x) * 4u;
                std::memcpy(dst + dIdx, rgba, 4u);
            }
        }
        return true;
    }

    for (size_t i = 0u; i < pixels; ++i) {
        if (kind == Ktx2PixelKind::kR8) {
            dst[i * 4u + 0u] = src[i];
            dst[i * 4u + 1u] = src[i];
            dst[i * 4u + 2u] = src[i];
            dst[i * 4u + 3u] = 255u;
        } else if (kind == Ktx2PixelKind::kRg8) {
            dst[i * 4u + 0u] = src[i * 2u + 0u];
            dst[i * 4u + 1u] = src[i * 2u + 1u];
            dst[i * 4u + 2u] = 0u;
            dst[i * 4u + 3u] = 255u;
        } else if (kind == Ktx2PixelKind::kRgb8) {
            dst[i * 4u + 0u] = src[i * 3u + 0u];
            dst[i * 4u + 1u] = src[i * 3u + 1u];
            dst[i * 4u + 2u] = src[i * 3u + 2u];
            dst[i * 4u + 3u] = 255u;
        } else if (kind == Ktx2PixelKind::kRgba8) {
            std::memcpy(dst + i * 4u, src + i * 4u, 4u);
        } else if (kind == Ktx2PixelKind::kBgra8) {
            dst[i * 4u + 0u] = src[i * 4u + 2u];
            dst[i * 4u + 1u] = src[i * 4u + 1u];
            dst[i * 4u + 2u] = src[i * 4u + 0u];
            dst[i * 4u + 3u] = src[i * 4u + 3u];
        }
    }
    return true;
}

void DecodeKtx2SliceLinear(const uint8_t* src, size_t pixels, const Ktx2FormatInfo& info,
                           float* dst) {
    auto readF32 = [](const uint8_t* p) {
        float v = 0.0f;
        std::memcpy(&v, p, sizeof(float));
        return v;
    };
    for (size_t i = 0u; i < pixels; ++i) {
        const uint8_t* p = src + i * info.bytesPerPixel;
        float r = 0.0f;
        float g = 0.0f;
        float b = 0.0f;
        float a = 1.0f;
        switch (info.pixelKind) {
        case Ktx2PixelKind::kR16Unorm:
            r = static_cast<float>(ReadU16Le(p)) / 65535.0f;
            g = r;
            b = r;
            break;
        case Ktx2PixelKind::kR16F:
            r = HalfToFloat(ReadU16Le(p));
            g = r;
            b = r;
            break;
        case Ktx2PixelKind::kRg16F:
            r = HalfToFloat(ReadU16Le(p + 0u));
            g = HalfToFloat(ReadU16Le(p + 2u));
            break;
        case Ktx2PixelKind::kRgba16F:
            r = HalfToFloat(ReadU16Le(p + 0u));
            g = HalfToFloat(ReadU16Le(p + 2u));
            b = HalfToFloat(ReadU16Le(p + 4u));
            a = HalfToFloat(ReadU16Le(p + 6u));
            break;
        case Ktx2PixelKind::kR32F:
            r = readF32(p);
            g = r;
            b = r;
            break;
        case Ktx2PixelKind::kRg32F:
            r = readF32(p + 0u);
            g = readF32(p + 4u);
            break;
        case Ktx2PixelKind::kRgb32F:
            r = readF32(p + 0u);
            g = readF32(p + 4u);
            b = readF32(p + 8u);
            break;
        case Ktx2PixelKind::kRgba32F:
            r = readF32(p + 0u);
            g = readF32(p + 4u);
            b = readF32(p + 8u);
            a = readF32(p + 12u);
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

struct TiffEndianReader {
    bool bigEndian = false;

    uint16_t U16(const uint8_t* p) const { return bigEndian ? ReadU16Be(p) : ReadU16Le(p); }
    uint32_t U32(const uint8_t* p) const { return bigEndian ? ReadU32Be(p) : ReadU32Le(p); }
    uint64_t U64(const uint8_t* p) const { return bigEndian ? ReadU64Be(p) : ReadU64Le(p); }
    float F32(const uint8_t* p) const {
        const uint32_t bits = U32(p);
        float v = 0.0f;
        std::memcpy(&v, &bits, sizeof(float));
        return v;
    }
};

enum class TiffFieldType : uint8_t {
    kByte = 1u,
    kAscii = 2u,
    kShort = 3u,
    kLong = 4u,
    kRational = 5u,
    kSByte = 6u,
    kUndefined = 7u,
    kSShort = 8u,
    kSLong = 9u,
    kSRational = 10u,
    kFloat = 11u,
    kDouble = 12u,
    kIfd = 13u,
    kLong8 = 16u,
    kSLong8 = 17u,
    kIfd8 = 18u,
};

uint32_t TiffFieldTypeSize(uint16_t type) {
    if (type > 0xFFu) return 0u;
    switch (static_cast<TiffFieldType>(type)) {
    case TiffFieldType::kByte:
    case TiffFieldType::kAscii:
    case TiffFieldType::kSByte:
    case TiffFieldType::kUndefined:
        return 1u;
    case TiffFieldType::kShort:
    case TiffFieldType::kSShort:
        return 2u;
    case TiffFieldType::kLong:
    case TiffFieldType::kSLong:
    case TiffFieldType::kFloat:
    case TiffFieldType::kIfd:
        return 4u;
    case TiffFieldType::kRational:
    case TiffFieldType::kSRational:
    case TiffFieldType::kDouble:
    case TiffFieldType::kLong8:
    case TiffFieldType::kSLong8:
    case TiffFieldType::kIfd8:
        return 8u;
    default:
        return 0u;
    }
}

struct TiffTagValues {
    std::vector<uint64_t> ints;
};

bool ParseTiffTagValues(const uint8_t* fileBytes, size_t fileLen, const TiffEndianReader& er,
                        bool isBigTiff, const uint8_t* entry, TiffTagValues* out) {
    const uint16_t type = er.U16(entry + 2u);
    const uint64_t count =
        isBigTiff ? er.U64(entry + 4u) : static_cast<uint64_t>(er.U32(entry + 4u));
    const uint32_t elemSize = TiffFieldTypeSize(type);
    if (elemSize == 0u || count > 1048576ull) {
        return false;
    }
    const uint64_t totalBytes = count * elemSize;
    const size_t inlineCap = isBigTiff ? 8u : 4u;
    const uint8_t* dataPtr = nullptr;
    if (totalBytes <= inlineCap) {
        dataPtr = entry + (isBigTiff ? 12u : 8u);
    } else {
        const uint64_t offset =
            isBigTiff ? er.U64(entry + 12u) : static_cast<uint64_t>(er.U32(entry + 8u));
        if (offset > fileLen || totalBytes > fileLen - offset) {
            return false;
        }
        dataPtr = fileBytes + offset;
    }
    out->ints.clear();
    out->ints.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0u; i < count; ++i) {
        const uint8_t* p = dataPtr + i * elemSize;
        if (elemSize == 1u) {
            out->ints.push_back(static_cast<uint64_t>(p[0]));
        } else if (elemSize == 2u) {
            out->ints.push_back(static_cast<uint64_t>(er.U16(p)));
        } else if (elemSize == 4u) {
            out->ints.push_back(static_cast<uint64_t>(er.U32(p)));
        } else if (elemSize == 8u) {
            out->ints.push_back(er.U64(p));
        }
    }
    return true;
}

bool DecodeTiffPackBits(const uint8_t* src, size_t srcLen, size_t expectedLen,
                        std::vector<uint8_t>* outDst) {
    outDst->clear();
    outDst->reserve(expectedLen);
    size_t i = 0u;
    while (i < srcLen && outDst->size() < expectedLen) {
        const int8_t n = static_cast<int8_t>(src[i++]);
        if (n >= 0) {
            const size_t cnt = static_cast<size_t>(n) + 1u;
            if (i + cnt > srcLen || outDst->size() + cnt > expectedLen) {
                return false;
            }
            outDst->insert(outDst->end(), src + i, src + i + cnt);
            i += cnt;
        } else if (n != -128) {
            const size_t cnt = static_cast<size_t>(1 - static_cast<int32_t>(n));
            if (i >= srcLen || outDst->size() + cnt > expectedLen) {
                return false;
            }
            const uint8_t val = src[i++];
            outDst->insert(outDst->end(), cnt, val);
        }
    }
    return outDst->size() == expectedLen;
}

bool DecodeTiffLzw(const uint8_t* src, size_t srcLen, size_t expectedLen,
                   std::vector<uint8_t>* outDst) {
    outDst->clear();
    outDst->reserve(expectedLen);

    std::array<int16_t, 4096> prefix{};
    std::array<uint8_t, 4096> suffix{};
    std::array<uint8_t, 4096> firstChar{};
    for (uint32_t i = 0u; i < 256u; ++i) {
        prefix[i] = -1;
        suffix[i] = static_cast<uint8_t>(i);
        firstChar[i] = static_cast<uint8_t>(i);
    }

    uint32_t bitAccum = 0u;
    int32_t bitsAvail = 0;
    size_t inPos = 0u;
    auto readCode = [&](int32_t codeBits, uint32_t* outCode) -> bool {
        while (bitsAvail < codeBits) {
            if (inPos >= srcLen) return false;
            bitAccum = (bitAccum << 8u) | static_cast<uint32_t>(src[inPos++]);
            bitsAvail += 8;
        }
        bitsAvail -= codeBits;
        *outCode = (bitAccum >> static_cast<uint32_t>(bitsAvail)) &
                   ((1u << static_cast<uint32_t>(codeBits)) - 1u);
        return true;
    };

    int32_t codeBits = 9;
    uint32_t nextCode = 258u;
    int32_t prevCode = -1;
    std::array<uint8_t, 4096> stack{};

    auto emitCodeString = [&](uint32_t c, bool appendExtra, uint8_t extraByte) -> bool {
        size_t sp = 0u;
        int32_t cur = static_cast<int32_t>(c);
        while (cur >= 0) {
            if (sp >= stack.size()) return false;
            stack[sp++] = suffix[static_cast<size_t>(cur)];
            cur = prefix[static_cast<size_t>(cur)];
        }
        const size_t addCount = sp + (appendExtra ? 1u : 0u);
        if (outDst->size() + addCount > expectedLen) {
            return false;
        }
        for (size_t k = sp; k > 0u; --k) {
            outDst->push_back(stack[k - 1u]);
        }
        if (appendExtra) {
            outDst->push_back(extraByte);
        }
        return true;
    };

    while (outDst->size() < expectedLen) {
        uint32_t code = 0u;
        if (!readCode(codeBits, &code)) {
            return outDst->size() == expectedLen;
        }
        if (code == 257u) {
            break;
        }
        if (code == 256u) {
            codeBits = 9;
            nextCode = 258u;
            prevCode = -1;
            continue;
        }
        if (prevCode < 0) {
            if (code >= 256u) return false;
            outDst->push_back(static_cast<uint8_t>(code));
            prevCode = static_cast<int32_t>(code);
            continue;
        }

        uint8_t newFirst = 0u;
        if (code < nextCode) {
            newFirst = firstChar[code];
            if (!emitCodeString(code, false, 0u)) return false;
        } else if (code == nextCode) {
            newFirst = firstChar[static_cast<size_t>(prevCode)];
            if (!emitCodeString(static_cast<uint32_t>(prevCode), true, newFirst)) return false;
        } else {
            return false;
        }

        if (nextCode < 4096u) {
            prefix[nextCode] = static_cast<int16_t>(prevCode);
            suffix[nextCode] = newFirst;
            firstChar[nextCode] = firstChar[static_cast<size_t>(prevCode)];
            ++nextCode;
            if ((nextCode == 511u || nextCode == 1023u || nextCode == 2047u) && codeBits < 12) {
                ++codeBits;
            }
        }
        prevCode = static_cast<int32_t>(code);
    }

    return outDst->size() == expectedLen;
}

bool DecodeTiffBlockBytes(const uint8_t* src, size_t srcLen, uint32_t compression,
                          size_t expectedLen, std::vector<uint8_t>* outDst) {
    switch (compression) {
    case 1u:
        if (srcLen < expectedLen) return false;
        outDst->assign(src, src + expectedLen);
        return true;
    case 5u:
        return DecodeTiffLzw(src, srcLen, expectedLen, outDst);
    case 8u:
    case 32946u:
        return ZlibDecompressExact(src, srcLen, expectedLen, outDst);
    case 32773u:
        return DecodeTiffPackBits(src, srcLen, expectedLen, outDst);
    default:
        return false;
    }
}

void ApplyTiffPredictorAndConvertRow(uint8_t* rowBuf, uint32_t rowWidth, uint32_t spp,
                                     uint32_t bitsPerSample, uint32_t sampleFormat,
                                     uint32_t predictor, uint32_t photometric, bool isSRGB,
                                     const TiffEndianReader& er, uint32_t copyPixels,
                                     uint8_t* dstRgba8, float* dstRgbaLin) {
    const uint32_t bps = bitsPerSample / 8u;
    const size_t rowSamples = static_cast<size_t>(rowWidth) * spp;

    if (predictor == 3u && sampleFormat == 3u && (bps == 2u || bps == 4u)) {
        const size_t rowBytes = rowSamples * bps;
        for (size_t i = spp; i < rowBytes; ++i) {
            rowBuf[i] = static_cast<uint8_t>(rowBuf[i] + rowBuf[i - spp]);
        }
        std::vector<float> vals(rowSamples, 0.0f);
        for (size_t s = 0u; s < rowSamples; ++s) {
            if (bps == 4u) {
                const uint32_t bits = (static_cast<uint32_t>(rowBuf[0u * rowSamples + s]) << 24u) |
                                      (static_cast<uint32_t>(rowBuf[1u * rowSamples + s]) << 16u) |
                                      (static_cast<uint32_t>(rowBuf[2u * rowSamples + s]) << 8u) |
                                      static_cast<uint32_t>(rowBuf[3u * rowSamples + s]);
                float f = 0.0f;
                std::memcpy(&f, &bits, sizeof(float));
                vals[s] = std::isfinite(f) ? f : 0.0f;
            } else {
                const uint16_t h = static_cast<uint16_t>(
                    (static_cast<uint32_t>(rowBuf[0u * rowSamples + s]) << 8u) |
                    static_cast<uint32_t>(rowBuf[1u * rowSamples + s]));
                const float f = HalfToFloat(h);
                vals[s] = std::isfinite(f) ? f : 0.0f;
            }
        }
        for (uint32_t x = 0u; x < copyPixels; ++x) {
            const float* sp = vals.data() + static_cast<size_t>(x) * spp;
            float r = sp[0];
            float g = r;
            float b = r;
            float a = 1.0f;
            if (spp == 2u) {
                if (photometric <= 1u) {
                    a = sp[1];
                } else {
                    g = sp[1];
                    b = 0.0f;
                }
            } else if (spp == 3u) {
                g = sp[1];
                b = sp[2];
            } else if (spp >= 4u) {
                g = sp[1];
                b = sp[2];
                a = sp[3];
            }
            dstRgbaLin[x * 4u + 0u] = r;
            dstRgbaLin[x * 4u + 1u] = g;
            dstRgbaLin[x * 4u + 2u] = b;
            dstRgbaLin[x * 4u + 3u] = a;
        }
        return;
    }

    if (sampleFormat == 3u && (bps == 2u || bps == 4u)) {
        for (uint32_t x = 0u; x < copyPixels; ++x) {
            auto readFloatSample = [&](uint32_t c) -> float {
                const uint8_t* p = rowBuf + (static_cast<size_t>(x) * spp + c) * bps;
                const float v = (bps == 4u) ? er.F32(p) : HalfToFloat(er.U16(p));
                return std::isfinite(v) ? v : 0.0f;
            };
            float r = readFloatSample(0u);
            float g = r;
            float b = r;
            float a = 1.0f;
            if (spp == 2u) {
                if (photometric <= 1u) {
                    a = readFloatSample(1u);
                } else {
                    g = readFloatSample(1u);
                    b = 0.0f;
                }
            } else if (spp == 3u) {
                g = readFloatSample(1u);
                b = readFloatSample(2u);
            } else if (spp >= 4u) {
                g = readFloatSample(1u);
                b = readFloatSample(2u);
                a = readFloatSample(3u);
            }
            dstRgbaLin[x * 4u + 0u] = r;
            dstRgbaLin[x * 4u + 1u] = g;
            dstRgbaLin[x * 4u + 2u] = b;
            dstRgbaLin[x * 4u + 3u] = a;
        }
        return;
    }

    if (bitsPerSample == 8u) {
        if (predictor == 2u) {
            for (uint32_t x = 1u; x < rowWidth; ++x) {
                for (uint32_t c = 0u; c < spp; ++c) {
                    const size_t idx = static_cast<size_t>(x) * spp + c;
                    rowBuf[idx] = static_cast<uint8_t>(rowBuf[idx] + rowBuf[idx - spp]);
                }
            }
        }
        const bool invertWhite = (photometric == 0u);
        for (uint32_t x = 0u; x < copyPixels; ++x) {
            const uint8_t* sp = rowBuf + static_cast<size_t>(x) * spp;
            uint8_t s0 = sp[0];
            if (invertWhite && spp <= 2u) s0 = static_cast<uint8_t>(255u - s0);
            uint8_t r = s0;
            uint8_t g = s0;
            uint8_t b = s0;
            uint8_t a = 255u;
            if (spp == 2u) {
                if (photometric <= 1u) {
                    a = sp[1];
                } else {
                    g = sp[1];
                    b = 0u;
                }
            } else if (spp == 3u) {
                g = sp[1];
                b = sp[2];
            } else if (spp >= 4u) {
                g = sp[1];
                b = sp[2];
                a = sp[3];
            }
            dstRgba8[x * 4u + 0u] = r;
            dstRgba8[x * 4u + 1u] = g;
            dstRgba8[x * 4u + 2u] = b;
            dstRgba8[x * 4u + 3u] = a;
        }
        return;
    }

    std::vector<uint32_t> intSamples(rowSamples, 0u);
    for (size_t s = 0u; s < rowSamples; ++s) {
        const uint8_t* p = rowBuf + s * bps;
        intSamples[s] = (bps == 2u) ? static_cast<uint32_t>(er.U16(p)) : er.U32(p);
    }
    if (predictor == 2u) {
        const uint32_t mask = (bps == 2u) ? 0xFFFFu : 0xFFFFFFFFu;
        for (uint32_t x = 1u; x < rowWidth; ++x) {
            for (uint32_t c = 0u; c < spp; ++c) {
                const size_t idx = static_cast<size_t>(x) * spp + c;
                intSamples[idx] = (intSamples[idx] + intSamples[idx - spp]) & mask;
            }
        }
    }
    const double invMax = (bps == 2u) ? (1.0 / 65535.0) : (1.0 / 4294967295.0);
    const bool invertWhite = (photometric == 0u);
    for (uint32_t x = 0u; x < copyPixels; ++x) {
        auto toNorm = [&](uint32_t c) -> float {
            float v = static_cast<float>(
                static_cast<double>(intSamples[static_cast<size_t>(x) * spp + c]) * invMax);
            if (invertWhite && spp <= 2u && c == 0u) v = 1.0f - v;
            return v;
        };
        float r = toNorm(0u);
        float g = r;
        float b = r;
        float a = 1.0f;
        if (spp == 2u) {
            if (photometric <= 1u) {
                a = toNorm(1u);
            } else {
                g = toNorm(1u);
                b = 0.0f;
            }
        } else if (spp == 3u) {
            g = toNorm(1u);
            b = toNorm(2u);
        } else if (spp >= 4u) {
            g = toNorm(1u);
            b = toNorm(2u);
            a = toNorm(3u);
        }
        if (isSRGB) {
            r = SRGBToLinear(r);
            g = SRGBToLinear(g);
            b = SRGBToLinear(b);
        }
        dstRgbaLin[x * 4u + 0u] = r;
        dstRgbaLin[x * 4u + 1u] = g;
        dstRgbaLin[x * 4u + 2u] = b;
        dstRgbaLin[x * 4u + 3u] = a;
    }
}

bool LoadBasisKtx2FromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB, HostTexture* out) {
    if (byteLen > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    static std::once_flag sBasisuInitOnce;
    std::call_once(sBasisuInitOnce, []() { basist::basisu_transcoder_init(); });

    basist::ktx2_transcoder transcoder;
    if (!transcoder.init(bytes, static_cast<uint32_t>(byteLen)) ||
        !transcoder.start_transcoding()) {
        std::fprintf(stderr, "[KTX2] Failed to initialize BasisU transcoder\n");
        return false;
    }

    const uint32_t width = transcoder.get_width();
    const uint32_t height = transcoder.get_height();
    const uint32_t levels = std::max(1u, transcoder.get_levels());
    const uint32_t layers = std::max(1u, transcoder.get_layers());
    const uint32_t faces = transcoder.get_faces();
    if (width == 0u || width > 65536u || height == 0u || height > 65536u ||
        (faces != 1u && faces != 6u) || layers > 65536u || levels > 32u) {
        return false;
    }
    const uint64_t totalSlices64 = static_cast<uint64_t>(layers) * faces;
    if (totalSlices64 == 0ull || totalSlices64 > 65536ull) {
        return false;
    }
    const uint32_t totalSlices = static_cast<uint32_t>(totalSlices64);
    const bool isHdr = transcoder.is_hdr();
    const bool srgb =
        !isHdr &&
        (isSRGB || (transcoder.get_dfd_transfer_func() == basist::KTX2_KHR_DF_TRANSFER_SRGB));
    const bool canBlockCompress =
        (width >= 4u && height >= 4u && (width & 3u) == 0u && (height & 3u) == 0u);

    *out = HostTexture{};
    out->width = width;
    out->height = height;
    out->isSRGB = srgb;
    out->isHDR = isHdr;
    out->isCubemap = (faces == 6u);
    out->arrayLayers = totalSlices;

    constexpr uint64_t kMaxBasisOutputBytes = 2048ull * 1024ull * 1024ull;

    if (canBlockCompress) {
        const basist::transcoder_texture_format targetFmt =
            isHdr ? basist::transcoder_texture_format::cTFBC6H
                  : basist::transcoder_texture_format::cTFBC7_RGBA;
        out->bcFormat = isHdr ? CompressedTexFormat::kBC6H_UF16
                              : (srgb ? CompressedTexFormat::kBC7SRGB : CompressedTexFormat::kBC7);

        std::vector<uint32_t> levelW(levels, 1u);
        std::vector<uint32_t> levelH(levels, 1u);
        std::vector<uint32_t> levelBlocks(levels, 1u);
        std::vector<size_t> levelSliceBytes(levels, 0u);
        uint64_t totalBcBytes64 = 0ull;
        for (uint32_t m = 0u; m < levels; ++m) {
            const uint32_t mw = std::max(1u, width >> m);
            const uint32_t mh = std::max(1u, height >> m);
            const uint32_t bw = std::max(1u, (mw + 3u) >> 2u);
            const uint32_t bh = std::max(1u, (mh + 3u) >> 2u);
            const uint64_t blocks64 = static_cast<uint64_t>(bw) * bh;
            if (blocks64 == 0ull || blocks64 > std::numeric_limits<uint32_t>::max()) {
                *out = HostTexture{};
                return false;
            }
            const uint64_t sb64 = blocks64 * 16ull;
            const uint64_t lvl64 = sb64 * totalSlices;
            if (lvl64 > kMaxBasisOutputBytes - totalBcBytes64) {
                *out = HostTexture{};
                return false;
            }
            levelW[m] = mw;
            levelH[m] = mh;
            levelBlocks[m] = static_cast<uint32_t>(blocks64);
            levelSliceBytes[m] = static_cast<size_t>(sb64);
            totalBcBytes64 += lvl64;
        }

        out->bcData.resize(static_cast<size_t>(totalBcBytes64));
        out->bcMips.resize(static_cast<size_t>(totalSlices) * levels);
        size_t cur = 0u;
        for (uint32_t slice = 0u; slice < totalSlices; ++slice) {
            for (uint32_t m = 0u; m < levels; ++m) {
                const size_t idx = static_cast<size_t>(slice) * levels + m;
                out->bcMips[idx] =
                    CompressedMipSlice{levelW[m], levelH[m], cur, levelSliceBytes[m]};
                cur += levelSliceBytes[m];
            }
        }

        auto transcodeOne = [&](uint32_t m, uint32_t layer, uint32_t face) -> bool {
            const uint32_t slice = layer * faces + face;
            const size_t idx = static_cast<size_t>(slice) * levels + m;
            return transcoder.transcode_image_level(
                m, layer, face, out->bcData.data() + out->bcMips[idx].byteOffset, levelBlocks[m],
                targetFmt);
        };
        if (transcoder.is_video()) {
            for (uint32_t layer = 0u; layer < layers; ++layer) {
                for (uint32_t face = 0u; face < faces; ++face) {
                    for (uint32_t m = 0u; m < levels; ++m) {
                        if (!transcodeOne(m, layer, face)) {
                            *out = HostTexture{};
                            return false;
                        }
                    }
                }
            }
        } else {
            for (uint32_t m = 0u; m < levels; ++m) {
                for (uint32_t layer = 0u; layer < layers; ++layer) {
                    for (uint32_t face = 0u; face < faces; ++face) {
                        if (!transcodeOne(m, layer, face)) {
                            *out = HostTexture{};
                            return false;
                        }
                    }
                }
            }
        }
        return true;
    }

    const uint64_t pixelCount64 = static_cast<uint64_t>(width) * height;
    const uint64_t bytesPerSlice64 = pixelCount64 * (isHdr ? 16ull : 4ull);
    if (pixelCount64 == 0ull || pixelCount64 > std::numeric_limits<uint32_t>::max() ||
        bytesPerSlice64 > kMaxBasisOutputBytes / totalSlices) {
        *out = HostTexture{};
        return false;
    }
    const size_t pixelCount = static_cast<size_t>(pixelCount64);
    const uint32_t pixelCount32 = static_cast<uint32_t>(pixelCount64);

    if (!isHdr) {
        out->rgba8.resize(static_cast<size_t>(totalSlices) * pixelCount * 4u);
        for (uint32_t layer = 0u; layer < layers; ++layer) {
            for (uint32_t face = 0u; face < faces; ++face) {
                const uint32_t slice = layer * faces + face;
                uint8_t* dstSlice =
                    out->rgba8.data() + static_cast<size_t>(slice) * pixelCount * 4u;
                if (!transcoder.transcode_image_level(
                        0u, layer, face, dstSlice, pixelCount32,
                        basist::transcoder_texture_format::cTFRGBA32)) {
                    *out = HostTexture{};
                    return false;
                }
            }
        }
        return true;
    }

    out->rgbaLinear.resize(static_cast<size_t>(totalSlices) * pixelCount * 4u);
    std::vector<uint16_t> halfBuf(pixelCount * 4u, 0u);
    for (uint32_t layer = 0u; layer < layers; ++layer) {
        for (uint32_t face = 0u; face < faces; ++face) {
            const uint32_t slice = layer * faces + face;
            if (!transcoder.transcode_image_level(
                    0u, layer, face, halfBuf.data(), pixelCount32,
                    basist::transcoder_texture_format::cTFRGBA_HALF)) {
                *out = HostTexture{};
                return false;
            }
            float* dstSlice = out->rgbaLinear.data() + static_cast<size_t>(slice) * pixelCount * 4u;
            for (size_t i = 0u; i < pixelCount * 4u; ++i) {
                dstSlice[i] = HalfToFloat(halfBuf[i]);
            }
        }
    }
    return true;
}

} // namespace

bool IsKtx2Memory(const uint8_t* bytes, size_t byteLen) {
    return bytes != nullptr && byteLen >= 80u && std::memcmp(bytes, kKtx2Magic, 12u) == 0;
}

bool LoadKtx2FromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB, HostTexture* out) {
    if (out == nullptr || !IsKtx2Memory(bytes, byteLen)) return false;

    const uint32_t vkFormat = ReadU32Le(bytes + 12u);
    const uint32_t width = ReadU32Le(bytes + 20u);
    const uint32_t rawHeight = ReadU32Le(bytes + 24u);
    const uint32_t height = std::max(1u, rawHeight);
    const uint32_t depth = ReadU32Le(bytes + 28u);
    const uint32_t rawLayers = ReadU32Le(bytes + 32u);
    const uint32_t faceCount = ReadU32Le(bytes + 36u);
    const uint32_t rawLevels = ReadU32Le(bytes + 40u);
    const uint32_t supercomp = ReadU32Le(bytes + 44u);
    const uint32_t dfdOffset = ReadU32Le(bytes + 48u);
    const uint32_t dfdLength = ReadU32Le(bytes + 52u);

    if (width == 0u || width > 65536u || height > 65536u || depth > 1u ||
        (faceCount != 1u && faceCount != 6u)) {
        return false;
    }

    const bool useBasisTranscoder = (vkFormat == 0u) ||
                                    (vkFormat == basist::KTX2_FORMAT_ASTC_4x4_SFLOAT_BLOCK) ||
                                    (vkFormat == basist::KTX2_FORMAT_ASTC_6x6_SFLOAT_BLOCK) ||
                                    (vkFormat >= basist::KTX2_FORMAT_ASTC_4x4_UNORM_BLOCK &&
                                     vkFormat <= basist::KTX2_FORMAT_ASTC_12x12_SRGB_BLOCK);
    if (useBasisTranscoder) {
        return LoadBasisKtx2FromMemory(bytes, byteLen, isSRGB, out);
    }

    if (supercomp != 0u && supercomp != 2u && supercomp != 3u) {
        std::fprintf(stderr, "[KTX2] Unsupported supercompressionScheme %u\n", supercomp);
        return false;
    }

    const uint32_t effLayers = std::max(1u, rawLayers);
    const uint32_t effLevels = std::max(1u, rawLevels);
    if (effLayers > 65536u || effLevels > 32u) return false;
    const size_t levelIndexBytes = static_cast<size_t>(effLevels) * 24u;
    if (80u + levelIndexBytes > byteLen) return false;

    std::vector<Ktx2LevelEntry> levels(effLevels);
    for (uint32_t m = 0u; m < effLevels; ++m) {
        const uint8_t* p = bytes + 80u + static_cast<size_t>(m) * 24u;
        levels[m].byteOffset = ReadU64Le(p + 0u);
        levels[m].byteLength = ReadU64Le(p + 8u);
        levels[m].uncompressedByteLength = ReadU64Le(p + 16u);
        if (levels[m].byteOffset > byteLen ||
            levels[m].byteLength > byteLen - levels[m].byteOffset ||
            levels[m].uncompressedByteLength > 512ull * 1024ull * 1024ull) {
            return false;
        }
    }

    uint8_t dfdTransfer = 0u;
    if (dfdLength >= 28u && dfdOffset <= byteLen && dfdLength <= byteLen - dfdOffset) {
        dfdTransfer = bytes[dfdOffset + 4u + 10u];
    }

    const Ktx2FormatInfo fmt = MapKtx2Format(vkFormat, dfdTransfer, isSRGB);
    if (fmt.bcFormat == CompressedTexFormat::kNone && fmt.pixelKind == Ktx2PixelKind::kNone) {
        std::fprintf(stderr, "[KTX2] Unsupported VkFormat %u\n", vkFormat);
        return false;
    }

    const uint32_t totalSlices = effLayers * faceCount;
    if (totalSlices > 65536u) return false;

    auto extractLevel = [&](uint32_t m, size_t expectedBytes,
                            std::vector<uint8_t>* outBuf) -> bool {
        const Ktx2LevelEntry& lv = levels[m];
        if (supercomp == 0u) {
            if (lv.byteLength < expectedBytes) return false;
            outBuf->assign(bytes + lv.byteOffset, bytes + lv.byteOffset + expectedBytes);
            return true;
        }
        const size_t targetSize = static_cast<size_t>(lv.uncompressedByteLength);
        if (targetSize < expectedBytes) return false;
        if (supercomp == 2u) {
            return ZstdDecompressExact(bytes + lv.byteOffset, static_cast<size_t>(lv.byteLength),
                                       targetSize, outBuf);
        }
        return ZlibDecompressExact(bytes + lv.byteOffset, static_cast<size_t>(lv.byteLength),
                                   targetSize, outBuf);
    };

    *out = HostTexture{};
    out->width = width;
    out->height = height;
    out->isSRGB = fmt.isSRGB;
    out->isHDR = fmt.isHDR;
    out->isCubemap = (faceCount == 6u);
    out->arrayLayers = totalSlices;

    if (fmt.bcFormat != CompressedTexFormat::kNone) {
        out->bcFormat = fmt.bcFormat;
        std::vector<std::vector<uint8_t>> levelBufs(effLevels);
        std::vector<size_t> sliceBytesPerLevel(effLevels, 0u);
        size_t totalBcBytes = 0u;

        for (uint32_t m = 0u; m < effLevels; ++m) {
            const uint32_t mw = std::max(1u, width >> m);
            const uint32_t mh = std::max(1u, height >> m);
            const uint32_t bw = std::max(1u, (mw + 3u) >> 2u);
            const uint32_t bh = std::max(1u, (mh + 3u) >> 2u);
            const size_t sb = static_cast<size_t>(bw) * bh * fmt.blockBytes;
            sliceBytesPerLevel[m] = sb;
            const size_t lvlExpected = sb * totalSlices;
            if (!extractLevel(m, lvlExpected, &levelBufs[m])) {
                return false;
            }
            totalBcBytes += lvlExpected;
        }

        out->bcData.resize(totalBcBytes);
        out->bcMips.reserve(static_cast<size_t>(totalSlices) * effLevels);
        size_t cur = 0u;
        for (uint32_t slice = 0u; slice < totalSlices; ++slice) {
            for (uint32_t m = 0u; m < effLevels; ++m) {
                const uint32_t mw = std::max(1u, width >> m);
                const uint32_t mh = std::max(1u, height >> m);
                const size_t sb = sliceBytesPerLevel[m];
                std::memcpy(out->bcData.data() + cur,
                            levelBufs[m].data() + static_cast<size_t>(slice) * sb, sb);
                out->bcMips.push_back(CompressedMipSlice{mw, mh, cur, sb});
                cur += sb;
            }
        }
        return true;
    }

    size_t sliceBytes0 = 0u;
    if (fmt.pixelKind == Ktx2PixelKind::kEtc2Rgb) {
        const uint32_t bw = std::max(1u, (width + 3u) >> 2u);
        const uint32_t bh = std::max(1u, (height + 3u) >> 2u);
        sliceBytes0 = static_cast<size_t>(bw) * bh * fmt.blockBytes;
    } else {
        sliceBytes0 = static_cast<size_t>(width) * height * fmt.bytesPerPixel;
    }
    std::vector<uint8_t> lvl0;
    if (!extractLevel(0u, sliceBytes0 * totalSlices, &lvl0)) {
        return false;
    }

    const size_t pixelCount = static_cast<size_t>(width) * height;
    if (fmt.bytesPerPixel == 0u || fmt.pixelKind == Ktx2PixelKind::kR8 ||
        fmt.pixelKind == Ktx2PixelKind::kRg8 || fmt.pixelKind == Ktx2PixelKind::kRgb8 ||
        fmt.pixelKind == Ktx2PixelKind::kRgba8 || fmt.pixelKind == Ktx2PixelKind::kBgra8) {
        out->rgba8.resize(static_cast<size_t>(totalSlices) * pixelCount * 4u);
        for (uint32_t slice = 0u; slice < totalSlices; ++slice) {
            const uint8_t* srcSlice = lvl0.data() + static_cast<size_t>(slice) * sliceBytes0;
            uint8_t* dstSlice = out->rgba8.data() + static_cast<size_t>(slice) * pixelCount * 4u;
            if (!DecodeKtx2SliceRgba8(srcSlice, width, height, fmt.pixelKind, dstSlice)) {
                return false;
            }
        }
        return true;
    }

    out->rgbaLinear.resize(static_cast<size_t>(totalSlices) * pixelCount * 4u);
    for (uint32_t slice = 0u; slice < totalSlices; ++slice) {
        const uint8_t* srcSlice = lvl0.data() + static_cast<size_t>(slice) * sliceBytes0;
        float* dstSlice = out->rgbaLinear.data() + static_cast<size_t>(slice) * pixelCount * 4u;
        DecodeKtx2SliceLinear(srcSlice, pixelCount, fmt, dstSlice);
    }
    return true;
}

bool LoadKtx2FromFile(const std::string& path, bool isSRGB, HostTexture* out) {
    std::vector<uint8_t> bytes;
    if (!ReadBinaryFile(path, &bytes)) return false;
    return LoadKtx2FromMemory(bytes.data(), bytes.size(), isSRGB, out);
}

bool IsTiffMemory(const uint8_t* bytes, size_t byteLen) {
    if (bytes == nullptr || byteLen < 8u) return false;
    const bool ii = (bytes[0] == 'I' && bytes[1] == 'I');
    const bool mm = (bytes[0] == 'M' && bytes[1] == 'M');
    if (!ii && !mm) return false;
    const uint16_t ver = mm ? ReadU16Be(bytes + 2u) : ReadU16Le(bytes + 2u);
    if (ver == 42u) return true;
    if (ver == 43u && byteLen >= 16u) {
        const uint16_t offSz = mm ? ReadU16Be(bytes + 4u) : ReadU16Le(bytes + 4u);
        const uint16_t resv = mm ? ReadU16Be(bytes + 6u) : ReadU16Le(bytes + 6u);
        return offSz == 8u && resv == 0u;
    }
    return false;
}

bool LoadTiffFromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB, HostTexture* out) {
    if (out == nullptr || !IsTiffMemory(bytes, byteLen)) return false;

    const TiffEndianReader er{bytes[0] == 'M'};
    const uint16_t version = er.U16(bytes + 2u);
    const bool isBigTiff = (version == 43u);
    const uint64_t ifdOffset =
        isBigTiff ? er.U64(bytes + 8u) : static_cast<uint64_t>(er.U32(bytes + 4u));

    const size_t countBytes = isBigTiff ? 8u : 2u;
    const size_t entryBytes = isBigTiff ? 20u : 12u;
    if (ifdOffset > byteLen || countBytes > byteLen - ifdOffset) return false;

    const uint64_t numEntries =
        isBigTiff ? er.U64(bytes + ifdOffset) : static_cast<uint64_t>(er.U16(bytes + ifdOffset));
    if (numEntries == 0u || numEntries > 4096u) return false;
    const uint64_t entriesStart = ifdOffset + countBytes;
    if (numEntries * entryBytes > byteLen - entriesStart) return false;

    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t compression = 1u;
    uint32_t photometric = 1u;
    uint32_t spp = 1u;
    uint32_t rowsPerStrip = 0u;
    uint32_t planarConfig = 1u;
    uint32_t predictor = 1u;
    uint32_t tileW = 0u;
    uint32_t tileH = 0u;
    std::vector<uint64_t> bitsPerSample{1u};
    std::vector<uint64_t> sampleFormats{1u};
    std::vector<uint64_t> stripOffsets;
    std::vector<uint64_t> stripByteCounts;
    std::vector<uint64_t> tileOffsets;
    std::vector<uint64_t> tileByteCounts;

    for (uint64_t i = 0u; i < numEntries; ++i) {
        const uint8_t* entry = bytes + entriesStart + i * entryBytes;
        const uint16_t tag = er.U16(entry);
        TiffTagValues vals;
        if (!ParseTiffTagValues(bytes, byteLen, er, isBigTiff, entry, &vals) || vals.ints.empty()) {
            continue;
        }
        switch (tag) {
        case 256u:
            width = static_cast<uint32_t>(vals.ints[0]);
            break;
        case 257u:
            height = static_cast<uint32_t>(vals.ints[0]);
            break;
        case 258u:
            bitsPerSample = std::move(vals.ints);
            break;
        case 259u:
            compression = static_cast<uint32_t>(vals.ints[0]);
            break;
        case 262u:
            photometric = static_cast<uint32_t>(vals.ints[0]);
            break;
        case 273u:
            stripOffsets = std::move(vals.ints);
            break;
        case 277u:
            spp = static_cast<uint32_t>(vals.ints[0]);
            break;
        case 278u:
            rowsPerStrip = static_cast<uint32_t>(vals.ints[0]);
            break;
        case 279u:
            stripByteCounts = std::move(vals.ints);
            break;
        case 284u:
            planarConfig = static_cast<uint32_t>(vals.ints[0]);
            break;
        case 317u:
            predictor = static_cast<uint32_t>(vals.ints[0]);
            break;
        case 322u:
            tileW = static_cast<uint32_t>(vals.ints[0]);
            break;
        case 323u:
            tileH = static_cast<uint32_t>(vals.ints[0]);
            break;
        case 324u:
            tileOffsets = std::move(vals.ints);
            break;
        case 325u:
            tileByteCounts = std::move(vals.ints);
            break;
        case 339u:
            sampleFormats = std::move(vals.ints);
            break;
        default:
            break;
        }
    }

    if (width == 0u || height == 0u || width > 65536u || height > 65536u || spp == 0u || spp > 4u ||
        planarConfig != 1u) {
        return false;
    }
    const uint32_t bpsBits = static_cast<uint32_t>(bitsPerSample[0]);
    for (uint64_t b : bitsPerSample) {
        if (b != bpsBits) return false;
    }
    const uint32_t sampleFmt = static_cast<uint32_t>(sampleFormats[0]);
    if (sampleFmt == 1u) {
        if (bpsBits != 8u && bpsBits != 16u && bpsBits != 32u) return false;
    } else if (sampleFmt == 3u) {
        if (bpsBits != 16u && bpsBits != 32u) return false;
    } else {
        return false;
    }
    if (compression != 1u && compression != 5u && compression != 8u && compression != 32946u &&
        compression != 32773u) {
        std::fprintf(stderr, "[TIFF] Unsupported compression %u\n", compression);
        return false;
    }
    if (predictor != 1u && predictor != 2u && predictor != 3u) {
        return false;
    }
    if (predictor == 2u && sampleFmt != 1u) return false;
    if (predictor == 3u && sampleFmt != 3u) return false;

    const bool is8Bit = (sampleFmt == 1u && bpsBits == 8u);
    const bool isHdr = (sampleFmt == 3u);
    const uint32_t bytesPerSample = bpsBits / 8u;
    const size_t pixelCount = static_cast<size_t>(width) * height;

    constexpr uint32_t kMaxTiffTileDim = 65536u;
    constexpr uint64_t kMaxTiffTileBytes = 256ull * 1024ull * 1024ull;
    uint64_t tileRowBytes64 = 0ull;
    uint64_t expectedTileBytes64 = 0ull;
    if (!tileOffsets.empty()) {
        if (tileW == 0u || tileH == 0u || tileW > kMaxTiffTileDim || tileH > kMaxTiffTileDim ||
            tileOffsets.size() != tileByteCounts.size()) {
            return false;
        }
        tileRowBytes64 = static_cast<uint64_t>(tileW) * static_cast<uint64_t>(spp) * bytesPerSample;
        if (tileRowBytes64 == 0ull ||
            static_cast<uint64_t>(tileH) > std::numeric_limits<uint64_t>::max() / tileRowBytes64) {
            return false;
        }
        expectedTileBytes64 = tileRowBytes64 * static_cast<uint64_t>(tileH);
        if (expectedTileBytes64 > kMaxTiffTileBytes) {
            return false;
        }
    }

    *out = HostTexture{};
    out->width = width;
    out->height = height;
    out->isHDR = isHdr;
    out->isSRGB = is8Bit ? isSRGB : false;
    if (is8Bit) {
        out->rgba8.assign(pixelCount * 4u, 0u);
    } else {
        out->rgbaLinear.assign(pixelCount * 4u, 0.0f);
    }

    std::vector<uint8_t> decBuf;

    if (!tileOffsets.empty()) {
        const uint32_t tilesAcross = (width + tileW - 1u) / tileW;
        const uint32_t tilesDown = (height + tileH - 1u) / tileH;
        const size_t expectedTiles = static_cast<size_t>(tilesAcross) * tilesDown;
        if (tileOffsets.size() < expectedTiles) return false;
        const size_t tileRowBytes = static_cast<size_t>(tileRowBytes64);
        const size_t expectedTileBytes = static_cast<size_t>(expectedTileBytes64);

        for (uint32_t ty = 0u; ty < tilesDown; ++ty) {
            for (uint32_t tx = 0u; tx < tilesAcross; ++tx) {
                const size_t tIdx = static_cast<size_t>(ty) * tilesAcross + tx;
                const uint64_t off = tileOffsets[tIdx];
                const uint64_t cnt = tileByteCounts[tIdx];
                if (off > byteLen || cnt > byteLen - off) return false;
                if (!DecodeTiffBlockBytes(bytes + off, static_cast<size_t>(cnt), compression,
                                          expectedTileBytes, &decBuf)) {
                    return false;
                }
                const uint32_t x0 = tx * tileW;
                const uint32_t y0 = ty * tileH;
                const uint32_t copyW = std::min(tileW, width - x0);
                const uint32_t copyH = std::min(tileH, height - y0);
                for (uint32_t ly = 0u; ly < copyH; ++ly) {
                    uint8_t* rowPtr = decBuf.data() + static_cast<size_t>(ly) * tileRowBytes;
                    const size_t dstOff = (static_cast<size_t>(y0 + ly) * width + x0) * 4u;
                    ApplyTiffPredictorAndConvertRow(
                        rowPtr, tileW, spp, bpsBits, sampleFmt, predictor, photometric, isSRGB, er,
                        copyW, is8Bit ? (out->rgba8.data() + dstOff) : nullptr,
                        is8Bit ? nullptr : (out->rgbaLinear.data() + dstOff));
                }
            }
        }
        return true;
    }

    if (stripOffsets.empty()) return false;
    if (rowsPerStrip == 0u || rowsPerStrip > height) rowsPerStrip = height;
    const uint32_t expectedStrips = (height + rowsPerStrip - 1u) / rowsPerStrip;
    if (stripOffsets.size() < expectedStrips) return false;
    const size_t rowBytes = static_cast<size_t>(width) * spp * bytesPerSample;

    for (uint32_t s = 0u; s < expectedStrips; ++s) {
        const uint32_t y0 = s * rowsPerStrip;
        const uint32_t rows = std::min(rowsPerStrip, height - y0);
        const size_t expectedStripBytes = static_cast<size_t>(rows) * rowBytes;
        const uint64_t off = stripOffsets[s];
        const uint64_t cnt = (s < stripByteCounts.size())
                                 ? stripByteCounts[s]
                                 : static_cast<uint64_t>(expectedStripBytes);
        if (off > byteLen || cnt > byteLen - off) return false;
        if (!DecodeTiffBlockBytes(bytes + off, static_cast<size_t>(cnt), compression,
                                  expectedStripBytes, &decBuf)) {
            return false;
        }
        for (uint32_t ly = 0u; ly < rows; ++ly) {
            uint8_t* rowPtr = decBuf.data() + static_cast<size_t>(ly) * rowBytes;
            const size_t dstOff = static_cast<size_t>(y0 + ly) * width * 4u;
            ApplyTiffPredictorAndConvertRow(rowPtr, width, spp, bpsBits, sampleFmt, predictor,
                                            photometric, isSRGB, er, width,
                                            is8Bit ? (out->rgba8.data() + dstOff) : nullptr,
                                            is8Bit ? nullptr : (out->rgbaLinear.data() + dstOff));
        }
    }
    return true;
}

bool LoadTiffFromFile(const std::string& path, bool isSRGB, HostTexture* out) {
    std::vector<uint8_t> bytes;
    if (!ReadBinaryFile(path, &bytes)) return false;
    return LoadTiffFromMemory(bytes.data(), bytes.size(), isSRGB, out);
}

bool IsWebpMemory(const uint8_t* bytes, size_t byteLen) {
    return bytes != nullptr && byteLen >= 12u && std::memcmp(bytes, "RIFF", 4u) == 0 &&
           std::memcmp(bytes + 8u, "WEBP", 4u) == 0;
}

bool LoadWebpFromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB, HostTexture* out) {
    if (out == nullptr || !IsWebpMemory(bytes, byteLen)) return false;

    int w = 0;
    int h = 0;
    if (WebPGetInfo(bytes, byteLen, &w, &h) == 0 || w <= 0 || h <= 0 || w > 65536 || h > 65536) {
        return false;
    }

    int decW = 0;
    int decH = 0;
    uint8_t* decoded = WebPDecodeRGBA(bytes, byteLen, &decW, &decH);
    if (decoded == nullptr) {
        return false;
    }
    if (decW <= 0 || decH <= 0 || decW > 65536 || decH > 65536) {
        WebPFree(decoded);
        return false;
    }

    const uint64_t byteCount64 = static_cast<uint64_t>(decW) * static_cast<uint64_t>(decH) * 4ull;
    if (byteCount64 > 2048ull * 1024ull * 1024ull) {
        WebPFree(decoded);
        return false;
    }

    *out = HostTexture{};
    out->width = static_cast<uint32_t>(decW);
    out->height = static_cast<uint32_t>(decH);
    out->isSRGB = isSRGB;
    out->isHDR = false;
    out->rgba8.assign(decoded, decoded + static_cast<size_t>(byteCount64));
    WebPFree(decoded);
    return true;
}

bool LoadWebpFromFile(const std::string& path, bool isSRGB, HostTexture* out) {
    std::vector<uint8_t> bytes;
    if (!ReadBinaryFile(path, &bytes)) return false;
    return LoadWebpFromMemory(bytes.data(), bytes.size(), isSRGB, out);
}

} // namespace pbrt
