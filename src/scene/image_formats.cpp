#include "scene/image_formats.hpp"

#include "core/io_utils.hpp"
#include "scene/texture_format_utils.hpp"

#include <basisu_transcoder.h>
#include <miniz.h>
#include <tiffio.h>
#include <webp/decode.h>
#include <zstd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

namespace pbrt {

namespace {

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
constexpr uint32_t kVkFormatEtc2RgbUnorm = 147u;
constexpr uint32_t kVkFormatEtc2RgbSrgb = 148u;

struct Ktx2LevelEntry {
    uint64_t byteOffset = 0u;
    uint64_t byteLength = 0u;
    uint64_t uncompressedByteLength = 0u;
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

void DecodeEtc2SliceRgba8(const uint8_t* src, uint32_t w, uint32_t h, uint8_t* dst) {
    const uint32_t bxCount = BlockDim4(w);
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const size_t blkIdx = static_cast<size_t>(y >> 2u) * bxCount + (x >> 2u);
            uint8_t rgba[4]{};
            DecodeEtc2Block(src + blkIdx * 8u, x & 3u, y & 3u, rgba);
            std::memcpy(dst + (static_cast<size_t>(y) * w + x) * 4u, rgba, 4u);
        }
    }
}

constexpr std::array<FormatTableEntry, 34u> kKtx2FormatTable = {{
    {9u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kR8,
     SrgbPolicy::kCallerOrDfdSRGB, false},
    {15u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kR8,
     SrgbPolicy::kForceSRGB, false},
    {16u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kRg8,
     SrgbPolicy::kLinear, false},
    {22u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kRg8,
     SrgbPolicy::kForceSRGB, false},
    {23u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kRgb24,
     SrgbPolicy::kCallerOrDfdSRGB, false},
    {29u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kRgb24,
     SrgbPolicy::kForceSRGB, false},
    {37u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kRgba8,
     SrgbPolicy::kCallerOrDfdSRGB, false},
    {43u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kRgba8,
     SrgbPolicy::kForceSRGB, false},
    {44u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kBgra8,
     SrgbPolicy::kCallerOrDfdSRGB, false},
    {50u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kBgra8,
     SrgbPolicy::kForceSRGB, false},
    {70u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kR16Unorm,
     SrgbPolicy::kLinear, false},
    {76u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kR16F,
     SrgbPolicy::kLinear, false},
    {83u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kRg16F,
     SrgbPolicy::kLinear, false},
    {97u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kRgba16F,
     SrgbPolicy::kLinear, false},
    {100u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kR32F,
     SrgbPolicy::kLinear, false},
    {103u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kRg32F,
     SrgbPolicy::kLinear, false},
    {106u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kRgb32F,
     SrgbPolicy::kLinear, false},
    {109u, CompressedTexFormat::kNone, CompressedTexFormat::kNone, UncompressedPixelKind::kRgba32F,
     SrgbPolicy::kLinear, false},
    {131u, CompressedTexFormat::kBC1, CompressedTexFormat::kBC1SRGB, UncompressedPixelKind::kNone,
     SrgbPolicy::kCallerSRGB, false},
    {132u, CompressedTexFormat::kBC1SRGB, CompressedTexFormat::kBC1SRGB,
     UncompressedPixelKind::kNone, SrgbPolicy::kForceSRGB, false},
    {133u, CompressedTexFormat::kBC1, CompressedTexFormat::kBC1SRGB, UncompressedPixelKind::kNone,
     SrgbPolicy::kCallerSRGB, false},
    {134u, CompressedTexFormat::kBC1SRGB, CompressedTexFormat::kBC1SRGB,
     UncompressedPixelKind::kNone, SrgbPolicy::kForceSRGB, false},
    {135u, CompressedTexFormat::kBC2, CompressedTexFormat::kBC2SRGB, UncompressedPixelKind::kNone,
     SrgbPolicy::kCallerSRGB, false},
    {136u, CompressedTexFormat::kBC2SRGB, CompressedTexFormat::kBC2SRGB,
     UncompressedPixelKind::kNone, SrgbPolicy::kForceSRGB, false},
    {137u, CompressedTexFormat::kBC3, CompressedTexFormat::kBC3SRGB, UncompressedPixelKind::kNone,
     SrgbPolicy::kCallerSRGB, false},
    {138u, CompressedTexFormat::kBC3SRGB, CompressedTexFormat::kBC3SRGB,
     UncompressedPixelKind::kNone, SrgbPolicy::kForceSRGB, false},
    {139u, CompressedTexFormat::kBC4, CompressedTexFormat::kNone, UncompressedPixelKind::kNone,
     SrgbPolicy::kLinear, false},
    {140u, CompressedTexFormat::kBC4S, CompressedTexFormat::kNone, UncompressedPixelKind::kNone,
     SrgbPolicy::kLinear, false},
    {141u, CompressedTexFormat::kBC5, CompressedTexFormat::kNone, UncompressedPixelKind::kNone,
     SrgbPolicy::kLinear, false},
    {142u, CompressedTexFormat::kBC5S, CompressedTexFormat::kNone, UncompressedPixelKind::kNone,
     SrgbPolicy::kLinear, false},
    {143u, CompressedTexFormat::kBC6H_UF16, CompressedTexFormat::kNone,
     UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {144u, CompressedTexFormat::kBC6H_SF16, CompressedTexFormat::kNone,
     UncompressedPixelKind::kNone, SrgbPolicy::kLinear, false},
    {145u, CompressedTexFormat::kBC7, CompressedTexFormat::kBC7SRGB, UncompressedPixelKind::kNone,
     SrgbPolicy::kCallerSRGB, false},
    {146u, CompressedTexFormat::kBC7SRGB, CompressedTexFormat::kBC7SRGB,
     UncompressedPixelKind::kNone, SrgbPolicy::kForceSRGB, false},
}};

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

    *out = HostTexture{};
    out->width = width;
    out->height = height;
    out->isSRGB = srgb;
    out->isHDR = isHdr;
    out->isCubemap = (faces == 6u);
    out->arrayLayers = totalSlices;

    constexpr uint64_t kMaxBasisOutputBytes = 2048ull * 1024ull * 1024ull;

    if (IsBlockAligned4(width, height)) {
        const basist::transcoder_texture_format targetFmt =
            isHdr ? basist::transcoder_texture_format::cTFBC6H
                  : basist::transcoder_texture_format::cTFBC7_RGBA;
        out->bcFormat = isHdr ? CompressedTexFormat::kBC6H_UF16
                              : (srgb ? CompressedTexFormat::kBC7SRGB : CompressedTexFormat::kBC7);
        const uint32_t blockBytes = GetCompressedFormatInfo(out->bcFormat).blockBytes;

        std::vector<uint32_t> levelW(levels, 1u);
        std::vector<uint32_t> levelH(levels, 1u);
        std::vector<uint32_t> levelBlocks(levels, 1u);
        std::vector<size_t> levelSliceBytes(levels, 0u);
        uint64_t totalBcBytes64 = 0ull;
        for (uint32_t m = 0u; m < levels; ++m) {
            const uint32_t mw = MipDim(width, m);
            const uint32_t mh = MipDim(height, m);
            const uint64_t blocks64 = static_cast<uint64_t>(BlockDim4(mw)) * BlockDim4(mh);
            if (blocks64 == 0ull || blocks64 > std::numeric_limits<uint32_t>::max()) {
                *out = HostTexture{};
                return false;
            }
            const uint64_t sb64 = blocks64 * blockBytes;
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

struct TiffMemStream {
    const uint8_t* data = nullptr;
    size_t size = 0u;
    size_t pos = 0u;
};

tmsize_t TiffMemRead(thandle_t h, void* buf, tmsize_t size) {
    auto* s = static_cast<TiffMemStream*>(h);
    if (s == nullptr || buf == nullptr || size <= 0 || s->pos >= s->size) {
        return 0;
    }
    const size_t avail = s->size - s->pos;
    const size_t n = std::min(static_cast<size_t>(size), avail);
    std::memcpy(buf, s->data + s->pos, n);
    s->pos += n;
    return static_cast<tmsize_t>(n);
}

tmsize_t TiffMemWrite(thandle_t /*h*/, void* /*buf*/, tmsize_t /*size*/) {
    return 0;
}

toff_t TiffMemSeek(thandle_t h, toff_t off, int whence) {
    auto* s = static_cast<TiffMemStream*>(h);
    if (s == nullptr) {
        return static_cast<toff_t>(-1);
    }
    uint64_t nextPos = 0ull;
    if (whence == SEEK_SET) {
        nextPos = off;
    } else if (whence == SEEK_CUR) {
        const int64_t signedPos = static_cast<int64_t>(s->pos) + static_cast<int64_t>(off);
        if (signedPos < 0) return static_cast<toff_t>(-1);
        nextPos = static_cast<uint64_t>(signedPos);
    } else if (whence == SEEK_END) {
        const int64_t signedPos = static_cast<int64_t>(s->size) + static_cast<int64_t>(off);
        if (signedPos < 0) return static_cast<toff_t>(-1);
        nextPos = static_cast<uint64_t>(signedPos);
    } else {
        return static_cast<toff_t>(-1);
    }
    if (nextPos > s->size) {
        return static_cast<toff_t>(-1);
    }
    s->pos = static_cast<size_t>(nextPos);
    return static_cast<toff_t>(s->pos);
}

int TiffMemClose(thandle_t /*h*/) {
    return 0;
}

toff_t TiffMemSize(thandle_t h) {
    const auto* s = static_cast<const TiffMemStream*>(h);
    return (s != nullptr) ? static_cast<toff_t>(s->size) : 0u;
}

int TiffMemMap(thandle_t /*h*/, void** /*base*/, toff_t* /*size*/) {
    return 0;
}

void TiffMemUnmap(thandle_t /*h*/, void* /*base*/, toff_t /*size*/) {}

int TiffSilentHandler(TIFF* /*tif*/, void* /*userData*/, const char* /*module*/,
                      const char* /*fmt*/, va_list /*ap*/) {
    return 1;
}

void ConvertTiffRow(const uint8_t* rowPtr, uint32_t copyPixels, uint16_t spp, uint16_t bpsBits,
                    uint16_t sampleFmt, uint16_t photometric, bool isSRGB, bool isPlanar,
                    uint16_t planeIdx, uint8_t* dstRgba8, float* dstRgbaLin) {
    const bool isFloat = (sampleFmt == SAMPLEFORMAT_IEEEFP);
    const bool is8Bit = (!isFloat && bpsBits == 8u);
    const bool invertWhite = (!isFloat && photometric == PHOTOMETRIC_MINISWHITE && spp <= 2u);
    const bool grayAlpha = (spp == 2u && photometric <= PHOTOMETRIC_MINISBLACK);

    if (is8Bit) {
        if (isPlanar) {
            for (uint32_t x = 0u; x < copyPixels; ++x) {
                uint8_t s = rowPtr[x];
                uint8_t* d = dstRgba8 + static_cast<size_t>(x) * 4u;
                if (planeIdx == 0u) {
                    if (invertWhite) s = static_cast<uint8_t>(255u - s);
                    if (spp == 1u || grayAlpha) {
                        d[0] = s;
                        d[1] = s;
                        d[2] = s;
                        d[3] = 255u;
                    } else {
                        d[0] = s;
                        d[1] = 0u;
                        d[2] = 0u;
                        d[3] = 255u;
                    }
                } else if (planeIdx == 1u) {
                    d[grayAlpha ? 3u : 1u] = s;
                } else if (planeIdx == 2u) {
                    d[2] = s;
                } else if (planeIdx == 3u) {
                    d[3] = s;
                }
            }
            return;
        }
        for (uint32_t x = 0u; x < copyPixels; ++x) {
            const uint8_t* sp = rowPtr + static_cast<size_t>(x) * spp;
            uint8_t s0 = invertWhite ? static_cast<uint8_t>(255u - sp[0]) : sp[0];
            uint8_t r = s0;
            uint8_t g = s0;
            uint8_t b = s0;
            uint8_t a = 255u;
            if (spp == 2u) {
                if (grayAlpha) {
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
            uint8_t* d = dstRgba8 + static_cast<size_t>(x) * 4u;
            d[0] = r;
            d[1] = g;
            d[2] = b;
            d[3] = a;
        }
        return;
    }

    const uint32_t bps = bpsBits / 8u;
    const bool applySrgb = (!isFloat && isSRGB);
    auto readSample = [&](const uint8_t* p) -> float {
        if (isFloat) {
            float v = 0.0f;
            if (bps == 4u) {
                std::memcpy(&v, p, sizeof(float));
            } else {
                uint16_t h = 0u;
                std::memcpy(&h, p, sizeof(uint16_t));
                v = HalfToFloat(h);
            }
            return std::isfinite(v) ? v : 0.0f;
        }
        if (bps == 2u) {
            uint16_t u = 0u;
            std::memcpy(&u, p, sizeof(uint16_t));
            return Unorm16ToFloat(u);
        }
        uint32_t u = 0u;
        std::memcpy(&u, p, sizeof(uint32_t));
        return Unorm32ToFloat(u);
    };

    if (isPlanar) {
        for (uint32_t x = 0u; x < copyPixels; ++x) {
            float v = readSample(rowPtr + static_cast<size_t>(x) * bps);
            float* d = dstRgbaLin + static_cast<size_t>(x) * 4u;
            if (planeIdx == 0u) {
                if (invertWhite) v = 1.0f - v;
                if (applySrgb) v = SRGBToLinear(v);
                if (spp == 1u || grayAlpha) {
                    d[0] = v;
                    d[1] = v;
                    d[2] = v;
                    d[3] = 1.0f;
                } else {
                    d[0] = v;
                    d[1] = 0.0f;
                    d[2] = 0.0f;
                    d[3] = 1.0f;
                }
            } else if (planeIdx == 1u) {
                if (grayAlpha) {
                    d[3] = v;
                } else {
                    d[1] = applySrgb ? SRGBToLinear(v) : v;
                }
            } else if (planeIdx == 2u) {
                d[2] = applySrgb ? SRGBToLinear(v) : v;
            } else if (planeIdx == 3u) {
                d[3] = v;
            }
        }
        return;
    }

    for (uint32_t x = 0u; x < copyPixels; ++x) {
        const uint8_t* px = rowPtr + static_cast<size_t>(x) * spp * bps;
        float r = readSample(px);
        if (invertWhite) r = 1.0f - r;
        float g = r;
        float b = r;
        float a = 1.0f;
        if (spp == 2u) {
            if (grayAlpha) {
                a = readSample(px + bps);
            } else {
                g = readSample(px + bps);
                b = 0.0f;
            }
        } else if (spp == 3u) {
            g = readSample(px + bps);
            b = readSample(px + static_cast<size_t>(bps) * 2u);
        } else if (spp >= 4u) {
            g = readSample(px + bps);
            b = readSample(px + static_cast<size_t>(bps) * 2u);
            a = readSample(px + static_cast<size_t>(bps) * 3u);
        }
        if (applySrgb) {
            ApplySrgbToLinearRgb(r, g, b);
        }
        float* d = dstRgbaLin + static_cast<size_t>(x) * 4u;
        d[0] = r;
        d[1] = g;
        d[2] = b;
        d[3] = a;
    }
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

    const bool isEtc2 = (vkFormat == kVkFormatEtc2RgbUnorm || vkFormat == kVkFormatEtc2RgbSrgb);
    const TextureFormatMapping fmt =
        isEtc2 ? TextureFormatMapping{}
               : ResolveFormatTable(kKtx2FormatTable.data(), kKtx2FormatTable.size(), vkFormat,
                                    isSRGB, dfdTransfer == 2u);
    if (!isEtc2 && !fmt.Valid()) {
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
    out->isSRGB = isEtc2 ? (vkFormat == kVkFormatEtc2RgbSrgb || isSRGB) : fmt.isSRGB;
    out->isHDR = fmt.isHDR;
    out->isCubemap = (faceCount == 6u);
    out->arrayLayers = totalSlices;

    if (fmt.bcFormat != CompressedTexFormat::kNone) {
        out->bcFormat = fmt.bcFormat;
        std::vector<std::vector<uint8_t>> levelBufs(effLevels);
        std::vector<size_t> sliceBytesPerLevel(effLevels, 0u);
        size_t totalBcBytes = 0u;

        for (uint32_t m = 0u; m < effLevels; ++m) {
            const uint32_t mw = MipDim(width, m);
            const uint32_t mh = MipDim(height, m);
            const size_t sb = BlockSliceBytes(mw, mh, fmt.blockBytes);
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
                const uint32_t mw = MipDim(width, m);
                const uint32_t mh = MipDim(height, m);
                const size_t sb = sliceBytesPerLevel[m];
                std::memcpy(out->bcData.data() + cur,
                            levelBufs[m].data() + static_cast<size_t>(slice) * sb, sb);
                out->bcMips.push_back(CompressedMipSlice{mw, mh, cur, sb});
                cur += sb;
            }
        }
        return true;
    }

    const size_t sliceBytes0 = isEtc2 ? BlockSliceBytes(width, height, 8u)
                                      : static_cast<size_t>(width) * height * fmt.bytesPerPixel;
    std::vector<uint8_t> lvl0;
    if (!extractLevel(0u, sliceBytes0 * totalSlices, &lvl0)) {
        return false;
    }

    if (isEtc2) {
        const size_t pixelCount = static_cast<size_t>(width) * height;
        out->rgba8.resize(static_cast<size_t>(totalSlices) * pixelCount * 4u);
        for (uint32_t slice = 0u; slice < totalSlices; ++slice) {
            DecodeEtc2SliceRgba8(lvl0.data() + static_cast<size_t>(slice) * sliceBytes0, width,
                                 height,
                                 out->rgba8.data() + static_cast<size_t>(slice) * pixelCount * 4u);
        }
        return true;
    }

    DecodeUncompressedTextureLayers(lvl0.data(), width, height, totalSlices, sliceBytes0, fmt, out);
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

    static std::once_flag sTiffSilenceOnce;
    std::call_once(sTiffSilenceOnce, []() {
        TIFFSetWarningHandler(nullptr);
        TIFFSetErrorHandler(nullptr);
    });

    constexpr uint32_t kMaxTiffDim = 65536u;
    constexpr uint64_t kMaxTiffBlockBytes = 256ull * 1024ull * 1024ull;
    constexpr uint64_t kMaxTiffOutputBytes = 2048ull * 1024ull * 1024ull;

    std::unique_ptr<TIFFOpenOptions, decltype(&TIFFOpenOptionsFree)> opts(TIFFOpenOptionsAlloc(),
                                                                          &TIFFOpenOptionsFree);
    if (!opts) return false;
    TIFFOpenOptionsSetWarningHandlerExtR(opts.get(), TiffSilentHandler, nullptr);
    TIFFOpenOptionsSetErrorHandlerExtR(opts.get(), TiffSilentHandler, nullptr);
    TIFFOpenOptionsSetMaxSingleMemAlloc(opts.get(), static_cast<tmsize_t>(kMaxTiffBlockBytes));
    TIFFOpenOptionsSetMaxCumulatedMemAlloc(opts.get(),
                                           static_cast<tmsize_t>(kMaxTiffBlockBytes * 2ull));

    TiffMemStream stream{bytes, byteLen, 0u};
    std::unique_ptr<TIFF, decltype(&TIFFClose)> tif(
        TIFFClientOpenExt("memory.tif", "rm", &stream, TiffMemRead, TiffMemWrite, TiffMemSeek,
                          TiffMemClose, TiffMemSize, TiffMemMap, TiffMemUnmap, opts.get()),
        &TIFFClose);
    if (!tif) return false;

    uint32_t width = 0u;
    uint32_t height = 0u;
    uint16_t spp = 1u;
    uint16_t bpsBits = 1u;
    uint16_t sampleFmt = SAMPLEFORMAT_UINT;
    uint16_t photometric = PHOTOMETRIC_MINISBLACK;
    uint16_t planarConfig = PLANARCONFIG_CONTIG;
    if (TIFFGetField(tif.get(), TIFFTAG_IMAGEWIDTH, &width) == 0 ||
        TIFFGetField(tif.get(), TIFFTAG_IMAGELENGTH, &height) == 0) {
        return false;
    }
    TIFFGetFieldDefaulted(tif.get(), TIFFTAG_SAMPLESPERPIXEL, &spp);
    TIFFGetFieldDefaulted(tif.get(), TIFFTAG_BITSPERSAMPLE, &bpsBits);
    TIFFGetFieldDefaulted(tif.get(), TIFFTAG_SAMPLEFORMAT, &sampleFmt);
    TIFFGetFieldDefaulted(tif.get(), TIFFTAG_PHOTOMETRIC, &photometric);
    TIFFGetFieldDefaulted(tif.get(), TIFFTAG_PLANARCONFIG, &planarConfig);

    if (width == 0u || height == 0u || width > kMaxTiffDim || height > kMaxTiffDim || spp == 0u ||
        spp > 4u ||
        (planarConfig != PLANARCONFIG_CONTIG && planarConfig != PLANARCONFIG_SEPARATE)) {
        return false;
    }
    if (sampleFmt == SAMPLEFORMAT_UINT) {
        if (bpsBits != 8u && bpsBits != 16u && bpsBits != 32u) return false;
    } else if (sampleFmt == SAMPLEFORMAT_IEEEFP) {
        if (bpsBits != 16u && bpsBits != 32u) return false;
    } else {
        return false;
    }

    const bool is8Bit = (sampleFmt == SAMPLEFORMAT_UINT && bpsBits == 8u);
    const bool isHdr = (sampleFmt == SAMPLEFORMAT_IEEEFP);
    const bool isPlanar = (planarConfig == PLANARCONFIG_SEPARATE && spp > 1u);
    const uint32_t bytesPerSample = bpsBits / 8u;
    const uint32_t samplesPerUnit = isPlanar ? 1u : spp;
    const uint64_t pixelCount64 = static_cast<uint64_t>(width) * height;
    const uint64_t outBytes64 = pixelCount64 * (is8Bit ? 4ull : 16ull);
    if (pixelCount64 == 0ull || outBytes64 > kMaxTiffOutputBytes) {
        return false;
    }

    const bool isTiled = (TIFFIsTiled(tif.get()) != 0);
    uint32_t tileW = 0u;
    uint32_t tileH = 0u;
    uint64_t tileBytes64 = 0ull;
    uint64_t tileRowBytes64 = 0ull;
    uint64_t scanlineBytes64 = 0ull;
    if (isTiled) {
        if (TIFFGetField(tif.get(), TIFFTAG_TILEWIDTH, &tileW) == 0 ||
            TIFFGetField(tif.get(), TIFFTAG_TILELENGTH, &tileH) == 0 || tileW == 0u ||
            tileH == 0u || tileW > kMaxTiffDim || tileH > kMaxTiffDim) {
            return false;
        }
        const uint64_t minTileRow64 =
            static_cast<uint64_t>(tileW) * samplesPerUnit * bytesPerSample;
        tileRowBytes64 = TIFFTileRowSize64(tif.get());
        tileBytes64 = TIFFTileSize64(tif.get());
        if (minTileRow64 == 0ull || tileRowBytes64 < minTileRow64 || tileBytes64 == 0ull ||
            tileBytes64 > kMaxTiffBlockBytes ||
            static_cast<uint64_t>(tileH) > kMaxTiffBlockBytes / tileRowBytes64 ||
            tileRowBytes64 * tileH > tileBytes64) {
            return false;
        }
    } else {
        const uint64_t minRow64 = static_cast<uint64_t>(width) * samplesPerUnit * bytesPerSample;
        scanlineBytes64 = TIFFScanlineSize64(tif.get());
        if (minRow64 == 0ull || scanlineBytes64 < minRow64 ||
            scanlineBytes64 > kMaxTiffBlockBytes) {
            return false;
        }
    }

    *out = HostTexture{};
    out->width = width;
    out->height = height;
    out->isHDR = isHdr;
    out->isSRGB = is8Bit ? isSRGB : false;
    const size_t pixelCount = static_cast<size_t>(pixelCount64);
    if (is8Bit) {
        out->rgba8.assign(pixelCount * 4u, 0u);
    } else {
        out->rgbaLinear.assign(pixelCount * 4u, 0.0f);
    }

    const uint16_t planeCount = isPlanar ? spp : 1u;
    if (isTiled) {
        std::vector<uint8_t> tileBuf(static_cast<size_t>(tileBytes64), 0u);
        const size_t tileRowBytes = static_cast<size_t>(tileRowBytes64);
        for (uint16_t plane = 0u; plane < planeCount; ++plane) {
            for (uint32_t y0 = 0u; y0 < height; y0 += tileH) {
                const uint32_t copyH = std::min(tileH, height - y0);
                for (uint32_t x0 = 0u; x0 < width; x0 += tileW) {
                    if (TIFFReadTile(tif.get(), tileBuf.data(), x0, y0, 0u, plane) < 0) {
                        *out = HostTexture{};
                        return false;
                    }
                    const uint32_t copyW = std::min(tileW, width - x0);
                    for (uint32_t ly = 0u; ly < copyH; ++ly) {
                        const uint8_t* rowPtr =
                            tileBuf.data() + static_cast<size_t>(ly) * tileRowBytes;
                        const size_t dstOff = (static_cast<size_t>(y0 + ly) * width + x0) * 4u;
                        ConvertTiffRow(rowPtr, copyW, spp, bpsBits, sampleFmt, photometric, isSRGB,
                                       isPlanar, plane,
                                       is8Bit ? (out->rgba8.data() + dstOff) : nullptr,
                                       is8Bit ? nullptr : (out->rgbaLinear.data() + dstOff));
                    }
                }
            }
        }
        return true;
    }

    std::vector<uint8_t> rowBuf(static_cast<size_t>(scanlineBytes64), 0u);
    for (uint16_t plane = 0u; plane < planeCount; ++plane) {
        for (uint32_t y = 0u; y < height; ++y) {
            if (TIFFReadScanline(tif.get(), rowBuf.data(), y, plane) < 0) {
                *out = HostTexture{};
                return false;
            }
            const size_t dstOff = static_cast<size_t>(y) * width * 4u;
            ConvertTiffRow(rowBuf.data(), width, spp, bpsBits, sampleFmt, photometric, isSRGB,
                           isPlanar, plane, is8Bit ? (out->rgba8.data() + dstOff) : nullptr,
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
