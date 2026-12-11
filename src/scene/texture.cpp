#include "scene/texture.hpp"
#include "core/io_utils.hpp"

#include "core/cuda_check.cuh"
#include "scene/dds_loader.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#define TINYEXR_USE_MINIZ 1
#define TINYEXR_IMPLEMENTATION
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4702)
#endif
#include <tinyexr.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace pbrt {

namespace {

uint8_t FloatToByte(float v) {
    return static_cast<uint8_t>(std::clamp(std::lround(Clamp(v, 0.0f, 1.0f) * 255.0f), 0l, 255l));
}

Vec4f DecodeRgba8ToLinear(const uint8_t* px, bool isSRGB) {
    float r = static_cast<float>(px[0]) / 255.0f;
    float g = static_cast<float>(px[1]) / 255.0f;
    float b = static_cast<float>(px[2]) / 255.0f;
    float a = static_cast<float>(px[3]) / 255.0f;
    if (isSRGB) {
        r = SRGBToLinear(r);
        g = SRGBToLinear(g);
        b = SRGBToLinear(b);
    }
    return {r, g, b, a};
}

void ComputeBoxSpan(uint32_t dstCoord, uint32_t srcDim, uint32_t dstDim, uint32_t* outBegin,
                    uint32_t* outEnd) {
    uint32_t begin = static_cast<uint32_t>((static_cast<uint64_t>(dstCoord) * srcDim) / dstDim);
    uint32_t end = static_cast<uint32_t>(
        (static_cast<uint64_t>(dstCoord + 1u) * srcDim + dstDim - 1u) / dstDim);
    *outBegin = begin;
    *outEnd = std::min(srcDim, std::max(begin + 1u, end));
}

void StoreRGBA8(const uint8_t* pixels, int w, int h, bool isSRGB, HostTexture* out) {
    *out = HostTexture{};
    out->width = static_cast<uint32_t>(w);
    out->height = static_cast<uint32_t>(h);
    out->isSRGB = isSRGB;
    out->isHDR = false;
    size_t byteCount = static_cast<size_t>(w) * h * 4;
    out->rgba8.assign(pixels, pixels + byteCount);
}

std::vector<uint8_t> DownsampleRgba8(const uint8_t* src, uint32_t srcW, uint32_t srcH,
                                     uint32_t dstW, uint32_t dstH, bool isSRGB) {
    std::vector<uint8_t> dst(static_cast<size_t>(dstW) * dstH * 4);
    for (uint32_t dy = 0; dy < dstH; ++dy) {
        uint32_t y0 = 0u;
        uint32_t y1 = 0u;
        ComputeBoxSpan(dy, srcH, dstH, &y0, &y1);

        for (uint32_t dx = 0; dx < dstW; ++dx) {
            uint32_t x0 = 0u;
            uint32_t x1 = 0u;
            ComputeBoxSpan(dx, srcW, dstW, &x0, &x1);

            float sumR = 0.0f;
            float sumG = 0.0f;
            float sumB = 0.0f;
            float sumA = 0.0f;
            uint32_t count = 0;

            for (uint32_t sy = y0; sy < y1; ++sy) {
                for (uint32_t sx = x0; sx < x1; ++sx) {
                    size_t sIdx = (static_cast<size_t>(sy) * srcW + sx) * 4;
                    Vec4f c = DecodeRgba8ToLinear(src + sIdx, isSRGB);
                    sumR += c.x;
                    sumG += c.y;
                    sumB += c.z;
                    sumA += c.w;
                    ++count;
                }
            }

            float inv = 1.0f / static_cast<float>(std::max(1u, count));
            float rOut = sumR * inv;
            float gOut = sumG * inv;
            float bOut = sumB * inv;
            float aOut = sumA * inv;
            if (isSRGB) {
                rOut = LinearToSRGB(rOut);
                gOut = LinearToSRGB(gOut);
                bOut = LinearToSRGB(bOut);
            }

            size_t dIdx = (static_cast<size_t>(dy) * dstW + dx) * 4;
            dst[dIdx + 0] = FloatToByte(rOut);
            dst[dIdx + 1] = FloatToByte(gOut);
            dst[dIdx + 2] = FloatToByte(bOut);
            dst[dIdx + 3] = FloatToByte(aOut);
        }
    }
    return dst;
}

std::vector<float> DownsampleRgbaLinear(const float* src, uint32_t srcW, uint32_t srcH,
                                        uint32_t dstW, uint32_t dstH) {
    std::vector<float> dst(static_cast<size_t>(dstW) * dstH * 4);
    for (uint32_t dy = 0; dy < dstH; ++dy) {
        uint32_t y0 = 0u;
        uint32_t y1 = 0u;
        ComputeBoxSpan(dy, srcH, dstH, &y0, &y1);

        for (uint32_t dx = 0; dx < dstW; ++dx) {
            uint32_t x0 = 0u;
            uint32_t x1 = 0u;
            ComputeBoxSpan(dx, srcW, dstW, &x0, &x1);

            float sumR = 0.0f;
            float sumG = 0.0f;
            float sumB = 0.0f;
            float sumA = 0.0f;
            uint32_t count = 0;

            for (uint32_t sy = y0; sy < y1; ++sy) {
                for (uint32_t sx = x0; sx < x1; ++sx) {
                    size_t sIdx = (static_cast<size_t>(sy) * srcW + sx) * 4;
                    sumR += src[sIdx + 0];
                    sumG += src[sIdx + 1];
                    sumB += src[sIdx + 2];
                    sumA += src[sIdx + 3];
                    ++count;
                }
            }

            float inv = 1.0f / static_cast<float>(std::max(1u, count));
            size_t dIdx = (static_cast<size_t>(dy) * dstW + dx) * 4;
            dst[dIdx + 0] = sumR * inv;
            dst[dIdx + 1] = sumG * inv;
            dst[dIdx + 2] = sumB * inv;
            dst[dIdx + 3] = sumA * inv;
        }
    }
    return dst;
}

struct BcUploadInfo {
    cudaChannelFormatDesc desc{};
    uint32_t blockBytes = 0;
    bool isSRGB = false;
    bool isBC6H = false;
};

BcUploadInfo GetBcUploadInfo(CompressedTexFormat fmt) {
    BcUploadInfo info{};
    switch (fmt) {
    case CompressedTexFormat::kBC1:
        info.desc =
            cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsignedBlockCompressed1);
        info.blockBytes = 8;
        break;
    case CompressedTexFormat::kBC1SRGB:
        info.desc =
            cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsignedBlockCompressed1SRGB);
        info.blockBytes = 8;
        info.isSRGB = true;
        break;
    case CompressedTexFormat::kBC2:
        info.desc =
            cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsignedBlockCompressed2);
        info.blockBytes = 16;
        break;
    case CompressedTexFormat::kBC2SRGB:
        info.desc =
            cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsignedBlockCompressed2SRGB);
        info.blockBytes = 16;
        info.isSRGB = true;
        break;
    case CompressedTexFormat::kBC3:
        info.desc =
            cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsignedBlockCompressed3);
        info.blockBytes = 16;
        break;
    case CompressedTexFormat::kBC3SRGB:
        info.desc =
            cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsignedBlockCompressed3SRGB);
        info.blockBytes = 16;
        info.isSRGB = true;
        break;
    case CompressedTexFormat::kBC4:
        info.desc =
            cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKindUnsignedBlockCompressed4);
        info.blockBytes = 8;
        break;
    case CompressedTexFormat::kBC5:
        info.desc =
            cudaCreateChannelDesc(8, 8, 0, 0, cudaChannelFormatKindUnsignedBlockCompressed5);
        info.blockBytes = 16;
        break;
    case CompressedTexFormat::kBC6H_UF16:
        info.desc =
            cudaCreateChannelDesc(16, 16, 16, 0, cudaChannelFormatKindUnsignedBlockCompressed6H);
        info.blockBytes = 16;
        info.isBC6H = true;
        break;
    case CompressedTexFormat::kBC7:
        info.desc =
            cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsignedBlockCompressed7);
        info.blockBytes = 16;
        break;
    case CompressedTexFormat::kBC7SRGB:
        info.desc =
            cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsignedBlockCompressed7SRGB);
        info.blockBytes = 16;
        info.isSRGB = true;
        break;
    default:
        break;
    }
    return info;
}

void SanitizeFloatRgba(std::vector<float>& rgba, bool clampNegative) {
    for (float& v : rgba) {
        if (!std::isfinite(v) || (clampNegative && v < 0.0f)) {
            v = 0.0f;
        }
    }
}

bool DecodeExrRgba(const std::string& path, bool clampNegative, uint32_t* outW, uint32_t* outH,
                   std::vector<float>* outRgba) {
    float* rgba = nullptr;
    int w = 0;
    int h = 0;
    const char* err = nullptr;
    int ret = LoadEXR(&rgba, &w, &h, path.c_str(), &err);
    if (ret != TINYEXR_SUCCESS || rgba == nullptr || w <= 0 || h <= 0) {
        std::fprintf(stderr, "[Image] Failed to load EXR %s: %s\n", path.c_str(),
                     err != nullptr ? err : "unknown");
        if (err != nullptr) FreeEXRErrorMessage(err);
        return false;
    }
    const size_t count = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
    outRgba->assign(rgba, rgba + count);
    std::free(rgba);
    SanitizeFloatRgba(*outRgba, clampNegative);
    *outW = static_cast<uint32_t>(w);
    *outH = static_cast<uint32_t>(h);
    return true;
}

bool DecodePfmRgba(const std::string& path, bool clampNegative, uint32_t* outW, uint32_t* outH,
                   std::vector<float>* outRgba) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "[Image] Failed to open PFM %s\n", path.c_str());
        return false;
    }
    std::string magic;
    int w = 0;
    int h = 0;
    float scale = 0.0f;
    if (!(ifs >> magic >> w >> h >> scale) || (magic != "PF" && magic != "Pf") || w <= 0 ||
        h <= 0 || !std::isfinite(scale) || scale == 0.0f) {
        std::fprintf(stderr, "[Image] Invalid PFM header in %s\n", path.c_str());
        return false;
    }
    char ws = 0;
    ifs.get(ws);
    const int ch = (magic == "PF") ? 3 : 1;
    const size_t rawCount =
        static_cast<size_t>(w) * static_cast<size_t>(h) * static_cast<size_t>(ch);
    std::vector<uint32_t> rawWords(rawCount);
    ifs.read(reinterpret_cast<char*>(rawWords.data()),
             static_cast<std::streamsize>(rawCount * sizeof(uint32_t)));
    if (!ifs) {
        std::fprintf(stderr, "[Image] Truncated PFM pixel data in %s\n", path.c_str());
        return false;
    }
    const bool bigEndian = (scale > 0.0f);
    const float absScale = std::fabs(scale);
    std::vector<float> rgba(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
    auto readPfmFloat = [&](uint32_t word) -> float {
        if (bigEndian) {
            word = ((word & 0xFF000000u) >> 24u) | ((word & 0x00FF0000u) >> 8u) |
                   ((word & 0x0000FF00u) << 8u) | ((word & 0x000000FFu) << 24u);
        }
        float v = 0.0f;
        std::memcpy(&v, &word, sizeof(float));
        v *= absScale;
        if (!std::isfinite(v) || (clampNegative && v < 0.0f)) {
            return 0.0f;
        }
        return v;
    };
    for (int y = 0; y < h; ++y) {
        // PFM stores scanlines bottom-to-top; convert to top-to-bottom
        const int dstY = h - 1 - y;
        for (int x = 0; x < w; ++x) {
            const size_t srcBase =
                (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) *
                static_cast<size_t>(ch);
            const size_t dstBase =
                (static_cast<size_t>(dstY) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            const float r = readPfmFloat(rawWords[srcBase]);
            const float g = (ch == 3) ? readPfmFloat(rawWords[srcBase + 1u]) : r;
            const float b = (ch == 3) ? readPfmFloat(rawWords[srcBase + 2u]) : r;
            rgba[dstBase + 0u] = r;
            rgba[dstBase + 1u] = g;
            rgba[dstBase + 2u] = b;
            rgba[dstBase + 3u] = 1.0f;
        }
    }
    *outW = static_cast<uint32_t>(w);
    *outH = static_cast<uint32_t>(h);
    *outRgba = std::move(rgba);
    return true;
}

bool DecodeStbiFloatRgba(const std::string& path, bool clampNegative, uint32_t* outW,
                         uint32_t* outH, std::vector<float>* outRgba) {
    int w = 0;
    int h = 0;
    int comp = 0;
    stbi_set_flip_vertically_on_load(0);
    float* data = stbi_loadf(path.c_str(), &w, &h, &comp, 4);
    if (data == nullptr || w <= 0 || h <= 0) {
        std::fprintf(stderr, "[Image] Failed to load HDR %s: %s\n", path.c_str(),
                     stbi_failure_reason() != nullptr ? stbi_failure_reason() : "unknown");
        if (data != nullptr) stbi_image_free(data);
        return false;
    }
    const size_t count = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
    outRgba->assign(data, data + count);
    stbi_image_free(data);
    SanitizeFloatRgba(*outRgba, clampNegative);
    *outW = static_cast<uint32_t>(w);
    *outH = static_cast<uint32_t>(h);
    return true;
}

TextureWrap ResolveWrapV(TextureWrap wrapU, TextureWrap wrapV) {
    return (wrapV == TextureWrap::kSameAsU) ? wrapU : wrapV;
}

std::string CanonicalizeTexturePath(const std::string& path) {
    std::error_code ec;
    std::filesystem::path p(path);
    std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
    std::string norm = ec ? p.lexically_normal().generic_string() : canon.generic_string();
#ifdef _WIN32
    norm = ToLowerAscii(norm);
#endif
    return "file:" + norm;
}

std::string HashTextureMemoryKey(const uint8_t* bytes, size_t byteLen) {
    uint64_t h1 = 14695981039346656037ull;
    uint64_t h2 = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(byteLen);
    for (size_t i = 0; i < byteLen; ++i) {
        const uint64_t b = bytes[i];
        h1 ^= b;
        h1 *= 1099511628211ull;
        h2 = (h2 ^ (b + 0x9E3779B97F4A7C15ull + (h2 << 6u) + (h2 >> 2u))) * 0xBF58476D1CE4E5B9ull;
    }
    h2 ^= h2 >> 30u;
    h2 *= 0xBF58476D1CE4E5B9ull;
    h2 ^= h2 >> 27u;
    char buf[64]{};
    std::snprintf(buf, sizeof(buf), "mem:%zu:%016llx:%016llx", byteLen,
                  static_cast<unsigned long long>(h1), static_cast<unsigned long long>(h2));
    return std::string(buf);
}

} // namespace

Vec4f HostTexture::FetchLinearTexel(uint32_t x, uint32_t y) const {
    if (width == 0 || height == 0) {
        return {1.0f, 1.0f, 1.0f, 1.0f};
    }
    x = std::min(x, width - 1u);
    y = std::min(y, height - 1u);
    if (HasRgbaLinear()) {
        size_t idx = (static_cast<size_t>(y) * width + x) * 4;
        return {rgbaLinear[idx + 0], rgbaLinear[idx + 1], rgbaLinear[idx + 2], rgbaLinear[idx + 3]};
    }
    if (HasRLinear()) {
        float r = rLinear[static_cast<size_t>(y) * width + x];
        return {r, r, r, 1.0f};
    }
    if (HasRgba8()) {
        size_t idx = (static_cast<size_t>(y) * width + x) * 4;
        return DecodeRgba8ToLinear(rgba8.data() + idx, isSRGB);
    }
    if (HasCompressed()) {
        const CompressedMipSlice& mip0 = bcMips[0];
        uint32_t dxgi = CompressedTexFormatToDxgi(bcFormat);
        Vec4f decoded{1.0f, 1.0f, 1.0f, 1.0f};
        if (dxgi != 0u && mip0.byteOffset + mip0.byteSize <= bcData.size() &&
            DecodeBCnTexel(dxgi, bcData.data() + mip0.byteOffset, mip0.width, mip0.height, x, y,
                           &decoded)) {
            return decoded;
        }
    }
    return {1.0f, 1.0f, 1.0f, 1.0f};
}

Vec4f HostTexture::SampleBilinear(Vec2f uv, const Vec4f& fallback) const {
    if (!Valid()) return fallback;
    const TextureWrap wrapU = wrap;
    const TextureWrap wrapEffV = (wrapV == TextureWrap::kSameAsU) ? wrap : wrapV;
    const int w = static_cast<int>(width);
    const int h = static_cast<int>(height);

    auto mapCoord = [](float c, TextureWrap mode, bool* outBorder) -> float {
        if (mode == TextureWrap::kRepeat) {
            float frac = c - std::floor(c);
            return (frac < 0.0f) ? (frac + 1.0f) : frac;
        }
        if (mode == TextureWrap::kClamp) {
            return std::clamp(c, 0.0f, 1.0f);
        }
        if (c < 0.0f || c >= 1.0f) {
            *outBorder = true;
            return 0.0f;
        }
        return c;
    };

    bool border = false;
    float u = mapCoord(uv.x, wrapU, &border);
    float v = mapCoord(uv.y, wrapEffV, &border);
    if (border) return {0.0f, 0.0f, 0.0f, 0.0f};

    float fx = u * static_cast<float>(w) - 0.5f;
    float fy = v * static_cast<float>(h) - 0.5f;
    int x0 = static_cast<int>(std::floor(fx));
    int y0 = static_cast<int>(std::floor(fy));
    float tx = fx - static_cast<float>(x0);
    float ty = fy - static_cast<float>(y0);

    auto fetchTap = [&](int ix, int iy) -> Vec4f {
        if (wrapU == TextureWrap::kBlack) {
            if (ix < 0 || ix >= w) return {0.0f, 0.0f, 0.0f, 0.0f};
        } else if (wrapU == TextureWrap::kClamp) {
            ix = std::clamp(ix, 0, w - 1);
        } else {
            ix = ((ix % w) + w) % w;
        }
        if (wrapEffV == TextureWrap::kBlack) {
            if (iy < 0 || iy >= h) return {0.0f, 0.0f, 0.0f, 0.0f};
        } else if (wrapEffV == TextureWrap::kClamp) {
            iy = std::clamp(iy, 0, h - 1);
        } else {
            iy = ((iy % h) + h) % h;
        }
        return FetchLinearTexel(static_cast<uint32_t>(ix), static_cast<uint32_t>(iy));
    };

    Vec4f c00 = fetchTap(x0, y0);
    Vec4f c10 = fetchTap(x0 + 1, y0);
    Vec4f c01 = fetchTap(x0, y0 + 1);
    Vec4f c11 = fetchTap(x0 + 1, y0 + 1);

    auto lerp4 = [](float t, const Vec4f& a, const Vec4f& b) -> Vec4f {
        return {Lerp(t, a.x, b.x), Lerp(t, a.y, b.y), Lerp(t, a.z, b.z), Lerp(t, a.w, b.w)};
    };
    return lerp4(ty, lerp4(tx, c00, c10), lerp4(tx, c01, c11));
}

void HostTexture::EnsureRgbaLinear() {
    if (HasRgbaLinear()) return;
    if (HasRLinear()) {
        size_t count = static_cast<size_t>(width) * height;
        rgbaLinear.resize(count * 4);
        for (size_t i = 0; i < count; ++i) {
            float r = rLinear[i];
            rgbaLinear[i * 4 + 0] = r;
            rgbaLinear[i * 4 + 1] = r;
            rgbaLinear[i * 4 + 2] = r;
            rgbaLinear[i * 4 + 3] = 1.0f;
        }
        rLinear.clear();
        rLinear.shrink_to_fit();
        return;
    }
    if (HasCompressed() && !HasRgba8()) {
        size_t count = static_cast<size_t>(width) * height;
        rgbaLinear.resize(count * 4);
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                Vec4f c = FetchLinearTexel(x, y);
                size_t idx = (static_cast<size_t>(y) * width + x) * 4;
                rgbaLinear[idx + 0] = c.x;
                rgbaLinear[idx + 1] = c.y;
                rgbaLinear[idx + 2] = c.z;
                rgbaLinear[idx + 3] = c.w;
            }
        }
        bcData.clear();
        bcData.shrink_to_fit();
        bcMips.clear();
        bcMips.shrink_to_fit();
        bcFormat = CompressedTexFormat::kNone;
        return;
    }
    if (!HasRgba8()) return;
    size_t count = static_cast<size_t>(width) * height;
    rgbaLinear.resize(count * 4);
    for (size_t i = 0; i < count; ++i) {
        Vec4f c = DecodeRgba8ToLinear(rgba8.data() + i * 4, isSRGB);
        rgbaLinear[i * 4 + 0] = c.x;
        rgbaLinear[i * 4 + 1] = c.y;
        rgbaLinear[i * 4 + 2] = c.z;
        rgbaLinear[i * 4 + 3] = c.w;
    }
    rgba8.clear();
    rgba8.shrink_to_fit();
}

bool LoadFloatImageFromFile(const std::string& path, uint32_t* outWidth, uint32_t* outHeight,
                            std::vector<float>* outRgba, bool clampNegative) {
    if (outWidth == nullptr || outHeight == nullptr || outRgba == nullptr || path.empty()) {
        return false;
    }
    const std::string ext = LowerExtension(path);
    if (ext == ".exr") {
        return DecodeExrRgba(path, clampNegative, outWidth, outHeight, outRgba);
    }
    if (ext == ".pfm") {
        return DecodePfmRgba(path, clampNegative, outWidth, outHeight, outRgba);
    }
    return DecodeStbiFloatRgba(path, clampNegative, outWidth, outHeight, outRgba);
}

bool LoadTextureFromFile(const std::string& path, bool isSRGB, HostTexture* out) {
    if (out == nullptr || path.empty()) return false;
    const std::string ext = LowerExtension(path);
    if (ext == ".dds") {
        if (LoadDdsFromFile(path, isSRGB, out)) {
            return true;
        }
        std::fprintf(stderr, "[Texture] Failed to load DDS %s\n", path.c_str());
        return false;
    }
    auto storeHdr = [&](uint32_t w, uint32_t h, std::vector<float>&& rgba) {
        *out = HostTexture{};
        out->width = w;
        out->height = h;
        out->isSRGB = false;
        out->isHDR = true;
        out->rgbaLinear = std::move(rgba);
    };
    if (ext == ".exr" || ext == ".pfm") {
        uint32_t w = 0u;
        uint32_t h = 0u;
        std::vector<float> rgba;
        if (!LoadFloatImageFromFile(path, &w, &h, &rgba, false)) {
            return false;
        }
        storeHdr(w, h, std::move(rgba));
        return true;
    }
    int w = 0;
    int h = 0;
    int comp = 0;
    stbi_set_flip_vertically_on_load(0);
    if (stbi_is_hdr(path.c_str()) != 0) {
        uint32_t fw = 0u;
        uint32_t fh = 0u;
        std::vector<float> rgba;
        if (DecodeStbiFloatRgba(path, false, &fw, &fh, &rgba)) {
            storeHdr(fw, fh, std::move(rgba));
            return true;
        }
        return false;
    }
    uint8_t* data = stbi_load(path.c_str(), &w, &h, &comp, 4);
    if (data == nullptr || w <= 0 || h <= 0) {
        std::fprintf(stderr, "[Texture] Failed to load %s: %s\n", path.c_str(),
                     stbi_failure_reason() != nullptr ? stbi_failure_reason() : "unknown");
        if (data != nullptr) stbi_image_free(data);
        return false;
    }
    StoreRGBA8(data, w, h, isSRGB, out);
    stbi_image_free(data);
    return true;
}

bool LoadTextureFromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB, HostTexture* out) {
    if (out == nullptr || bytes == nullptr || byteLen == 0) return false;
    if (IsDdsMemory(bytes, byteLen)) {
        return LoadDdsFromMemory(bytes, byteLen, isSRGB, out);
    }
    int w = 0;
    int h = 0;
    int comp = 0;
    stbi_set_flip_vertically_on_load(0);
    uint8_t* data = stbi_load_from_memory(bytes, static_cast<int>(byteLen), &w, &h, &comp, 4);
    if (data == nullptr || w <= 0 || h <= 0) {
        if (data != nullptr) stbi_image_free(data);
        return false;
    }
    StoreRGBA8(data, w, h, isSRGB, out);
    stbi_image_free(data);
    return true;
}

size_t SceneTextureKeyHash::operator()(const SceneTextureKey& k) const {
    const size_t h1 = std::hash<std::string>{}(k.canonicalId);
    const size_t h2 = static_cast<size_t>(k.isSRGB ? 1u : 0u) |
                      (static_cast<size_t>(k.wrapU) << 1u) | (static_cast<size_t>(k.wrapV) << 4u);
    return h1 ^ (h2 * 0x9E3779B97F4A7C15ull + (h1 << 6u) + (h1 >> 2u));
}

int32_t SceneTextureCache::LoadFromFile(const std::string& path, bool isSRGB,
                                        std::vector<HostTexture>* outTextures, TextureWrap wrapU,
                                        TextureWrap wrapV) {
    if (path.empty() || outTextures == nullptr) return -1;
    const TextureWrap effWrapV = ResolveWrapV(wrapU, wrapV);
    SceneTextureKey key{CanonicalizeTexturePath(path), isSRGB, wrapU, effWrapV};
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;

    HostTexture tex;
    if (!LoadTextureFromFile(path, isSRGB, &tex)) {
        cache_.emplace(std::move(key), -1);
        return -1;
    }
    tex.wrap = wrapU;
    tex.wrapV = effWrapV;
    const int32_t id = static_cast<int32_t>(outTextures->size());
    outTextures->push_back(std::move(tex));
    cache_.emplace(std::move(key), id);
    return id;
}

int32_t SceneTextureCache::LoadFromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB,
                                          std::vector<HostTexture>* outTextures, TextureWrap wrapU,
                                          TextureWrap wrapV) {
    if (bytes == nullptr || byteLen == 0u || outTextures == nullptr) return -1;
    const TextureWrap effWrapV = ResolveWrapV(wrapU, wrapV);
    SceneTextureKey key{HashTextureMemoryKey(bytes, byteLen), isSRGB, wrapU, effWrapV};
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;

    HostTexture tex;
    if (!LoadTextureFromMemory(bytes, byteLen, isSRGB, &tex)) {
        cache_.emplace(std::move(key), -1);
        return -1;
    }
    tex.wrap = wrapU;
    tex.wrapV = effWrapV;
    const int32_t id = static_cast<int32_t>(outTextures->size());
    outTextures->push_back(std::move(tex));
    cache_.emplace(std::move(key), id);
    return id;
}

HostTexture MakeCheckerTexture(uint32_t width, uint32_t height, const Vec3f& colorA,
                               const Vec3f& colorB, float repeatU, float repeatV) {
    HostTexture tex;
    tex.width = std::max(2u, width);
    tex.height = std::max(2u, height);
    tex.rgbaLinear.resize(static_cast<size_t>(tex.width) * tex.height * 4);
    for (uint32_t y = 0; y < tex.height; ++y) {
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(tex.height);
        int cy = static_cast<int>(floorf(v * repeatV * 2.0f));
        for (uint32_t x = 0; x < tex.width; ++x) {
            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(tex.width);
            int cx = static_cast<int>(floorf(u * repeatU * 2.0f));
            const Vec3f& c = ((cx + cy) & 1) ? colorB : colorA;
            size_t idx = (static_cast<size_t>(y) * tex.width + x) * 4;
            tex.rgbaLinear[idx + 0] = c.x;
            tex.rgbaLinear[idx + 1] = c.y;
            tex.rgbaLinear[idx + 2] = c.z;
            tex.rgbaLinear[idx + 3] = 1.0f;
        }
    }
    return tex;
}

GpuTextureSet::~GpuTextureSet() {
    Clear();
}

void GpuTextureSet::Clear() {
    for (cudaTextureObject_t t : texObjects_) {
        if (t != 0) {
            CUDA_CHECK(cudaDestroyTextureObject(t));
        }
    }
    for (cudaArray_t arr : arrays_) {
        if (arr != nullptr) {
            CUDA_CHECK(cudaFreeArray(arr));
        }
    }
    for (cudaMipmappedArray_t marr : mipArrays_) {
        if (marr != nullptr) {
            CUDA_CHECK(cudaFreeMipmappedArray(marr));
        }
    }
    texObjects_.clear();
    arrays_.clear();
    mipArrays_.clear();
    dTextures_.Free();
    dTextureDims_.Free();
    totalVramBytes_ = 0;
}

void GpuTextureSet::BuildAndUpload(const std::vector<HostTexture>& textures,
                                   uint32_t maxTextureDim) {
    Clear();
    if (textures.empty()) return;

    arrays_.reserve(textures.size());
    mipArrays_.reserve(textures.size());
    texObjects_.reserve(textures.size());
    std::vector<float> texDims;
    texDims.reserve(textures.size());

    const cudaChannelFormatDesc u8Desc = cudaCreateChannelDesc<uchar4>();
    const cudaChannelFormatDesc f32Desc = cudaCreateChannelDesc<float4>();
    const cudaChannelFormatDesc r32Desc = cudaCreateChannelDesc<float>();

    auto toCudaWrap = [](TextureWrap w) -> cudaTextureAddressMode {
        if (w == TextureWrap::kClamp) return cudaAddressModeClamp;
        if (w == TextureWrap::kBlack) return cudaAddressModeBorder;
        return cudaAddressModeWrap;
    };

    auto countMipLevels = [](uint32_t w, uint32_t h) -> uint32_t {
        uint32_t lv = 1u;
        while (w > 1u || h > 1u) {
            w = std::max(1u, w >> 1u);
            h = std::max(1u, h >> 1u);
            ++lv;
        }
        return lv;
    };

    for (const HostTexture& tex : textures) {
        uint32_t srcW = std::max(1u, tex.width);
        uint32_t srcH = std::max(1u, tex.height);
        uint32_t dstW = srcW;
        uint32_t dstH = srcH;
        if (maxTextureDim > 0 && std::max(srcW, srcH) > maxTextureDim) {
            float scale =
                static_cast<float>(maxTextureDim) / static_cast<float>(std::max(srcW, srcH));
            dstW = std::clamp(static_cast<uint32_t>(std::lround(static_cast<float>(srcW) * scale)),
                              1u, maxTextureDim);
            dstH = std::clamp(static_cast<uint32_t>(std::lround(static_cast<float>(srcH) * scale)),
                              1u, maxTextureDim);
        }

        TextureWrap wrapV = (tex.wrapV == TextureWrap::kSameAsU) ? tex.wrap : tex.wrapV;
        cudaTextureDesc texDesc{};
        texDesc.addressMode[0] = toCudaWrap(tex.wrap);
        texDesc.addressMode[1] = toCudaWrap(wrapV);
        texDesc.filterMode = cudaFilterModeLinear;
        texDesc.normalizedCoords = 1;

        cudaArray_t cuArray = nullptr;
        cudaMipmappedArray_t mipArray = nullptr;
        uint32_t baseDimMax = std::max(dstW, dstH);

        auto uploadMipChain = [&](auto lvlBuf, const cudaChannelFormatDesc& chanDesc,
                                  size_t texelBytes, auto&& downsampleLevel) {
            uint32_t levels = countMipLevels(dstW, dstH);
            if (levels > 1u) {
                CUDA_CHECK(cudaMallocMipmappedArray(&mipArray, &chanDesc,
                                                    make_cudaExtent(dstW, dstH, 0), levels));
                uint32_t cw = dstW;
                uint32_t ch = dstH;
                for (uint32_t m = 0u; m < levels; ++m) {
                    cudaArray_t lvlArr = nullptr;
                    CUDA_CHECK(cudaGetMipmappedArrayLevel(&lvlArr, mipArray, m));
                    const size_t rowBytes = static_cast<size_t>(cw) * texelBytes;
                    CUDA_CHECK(cudaMemcpy2DToArray(lvlArr, 0, 0, lvlBuf.data(), rowBytes, rowBytes,
                                                   ch, cudaMemcpyHostToDevice));
                    totalVramBytes_ += rowBytes * static_cast<size_t>(ch);
                    if (m + 1u < levels) {
                        uint32_t nw = std::max(1u, cw >> 1u);
                        uint32_t nh = std::max(1u, ch >> 1u);
                        lvlBuf = downsampleLevel(lvlBuf.data(), cw, ch, nw, nh);
                        cw = nw;
                        ch = nh;
                    }
                }
                texDesc.mipmapFilterMode = cudaFilterModeLinear;
                texDesc.minMipmapLevelClamp = 0.0f;
                texDesc.maxMipmapLevelClamp = static_cast<float>(levels - 1u);
                texDesc.maxAnisotropy = 8u;
            } else {
                CUDA_CHECK(cudaMallocArray(&cuArray, &chanDesc, dstW, dstH));
                const size_t rowBytes = static_cast<size_t>(dstW) * texelBytes;
                CUDA_CHECK(cudaMemcpy2DToArray(cuArray, 0, 0, lvlBuf.data(), rowBytes, rowBytes,
                                               dstH, cudaMemcpyHostToDevice));
                totalVramBytes_ += rowBytes * static_cast<size_t>(dstH);
            }
        };

        if (tex.HasCompressed()) {
            BcUploadInfo bcInfo = GetBcUploadInfo(tex.bcFormat);
            size_t mipIdx = 0;
            if (maxTextureDim > 0) {
                while (mipIdx + 1 < tex.bcMips.size() &&
                       std::max(tex.bcMips[mipIdx].width, tex.bcMips[mipIdx].height) >
                           maxTextureDim &&
                       tex.bcMips[mipIdx + 1].width >= 4u && tex.bcMips[mipIdx + 1].height >= 4u) {
                    ++mipIdx;
                }
            }
            const CompressedMipSlice& mip0 = tex.bcMips[mipIdx];
            baseDimMax = std::max(mip0.width, mip0.height);
            uint32_t availMips = static_cast<uint32_t>(tex.bcMips.size() - mipIdx);
            bool canMipBC = (availMips > 1u && (mip0.width & 3u) == 0u && (mip0.height & 3u) == 0u);
            if (canMipBC) {
                uint32_t chkW = mip0.width;
                uint32_t chkH = mip0.height;
                for (uint32_t m = 1u; m < availMips; ++m) {
                    chkW = std::max(1u, chkW >> 1u);
                    chkH = std::max(1u, chkH >> 1u);
                    const CompressedMipSlice& ms = tex.bcMips[mipIdx + m];
                    if (ms.width != chkW || ms.height != chkH || ms.width < 4u || ms.height < 4u) {
                        availMips = m;
                        break;
                    }
                }
                canMipBC = (availMips > 1u);
            }

            if (canMipBC) {
                CUDA_CHECK(cudaMallocMipmappedArray(&mipArray, &bcInfo.desc,
                                                    make_cudaExtent(mip0.width, mip0.height, 0),
                                                    availMips));
                for (uint32_t m = 0u; m < availMips; ++m) {
                    const CompressedMipSlice& ms = tex.bcMips[mipIdx + m];
                    cudaArray_t lvlArr = nullptr;
                    CUDA_CHECK(cudaGetMipmappedArrayLevel(&lvlArr, mipArray, m));
                    uint32_t bw = std::max(1u, (ms.width + 3u) / 4u);
                    uint32_t bh = std::max(1u, (ms.height + 3u) / 4u);
                    size_t pitch = static_cast<size_t>(bw) * bcInfo.blockBytes;
                    CUDA_CHECK(cudaMemcpy2DToArray(lvlArr, 0, 0, tex.bcData.data() + ms.byteOffset,
                                                   pitch, pitch, bh, cudaMemcpyHostToDevice));
                    totalVramBytes_ += pitch * static_cast<size_t>(bh);
                }
                texDesc.mipmapFilterMode = cudaFilterModeLinear;
                texDesc.minMipmapLevelClamp = 0.0f;
                texDesc.maxMipmapLevelClamp = static_cast<float>(availMips - 1u);
                texDesc.maxAnisotropy = 8u;
            } else {
                uint32_t allocW = std::max(4u, (mip0.width + 3u) & ~3u);
                uint32_t allocH = std::max(4u, (mip0.height + 3u) & ~3u);
                uint32_t bw = std::max(1u, (mip0.width + 3u) / 4u);
                uint32_t bh = std::max(1u, (mip0.height + 3u) / 4u);
                size_t pitch = static_cast<size_t>(bw) * bcInfo.blockBytes;
                CUDA_CHECK(cudaMallocArray(&cuArray, &bcInfo.desc, allocW, allocH));
                CUDA_CHECK(cudaMemcpy2DToArray(cuArray, 0, 0, tex.bcData.data() + mip0.byteOffset,
                                               pitch, pitch, bh, cudaMemcpyHostToDevice));
                totalVramBytes_ += pitch * static_cast<size_t>(bh);
            }
            texDesc.readMode =
                bcInfo.isBC6H ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
            texDesc.sRGB = bcInfo.isSRGB ? 1 : 0;
        } else if (tex.HasRLinear()) {
            baseDimMax = std::max(srcW, srcH);
            CUDA_CHECK(cudaMallocArray(&cuArray, &r32Desc, srcW, srcH));
            const size_t rowBytes = static_cast<size_t>(srcW) * sizeof(float);
            CUDA_CHECK(cudaMemcpy2DToArray(cuArray, 0, 0, tex.rLinear.data(), rowBytes, rowBytes,
                                           srcH, cudaMemcpyHostToDevice));
            texDesc.readMode = cudaReadModeElementType;
            texDesc.sRGB = 0;
            totalVramBytes_ += static_cast<size_t>(srcW) * srcH * sizeof(float);
        } else if (tex.HasRgba8() && !tex.HasRgbaLinear()) {
            std::vector<uint8_t> lvlBuf =
                (dstW == srcW && dstH == srcH)
                    ? tex.rgba8
                    : DownsampleRgba8(tex.rgba8.data(), srcW, srcH, dstW, dstH, tex.isSRGB);
            uploadMipChain(
                std::move(lvlBuf), u8Desc, sizeof(uchar4),
                [&](const uint8_t* src, uint32_t cw, uint32_t ch, uint32_t nw, uint32_t nh) {
                    return DownsampleRgba8(src, cw, ch, nw, nh, tex.isSRGB);
                });
            texDesc.readMode = cudaReadModeNormalizedFloat;
            texDesc.sRGB = tex.isSRGB ? 1 : 0;
        } else if (tex.HasRgbaLinear()) {
            std::vector<float> lvlBuf =
                (dstW == srcW && dstH == srcH)
                    ? tex.rgbaLinear
                    : DownsampleRgbaLinear(tex.rgbaLinear.data(), srcW, srcH, dstW, dstH);
            uploadMipChain(std::move(lvlBuf), f32Desc, sizeof(float4), DownsampleRgbaLinear);
            texDesc.readMode = cudaReadModeElementType;
            texDesc.sRGB = 0;
        } else {
            baseDimMax = 1u;
            CUDA_CHECK(cudaMallocArray(&cuArray, &u8Desc, 1, 1));
            uchar4 white = make_uchar4(255u, 255u, 255u, 255u);
            CUDA_CHECK(cudaMemcpy2DToArray(cuArray, 0, 0, &white, sizeof(uchar4), sizeof(uchar4), 1,
                                           cudaMemcpyHostToDevice));
            texDesc.readMode = cudaReadModeNormalizedFloat;
            texDesc.sRGB = 0;
            totalVramBytes_ += sizeof(uchar4);
        }

        cudaResourceDesc resDesc{};
        if (mipArray != nullptr) {
            resDesc.resType = cudaResourceTypeMipmappedArray;
            resDesc.res.mipmap.mipmap = mipArray;
            mipArrays_.push_back(mipArray);
        } else {
            resDesc.resType = cudaResourceTypeArray;
            resDesc.res.array.array = cuArray;
            arrays_.push_back(cuArray);
        }

        cudaTextureObject_t texObj = 0;
        CUDA_CHECK(cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr));
        texObjects_.push_back(texObj);
        texDims.push_back(static_cast<float>(baseDimMax));
    }

    dTextures_.Upload(texObjects_);
    dTextureDims_.Upload(texDims);
}

} // namespace pbrt
