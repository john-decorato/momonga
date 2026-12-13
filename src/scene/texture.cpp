#include "scene/texture.hpp"
#include "core/io_utils.hpp"

#include "core/cuda_check.cuh"
#include "display/image_io.hpp"
#include "scene/dds_loader.hpp"
#include "scene/image_formats.hpp"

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
#include <limits>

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

void StoreRGBA16(const uint16_t* pixels, int w, int h, bool isSRGB, HostTexture* out) {
    *out = HostTexture{};
    out->width = static_cast<uint32_t>(w);
    out->height = static_cast<uint32_t>(h);
    out->isSRGB = isSRGB;
    out->isHDR = false;
    const size_t pixelCount = static_cast<size_t>(w) * h;
    out->rgbaLinear.resize(pixelCount * 4u);
    constexpr float kInv65535 = 1.0f / 65535.0f;
    for (size_t i = 0u; i < pixelCount; ++i) {
        float r = static_cast<float>(pixels[i * 4u + 0u]) * kInv65535;
        float g = static_cast<float>(pixels[i * 4u + 1u]) * kInv65535;
        float b = static_cast<float>(pixels[i * 4u + 2u]) * kInv65535;
        const float a = static_cast<float>(pixels[i * 4u + 3u]) * kInv65535;
        if (isSRGB) {
            r = SRGBToLinear(r);
            g = SRGBToLinear(g);
            b = SRGBToLinear(b);
        }
        out->rgbaLinear[i * 4u + 0u] = r;
        out->rgbaLinear[i * 4u + 1u] = g;
        out->rgbaLinear[i * 4u + 2u] = b;
        out->rgbaLinear[i * 4u + 3u] = a;
    }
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

template <typename ReadFn, typename WriteFn>
void DownsampleRgbaBox(uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH,
                       TextureMipMode mipMode, ReadFn&& readTexel, WriteFn&& writeTexel) {
    for (uint32_t dy = 0u; dy < dstH; ++dy) {
        uint32_t y0 = 0u;
        uint32_t y1 = 0u;
        ComputeBoxSpan(dy, srcH, dstH, &y0, &y1);

        for (uint32_t dx = 0u; dx < dstW; ++dx) {
            uint32_t x0 = 0u;
            uint32_t x1 = 0u;
            ComputeBoxSpan(dx, srcW, dstW, &x0, &x1);

            if (mipMode == TextureMipMode::kNormalToksvig) {
                Vec3f sumV(0.0f);
                uint32_t count = 0u;
                for (uint32_t sy = y0; sy < y1; ++sy) {
                    for (uint32_t sx = x0; sx < x1; ++sx) {
                        const Vec4f c = readTexel(sx, sy);
                        const Vec3f n(c.x * 2.0f - 1.0f, c.y * 2.0f - 1.0f, c.z * 2.0f - 1.0f);
                        const float l2 = LengthSquared(n);
                        const Vec3f nUnit =
                            (l2 > 1e-10f) ? (n / std::sqrt(l2)) : Vec3f(0.0f, 0.0f, 1.0f);
                        const float l_i = Clamp(c.w, 0.05f, 1.0f);
                        sumV += nUnit * l_i;
                        ++count;
                    }
                }
                const float inv = 1.0f / static_cast<float>(std::max(1u, count));
                const Vec3f vAvg = sumV * inv;
                const float rawL = Length(vAvg);
                const float lOut = Clamp(rawL, 0.05f, 1.0f);
                const Vec3f nUnit = (rawL > 1e-5f) ? (vAvg / rawL) : Vec3f(0.0f, 0.0f, 1.0f);
                writeTexel(dx, dy,
                           Vec4f{nUnit.x * 0.5f + 0.5f, nUnit.y * 0.5f + 0.5f,
                                 nUnit.z * 0.5f + 0.5f, lOut});
                continue;
            }

            float sumR = 0.0f;
            float sumG = 0.0f;
            float sumB = 0.0f;
            float sumA = 0.0f;
            float wSumR = 0.0f;
            float wSumG = 0.0f;
            float wSumB = 0.0f;
            float sumW = 0.0f;
            uint32_t count = 0u;

            for (uint32_t sy = y0; sy < y1; ++sy) {
                for (uint32_t sx = x0; sx < x1; ++sx) {
                    const Vec4f c = readTexel(sx, sy);
                    sumR += c.x;
                    sumG += c.y;
                    sumB += c.z;
                    sumA += c.w;
                    if (mipMode == TextureMipMode::kPremultipliedAlpha) {
                        const float w = std::max(0.0f, c.w);
                        wSumR += c.x * w;
                        wSumG += c.y * w;
                        wSumB += c.z * w;
                        sumW += w;
                    }
                    ++count;
                }
            }

            const float inv = 1.0f / static_cast<float>(std::max(1u, count));
            const float aOut = sumA * inv;
            float rOut = sumR * inv;
            float gOut = sumG * inv;
            float bOut = sumB * inv;
            if (mipMode == TextureMipMode::kPremultipliedAlpha && sumW > 1e-6f) {
                const float invW = 1.0f / sumW;
                rOut = wSumR * invW;
                gOut = wSumG * invW;
                bOut = wSumB * invW;
            }
            writeTexel(dx, dy, Vec4f{rOut, gOut, bOut, aOut});
        }
    }
}

std::vector<uint8_t> DownsampleRgba8(const uint8_t* src, uint32_t srcW, uint32_t srcH,
                                     uint32_t dstW, uint32_t dstH, bool isSRGB,
                                     TextureMipMode mipMode) {
    std::vector<uint8_t> dst(static_cast<size_t>(dstW) * dstH * 4u);
    DownsampleRgbaBox(
        srcW, srcH, dstW, dstH, mipMode,
        [&](uint32_t sx, uint32_t sy) {
            const size_t sIdx = (static_cast<size_t>(sy) * srcW + sx) * 4u;
            return DecodeRgba8ToLinear(src + sIdx, isSRGB);
        },
        [&](uint32_t dx, uint32_t dy, const Vec4f& c) {
            float rOut = c.x;
            float gOut = c.y;
            float bOut = c.z;
            if (isSRGB) {
                rOut = LinearToSRGB(rOut);
                gOut = LinearToSRGB(gOut);
                bOut = LinearToSRGB(bOut);
            }
            const size_t dIdx = (static_cast<size_t>(dy) * dstW + dx) * 4u;
            dst[dIdx + 0u] = FloatToByte(rOut);
            dst[dIdx + 1u] = FloatToByte(gOut);
            dst[dIdx + 2u] = FloatToByte(bOut);
            dst[dIdx + 3u] = FloatToByte(c.w);
        });
    return dst;
}

std::vector<float> DownsampleRgbaLinear(const float* src, uint32_t srcW, uint32_t srcH,
                                        uint32_t dstW, uint32_t dstH, TextureMipMode mipMode) {
    std::vector<float> dst(static_cast<size_t>(dstW) * dstH * 4u);
    DownsampleRgbaBox(
        srcW, srcH, dstW, dstH, mipMode,
        [&](uint32_t sx, uint32_t sy) {
            const size_t sIdx = (static_cast<size_t>(sy) * srcW + sx) * 4u;
            return Vec4f{src[sIdx + 0u], src[sIdx + 1u], src[sIdx + 2u], src[sIdx + 3u]};
        },
        [&](uint32_t dx, uint32_t dy, const Vec4f& c) {
            const size_t dIdx = (static_cast<size_t>(dy) * dstW + dx) * 4u;
            dst[dIdx + 0u] = c.x;
            dst[dIdx + 1u] = c.y;
            dst[dIdx + 2u] = c.z;
            dst[dIdx + 3u] = c.w;
        });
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
    case CompressedTexFormat::kBC4S:
        info.desc = cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKindSignedBlockCompressed4);
        info.blockBytes = 8;
        break;
    case CompressedTexFormat::kBC5:
        info.desc =
            cudaCreateChannelDesc(8, 8, 0, 0, cudaChannelFormatKindUnsignedBlockCompressed5);
        info.blockBytes = 16;
        break;
    case CompressedTexFormat::kBC5S:
        info.desc = cudaCreateChannelDesc(8, 8, 0, 0, cudaChannelFormatKindSignedBlockCompressed5);
        info.blockBytes = 16;
        break;
    case CompressedTexFormat::kBC6H_UF16:
        info.desc =
            cudaCreateChannelDesc(16, 16, 16, 0, cudaChannelFormatKindUnsignedBlockCompressed6H);
        info.blockBytes = 16;
        info.isBC6H = true;
        break;
    case CompressedTexFormat::kBC6H_SF16:
        info.desc =
            cudaCreateChannelDesc(16, 16, 16, 0, cudaChannelFormatKindSignedBlockCompressed6H);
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
    ExrReadInfo info;
    std::string exrErr;
    if (ReadExrFile(path, &info, &exrErr) && info.width > 0u && info.height > 0u) {
        auto findPlane = [&](const char* exact, const char* alt) -> const std::vector<float>* {
            auto it = info.channels.find(exact);
            if (it != info.channels.end()) return &it->second;
            if (alt != nullptr) {
                it = info.channels.find(alt);
                if (it != info.channels.end()) return &it->second;
            }
            return nullptr;
        };
        const std::vector<float>* chR = findPlane("R", "r");
        const std::vector<float>* chG = findPlane("G", "g");
        const std::vector<float>* chB = findPlane("B", "b");
        const std::vector<float>* chA = findPlane("A", "a");
        const std::vector<float>* chY = findPlane("Y", "y");
        if (chR == nullptr && chG == nullptr && chB == nullptr && chY != nullptr) {
            chR = chG = chB = chY;
        }
        if (chR == nullptr && chG == nullptr && chB == nullptr && !info.channelNames.empty()) {
            const auto it = info.channels.find(info.channelNames.front());
            if (it != info.channels.end()) {
                chR = chG = chB = &it->second;
            }
        }
        if (chR != nullptr || chG != nullptr || chB != nullptr) {
            const size_t pixels =
                static_cast<size_t>(info.width) * static_cast<size_t>(info.height);
            outRgba->resize(pixels * 4u);
            for (size_t i = 0u; i < pixels; ++i) {
                (*outRgba)[i * 4u + 0u] = (chR != nullptr) ? (*chR)[i] : 0.0f;
                (*outRgba)[i * 4u + 1u] = (chG != nullptr) ? (*chG)[i] : 0.0f;
                (*outRgba)[i * 4u + 2u] = (chB != nullptr) ? (*chB)[i] : 0.0f;
                (*outRgba)[i * 4u + 3u] = (chA != nullptr) ? (*chA)[i] : 1.0f;
            }
            SanitizeFloatRgba(*outRgba, clampNegative);
            *outW = info.width;
            *outH = info.height;
            return true;
        }
    }

    float* rgba = nullptr;
    int w = 0;
    int h = 0;
    const char* err = nullptr;
    int ret = LoadEXR(&rgba, &w, &h, path.c_str(), &err);
    if (ret != TINYEXR_SUCCESS || rgba == nullptr || w <= 0 || h <= 0) {
        std::fprintf(stderr, "[Image] Failed to load EXR %s: %s\n", path.c_str(),
                     err != nullptr ? err : (!exrErr.empty() ? exrErr.c_str() : "unknown"));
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

bool FindUdimToken(const std::string& path, size_t* outPos, size_t* outLen) {
    const std::string low = ToLowerAscii(path);
    size_t pos = low.find("<udim>");
    if (pos != std::string::npos) {
        if (outPos != nullptr) *outPos = pos;
        if (outLen != nullptr) *outLen = 6u;
        return true;
    }
    pos = low.find("%(udim)d");
    if (pos != std::string::npos) {
        if (outPos != nullptr) *outPos = pos;
        if (outLen != nullptr) *outLen = 8u;
        return true;
    }
    return false;
}

std::string CanonicalizeTexturePath(const std::string& path) {
    size_t tokPos = 0u;
    size_t tokLen = 0u;
    if (FindUdimToken(path, &tokPos, &tokLen)) {
        std::filesystem::path p(path);
        std::filesystem::path normP = p.lexically_normal();
        std::filesystem::path parent = normP.parent_path();
        std::error_code ec;
        std::string norm;
        if (!parent.empty()) {
            std::filesystem::path canonParent = std::filesystem::weakly_canonical(parent, ec);
            norm = (ec ? parent : canonParent).generic_string() + "/" +
                   normP.filename().generic_string();
        } else {
            norm = normP.generic_string();
        }
#ifdef _WIN32
        norm = ToLowerAscii(norm);
#endif
        return "udim:" + norm;
    }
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
    return FetchLayerTexel(0u, x, y);
}

Vec4f HostTexture::FetchLayerTexel(uint32_t layer, uint32_t x, uint32_t y) const {
    if (width == 0u || height == 0u) {
        return {1.0f, 1.0f, 1.0f, 1.0f};
    }
    const uint32_t effLayers = std::max(1u, arrayLayers);
    layer = std::min(layer, effLayers - 1u);
    x = std::min(x, width - 1u);
    y = std::min(y, height - 1u);
    const size_t layerPixels = static_cast<size_t>(width) * height;
    if (HasRgbaLinear()) {
        const size_t base =
            (rgbaLinear.size() >= (static_cast<size_t>(layer) + 1u) * layerPixels * 4u)
                ? (static_cast<size_t>(layer) * layerPixels)
                : 0u;
        const size_t idx = (base + static_cast<size_t>(y) * width + x) * 4u;
        return {rgbaLinear[idx + 0u], rgbaLinear[idx + 1u], rgbaLinear[idx + 2u],
                rgbaLinear[idx + 3u]};
    }
    if (HasRLinear()) {
        const size_t base = (rLinear.size() >= (static_cast<size_t>(layer) + 1u) * layerPixels)
                                ? (static_cast<size_t>(layer) * layerPixels)
                                : 0u;
        const float r = rLinear[base + static_cast<size_t>(y) * width + x];
        return {r, r, r, 1.0f};
    }
    if (HasRgba8()) {
        const size_t base = (rgba8.size() >= (static_cast<size_t>(layer) + 1u) * layerPixels * 4u)
                                ? (static_cast<size_t>(layer) * layerPixels)
                                : 0u;
        const size_t idx = (base + static_cast<size_t>(y) * width + x) * 4u;
        return DecodeRgba8ToLinear(rgba8.data() + idx, isSRGB);
    }
    if (HasCompressed()) {
        const size_t mipsPerLayer = std::max<size_t>(1u, bcMips.size() / effLayers);
        const size_t sliceIdx = static_cast<size_t>(layer) * mipsPerLayer;
        const CompressedMipSlice& mip0 = (sliceIdx < bcMips.size()) ? bcMips[sliceIdx] : bcMips[0];
        const uint32_t dxgi = CompressedTexFormatToDxgi(bcFormat);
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
        if (mode == TextureWrap::kMirror) {
            float t = c - 2.0f * std::floor(c * 0.5f);
            if (t < 0.0f) t += 2.0f;
            return (t > 1.0f) ? (2.0f - t) : t;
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

    if (filter == TextureFilter::kPoint) {
        const int px =
            std::clamp(static_cast<int>(std::floor(u * static_cast<float>(w))), 0, w - 1);
        const int py =
            std::clamp(static_cast<int>(std::floor(v * static_cast<float>(h))), 0, h - 1);
        return FetchLinearTexel(static_cast<uint32_t>(px), static_cast<uint32_t>(py));
    }

    float fx = u * static_cast<float>(w) - 0.5f;
    float fy = v * static_cast<float>(h) - 0.5f;
    int x0 = static_cast<int>(std::floor(fx));
    int y0 = static_cast<int>(std::floor(fy));
    float tx = fx - static_cast<float>(x0);
    float ty = fy - static_cast<float>(y0);

    auto wrapAxis = [](int idx, int dim, TextureWrap mode) -> int {
        if (mode == TextureWrap::kClamp) {
            return std::clamp(idx, 0, dim - 1);
        }
        if (mode == TextureWrap::kMirror) {
            const int period = 2 * dim;
            const int m = ((idx % period) + period) % period;
            return (m >= dim) ? (period - 1 - m) : m;
        }
        return ((idx % dim) + dim) % dim;
    };

    auto fetchTap = [&](int ix, int iy) -> Vec4f {
        if (wrapU == TextureWrap::kBlack) {
            if (ix < 0 || ix >= w) return {0.0f, 0.0f, 0.0f, 0.0f};
        } else {
            ix = wrapAxis(ix, w, wrapU);
        }
        if (wrapEffV == TextureWrap::kBlack) {
            if (iy < 0 || iy >= h) return {0.0f, 0.0f, 0.0f, 0.0f};
        } else {
            iy = wrapAxis(iy, h, wrapEffV);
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

Vec4f HostTexture::SampleCubemap(const Vec3f& dir) const {
    if (!Valid() || width == 0u || height == 0u) {
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }
    const float ax = std::fabs(dir.x);
    const float ay = std::fabs(dir.y);
    const float az = std::fabs(dir.z);
    uint32_t face = 0u;
    float ma = 1.0f;
    float sc = 0.0f;
    float tc = 0.0f;
    if (ax >= ay && ax >= az && ax > 0.0f) {
        ma = ax;
        if (dir.x > 0.0f) {
            face = 0u;
            sc = -dir.z;
            tc = -dir.y;
        } else {
            face = 1u;
            sc = dir.z;
            tc = -dir.y;
        }
    } else if (ay >= ax && ay >= az && ay > 0.0f) {
        ma = ay;
        if (dir.y > 0.0f) {
            face = 2u;
            sc = dir.x;
            tc = dir.z;
        } else {
            face = 3u;
            sc = dir.x;
            tc = -dir.z;
        }
    } else if (az > 0.0f) {
        ma = az;
        if (dir.z > 0.0f) {
            face = 4u;
            sc = dir.x;
            tc = -dir.y;
        } else {
            face = 5u;
            sc = -dir.x;
            tc = -dir.y;
        }
    }
    const float u = std::clamp(0.5f * (sc / ma + 1.0f), 0.0f, 1.0f);
    const float v = std::clamp(0.5f * (tc / ma + 1.0f), 0.0f, 1.0f);
    const uint32_t effFace = std::min(face, std::max(1u, arrayLayers) - 1u);
    const int w = static_cast<int>(width);
    const int h = static_cast<int>(height);
    if (filter == TextureFilter::kPoint) {
        const int px =
            std::clamp(static_cast<int>(std::floor(u * static_cast<float>(w))), 0, w - 1);
        const int py =
            std::clamp(static_cast<int>(std::floor(v * static_cast<float>(h))), 0, h - 1);
        return FetchLayerTexel(effFace, static_cast<uint32_t>(px), static_cast<uint32_t>(py));
    }
    const float fx = u * static_cast<float>(w) - 0.5f;
    const float fy = v * static_cast<float>(h) - 0.5f;
    const int x0 = static_cast<int>(std::floor(fx));
    const int y0 = static_cast<int>(std::floor(fy));
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);
    const int cx0 = std::clamp(x0, 0, w - 1);
    const int cx1 = std::clamp(x0 + 1, 0, w - 1);
    const int cy0 = std::clamp(y0, 0, h - 1);
    const int cy1 = std::clamp(y0 + 1, 0, h - 1);
    const Vec4f c00 =
        FetchLayerTexel(effFace, static_cast<uint32_t>(cx0), static_cast<uint32_t>(cy0));
    const Vec4f c10 =
        FetchLayerTexel(effFace, static_cast<uint32_t>(cx1), static_cast<uint32_t>(cy0));
    const Vec4f c01 =
        FetchLayerTexel(effFace, static_cast<uint32_t>(cx0), static_cast<uint32_t>(cy1));
    const Vec4f c11 =
        FetchLayerTexel(effFace, static_cast<uint32_t>(cx1), static_cast<uint32_t>(cy1));
    auto lerp4 = [](float t, const Vec4f& a, const Vec4f& b) -> Vec4f {
        return {Lerp(t, a.x, b.x), Lerp(t, a.y, b.y), Lerp(t, a.z, b.z), Lerp(t, a.w, b.w)};
    };
    return lerp4(ty, lerp4(tx, c00, c10), lerp4(tx, c01, c11));
}

void HostTexture::EnsureRgbaLinear() {
    if (HasRgbaLinear()) return;
    const uint32_t effLayers = std::max(1u, arrayLayers);
    const size_t layerPixels = static_cast<size_t>(width) * height;
    if (HasRLinear()) {
        const size_t layersToConvert =
            (rLinear.size() >= static_cast<size_t>(effLayers) * layerPixels) ? effLayers : 1u;
        const size_t count = layersToConvert * layerPixels;
        rgbaLinear.resize(count * 4u);
        for (size_t i = 0u; i < count; ++i) {
            float r = rLinear[i];
            rgbaLinear[i * 4u + 0u] = r;
            rgbaLinear[i * 4u + 1u] = r;
            rgbaLinear[i * 4u + 2u] = r;
            rgbaLinear[i * 4u + 3u] = 1.0f;
        }
        rLinear.clear();
        rLinear.shrink_to_fit();
        return;
    }
    if (HasCompressed() && !HasRgba8()) {
        std::vector<float> decoded(static_cast<size_t>(effLayers) * layerPixels * 4u, 0.0f);
        for (uint32_t layer = 0u; layer < effLayers; ++layer) {
            for (uint32_t y = 0u; y < height; ++y) {
                for (uint32_t x = 0u; x < width; ++x) {
                    Vec4f c = FetchLayerTexel(layer, x, y);
                    size_t idx = (static_cast<size_t>(layer) * layerPixels +
                                  static_cast<size_t>(y) * width + x) *
                                 4u;
                    decoded[idx + 0u] = c.x;
                    decoded[idx + 1u] = c.y;
                    decoded[idx + 2u] = c.z;
                    decoded[idx + 3u] = c.w;
                }
            }
        }
        rgbaLinear = std::move(decoded);
        bcData.clear();
        bcData.shrink_to_fit();
        bcMips.clear();
        bcMips.shrink_to_fit();
        bcFormat = CompressedTexFormat::kNone;
        return;
    }
    if (!HasRgba8()) return;
    const size_t layersToConvert =
        (rgba8.size() >= static_cast<size_t>(effLayers) * layerPixels * 4u) ? effLayers : 1u;
    const size_t count = layersToConvert * layerPixels;
    rgbaLinear.resize(count * 4u);
    for (size_t i = 0u; i < count; ++i) {
        Vec4f c = DecodeRgba8ToLinear(rgba8.data() + i * 4u, isSRGB);
        rgbaLinear[i * 4u + 0u] = c.x;
        rgbaLinear[i * 4u + 1u] = c.y;
        rgbaLinear[i * 4u + 2u] = c.z;
        rgbaLinear[i * 4u + 3u] = c.w;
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
    if (ext == ".tif" || ext == ".tiff" || ext == ".ktx2" || ext == ".webp" || ext == ".dds") {
        HostTexture tex;
        if (!LoadTextureFromFile(path, false, &tex)) {
            return false;
        }
        tex.EnsureRgbaLinear();
        if (!tex.HasRgbaLinear()) {
            return false;
        }
        *outWidth = tex.width;
        *outHeight = tex.height;
        *outRgba = std::move(tex.rgbaLinear);
        SanitizeFloatRgba(*outRgba, clampNegative);
        return true;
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
    if (ext == ".ktx2") {
        if (LoadKtx2FromFile(path, isSRGB, out)) {
            return true;
        }
        std::fprintf(stderr, "[Texture] Failed to load KTX2 %s\n", path.c_str());
        return false;
    }
    if (ext == ".tif" || ext == ".tiff") {
        if (LoadTiffFromFile(path, isSRGB, out)) {
            return true;
        }
        std::fprintf(stderr, "[Texture] Failed to load TIFF %s\n", path.c_str());
        return false;
    }
    if (ext == ".webp") {
        if (LoadWebpFromFile(path, isSRGB, out)) {
            return true;
        }
        std::fprintf(stderr, "[Texture] Failed to load WebP %s\n", path.c_str());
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
    if (stbi_is_16_bit(path.c_str()) != 0) {
        stbi_us* data16 = stbi_load_16(path.c_str(), &w, &h, &comp, 4);
        if (data16 == nullptr || w <= 0 || h <= 0) {
            std::fprintf(stderr, "[Texture] Failed to load 16-bit image %s: %s\n", path.c_str(),
                         stbi_failure_reason() != nullptr ? stbi_failure_reason() : "unknown");
            if (data16 != nullptr) stbi_image_free(data16);
            return false;
        }
        StoreRGBA16(data16, w, h, isSRGB, out);
        stbi_image_free(data16);
        return true;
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
    if (out == nullptr || bytes == nullptr || byteLen == 0u) return false;
    if (IsDdsMemory(bytes, byteLen)) {
        return LoadDdsFromMemory(bytes, byteLen, isSRGB, out);
    }
    if (IsKtx2Memory(bytes, byteLen)) {
        return LoadKtx2FromMemory(bytes, byteLen, isSRGB, out);
    }
    if (IsTiffMemory(bytes, byteLen)) {
        return LoadTiffFromMemory(bytes, byteLen, isSRGB, out);
    }
    if (IsWebpMemory(bytes, byteLen)) {
        return LoadWebpFromMemory(bytes, byteLen, isSRGB, out);
    }
    if (byteLen >= 4u && bytes[0] == 0x76u && bytes[1] == 0x2Fu && bytes[2] == 0x31u &&
        bytes[3] == 0x01u) {
        float* rgba = nullptr;
        int w = 0;
        int h = 0;
        const char* err = nullptr;
        const int ret = LoadEXRFromMemory(&rgba, &w, &h, bytes, byteLen, &err);
        if (ret != TINYEXR_SUCCESS || rgba == nullptr || w <= 0 || h <= 0) {
            std::fprintf(stderr, "[Image] Failed to load EXR from memory: %s\n",
                         err != nullptr ? err : "unknown");
            if (err != nullptr) FreeEXRErrorMessage(err);
            return false;
        }
        *out = HostTexture{};
        out->width = static_cast<uint32_t>(w);
        out->height = static_cast<uint32_t>(h);
        out->isSRGB = false;
        out->isHDR = true;
        out->rgbaLinear.assign(rgba, rgba + static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
        std::free(rgba);
        SanitizeFloatRgba(out->rgbaLinear, false);
        return true;
    }
    if (byteLen > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return false;
    }
    const int memLen = static_cast<int>(byteLen);
    int w = 0;
    int h = 0;
    int comp = 0;
    stbi_set_flip_vertically_on_load(0);
    if (stbi_is_hdr_from_memory(bytes, memLen) != 0) {
        float* dataf = stbi_loadf_from_memory(bytes, memLen, &w, &h, &comp, 4);
        if (dataf == nullptr || w <= 0 || h <= 0) {
            if (dataf != nullptr) stbi_image_free(dataf);
            return false;
        }
        *out = HostTexture{};
        out->width = static_cast<uint32_t>(w);
        out->height = static_cast<uint32_t>(h);
        out->isSRGB = false;
        out->isHDR = true;
        out->rgbaLinear.assign(dataf, dataf + static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
        stbi_image_free(dataf);
        SanitizeFloatRgba(out->rgbaLinear, false);
        return true;
    }
    if (stbi_is_16_bit_from_memory(bytes, memLen) != 0) {
        stbi_us* data16 = stbi_load_16_from_memory(bytes, memLen, &w, &h, &comp, 4);
        if (data16 == nullptr || w <= 0 || h <= 0) {
            if (data16 != nullptr) stbi_image_free(data16);
            return false;
        }
        StoreRGBA16(data16, w, h, isSRGB, out);
        stbi_image_free(data16);
        return true;
    }
    uint8_t* data = stbi_load_from_memory(bytes, memLen, &w, &h, &comp, 4);
    if (data == nullptr || w <= 0 || h <= 0) {
        if (data != nullptr) stbi_image_free(data);
        return false;
    }
    StoreRGBA8(data, w, h, isSRGB, out);
    stbi_image_free(data);
    return true;
}

bool IsUdimTexturePattern(const std::string& path) {
    return FindUdimToken(path, nullptr, nullptr);
}

int32_t LoadUdimTextureFromPattern(const std::string& patternPath, bool isSRGB,
                                   std::vector<HostTexture>* outTextures, TextureWrap wrapU,
                                   TextureWrap wrapV, TextureFilter filter,
                                   TextureMipMode mipMode) {
    if (outTextures == nullptr || patternPath.empty()) return -1;
    size_t tokPos = 0u;
    size_t tokLen = 0u;
    if (!FindUdimToken(patternPath, &tokPos, &tokLen)) return -1;

    const std::string prefix = patternPath.substr(0u, tokPos);
    const std::string suffix = patternPath.substr(tokPos + tokLen);
    std::vector<std::pair<int32_t, std::string>> discovered;

    if (suffix.find('/') == std::string::npos && suffix.find('\\') == std::string::npos) {
        const size_t slashPos = prefix.find_last_of("/\\");
        const std::string dirStr =
            (slashPos != std::string::npos) ? prefix.substr(0u, slashPos) : "";
        const std::string filePrefix =
            (slashPos != std::string::npos) ? prefix.substr(slashPos + 1u) : prefix;
        const std::string& fileSuffix = suffix;
#ifdef _WIN32
        const std::string matchPrefix = ToLowerAscii(filePrefix);
        const std::string matchSuffix = ToLowerAscii(fileSuffix);
#else
        const std::string& matchPrefix = filePrefix;
        const std::string& matchSuffix = fileSuffix;
#endif
        const std::filesystem::path dirPath =
            dirStr.empty() ? std::filesystem::path(".") : std::filesystem::path(dirStr);
        std::error_code ec;
        if (std::filesystem::exists(dirPath, ec) && std::filesystem::is_directory(dirPath, ec)) {
            for (const auto& entry : std::filesystem::directory_iterator(dirPath, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                const std::string fname = entry.path().filename().string();
                if (fname.size() != filePrefix.size() + 4u + fileSuffix.size()) continue;
#ifdef _WIN32
                const std::string cmpName = ToLowerAscii(fname);
#else
                const std::string& cmpName = fname;
#endif
                if (cmpName.compare(0u, matchPrefix.size(), matchPrefix) != 0) continue;
                if (cmpName.compare(cmpName.size() - matchSuffix.size(), matchSuffix.size(),
                                    matchSuffix) != 0) {
                    continue;
                }
                const std::string codeStr = fname.substr(filePrefix.size(), 4u);
                bool allDigits = true;
                for (char ch : codeStr) {
                    if (ch < '0' || ch > '9') {
                        allDigits = false;
                        break;
                    }
                }
                if (!allDigits) continue;
                const int32_t code = std::atoi(codeStr.c_str());
                if (code >= 1001) {
                    discovered.emplace_back(code, entry.path().string());
                }
            }
        }
    } else {
        std::error_code ec;
        for (int32_t code = 1001; code <= 1100; ++code) {
            char buf[16]{};
            std::snprintf(buf, sizeof(buf), "%04d", code);
            std::string cand;
            cand.reserve(prefix.size() + suffix.size() + 8u);
            cand = prefix;
            cand += buf;
            cand += suffix;
            if (std::filesystem::is_regular_file(std::filesystem::path(cand), ec)) {
                discovered.emplace_back(code, cand);
            }
        }
    }

    if (discovered.empty()) return -1;
    std::sort(discovered.begin(), discovered.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    struct LoadedUdimTile {
        int32_t uTile = 0;
        int32_t vTile = 0;
        int32_t texId = -1;
    };
    const size_t initialSize = outTextures->size();
    std::vector<LoadedUdimTile> tiles;
    tiles.reserve(discovered.size());

    int32_t uMin = std::numeric_limits<int32_t>::max();
    int32_t vMin = std::numeric_limits<int32_t>::max();
    int32_t uMax = std::numeric_limits<int32_t>::min();
    int32_t vMax = std::numeric_limits<int32_t>::min();

    for (const auto& [code, tilePath] : discovered) {
        HostTexture tileTex;
        if (!LoadTextureFromFile(tilePath, isSRGB, &tileTex)) {
            continue;
        }
        tileTex.wrap = TextureWrap::kClamp;
        tileTex.wrapV = TextureWrap::kClamp;
        tileTex.filter = filter;
        tileTex.mipMode = mipMode;
        const int32_t uTile = (code - 1001) % 10;
        const int32_t vTile = (code - 1001) / 10;
        const int32_t texId = static_cast<int32_t>(outTextures->size());
        outTextures->push_back(std::move(tileTex));
        tiles.push_back(LoadedUdimTile{uTile, vTile, texId});
        uMin = std::min(uMin, uTile);
        vMin = std::min(vMin, vTile);
        uMax = std::max(uMax, uTile);
        vMax = std::max(vMax, vTile);
    }

    if (tiles.empty()) {
        outTextures->resize(initialSize);
        return -1;
    }

    const uint64_t uCount64 = static_cast<uint64_t>(uMax - uMin) + 1ull;
    const uint64_t vCount64 = static_cast<uint64_t>(vMax - vMin) + 1ull;
    if (uCount64 == 0ull || vCount64 == 0ull || uCount64 * vCount64 > 4096ull) {
        outTextures->resize(initialSize);
        return -1;
    }

    HostTexture ctrl;
    ctrl.wrap = wrapU;
    ctrl.wrapV = ResolveWrapV(wrapU, wrapV);
    ctrl.filter = filter;
    ctrl.mipMode = mipMode;
    ctrl.isSRGB = isSRGB;
    ctrl.udim.uMin = uMin;
    ctrl.udim.vMin = vMin;
    ctrl.udim.uCount = static_cast<uint32_t>(uCount64);
    ctrl.udim.vCount = static_cast<uint32_t>(vCount64);
    ctrl.udim.tileTexIds.assign(static_cast<size_t>(uCount64 * vCount64), -1);
    for (const LoadedUdimTile& t : tiles) {
        const size_t idx = static_cast<size_t>(t.vTile - vMin) * ctrl.udim.uCount +
                           static_cast<size_t>(t.uTile - uMin);
        ctrl.udim.tileTexIds[idx] = t.texId;
    }

    const int32_t ctrlId = static_cast<int32_t>(outTextures->size());
    outTextures->push_back(std::move(ctrl));
    return ctrlId;
}

int32_t ResolveUdimTile(const HostUdimGrid& grid, Vec2f* uvInOut) {
    if (!grid.Active() || uvInOut == nullptr) return -1;
    const float u = uvInOut->x;
    const float v = uvInOut->y;
    if (!std::isfinite(u) || !std::isfinite(v)) return -1;
    int32_t uTile = static_cast<int32_t>(std::floor(u));
    int32_t vTile = static_cast<int32_t>(std::floor(v));
    if (uTile == grid.uMin + static_cast<int32_t>(grid.uCount) && u == static_cast<float>(uTile)) {
        --uTile;
    }
    if (vTile == grid.vMin + static_cast<int32_t>(grid.vCount) && v == static_cast<float>(vTile)) {
        --vTile;
    }
    const int32_t du = uTile - grid.uMin;
    const int32_t dv = vTile - grid.vMin;
    if (du < 0 || dv < 0 || static_cast<uint32_t>(du) >= grid.uCount ||
        static_cast<uint32_t>(dv) >= grid.vCount) {
        return -1;
    }
    const size_t idx = static_cast<size_t>(dv) * grid.uCount + static_cast<size_t>(du);
    if (idx >= grid.tileTexIds.size()) return -1;
    const int32_t tileTexId = grid.tileTexIds[idx];
    if (tileTexId < 0) return -1;
    uvInOut->x = u - static_cast<float>(uTile);
    uvInOut->y = v - static_cast<float>(vTile);
    return tileTexId;
}

Vec4f SampleSceneTextureBilinear(const std::vector<HostTexture>& textures, int32_t texId, Vec2f uv,
                                 const Vec4f& fallback) {
    if (texId < 0 || static_cast<size_t>(texId) >= textures.size()) {
        return fallback;
    }
    const HostTexture& tex = textures[static_cast<size_t>(texId)];
    if (tex.udim.Active()) {
        Vec2f localUv = uv;
        const int32_t tileId = ResolveUdimTile(tex.udim, &localUv);
        if (tileId < 0 || static_cast<size_t>(tileId) >= textures.size()) {
            return {0.0f, 0.0f, 0.0f, 0.0f};
        }
        return textures[static_cast<size_t>(tileId)].SampleBilinear(localUv, fallback);
    }
    return tex.SampleBilinear(uv, fallback);
}

size_t SceneTextureKeyHash::operator()(const SceneTextureKey& k) const {
    const size_t h1 = std::hash<std::string>{}(k.canonicalId);
    const size_t h2 = static_cast<size_t>(k.isSRGB ? 1u : 0u) |
                      (static_cast<size_t>(k.wrapU) << 1u) | (static_cast<size_t>(k.wrapV) << 4u) |
                      (static_cast<size_t>(k.filter) << 7u) |
                      (static_cast<size_t>(k.mipMode) << 9u);
    return h1 ^ (h2 * 0x9E3779B97F4A7C15ull + (h1 << 6u) + (h1 >> 2u));
}

int32_t SceneTextureCache::LoadFromFile(const std::string& path, bool isSRGB,
                                        std::vector<HostTexture>* outTextures, TextureWrap wrapU,
                                        TextureWrap wrapV, TextureFilter filter,
                                        TextureMipMode mipMode) {
    if (path.empty() || outTextures == nullptr) return -1;
    const TextureWrap effWrapV = ResolveWrapV(wrapU, wrapV);
    SceneTextureKey key{CanonicalizeTexturePath(path), isSRGB, wrapU, effWrapV, filter, mipMode};
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;

    if (IsUdimTexturePattern(path)) {
        const int32_t id =
            LoadUdimTextureFromPattern(path, isSRGB, outTextures, wrapU, effWrapV, filter, mipMode);
        cache_.emplace(std::move(key), id);
        return id;
    }

    HostTexture tex;
    if (!LoadTextureFromFile(path, isSRGB, &tex)) {
        cache_.emplace(std::move(key), -1);
        return -1;
    }
    tex.wrap = wrapU;
    tex.wrapV = effWrapV;
    tex.filter = filter;
    tex.mipMode = mipMode;
    const int32_t id = static_cast<int32_t>(outTextures->size());
    outTextures->push_back(std::move(tex));
    cache_.emplace(std::move(key), id);
    return id;
}

int32_t SceneTextureCache::LoadFromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB,
                                          std::vector<HostTexture>* outTextures, TextureWrap wrapU,
                                          TextureWrap wrapV, TextureFilter filter,
                                          TextureMipMode mipMode) {
    if (bytes == nullptr || byteLen == 0u || outTextures == nullptr) return -1;
    const TextureWrap effWrapV = ResolveWrapV(wrapU, wrapV);
    SceneTextureKey key{
        HashTextureMemoryKey(bytes, byteLen), isSRGB, wrapU, effWrapV, filter, mipMode};
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;

    HostTexture tex;
    if (!LoadTextureFromMemory(bytes, byteLen, isSRGB, &tex)) {
        cache_.emplace(std::move(key), -1);
        return -1;
    }
    tex.wrap = wrapU;
    tex.wrapV = effWrapV;
    tex.filter = filter;
    tex.mipMode = mipMode;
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
    dTexMeta_.Free();
    dUdimSets_.Free();
    dUdimTileTexIds_.Free();
    dTexExtRes_.Free();
    hasTexExtRes_ = false;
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
    std::vector<GpuTexMeta> texMeta(textures.size());
    std::vector<GpuUdimSet> udimSets;
    std::vector<int32_t> udimTileTexIds;
    bool anyExtMeta = false;
    bool anyUdim = false;
    bool anyToksvig = false;

    const cudaChannelFormatDesc u8Desc = cudaCreateChannelDesc<uchar4>();
    const cudaChannelFormatDesc f32Desc = cudaCreateChannelDesc<float4>();
    const cudaChannelFormatDesc r32Desc = cudaCreateChannelDesc<float>();

    auto toCudaWrap = [](TextureWrap w) -> cudaTextureAddressMode {
        if (w == TextureWrap::kClamp) return cudaAddressModeClamp;
        if (w == TextureWrap::kBlack) return cudaAddressModeBorder;
        if (w == TextureWrap::kMirror) return cudaAddressModeMirror;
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

    for (size_t ti = 0u; ti < textures.size(); ++ti) {
        const HostTexture& tex = textures[ti];
        if (tex.udim.Active()) {
            GpuUdimSet us{};
            us.uMin = tex.udim.uMin;
            us.vMin = tex.udim.vMin;
            us.uCount = tex.udim.uCount;
            us.vCount = tex.udim.vCount;
            us.tileOffset = static_cast<uint32_t>(udimTileTexIds.size());
            const size_t tileSpan = static_cast<size_t>(us.uCount) * us.vCount;
            for (size_t k = 0u; k < tileSpan; ++k) {
                int32_t tid = (k < tex.udim.tileTexIds.size()) ? tex.udim.tileTexIds[k] : -1;
                if (tid < 0 || static_cast<size_t>(tid) >= textures.size()) {
                    tid = -1;
                }
                udimTileTexIds.push_back(tid);
            }
            texMeta[ti].udimSetIdx = static_cast<int32_t>(udimSets.size());
            udimSets.push_back(us);
            anyUdim = true;
            anyExtMeta = true;
        }

        HostTexture decodedCopy;
        const HostTexture* effPtr = &tex;
        if (tex.HasCompressed() && tex.bcMips.size() == 1u &&
            (tex.mipMode == TextureMipMode::kNormalToksvig ||
             tex.mipMode == TextureMipMode::kPremultipliedAlpha) &&
            tex.bcFormat != CompressedTexFormat::kBC4 &&
            tex.bcFormat != CompressedTexFormat::kBC4S &&
            tex.bcFormat != CompressedTexFormat::kBC5 &&
            tex.bcFormat != CompressedTexFormat::kBC5S) {
            decodedCopy = tex;
            decodedCopy.EnsureRgbaLinear();
            if (decodedCopy.HasRgbaLinear()) {
                effPtr = &decodedCopy;
            }
        }
        const HostTexture& effTex = *effPtr;

        uint32_t srcW = std::max(1u, effTex.width);
        uint32_t srcH = std::max(1u, effTex.height);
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

        TextureWrap wrapV = (effTex.wrapV == TextureWrap::kSameAsU) ? effTex.wrap : effTex.wrapV;
        const cudaTextureFilterMode cudaFilt =
            (effTex.filter == TextureFilter::kPoint) ? cudaFilterModePoint : cudaFilterModeLinear;
        cudaTextureDesc texDesc{};
        texDesc.addressMode[0] = toCudaWrap(effTex.wrap);
        texDesc.addressMode[1] = toCudaWrap(wrapV);
        texDesc.filterMode = cudaFilt;
        texDesc.normalizedCoords = 1;

        cudaArray_t cuArray = nullptr;
        cudaMipmappedArray_t mipArray = nullptr;
        uint32_t baseDimMax = std::max(dstW, dstH);
        bool uploadedToksvig = false;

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
                texDesc.mipmapFilterMode = cudaFilt;
                texDesc.minMipmapLevelClamp = 0.0f;
                texDesc.maxMipmapLevelClamp = static_cast<float>(levels - 1u);
                texDesc.maxAnisotropy = (effTex.filter == TextureFilter::kPoint) ? 1u : 8u;
            } else {
                CUDA_CHECK(cudaMallocArray(&cuArray, &chanDesc, dstW, dstH));
                const size_t rowBytes = static_cast<size_t>(dstW) * texelBytes;
                CUDA_CHECK(cudaMemcpy2DToArray(cuArray, 0, 0, lvlBuf.data(), rowBytes, rowBytes,
                                               dstH, cudaMemcpyHostToDevice));
                totalVramBytes_ += rowBytes * static_cast<size_t>(dstH);
            }
        };

        if (effTex.HasCompressed()) {
            BcUploadInfo bcInfo = GetBcUploadInfo(effTex.bcFormat);
            const size_t mipsPerLayer =
                std::max<size_t>(1u, effTex.bcMips.size() / std::max(1u, effTex.arrayLayers));
            size_t mipIdx = 0;
            if (maxTextureDim > 0) {
                while (mipIdx + 1 < mipsPerLayer &&
                       std::max(effTex.bcMips[mipIdx].width, effTex.bcMips[mipIdx].height) >
                           maxTextureDim &&
                       effTex.bcMips[mipIdx + 1].width >= 4u &&
                       effTex.bcMips[mipIdx + 1].height >= 4u) {
                    ++mipIdx;
                }
            }
            const CompressedMipSlice& mip0 = effTex.bcMips[mipIdx];
            baseDimMax = std::max(mip0.width, mip0.height);
            uint32_t availMips = static_cast<uint32_t>(mipsPerLayer - mipIdx);
            bool canMipBC = (availMips > 1u && mip0.width >= 4u && mip0.height >= 4u &&
                             (mip0.width & 3u) == 0u && (mip0.height & 3u) == 0u);
            if (canMipBC) {
                uint32_t chkW = mip0.width;
                uint32_t chkH = mip0.height;
                for (uint32_t m = 0u; m < availMips; ++m) {
                    const CompressedMipSlice& ms = effTex.bcMips[mipIdx + m];
                    const uint32_t bw = std::max(1u, (ms.width + 3u) / 4u);
                    const uint32_t bh = std::max(1u, (ms.height + 3u) / 4u);
                    const size_t sliceBytes = static_cast<size_t>(bw) * bh * bcInfo.blockBytes;
                    if (ms.width != chkW || ms.height != chkH || ms.width < 1u || ms.height < 1u ||
                        ms.byteOffset + sliceBytes > effTex.bcData.size()) {
                        availMips = m;
                        break;
                    }
                    chkW = std::max(1u, chkW >> 1u);
                    chkH = std::max(1u, chkH >> 1u);
                }
                canMipBC = (availMips > 1u);
            }

            if (canMipBC) {
                CUDA_CHECK(cudaMallocMipmappedArray(&mipArray, &bcInfo.desc,
                                                    make_cudaExtent(mip0.width, mip0.height, 0),
                                                    availMips));
                for (uint32_t m = 0u; m < availMips; ++m) {
                    const CompressedMipSlice& ms = effTex.bcMips[mipIdx + m];
                    cudaArray_t lvlArr = nullptr;
                    CUDA_CHECK(cudaGetMipmappedArrayLevel(&lvlArr, mipArray, m));
                    uint32_t bw = std::max(1u, (ms.width + 3u) / 4u);
                    uint32_t bh = std::max(1u, (ms.height + 3u) / 4u);
                    size_t pitch = static_cast<size_t>(bw) * bcInfo.blockBytes;
                    CUDA_CHECK(cudaMemcpy2DToArray(lvlArr, 0, 0,
                                                   effTex.bcData.data() + ms.byteOffset, pitch,
                                                   pitch, bh, cudaMemcpyHostToDevice));
                    totalVramBytes_ += pitch * static_cast<size_t>(bh);
                }
                texDesc.mipmapFilterMode = cudaFilt;
                texDesc.minMipmapLevelClamp = 0.0f;
                texDesc.maxMipmapLevelClamp = static_cast<float>(availMips - 1u);
                texDesc.maxAnisotropy = (effTex.filter == TextureFilter::kPoint) ? 1u : 8u;
            } else {
                uint32_t allocW = std::max(4u, (mip0.width + 3u) & ~3u);
                uint32_t allocH = std::max(4u, (mip0.height + 3u) & ~3u);
                uint32_t bw = std::max(1u, (mip0.width + 3u) / 4u);
                uint32_t bh = std::max(1u, (mip0.height + 3u) / 4u);
                size_t pitch = static_cast<size_t>(bw) * bcInfo.blockBytes;
                CUDA_CHECK(cudaMallocArray(&cuArray, &bcInfo.desc, allocW, allocH));
                CUDA_CHECK(cudaMemcpy2DToArray(cuArray, 0, 0,
                                               effTex.bcData.data() + mip0.byteOffset, pitch, pitch,
                                               bh, cudaMemcpyHostToDevice));
                totalVramBytes_ += pitch * static_cast<size_t>(bh);
            }
            texDesc.readMode =
                bcInfo.isBC6H ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
            texDesc.sRGB = bcInfo.isSRGB ? 1 : 0;
        } else if (effTex.HasRLinear()) {
            baseDimMax = std::max(srcW, srcH);
            CUDA_CHECK(cudaMallocArray(&cuArray, &r32Desc, srcW, srcH));
            const size_t rowBytes = static_cast<size_t>(srcW) * sizeof(float);
            CUDA_CHECK(cudaMemcpy2DToArray(cuArray, 0, 0, effTex.rLinear.data(), rowBytes, rowBytes,
                                           srcH, cudaMemcpyHostToDevice));
            texDesc.readMode = cudaReadModeElementType;
            texDesc.sRGB = 0;
            totalVramBytes_ += static_cast<size_t>(srcW) * srcH * sizeof(float);
        } else if (effTex.HasRgba8() && !effTex.HasRgbaLinear()) {
            std::vector<uint8_t> lvlBuf;
            if (effTex.mipMode == TextureMipMode::kNormalToksvig) {
                std::vector<uint8_t> baseSrc = effTex.rgba8;
                const size_t pxCount = static_cast<size_t>(srcW) * srcH;
                for (size_t p = 0u; p < pxCount; ++p) {
                    baseSrc[p * 4u + 3u] = 255u;
                }
                lvlBuf = (dstW == srcW && dstH == srcH)
                             ? std::move(baseSrc)
                             : DownsampleRgba8(baseSrc.data(), srcW, srcH, dstW, dstH,
                                               effTex.isSRGB, effTex.mipMode);
                uploadedToksvig = true;
            } else {
                lvlBuf = (dstW == srcW && dstH == srcH)
                             ? effTex.rgba8
                             : DownsampleRgba8(effTex.rgba8.data(), srcW, srcH, dstW, dstH,
                                               effTex.isSRGB, effTex.mipMode);
            }
            uploadMipChain(
                std::move(lvlBuf), u8Desc, sizeof(uchar4),
                [&](const uint8_t* src, uint32_t cw, uint32_t ch, uint32_t nw, uint32_t nh) {
                    return DownsampleRgba8(src, cw, ch, nw, nh, effTex.isSRGB, effTex.mipMode);
                });
            texDesc.readMode = cudaReadModeNormalizedFloat;
            texDesc.sRGB = effTex.isSRGB ? 1 : 0;
        } else if (effTex.HasRgbaLinear()) {
            std::vector<float> lvlBuf;
            if (effTex.mipMode == TextureMipMode::kNormalToksvig) {
                std::vector<float> baseSrc = effTex.rgbaLinear;
                const size_t pxCount = static_cast<size_t>(srcW) * srcH;
                for (size_t p = 0u; p < pxCount; ++p) {
                    baseSrc[p * 4u + 3u] = 1.0f;
                }
                lvlBuf = (dstW == srcW && dstH == srcH)
                             ? std::move(baseSrc)
                             : DownsampleRgbaLinear(baseSrc.data(), srcW, srcH, dstW, dstH,
                                                    effTex.mipMode);
                uploadedToksvig = true;
            } else {
                lvlBuf = (dstW == srcW && dstH == srcH)
                             ? effTex.rgbaLinear
                             : DownsampleRgbaLinear(effTex.rgbaLinear.data(), srcW, srcH, dstW,
                                                    dstH, effTex.mipMode);
            }
            uploadMipChain(
                std::move(lvlBuf), f32Desc, sizeof(float4),
                [&](const float* src, uint32_t cw, uint32_t ch, uint32_t nw, uint32_t nh) {
                    return DownsampleRgbaLinear(src, cw, ch, nw, nh, effTex.mipMode);
                });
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

        if (uploadedToksvig) {
            texMeta[ti].flags |= kTexMetaFlagToksvig;
            anyToksvig = true;
            anyExtMeta = true;
        }
        if (effTex.HasCompressed() && effTex.bcFormat == CompressedTexFormat::kBC5S) {
            texMeta[ti].flags |= kTexMetaFlagSignedNormal;
            anyExtMeta = true;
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

    if (anyUdim) {
        for (size_t ti = 0u; ti < textures.size(); ++ti) {
            if (texMeta[ti].udimSetIdx < 0) continue;
            for (int32_t tid : textures[ti].udim.tileTexIds) {
                if (tid >= 0 && static_cast<size_t>(tid) < textures.size()) {
                    texMeta[ti].flags |= texMeta[static_cast<size_t>(tid)].flags;
                }
            }
        }
    }

    dTextures_.Upload(texObjects_);
    dTextureDims_.Upload(texDims);
    if (anyExtMeta) {
        dTexMeta_.Upload(texMeta);
        if (!udimSets.empty()) {
            dUdimSets_.Upload(udimSets);
        }
        if (!udimTileTexIds.empty()) {
            dUdimTileTexIds_.Upload(udimTileTexIds);
        }
        GpuTextureExtResources extRes{};
        extRes.texMeta = dTexMeta_.Data();
        extRes.udimSets = dUdimSets_.Data();
        extRes.udimTileTexIds = dUdimTileTexIds_.Data();
        extRes.texMetaCount = static_cast<uint32_t>(texMeta.size());
        extRes.udimSetCount = static_cast<uint32_t>(udimSets.size());
        extRes.udimTileCount = static_cast<uint32_t>(udimTileTexIds.size());
        extRes.hasUdim = anyUdim ? 1u : 0u;
        extRes.hasToksvig = anyToksvig ? 1u : 0u;
        dTexExtRes_.Upload(&extRes, 1u);
        hasTexExtRes_ = true;
    }
}

} // namespace pbrt
