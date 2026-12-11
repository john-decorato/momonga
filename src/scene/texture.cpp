#include "scene/texture.hpp"
#include "core/io_utils.hpp"

#include "core/cuda_check.cuh"
#include "scene/dds_loader.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#define TINYEXR_USE_MINIZ 1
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

namespace pbrt {

namespace {

uint8_t FloatToByte(float v) {
    return static_cast<uint8_t>(std::clamp(std::lround(Clamp(v, 0.0f, 1.0f) * 255.0f), 0l, 255l));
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
        uint32_t y0 = static_cast<uint32_t>((static_cast<uint64_t>(dy) * srcH) / dstH);
        uint32_t y1 =
            static_cast<uint32_t>((static_cast<uint64_t>(dy + 1u) * srcH + dstH - 1u) / dstH);
        y1 = std::min(srcH, std::max(y0 + 1u, y1));

        for (uint32_t dx = 0; dx < dstW; ++dx) {
            uint32_t x0 = static_cast<uint32_t>((static_cast<uint64_t>(dx) * srcW) / dstW);
            uint32_t x1 =
                static_cast<uint32_t>((static_cast<uint64_t>(dx + 1u) * srcW + dstW - 1u) / dstW);
            x1 = std::min(srcW, std::max(x0 + 1u, x1));

            float sumR = 0.0f;
            float sumG = 0.0f;
            float sumB = 0.0f;
            float sumA = 0.0f;
            uint32_t count = 0;

            for (uint32_t sy = y0; sy < y1; ++sy) {
                for (uint32_t sx = x0; sx < x1; ++sx) {
                    size_t sIdx = (static_cast<size_t>(sy) * srcW + sx) * 4;
                    float r = static_cast<float>(src[sIdx + 0]) / 255.0f;
                    float g = static_cast<float>(src[sIdx + 1]) / 255.0f;
                    float b = static_cast<float>(src[sIdx + 2]) / 255.0f;
                    float a = static_cast<float>(src[sIdx + 3]) / 255.0f;
                    if (isSRGB) {
                        r = SRGBToLinear(r);
                        g = SRGBToLinear(g);
                        b = SRGBToLinear(b);
                    }
                    sumR += r;
                    sumG += g;
                    sumB += b;
                    sumA += a;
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
        uint32_t y0 = static_cast<uint32_t>((static_cast<uint64_t>(dy) * srcH) / dstH);
        uint32_t y1 =
            static_cast<uint32_t>((static_cast<uint64_t>(dy + 1u) * srcH + dstH - 1u) / dstH);
        y1 = std::min(srcH, std::max(y0 + 1u, y1));

        for (uint32_t dx = 0; dx < dstW; ++dx) {
            uint32_t x0 = static_cast<uint32_t>((static_cast<uint64_t>(dx) * srcW) / dstW);
            uint32_t x1 =
                static_cast<uint32_t>((static_cast<uint64_t>(dx + 1u) * srcW + dstW - 1u) / dstW);
            x1 = std::min(srcW, std::max(x0 + 1u, x1));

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

bool HasDdsExtension(const std::string& path) {
    return LowerExtension(path) == ".dds";
}

bool HasExrExtension(const std::string& path) {
    return LowerExtension(path) == ".exr";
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
        float r = static_cast<float>(rgba8[idx + 0]) / 255.0f;
        float g = static_cast<float>(rgba8[idx + 1]) / 255.0f;
        float b = static_cast<float>(rgba8[idx + 2]) / 255.0f;
        float a = static_cast<float>(rgba8[idx + 3]) / 255.0f;
        if (isSRGB) {
            r = SRGBToLinear(r);
            g = SRGBToLinear(g);
            b = SRGBToLinear(b);
        }
        return {r, g, b, a};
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
        float r = static_cast<float>(rgba8[i * 4 + 0]) / 255.0f;
        float g = static_cast<float>(rgba8[i * 4 + 1]) / 255.0f;
        float b = static_cast<float>(rgba8[i * 4 + 2]) / 255.0f;
        float a = static_cast<float>(rgba8[i * 4 + 3]) / 255.0f;
        if (isSRGB) {
            r = SRGBToLinear(r);
            g = SRGBToLinear(g);
            b = SRGBToLinear(b);
        }
        rgbaLinear[i * 4 + 0] = r;
        rgbaLinear[i * 4 + 1] = g;
        rgbaLinear[i * 4 + 2] = b;
        rgbaLinear[i * 4 + 3] = a;
    }
    rgba8.clear();
    rgba8.shrink_to_fit();
}

bool LoadTextureFromFile(const std::string& path, bool isSRGB, HostTexture* out) {
    if (out == nullptr) return false;
    if (HasDdsExtension(path)) {
        if (LoadDdsFromFile(path, isSRGB, out)) {
            return true;
        }
        std::fprintf(stderr, "[Texture] Failed to load DDS %s\n", path.c_str());
        return false;
    }
    if (HasExrExtension(path)) {
        float* rgba = nullptr;
        int w = 0;
        int h = 0;
        const char* err = nullptr;
        int ret = LoadEXR(&rgba, &w, &h, path.c_str(), &err);
        if (ret != TINYEXR_SUCCESS || rgba == nullptr || w <= 0 || h <= 0) {
            std::fprintf(stderr, "[Texture] Failed to load EXR %s: %s\n", path.c_str(),
                         err != nullptr ? err : "unknown");
            if (err != nullptr) FreeEXRErrorMessage(err);
            return false;
        }
        *out = HostTexture{};
        out->width = static_cast<uint32_t>(w);
        out->height = static_cast<uint32_t>(h);
        out->isSRGB = false;
        out->isHDR = true;
        size_t count = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
        out->rgbaLinear.assign(rgba, rgba + count);
        std::free(rgba);
        for (float& v : out->rgbaLinear) {
            if (!std::isfinite(v)) v = 0.0f;
        }
        return true;
    }
    int w = 0;
    int h = 0;
    int comp = 0;
    stbi_set_flip_vertically_on_load(0);
    if (stbi_is_hdr(path.c_str()) != 0) {
        float* fdata = stbi_loadf(path.c_str(), &w, &h, &comp, 4);
        if (fdata != nullptr && w > 0 && h > 0) {
            *out = HostTexture{};
            out->width = static_cast<uint32_t>(w);
            out->height = static_cast<uint32_t>(h);
            out->isSRGB = false;
            out->isHDR = true;
            size_t count = static_cast<size_t>(w) * h * 4;
            out->rgbaLinear.assign(fdata, fdata + count);
            stbi_image_free(fdata);
            return true;
        }
        if (fdata != nullptr) stbi_image_free(fdata);
    }
    uint8_t* data = stbi_load(path.c_str(), &w, &h, &comp, 4);
    if (data == nullptr || w <= 0 || h <= 0) {
        std::fprintf(stderr, "[Texture] Failed to load %s: %s\n", path.c_str(),
                     stbi_failure_reason() ? stbi_failure_reason() : "unknown");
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
            }
            texDesc.readMode =
                bcInfo.isBC6H ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
            texDesc.sRGB = bcInfo.isSRGB ? 1 : 0;
            totalVramBytes_ += mip0.byteSize;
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
            std::vector<uint8_t> lvlBuf;
            if (dstW == srcW && dstH == srcH) {
                lvlBuf = tex.rgba8;
            } else {
                lvlBuf = DownsampleRgba8(tex.rgba8.data(), srcW, srcH, dstW, dstH, tex.isSRGB);
            }
            uint32_t levels = countMipLevels(dstW, dstH);
            if (levels > 1u) {
                CUDA_CHECK(cudaMallocMipmappedArray(&mipArray, &u8Desc,
                                                    make_cudaExtent(dstW, dstH, 0), levels));
                uint32_t cw = dstW;
                uint32_t ch = dstH;
                for (uint32_t m = 0u; m < levels; ++m) {
                    cudaArray_t lvlArr = nullptr;
                    CUDA_CHECK(cudaGetMipmappedArrayLevel(&lvlArr, mipArray, m));
                    const size_t rowBytes = static_cast<size_t>(cw) * sizeof(uchar4);
                    CUDA_CHECK(cudaMemcpy2DToArray(lvlArr, 0, 0, lvlBuf.data(), rowBytes, rowBytes,
                                                   ch, cudaMemcpyHostToDevice));
                    if (m + 1u < levels) {
                        uint32_t nw = std::max(1u, cw >> 1u);
                        uint32_t nh = std::max(1u, ch >> 1u);
                        lvlBuf = DownsampleRgba8(lvlBuf.data(), cw, ch, nw, nh, tex.isSRGB);
                        cw = nw;
                        ch = nh;
                    }
                }
                texDesc.mipmapFilterMode = cudaFilterModeLinear;
                texDesc.minMipmapLevelClamp = 0.0f;
                texDesc.maxMipmapLevelClamp = static_cast<float>(levels - 1u);
                texDesc.maxAnisotropy = 8u;
            } else {
                CUDA_CHECK(cudaMallocArray(&cuArray, &u8Desc, dstW, dstH));
                const size_t rowBytes = static_cast<size_t>(dstW) * sizeof(uchar4);
                CUDA_CHECK(cudaMemcpy2DToArray(cuArray, 0, 0, lvlBuf.data(), rowBytes, rowBytes,
                                               dstH, cudaMemcpyHostToDevice));
            }
            texDesc.readMode = cudaReadModeNormalizedFloat;
            texDesc.sRGB = tex.isSRGB ? 1 : 0;
            totalVramBytes_ += static_cast<size_t>(dstW) * dstH * sizeof(uchar4);
        } else if (tex.HasRgbaLinear()) {
            std::vector<float> lvlBuf;
            if (dstW == srcW && dstH == srcH) {
                lvlBuf = tex.rgbaLinear;
            } else {
                lvlBuf = DownsampleRgbaLinear(tex.rgbaLinear.data(), srcW, srcH, dstW, dstH);
            }
            uint32_t levels = countMipLevels(dstW, dstH);
            if (levels > 1u) {
                CUDA_CHECK(cudaMallocMipmappedArray(&mipArray, &f32Desc,
                                                    make_cudaExtent(dstW, dstH, 0), levels));
                uint32_t cw = dstW;
                uint32_t ch = dstH;
                for (uint32_t m = 0u; m < levels; ++m) {
                    cudaArray_t lvlArr = nullptr;
                    CUDA_CHECK(cudaGetMipmappedArrayLevel(&lvlArr, mipArray, m));
                    const size_t rowBytes = static_cast<size_t>(cw) * sizeof(float4);
                    CUDA_CHECK(cudaMemcpy2DToArray(lvlArr, 0, 0, lvlBuf.data(), rowBytes, rowBytes,
                                                   ch, cudaMemcpyHostToDevice));
                    if (m + 1u < levels) {
                        uint32_t nw = std::max(1u, cw >> 1u);
                        uint32_t nh = std::max(1u, ch >> 1u);
                        lvlBuf = DownsampleRgbaLinear(lvlBuf.data(), cw, ch, nw, nh);
                        cw = nw;
                        ch = nh;
                    }
                }
                texDesc.mipmapFilterMode = cudaFilterModeLinear;
                texDesc.minMipmapLevelClamp = 0.0f;
                texDesc.maxMipmapLevelClamp = static_cast<float>(levels - 1u);
                texDesc.maxAnisotropy = 8u;
            } else {
                CUDA_CHECK(cudaMallocArray(&cuArray, &f32Desc, dstW, dstH));
                const size_t rowBytes = static_cast<size_t>(dstW) * sizeof(float4);
                CUDA_CHECK(cudaMemcpy2DToArray(cuArray, 0, 0, lvlBuf.data(), rowBytes, rowBytes,
                                               dstH, cudaMemcpyHostToDevice));
            }
            texDesc.readMode = cudaReadModeElementType;
            texDesc.sRGB = 0;
            totalVramBytes_ += static_cast<size_t>(dstW) * dstH * sizeof(float4);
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
