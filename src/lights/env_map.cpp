#include "lights/env_map.hpp"

#include "core/cuda_check.cuh"
#include "lights/light_bvh_builder.hpp"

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
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace pbrt {

namespace {

std::string LowerExt(const std::string& path) {
    size_t dot = path.find_last_of('.');
    if (dot == std::string::npos) return "";
    std::string ext = path.substr(dot);
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

uint16_t FloatToHalfBits(float val) {
    if (!std::isfinite(val) || val <= 0.0f) return 0u;
    if (val >= 65504.0f) return 0x7BFFu;
    uint32_t bits = 0u;
    std::memcpy(&bits, &val, sizeof(float));
    uint32_t exp = (bits >> 23u) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp < 103u) {
        return 0u;
    }
    if (exp < 113u) {
        uint32_t sig = 0x800000u | mant;
        uint32_t shift = 113u - exp + 13u;
        uint32_t halfMant = sig >> shift;
        uint32_t rem = sig & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (halfMant & 1u) != 0u)) {
            ++halfMant;
        }
        return static_cast<uint16_t>(halfMant);
    }
    uint32_t halfExp = exp - 112u;
    uint32_t halfMant = mant >> 13u;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (halfMant & 1u) != 0u)) {
        ++halfMant;
        if (halfMant >= 0x400u) {
            halfMant = 0u;
            ++halfExp;
        }
    }
    if (halfExp >= 31u) return 0x7BFFu;
    return static_cast<uint16_t>((halfExp << 10u) | halfMant);
}

Mat4f OrthonormalizeUpper3x3(const Mat4f& src) {
    Vec3f c0(src(0, 0), src(1, 0), src(2, 0));
    Vec3f c1(src(0, 1), src(1, 1), src(2, 1));
    Vec3f c2(src(0, 2), src(1, 2), src(2, 2));

    if (LengthSquared(c0) > 1e-12f) {
        c0 = Normalize(c0);
    } else {
        c0 = Vec3f(1.0f, 0.0f, 0.0f);
    }
    c1 = c1 - Dot(c1, c0) * c0;
    if (LengthSquared(c1) > 1e-12f) {
        c1 = Normalize(c1);
    } else {
        Vec3f fallback =
            (std::fabs(c0.y) < 0.9f) ? Vec3f(0.0f, 1.0f, 0.0f) : Vec3f(1.0f, 0.0f, 0.0f);
        c1 = Normalize(Cross(c0, fallback));
    }
    Vec3f c2Ortho = c2 - Dot(c2, c0) * c0 - Dot(c2, c1) * c1;
    if (LengthSquared(c2Ortho) > 1e-12f) {
        c2 = Normalize(c2Ortho);
    } else {
        c2 = Normalize(Cross(c0, c1));
    }

    Mat4f out = Mat4f::Identity();
    out(0, 0) = c0.x;
    out(1, 0) = c0.y;
    out(2, 0) = c0.z;
    out(0, 1) = c1.x;
    out(1, 1) = c1.y;
    out(2, 1) = c1.z;
    out(0, 2) = c2.x;
    out(1, 2) = c2.y;
    out(2, 2) = c2.z;
    return out;
}

} // namespace

bool LoadEnvMapFromFile(const std::string& path, HostEnvMap* out) {
    if (out == nullptr) return false;
    std::string ext = LowerExt(path);

    if (ext == ".exr") {
        float* rgba = nullptr;
        int w = 0;
        int h = 0;
        const char* err = nullptr;
        int ret = LoadEXR(&rgba, &w, &h, path.c_str(), &err);
        if (ret != TINYEXR_SUCCESS || rgba == nullptr || w <= 0 || h <= 0) {
            std::fprintf(stderr, "[EnvMap] Failed to load EXR %s: %s\n", path.c_str(),
                         err ? err : "unknown");
            if (err != nullptr) FreeEXRErrorMessage(err);
            return false;
        }
        out->width = static_cast<uint32_t>(w);
        out->height = static_cast<uint32_t>(h);
        size_t count = static_cast<size_t>(w) * h * 4;
        out->rgbaFloat.assign(rgba, rgba + count);
        std::free(rgba);
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(out->rgbaFloat[i]) || out->rgbaFloat[i] < 0.0f) {
                out->rgbaFloat[i] = 0.0f;
            }
        }
        return true;
    }

    if (ext == ".pfm") {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "[EnvMap] Failed to open PFM %s\n", path.c_str());
            return false;
        }
        std::string magic;
        int w = 0;
        int h = 0;
        float scale = 0.0f;
        if (!(ifs >> magic >> w >> h >> scale) || (magic != "PF" && magic != "Pf") || w <= 0 ||
            h <= 0 || scale == 0.0f) {
            std::fprintf(stderr, "[EnvMap] Invalid PFM header in %s\n", path.c_str());
            return false;
        }
        char ws = 0;
        ifs.get(ws);
        const int ch = (magic == "PF") ? 3 : 1;
        const size_t rawCount = static_cast<size_t>(w) * static_cast<size_t>(h) * ch;
        std::vector<uint32_t> rawWords(rawCount);
        ifs.read(reinterpret_cast<char*>(rawWords.data()),
                 static_cast<std::streamsize>(rawCount * sizeof(uint32_t)));
        if (!ifs) {
            std::fprintf(stderr, "[EnvMap] Truncated PFM pixel data in %s\n", path.c_str());
            return false;
        }
        const bool bigEndian = (scale > 0.0f);
        const float absScale = std::fabs(scale);
        out->width = static_cast<uint32_t>(w);
        out->height = static_cast<uint32_t>(h);
        out->rgbaFloat.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
        auto readPfmFloat = [&](uint32_t word) -> float {
            if (bigEndian) {
                word = ((word & 0xFF000000u) >> 24u) | ((word & 0x00FF0000u) >> 8u) |
                       ((word & 0x0000FF00u) << 8u) | ((word & 0x000000FFu) << 24u);
            }
            float v = 0.0f;
            std::memcpy(&v, &word, sizeof(float));
            v *= absScale;
            return (std::isfinite(v) && v > 0.0f) ? v : 0.0f;
        };
        for (int y = 0; y < h; ++y) {
            // PFM stores scanlines bottom-to-top; HostEnvMap expects top-to-bottom
            int dstY = h - 1 - y;
            for (int x = 0; x < w; ++x) {
                size_t srcBase =
                    (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * ch;
                size_t dstBase =
                    (static_cast<size_t>(dstY) * static_cast<size_t>(w) + static_cast<size_t>(x)) *
                    4u;
                float r = readPfmFloat(rawWords[srcBase]);
                float g = (ch == 3) ? readPfmFloat(rawWords[srcBase + 1u]) : r;
                float b = (ch == 3) ? readPfmFloat(rawWords[srcBase + 2u]) : r;
                out->rgbaFloat[dstBase + 0u] = r;
                out->rgbaFloat[dstBase + 1u] = g;
                out->rgbaFloat[dstBase + 2u] = b;
                out->rgbaFloat[dstBase + 3u] = 1.0f;
            }
        }
        return true;
    }

    // Radiance .hdr (or fallback via stbi_loadf)
    int w = 0;
    int h = 0;
    int comp = 0;
    stbi_set_flip_vertically_on_load(0);
    float* data = stbi_loadf(path.c_str(), &w, &h, &comp, 4);
    if (data == nullptr || w <= 0 || h <= 0) {
        std::fprintf(stderr, "[EnvMap] Failed to load HDR %s: %s\n", path.c_str(),
                     stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        if (data != nullptr) stbi_image_free(data);
        return false;
    }
    out->width = static_cast<uint32_t>(w);
    out->height = static_cast<uint32_t>(h);
    size_t count = static_cast<size_t>(w) * h * 4;
    out->rgbaFloat.assign(data, data + count);
    stbi_image_free(data);
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(out->rgbaFloat[i]) || out->rgbaFloat[i] < 0.0f) {
            out->rgbaFloat[i] = 0.0f;
        }
    }
    return true;
}

EnvMapResource::~EnvMapResource() {
    Clear();
}

void EnvMapResource::Clear() {
    if (texObj_ != 0) {
        CUDA_CHECK(cudaDestroyTextureObject(texObj_));
        texObj_ = 0;
    }
    if (cuArray_ != nullptr) {
        CUDA_CHECK(cudaFreeArray(cuArray_));
        cuArray_ = nullptr;
    }
    dAliasTable_.Free();
    aliasTable_.clear();
    width_ = 0u;
    height_ = 0u;
    sampleW_ = 0u;
    sampleH_ = 0u;
    vramBytes_ = 0u;
    usingHalf4_ = false;
    unscaledFluxIntegral_ = 0.0f;
    valid_ = false;
}

void EnvMapResource::UpdateWorldToLight() {
    Mat4f composed = baseLightToWorld_ * Mat4f::Rotate(rotDeg_, Vec3f(0.0f, 1.0f, 0.0f));
    for (int r = 0; r < 3; ++r) {
        worldToLight_[r * 4 + 0] = composed(0, r);
        worldToLight_[r * 4 + 1] = composed(1, r);
        worldToLight_[r * 4 + 2] = composed(2, r);
        worldToLight_[r * 4 + 3] = 0.0f;
    }
}

void EnvMapResource::SetRotationDeg(float rotDeg) {
    rotDeg_ = rotDeg;
    UpdateWorldToLight();
}

void EnvMapResource::BuildAndUpload(const HostEnvMap& env, float intensity, float rotDeg,
                                    Vec3f tint, const Mat4f* lightToWorld) {
    Clear();
    if (env.width == 0u || env.height == 0u ||
        env.rgbaFloat.size() < static_cast<size_t>(env.width) * env.height * 4u) {
        return;
    }

    width_ = env.width;
    height_ = env.height;
    sampleW_ = std::min(width_, 1024u);
    sampleH_ = std::min(height_, 512u);
    intensity_ = intensity;
    rotDeg_ = rotDeg;
    baseTint_ = Vec3f(std::max(0.0f, tint.x), std::max(0.0f, tint.y), std::max(0.0f, tint.z));
    baseLightToWorld_ =
        (lightToWorld != nullptr) ? OrthonormalizeUpper3x3(*lightToWorld) : Mat4f::Identity();
    UpdateWorldToLight();

    // Compute exact integrated spherical radiant flux (with baseTint_) and max channel value
    double fluxSum = 0.0;
    float maxChannel = 0.0f;
    for (uint32_t y = 0u; y < height_; ++y) {
        float theta = (static_cast<float>(y) + 0.5f) / static_cast<float>(height_) * kPi;
        float sinTheta = std::max(1e-4f, std::sin(theta));
        double rowSum = 0.0;
        for (uint32_t x = 0u; x < width_; ++x) {
            size_t idx = (static_cast<size_t>(y) * width_ + x) * 4u;
            float r = std::isfinite(env.rgbaFloat[idx + 0u])
                          ? std::max(0.0f, env.rgbaFloat[idx + 0u])
                          : 0.0f;
            float g = std::isfinite(env.rgbaFloat[idx + 1u])
                          ? std::max(0.0f, env.rgbaFloat[idx + 1u])
                          : 0.0f;
            float b = std::isfinite(env.rgbaFloat[idx + 2u])
                          ? std::max(0.0f, env.rgbaFloat[idx + 2u])
                          : 0.0f;
            maxChannel = std::max(maxChannel, std::max(r, std::max(g, b)));
            float rawLum = std::max(0.0f, Luminance(Vec3f(r, g, b) * baseTint_));
            rowSum += static_cast<double>(rawLum) * static_cast<double>(sinTheta);
        }
        fluxSum += rowSum / static_cast<double>(width_);
    }
    unscaledFluxIntegral_ =
        static_cast<float>((2.0 * kPi * kPi / static_cast<double>(height_)) * fluxSum);

    // Build unbiased box-averaged O(1) Vose Alias Table on capped (sampleW_ x sampleH_) grid
    const uint32_t nCells = sampleW_ * sampleH_;
    std::vector<float> weights(nCells, 0.0f);
    double totalWeight = 0.0;
    for (uint32_t iy = 0u; iy < sampleH_; ++iy) {
        uint32_t ty0 = static_cast<uint32_t>((static_cast<uint64_t>(iy) * height_) / sampleH_);
        uint32_t ty1 = static_cast<uint32_t>((static_cast<uint64_t>(iy + 1u) * height_) / sampleH_);
        if (ty1 <= ty0) ty1 = std::min(height_, ty0 + 1u);

        for (uint32_t ix = 0u; ix < sampleW_; ++ix) {
            uint32_t tx0 = static_cast<uint32_t>((static_cast<uint64_t>(ix) * width_) / sampleW_);
            uint32_t tx1 =
                static_cast<uint32_t>((static_cast<uint64_t>(ix + 1u) * width_) / sampleW_);
            if (tx1 <= tx0) tx1 = std::min(width_, tx0 + 1u);

            double cellSum = 0.0;
            uint32_t cellCount = 0u;
            for (uint32_t ty = ty0; ty < ty1; ++ty) {
                float theta = (static_cast<float>(ty) + 0.5f) / static_cast<float>(height_) * kPi;
                float sinTheta = std::max(1e-4f, std::sin(theta));
                for (uint32_t tx = tx0; tx < tx1; ++tx) {
                    size_t idx = (static_cast<size_t>(ty) * width_ + tx) * 4u;
                    float r = std::max(0.0f, env.rgbaFloat[idx + 0u]);
                    float g = std::max(0.0f, env.rgbaFloat[idx + 1u]);
                    float b = std::max(0.0f, env.rgbaFloat[idx + 2u]);
                    float rawLum = std::max(0.0f, Luminance(Vec3f(r, g, b) * baseTint_));
                    cellSum += static_cast<double>(rawLum) * static_cast<double>(sinTheta);
                    ++cellCount;
                }
            }
            float avg = (cellCount > 0u)
                            ? static_cast<float>(cellSum / static_cast<double>(cellCount))
                            : 0.0f;
            weights[iy * sampleW_ + ix] = avg;
            totalWeight += static_cast<double>(avg);
        }
    }

    if (totalWeight > 0.0) {
        const float floorW = static_cast<float>(1e-6 * (totalWeight / static_cast<double>(nCells)));
        for (float& w : weights) {
            if (w < floorW) w = floorW;
        }
    }

    BuildAliasTable(weights, &aliasTable_);
    dAliasTable_.Upload(aliasTable_);

    // Use IEEE FP16 half4 texture for >2K env maps when max channel fits in FP16 range
    const uint64_t texelCount = static_cast<uint64_t>(width_) * static_cast<uint64_t>(height_);
    usingHalf4_ = (texelCount > 2048ull * 1024ull) && (maxChannel <= 65000.0f);
    size_t texBytes = 0u;
    if (usingHalf4_) {
        std::vector<uint16_t> halfRgba(static_cast<size_t>(texelCount) * 4u);
        for (size_t i = 0u; i < halfRgba.size(); ++i) {
            halfRgba[i] = FloatToHalfBits(env.rgbaFloat[i]);
        }
        cudaChannelFormatDesc channelDesc = cudaCreateChannelDescHalf4();
        CUDA_CHECK(cudaMallocArray(&cuArray_, &channelDesc, width_, height_));
        const size_t rowBytes = static_cast<size_t>(width_) * sizeof(uint16_t) * 4u;
        CUDA_CHECK(cudaMemcpy2DToArray(cuArray_, 0, 0, halfRgba.data(), rowBytes, rowBytes, height_,
                                       cudaMemcpyHostToDevice));
        texBytes = static_cast<size_t>(texelCount) * sizeof(uint16_t) * 4u;
    } else {
        cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float4>();
        CUDA_CHECK(cudaMallocArray(&cuArray_, &channelDesc, width_, height_));
        const size_t rowBytes = static_cast<size_t>(width_) * sizeof(float4);
        CUDA_CHECK(cudaMemcpy2DToArray(cuArray_, 0, 0, env.rgbaFloat.data(), rowBytes, rowBytes,
                                       height_, cudaMemcpyHostToDevice));
        texBytes = static_cast<size_t>(texelCount) * sizeof(float4);
    }

    cudaResourceDesc resDesc{};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = cuArray_;

    cudaTextureDesc texDesc{};
    texDesc.addressMode[0] = cudaAddressModeWrap;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModeLinear;
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = 1;

    CUDA_CHECK(cudaCreateTextureObject(&texObj_, &resDesc, &texDesc, nullptr));
    vramBytes_ = texBytes + aliasTable_.size() * sizeof(AliasEntry);
    valid_ = true;
}

DeviceEnvMapView EnvMapResource::View() const {
    DeviceEnvMapView v;
    v.texObj = texObj_;
    v.aliasTable = dAliasTable_.Data();
    v.sampleW = sampleW_;
    v.sampleH = sampleH_;
    v.tint = EffectiveTint();
    for (int i = 0; i < 12; ++i) {
        v.worldToLight[i] = worldToLight_[i];
    }
    v.valid = valid_;
    return v;
}

GpuInfiniteLight EnvMapResource::ToGpuInfiniteLight(float selectionPmf, float sceneRadius,
                                                    uint32_t flags) const {
    GpuInfiniteLight il{};
    il.texObj = texObj_;
    il.aliasTable = dAliasTable_.Data();
    il.sampleW = sampleW_;
    il.sampleH = sampleH_;
    il.tint = EffectiveTint();
    il.selectionPmf = selectionPmf;
    for (int i = 0; i < 12; ++i) {
        il.worldToLight[i] = worldToLight_[i];
    }
    il.flags = flags;
    il.skyIntensity = 1.0f;
    il.power = TotalFlux(sceneRadius);
    return il;
}

} // namespace pbrt
