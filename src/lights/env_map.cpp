#include "lights/env_map.hpp"

#include "core/cuda_check.cuh"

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
    dMarginalCdf_.Free();
    dCondCdf_.Free();
    marginalCdf_.clear();
    condCdf_.clear();
    width_ = 0;
    height_ = 0;
    valid_ = false;
}

void EnvMapResource::BuildAndUpload(const HostEnvMap& env, float intensity, float rotDeg) {
    Clear();
    if (env.width == 0 || env.height == 0 ||
        env.rgbaFloat.size() < static_cast<size_t>(env.width) * env.height * 4) {
        return;
    }

    width_ = env.width;
    height_ = env.height;
    intensity_ = intensity;
    rotRad_ = Radians(rotDeg);

    // Build sin(theta)-weighted 2D CDF for piecewise-constant importance sampling
    marginalCdf_.assign(static_cast<size_t>(height_) + 1, 0.0f);
    condCdf_.assign(static_cast<size_t>(height_) * (width_ + 1), 0.0f);

    double marginalSum = 0.0;
    for (uint32_t y = 0; y < height_; ++y) {
        float theta = (static_cast<float>(y) + 0.5f) / static_cast<float>(height_) * kPi;
        float sinTheta = std::max(1e-4f, sinf(theta));

        float* rowCdf = condCdf_.data() + static_cast<size_t>(y) * (width_ + 1);
        rowCdf[0] = 0.0f;
        double rowSum = 0.0;
        for (uint32_t x = 0; x < width_; ++x) {
            size_t idx = (static_cast<size_t>(y) * width_ + x) * 4;
            Vec3f c(env.rgbaFloat[idx + 0], env.rgbaFloat[idx + 1], env.rgbaFloat[idx + 2]);
            float lum = std::max(1e-5f, Luminance(c));
            rowSum += static_cast<double>(lum) * static_cast<double>(sinTheta);
            rowCdf[x + 1] = static_cast<float>(rowSum);
        }

        if (rowSum > 0.0) {
            double invRow = 1.0 / rowSum;
            for (uint32_t x = 1; x <= width_; ++x) {
                rowCdf[x] = static_cast<float>(static_cast<double>(rowCdf[x]) * invRow);
            }
        } else {
            for (uint32_t x = 1; x <= width_; ++x) {
                rowCdf[x] = static_cast<float>(x) / static_cast<float>(width_);
            }
        }
        rowCdf[width_] = 1.0f;

        marginalSum += rowSum / static_cast<double>(width_);
        marginalCdf_[y + 1] = static_cast<float>(marginalSum);
    }

    if (marginalSum > 0.0) {
        double invMarg = 1.0 / marginalSum;
        for (uint32_t y = 1; y <= height_; ++y) {
            marginalCdf_[y] = static_cast<float>(static_cast<double>(marginalCdf_[y]) * invMarg);
        }
    } else {
        for (uint32_t y = 1; y <= height_; ++y) {
            marginalCdf_[y] = static_cast<float>(y) / static_cast<float>(height_);
        }
    }
    marginalCdf_[height_] = 1.0f;

    dMarginalCdf_.Upload(marginalCdf_);
    dCondCdf_.Upload(condCdf_);

    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float4>();
    CUDA_CHECK(cudaMallocArray(&cuArray_, &channelDesc, width_, height_));
    const size_t rowBytes = static_cast<size_t>(width_) * sizeof(float4);
    CUDA_CHECK(cudaMemcpy2DToArray(cuArray_, 0, 0, env.rgbaFloat.data(), rowBytes, rowBytes,
                                   height_, cudaMemcpyHostToDevice));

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
    valid_ = true;
}

DeviceEnvMapView EnvMapResource::View() const {
    DeviceEnvMapView v;
    v.texObj = texObj_;
    v.marginalCdf = dMarginalCdf_.Data();
    v.condCdf = dCondCdf_.Data();
    v.width = width_;
    v.height = height_;
    v.intensity = intensity_;
    v.rotRad = rotRad_;
    v.valid = valid_;
    return v;
}

} // namespace pbrt
