#include "lights/env_map.hpp"

#include "core/cuda_check.cuh"
#include "core/io_utils.hpp"
#include "lights/light_bvh_builder.hpp"
#include "scene/texture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace pbrt {

namespace {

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

float SanitizeNonNegative(float v, float fallback = 0.0f) {
    return (std::isfinite(v) && v > 0.0f) ? v : fallback;
}

float EnvRowSinTheta(uint32_t y, uint32_t height) {
    const float theta = (static_cast<float>(y) + 0.5f) / static_cast<float>(height) * kPi;
    return std::max(1e-4f, std::sin(theta));
}

double EnvTexelWeightedLum(const float* rgba, size_t texelIdx, const Vec3f& tint, float sinTheta,
                           float* maxChannel = nullptr) {
    const size_t idx = texelIdx * 4u;
    const float r = SanitizeNonNegative(rgba[idx + 0u]);
    const float g = SanitizeNonNegative(rgba[idx + 1u]);
    const float b = SanitizeNonNegative(rgba[idx + 2u]);
    if (maxChannel != nullptr) {
        *maxChannel = std::max(*maxChannel, std::max(r, std::max(g, b)));
    }
    const float rawLum = std::max(0.0f, Luminance(Vec3f(r, g, b) * tint));
    return static_cast<double>(rawLum) * static_cast<double>(sinTheta);
}

size_t UploadEnvCudaArray(cudaArray_t* outArray, const cudaChannelFormatDesc& channelDesc,
                          const void* srcData, size_t texelBytes, uint32_t width, uint32_t height) {
    CUDA_CHECK(cudaMallocArray(outArray, &channelDesc, width, height));
    const size_t rowBytes = static_cast<size_t>(width) * texelBytes;
    CUDA_CHECK(cudaMemcpy2DToArray(*outArray, 0, 0, srcData, rowBytes, rowBytes, height,
                                   cudaMemcpyHostToDevice));
    return rowBytes * static_cast<size_t>(height);
}

} // namespace

bool LoadEnvMapFromFile(const std::string& path, HostEnvMap* out) {
    if (out == nullptr || path.empty()) return false;
    const std::string ext = LowerExtension(path);
    if (ext == ".dds" || ext == ".ktx2") {
        HostTexture tex;
        if (!LoadTextureFromFile(path, false, &tex)) {
            return false;
        }
        if (tex.isCubemap) {
            const uint32_t eqW = std::max(4u, 4u * tex.width);
            const uint32_t eqH = std::max(2u, 2u * tex.width);
            out->width = eqW;
            out->height = eqH;
            out->rgbaFloat.resize(static_cast<size_t>(eqW) * eqH * 4u);
            for (uint32_t y = 0u; y < eqH; ++y) {
                const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(eqH);
                const float theta = v * kPi;
                const float sinT = std::sin(theta);
                const float cosT = std::cos(theta);
                for (uint32_t x = 0u; x < eqW; ++x) {
                    const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(eqW);
                    const float phi = u * 2.0f * kPi;
                    const Vec3f dir(sinT * std::cos(phi), cosT, sinT * std::sin(phi));
                    const Vec4f c = tex.SampleCubemap(dir);
                    const size_t idx = (static_cast<size_t>(y) * eqW + x) * 4u;
                    out->rgbaFloat[idx + 0u] = SanitizeNonNegative(c.x);
                    out->rgbaFloat[idx + 1u] = SanitizeNonNegative(c.y);
                    out->rgbaFloat[idx + 2u] = SanitizeNonNegative(c.z);
                    out->rgbaFloat[idx + 3u] = SanitizeNonNegative(c.w, 1.0f);
                }
            }
            return true;
        }
        tex.EnsureRgbaLinear();
        if (!tex.HasRgbaLinear()) return false;
        out->width = tex.width;
        out->height = tex.height;
        out->rgbaFloat = std::move(tex.rgbaLinear);
        for (float& val : out->rgbaFloat) {
            val = SanitizeNonNegative(val);
        }
        return true;
    }
    return LoadFloatImageFromFile(path, &out->width, &out->height, &out->rgbaFloat, true);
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
        worldToLight_(r, 0) = composed(0, r);
        worldToLight_(r, 1) = composed(1, r);
        worldToLight_(r, 2) = composed(2, r);
        worldToLight_(r, 3) = 0.0f;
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

    double fluxSum = 0.0;
    float maxChannel = 0.0f;
    for (uint32_t y = 0u; y < height_; ++y) {
        const float sinTheta = EnvRowSinTheta(y, height_);
        double rowSum = 0.0;
        const size_t rowBase = static_cast<size_t>(y) * width_;
        for (uint32_t x = 0u; x < width_; ++x) {
            rowSum += EnvTexelWeightedLum(env.rgbaFloat.data(), rowBase + x, baseTint_, sinTheta,
                                          &maxChannel);
        }
        fluxSum += rowSum / static_cast<double>(width_);
    }
    unscaledFluxIntegral_ =
        static_cast<float>((2.0 * kPi * kPi / static_cast<double>(height_)) * fluxSum);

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
                const float sinTheta = EnvRowSinTheta(ty, height_);
                const size_t rowBase = static_cast<size_t>(ty) * width_;
                for (uint32_t tx = tx0; tx < tx1; ++tx) {
                    cellSum += EnvTexelWeightedLum(env.rgbaFloat.data(), rowBase + tx, baseTint_,
                                                   sinTheta);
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

    const uint64_t texelCount = static_cast<uint64_t>(width_) * static_cast<uint64_t>(height_);
    usingHalf4_ = (texelCount > 2048ull * 1024ull) && (maxChannel <= 65000.0f);
    size_t texBytes = 0u;
    if (usingHalf4_) {
        std::vector<uint16_t> halfRgba(static_cast<size_t>(texelCount) * 4u);
        for (size_t i = 0u; i < halfRgba.size(); ++i) {
            halfRgba[i] = FloatToHalf(Clamp(SanitizeNonNegative(env.rgbaFloat[i]), 0.0f, 65504.0f));
        }
        texBytes = UploadEnvCudaArray(&cuArray_, cudaCreateChannelDescHalf4(), halfRgba.data(),
                                      sizeof(uint16_t) * 4u, width_, height_);
    } else {
        texBytes = UploadEnvCudaArray(&cuArray_, cudaCreateChannelDesc<float4>(),
                                      env.rgbaFloat.data(), sizeof(float4), width_, height_);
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

GpuInfiniteLight EnvMapResource::ToGpuInfiniteLight(float selectionPmf, float sceneRadius,
                                                    uint32_t flags) const {
    GpuInfiniteLight il{};
    il.texObj = texObj_;
    il.aliasTable = dAliasTable_.Data();
    il.sampleW = sampleW_;
    il.sampleH = sampleH_;
    il.tint = EffectiveTint();
    il.selectionPmf = selectionPmf;
    worldToLight_.CopyTo(il.worldToLight);
    il.flags = flags;
    il.skyIntensity = 1.0f;
    il.power = TotalFlux(sceneRadius);
    return il;
}

} // namespace pbrt
