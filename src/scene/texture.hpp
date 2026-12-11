#pragma once

#include "core/device_buffer.cuh"
#include "core/math.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace pbrt {

enum class TextureWrap : uint8_t {
    kRepeat = 0,
    kClamp = 1,
    kBlack = 2,
    kSameAsU = 3,
};

enum class CompressedTexFormat : uint8_t {
    kNone = 0,
    kBC1 = 1,
    kBC1SRGB = 2,
    kBC2 = 3,
    kBC2SRGB = 4,
    kBC3 = 5,
    kBC3SRGB = 6,
    kBC4 = 7,
    kBC5 = 8,
    kBC6H_UF16 = 9,
    kBC7 = 10,
    kBC7SRGB = 11,
};

struct CompressedMipSlice {
    uint32_t width = 0;
    uint32_t height = 0;
    size_t byteOffset = 0;
    size_t byteSize = 0;
};

struct HostTexture {
    uint32_t width = 0;
    uint32_t height = 0;
    TextureWrap wrap = TextureWrap::kRepeat;
    TextureWrap wrapV = TextureWrap::kSameAsU;
    bool isSRGB = false;
    bool isHDR = false;
    CompressedTexFormat bcFormat = CompressedTexFormat::kNone;
    std::vector<uint8_t> rgba8;    // 4 bytes per pixel (LDR RGBA)
    std::vector<float> rgbaLinear; // 4 floats per pixel (HDR/baked linear RGBA)
    std::vector<float> rLinear;    // 1 float per pixel (1-channel linear scalar profile)
    std::vector<uint8_t> bcData;   // Block-compressed DDS payload (mip 0..N-1)
    std::vector<CompressedMipSlice> bcMips;

    bool HasRgba8() const {
        return width > 0 && height > 0 && rgba8.size() >= static_cast<size_t>(width) * height * 4;
    }
    bool HasRgbaLinear() const {
        return width > 0 && height > 0 &&
               rgbaLinear.size() >= static_cast<size_t>(width) * height * 4;
    }
    bool HasRLinear() const {
        return width > 0 && height > 0 && rLinear.size() >= static_cast<size_t>(width) * height;
    }
    bool HasCompressed() const {
        return width > 0 && height > 0 && bcFormat != CompressedTexFormat::kNone &&
               !bcData.empty() && !bcMips.empty();
    }
    bool Valid() const { return HasRLinear() || HasRgbaLinear() || HasRgba8() || HasCompressed(); }
    Vec4f FetchLinearTexel(uint32_t x, uint32_t y) const;
    Vec4f SampleBilinear(Vec2f uv, const Vec4f& fallback = {1.0f, 1.0f, 1.0f, 1.0f}) const;
    void EnsureRgbaLinear();
};

bool LoadFloatImageFromFile(const std::string& path, uint32_t* outWidth, uint32_t* outHeight,
                            std::vector<float>* outRgba, bool clampNegative = false);
bool LoadTextureFromFile(const std::string& path, bool isSRGB, HostTexture* out);
bool LoadTextureFromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB, HostTexture* out);
HostTexture MakeCheckerTexture(uint32_t width, uint32_t height, const Vec3f& colorA,
                               const Vec3f& colorB, float repeatU, float repeatV);

struct SceneTextureKey {
    std::string canonicalId;
    bool isSRGB = false;
    TextureWrap wrapU = TextureWrap::kRepeat;
    TextureWrap wrapV = TextureWrap::kRepeat;

    bool operator==(const SceneTextureKey& rhs) const {
        return canonicalId == rhs.canonicalId && isSRGB == rhs.isSRGB && wrapU == rhs.wrapU &&
               wrapV == rhs.wrapV;
    }
};

struct SceneTextureKeyHash {
    size_t operator()(const SceneTextureKey& k) const;
};

class SceneTextureCache {
public:
    int32_t LoadFromFile(const std::string& path, bool isSRGB,
                         std::vector<HostTexture>* outTextures,
                         TextureWrap wrapU = TextureWrap::kRepeat,
                         TextureWrap wrapV = TextureWrap::kSameAsU);

    int32_t LoadFromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB,
                           std::vector<HostTexture>* outTextures,
                           TextureWrap wrapU = TextureWrap::kRepeat,
                           TextureWrap wrapV = TextureWrap::kSameAsU);

    void Clear() { cache_.clear(); }
    size_t Size() const { return cache_.size(); }

private:
    std::unordered_map<SceneTextureKey, int32_t, SceneTextureKeyHash> cache_;
};

class GpuTextureSet {
public:
    GpuTextureSet() = default;
    ~GpuTextureSet();

    GpuTextureSet(const GpuTextureSet&) = delete;
    GpuTextureSet& operator=(const GpuTextureSet&) = delete;

    void BuildAndUpload(const std::vector<HostTexture>& textures, uint32_t maxTextureDim = 0);
    void Clear();

    const cudaTextureObject_t* DeviceTextures() const { return dTextures_.Data(); }
    const float* DeviceTextureDims() const { return dTextureDims_.Data(); }
    uint32_t Count() const { return static_cast<uint32_t>(texObjects_.size()); }
    size_t TotalVramBytes() const { return totalVramBytes_; }

private:
    std::vector<cudaArray_t> arrays_;
    std::vector<cudaMipmappedArray_t> mipArrays_;
    std::vector<cudaTextureObject_t> texObjects_;
    DeviceBuffer<cudaTextureObject_t> dTextures_;
    DeviceBuffer<float> dTextureDims_;
    size_t totalVramBytes_ = 0;
};

} // namespace pbrt
