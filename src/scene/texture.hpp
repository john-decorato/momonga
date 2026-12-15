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
    kMirror = 4,
};

enum class TextureFilter : uint8_t {
    kLinear = 0,
    kPoint = 1,
};

enum class TextureMipMode : uint8_t {
    kStandard = 0,
    kPremultipliedAlpha = 1,
    kNormalToksvig = 2,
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
    kBC4S = 12,
    kBC5S = 13,
    kBC6H_SF16 = 14,
};

struct HostUdimGrid {
    int32_t uMin = 0;
    int32_t vMin = 0;
    uint32_t uCount = 0u;
    uint32_t vCount = 0u;
    std::vector<int32_t> tileTexIds;
    bool Active() const { return uCount > 0u && vCount > 0u && !tileTexIds.empty(); }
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
    TextureFilter filter = TextureFilter::kLinear;
    TextureMipMode mipMode = TextureMipMode::kStandard;
    bool isSRGB = false;
    bool isHDR = false;
    bool isCubemap = false;
    uint32_t arrayLayers = 1u;
    CompressedTexFormat bcFormat = CompressedTexFormat::kNone;
    std::vector<uint8_t> rgba8;    // 4 bytes per pixel (LDR RGBA)
    std::vector<float> rgbaLinear; // 4 floats per pixel (HDR/baked linear RGBA)
    std::vector<float> rLinear;    // 1 float per pixel (1-channel linear scalar profile)
    std::vector<uint8_t> bcData;   // Block-compressed DDS/KTX2 payload (layer-major mip 0..N-1)
    std::vector<CompressedMipSlice> bcMips;
    HostUdimGrid udim;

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
    bool Valid() const {
        return HasRLinear() || HasRgbaLinear() || HasRgba8() || HasCompressed() || udim.Active();
    }
    Vec4f FetchLinearTexel(uint32_t x, uint32_t y) const;
    Vec4f FetchLayerTexel(uint32_t layer, uint32_t x, uint32_t y) const;
    Vec4f SampleBilinear(Vec2f uv, const Vec4f& fallback = {1.0f, 1.0f, 1.0f, 1.0f}) const;
    Vec4f SampleCubemap(const Vec3f& dir) const;
    void EnsureRgbaLinear();
};

inline constexpr uint32_t kTexMetaFlagToksvig = 1u << 0u;
inline constexpr uint32_t kTexMetaFlagSignedNormal = 1u << 1u;

struct alignas(16) GpuTexMeta {
    int32_t udimSetIdx = -1;
    uint32_t flags = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(GpuTexMeta) == 16u && alignof(GpuTexMeta) == 16u,
              "GpuTexMeta must be 16 bytes and 16-byte aligned");

struct alignas(16) GpuUdimSet {
    int32_t uMin = 0;
    int32_t vMin = 0;
    uint32_t uCount = 0u;
    uint32_t vCount = 0u;
    uint32_t tileOffset = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(GpuUdimSet) == 32u && alignof(GpuUdimSet) == 16u,
              "GpuUdimSet must be 32 bytes and 16-byte aligned");

struct alignas(16) GpuTextureExtResources {
    const GpuTexMeta* texMeta = nullptr;
    const GpuUdimSet* udimSets = nullptr;
    const int32_t* udimTileTexIds = nullptr;
    uint32_t texMetaCount = 0u;
    uint32_t udimSetCount = 0u;
    uint32_t udimTileCount = 0u;
    uint32_t hasUdim = 0u;
    uint32_t hasToksvig = 0u;
    uint32_t pad0 = 0u;
};
static_assert(sizeof(GpuTextureExtResources) == 48u && alignof(GpuTextureExtResources) == 16u,
              "GpuTextureExtResources must be 48 bytes and 16-byte aligned");

PBRT_HD bool ResolveUdimGridCoords(int32_t uMin, int32_t vMin, uint32_t uCount, uint32_t vCount,
                                   float u, float v, uint32_t* outLocalIdx, float* outLocalU,
                                   float* outLocalV) {
    if (!isfinite(u) || !isfinite(v) || uCount == 0u || vCount == 0u) {
        return false;
    }
    int32_t uTile = static_cast<int32_t>(floorf(u));
    int32_t vTile = static_cast<int32_t>(floorf(v));
    if (uTile == uMin + static_cast<int32_t>(uCount) && u == static_cast<float>(uTile)) {
        --uTile;
    }
    if (vTile == vMin + static_cast<int32_t>(vCount) && v == static_cast<float>(vTile)) {
        --vTile;
    }
    const int32_t du = uTile - uMin;
    const int32_t dv = vTile - vMin;
    if (du < 0 || dv < 0 || static_cast<uint32_t>(du) >= uCount ||
        static_cast<uint32_t>(dv) >= vCount) {
        return false;
    }
    *outLocalIdx = static_cast<uint32_t>(dv) * uCount + static_cast<uint32_t>(du);
    *outLocalU = u - static_cast<float>(uTile);
    *outLocalV = v - static_cast<float>(vTile);
    return true;
}

bool IsUdimTexturePattern(const std::string& path);
int32_t LoadUdimTextureFromPattern(const std::string& patternPath, bool isSRGB,
                                   std::vector<HostTexture>* outTextures,
                                   TextureWrap wrapU = TextureWrap::kClamp,
                                   TextureWrap wrapV = TextureWrap::kSameAsU,
                                   TextureFilter filter = TextureFilter::kLinear,
                                   TextureMipMode mipMode = TextureMipMode::kStandard);
int32_t ResolveUdimTile(const HostUdimGrid& grid, Vec2f* uvInOut);
Vec4f SampleSceneTextureBilinear(const std::vector<HostTexture>& textures, int32_t texId, Vec2f uv,
                                 const Vec4f& fallback = {1.0f, 1.0f, 1.0f, 1.0f});

bool LoadFloatImageFromFile(const std::string& path, uint32_t* outWidth, uint32_t* outHeight,
                            std::vector<float>* outRgba, bool clampNegative = false);
bool LoadTextureFromFile(const std::string& path, bool isSRGB, HostTexture* out);
bool LoadTextureFromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB, HostTexture* out);
HostTexture MakeCheckerTexture(uint32_t width, uint32_t height, const Vec3f& colorA,
                               const Vec3f& colorB, float repeatU, float repeatV);

class ScopedTextureWarningCollector {
public:
    explicit ScopedTextureWarningCollector(std::vector<std::string>* outWarnings);
    ~ScopedTextureWarningCollector();

    ScopedTextureWarningCollector(const ScopedTextureWarningCollector&) = delete;
    ScopedTextureWarningCollector& operator=(const ScopedTextureWarningCollector&) = delete;

private:
    std::vector<std::string>* prev_ = nullptr;
};

struct SceneTextureKey {
    std::string canonicalId;
    bool isSRGB = false;
    TextureWrap wrapU = TextureWrap::kRepeat;
    TextureWrap wrapV = TextureWrap::kRepeat;
    TextureFilter filter = TextureFilter::kLinear;
    TextureMipMode mipMode = TextureMipMode::kStandard;

    bool operator==(const SceneTextureKey& rhs) const {
        return canonicalId == rhs.canonicalId && isSRGB == rhs.isSRGB && wrapU == rhs.wrapU &&
               wrapV == rhs.wrapV && filter == rhs.filter && mipMode == rhs.mipMode;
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
                         TextureWrap wrapV = TextureWrap::kSameAsU,
                         TextureFilter filter = TextureFilter::kLinear,
                         TextureMipMode mipMode = TextureMipMode::kStandard);

    int32_t LoadFromMemory(const uint8_t* bytes, size_t byteLen, bool isSRGB,
                           std::vector<HostTexture>* outTextures,
                           TextureWrap wrapU = TextureWrap::kRepeat,
                           TextureWrap wrapV = TextureWrap::kSameAsU,
                           TextureFilter filter = TextureFilter::kLinear,
                           TextureMipMode mipMode = TextureMipMode::kStandard);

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
    const GpuTextureExtResources* DeviceTexExtResources() const {
        return hasTexExtRes_ ? dTexExtRes_.Data() : nullptr;
    }
    uint32_t Count() const { return static_cast<uint32_t>(texObjects_.size()); }
    size_t TotalVramBytes() const { return totalVramBytes_; }

private:
    std::vector<cudaArray_t> arrays_;
    std::vector<cudaMipmappedArray_t> mipArrays_;
    std::vector<cudaTextureObject_t> texObjects_;
    DeviceBuffer<cudaTextureObject_t> dTextures_;
    DeviceBuffer<float> dTextureDims_;
    DeviceBuffer<GpuTexMeta> dTexMeta_;
    DeviceBuffer<GpuUdimSet> dUdimSets_;
    DeviceBuffer<int32_t> dUdimTileTexIds_;
    DeviceBuffer<GpuTextureExtResources> dTexExtRes_;
    bool hasTexExtRes_ = false;
    size_t totalVramBytes_ = 0;
};

} // namespace pbrt
