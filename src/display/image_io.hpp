#pragma once

#include "color/color_spaces.cuh"
#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "core/enum_descriptors.hpp"
#include "core/math.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace pbrt {

struct CameraParams;
struct FilmBuffer;

enum class ExrCompression : uint32_t {
    kNone = 0u,
    kRle = 1u,
    kZips = 2u,
    kZip = 3u,
    kPiz = 4u,
    kDwaa = 5u,
};

enum class ExrPixelType : uint32_t {
    kFloat = 0u,
    kHalf = 1u,
};

inline constexpr std::array<EnumDescriptor<ExrCompression, 2>, 6> kExrCompressionDescriptors = {{
    {ExrCompression::kNone, "none", "Uncompressed", {"raw", "uncompressed"}},
    {ExrCompression::kRle, "rle", "RLE", {}},
    {ExrCompression::kZips, "zips", "ZIPS (1-line ZIP)", {}},
    {ExrCompression::kZip, "zip", "ZIP (16-line)", {}},
    {ExrCompression::kPiz, "piz", "PIZ (Wavelet)", {}},
    {ExrCompression::kDwaa, "dwaa", "DWAA (Lossy DCT)", {}},
}};

inline constexpr std::array<EnumDescriptor<ExrPixelType, 2>, 2> kExrPixelTypeDescriptors = {{
    {ExrPixelType::kFloat, "float", "32-bit Float", {"fp32", "32"}},
    {ExrPixelType::kHalf, "half", "16-bit Half", {"fp16", "16"}},
}};

struct ExrWriteOptions {
    ExrCompression compression = ExrCompression::kZip;
    ExrPixelType pixelType = ExrPixelType::kFloat;
    float dwaCompressionLevel = 45.0f;
    bool multilayer = false;
    bool bakeBloom = false;
    bool includeAlpha = false;
    ColorSpace colorSpace = ColorSpace::kLinearSRGB;
};

struct ExrMetadata {
    std::string software = "Momonga Wavefront Path Tracer";
    std::string sceneName;
    std::string integrator;
    std::string backend;
    std::string denoiser;
    std::string tonemap;
    std::string colorSpace;
    uint32_t spp = 0u;
    int maxDepth = 0;
    float renderTimeMs = 0.0f;
    float exposure = 0.0f;
    float bloomStrength = 0.0f;
    bool bloomBaked = false;
    bool hasCamera = false;
    Point3f cameraPos{0.0f, 0.0f, 0.0f};
    Point3f cameraLookAt{0.0f, 0.0f, -1.0f};
    Vec3f cameraUp{0.0f, 1.0f, 0.0f};
    float cameraFovDeg = 45.0f;
    float cameraFocalDistance = 0.0f;
    float cameraLensRadius = 0.0f;
    float cameraShutterOpen = 0.0f;
    float cameraShutterClose = 0.0f;
    float worldToCamera[16]{};
    float worldToNDC[16]{};
    bool hasChromaticities = false;
    ColorSpaceChromaticities chromaticities{};
};

struct ExrLayer {
    std::string prefix; // e.g. "" for beauty, "albedo", "normal", "depth"
    const float* data = nullptr;
    uint32_t channels = 3u;
    bool forceFloat32 = false;
};

struct ExrStringAttr {
    std::string name;
    std::string value;
};

struct ExrReadInfo {
    uint32_t width = 0u;
    uint32_t height = 0u;
    ExrCompression compression = ExrCompression::kNone;
    int rawCompression = 0;
    std::vector<std::string> channelNames;
    std::unordered_map<std::string, ExrPixelType> channelPixelTypes;
    std::unordered_map<std::string, std::vector<float>> channels;
    std::unordered_map<std::string, std::string> stringAttrs;
    std::unordered_map<std::string, float> floatAttrs;
    std::unordered_map<std::string, int32_t> intAttrs;
    std::unordered_map<std::string, Vec3f> v3fAttrs;
    std::unordered_map<std::string, std::array<float, 16>> m44fAttrs;
    bool hasChromaticities = false;
    ColorSpaceChromaticities chromaticities{};
};

bool SavePNG(const std::string& path, uint32_t width, uint32_t height, const uint8_t* rgba8);
bool SavePNG16(const std::string& path, uint32_t width, uint32_t height, const uint16_t* rgba16);
bool SaveJPEG(const std::string& path, uint32_t width, uint32_t height, const uint8_t* rgba8,
              int quality = 92);
bool SavePFM(const std::string& path, uint32_t width, uint32_t height, const float* rgbFloat);
bool SaveRadianceHDR(const std::string& path, uint32_t width, uint32_t height,
                     const float* rgbFloat);

bool SaveEXR(const std::string& path, uint32_t width, uint32_t height, const float* rgbFloat);
bool SaveMultiLayerEXR(const std::string& path, uint32_t width, uint32_t height,
                       const std::vector<ExrLayer>& layers,
                       const std::vector<ExrStringAttr>& stringAttrs, const ExrWriteOptions& opts,
                       const ExrMetadata* metadata = nullptr);
bool SaveMultiLayerEXR(const std::string& path, uint32_t width, uint32_t height,
                       const std::vector<ExrLayer>& layers,
                       const std::vector<ExrStringAttr>& stringAttrs = {});
bool ReadExrFile(const std::string& path, ExrReadInfo* outInfo, std::string* outErr = nullptr);
bool ReadExrFromMemory(const uint8_t* bytes, size_t byteLen, ExrReadInfo* outInfo,
                       std::string* outErr = nullptr);

ExrMetadata BuildExrMetadata(const CameraParams& cam, uint32_t width, uint32_t height,
                             const std::string& sceneName, const std::string& integrator,
                             const std::string& backend, const std::string& denoiser,
                             const std::string& tonemap, ColorSpace outputColorSpace, uint32_t spp,
                             int maxDepth, float renderTimeMs, float exposure, float bloomStrength,
                             bool bloomBaked);

void ApplyColorSpaceMatrixInPlace(float* rgbData, size_t pixelCount, ColorSpace targetSpace);

bool ExportFilmExr(const std::string& path, const FilmBuffer& film, uint32_t width, uint32_t height,
                   bool useDenoised, bool multilayer, cudaStream_t stream = nullptr);

bool ExportFilmExrWithBuffers(const std::string& path, const FilmBuffer& film, uint32_t width,
                              uint32_t height, const std::vector<float>& beautyRgb,
                              const std::vector<float>* bloomRgb, const ExrWriteOptions& opts,
                              const ExrMetadata* metadata = nullptr);

template <typename IntegratorT, typename SettingsT>
inline bool ExportFilmPng(const std::string& path, IntegratorT& integrator, uint32_t width,
                          uint32_t height, const SettingsT& settings, bool hasDenoised) {
    if (width == 0u || height == 0u) return false;
    const size_t pixelCount = static_cast<size_t>(width) * height;
    DeviceBuffer<uchar4> deviceRgba(pixelCount);
    integrator.TonemapToRGBA8Async(deviceRgba.Data(), width, height, settings, hasDenoised, false);
    CUDA_CHECK(cudaStreamSynchronize(integrator.Stream()));
    std::vector<uchar4> hostRgba(pixelCount);
    deviceRgba.Download(hostRgba.data(), pixelCount);
    return SavePNG(path, width, height, reinterpret_cast<const uint8_t*>(hostRgba.data()));
}

template <typename IntegratorT, typename SettingsT>
inline bool ExportFilmPng16(const std::string& path, IntegratorT& integrator, uint32_t width,
                            uint32_t height, const SettingsT& settings, bool hasDenoised) {
    if (width == 0u || height == 0u) return false;
    const size_t pixelCount = static_cast<size_t>(width) * height;
    DeviceBuffer<ushort4> deviceRgba16(pixelCount);
    integrator.TonemapToRGBA16Async(deviceRgba16.Data(), width, height, settings, hasDenoised);
    CUDA_CHECK(cudaStreamSynchronize(integrator.Stream()));
    std::vector<ushort4> hostRgba16(pixelCount);
    deviceRgba16.Download(hostRgba16.data(), pixelCount);
    return SavePNG16(path, width, height, reinterpret_cast<const uint16_t*>(hostRgba16.data()));
}

template <typename IntegratorT, typename SettingsT>
inline bool ExportFilmJpeg(const std::string& path, IntegratorT& integrator, uint32_t width,
                           uint32_t height, const SettingsT& settings, bool hasDenoised,
                           int quality = 92) {
    if (width == 0u || height == 0u) return false;
    const size_t pixelCount = static_cast<size_t>(width) * height;
    DeviceBuffer<uchar4> deviceRgba(pixelCount);
    integrator.TonemapToRGBA8Async(deviceRgba.Data(), width, height, settings, hasDenoised, false);
    CUDA_CHECK(cudaStreamSynchronize(integrator.Stream()));
    std::vector<uchar4> hostRgba(pixelCount);
    deviceRgba.Download(hostRgba.data(), pixelCount);
    return SaveJPEG(path, width, height, reinterpret_cast<const uint8_t*>(hostRgba.data()),
                    quality);
}

template <typename IntegratorT, typename SettingsT>
inline bool ExtractLinearFilmAovRgb(IntegratorT& integrator, uint32_t width, uint32_t height,
                                    const SettingsT& settings, bool hasDenoised, bool bakeBloom,
                                    std::vector<float>* outRgb, bool* outIsRadiometric = nullptr) {
    if (width == 0u || height == 0u || outRgb == nullptr) return false;
    using AovT = std::decay_t<decltype(settings.aovMode)>;
    const AovT aov = settings.aovMode;
    const bool useDenoised = (aov == AovT::kDenoised && hasDenoised);
    const bool isRadiometric =
        (aov == AovT::kBeauty || aov == AovT::kDenoised || aov == AovT::kDirect ||
         aov == AovT::kIndirect || aov == AovT::kVolume || aov == AovT::kVolumeScatter);
    if (outIsRadiometric != nullptr) *outIsRadiometric = isRadiometric;

    const size_t pixelCount = static_cast<size_t>(width) * height;
    const size_t rgbCount = pixelCount * 3u;
    outRgb->assign(rgbCount, 0.0f);

    const bool isBeautyOrDenoised = (aov == AovT::kBeauty || aov == AovT::kDenoised);
    if (isBeautyOrDenoised && bakeBloom && settings.bloomStrength > 0.0f) {
        SettingsT bloomSettings = settings;
        bloomSettings.aovMode = useDenoised ? AovT::kDenoised : AovT::kBeauty;
        DeviceBuffer<float> dBaked(rgbCount);
        integrator.BakeBloomToLinearAsync(dBaked, bloomSettings, useDenoised);
        CUDA_CHECK(cudaStreamSynchronize(integrator.Stream()));
        dBaked.Download(outRgb->data(), rgbCount);
        return true;
    }

    CUDA_CHECK(cudaStreamSynchronize(integrator.Stream()));
    const auto& film = integrator.Film();

    auto downloadRgb = [&](const DeviceBuffer<float>& buf) -> bool {
        if (buf.Size() < rgbCount) return false;
        buf.Download(outRgb->data(), rgbCount);
        return true;
    };
    auto downloadScalarToRgb = [&](const DeviceBuffer<float>& buf) -> bool {
        if (buf.Size() < pixelCount) return false;
        std::vector<float> scalar(pixelCount);
        buf.Download(scalar.data(), pixelCount);
        for (size_t i = 0u; i < pixelCount; ++i) {
            const float v = scalar[i];
            (*outRgb)[i * 3u + 0u] = v;
            (*outRgb)[i * 3u + 1u] = v;
            (*outRgb)[i * 3u + 2u] = v;
        }
        return true;
    };

    bool ok = false;
    switch (aov) {
    case AovT::kDenoised:
        ok = useDenoised ? downloadRgb(film.denoisedColor) : downloadRgb(film.linearColor);
        break;
    case AovT::kBeauty:
        ok = downloadRgb(film.linearColor);
        break;
    case AovT::kAlbedo:
        ok = downloadRgb(film.linearAlbedo);
        break;
    case AovT::kNormal:
        ok = downloadRgb(film.linearNormal);
        break;
    case AovT::kWorldPos:
        ok = downloadRgb(film.linearPos);
        break;
    case AovT::kDirect:
        ok = downloadRgb(film.linearDirect);
        break;
    case AovT::kIndirect:
        ok = downloadRgb(film.linearIndirect);
        break;
    case AovT::kVolume:
        ok = downloadRgb(film.linearVolume);
        break;
    case AovT::kVolumeScatter:
        ok = downloadRgb(film.linearVolumeScatter);
        break;
    case AovT::kDepth:
        ok = downloadScalarToRgb(film.linearDepth);
        break;
    case AovT::kRoughness:
        ok = downloadScalarToRgb(film.linearRoughness);
        break;
    case AovT::kMetallic:
        ok = downloadScalarToRgb(film.linearMetallic);
        break;
    case AovT::kObjectId:
        ok = downloadScalarToRgb(film.linearObjectId);
        break;
    case AovT::kAdaptiveError:
        ok = downloadScalarToRgb(film.linearError);
        break;
    case AovT::kAlpha:
        if (film.passBuffers.HasAlpha()) {
            ok = downloadScalarToRgb(film.passBuffers.linearAlpha);
        } else if (film.hitSamples.Size() >= pixelCount && film.pixelSamples.Size() >= pixelCount) {
            std::vector<uint32_t> hits(pixelCount);
            std::vector<uint32_t> smps(pixelCount);
            film.hitSamples.Download(hits.data(), pixelCount);
            film.pixelSamples.Download(smps.data(), pixelCount);
            for (size_t i = 0u; i < pixelCount; ++i) {
                const float a =
                    (smps[i] > 0u)
                        ? std::clamp(static_cast<float>(hits[i]) / static_cast<float>(smps[i]),
                                     0.0f, 1.0f)
                        : 0.0f;
                (*outRgb)[i * 3u + 0u] = a;
                (*outRgb)[i * 3u + 1u] = a;
                (*outRgb)[i * 3u + 2u] = a;
            }
            ok = true;
        }
        break;
    case AovT::kSampleCount:
        if (film.pixelSamples.Size() >= pixelCount) {
            std::vector<uint32_t> smps(pixelCount);
            film.pixelSamples.Download(smps.data(), pixelCount);
            for (size_t i = 0u; i < pixelCount; ++i) {
                const float s = static_cast<float>(smps[i]);
                (*outRgb)[i * 3u + 0u] = s;
                (*outRgb)[i * 3u + 1u] = s;
                (*outRgb)[i * 3u + 2u] = s;
            }
            ok = true;
        }
        break;
    case AovT::kMotionVec:
        if (film.linearMotion.Size() >= pixelCount * 2u) {
            std::vector<float> mot(pixelCount * 2u);
            film.linearMotion.Download(mot.data(), pixelCount * 2u);
            for (size_t i = 0u; i < pixelCount; ++i) {
                (*outRgb)[i * 3u + 0u] = mot[i * 2u + 0u];
                (*outRgb)[i * 3u + 1u] = mot[i * 2u + 1u];
                (*outRgb)[i * 3u + 2u] = 0.0f;
            }
            ok = true;
        }
        break;
    case AovT::kShadowCatcher:
        if (film.passBuffers.HasShadowCatcher()) {
            ok = downloadRgb(film.passBuffers.linearShadowCatcher);
        }
        break;
    default:
        break;
    }

    if (!ok) {
        ok = downloadRgb(film.linearColor);
    }
    return ok;
}

template <typename IntegratorT, typename SettingsT>
inline bool ExportFilmExr(const std::string& path, IntegratorT& integrator, uint32_t width,
                          uint32_t height, const SettingsT& settings, bool hasDenoised,
                          const ExrWriteOptions& opts, const ExrMetadata* metadata = nullptr) {
    if (width == 0u || height == 0u) return false;
    using AovT = std::decay_t<decltype(settings.aovMode)>;
    const size_t pixelCount = static_cast<size_t>(width) * height;
    const size_t rgbCount = pixelCount * 3u;
    const bool useDenoised = (settings.aovMode == AovT::kDenoised && hasDenoised);

    SettingsT bloomSettings = settings;
    bloomSettings.aovMode = useDenoised ? AovT::kDenoised : AovT::kBeauty;

    std::vector<float> beautyRgb(rgbCount, 0.0f);
    std::vector<float> bloomRgb;
    const bool wantBloomLayer = (opts.multilayer && settings.bloomStrength > 0.0f);
    const bool wantBakeBloom = (opts.bakeBloom && settings.bloomStrength > 0.0f);

    if (wantBakeBloom) {
        DeviceBuffer<float> dBaked(rgbCount);
        integrator.BakeBloomToLinearAsync(dBaked, bloomSettings, useDenoised);
        CUDA_CHECK(cudaStreamSynchronize(integrator.Stream()));
        dBaked.Download(beautyRgb.data(), rgbCount);
    } else {
        CUDA_CHECK(cudaStreamSynchronize(integrator.Stream()));
        const auto& srcBuf =
            useDenoised ? integrator.Film().denoisedColor : integrator.Film().linearColor;
        if (srcBuf.Size() < rgbCount) return false;
        srcBuf.Download(beautyRgb.data(), rgbCount);
    }

    if (wantBloomLayer) {
        const float* dBloom = integrator.ComputeBloomAsync(bloomSettings, useDenoised);
        CUDA_CHECK(cudaStreamSynchronize(integrator.Stream()));
        if (dBloom != nullptr) {
            bloomRgb.resize(rgbCount, 0.0f);
            CUDA_CHECK(cudaMemcpy(bloomRgb.data(), dBloom, rgbCount * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            const float bloomScale = settings.bloomStrength * std::exp2(-settings.exposure);
            for (float& v : bloomRgb) {
                v = std::isfinite(v) ? std::max(0.0f, v * bloomScale) : 0.0f;
            }
        }
    }

    ExrWriteOptions effOpts = opts;
    if (settings.transparentBackground || integrator.Film().passBuffers.HasAlpha()) {
        effOpts.includeAlpha = true;
    }

    return ExportFilmExrWithBuffers(path, integrator.Film(), width, height, beautyRgb,
                                    bloomRgb.empty() ? nullptr : &bloomRgb, effOpts, metadata);
}

template <typename IntegratorT, typename SettingsT>
inline bool ExportFilmImage(const std::string& path, IntegratorT& integrator, uint32_t width,
                            uint32_t height, const SettingsT& settings, bool hasDenoised,
                            const ExrWriteOptions& exrOpts, const ExrMetadata* metadata = nullptr,
                            bool png16 = false, int jpegQuality = 92) {
    if (width == 0u || height == 0u || path.empty()) return false;
    const std::string ext = ToLowerAscii(std::filesystem::path(path).extension().string());

    if (ext == ".exr") {
        return ExportFilmExr(path, integrator, width, height, settings, hasDenoised, exrOpts,
                             metadata);
    }
    if (ext == ".jpg" || ext == ".jpeg") {
        return ExportFilmJpeg(path, integrator, width, height, settings, hasDenoised, jpegQuality);
    }
    if (ext == ".pfm" || ext == ".hdr" || ext == ".pic") {
        const size_t pixelCount = static_cast<size_t>(width) * height;
        std::vector<float> linearRgb;
        bool isRadiometric = true;
        if (!ExtractLinearFilmAovRgb(integrator, width, height, settings, hasDenoised,
                                     exrOpts.bakeBloom, &linearRgb, &isRadiometric)) {
            return false;
        }
        if (isRadiometric && exrOpts.colorSpace != ColorSpace::kLinearSRGB) {
            ApplyColorSpaceMatrixInPlace(linearRgb.data(), pixelCount, exrOpts.colorSpace);
        }
        if (ext == ".pfm") {
            return SavePFM(path, width, height, linearRgb.data());
        }
        return SaveRadianceHDR(path, width, height, linearRgb.data());
    }

    if (ext == ".png") {
        if (png16) {
            return ExportFilmPng16(path, integrator, width, height, settings, hasDenoised);
        }
        return ExportFilmPng(path, integrator, width, height, settings, hasDenoised);
    }

    std::fprintf(stderr,
                 "[ImageIO] Unsupported output extension '%s' for '%s' (supported: .png, .jpg, "
                 ".jpeg, .pfm, .hdr, .pic, .exr)\n",
                 ext.c_str(), path.c_str());
    return false;
}

} // namespace pbrt
