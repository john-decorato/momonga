#include "display/image_io.hpp"

#include "color/color_management.hpp"
#include "gpu/lpe.hpp"
#include "gpu/wavefront_queues.cuh"
#include "scene/scene.hpp"

#include <miniz.h>
#include <openexr.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace pbrt {

bool SavePNG(const std::string& path, uint32_t width, uint32_t height, const uint8_t* rgba8) {
    if (rgba8 == nullptr || width == 0u || height == 0u) return false;
    const int stride = static_cast<int>(width) * 4;
    const int ok = stbi_write_png(path.c_str(), static_cast<int>(width), static_cast<int>(height),
                                  4, rgba8, stride);
    if (ok == 0) {
        std::fprintf(stderr, "Failed to write PNG: %s\n", path.c_str());
        return false;
    }
    return true;
}

namespace {

void WriteBeU32(std::ofstream& os, uint32_t v) {
    const uint8_t b[4] = {
        static_cast<uint8_t>((v >> 24u) & 0xFFu),
        static_cast<uint8_t>((v >> 16u) & 0xFFu),
        static_cast<uint8_t>((v >> 8u) & 0xFFu),
        static_cast<uint8_t>(v & 0xFFu),
    };
    os.write(reinterpret_cast<const char*>(b), 4);
}

void WritePngChunk(std::ofstream& os, const char type[4], const uint8_t* data, size_t len) {
    WriteBeU32(os, static_cast<uint32_t>(len));
    os.write(type, 4);
    if (len > 0u && data != nullptr) {
        os.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
    }
    mz_ulong crc = mz_crc32(MZ_CRC32_INIT, reinterpret_cast<const unsigned char*>(type), 4u);
    if (len > 0u && data != nullptr) {
        crc = mz_crc32(crc, data, len);
    }
    WriteBeU32(os, static_cast<uint32_t>(crc));
}

struct ExrChannelEntry {
    std::string name;
    const float* data = nullptr;
    uint32_t stride = 1u;
    uint32_t comp = 0u;
    exr_pixel_type_t pixelType = EXR_PIXEL_FLOAT;
    exr_perceptual_treatment_t perceptual = EXR_PERCEPTUALLY_LOGARITHMIC;
};

struct ExrContextGuard {
    exr_context_t ctxt = nullptr;
    ~ExrContextGuard() {
        if (ctxt != nullptr) {
            exr_finish(&ctxt);
        }
    }
    ExrContextGuard() = default;
    ExrContextGuard(const ExrContextGuard&) = delete;
    ExrContextGuard& operator=(const ExrContextGuard&) = delete;
};

struct ExrErrorCapture {
    std::string lastError;
    const uint8_t* memData = nullptr;
    size_t memSize = 0u;
};

void CaptureExrErrorCb(exr_const_context_t ctxt, exr_result_t, const char* msg) {
    void* ud = nullptr;
    if (ctxt != nullptr && exr_get_user_data(ctxt, &ud) == EXR_ERR_SUCCESS && ud != nullptr) {
        auto* cap = static_cast<ExrErrorCapture*>(ud);
        if (msg != nullptr && cap->lastError.empty()) {
            cap->lastError = msg;
        }
    }
}

int64_t ExrMemSizeCb(exr_const_context_t, void* userdata) {
    const auto* cap = static_cast<const ExrErrorCapture*>(userdata);
    return (cap != nullptr && cap->memData != nullptr) ? static_cast<int64_t>(cap->memSize) : -1;
}

int64_t ExrMemReadCb(exr_const_context_t, void* userdata, void* buffer, uint64_t sz,
                     uint64_t offset, exr_stream_error_func_ptr_t) {
    const auto* cap = static_cast<const ExrErrorCapture*>(userdata);
    if (cap == nullptr || cap->memData == nullptr || buffer == nullptr) return -1;
    if (offset >= cap->memSize) return 0;
    const uint64_t avail = static_cast<uint64_t>(cap->memSize) - offset;
    const uint64_t toCopy = std::min(sz, avail);
    if (toCopy > 0u) {
        std::memcpy(buffer, cap->memData + static_cast<size_t>(offset),
                    static_cast<size_t>(toCopy));
    }
    return static_cast<int64_t>(toCopy);
}

exr_compression_t MapCompressionToCore(ExrCompression c) {
    switch (c) {
    case ExrCompression::kNone:
        return EXR_COMPRESSION_NONE;
    case ExrCompression::kRle:
        return EXR_COMPRESSION_RLE;
    case ExrCompression::kZips:
        return EXR_COMPRESSION_ZIPS;
    case ExrCompression::kZip:
        return EXR_COMPRESSION_ZIP;
    case ExrCompression::kPiz:
        return EXR_COMPRESSION_PIZ;
    case ExrCompression::kDwaa:
        return EXR_COMPRESSION_DWAA;
    }
    return EXR_COMPRESSION_ZIP;
}

ExrCompression MapCompressionFromCore(exr_compression_t c) {
    switch (c) {
    case EXR_COMPRESSION_NONE:
        return ExrCompression::kNone;
    case EXR_COMPRESSION_RLE:
        return ExrCompression::kRle;
    case EXR_COMPRESSION_ZIPS:
        return ExrCompression::kZips;
    case EXR_COMPRESSION_ZIP:
        return ExrCompression::kZip;
    case EXR_COMPRESSION_PIZ:
        return ExrCompression::kPiz;
    case EXR_COMPRESSION_DWAA:
    case EXR_COMPRESSION_DWAB:
        return ExrCompression::kDwaa;
    default:
        return ExrCompression::kNone;
    }
}

bool DownloadFilmFloatBuf(const DeviceBuffer<float>& src, size_t count, std::vector<float>* dst) {
    if (src.Size() < count) return false;
    dst->resize(count);
    src.Download(dst->data(), count);
    return true;
}

void MulMat4x4RowVec(const float a[16], const float b[16], float out[16]) {
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a[r * 4 + k] * b[k * 4 + c];
            }
            out[r * 4 + c] = sum;
        }
    }
}

} // namespace

bool SavePNG16(const std::string& path, uint32_t width, uint32_t height, const uint16_t* rgba16) {
    if (rgba16 == nullptr || width == 0u || height == 0u) return false;

    const size_t rowPayloadBytes = static_cast<size_t>(width) * 4u * 2u;
    const size_t rawSize = static_cast<size_t>(height) * (1u + rowPayloadBytes);
    std::vector<uint8_t> raw(rawSize, 0u);

    constexpr uint8_t kPngScanlineFilterNone = 0u;
    constexpr uint8_t kPngBitDepth16 = 16u;
    constexpr uint8_t kPngColorTypeRgba = 6u;
    constexpr uint8_t kPngCompressionDeflate = 0u;
    constexpr uint8_t kPngFilterMethodAdaptive = 0u;
    constexpr uint8_t kPngInterlaceNone = 0u;

    for (uint32_t y = 0u; y < height; ++y) {
        uint8_t* dstRow = raw.data() + static_cast<size_t>(y) * (1u + rowPayloadBytes);
        dstRow[0] = kPngScanlineFilterNone;
        const uint16_t* srcRow = rgba16 + static_cast<size_t>(y) * width * 4u;
        uint8_t* dst = dstRow + 1u;
        const size_t sampleCount = static_cast<size_t>(width) * 4u;
        for (size_t i = 0u; i < sampleCount; ++i) {
            const uint16_t v = srcRow[i];
            dst[i * 2u + 0u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
            dst[i * 2u + 1u] = static_cast<uint8_t>(v & 0xFFu);
        }
    }

    mz_ulong compLen = mz_compressBound(static_cast<mz_ulong>(raw.size()));
    std::vector<uint8_t> comp(static_cast<size_t>(compLen));
    const int zret = mz_compress2(comp.data(), &compLen, raw.data(),
                                  static_cast<mz_ulong>(raw.size()), MZ_DEFAULT_COMPRESSION);
    if (zret != MZ_OK) {
        std::fprintf(stderr, "Failed to deflate 16-bit PNG %s (miniz err=%d)\n", path.c_str(),
                     zret);
        return false;
    }

    std::ofstream os(path, std::ios::binary);
    if (!os) {
        std::fprintf(stderr, "Failed to open 16-bit PNG for writing: %s\n", path.c_str());
        return false;
    }

    static constexpr uint8_t kPngSig[8] = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    os.write(reinterpret_cast<const char*>(kPngSig), 8);

    uint8_t ihdr[13]{};
    ihdr[0] = static_cast<uint8_t>((width >> 24u) & 0xFFu);
    ihdr[1] = static_cast<uint8_t>((width >> 16u) & 0xFFu);
    ihdr[2] = static_cast<uint8_t>((width >> 8u) & 0xFFu);
    ihdr[3] = static_cast<uint8_t>(width & 0xFFu);
    ihdr[4] = static_cast<uint8_t>((height >> 24u) & 0xFFu);
    ihdr[5] = static_cast<uint8_t>((height >> 16u) & 0xFFu);
    ihdr[6] = static_cast<uint8_t>((height >> 8u) & 0xFFu);
    ihdr[7] = static_cast<uint8_t>(height & 0xFFu);
    ihdr[8] = kPngBitDepth16;
    ihdr[9] = kPngColorTypeRgba;
    ihdr[10] = kPngCompressionDeflate;
    ihdr[11] = kPngFilterMethodAdaptive;
    ihdr[12] = kPngInterlaceNone;
    WritePngChunk(os, "IHDR", ihdr, sizeof(ihdr));
    WritePngChunk(os, "IDAT", comp.data(), static_cast<size_t>(compLen));
    WritePngChunk(os, "IEND", nullptr, 0u);
    return os.good();
}

bool SaveJPEG(const std::string& path, uint32_t width, uint32_t height, const uint8_t* rgba8,
              int quality) {
    if (rgba8 == nullptr || width == 0u || height == 0u) return false;
    const int clampedQuality = std::clamp(quality, 1, 100);
    const size_t pixels = static_cast<size_t>(width) * height;
    std::vector<uint8_t> rgb(pixels * 3u);
    for (size_t i = 0u; i < pixels; ++i) {
        rgb[i * 3u + 0u] = rgba8[i * 4u + 0u];
        rgb[i * 3u + 1u] = rgba8[i * 4u + 1u];
        rgb[i * 3u + 2u] = rgba8[i * 4u + 2u];
    }
    const int ok = stbi_write_jpg(path.c_str(), static_cast<int>(width), static_cast<int>(height),
                                  3, rgb.data(), clampedQuality);
    if (ok == 0) {
        std::fprintf(stderr, "Failed to write JPEG: %s\n", path.c_str());
        return false;
    }
    return true;
}

bool SavePFM(const std::string& path, uint32_t width, uint32_t height, const float* rgbFloat) {
    if (rgbFloat == nullptr || width == 0u || height == 0u) return false;
    std::ofstream os(path, std::ios::binary);
    if (!os) {
        std::fprintf(stderr, "Failed to open PFM for writing: %s\n", path.c_str());
        return false;
    }
    char hdr[64]{};
    const int n = std::snprintf(hdr, sizeof(hdr), "PF\n%u %u\n-1.0\n", width, height);
    if (n <= 0) return false;
    os.write(hdr, n);

    const size_t rowFloats = static_cast<size_t>(width) * 3u;
    std::vector<float> rowBuf(rowFloats);
    // PFM stores scanlines bottom-to-top to match DecodePfmRgba in scene/texture.cpp
    for (uint32_t y = 0u; y < height; ++y) {
        const uint32_t srcY = height - 1u - y;
        const float* srcRow = rgbFloat + static_cast<size_t>(srcY) * rowFloats;
        for (size_t i = 0u; i < rowFloats; ++i) {
            rowBuf[i] = std::isfinite(srcRow[i]) ? srcRow[i] : 0.0f;
        }
        os.write(reinterpret_cast<const char*>(rowBuf.data()),
                 static_cast<std::streamsize>(rowFloats * sizeof(float)));
    }
    return os.good();
}

bool SaveRadianceHDR(const std::string& path, uint32_t width, uint32_t height,
                     const float* rgbFloat) {
    if (rgbFloat == nullptr || width == 0u || height == 0u) return false;
    const size_t total = static_cast<size_t>(width) * height * 3u;
    std::vector<float> sanitized(total);
    for (size_t i = 0u; i < total; ++i) {
        sanitized[i] = std::isfinite(rgbFloat[i]) ? std::max(0.0f, rgbFloat[i]) : 0.0f;
    }
    const int ok = stbi_write_hdr(path.c_str(), static_cast<int>(width), static_cast<int>(height),
                                  3, sanitized.data());
    if (ok == 0) {
        std::fprintf(stderr, "Failed to write Radiance HDR: %s\n", path.c_str());
        return false;
    }
    return true;
}

bool SaveEXR(const std::string& path, uint32_t width, uint32_t height, const float* rgbFloat) {
    if (rgbFloat == nullptr) return false;
    return SaveMultiLayerEXR(path, width, height, {ExrLayer{"", rgbFloat, 3u, false}});
}

bool SaveMultiLayerEXR(const std::string& path, uint32_t width, uint32_t height,
                       const std::vector<ExrLayer>& layers,
                       const std::vector<ExrStringAttr>& stringAttrs) {
    ExrWriteOptions legacyOpts;
    legacyOpts.compression = ExrCompression::kNone;
    legacyOpts.pixelType = ExrPixelType::kFloat;
    return SaveMultiLayerEXR(path, width, height, layers, stringAttrs, legacyOpts, nullptr);
}

bool SaveMultiLayerEXR(const std::string& path, uint32_t width, uint32_t height,
                       const std::vector<ExrLayer>& layers,
                       const std::vector<ExrStringAttr>& stringAttrs, const ExrWriteOptions& opts,
                       const ExrMetadata* metadata) {
    if (width == 0u || height == 0u || layers.empty() || path.empty()) return false;

    std::vector<ExrChannelEntry> chs;
    for (const ExrLayer& l : layers) {
        if (l.data == nullptr) continue;
        if (l.channels == 0u || l.channels > 4u) return false;
        const exr_pixel_type_t ptype = (opts.pixelType == ExrPixelType::kHalf && !l.forceFloat32)
                                           ? EXR_PIXEL_HALF
                                           : EXR_PIXEL_FLOAT;
        const std::string pfx = l.prefix.empty() ? "" : (l.prefix + ".");
        if (l.channels == 1u) {
            const std::string suffix = (l.prefix == "depth" || l.prefix == "Z") ? "Z" : "Y";
            chs.push_back({pfx + suffix, l.data, 1u, 0u, ptype, EXR_PERCEPTUALLY_LINEAR});
        } else if (l.channels == 2u) {
            chs.push_back({pfx + "X", l.data, 2u, 0u, ptype, EXR_PERCEPTUALLY_LINEAR});
            chs.push_back({pfx + "Y", l.data, 2u, 1u, ptype, EXR_PERCEPTUALLY_LINEAR});
        } else {
            const bool xyz = (l.prefix == "normal" || l.prefix == "N" || l.prefix == "position" ||
                              l.prefix == "P");
            const bool isDataLayer = xyz || l.forceFloat32;
            const exr_perceptual_treatment_t rgbPercept =
                isDataLayer ? EXR_PERCEPTUALLY_LINEAR : EXR_PERCEPTUALLY_LOGARITHMIC;
            const char* c0 = xyz ? "X" : "R";
            const char* c1 = xyz ? "Y" : "G";
            const char* c2 = xyz ? "Z" : "B";
            chs.push_back({pfx + c0, l.data, l.channels, 0u, ptype, rgbPercept});
            chs.push_back({pfx + c1, l.data, l.channels, 1u, ptype, rgbPercept});
            chs.push_back({pfx + c2, l.data, l.channels, 2u, ptype, rgbPercept});
            if (l.channels == 4u) {
                chs.push_back({pfx + "A", l.data, l.channels, 3u, ptype, EXR_PERCEPTUALLY_LINEAR});
            }
        }
    }
    if (chs.empty()) return false;

    std::sort(chs.begin(), chs.end(),
              [](const ExrChannelEntry& a, const ExrChannelEntry& b) { return a.name < b.name; });

    std::unordered_map<std::string, size_t> chLookup;
    chLookup.reserve(chs.size());
    for (size_t i = 0u; i < chs.size(); ++i) {
        if (!chLookup.emplace(chs[i].name, i).second) {
            std::fprintf(stderr, "Duplicate EXR channel name '%s' while writing %s\n",
                         chs[i].name.c_str(), path.c_str());
            return false;
        }
    }

    ExrErrorCapture errCap;
    exr_context_initializer_t cinit = EXR_DEFAULT_CONTEXT_INITIALIZER;
    cinit.error_handler_fn = &CaptureExrErrorCb;
    cinit.user_data = &errCap;

    ExrContextGuard guard;
    if (exr_start_write(&guard.ctxt, path.c_str(), EXR_WRITE_FILE_DIRECTLY, &cinit) !=
        EXR_ERR_SUCCESS) {
        std::fprintf(stderr, "OpenEXRCore failed to start write '%s': %s\n", path.c_str(),
                     errCap.lastError.c_str());
        return false;
    }

    int partIdx = 0;
    if (exr_add_part(guard.ctxt, nullptr, EXR_STORAGE_SCANLINE, &partIdx) != EXR_ERR_SUCCESS) {
        std::fprintf(stderr, "OpenEXRCore exr_add_part failed for '%s': %s\n", path.c_str(),
                     errCap.lastError.c_str());
        return false;
    }

    ExrCompression effectiveComp = opts.compression;
    if (effectiveComp == ExrCompression::kDwaa) {
        bool hasLossySensitiveFloat32 = false;
        for (const ExrLayer& l : layers) {
            if (l.data == nullptr || !l.forceFloat32) continue;
            const bool isLosslessSuffixOnly =
                (l.prefix == "depth" || l.prefix == "Z" || l.prefix == "position" ||
                 l.prefix == "P" || l.prefix == "normal" || l.prefix == "N");
            if (!isLosslessSuffixOnly) {
                hasLossySensitiveFloat32 = true;
                break;
            }
        }
        if (hasLossySensitiveFloat32) {
            std::fprintf(stderr,
                         "[ImageIO] Warning: DWAA applies lossy DCT to R/G/B/Y channels even in "
                         "FLOAT32; falling back to lossless ZIP for '%s' to protect Cryptomatte/"
                         "ID layers.\n",
                         path.c_str());
            effectiveComp = ExrCompression::kZip;
        }
    }

    const exr_compression_t coreComp = MapCompressionToCore(effectiveComp);
    if (exr_initialize_required_attr_simple(guard.ctxt, partIdx, static_cast<int32_t>(width),
                                            static_cast<int32_t>(height),
                                            coreComp) != EXR_ERR_SUCCESS) {
        std::fprintf(stderr, "OpenEXRCore required attr init failed for '%s': %s\n", path.c_str(),
                     errCap.lastError.c_str());
        return false;
    }

    if (effectiveComp == ExrCompression::kDwaa) {
        const float dwaLvl = std::clamp(opts.dwaCompressionLevel, 0.0f, 1000.0f);
        if (exr_set_dwa_compression_level(guard.ctxt, partIdx, dwaLvl) != EXR_ERR_SUCCESS) {
            std::fprintf(stderr, "OpenEXRCore exr_set_dwa_compression_level failed for '%s': %s\n",
                         path.c_str(), errCap.lastError.c_str());
            return false;
        }
    }

    for (const ExrChannelEntry& c : chs) {
        if (exr_add_channel(guard.ctxt, partIdx, c.name.c_str(), c.pixelType, c.perceptual, 1, 1) !=
            EXR_ERR_SUCCESS) {
            std::fprintf(stderr, "OpenEXRCore exr_add_channel '%s' failed for '%s': %s\n",
                         c.name.c_str(), path.c_str(), errCap.lastError.c_str());
            return false;
        }
    }

    if (metadata != nullptr) {
        auto setStr = [&](const char* name, const std::string& val) {
            if (!val.empty()) {
                exr_attr_set_string(guard.ctxt, partIdx, name, val.c_str());
            }
        };
        setStr("software", metadata->software);
        setStr("momonga.scene", metadata->sceneName);
        setStr("momonga.integrator", metadata->integrator);
        setStr("momonga.backend", metadata->backend);
        setStr("momonga.denoiser", metadata->denoiser);
        setStr("momonga.tonemap", metadata->tonemap);
        setStr("momonga.colorSpace", metadata->colorSpace);

        if (metadata->spp > 0u) {
            exr_attr_set_int(guard.ctxt, partIdx, "momonga.spp",
                             static_cast<int32_t>(metadata->spp));
        }
        if (metadata->maxDepth > 0) {
            exr_attr_set_int(guard.ctxt, partIdx, "momonga.maxDepth",
                             static_cast<int32_t>(metadata->maxDepth));
        }
        exr_attr_set_int(guard.ctxt, partIdx, "momonga.bloomBaked", metadata->bloomBaked ? 1 : 0);
        exr_attr_set_float(guard.ctxt, partIdx, "momonga.renderTimeMs", metadata->renderTimeMs);
        exr_attr_set_float(guard.ctxt, partIdx, "momonga.exposure", metadata->exposure);
        exr_attr_set_float(guard.ctxt, partIdx, "momonga.bloomStrength", metadata->bloomStrength);

        if (metadata->hasCamera) {
            const exr_attr_v3f_t pos{metadata->cameraPos.x, metadata->cameraPos.y,
                                     metadata->cameraPos.z};
            const exr_attr_v3f_t look{metadata->cameraLookAt.x, metadata->cameraLookAt.y,
                                      metadata->cameraLookAt.z};
            const exr_attr_v3f_t up{metadata->cameraUp.x, metadata->cameraUp.y,
                                    metadata->cameraUp.z};
            exr_attr_set_v3f(guard.ctxt, partIdx, "momonga.cameraPos", &pos);
            exr_attr_set_v3f(guard.ctxt, partIdx, "momonga.cameraLookAt", &look);
            exr_attr_set_v3f(guard.ctxt, partIdx, "momonga.cameraUp", &up);
            exr_attr_set_float(guard.ctxt, partIdx, "momonga.cameraFovDeg", metadata->cameraFovDeg);
            exr_attr_set_float(guard.ctxt, partIdx, "momonga.cameraFocalDistance",
                               metadata->cameraFocalDistance);
            exr_attr_set_float(guard.ctxt, partIdx, "momonga.cameraLensRadius",
                               metadata->cameraLensRadius);
            exr_attr_set_float(guard.ctxt, partIdx, "momonga.cameraShutterOpen",
                               metadata->cameraShutterOpen);
            exr_attr_set_float(guard.ctxt, partIdx, "momonga.cameraShutterClose",
                               metadata->cameraShutterClose);

            exr_attr_m44f_t w2c{};
            exr_attr_m44f_t w2n{};
            std::memcpy(w2c.m, metadata->worldToCamera, sizeof(w2c.m));
            std::memcpy(w2n.m, metadata->worldToNDC, sizeof(w2n.m));
            exr_attr_set_m44f(guard.ctxt, partIdx, "worldToCamera", &w2c);
            exr_attr_set_m44f(guard.ctxt, partIdx, "worldToNDC", &w2n);
        }

        if (metadata->hasChromaticities) {
            const exr_attr_chromaticities_t chr{
                metadata->chromaticities.rX, metadata->chromaticities.rY,
                metadata->chromaticities.gX, metadata->chromaticities.gY,
                metadata->chromaticities.bX, metadata->chromaticities.bY,
                metadata->chromaticities.wX, metadata->chromaticities.wY,
            };
            exr_attr_set_chromaticities(guard.ctxt, partIdx, "chromaticities", &chr);
        }
    }

    for (const ExrStringAttr& attr : stringAttrs) {
        if (attr.name.empty()) continue;
        if (exr_attr_set_string(guard.ctxt, partIdx, attr.name.c_str(), attr.value.c_str()) !=
            EXR_ERR_SUCCESS) {
            std::fprintf(stderr, "OpenEXRCore failed setting string attr '%s' on '%s': %s\n",
                         attr.name.c_str(), path.c_str(), errCap.lastError.c_str());
            return false;
        }
    }

    if (exr_write_header(guard.ctxt) != EXR_ERR_SUCCESS) {
        std::fprintf(stderr, "OpenEXRCore exr_write_header failed for '%s': %s\n", path.c_str(),
                     errCap.lastError.c_str());
        return false;
    }

    int32_t linesPerChunk = 1;
    if (exr_get_scanlines_per_chunk(guard.ctxt, partIdx, &linesPerChunk) != EXR_ERR_SUCCESS ||
        linesPerChunk <= 0) {
        std::fprintf(stderr, "OpenEXRCore exr_get_scanlines_per_chunk failed for '%s'\n",
                     path.c_str());
        return false;
    }

    exr_encode_pipeline_t encoder{};
    encoder.pipe_size = sizeof(exr_encode_pipeline_t);
    bool encoderInit = false;
    std::vector<size_t> chanMap;
    bool writeOk = true;

    const int32_t hSigned = static_cast<int32_t>(height);
    for (int32_t y = 0; y < hSigned; y += linesPerChunk) {
        exr_chunk_info_t cinfo{};
        if (exr_write_scanline_chunk_info(guard.ctxt, partIdx, y, &cinfo) != EXR_ERR_SUCCESS) {
            writeOk = false;
            break;
        }

        if (!encoderInit) {
            if (exr_encoding_initialize(guard.ctxt, partIdx, &cinfo, &encoder) != EXR_ERR_SUCCESS) {
                writeOk = false;
                break;
            }
            encoderInit = true;
            chanMap.resize(static_cast<size_t>(encoder.channel_count));
            for (int16_t ci = 0; ci < encoder.channel_count; ++ci) {
                const auto it = chLookup.find(encoder.channels[ci].channel_name);
                if (it == chLookup.end()) {
                    writeOk = false;
                    break;
                }
                chanMap[static_cast<size_t>(ci)] = it->second;
                const ExrChannelEntry& src = chs[it->second];
                encoder.channels[ci].user_bytes_per_element = static_cast<int16_t>(sizeof(float));
                encoder.channels[ci].user_data_type = EXR_PIXEL_FLOAT;
                encoder.channels[ci].user_pixel_stride =
                    static_cast<int32_t>(src.stride * sizeof(float));
                encoder.channels[ci].user_line_stride =
                    static_cast<int32_t>(static_cast<size_t>(width) * src.stride * sizeof(float));
            }
            if (!writeOk) break;
            if (exr_encoding_choose_default_routines(guard.ctxt, partIdx, &encoder) !=
                EXR_ERR_SUCCESS) {
                writeOk = false;
                break;
            }
        } else {
            if (exr_encoding_update(guard.ctxt, partIdx, &cinfo, &encoder) != EXR_ERR_SUCCESS) {
                writeOk = false;
                break;
            }
        }

        for (int16_t ci = 0; ci < encoder.channel_count; ++ci) {
            const ExrChannelEntry& src = chs[chanMap[static_cast<size_t>(ci)]];
            const float* rowPtr = src.data + static_cast<size_t>(y) * width * src.stride + src.comp;
            encoder.channels[ci].encode_from_ptr = reinterpret_cast<const uint8_t*>(rowPtr);
        }

        if (exr_encoding_run(guard.ctxt, partIdx, &encoder) != EXR_ERR_SUCCESS) {
            writeOk = false;
            break;
        }
    }

    if (encoderInit) {
        exr_encoding_destroy(guard.ctxt, &encoder);
    }

    if (!writeOk) {
        std::fprintf(stderr, "OpenEXRCore failed encoding '%s': %s\n", path.c_str(),
                     errCap.lastError.c_str());
        return false;
    }

    const exr_result_t finRv = exr_finish(&guard.ctxt);
    if (finRv != EXR_ERR_SUCCESS) {
        std::fprintf(stderr, "OpenEXRCore exr_finish failed for '%s': %s\n", path.c_str(),
                     errCap.lastError.c_str());
        return false;
    }
    return true;
}

bool ReadExrContext(exr_context_t ctxt, const char* label, const ExrErrorCapture& errCap,
                    ExrReadInfo* outInfo, std::string* outErr) {
    int partCount = 0;
    if (exr_get_count(ctxt, &partCount) != EXR_ERR_SUCCESS || partCount <= 0) {
        if (outErr != nullptr) *outErr = "EXR contains no parts";
        return false;
    }

    const int partIdx = 0;
    exr_storage_t storage = EXR_STORAGE_UNKNOWN;
    if (exr_get_storage(ctxt, partIdx, &storage) != EXR_ERR_SUCCESS ||
        (storage != EXR_STORAGE_SCANLINE && storage != EXR_STORAGE_TILED)) {
        if (outErr != nullptr) *outErr = "Unsupported EXR storage mode (deep images unsupported)";
        return false;
    }

    exr_attr_box2i_t dataWin{};
    if (exr_get_data_window(ctxt, partIdx, &dataWin) != EXR_ERR_SUCCESS) {
        if (outErr != nullptr) *outErr = "Failed to query EXR dataWindow";
        return false;
    }
    const int32_t w = dataWin.max.x - dataWin.min.x + 1;
    const int32_t h = dataWin.max.y - dataWin.min.y + 1;
    if (w <= 0 || h <= 0) {
        if (outErr != nullptr) *outErr = "Invalid EXR dimensions";
        return false;
    }

    outInfo->width = static_cast<uint32_t>(w);
    outInfo->height = static_cast<uint32_t>(h);

    exr_compression_t coreComp = EXR_COMPRESSION_NONE;
    if (exr_get_compression(ctxt, partIdx, &coreComp) == EXR_ERR_SUCCESS) {
        outInfo->rawCompression = static_cast<int>(coreComp);
        outInfo->compression = MapCompressionFromCore(coreComp);
    }

    const exr_attr_chlist_t* chlist = nullptr;
    if (exr_get_channels(ctxt, partIdx, &chlist) != EXR_ERR_SUCCESS || chlist == nullptr ||
        chlist->num_channels <= 0) {
        if (outErr != nullptr) *outErr = "EXR has no channels";
        return false;
    }

    const size_t pixels = static_cast<size_t>(w) * static_cast<size_t>(h);
    outInfo->channelNames.reserve(static_cast<size_t>(chlist->num_channels));
    for (int i = 0; i < chlist->num_channels; ++i) {
        const exr_attr_chlist_entry_t& e = chlist->entries[i];
        std::string chName(e.name.str, static_cast<size_t>(e.name.length));
        outInfo->channelNames.push_back(chName);
        outInfo->channelPixelTypes[chName] =
            (e.pixel_type == EXR_PIXEL_HALF) ? ExrPixelType::kHalf : ExrPixelType::kFloat;
        outInfo->channels[chName].assign(pixels, 0.0f);
    }

    int32_t attrCount = 0;
    if (exr_get_attribute_count(ctxt, partIdx, &attrCount) == EXR_ERR_SUCCESS) {
        for (int32_t ai = 0; ai < attrCount; ++ai) {
            const exr_attribute_t* attr = nullptr;
            if (exr_get_attribute_by_index(ctxt, partIdx, EXR_ATTR_LIST_FILE_ORDER, ai, &attr) !=
                    EXR_ERR_SUCCESS ||
                attr == nullptr || attr->name == nullptr) {
                continue;
            }
            const std::string name(attr->name, static_cast<size_t>(attr->name_length));
            if (attr->type == EXR_ATTR_STRING && attr->string != nullptr) {
                outInfo->stringAttrs[name] =
                    std::string(attr->string->str != nullptr ? attr->string->str : "",
                                static_cast<size_t>(std::max(0, attr->string->length)));
            } else if (attr->type == EXR_ATTR_FLOAT) {
                outInfo->floatAttrs[name] = attr->f;
            } else if (attr->type == EXR_ATTR_INT) {
                outInfo->intAttrs[name] = attr->i;
            } else if (attr->type == EXR_ATTR_V3F && attr->v3f != nullptr) {
                outInfo->v3fAttrs[name] = Vec3f(attr->v3f->x, attr->v3f->y, attr->v3f->z);
            } else if (attr->type == EXR_ATTR_M44F && attr->m44f != nullptr) {
                std::array<float, 16> m{};
                std::memcpy(m.data(), attr->m44f->m, sizeof(m));
                outInfo->m44fAttrs[name] = m;
            } else if (attr->type == EXR_ATTR_CHROMATICITIES && attr->chromaticities != nullptr &&
                       name == "chromaticities") {
                outInfo->hasChromaticities = true;
                outInfo->chromaticities = ColorSpaceChromaticities{
                    attr->chromaticities->red_x,   attr->chromaticities->red_y,
                    attr->chromaticities->green_x, attr->chromaticities->green_y,
                    attr->chromaticities->blue_x,  attr->chromaticities->blue_y,
                    attr->chromaticities->white_x, attr->chromaticities->white_y,
                };
            }
        }
    }

    exr_decode_pipeline_t decoder{};
    decoder.pipe_size = sizeof(exr_decode_pipeline_t);
    bool decoderInit = false;
    std::vector<float*> chanPtrs;
    std::unordered_map<std::string, std::vector<uint32_t>> uintScratch;
    std::vector<uint32_t*> uintPtrs;
    bool readOk = true;

    auto initOrUpdateDecoder = [&](const exr_chunk_info_t& cinfo, int32_t dstX, int32_t dstY) {
        if (!decoderInit) {
            if (exr_decoding_initialize(ctxt, partIdx, &cinfo, &decoder) != EXR_ERR_SUCCESS) {
                return false;
            }
            decoderInit = true;
            chanPtrs.assign(static_cast<size_t>(decoder.channel_count), nullptr);
            uintPtrs.assign(static_cast<size_t>(decoder.channel_count), nullptr);
            for (int16_t ci = 0; ci < decoder.channel_count; ++ci) {
                const std::string cname(decoder.channels[ci].channel_name);
                auto it = outInfo->channels.find(cname);
                if (it == outInfo->channels.end()) continue;
                chanPtrs[static_cast<size_t>(ci)] = it->second.data();
                if (decoder.channels[ci].data_type == EXR_PIXEL_UINT) {
                    auto& ubuf = uintScratch[cname];
                    ubuf.assign(pixels, 0u);
                    uintPtrs[static_cast<size_t>(ci)] = ubuf.data();
                    decoder.channels[ci].user_data_type = EXR_PIXEL_UINT;
                    decoder.channels[ci].user_bytes_per_element =
                        static_cast<int16_t>(sizeof(uint32_t));
                } else {
                    decoder.channels[ci].user_data_type = EXR_PIXEL_FLOAT;
                    decoder.channels[ci].user_bytes_per_element =
                        static_cast<int16_t>(sizeof(float));
                }
                decoder.channels[ci].user_pixel_stride = static_cast<int32_t>(sizeof(float));
                decoder.channels[ci].user_line_stride =
                    static_cast<int32_t>(static_cast<size_t>(w) * sizeof(float));
            }
            if (exr_decoding_choose_default_routines(ctxt, partIdx, &decoder) != EXR_ERR_SUCCESS) {
                return false;
            }
        } else {
            if (exr_decoding_update(ctxt, partIdx, &cinfo, &decoder) != EXR_ERR_SUCCESS) {
                return false;
            }
        }

        const size_t pixOffset =
            static_cast<size_t>(dstY) * static_cast<size_t>(w) + static_cast<size_t>(dstX);
        for (int16_t ci = 0; ci < decoder.channel_count; ++ci) {
            if (uintPtrs[static_cast<size_t>(ci)] != nullptr) {
                decoder.channels[ci].decode_to_ptr =
                    reinterpret_cast<uint8_t*>(uintPtrs[static_cast<size_t>(ci)] + pixOffset);
            } else if (chanPtrs[static_cast<size_t>(ci)] != nullptr) {
                decoder.channels[ci].decode_to_ptr =
                    reinterpret_cast<uint8_t*>(chanPtrs[static_cast<size_t>(ci)] + pixOffset);
            } else {
                decoder.channels[ci].decode_to_ptr = nullptr;
            }
        }

        return exr_decoding_run(ctxt, partIdx, &decoder) == EXR_ERR_SUCCESS;
    };

    if (storage == EXR_STORAGE_SCANLINE) {
        int32_t linesPerChunk = 1;
        if (exr_get_scanlines_per_chunk(ctxt, partIdx, &linesPerChunk) != EXR_ERR_SUCCESS ||
            linesPerChunk <= 0) {
            readOk = false;
        }
        for (int32_t y = dataWin.min.y; readOk && y <= dataWin.max.y; y += linesPerChunk) {
            exr_chunk_info_t cinfo{};
            if (exr_read_scanline_chunk_info(ctxt, partIdx, y, &cinfo) != EXR_ERR_SUCCESS) {
                readOk = false;
                break;
            }
            if (!initOrUpdateDecoder(cinfo, 0, y - dataWin.min.y)) {
                readOk = false;
                break;
            }
        }
    } else {
        int32_t txCount = 0;
        int32_t tyCount = 0;
        int32_t tileW = 0;
        int32_t tileH = 0;
        if (exr_get_tile_counts(ctxt, partIdx, 0, 0, &txCount, &tyCount) != EXR_ERR_SUCCESS ||
            exr_get_tile_sizes(ctxt, partIdx, 0, 0, &tileW, &tileH) != EXR_ERR_SUCCESS ||
            tileW <= 0 || tileH <= 0) {
            readOk = false;
        }
        for (int32_t ty = 0; readOk && ty < tyCount; ++ty) {
            for (int32_t tx = 0; readOk && tx < txCount; ++tx) {
                exr_chunk_info_t cinfo{};
                if (exr_read_tile_chunk_info(ctxt, partIdx, tx, ty, 0, 0, &cinfo) !=
                    EXR_ERR_SUCCESS) {
                    readOk = false;
                    break;
                }
                if (!initOrUpdateDecoder(cinfo, tx * tileW, ty * tileH)) {
                    readOk = false;
                    break;
                }
            }
        }
    }

    if (decoderInit) {
        exr_decoding_destroy(ctxt, &decoder);
    }

    if (!readOk) {
        if (outErr != nullptr) {
            *outErr = errCap.lastError.empty()
                          ? (std::string("Failed to decode EXR pixel data: ") + label)
                          : errCap.lastError;
        }
        return false;
    }

    for (const auto& kv : uintScratch) {
        auto it = outInfo->channels.find(kv.first);
        if (it == outInfo->channels.end()) continue;
        const auto& uvec = kv.second;
        auto& fvec = it->second;
        for (size_t i = 0u; i < pixels; ++i) {
            fvec[i] = static_cast<float>(uvec[i]);
        }
    }

    return true;
}

bool ReadExrFile(const std::string& path, ExrReadInfo* outInfo, std::string* outErr) {
    if (outInfo == nullptr || path.empty()) return false;
    *outInfo = ExrReadInfo{};

    ExrErrorCapture errCap;
    exr_context_initializer_t cinit = EXR_DEFAULT_CONTEXT_INITIALIZER;
    cinit.error_handler_fn = &CaptureExrErrorCb;
    cinit.user_data = &errCap;

    ExrContextGuard guard;
    if (exr_start_read(&guard.ctxt, path.c_str(), &cinit) != EXR_ERR_SUCCESS) {
        if (outErr != nullptr) {
            *outErr = errCap.lastError.empty() ? ("Failed to open EXR: " + path) : errCap.lastError;
        }
        return false;
    }
    return ReadExrContext(guard.ctxt, path.c_str(), errCap, outInfo, outErr);
}

bool ReadExrFromMemory(const uint8_t* bytes, size_t byteLen, ExrReadInfo* outInfo,
                       std::string* outErr) {
    if (outInfo == nullptr || bytes == nullptr || byteLen == 0u) return false;
    *outInfo = ExrReadInfo{};

    ExrErrorCapture errCap;
    errCap.memData = bytes;
    errCap.memSize = byteLen;

    exr_context_initializer_t cinit = EXR_DEFAULT_CONTEXT_INITIALIZER;
    cinit.error_handler_fn = &CaptureExrErrorCb;
    cinit.user_data = &errCap;
    cinit.read_fn = &ExrMemReadCb;
    cinit.size_fn = &ExrMemSizeCb;

    ExrContextGuard guard;
    if (exr_start_read(&guard.ctxt, "<memory>", &cinit) != EXR_ERR_SUCCESS) {
        if (outErr != nullptr) {
            *outErr =
                errCap.lastError.empty() ? "Failed to open EXR from memory" : errCap.lastError;
        }
        return false;
    }
    return ReadExrContext(guard.ctxt, "<memory>", errCap, outInfo, outErr);
}

ExrMetadata BuildExrMetadata(const CameraParams& cam, uint32_t width, uint32_t height,
                             const std::string& sceneName, const std::string& integrator,
                             const std::string& backend, const std::string& denoiser,
                             const std::string& tonemap, ColorSpace outputColorSpace, uint32_t spp,
                             int maxDepth, float renderTimeMs, float exposure, float bloomStrength,
                             bool bloomBaked) {
    ExrMetadata meta;
    meta.sceneName = sceneName;
    meta.integrator = integrator;
    meta.backend = backend;
    meta.denoiser = denoiser;
    meta.tonemap = tonemap;
    meta.colorSpace = EnumCliName(kColorSpaceDescriptors, outputColorSpace);
    meta.spp = spp;
    meta.maxDepth = maxDepth;
    meta.renderTimeMs = renderTimeMs;
    meta.exposure = exposure;
    meta.bloomStrength = bloomStrength;
    meta.bloomBaked = bloomBaked;

    meta.hasChromaticities = true;
    meta.chromaticities = GetColorSpaceChromaticities(outputColorSpace);

    meta.hasCamera = true;
    meta.cameraPos = cam.position;
    meta.cameraLookAt = cam.lookAt;
    meta.cameraUp = cam.up;
    meta.cameraFovDeg = cam.vfovDeg;
    meta.cameraFocalDistance = cam.focalDistance;
    meta.cameraLensRadius = cam.lensRadius;
    meta.cameraShutterOpen = cam.shutterOpen;
    meta.cameraShutterClose = cam.shutterClose;

    Vec3f fwd = cam.lookAt - cam.position;
    const float fwdLen = Length(fwd);
    fwd = (fwdLen > 1e-6f) ? (fwd / fwdLen) : Vec3f(0.0f, 0.0f, -1.0f);
    Vec3f right = Cross(fwd, cam.up);
    const float rightLen = Length(right);
    if (rightLen > 1e-6f) {
        right = right / rightLen;
    } else {
        Vec3f fallbackUp =
            (std::fabs(fwd.y) < 0.99f) ? Vec3f(0.0f, 1.0f, 0.0f) : Vec3f(1.0f, 0.0f, 0.0f);
        right = Normalize(Cross(fwd, fallbackUp));
    }
    const Vec3f up = Cross(right, fwd);
    const Vec3f posVec(cam.position.x, cam.position.y, cam.position.z);

    // OpenEXR / Imath row-vector convention: p_cam = [p_world, 1] * worldToCamera
    const float w2c[16] = {
        right.x,
        up.x,
        fwd.x,
        0.0f,
        right.y,
        up.y,
        fwd.y,
        0.0f,
        right.z,
        up.z,
        fwd.z,
        0.0f,
        -Dot(posVec, right),
        -Dot(posVec, up),
        -Dot(posVec, fwd),
        1.0f,
    };
    std::memcpy(meta.worldToCamera, w2c, sizeof(w2c));

    const float aspect =
        (height > 0u) ? (static_cast<float>(width) / static_cast<float>(height)) : 1.0f;
    const float nearClip = (cam.clipNear > 1e-4f) ? cam.clipNear : 0.01f;
    const float farClip = (cam.clipFar > nearClip + 1e-3f) ? cam.clipFar : 1000.0f;
    const float invDepth = 1.0f / std::max(1e-4f, farClip - nearClip);

    float camToNdc[16]{};
    if (cam.type == CameraType::kOrthographic) {
        camToNdc[0] = 1.0f / std::max(1e-4f, aspect);
        camToNdc[5] = 1.0f;
        camToNdc[10] = invDepth;
        camToNdc[14] = -nearClip * invDepth;
        camToNdc[15] = 1.0f;
    } else {
        const float halfFovRad = Radians(std::clamp(cam.vfovDeg, 1.0f, 179.0f)) * 0.5f;
        const float tanHalf = std::max(1e-4f, std::tan(halfFovRad));
        camToNdc[0] = 1.0f / (tanHalf * std::max(1e-4f, aspect));
        camToNdc[5] = 1.0f / tanHalf;
        camToNdc[10] = farClip * invDepth;
        camToNdc[11] = 1.0f;
        camToNdc[14] = -farClip * nearClip * invDepth;
        camToNdc[15] = 0.0f;
    }
    MulMat4x4RowVec(w2c, camToNdc, meta.worldToNDC);

    return meta;
}

void ApplyColorSpaceMatrixInPlace(float* rgbData, size_t pixelCount, ColorSpace targetSpace) {
    if (rgbData == nullptr || pixelCount == 0u || targetSpace == ColorSpace::kLinearSRGB) {
        return;
    }
    const Mat3f mat = GetLinearSRGBToSpaceMatrix(targetSpace);
    for (size_t i = 0u; i < pixelCount; ++i) {
        const size_t base = i * 3u;
        const Vec3f out =
            MulMat3f(mat, Vec3f(rgbData[base + 0u], rgbData[base + 1u], rgbData[base + 2u]));
        rgbData[base + 0u] = out.x;
        rgbData[base + 1u] = out.y;
        rgbData[base + 2u] = out.z;
    }
}

bool ExportFilmExrWithBuffers(const std::string& path, const FilmBuffer& film, uint32_t width,
                              uint32_t height, const std::vector<float>& beautyRgb,
                              const std::vector<float>* bloomRgb, const ExrWriteOptions& opts,
                              const ExrMetadata* metadata) {
    if (width == 0u || height == 0u) return false;
    const size_t pixels = static_cast<size_t>(width) * height;
    const size_t rgbCount = pixels * 3u;
    if (beautyRgb.size() < rgbCount) return false;

    std::vector<float> hBeautyRgb = beautyRgb;
    if (opts.colorSpace != ColorSpace::kLinearSRGB) {
        ApplyColorSpaceMatrixInPlace(hBeautyRgb.data(), pixels, opts.colorSpace);
    }

    ExrMetadata localMeta;
    const ExrMetadata* effMeta = metadata;
    if (opts.colorSpace != ColorSpace::kLinearSRGB) {
        if (metadata != nullptr) {
            localMeta = *metadata;
        }
        localMeta.hasChromaticities = true;
        localMeta.chromaticities = GetColorSpaceChromaticities(opts.colorSpace);
        localMeta.colorSpace = EnumCliName(kColorSpaceDescriptors, opts.colorSpace);
        effMeta = &localMeta;
    }

    std::vector<float> hAlpha;
    bool hasAlphaPlane = false;
    if (film.passBuffers.HasAlpha() &&
        DownloadFilmFloatBuf(film.passBuffers.linearAlpha, pixels, &hAlpha)) {
        hasAlphaPlane = true;
    } else if (opts.includeAlpha && film.hitSamples.Size() >= pixels &&
               film.pixelSamples.Size() >= pixels) {
        std::vector<uint32_t> hHits(pixels);
        std::vector<uint32_t> hSmp(pixels);
        film.hitSamples.Download(hHits.data(), pixels);
        film.pixelSamples.Download(hSmp.data(), pixels);
        hAlpha.resize(pixels);
        for (size_t i = 0u; i < pixels; ++i) {
            hAlpha[i] =
                (hSmp[i] > 0u)
                    ? Clamp(static_cast<float>(hHits[i]) / static_cast<float>(hSmp[i]), 0.0f, 1.0f)
                    : 0.0f;
        }
        hasAlphaPlane = true;
    }

    std::vector<float> hBeautyRgba;
    const bool beautyHasAlpha = opts.includeAlpha && hasAlphaPlane;
    if (beautyHasAlpha) {
        hBeautyRgba.resize(pixels * 4u);
        for (size_t i = 0u; i < pixels; ++i) {
            hBeautyRgba[i * 4u + 0u] = hBeautyRgb[i * 3u + 0u];
            hBeautyRgba[i * 4u + 1u] = hBeautyRgb[i * 3u + 1u];
            hBeautyRgba[i * 4u + 2u] = hBeautyRgb[i * 3u + 2u];
            hBeautyRgba[i * 4u + 3u] = hAlpha[i];
        }
    }

    if (!opts.multilayer) {
        std::vector<ExrLayer> layers;
        if (beautyHasAlpha) {
            layers.push_back({"", hBeautyRgba.data(), 4u, false});
        } else {
            layers.push_back({"", hBeautyRgb.data(), 3u, false});
        }
        return SaveMultiLayerEXR(path, width, height, layers, {}, opts, effMeta);
    }

    std::vector<float> hAlb;
    std::vector<float> hNrm;
    std::vector<float> hPos;
    std::vector<float> hDep;
    std::vector<float> hDir;
    std::vector<float> hInd;
    std::vector<float> hVol;
    std::vector<float> hVolScat;
    std::vector<float> hRgh;
    std::vector<float> hMet;
    std::vector<float> hOid;
    std::vector<float> hMot;
    std::vector<float> hErr;
    if (!DownloadFilmFloatBuf(film.linearAlbedo, rgbCount, &hAlb) ||
        !DownloadFilmFloatBuf(film.linearNormal, rgbCount, &hNrm) ||
        !DownloadFilmFloatBuf(film.linearPos, rgbCount, &hPos) ||
        !DownloadFilmFloatBuf(film.linearDepth, pixels, &hDep) ||
        !DownloadFilmFloatBuf(film.linearDirect, rgbCount, &hDir) ||
        !DownloadFilmFloatBuf(film.linearIndirect, rgbCount, &hInd) ||
        !DownloadFilmFloatBuf(film.linearVolume, rgbCount, &hVol) ||
        !DownloadFilmFloatBuf(film.linearVolumeScatter, rgbCount, &hVolScat) ||
        !DownloadFilmFloatBuf(film.linearRoughness, pixels, &hRgh) ||
        !DownloadFilmFloatBuf(film.linearMetallic, pixels, &hMet) ||
        !DownloadFilmFloatBuf(film.linearObjectId, pixels, &hOid) ||
        !DownloadFilmFloatBuf(film.linearMotion, pixels * 2u, &hMot) ||
        !DownloadFilmFloatBuf(film.linearError, pixels, &hErr) ||
        film.pixelSamples.Size() < pixels) {
        return false;
    }

    std::vector<uint32_t> hSmpU32(pixels);
    film.pixelSamples.Download(hSmpU32.data(), pixels);
    std::vector<float> hSmp(pixels);
    for (size_t si = 0u; si < pixels; ++si) {
        hSmp[si] = static_cast<float>(hSmpU32[si]);
    }

    std::vector<float> hBloom;
    if (bloomRgb != nullptr && bloomRgb->size() >= rgbCount) {
        hBloom = *bloomRgb;
    }

    if (opts.colorSpace != ColorSpace::kLinearSRGB) {
        ApplyColorSpaceMatrixInPlace(hDir.data(), pixels, opts.colorSpace);
        ApplyColorSpaceMatrixInPlace(hInd.data(), pixels, opts.colorSpace);
        ApplyColorSpaceMatrixInPlace(hVol.data(), pixels, opts.colorSpace);
        ApplyColorSpaceMatrixInPlace(hVolScat.data(), pixels, opts.colorSpace);
        if (!hBloom.empty()) {
            ApplyColorSpaceMatrixInPlace(hBloom.data(), pixels, opts.colorSpace);
        }
    }

    std::vector<ExrLayer> layers;
    if (beautyHasAlpha) {
        layers.push_back({"", hBeautyRgba.data(), 4u, false});
    } else {
        layers.push_back({"", hBeautyRgb.data(), 3u, false});
    }
    layers.push_back({"albedo", hAlb.data(), 3u, false});
    layers.push_back({"normal", hNrm.data(), 3u, false});
    layers.push_back({"position", hPos.data(), 3u, true});
    layers.push_back({"depth", hDep.data(), 1u, true});
    layers.push_back({"direct", hDir.data(), 3u, false});
    layers.push_back({"indirect", hInd.data(), 3u, false});
    layers.push_back({"volume", hVol.data(), 3u, false});
    layers.push_back({"volumeScatter", hVolScat.data(), 3u, false});
    layers.push_back({"roughness", hRgh.data(), 1u, false});
    layers.push_back({"metallic", hMet.data(), 1u, false});
    layers.push_back({"objectId", hOid.data(), 1u, true});
    layers.push_back({"motion", hMot.data(), 2u, false});
    layers.push_back({"samples", hSmp.data(), 1u, true});
    layers.push_back({"error", hErr.data(), 1u, true});

    if (!hBloom.empty()) {
        layers.push_back({"bloom", hBloom.data(), 3u, false});
    }
    if (hasAlphaPlane) {
        layers.push_back({"alpha", hAlpha.data(), 1u, false});
    }

    std::vector<float> hShadowCatcher;
    if (film.passBuffers.HasShadowCatcher() &&
        DownloadFilmFloatBuf(film.passBuffers.linearShadowCatcher, rgbCount, &hShadowCatcher)) {
        layers.push_back({"shadowCatcher", hShadowCatcher.data(), 3u, false});
    }

    const size_t planePixels = std::max<size_t>(pixels, film.passBuffers.hostView.filmPixelCount);
    std::vector<float> hLightGroups;
    if (film.passBuffers.HasLightGroups() && film.passBuffers.lightGroupCount > 0u) {
        const size_t totalFloats =
            static_cast<size_t>(film.passBuffers.lightGroupCount) * planePixels * 3u;
        if (DownloadFilmFloatBuf(film.passBuffers.linearLightGroups, totalFloats, &hLightGroups)) {
            for (uint32_t g = 0u; g < film.passBuffers.lightGroupCount; ++g) {
                float* grpPtr = hLightGroups.data() + static_cast<size_t>(g) * planePixels * 3u;
                if (opts.colorSpace != ColorSpace::kLinearSRGB) {
                    ApplyColorSpaceMatrixInPlace(grpPtr, pixels, opts.colorSpace);
                }
                const std::string gName = (g < film.passBuffers.lightGroupNames.size() &&
                                           !film.passBuffers.lightGroupNames[g].empty())
                                              ? film.passBuffers.lightGroupNames[g]
                                              : ("group_" + std::to_string(g));
                layers.push_back({"lightgroup_" + gName, grpPtr, 3u, false});
            }
        }
    }

    std::vector<float> hLpe;
    if (film.passBuffers.HasLpe() && film.passBuffers.lpeCount > 0u) {
        const size_t totalFloats =
            static_cast<size_t>(film.passBuffers.lpeCount) * planePixels * 3u;
        if (DownloadFilmFloatBuf(film.passBuffers.linearLpe, totalFloats, &hLpe)) {
            for (uint32_t k = 0u; k < film.passBuffers.lpeCount; ++k) {
                float* lpePtr = hLpe.data() + static_cast<size_t>(k) * planePixels * 3u;
                if (opts.colorSpace != ColorSpace::kLinearSRGB) {
                    ApplyColorSpaceMatrixInPlace(lpePtr, pixels, opts.colorSpace);
                }
                const std::string lName =
                    (k < film.passBuffers.lpeNames.size() && !film.passBuffers.lpeNames[k].empty())
                        ? film.passBuffers.lpeNames[k]
                        : ("lpe_" + std::to_string(k));
                layers.push_back({"lpe_" + lName, lpePtr, 3u, false});
            }
        }
    }

    std::vector<float> hCryptoObj;
    std::vector<float> hCryptoMat;
    std::vector<ExrStringAttr> stringAttrs;
    if (film.passBuffers.HasCryptomatte()) {
        const size_t totalFloats = static_cast<size_t>(kCryptoLayerCount) * planePixels * 4u;
        if (DownloadFilmFloatBuf(film.passBuffers.linearCryptoObj, totalFloats, &hCryptoObj)) {
            for (uint32_t l = 0u; l < kCryptoLayerCount; ++l) {
                char buf[32]{};
                std::snprintf(buf, sizeof(buf), "crypto_object%02u", l);
                layers.push_back(
                    {buf, hCryptoObj.data() + static_cast<size_t>(l) * planePixels * 4u, 4u, true});
            }
            const std::string pfx = "cryptomatte/" + CryptoLayerPrefixId("crypto_object") + "/";
            stringAttrs.push_back({pfx + "name", "crypto_object"});
            stringAttrs.push_back({pfx + "hash", "MurmurHash3_32"});
            stringAttrs.push_back({pfx + "conversion", "uint32_to_float32"});
            stringAttrs.push_back({pfx + "manifest", film.passBuffers.cryptoObjManifest.empty()
                                                         ? "{}"
                                                         : film.passBuffers.cryptoObjManifest});
        }
        if (DownloadFilmFloatBuf(film.passBuffers.linearCryptoMat, totalFloats, &hCryptoMat)) {
            for (uint32_t l = 0u; l < kCryptoLayerCount; ++l) {
                char buf[32]{};
                std::snprintf(buf, sizeof(buf), "crypto_material%02u", l);
                layers.push_back(
                    {buf, hCryptoMat.data() + static_cast<size_t>(l) * planePixels * 4u, 4u, true});
            }
            const std::string pfx = "cryptomatte/" + CryptoLayerPrefixId("crypto_material") + "/";
            stringAttrs.push_back({pfx + "name", "crypto_material"});
            stringAttrs.push_back({pfx + "hash", "MurmurHash3_32"});
            stringAttrs.push_back({pfx + "conversion", "uint32_to_float32"});
            stringAttrs.push_back({pfx + "manifest", film.passBuffers.cryptoMatManifest.empty()
                                                         ? "{}"
                                                         : film.passBuffers.cryptoMatManifest});
        }
    }

    return SaveMultiLayerEXR(path, width, height, layers, stringAttrs, opts, effMeta);
}

bool ExportFilmExr(const std::string& path, const FilmBuffer& film, uint32_t width, uint32_t height,
                   bool useDenoised, bool multilayer, cudaStream_t stream) {
    if (width == 0u || height == 0u) return false;
    if (stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    const size_t pixels = static_cast<size_t>(width) * height;
    const size_t rgbCount = pixels * 3u;
    const auto& srcBuf = useDenoised ? film.denoisedColor : film.linearColor;
    std::vector<float> hExr;
    if (!DownloadFilmFloatBuf(srcBuf, rgbCount, &hExr)) {
        return false;
    }

    ExrWriteOptions legacyOpts;
    legacyOpts.compression = ExrCompression::kNone;
    legacyOpts.pixelType = ExrPixelType::kFloat;
    legacyOpts.multilayer = multilayer;
    return ExportFilmExrWithBuffers(path, film, width, height, hExr, nullptr, legacyOpts, nullptr);
}

} // namespace pbrt
