#include "display/image_io.hpp"

#include "gpu/lpe.hpp"
#include "gpu/wavefront_queues.cuh"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace pbrt {

bool SavePNG(const std::string& path, uint32_t width, uint32_t height, const uint8_t* rgba8) {
    if (rgba8 == nullptr || width == 0 || height == 0) return false;
    int stride = static_cast<int>(width) * 4;
    int ok = stbi_write_png(path.c_str(), static_cast<int>(width), static_cast<int>(height), 4,
                            rgba8, stride);
    if (ok == 0) {
        std::fprintf(stderr, "Failed to write PNG: %s\n", path.c_str());
        return false;
    }
    return true;
}

namespace {

void WriteBytes(std::ofstream& os, const void* data, size_t size) {
    os.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
}

template <typename T> void WriteVal(std::ofstream& os, T val) {
    WriteBytes(os, &val, sizeof(T));
}

void WriteStrZ(std::ofstream& os, const char* s) {
    WriteBytes(os, s, std::strlen(s) + 1);
}

void WriteAttrHeader(std::ofstream& os, const char* name, const char* type, int32_t size) {
    WriteStrZ(os, name);
    WriteStrZ(os, type);
    WriteVal<int32_t>(os, size);
}

struct ExrChannelEntry {
    std::string name;
    const float* data = nullptr;
    uint32_t stride = 1u;
    uint32_t comp = 0u;
};

bool DownloadFilmFloatBuf(const DeviceBuffer<float>& src, size_t count, std::vector<float>* dst) {
    if (src.Size() < count) return false;
    dst->resize(count);
    src.Download(dst->data(), count);
    return true;
}

} // namespace

bool SaveEXR(const std::string& path, uint32_t width, uint32_t height, const float* rgbFloat) {
    if (rgbFloat == nullptr) return false;
    return SaveMultiLayerEXR(path, width, height, {ExrLayer{"", rgbFloat, 3u}});
}

// Standard OpenEXR 2.0 single-part uncompressed FLOAT multi-channel scanline writer
bool SaveMultiLayerEXR(const std::string& path, uint32_t width, uint32_t height,
                       const std::vector<ExrLayer>& layers,
                       const std::vector<ExrStringAttr>& stringAttrs) {
    if (width == 0 || height == 0 || layers.empty()) return false;

    std::vector<ExrChannelEntry> chs;
    for (const ExrLayer& l : layers) {
        if (l.data == nullptr) continue;
        if (l.channels == 0u || l.channels > 4u) return false;
        std::string pfx = l.prefix.empty() ? "" : (l.prefix + ".");
        if (l.channels == 1u) {
            std::string suffix = (l.prefix == "depth" || l.prefix == "Z") ? "Z" : "Y";
            chs.push_back({pfx + suffix, l.data, 1u, 0u});
        } else if (l.channels == 2u) {
            chs.push_back({pfx + "X", l.data, 2u, 0u});
            chs.push_back({pfx + "Y", l.data, 2u, 1u});
        } else {
            bool xyz = (l.prefix == "normal" || l.prefix == "N" || l.prefix == "position" ||
                        l.prefix == "P");
            const char* c0 = xyz ? "X" : "R";
            const char* c1 = xyz ? "Y" : "G";
            const char* c2 = xyz ? "Z" : "B";
            chs.push_back({pfx + c0, l.data, l.channels, 0u});
            chs.push_back({pfx + c1, l.data, l.channels, 1u});
            chs.push_back({pfx + c2, l.data, l.channels, 2u});
            if (l.channels == 4u) {
                chs.push_back({pfx + "A", l.data, l.channels, 3u});
            }
        }
    }
    if (chs.empty()) return false;

    std::sort(chs.begin(), chs.end(),
              [](const ExrChannelEntry& a, const ExrChannelEntry& b) { return a.name < b.name; });

    std::ofstream os(path, std::ios::binary);
    if (!os) {
        std::fprintf(stderr, "Failed to open EXR for writing: %s\n", path.c_str());
        return false;
    }

    // Magic + Version 2
    WriteVal<uint32_t>(os, 20000630u);
    WriteVal<uint32_t>(os, 2u);

    int32_t chListBytes = 1; // trailing null byte
    for (const ExrChannelEntry& c : chs) {
        chListBytes += static_cast<int32_t>(c.name.size() + 1u + 16u);
    }
    WriteAttrHeader(os, "channels", "chlist", chListBytes);
    for (const ExrChannelEntry& c : chs) {
        WriteBytes(os, c.name.c_str(), c.name.size() + 1u);
        WriteVal<int32_t>(os, 2); // FLOAT
        WriteVal<uint8_t>(os, 0);
        uint8_t pad[3] = {0, 0, 0};
        WriteBytes(os, pad, 3);
        WriteVal<int32_t>(os, 1);
        WriteVal<int32_t>(os, 1);
    }
    WriteVal<uint8_t>(os, 0);

    WriteAttrHeader(os, "compression", "compression", 1);
    WriteVal<uint8_t>(os, 0); // NO_COMPRESSION

    int32_t w = static_cast<int32_t>(width);
    int32_t h = static_cast<int32_t>(height);
    int32_t box[4] = {0, 0, w - 1, h - 1};
    WriteAttrHeader(os, "dataWindow", "box2i", 16);
    WriteBytes(os, box, 16);
    WriteAttrHeader(os, "displayWindow", "box2i", 16);
    WriteBytes(os, box, 16);

    WriteAttrHeader(os, "lineOrder", "lineOrder", 1);
    WriteVal<uint8_t>(os, 0); // INCREASING_Y

    WriteAttrHeader(os, "pixelAspectRatio", "float", 4);
    WriteVal<float>(os, 1.0f);

    WriteAttrHeader(os, "screenWindowCenter", "v2f", 8);
    WriteVal<float>(os, 0.0f);
    WriteVal<float>(os, 0.0f);

    WriteAttrHeader(os, "screenWindowWidth", "float", 4);
    WriteVal<float>(os, 1.0f);

    for (const ExrStringAttr& attr : stringAttrs) {
        if (attr.name.empty()) continue;
        WriteAttrHeader(os, attr.name.c_str(), "string", static_cast<int32_t>(attr.value.size()));
        if (!attr.value.empty()) {
            WriteBytes(os, attr.value.data(), attr.value.size());
        }
    }

    WriteVal<uint8_t>(os, 0); // End of header

    uint64_t offsetTablePos = static_cast<uint64_t>(os.tellp());
    uint64_t scanlineDataBytes =
        static_cast<uint64_t>(width) * static_cast<uint64_t>(chs.size()) * sizeof(float);
    uint64_t chunkSize = 8 + scanlineDataBytes;
    uint64_t firstChunkOffset = offsetTablePos + static_cast<uint64_t>(height) * sizeof(uint64_t);

    for (uint32_t y = 0; y < height; ++y) {
        WriteVal<uint64_t>(os, firstChunkOffset + static_cast<uint64_t>(y) * chunkSize);
    }

    std::vector<float> rowBuf(width);
    for (uint32_t y = 0; y < height; ++y) {
        WriteVal<int32_t>(os, static_cast<int32_t>(y));
        WriteVal<int32_t>(os, static_cast<int32_t>(scanlineDataBytes));
        for (const ExrChannelEntry& c : chs) {
            const float* srcRow = c.data + static_cast<size_t>(y) * width * c.stride + c.comp;
            for (uint32_t x = 0; x < width; ++x) {
                rowBuf[x] = srcRow[static_cast<size_t>(x) * c.stride];
            }
            WriteBytes(os, rowBuf.data(), static_cast<size_t>(width) * sizeof(float));
        }
    }

    return os.good();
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
    if (!multilayer) {
        return SaveEXR(path, width, height, hExr.data());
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
    for (size_t si = 0; si < pixels; ++si) {
        hSmp[si] = static_cast<float>(hSmpU32[si]);
    }

    std::vector<ExrLayer> layers = {
        {"", hExr.data(), 3u},
        {"albedo", hAlb.data(), 3u},
        {"normal", hNrm.data(), 3u},
        {"position", hPos.data(), 3u},
        {"depth", hDep.data(), 1u},
        {"direct", hDir.data(), 3u},
        {"indirect", hInd.data(), 3u},
        {"volume", hVol.data(), 3u},
        {"volumeScatter", hVolScat.data(), 3u},
        {"roughness", hRgh.data(), 1u},
        {"metallic", hMet.data(), 1u},
        {"objectId", hOid.data(), 1u},
        {"motion", hMot.data(), 2u},
        {"samples", hSmp.data(), 1u},
        {"error", hErr.data(), 1u},
    };
    std::vector<float> hAlpha;
    if (film.passBuffers.HasAlpha() &&
        DownloadFilmFloatBuf(film.passBuffers.linearAlpha, pixels, &hAlpha)) {
        layers.push_back({"alpha", hAlpha.data(), 1u});
    }
    std::vector<float> hShadowCatcher;
    if (film.passBuffers.HasShadowCatcher() &&
        DownloadFilmFloatBuf(film.passBuffers.linearShadowCatcher, rgbCount, &hShadowCatcher)) {
        layers.push_back({"shadowCatcher", hShadowCatcher.data(), 3u});
    }

    const size_t planePixels = std::max<size_t>(pixels, film.passBuffers.hostView.filmPixelCount);
    std::vector<float> hLightGroups;
    if (film.passBuffers.HasLightGroups() && film.passBuffers.lightGroupCount > 0u) {
        const size_t totalFloats =
            static_cast<size_t>(film.passBuffers.lightGroupCount) * planePixels * 3u;
        if (DownloadFilmFloatBuf(film.passBuffers.linearLightGroups, totalFloats, &hLightGroups)) {
            for (uint32_t g = 0u; g < film.passBuffers.lightGroupCount; ++g) {
                std::string gName = (g < film.passBuffers.lightGroupNames.size() &&
                                     !film.passBuffers.lightGroupNames[g].empty())
                                        ? film.passBuffers.lightGroupNames[g]
                                        : ("group_" + std::to_string(g));
                layers.push_back({"lightgroup_" + gName,
                                  hLightGroups.data() + static_cast<size_t>(g) * planePixels * 3u,
                                  3u});
            }
        }
    }

    std::vector<float> hLpe;
    if (film.passBuffers.HasLpe() && film.passBuffers.lpeCount > 0u) {
        const size_t totalFloats =
            static_cast<size_t>(film.passBuffers.lpeCount) * planePixels * 3u;
        if (DownloadFilmFloatBuf(film.passBuffers.linearLpe, totalFloats, &hLpe)) {
            for (uint32_t k = 0u; k < film.passBuffers.lpeCount; ++k) {
                std::string lName =
                    (k < film.passBuffers.lpeNames.size() && !film.passBuffers.lpeNames[k].empty())
                        ? film.passBuffers.lpeNames[k]
                        : ("lpe_" + std::to_string(k));
                layers.push_back(
                    {"lpe_" + lName, hLpe.data() + static_cast<size_t>(k) * planePixels * 3u, 3u});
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
                char buf[32];
                std::snprintf(buf, sizeof(buf), "crypto_object%02u", l);
                layers.push_back(
                    {buf, hCryptoObj.data() + static_cast<size_t>(l) * planePixels * 4u, 4u});
            }
            std::string pfx = "cryptomatte/" + CryptoLayerPrefixId("crypto_object") + "/";
            stringAttrs.push_back({pfx + "name", "crypto_object"});
            stringAttrs.push_back({pfx + "hash", "MurmurHash3_32"});
            stringAttrs.push_back({pfx + "conversion", "uint32_to_float32"});
            stringAttrs.push_back({pfx + "manifest", film.passBuffers.cryptoObjManifest.empty()
                                                         ? "{}"
                                                         : film.passBuffers.cryptoObjManifest});
        }
        if (DownloadFilmFloatBuf(film.passBuffers.linearCryptoMat, totalFloats, &hCryptoMat)) {
            for (uint32_t l = 0u; l < kCryptoLayerCount; ++l) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "crypto_material%02u", l);
                layers.push_back(
                    {buf, hCryptoMat.data() + static_cast<size_t>(l) * planePixels * 4u, 4u});
            }
            std::string pfx = "cryptomatte/" + CryptoLayerPrefixId("crypto_material") + "/";
            stringAttrs.push_back({pfx + "name", "crypto_material"});
            stringAttrs.push_back({pfx + "hash", "MurmurHash3_32"});
            stringAttrs.push_back({pfx + "conversion", "uint32_to_float32"});
            stringAttrs.push_back({pfx + "manifest", film.passBuffers.cryptoMatManifest.empty()
                                                         ? "{}"
                                                         : film.passBuffers.cryptoMatManifest});
        }
    }

    return SaveMultiLayerEXR(path, width, height, layers, stringAttrs);
}

} // namespace pbrt
