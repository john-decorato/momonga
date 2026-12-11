#include "display/image_io.hpp"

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
                       const std::vector<ExrLayer>& layers) {
    if (width == 0 || height == 0 || layers.empty()) return false;

    std::vector<ExrChannelEntry> chs;
    for (const ExrLayer& l : layers) {
        if (l.data == nullptr) continue;
        std::string pfx = l.prefix.empty() ? "" : (l.prefix + ".");
        if (l.channels == 1u) {
            std::string suffix = (l.prefix == "depth" || l.prefix == "Z") ? "Z" : "Y";
            chs.push_back({pfx + suffix, l.data, 1u, 0u});
        } else if (l.channels == 2u) {
            chs.push_back({pfx + "X", l.data, 2u, 0u});
            chs.push_back({pfx + "Y", l.data, 2u, 1u});
        } else if (l.channels >= 3u) {
            bool xyz = (l.prefix == "normal" || l.prefix == "N" || l.prefix == "position" ||
                        l.prefix == "P");
            const char* c0 = xyz ? "X" : "R";
            const char* c1 = xyz ? "Y" : "G";
            const char* c2 = xyz ? "Z" : "B";
            chs.push_back({pfx + c0, l.data, l.channels, 0u});
            chs.push_back({pfx + c1, l.data, l.channels, 1u});
            chs.push_back({pfx + c2, l.data, l.channels, 2u});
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

    const std::vector<ExrLayer> layers = {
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
    return SaveMultiLayerEXR(path, width, height, layers);
}

} // namespace pbrt
