#include "test_harness.hpp"

#include "core/math.cuh"
#include "materials/material.cuh"
#include "materials/medium_stack.cuh"
#include "media/equiangular.cuh"
#include "media/phase.cuh"
#include "media/volume_grid.hpp"
#include "sampling/sampler.cuh"
#include "scene/loaders/pbrt_loader.hpp"
#include "scene/loaders/usd_loader.hpp"
#include "scene/scene_geometry.hpp"
#include "scene/scene_loader.hpp"
#include "spectral/spectrum.cuh"

#include <blosc.h>
#include <nanovdb/NanoVDB.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace pbrt_tests {

using namespace pbrt;

bool TestP24VolumeFormatsAndSparseBricks() {
    auto refTrilinearScalar = [](const std::vector<float>& vals, uint32_t nx, uint32_t ny,
                                 uint32_t nz, const Vec3f& uvw) -> float {
        float gx = Clamp(uvw.x * static_cast<float>(nx) - 0.5f, 0.0f, static_cast<float>(nx - 1u));
        float gy = Clamp(uvw.y * static_cast<float>(ny) - 0.5f, 0.0f, static_cast<float>(ny - 1u));
        float gz = Clamp(uvw.z * static_cast<float>(nz) - 0.5f, 0.0f, static_cast<float>(nz - 1u));
        uint32_t x0 = static_cast<uint32_t>(std::floor(gx));
        uint32_t y0 = static_cast<uint32_t>(std::floor(gy));
        uint32_t z0 = static_cast<uint32_t>(std::floor(gz));
        uint32_t x1 = std::min(x0 + 1u, nx - 1u);
        uint32_t y1 = std::min(y0 + 1u, ny - 1u);
        uint32_t z1 = std::min(z0 + 1u, nz - 1u);
        float fx = gx - static_cast<float>(x0);
        float fy = gy - static_cast<float>(y0);
        float fz = gz - static_cast<float>(z0);
        auto at = [&](uint32_t x, uint32_t y, uint32_t z) {
            return vals[(static_cast<size_t>(z) * ny + y) * nx + x];
        };
        float x00 = Lerp(fx, at(x0, y0, z0), at(x1, y0, z0));
        float x10 = Lerp(fx, at(x0, y1, z0), at(x1, y1, z0));
        float x01 = Lerp(fx, at(x0, y0, z1), at(x1, y0, z1));
        float x11 = Lerp(fx, at(x0, y1, z1), at(x1, y1, z1));
        return Lerp(fz, Lerp(fy, x00, x10), Lerp(fy, x01, x11));
    };

    // 1. Build a multi-channel sparse 32x32x32 volume (only ~20% occupied) + rotated affine xform
    HostVolumeGrid src;
    src.nx = 32u;
    src.ny = 32u;
    src.nz = 32u;
    src.bMin = Point3f(-1.0f, -1.0f, -1.0f);
    src.bMax = Point3f(1.0f, 1.0f, 1.0f);
    const size_t nVox = 32u * 32u * 32u;
    src.density.assign(nVox, 0.0f);
    src.temperature.assign(nVox, 0.0f);
    src.albedo.assign(nVox * 3u, 0.0f);
    src.velocity.assign(nVox * 3u, 0.0f);
    src.gGrid.assign(nVox, 0.0f);

    // Populate two active corners (0..7)^3 and (24..31)^3 -> 2/64 bricks (3.1%) active + border
    // neighbors, leaving > 60% bricks empty while spanning full [0..31]^3 index bounding box!
    for (uint32_t z = 0u; z < 32u; ++z) {
        for (uint32_t y = 0u; y < 32u; ++y) {
            for (uint32_t x = 0u; x < 32u; ++x) {
                const bool inCornerA = (x < 7u && y < 7u && z < 7u);
                const bool inCornerB = (x >= 25u && y >= 25u && z >= 25u);
                if (!inCornerA && !inCornerB) continue;
                size_t idx = (static_cast<size_t>(z) * 32u + y) * 32u + x;
                float u = static_cast<float>(x) / 31.0f;
                float v = static_cast<float>(y) / 31.0f;
                float w = static_cast<float>(z) / 31.0f;
                src.density[idx] = 0.25f + 0.5f * u + 0.25f * v;
                src.temperature[idx] = 0.4f + 0.6f * w;
                src.albedo[idx * 3u + 0u] = 0.9f;
                src.albedo[idx * 3u + 1u] = 0.35f + 0.25f * u;
                src.albedo[idx * 3u + 2u] = 0.15f + 0.35f * v;
                src.velocity[idx * 3u + 0u] = 0.5f * (u - 0.5f);
                src.velocity[idx * 3u + 1u] = 1.25f;
                src.velocity[idx * 3u + 2u] = -0.3f * w;
                src.gGrid[idx] = -0.4f + 0.8f * w;
            }
        }
    }

    Mat4f rotXform = Mat4f::Translate(Vec3f(1.5f, -0.5f, 0.25f)) *
                     Mat4f::Rotate(30.0f, Vec3f(0.0f, 1.0f, 0.0f)) *
                     Mat4f::Scale(Vec3f(1.2f, 0.8f, 1.0f));
    src.worldFromVolume = Affine3x4::FromMat4f(rotXform);
    TEST_ASSERT(src.HasNonIdentityTransform(), "Expected rotated volume to report non-identity");

    // 2. Real OpenVDB (.vdb) ZLIB compressed multi-grid + affine transform round-trip
    std::string vdbPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_roundtrip.vdb";
    TempFileGuard vdbGuard(vdbPath);
    TEST_ASSERT(SaveVdbFile(vdbPath, src, true), "SaveVdbFile failed");
    HostVolumeGrid vdbLoaded;
    TEST_ASSERT(LoadVolumeFile(vdbPath, &vdbLoaded), "LoadVolumeFile(.vdb) failed");
    TEST_ASSERT(vdbLoaded.nx == src.nx && vdbLoaded.ny == src.ny && vdbLoaded.nz == src.nz,
                "OpenVDB round-trip dimensions mismatch");
    TEST_ASSERT(vdbLoaded.temperature.size() == nVox && vdbLoaded.albedo.size() == nVox * 3u &&
                    vdbLoaded.velocity.size() == nVox * 3u && vdbLoaded.gGrid.size() == nVox,
                "OpenVDB multi-grid channel extraction incomplete");
    TEST_ASSERT(vdbLoaded.HasNonIdentityTransform(),
                "OpenVDB AffineMap transform was not preserved");
    float maxVdbErr = 0.0f;
    for (size_t i = 0u; i < nVox; ++i) {
        maxVdbErr = std::max(maxVdbErr, std::fabs(vdbLoaded.density[i] - src.density[i]));
        maxVdbErr = std::max(maxVdbErr, std::fabs(vdbLoaded.temperature[i] - src.temperature[i]));
        maxVdbErr = std::max(maxVdbErr, std::fabs(vdbLoaded.gGrid[i] - src.gGrid[i]));
        for (size_t c = 0u; c < 3u; ++c) {
            maxVdbErr = std::max(maxVdbErr,
                                 std::fabs(vdbLoaded.albedo[i * 3u + c] - src.albedo[i * 3u + c]));
            maxVdbErr = std::max(
                maxVdbErr, std::fabs(vdbLoaded.velocity[i * 3u + c] - src.velocity[i * 3u + c]));
        }
    }
    TEST_ASSERT(maxVdbErr < 1e-5f, "OpenVDB round-trip voxel values drifted");

    // 3. Standard sparse NanoVDB (.nvdb) raw NanoVDB0 AND compressed NanoVDB1 round-trip
    for (int mode = 0; mode < 2; ++mode) {
        const bool zip = (mode == 1);
        std::string nvdbPath = std::string(PBRT_SOURCE_DIR) +
                               (zip ? "/build/test_p24_zip.nvdb" : "/build/test_p24_raw.nvdb");
        TempFileGuard nvdbGuard(nvdbPath);
        TEST_ASSERT(SaveNanoVdbFile(nvdbPath, src, zip), "SaveNanoVdbFile failed");
        HostVolumeGrid nvdbLoaded;
        TEST_ASSERT(LoadVolumeFile(nvdbPath, &nvdbLoaded), "LoadVolumeFile(.nvdb) failed");
        TEST_ASSERT(nvdbLoaded.nx == src.nx && nvdbLoaded.ny == src.ny && nvdbLoaded.nz == src.nz,
                    "NanoVDB round-trip dimensions mismatch");
        TEST_ASSERT(nvdbLoaded.temperature.size() == nVox &&
                        nvdbLoaded.albedo.size() == nVox * 3u &&
                        nvdbLoaded.velocity.size() == nVox * 3u,
                    "NanoVDB multi-grid channels missing");
        TEST_ASSERT(nvdbLoaded.HasNonIdentityTransform(), "NanoVDB affine Map not preserved");
        float maxNvdbErr = 0.0f;
        for (size_t i = 0u; i < nVox; ++i) {
            maxNvdbErr = std::max(maxNvdbErr, std::fabs(nvdbLoaded.density[i] - src.density[i]));
            maxNvdbErr =
                std::max(maxNvdbErr, std::fabs(nvdbLoaded.temperature[i] - src.temperature[i]));
            for (size_t c = 0u; c < 3u; ++c) {
                maxNvdbErr = std::max(
                    maxNvdbErr, std::fabs(nvdbLoaded.albedo[i * 3u + c] - src.albedo[i * 3u + c]));
                maxNvdbErr = std::max(maxNvdbErr, std::fabs(nvdbLoaded.velocity[i * 3u + c] -
                                                            src.velocity[i * 3u + c]));
            }
        }
        TEST_ASSERT(maxNvdbErr < 1e-5f, "NanoVDB round-trip voxel values drifted");
    }

    // 3b. Upstream NanoVDB ReadAccessor ABI check + Blosc-compressed .nvdb (LZ4 + BloscLZ)
    {
        std::string rawPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_abi_raw.nvdb";
        std::string bloscPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_blosc.nvdb";
        TempFileGuard rawGuard(rawPath);
        TempFileGuard bloscGuard(bloscPath);
        TEST_ASSERT(SaveNanoVdbFile(rawPath, src, false), "SaveNanoVdbFile raw for Blosc failed");

        std::vector<uint8_t> rawBytes;
        {
            std::ifstream ifs(rawPath, std::ios::binary | std::ios::ate);
            TEST_ASSERT(ifs.is_open(), "Failed to read raw NanoVDB buffer");
            rawBytes.resize(static_cast<size_t>(ifs.tellg()));
            ifs.seekg(0);
            ifs.read(reinterpret_cast<char*>(rawBytes.data()),
                     static_cast<std::streamsize>(rawBytes.size()));
        }

        // Verify raw buffer directly via upstream nanovdb::NanoGrid + ReadAccessor and re-pack with
        // Blosc (alternating LZ4+byte-shuffle and BloscLZ+bit-shuffle)
        struct alignas(NANOVDB_DATA_ALIGNMENT) Block32 {
            uint8_t b[NANOVDB_DATA_ALIGNMENT]{};
        };
        std::vector<nanovdb::io::FileMetaData> metas;
        std::vector<std::string> names;
        std::vector<std::vector<uint8_t>> compGrids;
        size_t cursor = 0u;
        bool checkedDensityAcc = false;
        bool checkedAlbedoAcc = false;
        while (cursor + sizeof(nanovdb::GridData) <= rawBytes.size()) {
            nanovdb::GridData gd{};
            std::memcpy(&gd, rawBytes.data() + cursor, sizeof(gd));
            TEST_ASSERT(gd.isValid() && cursor + gd.mGridSize <= rawBytes.size(),
                        "Saved NanoVDB GridData failed upstream isValid()");
            const size_t gSize = static_cast<size_t>(gd.mGridSize);
            std::vector<Block32> aligned((gSize + NANOVDB_DATA_ALIGNMENT - 1u) /
                                         NANOVDB_DATA_ALIGNMENT);
            std::memcpy(aligned.data(), rawBytes.data() + cursor, gSize);
            const auto* alignedGd = reinterpret_cast<const nanovdb::GridData*>(aligned.data());
            const std::string gName = alignedGd->gridName();
            if (gName == "density") {
                const auto* g = reinterpret_cast<const nanovdb::NanoGrid<float>*>(alignedGd);
                auto acc = g->getAccessor();
                const float got = acc.getValue(nanovdb::Coord(10, 12, 14));
                const float want = src.density[(14u * 32u + 12u) * 32u + 10u];
                TEST_ASSERT(std::fabs(got - want) < 1e-5f,
                            "Upstream NanoVDB ReadAccessor<float> value mismatch");
                checkedDensityAcc = true;
            } else if (gName == "albedo") {
                const auto* g =
                    reinterpret_cast<const nanovdb::NanoGrid<nanovdb::Vec3f>*>(alignedGd);
                auto acc = g->getAccessor();
                const nanovdb::Vec3f got = acc.getValue(nanovdb::Coord(10, 12, 14));
                const size_t idx = (14u * 32u + 12u) * 32u + 10u;
                TEST_ASSERT(std::fabs(got[0] - src.albedo[idx * 3u + 0u]) < 1e-5f &&
                                std::fabs(got[1] - src.albedo[idx * 3u + 1u]) < 1e-5f &&
                                std::fabs(got[2] - src.albedo[idx * 3u + 2u]) < 1e-5f,
                            "Upstream NanoVDB ReadAccessor<Vec3f> value mismatch");
                checkedAlbedoAcc = true;
            }

            const bool useBitShuffle = (metas.size() % 2u) == 1u;
            std::vector<uint8_t> comp(gSize + BLOSC_MAX_OVERHEAD);
            const int cBytes = blosc_compress_ctx(
                5, useBitShuffle ? BLOSC_BITSHUFFLE : BLOSC_SHUFFLE, 4, gSize, aligned.data(),
                comp.data(), comp.size(),
                useBitShuffle ? BLOSC_BLOSCLZ_COMPNAME : BLOSC_LZ4_COMPNAME, 0, 1);
            TEST_ASSERT(cBytes > 0, "blosc_compress_ctx failed for NanoVDB test");
            comp.resize(static_cast<size_t>(cBytes));

            nanovdb::io::FileMetaData meta{};
            meta.gridSize = gSize;
            meta.fileSize = comp.size();
            meta.gridType = alignedGd->mGridType;
            meta.gridClass = alignedGd->mGridClass;
            meta.worldBBox = alignedGd->mWorldBBox;
            meta.voxelSize = alignedGd->mVoxelSize;
            meta.nameSize = static_cast<uint32_t>(gName.size());
            meta.codec = nanovdb::io::Codec::BLOSC;
            meta.version = alignedGd->mVersion;
            metas.push_back(meta);
            names.push_back(gName);
            compGrids.push_back(std::move(comp));
            cursor += gSize;
        }
        TEST_ASSERT(checkedDensityAcc && checkedAlbedoAcc && metas.size() == 5u,
                    "Expected upstream NanoVDB ReadAccessor checks on all 5 saved grids");

        {
            std::ofstream ofs(bloscPath, std::ios::binary | std::ios::trunc);
            const nanovdb::io::FileHeader head{NANOVDB_MAGIC_FILE, nanovdb::Version(),
                                               static_cast<uint16_t>(metas.size()),
                                               nanovdb::io::Codec::BLOSC};
            ofs.write(reinterpret_cast<const char*>(&head), sizeof(head));
            for (size_t i = 0u; i < metas.size(); ++i) {
                ofs.write(reinterpret_cast<const char*>(&metas[i]), sizeof(metas[i]));
                ofs.write(names[i].data(), static_cast<std::streamsize>(names[i].size()));
            }
            for (const auto& cb : compGrids) {
                ofs.write(reinterpret_cast<const char*>(cb.data()),
                          static_cast<std::streamsize>(cb.size()));
            }
            TEST_ASSERT(ofs.good(), "Failed writing Blosc NanoVDB test file");
        }

        HostVolumeGrid bloscLoaded;
        TEST_ASSERT(LoadVolumeFile(bloscPath, &bloscLoaded),
                    "LoadVolumeFile failed on Blosc-compressed .nvdb");
        TEST_ASSERT(bloscLoaded.nx == src.nx && bloscLoaded.ny == src.ny &&
                        bloscLoaded.nz == src.nz && bloscLoaded.HasNonIdentityTransform(),
                    "Blosc NanoVDB dimensions or transform mismatch");
        float maxBloscErr = 0.0f;
        for (size_t i = 0u; i < nVox; ++i) {
            maxBloscErr = std::max(maxBloscErr, std::fabs(bloscLoaded.density[i] - src.density[i]));
            maxBloscErr =
                std::max(maxBloscErr, std::fabs(bloscLoaded.temperature[i] - src.temperature[i]));
            for (size_t c = 0u; c < 3u; ++c) {
                maxBloscErr = std::max(maxBloscErr, std::fabs(bloscLoaded.albedo[i * 3u + c] -
                                                              src.albedo[i * 3u + c]));
                maxBloscErr = std::max(maxBloscErr, std::fabs(bloscLoaded.velocity[i * 3u + c] -
                                                              src.velocity[i * 3u + c]));
            }
        }
        TEST_ASSERT(maxBloscErr < 1e-5f, "Blosc NanoVDB decoded voxel values drifted");
    }

    // 3c. Blosc-compressed OpenVDB (.vdb) leaf decode (LZ4 + byte-shuffle)
    {
        HostVolumeGrid smallVol;
        smallVol.nx = 8u;
        smallVol.ny = 8u;
        smallVol.nz = 8u;
        smallVol.bMin = Point3f(0.0f, 0.0f, 0.0f);
        smallVol.bMax = Point3f(1.0f, 1.0f, 1.0f);
        smallVol.density.resize(512u);
        for (size_t i = 0u; i < 512u; ++i) {
            smallVol.density[i] = 0.1f + 0.002f * static_cast<float>(i);
        }
        std::string vdbBloscPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_blosc.vdb";
        TempFileGuard vdbBloscGuard(vdbBloscPath);
        TEST_ASSERT(SaveVdbFile(vdbBloscPath, smallVol, false),
                    "SaveVdbFile uncompressed for Blosc test failed");

        std::vector<uint8_t> bytes;
        {
            std::ifstream ifs(vdbBloscPath, std::ios::binary | std::ios::ate);
            TEST_ASSERT(ifs.is_open(), "Failed reopening VDB for Blosc patch");
            bytes.resize(static_cast<size_t>(ifs.tellg()));
            ifs.seekg(0);
            ifs.read(reinterpret_cast<char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
        }
        size_t pos = 8u + 4u + 4u + 4u + 1u + 36u + 4u + 4u;
        for (int s = 0; s < 3; ++s) {
            uint32_t len = 0u;
            std::memcpy(&len, bytes.data() + pos, 4u);
            pos += 4u + len;
        }
        int64_t gridPos = 0;
        int64_t blockPos = 0;
        std::memcpy(&gridPos, bytes.data() + pos + 0u, 8u);
        std::memcpy(&blockPos, bytes.data() + pos + 8u, 8u);

        // Locate the 3 uncompressed value blobs (upper 32768f, lower 4096f, leaf 512f) and wrap
        // them in OpenVDB Blosc format (int64_t cLen + Blosc chunk).
        std::vector<uint8_t> out(bytes.begin(), bytes.begin() + static_cast<size_t>(gridPos));
        const uint32_t bloscComp = 0x4u;
        const auto appendBytes = [&](const void* srcPtr, size_t n) {
            const auto* p = static_cast<const uint8_t*>(srcPtr);
            out.insert(out.end(), p, p + n);
        };
        const auto appendBloscBlob = [&](const uint8_t* rawPtr, size_t rawLen, const char* compName,
                                         int shuffle) {
            std::vector<uint8_t> comp(rawLen + BLOSC_MAX_OVERHEAD);
            const int cBytes = blosc_compress_ctx(5, shuffle, 4, rawLen, rawPtr, comp.data(),
                                                  comp.size(), compName, 0, 1);
            TEST_ASSERT(cBytes > 0, "blosc_compress_ctx failed for OpenVDB blob");
            const int64_t cLen64 = static_cast<int64_t>(cBytes);
            appendBytes(&cLen64, 8u);
            appendBytes(comp.data(), static_cast<size_t>(cBytes));
            return true;
        };

        appendBytes(&bloscComp, 4u);
        // Copy grid meta + transform + root header + upper origin + upper masks + metaAll
        // Upper values start at blockPos - 64 - (4096*4) - 1 - 512 - 512 - (32768*4)
        const size_t leafValOff = static_cast<size_t>(blockPos) + 64u + 1u;
        const size_t lowerValOff = static_cast<size_t>(blockPos) - 64u - 4096u * 4u;
        const size_t upperValOff = lowerValOff - 1u - 512u - 512u - 32768u * 4u;
        appendBytes(bytes.data() + static_cast<size_t>(gridPos) + 4u,
                    upperValOff - (static_cast<size_t>(gridPos) + 4u));
        TEST_ASSERT(appendBloscBlob(bytes.data() + upperValOff, 32768u * 4u, BLOSC_LZ4_COMPNAME,
                                    BLOSC_SHUFFLE),
                    "Blosc compress upper failed");
        appendBytes(bytes.data() + upperValOff + 32768u * 4u,
                    lowerValOff - (upperValOff + 32768u * 4u));
        TEST_ASSERT(appendBloscBlob(bytes.data() + lowerValOff, 4096u * 4u, BLOSC_BLOSCLZ_COMPNAME,
                                    BLOSC_BITSHUFFLE),
                    "Blosc compress lower failed");
        appendBytes(bytes.data() + lowerValOff + 4096u * 4u,
                    static_cast<size_t>(blockPos) - (lowerValOff + 4096u * 4u));
        const int64_t newBlockPos = static_cast<int64_t>(out.size());
        appendBytes(bytes.data() + static_cast<size_t>(blockPos), 65u);
        TEST_ASSERT(appendBloscBlob(bytes.data() + leafValOff, 512u * 4u, BLOSC_LZ4_COMPNAME,
                                    BLOSC_SHUFFLE),
                    "Blosc compress leaf failed");
        const int64_t newEndPos = static_cast<int64_t>(out.size());
        std::memcpy(out.data() + pos + 8u, &newBlockPos, 8u);
        std::memcpy(out.data() + pos + 16u, &newEndPos, 8u);
        {
            std::ofstream ofs(vdbBloscPath, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(out.data()),
                      static_cast<std::streamsize>(out.size()));
            TEST_ASSERT(ofs.good(), "Failed writing Blosc VDB file");
        }

        HostVolumeGrid vdbBloscLoaded;
        TEST_ASSERT(LoadVolumeFile(vdbBloscPath, &vdbBloscLoaded),
                    "LoadVolumeFile failed on Blosc-compressed .vdb");
        TEST_ASSERT(vdbBloscLoaded.nx == 8u && vdbBloscLoaded.ny == 8u && vdbBloscLoaded.nz == 8u,
                    "Blosc VDB dimensions mismatch");
        float maxVdbBloscErr = 0.0f;
        for (size_t i = 0u; i < 512u; ++i) {
            maxVdbBloscErr = std::max(maxVdbBloscErr,
                                      std::fabs(vdbBloscLoaded.density[i] - smallVol.density[i]));
        }
        TEST_ASSERT(maxVdbBloscErr < 1e-5f, "Blosc VDB decoded voxel values drifted");
    }

    // 4. Multi-channel .vol (float32 + float16, 2/4/5/8 channels) round-trip
    {
        HostVolumeGrid volBase;
        volBase.nx = 8u;
        volBase.ny = 8u;
        volBase.nz = 8u;
        volBase.bMin = Point3f(-0.5f, -0.5f, -0.5f);
        volBase.bMax = Point3f(0.5f, 0.5f, 0.5f);
        const size_t nSmall = 512u;
        volBase.density.resize(nSmall);
        for (size_t i = 0u; i < nSmall; ++i) {
            volBase.density[i] = 0.1f + 0.8f * static_cast<float>(i % 17u) / 16.0f;
        }
        for (int chMode : {2, 4, 5, 8}) {
            HostVolumeGrid g = volBase;
            if (chMode == 2 || chMode == 5 || chMode == 8) {
                g.temperature.resize(nSmall);
                for (size_t i = 0u; i < nSmall; ++i)
                    g.temperature[i] = 0.25f + 0.5f * (i % 5u) / 4.0f;
            }
            if (chMode == 4 || chMode == 5 || chMode == 8) {
                g.albedo.resize(nSmall * 3u);
                for (size_t i = 0u; i < nSmall; ++i) {
                    g.albedo[i * 3u + 0u] = 0.8f;
                    g.albedo[i * 3u + 1u] = 0.4f;
                    g.albedo[i * 3u + 2u] = 0.2f;
                }
            }
            if (chMode == 8) {
                g.velocity.resize(nSmall * 3u);
                for (size_t i = 0u; i < nSmall; ++i) {
                    g.velocity[i * 3u + 0u] = -0.25f;
                    g.velocity[i * 3u + 1u] = 0.75f;
                    g.velocity[i * 3u + 2u] = 0.125f;
                }
            }
            for (int32_t enc : {1, 2}) {
                std::string volPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_ch" +
                                      std::to_string(chMode) + "_e" + std::to_string(enc) + ".vol";
                TempFileGuard volGuard(volPath);
                TEST_ASSERT(SaveVolFile(volPath, g, enc), "SaveVolFile multi-channel failed");
                HostVolumeGrid loaded;
                TEST_ASSERT(LoadVolumeFile(volPath, &loaded), "LoadVolumeFile(.vol) failed");
                const float tol = (enc == 1) ? 1e-5f : 2e-3f;
                TEST_ASSERT(loaded.nx == 8u && loaded.ny == 8u && loaded.nz == 8u,
                            "VOL dimensions mismatch");
                for (size_t i = 0u; i < nSmall; ++i) {
                    TEST_ASSERT(std::fabs(loaded.density[i] - g.density[i]) < tol,
                                "VOL density round-trip mismatch");
                    if (!g.temperature.empty()) {
                        TEST_ASSERT(loaded.temperature.size() == nSmall &&
                                        std::fabs(loaded.temperature[i] - g.temperature[i]) < tol,
                                    "VOL temperature round-trip mismatch");
                    }
                    if (!g.albedo.empty()) {
                        TEST_ASSERT(
                            loaded.albedo.size() == nSmall * 3u &&
                                std::fabs(loaded.albedo[i * 3u + 1u] - g.albedo[i * 3u + 1u]) < tol,
                            "VOL albedo round-trip mismatch");
                    }
                    if (!g.velocity.empty()) {
                        TEST_ASSERT(loaded.velocity.size() == nSmall * 3u &&
                                        std::fabs(loaded.velocity[i * 3u + 1u] -
                                                  g.velocity[i * 3u + 1u]) < tol,
                                    "VOL velocity round-trip mismatch");
                    }
                }
            }
        }
    }

    // 5. Sparse FP16 brick builder: <40% allocation on sparse volume + <2e-3 trilinear accuracy
    HostSparseVolumeData sparseData;
    BuildHostSparseVolumes({src}, &sparseData);
    TEST_ASSERT(sparseData.descs.size() == 1u && sparseData.totalBricks > 0u,
                "BuildHostSparseVolumes produced empty result");
    float allocRatio =
        static_cast<float>(sparseData.allocatedBricks) / static_cast<float>(sparseData.totalBricks);
    TEST_ASSERT(allocRatio < 0.40f, "Sparse brick pool allocated >= 40% of total bricks");

    const GpuSparseVolumeDesc& desc = sparseData.descs[0];
    uint32_t rng = 0x12345678u;
    float maxTriErr = 0.0f;
    for (int s = 0; s < 256; ++s) {
        Vec3f uvw(MediumRand01(rng), MediumRand01(rng), MediumRand01(rng));
        float gotD = SampleSparseVolumeScalar(desc, sparseData.brickTables.data(),
                                              sparseData.brickPool.data(), desc.densityTableOffset,
                                              desc.densityValScale, uvw);
        float refD = refTrilinearScalar(src.density, src.nx, src.ny, src.nz, uvw);
        maxTriErr = std::max(maxTriErr, std::fabs(gotD - refD));

        Vec3f gotVel =
            SampleSparseVolumeVec3(desc, sparseData.brickTables.data(), sparseData.brickPool.data(),
                                   desc.velocityTableOffset, desc.velocityValScale, uvw);
        std::vector<float> velY(nVox);
        for (size_t i = 0u; i < nVox; ++i)
            velY[i] = src.velocity[i * 3u + 1u];
        float refVy = refTrilinearScalar(velY, src.nx, src.ny, src.nz, uvw);
        maxTriErr = std::max(maxTriErr, std::fabs(gotVel.y - refVy));
    }
    TEST_ASSERT(maxTriErr < 2e-3f, "Sparse FP16 brick trilinear error exceeded 2e-3");

    // 6. PBRT MakeNamedMedium (nanovdb/heterogeneous) + USD Volume/OpenVDBAsset loader tests
    {
        std::string pbrtPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_med.pbrt";
        TempFileGuard pbrtGuard(pbrtPath);
        {
            std::ofstream ofs(pbrtPath);
            ofs << "WorldBegin\n"
                << "Translate 2 1 -3\n"
                << "MakeNamedMedium \"cloud\" \"string type\" \"nanovdb\" "
                << "\"string filename\" \"test_p24_roundtrip.vdb\" "
                << "\"rgb sigma_a\" [0.1 0.1 0.1] \"rgb sigma_s\" [1.5 1.5 1.5] "
                << "\"float g\" 0.4 \"float scale\" 2.0\n"
                << "WorldEnd\n";
        }
        SceneData pbrtScene;
        TEST_ASSERT(LoadPbrtScene(pbrtPath, &pbrtScene), "LoadPbrtScene volume-only failed");
        TEST_ASSERT(pbrtScene.media.size() == 1u && pbrtScene.volumes.size() == 1u &&
                        pbrtScene.mediumTransforms.size() == 1u &&
                        pbrtScene.media[0].volumeIdx == 0 && pbrtScene.media[0].transformIdx == 0 &&
                        fabsf(pbrtScene.media[0].densityScale - 2.0f) < 1e-4f,
                    "PBRT MakeNamedMedium heterogeneous/CTM wiring mismatch");

        const std::string usdVol =
            "#usda 1.0\n"
            "def Volume \"SmokeCloud\" {\n"
            "  double3 xformOp:translate = (1.0, 2.0, -1.0)\n"
            "  float3 xformOp:rotateXYZ = (0, 45, 0)\n"
            "  uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateXYZ\"]\n"
            "  def OpenVDBAsset \"density\" {\n"
            "    asset filePath = @test_p24_roundtrip.vdb@\n"
            "    token fieldName = \"density\"\n"
            "  }\n"
            "}\n";
        SceneData usdScene;
        std::string buildDir = std::string(PBRT_SOURCE_DIR) + "/build";
        TEST_ASSERT(LoadUsdFromString(usdVol, buildDir, &usdScene),
                    "LoadUsdFromString volume-only failed");
        TEST_ASSERT(usdScene.media.size() == 1u && usdScene.volumes.size() == 1u &&
                        usdScene.mediumTransforms.size() == 1u &&
                        usdScene.media[0].volumeIdx == 0 && usdScene.media[0].transformIdx == 0,
                    "USD Volume/OpenVDBAsset wiring mismatch");
    }

    std::printf("[PASS] TestP24VolumeFormatsAndSparseBricks (alloc=%.1f%%, vdbErr=%.2e, "
                "triErr=%.2e)\n",
                allocRatio * 100.0f, maxVdbErr, maxTriErr);
    return true;
}

bool TestP24MediumStackAndInterfaceHost() {
    // 1. 6+ nested entries (>4 slots) push/pop integrity + SoA round-trip
    std::vector<GpuMaterial> mats(8u);
    std::vector<GpuMedium> media(4u);
    for (uint32_t i = 0u; i < 8u; ++i) {
        mats[i] = MakeGlassMaterial(Vec3f(1.0f), 1.30f + 0.05f * static_cast<float>(i), 0.0f);
        mats[i].dielectricPriority = (i + 1u) * 10u;
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        media[i] = MakeMeshBoundedHomogeneousMedium(Vec3f(0.1f * static_cast<float>(i + 1u)),
                                                    Vec3f(0.0f), 0.0f, Vec3f(0.0f), 15u + i * 20u);
    }

    MediumStack st = MakeEmptyMediumStack();
    TEST_ASSERT(MediumStackIsEmpty(st), "Empty MediumStack must report empty");
    TEST_ASSERT(ResolveTopDielectricMatId(st) == kAirMediumEntry,
                "Empty MediumStack dielectric matId must be kAirMediumEntry");
    TEST_ASSERT(ResolveTopMediumId(st, nullptr, nullptr, 0u) == -1,
                "Empty MediumStack top medium must be -1");

    // Push 7 distinct entries (5 materials + 2 raw media) out of priority order
    st = PushMediumEntry(st, 1u, false, mats.data(), media.data()); // prio 20
    st = PushMediumEntry(st, 0u, true, mats.data(), media.data());  // prio 15 (raw)
    st = PushMediumEntry(st, 5u, false, mats.data(), media.data()); // prio 60
    st = PushMediumEntry(st, 2u, true, mats.data(), media.data());  // prio 55 (raw)
    st = PushMediumEntry(st, 3u, false, mats.data(), media.data()); // prio 40
    st = PushMediumEntry(st, 6u, false, mats.data(), media.data()); // prio 70
    st = PushMediumEntry(st, 0u, false, mats.data(), media.data()); // prio 10

    const uint32_t expectedIds[7] = {6u, 5u, 2u, 3u, 1u, 0u, 0u};
    const bool expectedRaw[7] = {false, false, true, false, false, true, false};
    for (int s = 0; s < 7; ++s) {
        TEST_ASSERT(MediumStackSlotRefCount(st, s) == 1u, "Expected refCount=1 for 7-deep stack");
        TEST_ASSERT(st.ids[s] == expectedIds[s] && MediumStackSlotIsRaw(st, s) == expectedRaw[s],
                    "7-deep MediumStack priority ordering mismatch");
    }
    TEST_ASSERT(MediumStackSlotRefCount(st, 7) == 0u, "Slot 7 must remain empty");

    // Verify SoA StoreMediumStack / LoadMediumStack round-trip for 7-deep stack
    constexpr uint32_t kCap = 4u;
    std::vector<uint32_t> soaIds(static_cast<size_t>(kCap) * kMaxMediumStackDepth, 0u);
    std::vector<uint64_t> soaMeta(kCap, 0ull);
    StoreMediumStack(soaIds.data(), soaMeta.data(), kCap, 2u, st);
    MediumStack loaded = LoadMediumStack(soaIds.data(), soaMeta.data(), kCap, 2u);
    TEST_ASSERT(loaded.meta == st.meta, "SoA MediumStack meta mismatch");
    for (int s = 0; s < 7; ++s) {
        TEST_ASSERT(loaded.ids[s] == st.ids[s], "SoA MediumStack ids mismatch");
    }
    MediumStack emptySlot = LoadMediumStack(soaIds.data(), soaMeta.data(), kCap, 0u);
    TEST_ASSERT(MediumStackIsEmpty(emptySlot), "Unused SoA slot must load empty");

    // Pop all 7 entries in arbitrary order and confirm exact return to empty
    st = RemoveMediumEntry(st, 2u, true);
    st = RemoveMediumEntry(st, 6u, false);
    st = RemoveMediumEntry(st, 0u, false);
    st = RemoveMediumEntry(st, 5u, false);
    st = RemoveMediumEntry(st, 1u, false);
    st = RemoveMediumEntry(st, 3u, false);
    st = RemoveMediumEntry(st, 0u, true);
    TEST_ASSERT(MediumStackIsEmpty(st) && st.meta == 0ull,
                "Removing all 7 entries must restore exact empty MediumStack");

    // 2. Full 32-bit matId (> 65535) round-trip without 16-bit truncation
    {
        constexpr uint32_t kBigMatA = 0x00020005u;
        constexpr uint32_t kBigMatB = 0x0002000Au;
        std::vector<GpuMaterial> bigMats(kBigMatB + 1u);
        bigMats[kBigMatA] = MakeGlassMaterial(Vec3f(1.0f), 1.33f, 0.0f);
        bigMats[kBigMatA].dielectricPriority = 10u;
        bigMats[kBigMatB] = MakeGlassMaterial(Vec3f(1.0f), 1.52f, 0.0f);
        bigMats[kBigMatB].dielectricPriority = 20u;

        MediumStack bigSt = MakeEmptyMediumStack();
        DielectricInterfaceInfo infoA =
            ResolveDielectricInterface(bigSt, kBigMatA, true, bigMats.data(), media.data());
        TEST_ASSERT(!infoA.isFalseInterface && fabsf(infoA.etaI - 1.0f) < 1e-5f &&
                        fabsf(infoA.etaT - 1.33f) < 1e-5f,
                    "32-bit matId A entry IOR mismatch");
        TEST_ASSERT(ResolveTopDielectricMatId(infoA.transmittedStack) == kBigMatA,
                    "32-bit matId A truncated in MediumStack");

        DielectricInterfaceInfo infoB = ResolveDielectricInterface(
            infoA.transmittedStack, kBigMatB, true, bigMats.data(), media.data());
        TEST_ASSERT(!infoB.isFalseInterface && fabsf(infoB.etaI - 1.33f) < 1e-5f &&
                        fabsf(infoB.etaT - 1.52f) < 1e-5f,
                    "32-bit matId B nested entry IOR mismatch");
        TEST_ASSERT(ResolveTopDielectricMatId(infoB.transmittedStack) == kBigMatB &&
                        infoB.transmittedStack.ids[1] == kBigMatA,
                    "32-bit matId stack order mismatch");
        TEST_ASSERT(infoB.etaIMatId == kBigMatA && infoB.etaTMatId == kBigMatB,
                    "32-bit DielectricInterfaceInfo etaI/etaT matIds truncated");

        uint64_t packedSpec = PackSpectralMediumIds(infoB.etaIMatId, infoB.etaTMatId);
        TEST_ASSERT(UnpackSpectralEtaIMatId(packedSpec) == kBigMatA &&
                        UnpackSpectralEtaTMatId(packedSpec) == kBigMatB,
                    "PackSpectralMediumIds truncated 32-bit matIds");

        StoreMediumStack(soaIds.data(), soaMeta.data(), kCap, 3u, infoB.transmittedStack);
        MediumStack bigLoaded = LoadMediumStack(soaIds.data(), soaMeta.data(), kCap, 3u);
        TEST_ASSERT(bigLoaded.ids[0] == kBigMatB && bigLoaded.ids[1] == kBigMatA,
                    "32-bit matId SoA round-trip failed");
    }

    // 3. Reference counting (push twice -> refCount 2, pop once -> refCount 1, pop twice -> empty)
    {
        MediumStack rc = MakeEmptyMediumStack();
        rc = PushMediumEntry(rc, 2u, false, mats.data(), media.data());
        rc = PushMediumEntry(rc, 2u, false, mats.data(), media.data());
        TEST_ASSERT(MediumStackSlotRefCount(rc, 0) == 2u && MediumStackSlotRefCount(rc, 1) == 0u,
                    "Duplicate push must increment refCount to 2 without duplicating slot");

        // Exiting while refCount==2 must be a false interface leaving refCount==1
        DielectricInterfaceInfo exitFirst =
            ResolveDielectricInterface(rc, 2u, false, mats.data(), media.data());
        TEST_ASSERT(exitFirst.isFalseInterface &&
                        MediumStackSlotRefCount(exitFirst.transmittedStack, 0) == 1u &&
                        ResolveTopDielectricMatId(exitFirst.transmittedStack) == 2u,
                    "First exit of refCount=2 entry must be false interface leaving refCount=1");

        // Second exit transitions back to air
        DielectricInterfaceInfo exitSecond = ResolveDielectricInterface(
            exitFirst.transmittedStack, 2u, false, mats.data(), media.data());
        TEST_ASSERT(!exitSecond.isFalseInterface &&
                        MediumStackIsEmpty(exitSecond.transmittedStack) &&
                        fabsf(exitSecond.etaI - mats[2].eta) < 1e-5f &&
                        fabsf(exitSecond.etaT - 1.0f) < 1e-5f,
                    "Second exit of refCount=2 entry must transition back to air");
    }

    // 4. Deterministic equal-priority tie-breaking regardless of insertion order
    {
        std::vector<GpuMaterial> tieMats(4u);
        tieMats[0] = MakeGlassMaterial(Vec3f(1.0f), 1.40f, 0.0f);
        tieMats[0].dielectricPriority = 25u;
        tieMats[1] = MakeGlassMaterial(Vec3f(1.0f), 1.60f, 0.0f);
        tieMats[1].dielectricPriority = 25u;
        GpuMedium tieMed =
            MakeMeshBoundedHomogeneousMedium(Vec3f(0.2f), Vec3f(0.0f), 0.0f, Vec3f(0.0f), 25u);

        MediumStack stAB = MakeEmptyMediumStack();
        stAB = PushMediumEntry(stAB, 0u, false, tieMats.data(), &tieMed);
        stAB = PushMediumEntry(stAB, 1u, false, tieMats.data(), &tieMed);
        stAB = PushMediumEntry(stAB, 0u, true, tieMats.data(), &tieMed);

        MediumStack stBA = MakeEmptyMediumStack();
        stBA = PushMediumEntry(stBA, 0u, true, tieMats.data(), &tieMed);
        stBA = PushMediumEntry(stBA, 1u, false, tieMats.data(), &tieMed);
        stBA = PushMediumEntry(stBA, 0u, false, tieMats.data(), &tieMed);

        TEST_ASSERT(stAB.meta == stBA.meta && stAB.ids[0] == stBA.ids[0] &&
                        stAB.ids[1] == stBA.ids[1] && stAB.ids[2] == stBA.ids[2],
                    "Equal-priority tie-breaking must be independent of push order");
        TEST_ASSERT(stAB.ids[0] == 0u && !MediumStackSlotIsRaw(stAB, 0) && stAB.ids[1] == 1u &&
                        !MediumStackSlotIsRaw(stAB, 1) && stAB.ids[2] == 0u &&
                        MediumStackSlotIsRaw(stAB, 2),
                    "Tie-break order must be (priority DESC, isRaw ASC, id ASC)");
    }

    // 5. Symmetric ResolveMediumInterfaceTransition round-trip (air and exterior medium)
    {
        std::vector<GpuMaterial> ifMats(2u);
        std::vector<GpuMaterialExt> ifExt(2u);
        ifMats[0] = MakeInterfaceMaterial();
        ifMats[0].flags |= kMatFlagHasExt;
        InitDefaultMaterialExt(&ifExt[0]);
        ifExt[0].insideMediumId = 0;
        ifExt[0].outsideMediumId = 1;

        // Starting from air
        MediumStack sAir = MakeEmptyMediumStack();
        MediumStack sIn = ResolveMediumInterfaceTransition(sAir, 0u, true, ifMats.data(),
                                                           ifExt.data(), 2u, media.data());
        TEST_ASSERT(ResolveTopMediumId(sIn, ifMats.data(), ifExt.data(), 2u) == 0,
                    "Entering kInterface must activate insideMediumId");
        MediumStack sOut = ResolveMediumInterfaceTransition(sIn, 0u, false, ifMats.data(),
                                                            ifExt.data(), 2u, media.data());
        TEST_ASSERT(ResolveTopMediumId(sOut, ifMats.data(), ifExt.data(), 2u) == 1,
                    "Exiting kInterface with explicit outsideMediumId must expose outsideMediumId");

        // Starting from exterior medium 1: entering then exiting restores exact stack
        MediumStack sExt0 = MakeSingleRawMediumStack(1u);
        MediumStack sExtIn = ResolveMediumInterfaceTransition(sExt0, 0u, true, ifMats.data(),
                                                              ifExt.data(), 2u, media.data());
        TEST_ASSERT(ResolveTopMediumId(sExtIn, ifMats.data(), ifExt.data(), 2u) == 0,
                    "Entering kInterface from outsideMedium must switch to insideMedium");
        MediumStack sExtOut = ResolveMediumInterfaceTransition(sExtIn, 0u, false, ifMats.data(),
                                                               ifExt.data(), 2u, media.data());
        TEST_ASSERT(sExtOut.meta == sExt0.meta && sExtOut.ids[0] == sExt0.ids[0],
                    "Entering then exiting kInterface from outsideMedium must round-trip exactly");

        // 5b. Glass inside kInterface volume (glassMatId > ifaceMatId at equal & higher raw prio)
        ifMats.resize(3u);
        ifExt.resize(3u);
        ifMats[0] = MakeInterfaceMaterial(10u);
        ifMats[0].flags |= kMatFlagHasExt;
        InitDefaultMaterialExt(&ifExt[0]);
        ifExt[0].insideMediumId = 0;
        ifExt[0].outsideMediumId = 1;
        ifMats[2] = MakeGlassMaterial(Vec3f(1.0f), 1.52f, 0.0f);
        ifMats[2].dielectricPriority = 10u;
        ifMats[2].flags |= kMatFlagHasExt;
        InitDefaultMaterialExt(&ifExt[2]);
        ifExt[2].outsideMediumId = 0;

        std::vector<GpuMedium> hiMedia = media;
        hiMedia[0].priority = 30u; // Higher than glass priority 10

        MediumStack inFog = ResolveMediumInterfaceTransition(
            MakeEmptyMediumStack(), 0u, true, ifMats.data(), ifExt.data(), 3u, hiMedia.data());
        TEST_ASSERT(ResolveTopMediumId(inFog, ifMats.data(), ifExt.data(), 3u) == 0 &&
                        ResolveTopDielectricMatId(inFog, ifMats.data()) == kAirMediumEntry,
                    "kInterface must push raw insideMedium without masking dielectric lookup");

        DielectricInterfaceInfo glassInFog =
            ResolveDielectricInterface(inFog, 2u, true, ifMats.data(), hiMedia.data());
        TEST_ASSERT(!glassInFog.isFalseInterface && fabsf(glassInFog.etaI - 1.0f) < 1e-5f &&
                        fabsf(glassInFog.etaT - 1.52f) < 1e-5f,
                    "Glass inside kInterface volume must NOT become a false interface");
        TEST_ASSERT(ResolveTopDielectricMatId(glassInFog.transmittedStack, ifMats.data()) == 2u,
                    "Raw medium must not mask enclosing dielectric in ResolveTopDielectricMatId");
        StoreMediumStack(soaIds.data(), soaMeta.data(), kCap, 1u, glassInFog.transmittedStack);
        TEST_ASSERT(
            LoadTopDielectricMatId(soaIds.data(), soaMeta.data(), kCap, 1u, ifMats.data()) == 2u,
            "Raw medium must not mask enclosing dielectric in LoadTopDielectricMatId");

        // TransitionDielectricMediumStack handles matExt[glass].outsideMediumId symmetrically
        MediumStack trEnter = TransitionDielectricMediumStack(inFog, 2u, true, ifMats.data(),
                                                              ifExt.data(), 3u, hiMedia.data());
        TEST_ASSERT(!MediumStackHasEntry(trEnter, 0u, true) &&
                        MediumStackHasEntry(trEnter, 2u, false),
                    "Dielectric entry must remove declared outsideMediumId");
        MediumStack trExit = TransitionDielectricMediumStack(trEnter, 2u, false, ifMats.data(),
                                                             ifExt.data(), 3u, hiMedia.data());
        TEST_ASSERT(MediumStackHasEntry(trExit, 0u, true) &&
                        !MediumStackHasEntry(trExit, 2u, false),
                    "Dielectric exit must restore declared outsideMediumId");
    }

    // 6. Non-glass etaI physics: conductor (kMetal) & translucent (kTranslucent) in water vs air
    {
        GpuMaterial chrome = MakeMetalMaterial(Vec3f(3.0f), Vec3f(3.5f), 0.015f);
        GpuMaterial leaf =
            MakeTranslucentMaterial(Vec3f(0.25f, 0.5f, 0.15f), Vec3f(0.15f, 0.35f, 0.08f));
        leaf.specular = Vec3f(1.0f);
        leaf.roughness = 0.2f;
        leaf.eta = 1.5f;
        GpuMaterial water = MakeGlassMaterial(Vec3f(1.0f), 1.33f, 0.0f);
        GpuMaterial sceneMats[3] = {chrome, leaf, water};

        Vec3f wo = Normalize(Vec3f(0.25f, 0.0f, 0.9682458f));
        Vec3f wiRefl = Normalize(Vec3f(-0.25f, 0.0f, 0.9682458f));
        Vec3f wiTrans = Normalize(Vec3f(-0.20f, 0.0f, -0.9797959f));

        Vec3f chromeAir = EvalGlossyBSDF(chrome, wo, wiRefl, nullptr, nullptr, nullptr, 1.0f, 1.0f);
        Vec3f chromeWater =
            EvalGlossyBSDF(chrome, wo, wiRefl, nullptr, nullptr, nullptr, 1.0f, 1.33f);
        Vec3f wh = Normalize(wo + wiRefl);
        float cosH = Dot(wo, wh);
        Vec3f fAirRef = FresnelConductor(cosH, Vec3f(1.0f), chrome.specular, chrome.k);
        Vec3f fWatRef = FresnelConductor(cosH, Vec3f(1.33f), chrome.specular, chrome.k);
        float expectedRatio = fWatRef.x / fAirRef.x;
        float gotRatio = chromeWater.x / chromeAir.x;
        TEST_ASSERT(chromeWater.x < chromeAir.x && fabsf(gotRatio - expectedRatio) < 1e-4f,
                    "Conductor Fresnel in water (etaI=1.33) must match scaled eta/etaI, k/etaI");

        Vec3f leafReflAir = EvalMatteBSDF(leaf, wo, wiRefl, nullptr, 1.0f);
        Vec3f leafReflWater = EvalMatteBSDF(leaf, wo, wiRefl, nullptr, 1.33f);
        Vec3f leafTransAir = EvalMatteBSDF(leaf, wo, wiTrans, nullptr, 1.0f);
        Vec3f leafTransWater = EvalMatteBSDF(leaf, wo, wiTrans, nullptr, 1.33f);
        TEST_ASSERT(leafReflWater.x < leafReflAir.x && leafTransWater.y > leafTransAir.y,
                    "Translucent reflection must decrease and transmission increase in water");

        // Spectral parity for non-glass etaI on both kMetal and kTranslucent
        DeviceSceneView sv{};
        sv.materials = sceneMats;
        SampledWavelengths sw = SampleHeroWavelengths(0.5f);
        float4 specMetAir = EvalGlossyBsdfSpectral4(sv, chrome, 0u, wo, wiRefl, sw, nullptr,
                                                    nullptr, 1.0f, kAirSpectralMediumIds);
        float4 specMetWat =
            EvalGlossyBsdfSpectral4(sv, chrome, 0u, wo, wiRefl, sw, nullptr, nullptr, 1.0f,
                                    PackSpectralMediumIds(2u, kAirMediumEntry));
        TEST_ASSERT(specMetWat.x < specMetAir.x &&
                        fabsf((specMetWat.x / specMetAir.x) - expectedRatio) < 1e-3f,
                    "Spectral kMetal etaI scaling mismatch");

        float4 specLeafReflAir =
            EvalMatteBsdfSpectral4(sv, leaf, 1u, wo, wiRefl, sw, nullptr, kAirMediumEntry);
        float4 specLeafReflWat = EvalMatteBsdfSpectral4(sv, leaf, 1u, wo, wiRefl, sw, nullptr, 2u);
        TEST_ASSERT(specLeafReflWat.x < specLeafReflAir.x,
                    "Spectral kTranslucent etaI scaling mismatch");
    }

    // 7. PBRT MakeNamedMedium + global/per-shape MediumInterface + Material "interface" parsing
    {
        std::string pbrtPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_iface.pbrt";
        TempFileGuard pbrtGuard(pbrtPath);
        {
            std::ofstream ofs(pbrtPath);
            ofs << "MakeNamedMedium \"fog\" \"string type\" \"homogeneous\" "
                << "\"rgb sigma_a\" [0.05 0.05 0.05] \"rgb sigma_s\" [0.1 0.1 0.1] "
                << "\"integer priority\" 5\n"
                << "MakeNamedMedium \"glassFog\" \"string type\" \"homogeneous\" "
                << "\"rgb sigma_a\" [0.2 0.6 0.9] \"rgb sigma_s\" [0.0 0.0 0.0] "
                << "\"integer priority\" 20\n"
                << "MediumInterface \"\" \"fog\"\n"
                << "WorldBegin\n"
                << "MakeNamedMaterial \"nullBound\" \"string type\" \"interface\"\n"
                << "AttributeBegin\n"
                << "  NamedMaterial \"nullBound\"\n"
                << "  MediumInterface \"glassFog\" \"fog\"\n"
                << "  Shape \"trianglemesh\" \"point P\" [0 0 0 1 0 0 0 1 0] \"integer indices\" "
                   "[0 1 2]\n"
                << "AttributeEnd\n"
                << "AttributeBegin\n"
                << "  Material \"interface\"\n"
                << "  MediumInterface \"glassFog\" \"\"\n"
                << "  Shape \"trianglemesh\" \"point P\" [0 0 1 1 0 1 0 1 1] \"integer indices\" "
                   "[0 1 2]\n"
                << "AttributeEnd\n"
                << "AttributeBegin\n"
                << "  Material \"none\"\n"
                << "  MediumInterface \"glassFog\" \"fog\"\n"
                << "  Shape \"trianglemesh\" \"point P\" [0 0 2 1 0 2 0 1 2] \"integer indices\" "
                   "[0 1 2]\n"
                << "AttributeEnd\n"
                << "WorldEnd\n";
        }
        SceneData sc;
        TEST_ASSERT(LoadPbrtScene(pbrtPath, &sc), "LoadPbrtScene MediumInterface failed");
        TEST_ASSERT(sc.media.size() == 2u, "Expected 2 media from PBRT MakeNamedMedium");
        TEST_ASSERT(sc.cameraMediumId == 0,
                    "Pre-WorldBegin MediumInterface must set cameraMediumId");
        TEST_ASSERT(sc.media[0].priority == 5u && sc.media[1].priority == 20u,
                    "MakeNamedMedium integer priority mismatch");
        TEST_ASSERT(sc.media[0].isMeshBounded == 1u && sc.media[1].isMeshBounded == 1u,
                    "MediumInterface-referenced media must set isMeshBounded=1");
        TEST_ASSERT(sc.mesh.shading.size() == 3u, "Expected 3 triangles");

        uint32_t m0 = sc.mesh.shading[0].matId;
        uint32_t m1 = sc.mesh.shading[1].matId;
        uint32_t m2 = sc.mesh.shading[2].matId;
        TEST_ASSERT(m0 != m1,
                    "Distinct MediumInterface pairs must produce distinct material clones");
        TEST_ASSERT(
            static_cast<MaterialType>(sc.materials[m0].type) == MaterialType::kInterface &&
                static_cast<MaterialType>(sc.materials[m1].type) == MaterialType::kInterface &&
                static_cast<MaterialType>(sc.materials[m2].type) == MaterialType::kInterface,
            "Expected MaterialType::kInterface for interface and Material \"none\" shapes");
        TEST_ASSERT(m0 < sc.materialExt.size() && m1 < sc.materialExt.size() &&
                        m2 < sc.materialExt.size(),
                    "Interface material clones must populate materialExt");
        TEST_ASSERT(sc.materialExt[m0].insideMediumId == 1 &&
                        sc.materialExt[m0].outsideMediumId == 0,
                    "First shape MediumInterface inside/outside IDs mismatch");
        TEST_ASSERT(sc.materialExt[m1].insideMediumId == 1 &&
                        sc.materialExt[m1].outsideMediumId == -1,
                    "Second shape MediumInterface inside/outside IDs mismatch");
        TEST_ASSERT(sc.materialExt[m2].insideMediumId == 1 &&
                        sc.materialExt[m2].outsideMediumId == 0,
                    "Material \"none\" MediumInterface inside/outside IDs mismatch");

        // Verify AppendSceneFromFile remaps inside/outside medium IDs and preserves cameraMediumId
        SceneData combined;
        combined.media.push_back(
            MakeMeshBoundedHomogeneousMedium(Vec3f(0.01f), Vec3f(0.0f), 0.0f, Vec3f(0.0f), 1u));
        TEST_ASSERT(AppendSceneFromFile(pbrtPath, &combined),
                    "AppendSceneFromFile on PBRT MediumInterface failed");
        TEST_ASSERT(combined.cameraMediumId == 1,
                    "AppendSceneFromFile must offset cameraMediumId by medOffset");
        uint32_t cm0 = combined.mesh.shading[0].matId;
        TEST_ASSERT(combined.materialExt[cm0].insideMediumId == 2 &&
                        combined.materialExt[cm0].outsideMediumId == 1,
                    "AppendSceneFromFile must remap insideMediumId/outsideMediumId by medOffset");
    }

    // 8. OpenVDB NO_MASK_AND_MINUS_BG (metadata == 1) leaf decoding without stream desync
    {
        HostVolumeGrid src;
        src.nx = 8u;
        src.ny = 8u;
        src.nz = 8u;
        src.bMin = Point3f(0.0f, 0.0f, 0.0f);
        src.bMax = Point3f(1.0f, 1.0f, 1.0f);
        src.density.assign(512u, 0.0f);
        // Active voxels at (0,0,0) -> bit 0 and (2,1,0) -> bit (2<<6)|(1<<3)|0 = 136
        src.density[0] = 3.5f;
        src.density[1u * 8u + 2u] = 7.25f;

        std::string vdbPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_minus_bg.vdb";
        TempFileGuard vdbGuard(vdbPath);
        TEST_ASSERT(SaveVdbFile(vdbPath, src, false), "SaveVdbFile for metadata=1 test failed");

        std::vector<uint8_t> bytes;
        {
            std::ifstream ifs(vdbPath, std::ios::binary | std::ios::ate);
            TEST_ASSERT(ifs.is_open(), "Failed to reopen VDB file for metadata=1 patch");
            std::streamsize sz = ifs.tellg();
            ifs.seekg(0);
            bytes.resize(static_cast<size_t>(sz));
            ifs.read(reinterpret_cast<char*>(bytes.data()), sz);
        }
        // Locate gridPos/blockPos/endPos offsets right after grid header strings
        size_t pos = 8u + 4u + 4u + 4u + 1u + 36u + 4u + 4u;
        for (int s = 0; s < 3; ++s) {
            uint32_t len = 0u;
            std::memcpy(&len, bytes.data() + pos, 4u);
            pos += 4u + len;
        }
        int64_t gridPos = 0;
        int64_t blockPos = 0;
        std::memcpy(&gridPos, bytes.data() + pos + 0u, 8u);
        std::memcpy(&blockPos, bytes.data() + pos + 8u, 8u);

        // Enable ACTIVE_MASK compression and rewrite the single leaf to metadata == 1
        // (NO_MASK_AND_MINUS_BG: zero inactive bytes before the 2 active floats)
        uint32_t compMask = 0x2u;
        std::memcpy(bytes.data() + static_cast<size_t>(gridPos), &compMask, 4u);
        const size_t leafMetaOff = static_cast<size_t>(blockPos) + 64u;
        TEST_ASSERT(leafMetaOff < bytes.size() && bytes[leafMetaOff] == 6u,
                    "Unexpected VDB leaf metadata byte offset");
        bytes[leafMetaOff] = 1u;
        bytes.resize(leafMetaOff + 1u + 2u * sizeof(float));
        const float activeVals[2] = {3.5f, 7.25f};
        std::memcpy(bytes.data() + leafMetaOff + 1u, activeVals, sizeof(activeVals));
        int64_t newEndPos = static_cast<int64_t>(bytes.size());
        std::memcpy(bytes.data() + pos + 16u, &newEndPos, 8u);
        {
            std::ofstream ofs(vdbPath, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
        }

        HostVolumeGrid decoded;
        TEST_ASSERT(LoadVolumeFile(vdbPath, &decoded),
                    "LoadVolumeFile failed on OpenVDB NO_MASK_AND_MINUS_BG (metadata == 1)");
        TEST_ASSERT(decoded.density.size() == decoded.nx * decoded.ny * decoded.nz &&
                        !decoded.density.empty(),
                    "Decoded metadata=1 VDB density grid empty");
        float maxVal = 0.0f;
        int count35 = 0;
        int count725 = 0;
        for (float v : decoded.density) {
            if (v > maxVal) maxVal = v;
            if (fabsf(v - 3.5f) < 1e-4f) ++count35;
            if (fabsf(v - 7.25f) < 1e-4f) ++count725;
        }
        TEST_ASSERT(fabsf(maxVal - 7.25f) < 1e-4f && count35 >= 1 && count725 >= 1,
                    "OpenVDB metadata=1 leaf decoded corrupted active voxel values");
    }

    std::printf("[PASS] TestP24MediumStackAndInterfaceHost (7-deep, 32-bit, refCount, tie-break, "
                "etaI, PBRT MediumInterface)\n");
    return true;
}

bool TestP24PhasePlanckAndEquiangularHost() {
    using namespace pbrt;

    // 1. All 5 phase functions: MC sphere normalization, SamplePhase PDF == EvalPhase, mean cosine
    const Vec3f wo = Normalize(Vec3f(0.31f, -0.68f, 0.665f));
    struct PhaseCase {
        const char* name = nullptr;
        PhaseParams params{};
        float minMeanMu = 0.0f;
        float maxMeanMu = 0.0f;
    };
    const PhaseCase cases[5] = {
        {"HG",
         PhaseParams{static_cast<uint32_t>(PhaseFunctionType::kHenyeyGreenstein), 0.65f, 0.0f, 0.0f,
                     1.0f},
         0.635f, 0.665f},
        {"DualHG",
         PhaseParams{static_cast<uint32_t>(PhaseFunctionType::kDualHenyeyGreenstein), 0.75f, -0.35f,
                     0.30f, 1.0f},
         0.405f, 0.435f},
        {"Rayleigh",
         PhaseParams{static_cast<uint32_t>(PhaseFunctionType::kRayleigh), 0.0f, 0.0f, 0.0f, 1.0f},
         -0.015f, 0.015f},
        {"Mie10um",
         PhaseParams{static_cast<uint32_t>(PhaseFunctionType::kMie), 0.0f, 0.0f, 0.0f, 10.0f},
         0.78f, 0.92f},
        {"HGDraine",
         PhaseParams{static_cast<uint32_t>(PhaseFunctionType::kHgDraine), 0.55f, 0.72f, 0.60f,
                     2.5f},
         0.55f, 0.78f},
    };

    float maxNormErr = 0.0f;
    float maxPdfErr = 0.0f;
    float maxMeanCosErr = 0.0f;
    constexpr int kThetaBins = 4096;
    constexpr int kSampleChecks = 2048;
    Frame woFrame = Frame::FromZ(wo);
    for (int ci = 0; ci < 5; ++ci) {
        const PhaseParams& p = cases[ci].params;
        double pdfInt = 0.0;
        double muInt = 0.0;
        const double dTheta = static_cast<double>(kPi) / static_cast<double>(kThetaBins);
        for (int i = 0; i < kThetaBins; ++i) {
            double theta = (static_cast<double>(i) + 0.5) * dTheta;
            float cosT = static_cast<float>(cos(theta));
            float sinT = static_cast<float>(sin(theta));
            float phi =
                2.0f * kPi *
                SobolSample1D(static_cast<uint32_t>(i), 0u, 101u + static_cast<uint32_t>(ci));
            Vec3f wi = Normalize(woFrame.ToWorld(Vec3f(sinT * cosf(phi), sinT * sinf(phi), -cosT)));
            float pv = EvalPhase(p, wo, wi);
            TEST_ASSERT(isfinite(pv) && pv >= 0.0f, "EvalPhase returned non-finite or negative");
            double w = 2.0 * static_cast<double>(kPi) * static_cast<double>(sinT) * dTheta;
            pdfInt += static_cast<double>(pv) * w;
            muInt += static_cast<double>(pv) * static_cast<double>(cosT) * w;
        }
        float normErr = fabsf(static_cast<float>(pdfInt) - 1.0f);
        maxNormErr = std::max(maxNormErr, normErr);
        TEST_ASSERT(normErr < 0.005f, "Phase function sphere integral deviated from 1.0");

        double sampledMuSum = 0.0;
        for (int i = 0; i < kSampleChecks; ++i) {
            Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 2u, 202u + static_cast<uint32_t>(ci));
            Vec3f wi(0.0f);
            float samplePdf = 0.0f;
            SamplePhase(p, wo, u, &wi, &samplePdf);
            TEST_ASSERT(IsFinite(wi) && fabsf(Length(wi) - 1.0f) < 1e-4f,
                        "SamplePhase returned non-unit direction");
            float evalPdf = EvalPhase(p, wo, wi);
            float pdfErr = fabsf(samplePdf - evalPdf) / fmaxf(1.0f, evalPdf);
            maxPdfErr = std::max(maxPdfErr, pdfErr);
            TEST_ASSERT(pdfErr < 1e-4f, "SamplePhase PDF did not match EvalPhase");
            sampledMuSum += static_cast<double>(Clamp(-Dot(wo, wi), -1.0f, 1.0f));
        }
        float sampledMu = static_cast<float>(sampledMuSum / static_cast<double>(kSampleChecks));
        float meanCosErr = fabsf(sampledMu - static_cast<float>(muInt));
        maxMeanCosErr = std::max(maxMeanCosErr, meanCosErr);
        TEST_ASSERT(meanCosErr < 0.025f && sampledMu >= cases[ci].minMeanMu &&
                        sampledMu <= cases[ci].maxMeanMu,
                    "SamplePhase mean cosine deviated from analytic/MC expectation");
    }

    // 2. True physical Planck blackbody: Stefan-Boltzmann ordering, chromaticity, RGB vs 4-lambda
    // HWSS parity
    Vec3f bbCold = BlackbodyPlanckRGB(500.0f);
    Vec3f bb1800 = BlackbodyPlanckRGB(1800.0f);
    Vec3f bb3400 = BlackbodyPlanckRGB(3400.0f);
    Vec3f bb6500 = BlackbodyPlanckRGB(6500.0f);
    TEST_ASSERT(Luminance(bbCold) == 0.0f, "Blackbody below 600K cutoff must be zero");
    TEST_ASSERT(Luminance(bb1800) > 0.0f && Luminance(bb3400) > 50.0f * Luminance(bb1800) &&
                    Luminance(bb6500) > 10.0f * Luminance(bb3400),
                "Planck blackbody luminosity must grow physically with temperature");
    TEST_ASSERT(bb1800.x > bb1800.y && bb1800.y > bb1800.z && bb3400.x > bb3400.z,
                "Warm Planck blackbody chromatic ordering R > G > B failed");
    Vec3f bb5500 = BlackbodyPlanckRGB(5500.0f);
    Vec3f bb10000 = BlackbodyPlanckRGB(10000.0f);
    float ratio5500RG = bb5500.x / fmaxf(1e-6f, bb5500.y);
    float ratio5500BG = bb5500.z / fmaxf(1e-6f, bb5500.y);
    TEST_ASSERT(ratio5500RG > 0.85f && ratio5500RG < 1.15f && ratio5500BG > 0.85f &&
                    ratio5500BG < 1.15f && bb10000.z > bb10000.y && bb10000.y > bb10000.x,
                "5500K neutral white or 10000K blue-shift Planck chromaticity failed");

    const float temps[3] = {1800.0f, 3400.0f, 6500.0f};
    float maxBbSpecRel = 0.0f;
    constexpr int kSpecSamples = 16384;
    for (float tempK : temps) {
        Vec3f rgbRef = BlackbodyPlanckRGB(tempK);
        Vec3f specSum(0.0f);
        for (int i = 0; i < kSpecSamples; ++i) {
            float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(kSpecSamples);
            SampledWavelengths sw = SampleHeroWavelengths(u);
            float vals[4];
            for (int c = 0; c < 4; ++c) {
                vals[c] = BlackbodyPlanckSpectral(sw.lambda[c], tempK);
            }
            specSum += SpectralToLinearRGB(vals, sw.lambda, sw.pdf);
        }
        Vec3f rgbSpec = specSum / static_cast<float>(kSpecSamples);
        float relErr =
            fabsf(Luminance(rgbSpec) - Luminance(rgbRef)) / fmaxf(1e-8f, Luminance(rgbRef));
        maxBbSpecRel = std::max(maxBbSpecRel, relErr);
        TEST_ASSERT(relErr < 0.02f, "Planck RGB quadrature disagreed with 4-lambda HWSS > 2%");
    }

    // 3. Equiangular sampling: normalization (finite + unbounded), exact PDF match, >10x variance
    // reduction on 1/r^2 integral
    Point3f eqO(0.0f, 0.0f, 0.0f);
    Vec3f eqD(0.0f, 0.0f, 1.0f);
    const float perpDists[3] = {0.05f, 0.5f, 2.0f};
    float maxEqPdfErr = 0.0f;
    for (float perpDist : perpDists) {
        Point3f lp(perpDist, 0.0f, 4.0f);
        for (int i = 0; i < 512; ++i) {
            float u = (static_cast<float>(i) + 0.5f) / 512.0f;
            float tS = 0.0f;
            float pdfS = 0.0f;
            TEST_ASSERT(SampleEquiangular(eqO, eqD, 0.5f, 12.0f, lp, u, &tS, &pdfS),
                        "SampleEquiangular finite segment failed");
            float pdfE = PdfEquiangular(eqO, eqD, 0.5f, 12.0f, lp, tS);
            float err = fabsf(pdfS - pdfE) / fmaxf(1e-6f, pdfE);
            maxEqPdfErr = std::max(maxEqPdfErr, err);
            TEST_ASSERT(err < 1e-5f, "SampleEquiangular PDF did not match PdfEquiangular");
        }
    }

    // Finite integral of PdfEquiangular == 1.0
    Point3f lpInt(0.35f, 0.0f, 3.0f);
    double eqFiniteInt = 0.0;
    constexpr int kEqQuad = 4096;
    for (int i = 0; i < kEqQuad; ++i) {
        float t = 0.5f + (static_cast<float>(i) + 0.5f) * (11.5f / static_cast<float>(kEqQuad));
        eqFiniteInt += static_cast<double>(PdfEquiangular(eqO, eqD, 0.5f, 12.0f, lpInt, t)) *
                       (11.5 / static_cast<double>(kEqQuad));
    }
    TEST_ASSERT(fabs(eqFiniteInt - 1.0) < 0.01, "Finite PdfEquiangular did not integrate to 1.0");

    // Unbounded semi-infinite [0.2, kInfinity] exact match + 1/r^2 integral unbiasedness
    Point3f lpVar(0.15f, 0.0f, 5.0f);
    double exactInfInt = (0.5 * kPi - atan2(0.2 - 5.0, 0.15)) / 0.15;
    double eqInfEst = 0.0;
    for (int i = 0; i < 4096; ++i) {
        float u = (static_cast<float>(i) + 0.5f) / 4096.0f;
        float tS = 0.0f;
        float pdfS = 0.0f;
        TEST_ASSERT(SampleEquiangular(eqO, eqD, 0.2f, kInfinity, lpVar, u, &tS, &pdfS),
                    "SampleEquiangular semi-infinite segment failed");
        float pdfE = PdfEquiangular(eqO, eqD, 0.2f, kInfinity, lpVar, tS);
        TEST_ASSERT(fabsf(pdfS - pdfE) / fmaxf(1e-6f, pdfE) < 1e-4f,
                    "Semi-infinite PdfEquiangular mismatch");
        Point3f pt = eqO + tS * eqD;
        double r2 = static_cast<double>(LengthSquared(pt - lpVar));
        eqInfEst += (1.0 / r2) / static_cast<double>(pdfS);
    }
    eqInfEst /= 4096.0;
    TEST_ASSERT(fabs(eqInfEst - exactInfInt) / exactInfInt < 0.01,
                "Semi-infinite equiangular 1/r^2 integral deviated from analytic value");

    // Variance reduction comparison on finite [0, 20] 1/r^2 integral with light at D = 0.15
    double exactFinInt = (atan2(20.0 - 5.0, 0.15) - atan2(0.0 - 5.0, 0.15)) / 0.15;
    double unifSum = 0.0, unifSq = 0.0;
    double eqSum = 0.0, eqSq = 0.0;
    constexpr int kVarN = 4096;
    for (int i = 0; i < kVarN; ++i) {
        float u = SobolSample1D(static_cast<uint32_t>(i), 0u, 777u);
        float tU = u * 20.0f;
        double fU = 20.0 / static_cast<double>(LengthSquared((eqO + tU * eqD) - lpVar));
        unifSum += fU;
        unifSq += fU * fU;

        float tE = 0.0f, pdfE = 0.0f;
        TEST_ASSERT(SampleEquiangular(eqO, eqD, 0.0f, 20.0f, lpVar, u, &tE, &pdfE),
                    "SampleEquiangular variance check failed");
        double fE = (1.0 / static_cast<double>(LengthSquared((eqO + tE * eqD) - lpVar))) /
                    static_cast<double>(pdfE);
        eqSum += fE;
        eqSq += fE * fE;
    }
    double unifMean = unifSum / static_cast<double>(kVarN);
    double eqMean = eqSum / static_cast<double>(kVarN);
    double unifVar = unifSq / static_cast<double>(kVarN) - unifMean * unifMean;
    double eqVar = std::max(1e-12, eqSq / static_cast<double>(kVarN) - eqMean * eqMean);
    double eqVarRatio = unifVar / eqVar;
    TEST_ASSERT(fabs(eqMean - exactFinInt) / exactFinInt < 1e-3 && eqVarRatio > 10.0,
                "Equiangular estimator failed unbiasedness or >10x variance reduction");

    std::printf("[PASS] TestP24PhasePlanckAndEquiangularHost (phaseNormErr=%.4f phasePdfErr=%.2e "
                "phaseCosErr=%.4f bbSpecRel=%.4f eqPdfErr=%.2e eqVarRatio=%.1fx)\n",
                maxNormErr, maxPdfErr, maxMeanCosErr, maxBbSpecRel, maxEqPdfErr, eqVarRatio);
    return true;
}

} // namespace pbrt_tests
