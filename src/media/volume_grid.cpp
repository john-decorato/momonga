#include "media/volume_grid.hpp"

#include "core/cuda_check.cuh"
#include "lights/light_bvh_builder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace pbrt {

namespace {

float Hash3f(int x, int y, int z, uint32_t seed) {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(y) * 668265263u +
                 static_cast<uint32_t>(z) * 2147483647u + seed * 1597334677u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= (h >> 16u);
    return static_cast<float>(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

float Smoothstep01(float e0, float e1, float x) {
    if (e0 > e1) {
        return 1.0f - Smoothstep01(e1, e0, x);
    }
    float t = Clamp((x - e0) / std::max(1e-6f, e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float SmoothValueNoise3D(float x, float y, float z, uint32_t seed) {
    int ix = static_cast<int>(std::floor(x));
    int iy = static_cast<int>(std::floor(y));
    int iz = static_cast<int>(std::floor(z));
    float fx = x - static_cast<float>(ix);
    float fy = y - static_cast<float>(iy);
    float fz = z - static_cast<float>(iz);
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float uz = fz * fz * (3.0f - 2.0f * fz);

    float c000 = Hash3f(ix, iy, iz, seed);
    float c100 = Hash3f(ix + 1, iy, iz, seed);
    float c010 = Hash3f(ix, iy + 1, iz, seed);
    float c110 = Hash3f(ix + 1, iy + 1, iz, seed);
    float c001 = Hash3f(ix, iy, iz + 1, seed);
    float c101 = Hash3f(ix + 1, iy, iz + 1, seed);
    float c011 = Hash3f(ix, iy + 1, iz + 1, seed);
    float c111 = Hash3f(ix + 1, iy + 1, iz + 1, seed);

    float x00 = Lerp(ux, c000, c100);
    float x10 = Lerp(ux, c010, c110);
    float x01 = Lerp(ux, c001, c101);
    float x11 = Lerp(ux, c011, c111);
    return Lerp(uz, Lerp(uy, x00, x10), Lerp(uy, x01, x11));
}

float Fbm3D(float x, float y, float z, uint32_t seed, int octaves = 4) {
    float sum = 0.0f;
    float amp = 0.5f;
    float freq = 1.0f;
    for (int o = 0; o < octaves; ++o) {
        sum += amp * SmoothValueNoise3D(x * freq, y * freq, z * freq,
                                        seed + static_cast<uint32_t>(o) * 97u);
        freq *= 2.03f;
        amp *= 0.5f;
    }
    return sum;
}

std::string LowerExt(const std::string& path) {
    size_t dot = path.find_last_of('.');
    if (dot == std::string::npos) return "";
    std::string ext = path.substr(dot);
    for (char& ch : ext) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return ext;
}

void MultiplyAffine3x4(const float a[12], const float b[12], float out[12]) {
    for (int r = 0; r < 3; ++r) {
        const int rOff = r * 4;
        for (int c = 0; c < 3; ++c) {
            out[rOff + c] =
                a[rOff + 0] * b[0 + c] + a[rOff + 1] * b[4 + c] + a[rOff + 2] * b[8 + c];
        }
        out[rOff + 3] = a[rOff + 0] * b[3] + a[rOff + 1] * b[7] + a[rOff + 2] * b[11] + a[rOff + 3];
    }
}

void BuildScalarChannelBricks(const std::vector<float>& values, uint32_t nx, uint32_t ny,
                              uint32_t nz, uint32_t bx, uint32_t by, uint32_t bz, bool sparse,
                              std::vector<int32_t>* brickTables, std::vector<uint16_t>* brickPool,
                              int32_t* outTableOffset, float* outValScale,
                              uint32_t* outAllocatedBricks, uint32_t* outTotalBricks) {
    *outTableOffset = -1;
    *outValScale = 1.0f;
    const size_t totalVoxels = static_cast<size_t>(nx) * ny * nz;
    if (values.size() != totalVoxels || totalVoxels == 0u) return;

    float maxAbs = 0.0f;
    for (float v : values) {
        if (std::isfinite(v)) {
            maxAbs = std::max(maxAbs, std::fabs(v));
        }
    }
    if (maxAbs <= 1e-6f) return;

    const float valScale = maxAbs;
    const float invScale = 1.0f / valScale;
    const size_t numBricks = static_cast<size_t>(bx) * by * bz;
    const int32_t tableOffset = static_cast<int32_t>(brickTables->size());
    brickTables->resize(brickTables->size() + numBricks, -1);
    if (outTotalBricks != nullptr) {
        *outTotalBricks += static_cast<uint32_t>(numBricks);
    }

    std::vector<uint16_t> tempBrick(kVolumeBrickStride, 0u);
    for (uint32_t bcz = 0u; bcz < bz; ++bcz) {
        for (uint32_t bcy = 0u; bcy < by; ++bcy) {
            for (uint32_t bcx = 0u; bcx < bx; ++bcx) {
                bool anyNonZero = !sparse;
                for (uint32_t lz = 0u; lz < kVolumeBrickPaddedDim; ++lz) {
                    const uint32_t gz = std::min(bcz * kVolumeBrickDim + lz, nz - 1u);
                    for (uint32_t ly = 0u; ly < kVolumeBrickPaddedDim; ++ly) {
                        const uint32_t gy = std::min(bcy * kVolumeBrickDim + ly, ny - 1u);
                        const size_t rowBase = (static_cast<size_t>(gz) * ny + gy) * nx;
                        for (uint32_t lx = 0u; lx < kVolumeBrickPaddedDim; ++lx) {
                            const uint32_t gx = std::min(bcx * kVolumeBrickDim + lx, nx - 1u);
                            float raw = values[rowBase + gx];
                            if (!std::isfinite(raw)) raw = 0.0f;
                            if (std::fabs(raw) > 1e-6f) {
                                anyNonZero = true;
                            }
                            const size_t localIdx =
                                (static_cast<size_t>(lz) * kVolumeBrickPaddedDim + ly) *
                                    kVolumeBrickPaddedDim +
                                lx;
                            tempBrick[localIdx] = VolumeFloatToHalf(raw * invScale);
                        }
                    }
                }
                if (!anyNonZero) continue;
                const int32_t brickIdx =
                    static_cast<int32_t>(brickPool->size() / kVolumeBrickStride);
                brickPool->insert(brickPool->end(), tempBrick.begin(), tempBrick.end());
                const size_t bFlat = (static_cast<size_t>(bcz) * by + bcy) * bx + bcx;
                (*brickTables)[static_cast<size_t>(tableOffset) + bFlat] = brickIdx;
                if (outAllocatedBricks != nullptr) {
                    ++(*outAllocatedBricks);
                }
            }
        }
    }

    *outTableOffset = tableOffset;
    *outValScale = valScale;
}

void BuildVec3ChannelBricks(const std::vector<float>& values, uint32_t nx, uint32_t ny, uint32_t nz,
                            uint32_t bx, uint32_t by, uint32_t bz, bool sparse,
                            std::vector<int32_t>* brickTables, std::vector<uint16_t>* brickPool,
                            int32_t* outTableOffset, float* outValScale,
                            uint32_t* outAllocatedBricks, uint32_t* outTotalBricks) {
    *outTableOffset = -1;
    *outValScale = 1.0f;
    const size_t totalVoxels = static_cast<size_t>(nx) * ny * nz;
    if (values.size() != totalVoxels * 3u || totalVoxels == 0u) return;

    float maxAbs = 0.0f;
    for (float v : values) {
        if (std::isfinite(v)) {
            maxAbs = std::max(maxAbs, std::fabs(v));
        }
    }
    if (maxAbs <= 1e-6f) return;

    const float valScale = maxAbs;
    const float invScale = 1.0f / valScale;
    const size_t numBricks = static_cast<size_t>(bx) * by * bz;
    const int32_t tableOffset = static_cast<int32_t>(brickTables->size());
    brickTables->resize(brickTables->size() + numBricks, -1);
    if (outTotalBricks != nullptr) {
        *outTotalBricks += static_cast<uint32_t>(numBricks * 3u);
    }

    std::vector<uint16_t> tempBricks(static_cast<size_t>(kVolumeBrickStride) * 3u, 0u);
    for (uint32_t bcz = 0u; bcz < bz; ++bcz) {
        for (uint32_t bcy = 0u; bcy < by; ++bcy) {
            for (uint32_t bcx = 0u; bcx < bx; ++bcx) {
                bool anyNonZero = !sparse;
                for (uint32_t lz = 0u; lz < kVolumeBrickPaddedDim; ++lz) {
                    const uint32_t gz = std::min(bcz * kVolumeBrickDim + lz, nz - 1u);
                    for (uint32_t ly = 0u; ly < kVolumeBrickPaddedDim; ++ly) {
                        const uint32_t gy = std::min(bcy * kVolumeBrickDim + ly, ny - 1u);
                        const size_t rowBase = (static_cast<size_t>(gz) * ny + gy) * nx;
                        for (uint32_t lx = 0u; lx < kVolumeBrickPaddedDim; ++lx) {
                            const uint32_t gx = std::min(bcx * kVolumeBrickDim + lx, nx - 1u);
                            const size_t vOff = (rowBase + gx) * 3u;
                            float vx = values[vOff + 0u];
                            float vy = values[vOff + 1u];
                            float vz = values[vOff + 2u];
                            if (!std::isfinite(vx)) vx = 0.0f;
                            if (!std::isfinite(vy)) vy = 0.0f;
                            if (!std::isfinite(vz)) vz = 0.0f;
                            if (std::fabs(vx) > 1e-6f || std::fabs(vy) > 1e-6f ||
                                std::fabs(vz) > 1e-6f) {
                                anyNonZero = true;
                            }
                            const size_t localIdx =
                                (static_cast<size_t>(lz) * kVolumeBrickPaddedDim + ly) *
                                    kVolumeBrickPaddedDim +
                                lx;
                            tempBricks[localIdx] = VolumeFloatToHalf(vx * invScale);
                            tempBricks[kVolumeBrickStride + localIdx] =
                                VolumeFloatToHalf(vy * invScale);
                            tempBricks[static_cast<size_t>(2u) * kVolumeBrickStride + localIdx] =
                                VolumeFloatToHalf(vz * invScale);
                        }
                    }
                }
                if (!anyNonZero) continue;
                const int32_t brickIdx =
                    static_cast<int32_t>(brickPool->size() / kVolumeBrickStride);
                brickPool->insert(brickPool->end(), tempBricks.begin(), tempBricks.end());
                const size_t bFlat = (static_cast<size_t>(bcz) * by + bcy) * bx + bcx;
                (*brickTables)[static_cast<size_t>(tableOffset) + bFlat] = brickIdx;
                if (outAllocatedBricks != nullptr) {
                    *outAllocatedBricks += 3u;
                }
            }
        }
    }

    *outTableOffset = tableOffset;
    *outValScale = valScale;
}

} // namespace

bool HostVolumeGrid::HasNonIdentityTransform() const {
    static constexpr float kIdentity[12] = {
        1.0f, 0.0f, 0.0f, 0.0f, //
        0.0f, 1.0f, 0.0f, 0.0f, //
        0.0f, 0.0f, 1.0f, 0.0f,
    };
    for (int i = 0; i < 12; ++i) {
        if (std::fabs(worldFromVolume[i] - kIdentity[i]) > 1e-6f) {
            return true;
        }
    }
    return false;
}

GpuMediumTransform MakeGpuMediumTransformFrom3x4(const float localToWorld[12]) {
    GpuMediumTransform xf{};
    for (int i = 0; i < 12; ++i) {
        xf.localToWorld[i] = localToWorld[i];
    }
    InvertAffine3x4(xf.localToWorld, xf.worldToLocal);
    return xf;
}

HostVolumeGrid MakeProceduralCloudVolume(uint32_t nx, uint32_t ny, uint32_t nz, const Point3f& bMin,
                                         const Point3f& bMax, uint32_t seed) {
    HostVolumeGrid g;
    g.nx = std::max(4u, nx);
    g.ny = std::max(4u, ny);
    g.nz = std::max(4u, nz);
    g.bMin = bMin;
    g.bMax = bMax;
    g.density.assign(static_cast<size_t>(g.nx) * g.ny * g.nz, 0.0f);

    for (uint32_t z = 0u; z < g.nz; ++z) {
        float uz = (static_cast<float>(z) + 0.5f) / static_cast<float>(g.nz);
        float pz = uz * 2.0f - 1.0f;
        for (uint32_t y = 0u; y < g.ny; ++y) {
            float uy = (static_cast<float>(y) + 0.5f) / static_cast<float>(g.ny);
            float py = uy * 2.0f - 1.0f;
            for (uint32_t x = 0u; x < g.nx; ++x) {
                float ux = (static_cast<float>(x) + 0.5f) / static_cast<float>(g.nx);
                float px = ux * 2.0f - 1.0f;

                float r = std::sqrt(px * px + py * py * 1.35f + pz * pz);
                float falloff = Clamp(1.0f - r, 0.0f, 1.0f);
                float edgeMask = Smoothstep01(0.98f, 0.62f, r);
                float fbm = Fbm3D(ux * 5.0f, uy * 5.0f, uz * 5.0f, seed, 4);
                float dens = Clamp((falloff * 1.45f + fbm - 0.58f) * 2.0f * edgeMask, 0.0f, 1.0f);
                g.density[(static_cast<size_t>(z) * g.ny + y) * g.nx + x] = dens;
            }
        }
    }
    return g;
}

HostVolumeGrid MakeProceduralFireVolume(uint32_t nx, uint32_t ny, uint32_t nz, const Point3f& bMin,
                                        const Point3f& bMax, uint32_t seed) {
    HostVolumeGrid g;
    g.nx = std::max(4u, nx);
    g.ny = std::max(4u, ny);
    g.nz = std::max(4u, nz);
    g.bMin = bMin;
    g.bMax = bMax;
    size_t count = static_cast<size_t>(g.nx) * g.ny * g.nz;
    g.density.assign(count, 0.0f);
    g.temperature.assign(count, 0.0f);

    for (uint32_t z = 0u; z < g.nz; ++z) {
        float uz = (static_cast<float>(z) + 0.5f) / static_cast<float>(g.nz);
        float pz = uz * 2.0f - 1.0f;
        for (uint32_t y = 0u; y < g.ny; ++y) {
            float uy = (static_cast<float>(y) + 0.5f) / static_cast<float>(g.ny);
            float heightTap = 1.0f - Clamp(uy * 0.88f, 0.0f, 0.88f);
            for (uint32_t x = 0u; x < g.nx; ++x) {
                float ux = (static_cast<float>(x) + 0.5f) / static_cast<float>(g.nx);
                float px = ux * 2.0f - 1.0f;

                float warp = Fbm3D(ux * 4.5f, uy * 3.5f - 0.4f, uz * 4.5f, seed, 4);
                float rHoriz = std::sqrt(px * px + pz * pz);
                float radial = rHoriz / std::max(0.15f, heightTap);
                float boxFade = Smoothstep01(0.98f, 0.68f, rHoriz) * Smoothstep01(0.98f, 0.80f, uy);
                float flame = Clamp((1.05f - radial + (warp - 0.5f) * 0.85f) * boxFade, 0.0f, 1.0f);
                float smoke = flame * Smoothstep01(0.12f, 0.72f, uy) * 0.90f;
                float temp = std::pow(flame, 1.15f) * Smoothstep01(0.85f, 0.02f, uy);

                size_t idx = (static_cast<size_t>(z) * g.ny + y) * g.nx + x;
                g.density[idx] = Clamp(smoke + temp * 0.45f, 0.0f, 1.0f);
                g.temperature[idx] = Clamp(temp, 0.0f, 1.0f);
            }
        }
    }
    return g;
}

bool SaveVolFile(const std::string& path, const HostVolumeGrid& grid, int32_t encoding) {
    const size_t totalVoxels = static_cast<size_t>(grid.nx) * grid.ny * grid.nz;
    if (grid.nx == 0u || grid.ny == 0u || grid.nz == 0u || grid.density.size() != totalVoxels) {
        return false;
    }
    if (encoding != 1 && encoding != 2 && encoding != 3) {
        return false;
    }

    const bool hasTemp = (grid.temperature.size() == totalVoxels);
    const bool hasAlbedo = (grid.albedo.size() == totalVoxels * 3u);
    const bool hasVel = (grid.velocity.size() == totalVoxels * 3u);

    int32_t channels = 1;
    if (hasVel) {
        channels = 8;
    } else if (hasAlbedo && hasTemp) {
        channels = 5;
    } else if (hasAlbedo) {
        channels = 4;
    } else if (hasTemp) {
        channels = 2;
    }

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) return false;

    const char magic[4] = {'V', 'O', 'L', '\x03'};
    const int32_t dims[3] = {static_cast<int32_t>(grid.nx), static_cast<int32_t>(grid.ny),
                             static_cast<int32_t>(grid.nz)};
    const float bbox[6] = {grid.bMin.x, grid.bMin.y, grid.bMin.z,
                           grid.bMax.x, grid.bMax.y, grid.bMax.z};

    out.write(magic, 4);
    out.write(reinterpret_cast<const char*>(&encoding), 4);
    out.write(reinterpret_cast<const char*>(dims), 12);
    out.write(reinterpret_cast<const char*>(&channels), 4);
    out.write(reinterpret_cast<const char*>(bbox), 24);

    std::vector<float> interleaved(totalVoxels * static_cast<size_t>(channels), 0.0f);
    for (size_t i = 0; i < totalVoxels; ++i) {
        float* dst = interleaved.data() + i * static_cast<size_t>(channels);
        dst[0] = grid.density[i];
        if (channels == 2) {
            dst[1] = grid.temperature[i];
        } else if (channels == 4) {
            dst[1] = grid.albedo[i * 3u + 0u];
            dst[2] = grid.albedo[i * 3u + 1u];
            dst[3] = grid.albedo[i * 3u + 2u];
        } else if (channels == 5) {
            dst[1] = grid.temperature[i];
            dst[2] = grid.albedo[i * 3u + 0u];
            dst[3] = grid.albedo[i * 3u + 1u];
            dst[4] = grid.albedo[i * 3u + 2u];
        } else if (channels == 8) {
            dst[1] = hasTemp ? grid.temperature[i] : 0.0f;
            dst[2] = hasAlbedo ? grid.albedo[i * 3u + 0u] : 1.0f;
            dst[3] = hasAlbedo ? grid.albedo[i * 3u + 1u] : 1.0f;
            dst[4] = hasAlbedo ? grid.albedo[i * 3u + 2u] : 1.0f;
            dst[5] = grid.velocity[i * 3u + 0u];
            dst[6] = grid.velocity[i * 3u + 1u];
            dst[7] = grid.velocity[i * 3u + 2u];
        }
    }

    if (encoding == 1) {
        out.write(reinterpret_cast<const char*>(interleaved.data()),
                  static_cast<std::streamsize>(interleaved.size() * sizeof(float)));
    } else if (encoding == 2) {
        std::vector<uint16_t> halfBuf(interleaved.size());
        for (size_t i = 0; i < interleaved.size(); ++i) {
            halfBuf[i] = VolumeFloatToHalf(interleaved[i]);
        }
        out.write(reinterpret_cast<const char*>(halfBuf.data()),
                  static_cast<std::streamsize>(halfBuf.size() * sizeof(uint16_t)));
    } else {
        std::vector<uint8_t> u8Buf(interleaved.size());
        for (size_t i = 0; i < interleaved.size(); ++i) {
            float c = Clamp(interleaved[i], 0.0f, 1.0f);
            u8Buf[i] = static_cast<uint8_t>(std::lround(c * 255.0f));
        }
        out.write(reinterpret_cast<const char*>(u8Buf.data()),
                  static_cast<std::streamsize>(u8Buf.size()));
    }
    return out.good();
}

bool LoadVolFile(const std::string& path, HostVolumeGrid* outGrid) {
    if (outGrid == nullptr) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return false;

    char magic[4]{};
    in.read(magic, 4);
    if (magic[0] != 'V' || magic[1] != 'O' || magic[2] != 'L' || magic[3] != '\x03') {
        return false;
    }
    int32_t encoding = 0;
    int32_t dims[3]{};
    int32_t channels = 0;
    float bbox[6]{};
    in.read(reinterpret_cast<char*>(&encoding), 4);
    in.read(reinterpret_cast<char*>(dims), 12);
    in.read(reinterpret_cast<char*>(&channels), 4);
    in.read(reinterpret_cast<char*>(bbox), 24);
    if (!in.good() || (encoding != 1 && encoding != 2 && encoding != 3) || dims[0] <= 0 ||
        dims[1] <= 0 || dims[2] <= 0 || dims[0] > 4096 || dims[1] > 4096 || dims[2] > 4096) {
        return false;
    }
    if (channels != 1 && channels != 2 && channels != 3 && channels != 4 && channels != 5 &&
        channels != 8) {
        return false;
    }

    const size_t totalVoxels =
        static_cast<size_t>(dims[0]) * static_cast<size_t>(dims[1]) * static_cast<size_t>(dims[2]);
    const size_t totalScalars = totalVoxels * static_cast<size_t>(channels);
    std::vector<float> raw(totalScalars, 0.0f);

    if (encoding == 1) {
        in.read(reinterpret_cast<char*>(raw.data()),
                static_cast<std::streamsize>(totalScalars * sizeof(float)));
        if (!in.good()) return false;
    } else if (encoding == 2) {
        std::vector<uint16_t> halfBuf(totalScalars);
        in.read(reinterpret_cast<char*>(halfBuf.data()),
                static_cast<std::streamsize>(totalScalars * sizeof(uint16_t)));
        if (!in.good()) return false;
        for (size_t i = 0; i < totalScalars; ++i) {
            raw[i] = VolumeHalfToFloat(halfBuf[i]);
        }
    } else {
        std::vector<uint8_t> u8Buf(totalScalars);
        in.read(reinterpret_cast<char*>(u8Buf.data()), static_cast<std::streamsize>(totalScalars));
        if (!in.good()) return false;
        for (size_t i = 0; i < totalScalars; ++i) {
            raw[i] = static_cast<float>(u8Buf[i]) * (1.0f / 255.0f);
        }
    }

    *outGrid = HostVolumeGrid{};
    outGrid->nx = static_cast<uint32_t>(dims[0]);
    outGrid->ny = static_cast<uint32_t>(dims[1]);
    outGrid->nz = static_cast<uint32_t>(dims[2]);
    outGrid->bMin = Point3f(bbox[0], bbox[1], bbox[2]);
    outGrid->bMax = Point3f(bbox[3], bbox[4], bbox[5]);
    outGrid->density.resize(totalVoxels, 0.0f);

    if (channels == 1) {
        for (size_t i = 0; i < totalVoxels; ++i) {
            outGrid->density[i] = raw[i];
        }
    } else if (channels == 2) {
        outGrid->temperature.resize(totalVoxels, 0.0f);
        for (size_t i = 0; i < totalVoxels; ++i) {
            outGrid->density[i] = raw[i * 2u + 0u];
            outGrid->temperature[i] = raw[i * 2u + 1u];
        }
    } else if (channels == 3) {
        outGrid->albedo.resize(totalVoxels * 3u, 0.0f);
        for (size_t i = 0; i < totalVoxels; ++i) {
            float r = raw[i * 3u + 0u];
            float g = raw[i * 3u + 1u];
            float b = raw[i * 3u + 2u];
            outGrid->albedo[i * 3u + 0u] = r;
            outGrid->albedo[i * 3u + 1u] = g;
            outGrid->albedo[i * 3u + 2u] = b;
            outGrid->density[i] = std::max(r, std::max(g, b));
        }
    } else if (channels == 4) {
        outGrid->albedo.resize(totalVoxels * 3u, 0.0f);
        for (size_t i = 0; i < totalVoxels; ++i) {
            outGrid->density[i] = raw[i * 4u + 0u];
            outGrid->albedo[i * 3u + 0u] = raw[i * 4u + 1u];
            outGrid->albedo[i * 3u + 1u] = raw[i * 4u + 2u];
            outGrid->albedo[i * 3u + 2u] = raw[i * 4u + 3u];
        }
    } else if (channels == 5) {
        outGrid->temperature.resize(totalVoxels, 0.0f);
        outGrid->albedo.resize(totalVoxels * 3u, 0.0f);
        for (size_t i = 0; i < totalVoxels; ++i) {
            outGrid->density[i] = raw[i * 5u + 0u];
            outGrid->temperature[i] = raw[i * 5u + 1u];
            outGrid->albedo[i * 3u + 0u] = raw[i * 5u + 2u];
            outGrid->albedo[i * 3u + 1u] = raw[i * 5u + 3u];
            outGrid->albedo[i * 3u + 2u] = raw[i * 5u + 4u];
        }
    } else if (channels == 8) {
        outGrid->temperature.resize(totalVoxels, 0.0f);
        outGrid->albedo.resize(totalVoxels * 3u, 0.0f);
        outGrid->velocity.resize(totalVoxels * 3u, 0.0f);
        for (size_t i = 0; i < totalVoxels; ++i) {
            outGrid->density[i] = raw[i * 8u + 0u];
            outGrid->temperature[i] = raw[i * 8u + 1u];
            outGrid->albedo[i * 3u + 0u] = raw[i * 8u + 2u];
            outGrid->albedo[i * 3u + 1u] = raw[i * 8u + 3u];
            outGrid->albedo[i * 3u + 2u] = raw[i * 8u + 4u];
            outGrid->velocity[i * 3u + 0u] = raw[i * 8u + 5u];
            outGrid->velocity[i * 3u + 1u] = raw[i * 8u + 6u];
            outGrid->velocity[i * 3u + 2u] = raw[i * 8u + 7u];
        }
    }
    return true;
}

bool LoadVolumeFile(const std::string& path, HostVolumeGrid* outGrid) {
    if (outGrid == nullptr) return false;
    std::string ext = LowerExt(path);
    if (ext == ".vol") {
        return LoadVolFile(path, outGrid);
    }
    if (ext == ".vdb") {
        return LoadVdbFile(path, outGrid);
    }
    if (ext == ".nvdb") {
        return LoadNanoVdbFile(path, outGrid);
    }
    return false;
}

void BuildHostSparseVolumes(const std::vector<HostVolumeGrid>& volumes,
                            HostSparseVolumeData* outData) {
    if (outData == nullptr) return;
    *outData = HostSparseVolumeData{};
    outData->descs.resize(volumes.size());
    outData->maxAlbedoScales.assign(volumes.size(), 1.0f);

    for (size_t v = 0; v < volumes.size(); ++v) {
        const HostVolumeGrid& g = volumes[v];
        GpuSparseVolumeDesc desc{};
        const size_t totalVoxels = static_cast<size_t>(g.nx) * g.ny * g.nz;
        if (g.nx == 0u || g.ny == 0u || g.nz == 0u || g.density.size() != totalVoxels) {
            outData->descs[v] = desc;
            continue;
        }

        desc.nx = g.nx;
        desc.ny = g.ny;
        desc.nz = g.nz;
        desc.bx = (g.nx + kVolumeBrickDim - 1u) / kVolumeBrickDim;
        desc.by = (g.ny + kVolumeBrickDim - 1u) / kVolumeBrickDim;
        desc.bz = (g.nz + kVolumeBrickDim - 1u) / kVolumeBrickDim;

        BuildScalarChannelBricks(g.density, g.nx, g.ny, g.nz, desc.bx, desc.by, desc.bz, g.sparse,
                                 &outData->brickTables, &outData->brickPool,
                                 &desc.densityTableOffset, &desc.densityValScale,
                                 &outData->allocatedBricks, &outData->totalBricks);
        BuildScalarChannelBricks(g.temperature, g.nx, g.ny, g.nz, desc.bx, desc.by, desc.bz,
                                 g.sparse, &outData->brickTables, &outData->brickPool,
                                 &desc.tempTableOffset, &desc.tempValScale,
                                 &outData->allocatedBricks, &outData->totalBricks);
        BuildVec3ChannelBricks(g.albedo, g.nx, g.ny, g.nz, desc.bx, desc.by, desc.bz, g.sparse,
                               &outData->brickTables, &outData->brickPool, &desc.albedoTableOffset,
                               &desc.albedoValScale, &outData->allocatedBricks,
                               &outData->totalBricks);
        BuildVec3ChannelBricks(g.velocity, g.nx, g.ny, g.nz, desc.bx, desc.by, desc.bz, g.sparse,
                               &outData->brickTables, &outData->brickPool,
                               &desc.velocityTableOffset, &desc.velocityValScale,
                               &outData->allocatedBricks, &outData->totalBricks);
        BuildScalarChannelBricks(g.gGrid, g.nx, g.ny, g.nz, desc.bx, desc.by, desc.bz, g.sparse,
                                 &outData->brickTables, &outData->brickPool, &desc.gTableOffset,
                                 &desc.gValScale, &outData->allocatedBricks, &outData->totalBricks);

        if (desc.albedoTableOffset >= 0) {
            outData->maxAlbedoScales[v] = std::max(1.0f, desc.albedoValScale);
        }

        // Build 2-level majorant grid: 4x4x4 coarse + 16x16x16 fine (including density &
        // temperature)
        desc.majorantCoarseOffset = static_cast<uint32_t>(outData->majorants.size());
        outData->majorants.resize(outData->majorants.size() + kMajorantCoarseVoxels, 0.0f);
        desc.majorantFineOffset = static_cast<uint32_t>(outData->majorants.size());
        const size_t fineBase = outData->majorants.size();
        outData->majorants.resize(fineBase + kMajorantGridVoxels, 0.0f);

        const bool hasTemp = (g.temperature.size() == totalVoxels);
        std::vector<float> fineRaw(kMajorantGridVoxels, 0.0f);
        for (uint32_t z = 0u; z < g.nz; ++z) {
            uint32_t cz =
                std::min(kMajorantGridDim - 1u, (z * kMajorantGridDim) / std::max(1u, g.nz));
            for (uint32_t y = 0u; y < g.ny; ++y) {
                uint32_t cy =
                    std::min(kMajorantGridDim - 1u, (y * kMajorantGridDim) / std::max(1u, g.ny));
                for (uint32_t x = 0u; x < g.nx; ++x) {
                    uint32_t cx = std::min(kMajorantGridDim - 1u,
                                           (x * kMajorantGridDim) / std::max(1u, g.nx));
                    const size_t vIdx = (static_cast<size_t>(z) * g.ny + y) * g.nx + x;
                    float dVal = std::max(0.0f, g.density[vIdx]);
                    if (hasTemp) {
                        float tVal = std::max(0.0f, g.temperature[vIdx]);
                        if (tVal > 1e-4f) {
                            dVal = std::max(dVal, std::min(1.0f, tVal) * 0.25f);
                        }
                    }
                    uint32_t cIdx = (cz * kMajorantGridDim + cy) * kMajorantGridDim + cx;
                    fineRaw[cIdx] = std::max(fineRaw[cIdx], dVal);
                }
            }
        }

        // 3x3x3 dilation so trilinear filter bleed never enters a zero-majorant macro-cell
        for (uint32_t cz = 0u; cz < kMajorantGridDim; ++cz) {
            for (uint32_t cy = 0u; cy < kMajorantGridDim; ++cy) {
                for (uint32_t cx = 0u; cx < kMajorantGridDim; ++cx) {
                    float mVal = 0.0f;
                    for (int dz = -1; dz <= 1; ++dz) {
                        int ncz = static_cast<int>(cz) + dz;
                        if (ncz < 0 || ncz >= static_cast<int>(kMajorantGridDim)) continue;
                        for (int dy = -1; dy <= 1; ++dy) {
                            int ncy = static_cast<int>(cy) + dy;
                            if (ncy < 0 || ncy >= static_cast<int>(kMajorantGridDim)) continue;
                            for (int dx = -1; dx <= 1; ++dx) {
                                int ncx = static_cast<int>(cx) + dx;
                                if (ncx < 0 || ncx >= static_cast<int>(kMajorantGridDim)) continue;
                                uint32_t nIdx = (static_cast<uint32_t>(ncz) * kMajorantGridDim +
                                                 static_cast<uint32_t>(ncy)) *
                                                    kMajorantGridDim +
                                                static_cast<uint32_t>(ncx);
                                mVal = std::max(mVal, fineRaw[nIdx]);
                            }
                        }
                    }
                    uint32_t cIdx = (cz * kMajorantGridDim + cy) * kMajorantGridDim + cx;
                    float dilatedVal = (mVal > 0.0f) ? (mVal * 1.05f + 1e-4f) : 0.0f;
                    outData->majorants[fineBase + cIdx] = dilatedVal;

                    uint32_t gx = cx / 4u;
                    uint32_t gy = cy / 4u;
                    uint32_t gz = cz / 4u;
                    uint32_t coarseIdx = (gz * kMajorantCoarseDim + gy) * kMajorantCoarseDim + gx;
                    float& coarseSlot = outData->majorants[desc.majorantCoarseOffset + coarseIdx];
                    coarseSlot = std::max(coarseSlot, dilatedVal);
                }
            }
        }

        outData->descs[v] = desc;
    }
}

GpuVolumeSet::~GpuVolumeSet() {
    Clear();
}

void GpuVolumeSet::Clear() {
    dSparseDescs_.Free();
    dBrickTables_.Free();
    dBrickPool_.Free();
    dTransforms_.Free();
    dMajorants_.Free();
    dEmissiveCells_.Free();
    dEmissiveAlias_.Free();
    dVolumeRes_.Free();
    sparseVolumeCount_ = 0u;
    transformCount_ = 0u;
    emissiveCellCount_ = 0u;
    emissiveTotalPower_ = 0.0f;
    allocatedBricks_ = 0u;
    totalBricks_ = 0u;
    gpuMemoryBytes_ = 0u;
}

void GpuVolumeSet::BuildAndUpload(const std::vector<HostVolumeGrid>& volumes,
                                  const std::vector<GpuMedium>& inMedia,
                                  const std::vector<GpuMediumTransform>& inTransforms,
                                  std::vector<GpuMedium>* outMedia, int32_t cameraMediumId,
                                  bool hasInterfaceMaterials, bool hasMeshBoundedMedia) {
    Clear();
    *outMedia = inMedia;
    if (inMedia.empty()) {
        if (cameraMediumId >= 0 || hasInterfaceMaterials || hasMeshBoundedMedia) {
            GpuVolumeResources res{};
            res.cameraMediumId = cameraMediumId;
            res.hasInterfaceMaterials = hasInterfaceMaterials ? 1u : 0u;
            res.hasMeshBoundedMedia = hasMeshBoundedMedia ? 1u : 0u;
            dVolumeRes_.Upload(&res, 1u);
        }
        return;
    }

    HostSparseVolumeData hostData;
    BuildHostSparseVolumes(volumes, &hostData);

    std::vector<GpuMediumTransform> finalTransforms = inTransforms;
    for (GpuMediumTransform& xf : finalTransforms) {
        InvertAffine3x4(xf.localToWorld, xf.worldToLocal);
    }

    for (GpuMedium& m : *outMedia) {
        if (static_cast<MediumType>(m.type) != MediumType::kHeterogeneousGrid) continue;
        if (m.volumeIdx >= 0 && static_cast<size_t>(m.volumeIdx) < volumes.size()) {
            const size_t volIdx = static_cast<size_t>(m.volumeIdx);
            const HostVolumeGrid& vol = volumes[volIdx];
            m.bMin = vol.bMin;
            m.bMax = vol.bMax;
            m.isBounded = 1u;

            if (vol.HasNonIdentityTransform()) {
                GpuMediumTransform combined{};
                if (m.transformIdx >= 0 &&
                    static_cast<size_t>(m.transformIdx) < finalTransforms.size()) {
                    MultiplyAffine3x4(
                        finalTransforms[static_cast<size_t>(m.transformIdx)].localToWorld,
                        vol.worldFromVolume, combined.localToWorld);
                } else {
                    std::memcpy(combined.localToWorld, vol.worldFromVolume, sizeof(float) * 12u);
                }
                InvertAffine3x4(combined.localToWorld, combined.worldToLocal);
                m.transformIdx = static_cast<int32_t>(finalTransforms.size());
                finalTransforms.push_back(combined);
            }

            const float maxAlb = (volIdx < hostData.maxAlbedoScales.size())
                                     ? hostData.maxAlbedoScales[volIdx]
                                     : 1.0f;
            float maxSigmaT = MaxComponent((m.sigmaA + m.sigmaS * maxAlb) * m.densityScale);
            m.majorantSigmaT = std::max(1e-4f, maxSigmaT);
            m.gridDim = kMajorantGridDim;
        }
    }

    // Build Emissive-Volume Vose Alias Table over non-empty 16^3 macro-cells (sorted by
    // (mediumIdx, cellIdx) for O(log N) bounce-ray MIS lookup).
    std::vector<GpuEmissiveVolCell> emissiveCells;
    std::vector<float> emissiveWeights;
    double emissivePowerSum = 0.0;

    for (uint32_t mIdx = 0u; mIdx < static_cast<uint32_t>(outMedia->size()); ++mIdx) {
        const GpuMedium& m = (*outMedia)[mIdx];
        if (static_cast<MediumType>(m.type) != MediumType::kHeterogeneousGrid) continue;
        if (m.volumeIdx < 0 || static_cast<size_t>(m.volumeIdx) >= volumes.size()) continue;
        const bool hasBlackbody = (m.blackbodyIntensity > 0.0f);
        const bool hasConstEmit = (Luminance(m.emission) > 0.0f);
        if (!hasBlackbody && !hasConstEmit) continue;

        const HostVolumeGrid& vol = volumes[static_cast<size_t>(m.volumeIdx)];
        const size_t totalVoxels = static_cast<size_t>(vol.nx) * vol.ny * vol.nz;
        if (totalVoxels == 0u || vol.density.size() != totalVoxels) continue;
        const bool hasTemp = (vol.temperature.size() == totalVoxels);
        if (!hasTemp && !hasConstEmit) continue;

        float detScale = 1.0f;
        if (m.transformIdx >= 0 && static_cast<size_t>(m.transformIdx) < finalTransforms.size()) {
            const float* a = finalTransforms[static_cast<size_t>(m.transformIdx)].localToWorld;
            float det = a[0] * (a[5] * a[10] - a[6] * a[9]) - a[1] * (a[4] * a[10] - a[6] * a[8]) +
                        a[2] * (a[4] * a[9] - a[5] * a[8]);
            detScale = std::max(1e-6f, std::fabs(det));
        }

        Vec3f diag = Max(Vec3f(1e-6f), m.bMax - m.bMin);
        float invN = 1.0f / static_cast<float>(kMajorantGridDim);
        float cellWorldVol = (diag.x * invN) * (diag.y * invN) * (diag.z * invN) * detScale;

        std::vector<double> cellSum(kMajorantGridVoxels, 0.0);
        std::vector<uint32_t> cellCnt(kMajorantGridVoxels, 0u);

        auto evalVoxelLum = [&](uint32_t vx, uint32_t vy, uint32_t vz) -> double {
            const size_t vIdx = (static_cast<size_t>(vz) * vol.ny + vy) * vol.nx + vx;
            float rho = std::max(0.0f, vol.density[vIdx]) * m.densityScale;
            Vec3f le(0.0f);
            if (hasTemp && hasBlackbody) {
                float tempK = std::max(0.0f, vol.temperature[vIdx]) * m.blackbodyTempScale;
                if (tempK >= 600.0f && rho > 0.0f) {
                    le += (m.sigmaA * rho) * BlackbodyPlanckRGB(tempK) * m.blackbodyIntensity;
                }
            }
            if (hasConstEmit && rho > 0.0f) {
                le += m.emission * rho;
            }
            return static_cast<double>(std::max(0.0f, Luminance(le)));
        };

        for (uint32_t z = 0u; z < vol.nz; ++z) {
            uint32_t cz =
                std::min(kMajorantGridDim - 1u, (z * kMajorantGridDim) / std::max(1u, vol.nz));
            for (uint32_t y = 0u; y < vol.ny; ++y) {
                uint32_t cy =
                    std::min(kMajorantGridDim - 1u, (y * kMajorantGridDim) / std::max(1u, vol.ny));
                for (uint32_t x = 0u; x < vol.nx; ++x) {
                    uint32_t cx = std::min(kMajorantGridDim - 1u,
                                           (x * kMajorantGridDim) / std::max(1u, vol.nx));
                    uint32_t cIdx = (cz * kMajorantGridDim + cy) * kMajorantGridDim + cx;
                    cellSum[cIdx] += evalVoxelLum(x, y, z);
                    cellCnt[cIdx] += 1u;
                }
            }
        }

        for (uint32_t cz = 0u; cz < kMajorantGridDim; ++cz) {
            for (uint32_t cy = 0u; cy < kMajorantGridDim; ++cy) {
                for (uint32_t cx = 0u; cx < kMajorantGridDim; ++cx) {
                    uint32_t cIdx = (cz * kMajorantGridDim + cy) * kMajorantGridDim + cx;
                    double meanLum = 0.0;
                    if (cellCnt[cIdx] > 0u) {
                        meanLum = cellSum[cIdx] / static_cast<double>(cellCnt[cIdx]);
                    } else {
                        uint32_t vx = std::min(vol.nx - 1u, (cx * vol.nx) / kMajorantGridDim);
                        uint32_t vy = std::min(vol.ny - 1u, (cy * vol.ny) / kMajorantGridDim);
                        uint32_t vz = std::min(vol.nz - 1u, (cz * vol.nz) / kMajorantGridDim);
                        meanLum = evalVoxelLum(vx, vy, vz);
                    }
                    double power = 4.0 * static_cast<double>(kPi) * meanLum *
                                   static_cast<double>(cellWorldVol);
                    if (power > 1e-6) {
                        GpuEmissiveVolCell cell{};
                        cell.mediumIdx = mIdx;
                        cell.cellIdx = cIdx;
                        cell.worldVolume = cellWorldVol;
                        cell.power = static_cast<float>(power);
                        emissiveCells.push_back(cell);
                        emissiveWeights.push_back(cell.power);
                        emissivePowerSum += power;
                    }
                }
            }
        }
    }

    std::vector<AliasEntry> emissiveAlias;
    if (!emissiveCells.empty() && emissivePowerSum > 0.0) {
        BuildAliasTable(emissiveWeights, &emissiveAlias);
        emissiveCellCount_ = static_cast<uint32_t>(emissiveCells.size());
        emissiveTotalPower_ = static_cast<float>(emissivePowerSum);
        dEmissiveCells_.Upload(emissiveCells);
        dEmissiveAlias_.Upload(emissiveAlias);
        gpuMemoryBytes_ += emissiveCells.size() * sizeof(GpuEmissiveVolCell) +
                           emissiveAlias.size() * sizeof(AliasEntry);
    }

    allocatedBricks_ = hostData.allocatedBricks;
    totalBricks_ = hostData.totalBricks;
    sparseVolumeCount_ = static_cast<uint32_t>(hostData.descs.size());
    transformCount_ = static_cast<uint32_t>(finalTransforms.size());

    if (!hostData.descs.empty()) {
        dSparseDescs_.Upload(hostData.descs);
        gpuMemoryBytes_ += hostData.descs.size() * sizeof(GpuSparseVolumeDesc);
    }
    if (!hostData.brickTables.empty()) {
        dBrickTables_.Upload(hostData.brickTables);
        gpuMemoryBytes_ += hostData.brickTables.size() * sizeof(int32_t);
    }
    if (!hostData.brickPool.empty()) {
        dBrickPool_.Upload(hostData.brickPool);
        gpuMemoryBytes_ += hostData.brickPool.size() * sizeof(uint16_t);
    }
    if (!finalTransforms.empty()) {
        dTransforms_.Upload(finalTransforms);
        gpuMemoryBytes_ += finalTransforms.size() * sizeof(GpuMediumTransform);
    }
    if (!hostData.majorants.empty()) {
        dMajorants_.Upload(hostData.majorants);
        gpuMemoryBytes_ += hostData.majorants.size() * sizeof(float);
    }

    if (sparseVolumeCount_ > 0u || transformCount_ > 0u || emissiveCellCount_ > 0u ||
        cameraMediumId >= 0 || hasInterfaceMaterials || hasMeshBoundedMedia) {
        GpuVolumeResources res{};
        res.sparseVolumes = dSparseDescs_.Data();
        res.brickTables = dBrickTables_.Data();
        res.brickPool = dBrickPool_.Data();
        res.transforms = dTransforms_.Data();
        res.majorants = dMajorants_.Data();
        res.emissiveCells = dEmissiveCells_.Data();
        res.emissiveAlias = dEmissiveAlias_.Data();
        res.sparseVolumeCount = sparseVolumeCount_;
        res.transformCount = transformCount_;
        res.cameraMediumId = cameraMediumId;
        res.hasInterfaceMaterials = hasInterfaceMaterials ? 1u : 0u;
        res.hasMeshBoundedMedia = hasMeshBoundedMedia ? 1u : 0u;
        res.emissiveCellCount = emissiveCellCount_;
        res.emissiveTotalPower = emissiveTotalPower_;
        dVolumeRes_.Upload(&res, 1u);
    }
}

} // namespace pbrt
