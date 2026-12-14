#include "media/volume_grid.hpp"

#include "core/io_utils.hpp"
#include "core/transform.hpp"

#include <blosc.h>
#include <miniz.h>
#include <nanovdb/NanoVDB.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pbrt {

namespace {

static_assert(sizeof(nanovdb::GridData) == 672u, "Unexpected NanoVDB GridData ABI size");
static_assert(sizeof(nanovdb::TreeData) == 64u, "Unexpected NanoVDB TreeData ABI size");
static_assert(sizeof(nanovdb::io::FileHeader) == 16u, "Unexpected NanoVDB FileHeader size");
static_assert(sizeof(nanovdb::io::FileMetaData) == 176u, "Unexpected NanoVDB FileMetaData size");

struct ByteReader {
    const uint8_t* data = nullptr;
    size_t size = 0u;
    size_t pos = 0u;

    bool Ok(size_t n) const { return pos <= size && n <= (size - pos); }

    bool Seek(size_t newPos) {
        if (newPos > size) return false;
        pos = newPos;
        return true;
    }

    bool ReadBytes(void* dst, size_t n) {
        if (!Ok(n)) return false;
        if (n > 0u) std::memcpy(dst, data + pos, n);
        pos += n;
        return true;
    }

    template <typename T> bool Read(T* out) { return ReadBytes(out, sizeof(T)); }

    bool ReadString(std::string* out) {
        uint32_t len = 0u;
        if (!Read(&len) || len > 1048576u || !Ok(len)) return false;
        out->assign(reinterpret_cast<const char*>(data + pos), len);
        pos += len;
        return true;
    }
};

struct ByteWriter {
    std::vector<uint8_t> buf;

    void WriteBytes(const void* src, size_t n) {
        if (n == 0u) return;
        const auto* p = reinterpret_cast<const uint8_t*>(src);
        buf.insert(buf.end(), p, p + n);
    }

    template <typename T> void Write(const T& v) { WriteBytes(&v, sizeof(T)); }

    void WriteString(const std::string& s) {
        uint32_t len = static_cast<uint32_t>(s.size());
        Write(len);
        WriteBytes(s.data(), len);
    }

    void PatchAt(size_t offset, const void* src, size_t n) {
        if (offset + n <= buf.size()) {
            std::memcpy(buf.data() + offset, src, n);
        }
    }
};

struct alignas(NANOVDB_DATA_ALIGNMENT) AlignedBlock32 {
    uint8_t bytes[NANOVDB_DATA_ALIGNMENT]{};
};

class AlignedBytes {
public:
    AlignedBytes() = default;

    explicit AlignedBytes(size_t byteSize) : byteSize_(byteSize) {
        blocks_.resize((byteSize + NANOVDB_DATA_ALIGNMENT - 1u) / NANOVDB_DATA_ALIGNMENT);
    }

    uint8_t* Data() {
        return blocks_.empty() ? nullptr : reinterpret_cast<uint8_t*>(blocks_.data());
    }

    const uint8_t* Data() const {
        return blocks_.empty() ? nullptr : reinterpret_cast<const uint8_t*>(blocks_.data());
    }

    size_t Size() const { return byteSize_; }

private:
    std::vector<AlignedBlock32> blocks_;
    size_t byteSize_ = 0u;
};

bool WriteBinaryFile(const std::string& path, const std::vector<uint8_t>& buf) {
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) return false;
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return out.good();
}

enum class BlockCodec : uint8_t {
    kNone = 0,
    kZip = 1,
    kBlosc = 2,
};

bool ZlibDecompress(const uint8_t* src, size_t srcLen, uint8_t* dst, size_t dstLen) {
    mz_ulong outLen = static_cast<mz_ulong>(dstLen);
    int res = mz_uncompress(dst, &outLen, src, static_cast<mz_ulong>(srcLen));
    return res == MZ_OK && static_cast<size_t>(outLen) == dstLen;
}

bool ZlibCompress(const uint8_t* src, size_t srcLen, std::vector<uint8_t>* out) {
    mz_ulong bound = mz_compressBound(static_cast<mz_ulong>(srcLen));
    out->resize(static_cast<size_t>(bound));
    mz_ulong outLen = bound;
    int res =
        mz_compress2(out->data(), &outLen, src, static_cast<mz_ulong>(srcLen), MZ_DEFAULT_LEVEL);
    if (res != MZ_OK) return false;
    out->resize(static_cast<size_t>(outLen));
    return true;
}

bool BloscDecompress(const uint8_t* chunk, size_t chunkLen, uint8_t* dst, size_t expectedNbytes) {
    if (expectedNbytes == 0u) return true;
    if (chunk == nullptr || dst == nullptr || chunkLen < BLOSC_MIN_HEADER_LENGTH) return false;
    size_t nbytes = 0u;
    size_t cbytes = 0u;
    size_t blocksize = 0u;
    blosc_cbuffer_sizes(chunk, &nbytes, &cbytes, &blocksize);
    if (nbytes != expectedNbytes || cbytes == 0u || cbytes > chunkLen) return false;
    size_t validatedNbytes = 0u;
    if (blosc_cbuffer_validate(chunk, chunkLen, &validatedNbytes) != 0 ||
        validatedNbytes != expectedNbytes) {
        return false;
    }
    const int res = blosc_decompress_ctx(chunk, dst, expectedNbytes, 1);
    return res >= 0 && static_cast<size_t>(res) == expectedNbytes;
}

bool DecompressCodecBlock(BlockCodec codec, const uint8_t* src, size_t srcLen, uint8_t* dst,
                          size_t dstLen) {
    if (codec == BlockCodec::kZip) return ZlibDecompress(src, srcLen, dst, dstLen);
    if (codec == BlockCodec::kBlosc) return BloscDecompress(src, srcLen, dst, dstLen);
    if (srcLen != dstLen) return false;
    if (dstLen > 0u) std::memcpy(dst, src, dstLen);
    return true;
}

enum class VolumeChannelKind : uint8_t {
    kUnknown = 0,
    kDensity = 1,
    kTemperature = 2,
    kAlbedo = 3,
    kVelocity = 4,
    kAnisotropyG = 5,
};

std::string CleanChannelName(const std::string& raw) {
    std::string s = raw;
    size_t sep = s.find('\x1e');
    if (sep != std::string::npos) s = s.substr(0, sep);
    return ToLowerAscii(std::move(s));
}

VolumeChannelKind ClassifyChannelName(const std::string& rawName, bool isVec3) {
    std::string n = CleanChannelName(rawName);
    if (n == "density" || n == "dens" || n == "fog" || n == "smoke") {
        return isVec3 ? VolumeChannelKind::kUnknown : VolumeChannelKind::kDensity;
    }
    if (n == "temperature" || n == "temp" || n == "heat" || n == "flame" || n == "fuel") {
        return isVec3 ? VolumeChannelKind::kUnknown : VolumeChannelKind::kTemperature;
    }
    if (n == "albedo" || n == "cd" || n == "color" || n == "sigma_s" || n == "scatter_color") {
        return isVec3 ? VolumeChannelKind::kAlbedo : VolumeChannelKind::kUnknown;
    }
    if (n == "velocity" || n == "vel" || n == "v") {
        return isVec3 ? VolumeChannelKind::kVelocity : VolumeChannelKind::kUnknown;
    }
    if (n == "g" || n == "anisotropy" || n == "phase_g") {
        return isVec3 ? VolumeChannelKind::kUnknown : VolumeChannelKind::kAnisotropyG;
    }
    return VolumeChannelKind::kUnknown;
}

struct SparseLeafBlock {
    int32_t ox = 0;
    int32_t oy = 0;
    int32_t oz = 0;
    bool isVec3 = false;
    uint64_t mask[8]{};
    std::vector<float> values;
};

struct SparseTileBlock {
    int32_t ox = 0;
    int32_t oy = 0;
    int32_t oz = 0;
    int32_t dim = 8;
    float v[3]{0.0f, 0.0f, 0.0f};
};

struct ExtractedGrid {
    std::string name;
    bool isVec3 = false;
    VolumeChannelKind kind = VolumeChannelKind::kUnknown;
    float indexToWorld[12] = {
        1.0f, 0.0f, 0.0f, 0.0f, //
        0.0f, 1.0f, 0.0f, 0.0f, //
        0.0f, 0.0f, 1.0f, 0.0f,
    };
    std::vector<SparseLeafBlock> leaves;
    std::vector<SparseTileBlock> tiles;
};

bool IsAxisAlignedPositiveScale(const float m[12]) {
    if (m[0] <= 1e-8f || m[5] <= 1e-8f || m[10] <= 1e-8f) return false;
    constexpr float kEps = 1e-5f;
    return std::fabs(m[1]) < kEps && std::fabs(m[2]) < kEps && std::fabs(m[4]) < kEps &&
           std::fabs(m[6]) < kEps && std::fabs(m[8]) < kEps && std::fabs(m[9]) < kEps;
}

bool PackExtractedGridsToHostVolume(std::vector<ExtractedGrid>& grids, HostVolumeGrid* outGrid) {
    if (grids.empty() || outGrid == nullptr) return false;

    bool hasDensity = false;
    for (const ExtractedGrid& g : grids) {
        if (g.kind == VolumeChannelKind::kDensity) {
            hasDensity = true;
            break;
        }
    }
    if (!hasDensity) {
        for (ExtractedGrid& g : grids) {
            if (!g.isVec3 && (!g.leaves.empty() || !g.tiles.empty())) {
                g.kind = VolumeChannelKind::kDensity;
                hasDensity = true;
                break;
            }
        }
    }
    if (!hasDensity) return false;

    int32_t iMin[3] = {std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::max(),
                       std::numeric_limits<int32_t>::max()};
    int32_t iMax[3] = {std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::min(),
                       std::numeric_limits<int32_t>::min()};

    const ExtractedGrid* primaryGrid = nullptr;
    for (const ExtractedGrid& g : grids) {
        if (g.kind == VolumeChannelKind::kUnknown) continue;
        if (g.kind == VolumeChannelKind::kDensity && primaryGrid == nullptr) {
            primaryGrid = &g;
        }
        for (const SparseLeafBlock& leaf : g.leaves) {
            for (int bit = 0; bit < 512; ++bit) {
                if ((leaf.mask[bit >> 6] & (1ULL << (bit & 63))) == 0ULL) continue;
                int32_t x = leaf.ox + ((bit >> 6) & 7);
                int32_t y = leaf.oy + ((bit >> 3) & 7);
                int32_t z = leaf.oz + (bit & 7);
                iMin[0] = std::min(iMin[0], x);
                iMin[1] = std::min(iMin[1], y);
                iMin[2] = std::min(iMin[2], z);
                iMax[0] = std::max(iMax[0], x);
                iMax[1] = std::max(iMax[1], y);
                iMax[2] = std::max(iMax[2], z);
            }
        }
        for (const SparseTileBlock& tile : g.tiles) {
            if (tile.dim > 512) continue;
            iMin[0] = std::min(iMin[0], tile.ox);
            iMin[1] = std::min(iMin[1], tile.oy);
            iMin[2] = std::min(iMin[2], tile.oz);
            iMax[0] = std::max(iMax[0], tile.ox + tile.dim - 1);
            iMax[1] = std::max(iMax[1], tile.oy + tile.dim - 1);
            iMax[2] = std::max(iMax[2], tile.oz + tile.dim - 1);
        }
    }

    if (iMin[0] > iMax[0] || primaryGrid == nullptr) return false;

    const int64_t rawNx = static_cast<int64_t>(iMax[0]) - iMin[0] + 1;
    const int64_t rawNy = static_cast<int64_t>(iMax[1]) - iMin[1] + 1;
    const int64_t rawNz = static_cast<int64_t>(iMax[2]) - iMin[2] + 1;
    if (rawNx <= 0 || rawNy <= 0 || rawNz <= 0) return false;

    constexpr int64_t kMaxAxis = 512;
    const uint32_t strideX =
        static_cast<uint32_t>(std::max<int64_t>(1, (rawNx + kMaxAxis - 1) / kMaxAxis));
    const uint32_t strideY =
        static_cast<uint32_t>(std::max<int64_t>(1, (rawNy + kMaxAxis - 1) / kMaxAxis));
    const uint32_t strideZ =
        static_cast<uint32_t>(std::max<int64_t>(1, (rawNz + kMaxAxis - 1) / kMaxAxis));

    const uint32_t nx = static_cast<uint32_t>((rawNx + strideX - 1) / strideX);
    const uint32_t ny = static_cast<uint32_t>((rawNy + strideY - 1) / strideY);
    const uint32_t nz = static_cast<uint32_t>((rawNz + strideZ - 1) / strideZ);
    const size_t totalVoxels = static_cast<size_t>(nx) * ny * nz;

    *outGrid = HostVolumeGrid{};
    outGrid->nx = nx;
    outGrid->ny = ny;
    outGrid->nz = nz;
    outGrid->density.assign(totalVoxels, 0.0f);

    for (const ExtractedGrid& g : grids) {
        if (g.kind == VolumeChannelKind::kUnknown) continue;
        std::vector<float>* dst = nullptr;
        size_t comps = 1u;
        if (g.kind == VolumeChannelKind::kDensity) {
            dst = &outGrid->density;
        } else if (g.kind == VolumeChannelKind::kTemperature) {
            outGrid->temperature.assign(totalVoxels, 0.0f);
            dst = &outGrid->temperature;
        } else if (g.kind == VolumeChannelKind::kAlbedo) {
            outGrid->albedo.assign(totalVoxels * 3u, 0.0f);
            dst = &outGrid->albedo;
            comps = 3u;
        } else if (g.kind == VolumeChannelKind::kVelocity) {
            outGrid->velocity.assign(totalVoxels * 3u, 0.0f);
            dst = &outGrid->velocity;
            comps = 3u;
        } else if (g.kind == VolumeChannelKind::kAnisotropyG) {
            outGrid->gGrid.assign(totalVoxels, 0.0f);
            dst = &outGrid->gGrid;
        }
        if (dst == nullptr) continue;

        for (const SparseTileBlock& tile : g.tiles) {
            if (tile.dim > 512) continue;
            for (int32_t dz = 0; dz < tile.dim; ++dz) {
                int32_t z = tile.oz + dz;
                if (z < iMin[2] || z > iMax[2]) continue;
                uint32_t gz = static_cast<uint32_t>(z - iMin[2]) / strideZ;
                for (int32_t dy = 0; dy < tile.dim; ++dy) {
                    int32_t y = tile.oy + dy;
                    if (y < iMin[1] || y > iMax[1]) continue;
                    uint32_t gy = static_cast<uint32_t>(y - iMin[1]) / strideY;
                    for (int32_t dx = 0; dx < tile.dim; ++dx) {
                        int32_t x = tile.ox + dx;
                        if (x < iMin[0] || x > iMax[0]) continue;
                        uint32_t gx = static_cast<uint32_t>(x - iMin[0]) / strideX;
                        size_t idx = (static_cast<size_t>(gz) * ny + gy) * nx + gx;
                        if (comps == 1u) {
                            (*dst)[idx] = tile.v[0];
                        } else {
                            std::memcpy(&(*dst)[idx * 3u], tile.v, 3u * sizeof(float));
                        }
                    }
                }
            }
        }

        for (const SparseLeafBlock& leaf : g.leaves) {
            for (int bit = 0; bit < 512; ++bit) {
                if ((leaf.mask[bit >> 6] & (1ULL << (bit & 63))) == 0ULL) continue;
                int32_t x = leaf.ox + ((bit >> 6) & 7);
                int32_t y = leaf.oy + ((bit >> 3) & 7);
                int32_t z = leaf.oz + (bit & 7);
                if (x < iMin[0] || x > iMax[0] || y < iMin[1] || y > iMax[1] || z < iMin[2] ||
                    z > iMax[2]) {
                    continue;
                }
                uint32_t gx = static_cast<uint32_t>(x - iMin[0]) / strideX;
                uint32_t gy = static_cast<uint32_t>(y - iMin[1]) / strideY;
                uint32_t gz = static_cast<uint32_t>(z - iMin[2]) / strideZ;
                size_t idx = (static_cast<size_t>(gz) * ny + gy) * nx + gx;
                if (comps == 1u) {
                    (*dst)[idx] = leaf.values[static_cast<size_t>(bit)];
                } else {
                    std::memcpy(&(*dst)[idx * 3u], &leaf.values[static_cast<size_t>(bit) * 3u],
                                3u * sizeof(float));
                }
            }
        }
    }

    const float* xf = primaryGrid->indexToWorld;
    Point3f idxMin(static_cast<float>(iMin[0]) - 0.5f, static_cast<float>(iMin[1]) - 0.5f,
                   static_cast<float>(iMin[2]) - 0.5f);
    Point3f idxMax(static_cast<float>(iMin[0]) + static_cast<float>(nx * strideX) - 0.5f,
                   static_cast<float>(iMin[1]) + static_cast<float>(ny * strideY) - 0.5f,
                   static_cast<float>(iMin[2]) + static_cast<float>(nz * strideZ) - 0.5f);
    if (IsAxisAlignedPositiveScale(xf)) {
        outGrid->bMin = TransformPoint3x4(xf, idxMin);
        outGrid->bMax = TransformPoint3x4(xf, idxMax);
    } else {
        outGrid->bMin = idxMin;
        outGrid->bMax = idxMax;
        outGrid->worldFromVolume = Affine3x4::FromRowMajor(xf);
    }
    return true;
}

void ComputeGridIndexToWorld(const HostVolumeGrid& grid, float outM[12]) {
    Vec3f diag = Max(Vec3f(1e-6f), grid.bMax - grid.bMin);
    float sx = diag.x / static_cast<float>(std::max(1u, grid.nx));
    float sy = diag.y / static_cast<float>(std::max(1u, grid.ny));
    float sz = diag.z / static_cast<float>(std::max(1u, grid.nz));
    float localIdxToBox[12] = {
        sx,   0.0f, 0.0f, grid.bMin.x + 0.5f * sx, //
        0.0f, sy,   0.0f, grid.bMin.y + 0.5f * sy, //
        0.0f, 0.0f, sz,   grid.bMin.z + 0.5f * sz,
    };
    if (!grid.HasNonIdentityTransform()) {
        std::memcpy(outM, localIdxToBox, sizeof(float) * 12u);
        return;
    }
    MultiplyAffine3x4(grid.worldFromVolume.Data(), localIdxToBox, outM);
}

struct WriteChannelSpec {
    std::string name;
    bool isVec3 = false;
    const std::vector<float>* data = nullptr;
};

struct BuiltVdbLeaf {
    int32_t ox = 0;
    int32_t oy = 0;
    int32_t oz = 0;
    uint64_t mask[8]{};
    std::vector<float> vals;
};

struct BuiltVdbLower {
    int32_t ox = 0;
    int32_t oy = 0;
    int32_t oz = 0;
    uint64_t childMask[64]{};
    std::map<uint32_t, BuiltVdbLeaf> leaves;

    const std::map<uint32_t, BuiltVdbLeaf>& Children() const { return leaves; }
};

struct BuiltVdbUpper {
    int32_t ox = 0;
    int32_t oy = 0;
    int32_t oz = 0;
    uint64_t childMask[512]{};
    std::map<uint32_t, BuiltVdbLower> lowers;

    const std::map<uint32_t, BuiltVdbLower>& Children() const { return lowers; }
};

std::map<std::tuple<int32_t, int32_t, int32_t>, BuiltVdbUpper>
BuildSparse543Hierarchy(const HostVolumeGrid& grid, const WriteChannelSpec& ch) {
    std::map<std::tuple<int32_t, int32_t, int32_t>, BuiltVdbUpper> uppers;
    const uint32_t bx = (grid.nx + 7u) / 8u;
    const uint32_t by = (grid.ny + 7u) / 8u;
    const uint32_t bz = (grid.nz + 7u) / 8u;

    for (uint32_t bcz = 0u; bcz < bz; ++bcz) {
        for (uint32_t bcy = 0u; bcy < by; ++bcy) {
            for (uint32_t bcx = 0u; bcx < bx; ++bcx) {
                BuiltVdbLeaf leaf{};
                leaf.ox = static_cast<int32_t>(bcx * 8u);
                leaf.oy = static_cast<int32_t>(bcy * 8u);
                leaf.oz = static_cast<int32_t>(bcz * 8u);
                leaf.vals.assign(ch.isVec3 ? 1536u : 512u, 0.0f);
                bool anyActive = false;

                for (uint32_t lz = 0u; lz < 8u; ++lz) {
                    uint32_t gz = bcz * 8u + lz;
                    if (gz >= grid.nz) continue;
                    for (uint32_t ly = 0u; ly < 8u; ++ly) {
                        uint32_t gy = bcy * 8u + ly;
                        if (gy >= grid.ny) continue;
                        for (uint32_t lx = 0u; lx < 8u; ++lx) {
                            uint32_t gx = bcx * 8u + lx;
                            if (gx >= grid.nx) continue;
                            const size_t srcIdx =
                                (static_cast<size_t>(gz) * grid.ny + gy) * grid.nx + gx;
                            const uint32_t bit = (lx << 6u) | (ly << 3u) | lz;
                            if (ch.isVec3) {
                                float vx = (*ch.data)[srcIdx * 3u + 0u];
                                float vy = (*ch.data)[srcIdx * 3u + 1u];
                                float vz = (*ch.data)[srcIdx * 3u + 2u];
                                if (std::fabs(vx) > 1e-6f || std::fabs(vy) > 1e-6f ||
                                    std::fabs(vz) > 1e-6f) {
                                    leaf.mask[bit >> 6u] |= (1ULL << (bit & 63u));
                                    leaf.vals[bit * 3u + 0u] = vx;
                                    leaf.vals[bit * 3u + 1u] = vy;
                                    leaf.vals[bit * 3u + 2u] = vz;
                                    anyActive = true;
                                }
                            } else {
                                float v = (*ch.data)[srcIdx];
                                if (std::fabs(v) > 1e-6f) {
                                    leaf.mask[bit >> 6u] |= (1ULL << (bit & 63u));
                                    leaf.vals[bit] = v;
                                    anyActive = true;
                                }
                            }
                        }
                    }
                }
                if (!anyActive) continue;

                int32_t uox = (leaf.ox & ~4095);
                int32_t uoy = (leaf.oy & ~4095);
                int32_t uoz = (leaf.oz & ~4095);
                auto& upper = uppers[{uox, uoy, uoz}];
                upper.ox = uox;
                upper.oy = uoy;
                upper.oz = uoz;

                uint32_t uIdx = (static_cast<uint32_t>((leaf.ox - uox) >> 7) << 10u) |
                                (static_cast<uint32_t>((leaf.oy - uoy) >> 7) << 5u) |
                                static_cast<uint32_t>((leaf.oz - uoz) >> 7);
                upper.childMask[uIdx >> 6u] |= (1ULL << (uIdx & 63u));
                auto& lower = upper.lowers[uIdx];
                lower.ox = uox + static_cast<int32_t>((uIdx >> 10u) & 31u) * 128;
                lower.oy = uoy + static_cast<int32_t>((uIdx >> 5u) & 31u) * 128;
                lower.oz = uoz + static_cast<int32_t>(uIdx & 31u) * 128;

                uint32_t lIdx = (static_cast<uint32_t>((leaf.ox - lower.ox) >> 3) << 8u) |
                                (static_cast<uint32_t>((leaf.oy - lower.oy) >> 3) << 4u) |
                                static_cast<uint32_t>((leaf.oz - lower.oz) >> 3);
                lower.childMask[lIdx >> 6u] |= (1ULL << (lIdx & 63u));
                lower.leaves[lIdx] = std::move(leaf);
            }
        }
    }
    return uppers;
}

bool ValidateAndCollectWriteChannels(const HostVolumeGrid& grid,
                                     std::vector<WriteChannelSpec>* outChans,
                                     float outIdxToWorld[12]) {
    const size_t total = static_cast<size_t>(grid.nx) * grid.ny * grid.nz;
    if (grid.nx == 0u || grid.ny == 0u || grid.nz == 0u || grid.density.size() != total) {
        return false;
    }

    outChans->clear();
    outChans->push_back({"density", false, &grid.density});
    if (grid.temperature.size() == total) {
        outChans->push_back({"temperature", false, &grid.temperature});
    }
    if (grid.albedo.size() == total * 3u) {
        outChans->push_back({"albedo", true, &grid.albedo});
    }
    if (grid.velocity.size() == total * 3u) {
        outChans->push_back({"velocity", true, &grid.velocity});
    }
    if (grid.gGrid.size() == total) {
        outChans->push_back({"g", false, &grid.gGrid});
    }
    ComputeGridIndexToWorld(grid, outIdxToWorld);
    return true;
}

constexpr uint64_t kVdbMagic = 0x0000000056444220ULL;
constexpr uint32_t kVdbCompressZip = 0x1u;
constexpr uint32_t kVdbCompressActiveMask = 0x2u;
constexpr uint32_t kVdbCompressBlosc = 0x4u;

enum class VdbElemType : uint8_t {
    kFloat = 0,
    kHalf = 1,
    kDouble = 2,
    kVec3f = 3,
    kVec3Half = 4,
    kVec3d = 5,
};

size_t VdbElemBytes(VdbElemType t) {
    switch (t) {
    case VdbElemType::kFloat:
        return 4u;
    case VdbElemType::kHalf:
        return 2u;
    case VdbElemType::kDouble:
        return 8u;
    case VdbElemType::kVec3f:
        return 12u;
    case VdbElemType::kVec3Half:
        return 6u;
    case VdbElemType::kVec3d:
        return 24u;
    }
    return 4u;
}

void DecodeVdbElement(const uint8_t* p, VdbElemType t, float out[3]) {
    out[0] = 0.0f;
    out[1] = 0.0f;
    out[2] = 0.0f;
    if (t == VdbElemType::kFloat) {
        std::memcpy(&out[0], p, 4);
    } else if (t == VdbElemType::kHalf) {
        uint16_t h = 0u;
        std::memcpy(&h, p, 2);
        out[0] = HalfToFloat(h);
    } else if (t == VdbElemType::kDouble) {
        double d = 0.0;
        std::memcpy(&d, p, 8);
        out[0] = static_cast<float>(d);
    } else if (t == VdbElemType::kVec3f) {
        std::memcpy(out, p, 12);
    } else if (t == VdbElemType::kVec3Half) {
        uint16_t h[3]{};
        std::memcpy(h, p, 6);
        out[0] = HalfToFloat(h[0]);
        out[1] = HalfToFloat(h[1]);
        out[2] = HalfToFloat(h[2]);
    } else if (t == VdbElemType::kVec3d) {
        double d[3]{};
        std::memcpy(d, p, 24);
        out[0] = static_cast<float>(d[0]);
        out[1] = static_cast<float>(d[1]);
        out[2] = static_cast<float>(d[2]);
    }
}

void EncodeVdbElement(const float in[3], VdbElemType t, uint8_t* p) {
    if (t == VdbElemType::kFloat) {
        std::memcpy(p, &in[0], 4);
    } else if (t == VdbElemType::kHalf) {
        uint16_t h = FloatToHalf(in[0]);
        std::memcpy(p, &h, 2);
    } else if (t == VdbElemType::kDouble) {
        double d = static_cast<double>(in[0]);
        std::memcpy(p, &d, 8);
    } else if (t == VdbElemType::kVec3f) {
        std::memcpy(p, in, 12);
    } else if (t == VdbElemType::kVec3Half) {
        uint16_t h[3] = {FloatToHalf(in[0]), FloatToHalf(in[1]), FloatToHalf(in[2])};
        std::memcpy(p, h, 6);
    } else if (t == VdbElemType::kVec3d) {
        double d[3] = {static_cast<double>(in[0]), static_cast<double>(in[1]),
                       static_cast<double>(in[2])};
        std::memcpy(p, d, 24);
    }
}

struct VdbMetaMap {
    std::unordered_map<std::string, std::pair<std::string, std::vector<uint8_t>>> entries;
};

bool ReadVdbMetaMap(ByteReader& r, VdbMetaMap* out) {
    uint32_t count = 0u;
    if (!r.Read(&count) || count > 65536u) return false;
    for (uint32_t i = 0u; i < count; ++i) {
        std::string name;
        std::string typeName;
        uint32_t byteSize = 0u;
        if (!r.ReadString(&name) || !r.ReadString(&typeName) || !r.Read(&byteSize)) return false;
        if (!r.Ok(byteSize)) return false;
        std::vector<uint8_t> payload(byteSize);
        if (byteSize > 0u && !r.ReadBytes(payload.data(), byteSize)) return false;
        if (out != nullptr) {
            out->entries[name] = {std::move(typeName), std::move(payload)};
        }
    }
    return true;
}

void WriteVdbMetaEntry(ByteWriter& w, const std::string& name, const std::string& typeName,
                       const void* payload, uint32_t byteSize) {
    w.WriteString(name);
    w.WriteString(typeName);
    w.Write(byteSize);
    w.WriteBytes(payload, byteSize);
}

bool ReadVdbTransform(ByteReader& r, float outIndexToWorld[12]) {
    std::string mapType;
    if (!r.ReadString(&mapType)) return false;

    for (int i = 0; i < 12; ++i) {
        outIndexToWorld[i] = (i == 0 || i == 5 || i == 10) ? 1.0f : 0.0f;
    }

    if (mapType == "AffineMap" || mapType == "UnitaryMap") {
        double m[16]{};
        if (!r.ReadBytes(m, sizeof(m))) return false;
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 4; ++col) {
                outIndexToWorld[row * 4 + col] = static_cast<float>(m[col * 4 + row]);
            }
        }
        return true;
    }
    if (mapType == "ScaleTranslateMap" || mapType == "UniformScaleTranslateMap") {
        double s[3]{};
        double t[3]{};
        if (!r.ReadBytes(s, sizeof(s)) || !r.ReadBytes(t, sizeof(t))) return false;
        outIndexToWorld[0] = static_cast<float>(s[0]);
        outIndexToWorld[5] = static_cast<float>(s[1]);
        outIndexToWorld[10] = static_cast<float>(s[2]);
        outIndexToWorld[3] = static_cast<float>(t[0]);
        outIndexToWorld[7] = static_cast<float>(t[1]);
        outIndexToWorld[11] = static_cast<float>(t[2]);
        return true;
    }
    if (mapType == "ScaleMap" || mapType == "UniformScaleMap") {
        double s[3]{};
        if (!r.ReadBytes(s, sizeof(s))) return false;
        outIndexToWorld[0] = static_cast<float>(s[0]);
        outIndexToWorld[5] = static_cast<float>(s[1]);
        outIndexToWorld[10] = static_cast<float>(s[2]);
        return true;
    }
    if (mapType == "TranslationMap") {
        double t[3]{};
        if (!r.ReadBytes(t, sizeof(t))) return false;
        outIndexToWorld[3] = static_cast<float>(t[0]);
        outIndexToWorld[7] = static_cast<float>(t[1]);
        outIndexToWorld[11] = static_cast<float>(t[2]);
        return true;
    }
    return false;
}

bool ReadVdbDataBlob(ByteReader& r, size_t count, size_t elemBytes, uint32_t compression,
                     std::vector<uint8_t>* outRaw) {
    const size_t expectedBytes = count * elemBytes;
    outRaw->assign(expectedBytes, 0u);
    if (expectedBytes == 0u) return true;

    const BlockCodec codec =
        ((compression & kVdbCompressBlosc) != 0u)
            ? BlockCodec::kBlosc
            : (((compression & kVdbCompressZip) != 0u) ? BlockCodec::kZip : BlockCodec::kNone);
    if (codec == BlockCodec::kNone) {
        return r.ReadBytes(outRaw->data(), expectedBytes);
    }

    int64_t numBytes = 0;
    if (!r.Read(&numBytes)) return false;
    if (numBytes <= 0) {
        const size_t rawLen = (numBytes < 0) ? static_cast<size_t>(-numBytes) : expectedBytes;
        if (rawLen != expectedBytes) return false;
        return r.ReadBytes(outRaw->data(), rawLen);
    }
    const size_t cLen = static_cast<size_t>(numBytes);
    if (!r.Ok(cLen)) return false;
    const uint8_t* src = r.data + r.pos;
    r.pos += cLen;
    return DecompressCodecBlock(codec, src, cLen, outRaw->data(), expectedBytes);
}

bool ReadVdbCompressedValues(ByteReader& r, size_t count, VdbElemType elemType,
                             const uint64_t* valueMask, uint32_t compression, uint32_t fileVersion,
                             const float bgVal[3], std::vector<uint8_t>* outValues) {
    const size_t elemBytes = VdbElemBytes(elemType);
    const size_t totalBytes = count * elemBytes;
    outValues->assign(totalBytes, 0u);

    if (fileVersion < 222u) {
        return ReadVdbDataBlob(r, count, elemBytes, compression, outValues);
    }

    uint8_t metadata = 6u;
    if (!r.Read(&metadata)) return false;
    if (metadata == 6u) {
        return ReadVdbDataBlob(r, count, elemBytes, compression, outValues);
    }

    std::vector<uint8_t> plusBg(elemBytes, 0u);
    std::vector<uint8_t> minusBg(elemBytes, 0u);
    if (bgVal != nullptr) {
        EncodeVdbElement(bgVal, elemType, plusBg.data());
        const float negBg[3] = {-bgVal[0], -bgVal[1], -bgVal[2]};
        EncodeVdbElement(negBg, elemType, minusBg.data());
    }
    std::vector<uint8_t> inactive0(elemBytes, 0u);
    std::vector<uint8_t> inactive1(elemBytes, 0u);
    std::vector<uint64_t> selMask((count + 63u) / 64u, 0ULL);

    if (metadata == 0u) {
        inactive0 = plusBg;
    } else if (metadata == 1u) {
        inactive0 = minusBg;
    } else if (metadata == 2u) {
        if (!r.ReadBytes(inactive0.data(), elemBytes)) return false;
    } else if (metadata == 3u) {
        inactive0 = plusBg;
        inactive1 = minusBg;
        if (!r.ReadBytes(selMask.data(), selMask.size() * sizeof(uint64_t))) return false;
    } else if (metadata == 4u) {
        if (!r.ReadBytes(inactive0.data(), elemBytes)) return false;
        if (!r.ReadBytes(selMask.data(), selMask.size() * sizeof(uint64_t))) return false;
    } else if (metadata == 5u) {
        if (!r.ReadBytes(inactive0.data(), elemBytes)) return false;
        if (!r.ReadBytes(inactive1.data(), elemBytes)) return false;
        if (!r.ReadBytes(selMask.data(), selMask.size() * sizeof(uint64_t))) return false;
    } else {
        return false;
    }

    size_t activeCount = 0u;
    if ((compression & kVdbCompressActiveMask) != 0u && valueMask != nullptr) {
        for (size_t i = 0u; i < count; ++i) {
            if ((valueMask[i >> 6u] & (1ULL << (i & 63u))) != 0ULL) ++activeCount;
        }
    } else {
        activeCount = count;
    }

    std::vector<uint8_t> packedActive;
    if (!ReadVdbDataBlob(r, activeCount, elemBytes, compression, &packedActive)) return false;

    if (activeCount == count) {
        *outValues = std::move(packedActive);
        return true;
    }

    size_t aIdx = 0u;
    for (size_t i = 0u; i < count; ++i) {
        const bool isActive = (valueMask[i >> 6u] & (1ULL << (i & 63u))) != 0ULL;
        uint8_t* dst = outValues->data() + i * elemBytes;
        if (isActive) {
            std::memcpy(dst, packedActive.data() + aIdx * elemBytes, elemBytes);
            ++aIdx;
        } else if (metadata == 3u || metadata == 5u) {
            const bool sel = (selMask[i >> 6u] & (1ULL << (i & 63u))) != 0ULL;
            std::memcpy(dst, sel ? inactive1.data() : inactive0.data(), elemBytes);
        } else if (metadata == 4u) {
            const bool sel = (selMask[i >> 6u] & (1ULL << (i & 63u))) != 0ULL;
            std::memcpy(dst, sel ? inactive0.data() : plusBg.data(), elemBytes);
        } else {
            std::memcpy(dst, inactive0.data(), elemBytes);
        }
    }
    return true;
}

template <uint32_t kLog2Dim, int32_t kChildDim, typename ChildFn>
bool ReadVdbInternalNode(ByteReader& r, const int32_t origin[3], VdbElemType treeElem,
                         uint32_t compression, uint32_t fileVersion, const float bgVal[3],
                         ExtractedGrid* eg, ChildFn&& onChild) {
    constexpr uint32_t kCount = 1u << (3u * kLog2Dim);
    constexpr uint32_t kMaskWords = kCount / 64u;
    constexpr uint32_t kDimMask = (1u << kLog2Dim) - 1u;
    const size_t elemBytes = VdbElemBytes(treeElem);

    std::vector<uint64_t> childMask(kMaskWords, 0ULL);
    std::vector<uint64_t> valueMask(kMaskWords, 0ULL);
    if (!r.ReadBytes(childMask.data(), kMaskWords * sizeof(uint64_t)) ||
        !r.ReadBytes(valueMask.data(), kMaskWords * sizeof(uint64_t))) {
        return false;
    }
    std::vector<uint8_t> vals;
    if (!ReadVdbCompressedValues(r, kCount, treeElem, valueMask.data(), compression, fileVersion,
                                 bgVal, &vals)) {
        return false;
    }

    for (uint32_t i = 0u; i < kCount; ++i) {
        const bool hasChild = (childMask[i >> 6u] & (1ULL << (i & 63u))) != 0ULL;
        const bool hasVal = (valueMask[i >> 6u] & (1ULL << (i & 63u))) != 0ULL;
        const int32_t childOrig[3] = {
            origin[0] + static_cast<int32_t>((i >> (2u * kLog2Dim)) & kDimMask) * kChildDim,
            origin[1] + static_cast<int32_t>((i >> kLog2Dim) & kDimMask) * kChildDim,
            origin[2] + static_cast<int32_t>(i & kDimMask) * kChildDim,
        };
        if (!hasChild && hasVal) {
            SparseTileBlock tb{};
            tb.ox = childOrig[0];
            tb.oy = childOrig[1];
            tb.oz = childOrig[2];
            tb.dim = kChildDim;
            DecodeVdbElement(vals.data() + static_cast<size_t>(i) * elemBytes, treeElem, tb.v);
            eg->tiles.push_back(tb);
            continue;
        }
        if (hasChild && !onChild(childOrig)) return false;
    }
    return true;
}

bool WriteVdbDataBlob(ByteWriter& w, const uint8_t* raw, size_t rawLen, uint32_t compression) {
    if ((compression & kVdbCompressZip) != 0u) {
        std::vector<uint8_t> compressed;
        if (!ZlibCompress(raw, rawLen, &compressed)) return false;
        int64_t cLen = static_cast<int64_t>(compressed.size());
        w.Write(cLen);
        w.WriteBytes(compressed.data(), compressed.size());
        return true;
    }
    w.WriteBytes(raw, rawLen);
    return true;
}

bool WriteVdbInternalMasksAndValues(ByteWriter& w, const uint64_t* childMask, size_t maskWords,
                                    const std::vector<uint64_t>& zeroMask,
                                    const std::vector<uint8_t>& zeroVals, uint32_t compression) {
    const uint8_t metaAll = 6u;
    w.WriteBytes(childMask, maskWords * sizeof(uint64_t));
    w.WriteBytes(zeroMask.data(), maskWords * sizeof(uint64_t));
    w.Write(metaAll);
    return WriteVdbDataBlob(w, zeroVals.data(), zeroVals.size(), compression);
}

template <typename ValueT> void StoreNanoValue(const ValueT& v, float out[3]) {
    out[0] = 0.0f;
    out[1] = 0.0f;
    out[2] = 0.0f;
    if constexpr (std::is_same_v<ValueT, nanovdb::Vec3f>) {
        out[0] = v[0];
        out[1] = v[1];
        out[2] = v[2];
    } else if constexpr (std::is_same_v<ValueT, nanovdb::Vec3d>) {
        out[0] = static_cast<float>(v[0]);
        out[1] = static_cast<float>(v[1]);
        out[2] = static_cast<float>(v[2]);
    } else if constexpr (std::is_same_v<ValueT, nanovdb::Half>) {
        out[0] = HalfToFloat(v.raw);
    } else {
        out[0] = static_cast<float>(v);
    }
}

bool PointerRangeInBounds(const void* ptr, size_t byteLen, const uint8_t* base,
                          const uint8_t* end) {
    if (ptr == nullptr) return byteLen == 0u;
    const auto addr = reinterpret_cast<uintptr_t>(ptr);
    const auto baseAddr = reinterpret_cast<uintptr_t>(base);
    const auto endAddr = reinterpret_cast<uintptr_t>(end);
    return addr >= baseAddr && addr <= endAddr && byteLen <= (endAddr - addr);
}

std::string SafeNanoGridName(const nanovdb::GridData* gridData, const uint8_t* base,
                             const uint8_t* end) {
    if (gridData->mFlags.isMaskOn(nanovdb::GridFlags::HasLongGridName) &&
        gridData->mBlindMetadataCount > 0u && gridData->mBlindMetadataOffset >= 0) {
        const size_t metaBytes =
            static_cast<size_t>(gridData->mBlindMetadataCount) * sizeof(nanovdb::GridBlindMetaData);
        const uint8_t* metaPtr = base + static_cast<size_t>(gridData->mBlindMetadataOffset);
        if (PointerRangeInBounds(metaPtr, metaBytes, base, end)) {
            for (uint32_t i = 0u; i < gridData->mBlindMetadataCount; ++i) {
                const auto* meta = gridData->blindMetaData(i);
                if (meta->mDataClass == nanovdb::GridBlindDataClass::GridName &&
                    meta->mDataType == nanovdb::GridType::Unknown && meta->mValueCount > 0u) {
                    const char* namePtr = meta->template getBlindData<const char>();
                    if (PointerRangeInBounds(namePtr, static_cast<size_t>(meta->mValueCount), base,
                                             end)) {
                        const size_t maxLen = static_cast<size_t>(meta->mValueCount);
                        size_t len = 0u;
                        while (len < maxLen && namePtr[len] != '\0')
                            ++len;
                        return std::string(namePtr, len);
                    }
                }
            }
        }
    }
    size_t len = 0u;
    while (len < nanovdb::GridData::MaxNameSize && gridData->mGridName[len] != '\0')
        ++len;
    return std::string(gridData->mGridName, len);
}

template <typename NodeT>
void ExtractNanoInternalTiles(const NodeT* firstNode, uint32_t nodeCount, uint32_t tileCount,
                              int32_t tileDim, const uint8_t* base, const uint8_t* end,
                              ExtractedGrid* outGrid) {
    if (tileCount == 0u || nodeCount == 0u || firstNode == nullptr) return;
    if (!PointerRangeInBounds(firstNode, static_cast<size_t>(nodeCount) * sizeof(NodeT), base,
                              end)) {
        return;
    }
    for (uint32_t ni = 0u; ni < nodeCount; ++ni) {
        const NodeT& node = firstNode[ni];
        for (auto it = node.cbeginValueOn(); it; ++it) {
            if (node.isChild(it.pos())) continue;
            const nanovdb::Coord c = it.getOrigin();
            SparseTileBlock tb{};
            tb.ox = c[0];
            tb.oy = c[1];
            tb.oz = c[2];
            tb.dim = tileDim;
            StoreNanoValue(*it, tb.v);
            outGrid->tiles.push_back(tb);
        }
    }
}

template <typename BuildT>
bool ExtractTypedNanoGrid(const nanovdb::GridData* gridData, size_t gridSize,
                          ExtractedGrid* outGrid) {
    const auto* base = reinterpret_cast<const uint8_t*>(gridData);
    const uint8_t* end = base + gridSize;
    const auto* grid = reinterpret_cast<const nanovdb::NanoGrid<BuildT>*>(gridData);
    constexpr bool kIsVec3 =
        std::is_same_v<BuildT, nanovdb::Vec3f> || std::is_same_v<BuildT, nanovdb::Vec3d>;

    outGrid->name = SafeNanoGridName(gridData, base, end);
    outGrid->isVec3 = kIsVec3;
    outGrid->kind = ClassifyChannelName(outGrid->name, kIsVec3);

    const nanovdb::Map& map = grid->map();
    bool hasDoubleMat = false;
    for (double d : map.mMatD) {
        if (std::fabs(d) > 1e-12) hasDoubleMat = true;
    }
    for (int r = 0; r < 3; ++r) {
        outGrid->indexToWorld[r * 4 + 0] =
            hasDoubleMat ? static_cast<float>(map.mMatD[r * 3 + 0]) : map.mMatF[r * 3 + 0];
        outGrid->indexToWorld[r * 4 + 1] =
            hasDoubleMat ? static_cast<float>(map.mMatD[r * 3 + 1]) : map.mMatF[r * 3 + 1];
        outGrid->indexToWorld[r * 4 + 2] =
            hasDoubleMat ? static_cast<float>(map.mMatD[r * 3 + 2]) : map.mMatF[r * 3 + 2];
        outGrid->indexToWorld[r * 4 + 3] =
            hasDoubleMat ? static_cast<float>(map.mVecD[r]) : map.mVecF[r];
    }

    const auto& tree = grid->tree();
    using LeafT = typename nanovdb::NanoGrid<BuildT>::LeafNodeType;
    const uint32_t leafCount = tree.nodeCount(0);
    const LeafT* firstLeaf = tree.getFirstLeaf();
    if (leafCount > 0u) {
        if (firstLeaf == nullptr ||
            !PointerRangeInBounds(firstLeaf, static_cast<size_t>(leafCount) * sizeof(LeafT), base,
                                  end)) {
            return false;
        }
        outGrid->leaves.reserve(leafCount);
        for (uint32_t li = 0u; li < leafCount; ++li) {
            const LeafT& leaf = firstLeaf[li];
            const nanovdb::Coord orig = leaf.origin();
            SparseLeafBlock lb{};
            lb.ox = orig[0];
            lb.oy = orig[1];
            lb.oz = orig[2];
            lb.isVec3 = kIsVec3;
            std::memcpy(lb.mask, leaf.valueMask().words(), sizeof(lb.mask));
            lb.values.resize(kIsVec3 ? 1536u : 512u, 0.0f);
            for (uint32_t k = 0u; k < 512u; ++k) {
                float tmp[3]{};
                StoreNanoValue(leaf.getValue(k), tmp);
                if constexpr (kIsVec3) {
                    std::memcpy(&lb.values[static_cast<size_t>(k) * 3u], tmp, 3u * sizeof(float));
                } else {
                    lb.values[k] = tmp[0];
                }
            }
            outGrid->leaves.push_back(std::move(lb));
        }
    }

    ExtractNanoInternalTiles(tree.getFirstLower(), tree.nodeCount(1), tree.activeTileCount(1), 8,
                             base, end, outGrid);
    ExtractNanoInternalTiles(tree.getFirstUpper(), tree.nodeCount(2), tree.activeTileCount(2), 128,
                             base, end, outGrid);
    return true;
}

bool ParseSingleNanoVdbGrid(const uint8_t* rawBuf, size_t bufSize, ExtractedGrid* outGrid) {
    constexpr size_t kMinGridBytes = sizeof(nanovdb::GridData) + sizeof(nanovdb::TreeData);
    if (rawBuf == nullptr || bufSize < kMinGridBytes || outGrid == nullptr) return false;

    AlignedBytes alignedCopy;
    const uint8_t* buf = rawBuf;
    if ((reinterpret_cast<uintptr_t>(rawBuf) % NANOVDB_DATA_ALIGNMENT) != 0u) {
        alignedCopy = AlignedBytes(bufSize);
        std::memcpy(alignedCopy.Data(), rawBuf, bufSize);
        buf = alignedCopy.Data();
    }

    const auto* gridData = reinterpret_cast<const nanovdb::GridData*>(buf);
    if ((gridData->mMagic != NANOVDB_MAGIC_NUMB && gridData->mMagic != NANOVDB_MAGIC_GRID) ||
        !gridData->mVersion.isCompatible() || gridData->mGridSize < kMinGridBytes ||
        gridData->mGridSize > bufSize) {
        return false;
    }

    const size_t gridSize = static_cast<size_t>(gridData->mGridSize);
    switch (gridData->mGridType) {
    case nanovdb::GridType::Float:
        return ExtractTypedNanoGrid<float>(gridData, gridSize, outGrid);
    case nanovdb::GridType::Double:
        return ExtractTypedNanoGrid<double>(gridData, gridSize, outGrid);
    case nanovdb::GridType::Vec3f:
        return ExtractTypedNanoGrid<nanovdb::Vec3f>(gridData, gridSize, outGrid);
    case nanovdb::GridType::Vec3d:
        return ExtractTypedNanoGrid<nanovdb::Vec3d>(gridData, gridSize, outGrid);
    case nanovdb::GridType::Half:
        return ExtractTypedNanoGrid<nanovdb::Half>(gridData, gridSize, outGrid);
    case nanovdb::GridType::Fp16:
        return ExtractTypedNanoGrid<nanovdb::Fp16>(gridData, gridSize, outGrid);
    case nanovdb::GridType::Fp8:
        return ExtractTypedNanoGrid<nanovdb::Fp8>(gridData, gridSize, outGrid);
    case nanovdb::GridType::Fp4:
        return ExtractTypedNanoGrid<nanovdb::Fp4>(gridData, gridSize, outGrid);
    default:
        return false;
    }
}

bool IsRawNanoGridAt(const std::vector<uint8_t>& bytes, size_t cursor, uint64_t* outGridSize) {
    constexpr size_t kMinGridBytes = sizeof(nanovdb::GridData) + sizeof(nanovdb::TreeData);
    if (cursor > bytes.size() || (bytes.size() - cursor) < kMinGridBytes) return false;
    nanovdb::GridData hdr{};
    std::memcpy(&hdr, bytes.data() + cursor, sizeof(hdr));
    if (hdr.mMagic != NANOVDB_MAGIC_NUMB && hdr.mMagic != NANOVDB_MAGIC_GRID) return false;
    if (!hdr.mVersion.isCompatible()) return false;
    if (hdr.mGridSize < kMinGridBytes || hdr.mGridSize > (bytes.size() - cursor)) return false;
    if (hdr.mGridCount == 0u || hdr.mGridIndex >= hdr.mGridCount) return false;
    if (hdr.mGridClass >= nanovdb::GridClass::End || hdr.mGridType >= nanovdb::GridType::End) {
        return false;
    }
    if (outGridSize != nullptr) *outGridSize = hdr.mGridSize;
    return true;
}

BlockCodec NanoCodecToBlockCodec(nanovdb::io::Codec codec) {
    if (codec == nanovdb::io::Codec::ZIP) return BlockCodec::kZip;
    if (codec == nanovdb::io::Codec::BLOSC) return BlockCodec::kBlosc;
    return BlockCodec::kNone;
}

template <typename NodeT, typename BuiltNodeT, typename ChildMapT, typename ChildNodeT>
void WriteNanoInternalNodes(NodeT* nodes, const std::vector<const BuiltNodeT*>& builtNodes,
                            const ChildMapT& childIdxMap, const ChildNodeT* childBase,
                            int32_t spanMinusOne) {
    for (size_t i = 0u; i < builtNodes.size(); ++i) {
        const BuiltNodeT* src = builtNodes[i];
        NodeT* dst = nodes + i;
        dst->mBBox = nanovdb::CoordBBox(
            nanovdb::Coord(src->ox, src->oy, src->oz),
            nanovdb::Coord(src->ox + spanMinusOne, src->oy + spanMinusOne, src->oz + spanMinusOne));
        std::memcpy(dst->mChildMask.words(), src->childMask, sizeof(src->childMask));
        for (const auto& [childSlot, childBuilt] : src->Children()) {
            const size_t ci = childIdxMap.at(&childBuilt);
            dst->setChild(childSlot, childBase + ci);
        }
    }
}

template <typename ValueT>
AlignedBytes BuildSingleNanoVdbBufferTyped(const HostVolumeGrid& grid, const WriteChannelSpec& ch,
                                           uint32_t gridIndex, uint32_t gridCount,
                                           const float idxToWorld[12],
                                           nanovdb::io::FileMetaData* outMeta) {
    using GridT = nanovdb::NanoGrid<ValueT>;
    using RootT = typename GridT::RootNodeType;
    using UpperT = typename GridT::UpperNodeType;
    using LowerT = typename GridT::LowerNodeType;
    using LeafT = typename GridT::LeafNodeType;

    auto uppers = BuildSparse543Hierarchy(grid, ch);

    std::vector<const BuiltVdbUpper*> upperList;
    std::vector<const BuiltVdbLower*> lowerList;
    std::vector<const BuiltVdbLeaf*> leafList;
    std::unordered_map<const BuiltVdbLower*, size_t> lowerIdxMap;
    std::unordered_map<const BuiltVdbLeaf*, size_t> leafIdxMap;
    uint64_t activeVoxels = 0ULL;

    for (const auto& [uk, up] : uppers) {
        (void)uk;
        upperList.push_back(&up);
        for (const auto& [lk, lo] : up.lowers) {
            (void)lk;
            lowerIdxMap[&lo] = lowerList.size();
            lowerList.push_back(&lo);
            for (const auto& [fk, lf] : lo.leaves) {
                (void)fk;
                leafIdxMap[&lf] = leafList.size();
                leafList.push_back(&lf);
                for (uint64_t m : lf.mask) {
                    while (m != 0ULL) {
                        m &= (m - 1ULL);
                        ++activeVoxels;
                    }
                }
            }
        }
    }

    const size_t rootSize = RootT::memUsage(static_cast<uint32_t>(upperList.size()));
    const size_t upperBytes = upperList.size() * sizeof(UpperT);
    const size_t lowerBytes = lowerList.size() * sizeof(LowerT);
    const size_t leafBytes = leafList.size() * sizeof(LeafT);

    const uint64_t offRoot = sizeof(nanovdb::TreeData);
    const uint64_t offUpper = offRoot + rootSize;
    const uint64_t offLower = offUpper + upperBytes;
    const uint64_t offLeaf = offLower + lowerBytes;
    const uint64_t totalSize = sizeof(nanovdb::GridData) + offLeaf + leafBytes;

    AlignedBytes buf(static_cast<size_t>(totalSize));
    auto* gridData = reinterpret_cast<nanovdb::GridData*>(buf.Data());
    auto* treeData = reinterpret_cast<nanovdb::TreeData*>(buf.Data() + sizeof(nanovdb::GridData));
    auto* root = reinterpret_cast<RootT*>(reinterpret_cast<uint8_t*>(treeData) + offRoot);
    auto* upperBase = reinterpret_cast<UpperT*>(reinterpret_cast<uint8_t*>(treeData) + offUpper);
    auto* lowerBase = reinterpret_cast<LowerT*>(reinterpret_cast<uint8_t*>(treeData) + offLower);
    auto* leafBase = reinterpret_cast<LeafT*>(reinterpret_cast<uint8_t*>(treeData) + offLeaf);

    float invIdxToWorld[12]{};
    InvertAffine3x4(idxToWorld, invIdxToWorld);
    nanovdb::Map map{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            map.mMatF[r * 3 + c] = idxToWorld[r * 4 + c];
            map.mInvMatF[r * 3 + c] = invIdxToWorld[r * 4 + c];
            map.mMatD[r * 3 + c] = static_cast<double>(idxToWorld[r * 4 + c]);
            map.mInvMatD[r * 3 + c] = static_cast<double>(invIdxToWorld[r * 4 + c]);
        }
        map.mVecF[r] = idxToWorld[r * 4 + 3];
        map.mVecD[r] = static_cast<double>(idxToWorld[r * 4 + 3]);
    }
    map.mTaperF = 0.0f;
    map.mTaperD = 0.0;

    const nanovdb::GridType gridType = std::is_same_v<ValueT, nanovdb::Vec3f>
                                           ? nanovdb::GridType::Vec3f
                                           : nanovdb::GridType::Float;
    gridData->init({nanovdb::GridFlags::IsBreadthFirst}, totalSize, map, gridType,
                   nanovdb::GridClass::FogVolume);
    gridData->mGridIndex = gridIndex;
    gridData->mGridCount = gridCount;
    gridData->setGridName(ch.name.c_str());

    Point3f wMin = TransformPoint3x4(idxToWorld, Point3f(-0.5f, -0.5f, -0.5f));
    Point3f wMax = TransformPoint3x4(idxToWorld, Point3f(static_cast<float>(grid.nx) - 0.5f,
                                                         static_cast<float>(grid.ny) - 0.5f,
                                                         static_cast<float>(grid.nz) - 0.5f));
    gridData->mWorldBBox =
        nanovdb::Vec3dBBox(nanovdb::Vec3d(std::min(wMin.x, wMax.x), std::min(wMin.y, wMax.y),
                                          std::min(wMin.z, wMax.z)),
                           nanovdb::Vec3d(std::max(wMin.x, wMax.x), std::max(wMin.y, wMax.y),
                                          std::max(wMin.z, wMax.z)));

    treeData->setRoot(root);
    treeData->setFirstNode(upperList.empty() ? nullptr : upperBase);
    treeData->setFirstNode(lowerList.empty() ? nullptr : lowerBase);
    treeData->setFirstNode(leafList.empty() ? nullptr : leafBase);
    treeData->mNodeCount[0] = static_cast<uint32_t>(leafList.size());
    treeData->mNodeCount[1] = static_cast<uint32_t>(lowerList.size());
    treeData->mNodeCount[2] = static_cast<uint32_t>(upperList.size());
    treeData->mVoxelCount = activeVoxels;

    const nanovdb::CoordBBox indexBBox(nanovdb::Coord(0, 0, 0),
                                       nanovdb::Coord(static_cast<int32_t>(grid.nx) - 1,
                                                      static_cast<int32_t>(grid.ny) - 1,
                                                      static_cast<int32_t>(grid.nz) - 1));
    root->mBBox = indexBBox;
    root->mTableSize = static_cast<uint32_t>(upperList.size());
    for (uint32_t ui = 0u; ui < static_cast<uint32_t>(upperList.size()); ++ui) {
        const BuiltVdbUpper* up = upperList[ui];
        root->tile(ui)->setChild(nanovdb::Coord(up->ox, up->oy, up->oz), upperBase + ui, root);
    }

    WriteNanoInternalNodes(upperBase, upperList, lowerIdxMap, lowerBase, 4095);
    WriteNanoInternalNodes(lowerBase, lowerList, leafIdxMap, leafBase, 127);

    for (size_t fi = 0u; fi < leafList.size(); ++fi) {
        const BuiltVdbLeaf* lf = leafList[fi];
        LeafT* dst = leafBase + fi;
        dst->mBBoxMin = nanovdb::Coord(lf->ox, lf->oy, lf->oz);
        dst->mBBoxDif[0] = 7u;
        dst->mBBoxDif[1] = 7u;
        dst->mBBoxDif[2] = 7u;
        dst->mFlags = uint8_t{2u};
        std::memcpy(dst->mValueMask.words(), lf->mask, sizeof(lf->mask));
        if constexpr (std::is_same_v<ValueT, nanovdb::Vec3f>) {
            for (uint32_t k = 0u; k < 512u; ++k) {
                dst->mValues[k] = nanovdb::Vec3f(lf->vals[static_cast<size_t>(k) * 3u + 0u],
                                                 lf->vals[static_cast<size_t>(k) * 3u + 1u],
                                                 lf->vals[static_cast<size_t>(k) * 3u + 2u]);
            }
        } else {
            std::memcpy(dst->mValues, lf->vals.data(), 512u * sizeof(float));
        }
    }

    if (outMeta != nullptr) {
        *outMeta = nanovdb::io::FileMetaData{};
        outMeta->gridSize = totalSize;
        outMeta->fileSize = totalSize;
        outMeta->nameKey = 0ULL;
        outMeta->voxelCount = activeVoxels;
        outMeta->gridType = gridData->mGridType;
        outMeta->gridClass = gridData->mGridClass;
        outMeta->worldBBox = gridData->mWorldBBox;
        outMeta->indexBBox = indexBBox;
        outMeta->voxelSize = gridData->mVoxelSize;
        outMeta->nameSize = static_cast<uint32_t>(ch.name.size());
        outMeta->nodeCount[0] = treeData->mNodeCount[0];
        outMeta->nodeCount[1] = treeData->mNodeCount[1];
        outMeta->nodeCount[2] = treeData->mNodeCount[2];
        outMeta->nodeCount[3] = 1u;
        outMeta->codec = nanovdb::io::Codec::NONE;
        outMeta->blindDataCount = 0u;
        outMeta->version = gridData->mVersion;
    }
    return buf;
}

} // namespace

bool LoadVdbFile(const std::string& path, HostVolumeGrid* outGrid) {
    if (outGrid == nullptr) return false;
    std::vector<uint8_t> bytes;
    if (!ReadBinaryFile(path, &bytes) || bytes.size() < 64u) return false;

    ByteReader r{bytes.data(), bytes.size(), 0u};
    uint64_t magic = 0ULL;
    uint32_t fileVersion = 0u;
    uint32_t libMajor = 0u;
    uint32_t libMinor = 0u;
    uint8_t hasGridOffsets = 0u;
    char uuid[36]{};
    if (!r.Read(&magic) || magic != kVdbMagic) return false;
    if (!r.Read(&fileVersion) || fileVersion < 220u) return false;
    if (!r.Read(&libMajor) || !r.Read(&libMinor) || !r.Read(&hasGridOffsets)) return false;
    if (!r.ReadBytes(uuid, 36u)) return false;

    VdbMetaMap fileMeta;
    if (!ReadVdbMetaMap(r, &fileMeta)) return false;

    uint32_t gridCount = 0u;
    if (!r.Read(&gridCount) || gridCount == 0u || gridCount > 256u) return false;

    std::vector<ExtractedGrid> extracted;
    for (uint32_t gi = 0u; gi < gridCount; ++gi) {
        std::string uniqueName;
        std::string gridType;
        std::string instParent;
        int64_t gridPos = 0;
        int64_t blockPos = 0;
        int64_t endPos = 0;
        if (!r.ReadString(&uniqueName) || !r.ReadString(&gridType) || !r.ReadString(&instParent)) {
            return false;
        }
        if (!r.Read(&gridPos) || !r.Read(&blockPos) || !r.Read(&endPos)) return false;

        if (hasGridOffsets != 0u && gridPos > 0) {
            if (!r.Seek(static_cast<size_t>(gridPos))) return false;
        }

        uint32_t compression = 0u;
        if (fileVersion >= 222u) {
            if (!r.Read(&compression)) return false;
        }
        VdbMetaMap gridMeta;
        if (!ReadVdbMetaMap(r, &gridMeta)) return false;

        bool saveAsHalf = (gridType.find("HalfFloat") != std::string::npos);
        auto halfIt = gridMeta.entries.find("is_saved_as_half_float");
        if (halfIt != gridMeta.entries.end() && !halfIt->second.second.empty() &&
            halfIt->second.second[0] != 0u) {
            saveAsHalf = true;
        }

        float indexToWorld[12]{};
        if (!ReadVdbTransform(r, indexToWorld)) {
            if (hasGridOffsets != 0u && endPos > 0 && r.Seek(static_cast<size_t>(endPos))) continue;
            return false;
        }

        VdbElemType treeElem = VdbElemType::kFloat;
        VdbElemType leafElem = VdbElemType::kFloat;
        bool isVec3 = false;
        bool supported = true;
        if (gridType.find("Tree_float_5_4_3") != std::string::npos) {
            treeElem = VdbElemType::kFloat;
            leafElem = saveAsHalf ? VdbElemType::kHalf : VdbElemType::kFloat;
        } else if (gridType.find("Tree_half_5_4_3") != std::string::npos) {
            treeElem = VdbElemType::kHalf;
            leafElem = VdbElemType::kHalf;
        } else if (gridType.find("Tree_double_5_4_3") != std::string::npos) {
            treeElem = VdbElemType::kDouble;
            leafElem = VdbElemType::kDouble;
        } else if (gridType.find("Tree_vec3s_5_4_3") != std::string::npos) {
            treeElem = VdbElemType::kVec3f;
            leafElem = saveAsHalf ? VdbElemType::kVec3Half : VdbElemType::kVec3f;
            isVec3 = true;
        } else if (gridType.find("Tree_vec3d_5_4_3") != std::string::npos) {
            treeElem = VdbElemType::kVec3d;
            leafElem = VdbElemType::kVec3d;
            isVec3 = true;
        } else {
            supported = false;
        }

        if (!supported) {
            if (hasGridOffsets != 0u && endPos > 0 && r.Seek(static_cast<size_t>(endPos))) continue;
            return false;
        }

        uint32_t bufferCount = 0u;
        if (!r.Read(&bufferCount)) return false;

        const size_t treeElemBytes = VdbElemBytes(treeElem);
        std::vector<uint8_t> bgBytes(treeElemBytes, 0u);
        uint32_t numRootTiles = 0u;
        uint32_t numRootChildren = 0u;
        if (!r.ReadBytes(bgBytes.data(), treeElemBytes) || !r.Read(&numRootTiles) ||
            !r.Read(&numRootChildren)) {
            return false;
        }
        float bgVal[3]{};
        DecodeVdbElement(bgBytes.data(), treeElem, bgVal);

        ExtractedGrid eg;
        eg.name = uniqueName;
        eg.isVec3 = isVec3;
        eg.kind = ClassifyChannelName(uniqueName, isVec3);
        std::memcpy(eg.indexToWorld, indexToWorld, sizeof(float) * 12u);

        for (uint32_t ti = 0u; ti < numRootTiles; ++ti) {
            int32_t origin[3]{};
            std::vector<uint8_t> valBytes(treeElemBytes, 0u);
            uint8_t active = 0u;
            if (!r.ReadBytes(origin, 12u) || !r.ReadBytes(valBytes.data(), treeElemBytes) ||
                !r.Read(&active)) {
                return false;
            }
        }

        std::vector<std::array<int32_t, 3>> leafOrigins;
        for (uint32_t ci = 0u; ci < numRootChildren; ++ci) {
            int32_t upperOrigin[3]{};
            if (!r.ReadBytes(upperOrigin, 12u)) return false;
            const bool ok = ReadVdbInternalNode<5u, 128>(
                r, upperOrigin, treeElem, compression, fileVersion, bgVal, &eg,
                [&](const int32_t lowerOrigin[3]) {
                    return ReadVdbInternalNode<4u, 8>(
                        r, lowerOrigin, treeElem, compression, fileVersion, bgVal, &eg,
                        [&](const int32_t leafOrig[3]) {
                            uint64_t topoMask[8]{};
                            if (!r.ReadBytes(topoMask, 64u)) {
                                return false;
                            }
                            leafOrigins.push_back({leafOrig[0], leafOrig[1], leafOrig[2]});
                            return true;
                        });
                });
            if (!ok) return false;
        }

        if (hasGridOffsets != 0u && blockPos > 0) {
            if (!r.Seek(static_cast<size_t>(blockPos))) return false;
        }

        const size_t leafElemBytes = VdbElemBytes(leafElem);
        eg.leaves.reserve(leafOrigins.size());
        for (const auto& orig : leafOrigins) {
            SparseLeafBlock lb{};
            lb.ox = orig[0];
            lb.oy = orig[1];
            lb.oz = orig[2];
            lb.isVec3 = isVec3;
            if (!r.ReadBytes(lb.mask, 64u)) return false;
            std::vector<uint8_t> rawLeaf;
            if (!ReadVdbCompressedValues(r, 512u, leafElem, lb.mask, compression, fileVersion,
                                         bgVal, &rawLeaf)) {
                return false;
            }
            lb.values.resize(isVec3 ? 1536u : 512u, 0.0f);
            for (size_t k = 0u; k < 512u; ++k) {
                float tmp[3]{};
                DecodeVdbElement(rawLeaf.data() + k * leafElemBytes, leafElem, tmp);
                if (isVec3) {
                    std::memcpy(&lb.values[k * 3u], tmp, 3u * sizeof(float));
                } else {
                    lb.values[k] = tmp[0];
                }
            }
            eg.leaves.push_back(std::move(lb));
        }

        extracted.push_back(std::move(eg));
        if (hasGridOffsets != 0u && endPos > 0) {
            if (!r.Seek(static_cast<size_t>(endPos))) return false;
        }
    }

    return PackExtractedGridsToHostVolume(extracted, outGrid);
}

bool SaveVdbFile(const std::string& path, const HostVolumeGrid& grid, bool compressZlib) {
    std::vector<WriteChannelSpec> chans;
    float idxToWorld[12]{};
    if (!ValidateAndCollectWriteChannels(grid, &chans, idxToWorld)) return false;

    ByteWriter w;
    w.Write(kVdbMagic);
    const uint32_t fileVersion = 224u;
    const uint32_t libMajor = 11u;
    const uint32_t libMinor = 0u;
    const uint8_t hasOffsets = 1u;
    w.Write(fileVersion);
    w.Write(libMajor);
    w.Write(libMinor);
    w.Write(hasOffsets);
    static constexpr char kUuid[36] = {'0', '0', '0', '0', '0', '0', '0', '0', '-', '0', '0', '0',
                                       '-', '4', '0', '0', '0', '-', '8', '0', '0', '0', '-', '6',
                                       'd', '6', 'f', '6', 'd', '6', 'f', '6', 'e', '6', '7', '6'};
    w.WriteBytes(kUuid, 36u);

    const uint32_t fileMetaCount = 0u;
    w.Write(fileMetaCount);
    const uint32_t gridCount = static_cast<uint32_t>(chans.size());
    w.Write(gridCount);

    const uint32_t compression = compressZlib ? kVdbCompressZip : 0u;

    for (const WriteChannelSpec& ch : chans) {
        auto uppers = BuildSparse543Hierarchy(grid, ch);

        w.WriteString(ch.name);
        w.WriteString(ch.isVec3 ? "Tree_vec3s_5_4_3" : "Tree_float_5_4_3");
        w.WriteString("");

        const size_t posOffsets = w.buf.size();
        const int64_t zeroOff = 0;
        w.Write(zeroOff);
        w.Write(zeroOff);
        w.Write(zeroOff);

        const int64_t gridPos = static_cast<int64_t>(w.buf.size());
        w.Write(compression);

        const uint32_t gridMetaCount = 2u;
        w.Write(gridMetaCount);
        WriteVdbMetaEntry(w, "name", "string", ch.name.data(),
                          static_cast<uint32_t>(ch.name.size()));
        const std::string gridClass = "fog volume";
        WriteVdbMetaEntry(w, "class", "string", gridClass.data(),
                          static_cast<uint32_t>(gridClass.size()));

        if (IsAxisAlignedPositiveScale(idxToWorld)) {
            w.WriteString("ScaleTranslateMap");
            double s[3] = {idxToWorld[0], idxToWorld[5], idxToWorld[10]};
            double t[3] = {idxToWorld[3], idxToWorld[7], idxToWorld[11]};
            w.WriteBytes(s, sizeof(s));
            w.WriteBytes(t, sizeof(t));
        } else {
            w.WriteString("AffineMap");
            double m[16]{};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 4; ++c) {
                    m[c * 4 + r] = static_cast<double>(idxToWorld[r * 4 + c]);
                }
            }
            m[15] = 1.0;
            w.WriteBytes(m, sizeof(m));
        }

        const uint32_t bufferCount = 1u;
        w.Write(bufferCount);
        const size_t elemBytes = ch.isVec3 ? 12u : 4u;
        std::vector<uint8_t> zeroElem(elemBytes, 0u);
        w.WriteBytes(zeroElem.data(), elemBytes);
        const uint32_t numTiles = 0u;
        const uint32_t numChildren = static_cast<uint32_t>(uppers.size());
        w.Write(numTiles);
        w.Write(numChildren);

        std::vector<const BuiltVdbLeaf*> orderedLeaves;
        const std::vector<uint64_t> zeroMask512(512u, 0ULL);
        const std::vector<uint64_t> zeroMask64(64u, 0ULL);
        const std::vector<uint8_t> zeroUpperVals(32768u * elemBytes, 0u);
        const std::vector<uint8_t> zeroLowerVals(4096u * elemBytes, 0u);
        const uint8_t metaAll = 6u;

        for (const auto& [uKey, upper] : uppers) {
            (void)uKey;
            const int32_t uOrig[3] = {upper.ox, upper.oy, upper.oz};
            w.WriteBytes(uOrig, 12u);
            if (!WriteVdbInternalMasksAndValues(w, upper.childMask, 512u, zeroMask512,
                                                zeroUpperVals, compression)) {
                return false;
            }
            for (const auto& [lIdx, lower] : upper.lowers) {
                (void)lIdx;
                if (!WriteVdbInternalMasksAndValues(w, lower.childMask, 64u, zeroMask64,
                                                    zeroLowerVals, compression)) {
                    return false;
                }
                for (const auto& [leafIdx, leaf] : lower.leaves) {
                    (void)leafIdx;
                    w.WriteBytes(leaf.mask, 64u);
                    orderedLeaves.push_back(&leaf);
                }
            }
        }

        const int64_t blockPos = static_cast<int64_t>(w.buf.size());
        for (const BuiltVdbLeaf* leaf : orderedLeaves) {
            w.WriteBytes(leaf->mask, 64u);
            w.Write(metaAll);
            const auto* rawPtr = reinterpret_cast<const uint8_t*>(leaf->vals.data());
            const size_t rawLen = leaf->vals.size() * sizeof(float);
            if (!WriteVdbDataBlob(w, rawPtr, rawLen, compression)) return false;
        }
        const int64_t endPos = static_cast<int64_t>(w.buf.size());

        w.PatchAt(posOffsets + 0u, &gridPos, 8u);
        w.PatchAt(posOffsets + 8u, &blockPos, 8u);
        w.PatchAt(posOffsets + 16u, &endPos, 8u);
    }

    return WriteBinaryFile(path, w.buf);
}

bool LoadNanoVdbFile(const std::string& path, HostVolumeGrid* outGrid) {
    if (outGrid == nullptr) return false;
    std::vector<uint8_t> bytes;
    if (!ReadBinaryFile(path, &bytes) || bytes.size() < 44u) return false;

    std::vector<ExtractedGrid> extracted;

    uint64_t firstGridSize = 0ULL;
    if (IsRawNanoGridAt(bytes, 0u, &firstGridSize)) {
        size_t cursor = 0u;
        uint64_t curSize = 0ULL;
        while (IsRawNanoGridAt(bytes, cursor, &curSize)) {
            ExtractedGrid eg;
            if (ParseSingleNanoVdbGrid(bytes.data() + cursor, static_cast<size_t>(curSize), &eg)) {
                extracted.push_back(std::move(eg));
            }
            cursor += static_cast<size_t>(curSize);
        }
        if (!extracted.empty() && PackExtractedGridsToHostVolume(extracted, outGrid)) {
            return true;
        }
    }

    ByteReader r{bytes.data(), bytes.size(), 0u};
    nanovdb::io::FileHeader firstHead{};
    if (r.Read(&firstHead) && (firstHead.isValid() || firstHead.magic == NANOVDB_MAGIC_GRID) &&
        firstHead.version.isCompatible() && firstHead.gridCount > 0u &&
        firstHead.codec < nanovdb::io::Codec::End) {
        r.Seek(0u);
        while (r.Ok(sizeof(nanovdb::io::FileHeader))) {
            nanovdb::io::FileHeader head{};
            if (!r.Read(&head) || (!head.isValid() && head.magic != NANOVDB_MAGIC_GRID) ||
                !head.version.isCompatible() || head.gridCount == 0u ||
                head.codec >= nanovdb::io::Codec::End) {
                return false;
            }
            struct SegmentGridMeta {
                nanovdb::io::FileMetaData meta{};
                std::string name;
                BlockCodec codec = BlockCodec::kNone;
            };
            std::vector<SegmentGridMeta> metas(head.gridCount);
            for (uint16_t i = 0u; i < head.gridCount; ++i) {
                if (!r.Read(&metas[i].meta)) return false;
                if (metas[i].meta.nameSize > 4096u || !r.Ok(metas[i].meta.nameSize)) return false;
                metas[i].name.assign(reinterpret_cast<const char*>(r.data + r.pos),
                                     metas[i].meta.nameSize);
                while (!metas[i].name.empty() && metas[i].name.back() == '\0') {
                    metas[i].name.pop_back();
                }
                r.pos += metas[i].meta.nameSize;
                const nanovdb::io::Codec resolvedCodec =
                    (metas[i].meta.codec != nanovdb::io::Codec::NONE) ? metas[i].meta.codec
                                                                      : head.codec;
                if (resolvedCodec >= nanovdb::io::Codec::End) return false;
                metas[i].codec = NanoCodecToBlockCodec(resolvedCodec);
            }

            for (const SegmentGridMeta& item : metas) {
                const size_t fSize = static_cast<size_t>(item.meta.fileSize);
                const size_t gSize = static_cast<size_t>(item.meta.gridSize);
                if (!r.Ok(fSize)) return false;
                const uint8_t* src = r.data + r.pos;
                r.pos += fSize;

                AlignedBytes unpacked(gSize);
                if (!DecompressCodecBlock(item.codec, src, fSize, unpacked.Data(), gSize)) {
                    return false;
                }
                ExtractedGrid eg;
                if (ParseSingleNanoVdbGrid(unpacked.Data(), unpacked.Size(), &eg)) {
                    if (eg.name.empty() && !item.name.empty()) {
                        eg.name = item.name;
                        eg.kind = ClassifyChannelName(eg.name, eg.isVec3);
                    }
                    extracted.push_back(std::move(eg));
                }
            }
        }
        return PackExtractedGridsToHostVolume(extracted, outGrid);
    }

    uint64_t magic = 0ULL;
    std::memcpy(&magic, bytes.data(), 8u);
    if ((magic == NANOVDB_MAGIC_NUMB || magic == 0x4E616E6F56444230ULL) && bytes.size() >= 44u) {
        uint32_t dims[3]{};
        float bbox[6]{};
        std::memcpy(dims, bytes.data() + 8u, 12u);
        std::memcpy(bbox, bytes.data() + 20u, 24u);
        if (dims[0] > 0u && dims[0] <= 2048u && dims[1] > 0u && dims[1] <= 2048u && dims[2] > 0u &&
            dims[2] <= 2048u) {
            const size_t totalVoxels = static_cast<size_t>(dims[0]) * dims[1] * dims[2];
            if (44u + totalVoxels * sizeof(float) <= bytes.size()) {
                *outGrid = HostVolumeGrid{};
                outGrid->nx = dims[0];
                outGrid->ny = dims[1];
                outGrid->nz = dims[2];
                outGrid->bMin = Point3f(bbox[0], bbox[1], bbox[2]);
                outGrid->bMax = Point3f(bbox[3], bbox[4], bbox[5]);
                outGrid->density.resize(totalVoxels);
                std::memcpy(outGrid->density.data(), bytes.data() + 44u,
                            totalVoxels * sizeof(float));
                return true;
            }
        }
    }

    return false;
}

bool SaveNanoVdbFile(const std::string& path, const HostVolumeGrid& grid, bool compressZip) {
    std::vector<WriteChannelSpec> chans;
    float idxToWorld[12]{};
    if (!ValidateAndCollectWriteChannels(grid, &chans, idxToWorld)) return false;

    const uint32_t gridCount = static_cast<uint32_t>(chans.size());
    std::vector<AlignedBytes> rawBuffers;
    std::vector<nanovdb::io::FileMetaData> metas(gridCount);
    rawBuffers.reserve(gridCount);

    for (uint32_t i = 0u; i < gridCount; ++i) {
        if (chans[i].isVec3) {
            rawBuffers.push_back(BuildSingleNanoVdbBufferTyped<nanovdb::Vec3f>(
                grid, chans[i], i, gridCount, idxToWorld, &metas[i]));
        } else {
            rawBuffers.push_back(BuildSingleNanoVdbBufferTyped<float>(grid, chans[i], i, gridCount,
                                                                      idxToWorld, &metas[i]));
        }
    }

    ByteWriter w;
    if (!compressZip) {
        for (const AlignedBytes& b : rawBuffers) {
            w.WriteBytes(b.Data(), b.Size());
        }
    } else {
        const nanovdb::io::FileHeader head{NANOVDB_MAGIC_FILE, nanovdb::Version(),
                                           static_cast<uint16_t>(gridCount),
                                           nanovdb::io::Codec::ZIP};
        w.Write(head);

        std::vector<std::vector<uint8_t>> compBuffers(gridCount);
        for (uint32_t i = 0u; i < gridCount; ++i) {
            if (!ZlibCompress(rawBuffers[i].Data(), rawBuffers[i].Size(), &compBuffers[i])) {
                return false;
            }
            metas[i].fileSize = compBuffers[i].size();
            metas[i].codec = nanovdb::io::Codec::ZIP;
            w.Write(metas[i]);
            w.WriteBytes(chans[i].name.data(), chans[i].name.size());
        }
        for (const auto& cb : compBuffers) {
            w.WriteBytes(cb.data(), cb.size());
        }
    }

    return WriteBinaryFile(path, w.buf);
}

} // namespace pbrt
