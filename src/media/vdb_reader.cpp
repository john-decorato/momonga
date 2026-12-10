#include "media/volume_grid.hpp"

#include "core/transform.hpp"

#include <miniz.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pbrt {

namespace {

// ---------------------------------------------------------------------------
// Generic Binary I/O Helpers
// ---------------------------------------------------------------------------
struct ByteReader {
    const uint8_t* data = nullptr;
    size_t size = 0u;
    size_t pos = 0u;

    bool Ok(size_t n) const { return pos <= size && n <= (size - pos); }

    bool Skip(size_t n) {
        if (!Ok(n)) return false;
        pos += n;
        return true;
    }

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

size_t AlignUp32(size_t v) {
    return (v + 31u) & ~static_cast<size_t>(31u);
}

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

// ---------------------------------------------------------------------------
// Blosc1 Decoder (Raw / LZ4 / ZLIB / BloscLZ + Byte/Bit Unshuffle)
// ---------------------------------------------------------------------------
bool DecodeLz4Block(const uint8_t* src, size_t srcLen, uint8_t* dst, size_t dstLen) {
    size_t sp = 0u;
    size_t dp = 0u;
    while (sp < srcLen) {
        uint8_t token = src[sp++];
        size_t litLen = static_cast<size_t>(token >> 4u);
        if (litLen == 15u) {
            while (sp < srcLen) {
                uint8_t ext = src[sp++];
                litLen += ext;
                if (ext != 255u) break;
            }
        }
        if (sp + litLen > srcLen || dp + litLen > dstLen) return false;
        if (litLen > 0u) {
            std::memcpy(dst + dp, src + sp, litLen);
            sp += litLen;
            dp += litLen;
        }
        if (sp >= srcLen) break;
        if (sp + 2u > srcLen) return false;
        uint16_t offset =
            static_cast<uint16_t>(src[sp]) | (static_cast<uint16_t>(src[sp + 1u]) << 8u);
        sp += 2u;
        if (offset == 0u || offset > dp) return false;
        size_t matchLen = static_cast<size_t>(token & 0x0Fu) + 4u;
        if ((token & 0x0Fu) == 15u) {
            while (sp < srcLen) {
                uint8_t ext = src[sp++];
                matchLen += ext;
                if (ext != 255u) break;
            }
        }
        if (dp + matchLen > dstLen) return false;
        for (size_t k = 0u; k < matchLen; ++k) {
            dst[dp + k] = dst[dp - offset + k];
        }
        dp += matchLen;
    }
    return dp == dstLen;
}

bool DecodeBloscLzBlock(const uint8_t* src, size_t srcLen, uint8_t* dst, size_t dstLen) {
    size_t sp = 0u;
    size_t dp = 0u;
    if (srcLen == 0u) return dstLen == 0u;
    uint32_t ctrl = src[sp++];
    while (dp < dstLen) {
        if (ctrl >= 32u) {
            size_t len = (ctrl >> 5u) - 1u;
            size_t ofs = static_cast<size_t>(ctrl & 31u) << 8u;
            if (len == 6u) {
                if (sp >= srcLen) return false;
                len += src[sp++];
            }
            if (sp >= srcLen) return false;
            ofs += src[sp++];
            if (ofs == 8191u && sp + 2u <= srcLen) {
                ofs += static_cast<size_t>(src[sp]) | (static_cast<size_t>(src[sp + 1u]) << 8u);
                sp += 2u;
            }
            len += 3u;
            ofs += 1u;
            if (ofs > dp || dp + len > dstLen) return false;
            for (size_t k = 0u; k < len; ++k) {
                dst[dp + k] = dst[dp - ofs + k];
            }
            dp += len;
        } else {
            size_t lit = ctrl + 1u;
            if (sp + lit > srcLen || dp + lit > dstLen) return false;
            std::memcpy(dst + dp, src + sp, lit);
            sp += lit;
            dp += lit;
        }
        if (dp >= dstLen) break;
        if (sp >= srcLen) return false;
        ctrl = src[sp++];
    }
    return dp == dstLen;
}

void ByteUnshuffle(const uint8_t* src, uint8_t* dst, size_t nbytes, size_t typesize) {
    if (typesize <= 1u) {
        std::memcpy(dst, src, nbytes);
        return;
    }
    const size_t nElems = nbytes / typesize;
    for (size_t i = 0u; i < nElems; ++i) {
        for (size_t b = 0u; b < typesize; ++b) {
            dst[i * typesize + b] = src[b * nElems + i];
        }
    }
    const size_t remStart = nElems * typesize;
    if (remStart < nbytes) {
        std::memcpy(dst + remStart, src + remStart, nbytes - remStart);
    }
}

void BitUnshuffle(const uint8_t* src, uint8_t* dst, size_t nbytes, size_t typesize) {
    if (typesize == 0u) {
        std::memcpy(dst, src, nbytes);
        return;
    }
    const size_t nElems = nbytes / typesize;
    const size_t blockElems = (nElems / 8u) * 8u;
    const size_t nBits = typesize * 8u;
    std::memset(dst, 0, nbytes);
    for (size_t b = 0u; b < nBits; ++b) {
        const size_t dstByteOff = b / 8u;
        const uint8_t dstBitMask = static_cast<uint8_t>(1u << (b & 7u));
        const size_t srcByteBase = (b * blockElems) / 8u;
        for (size_t e = 0u; e < blockElems; ++e) {
            uint8_t sByte = src[srcByteBase + (e >> 3u)];
            if ((sByte & static_cast<uint8_t>(1u << (e & 7u))) != 0u) {
                dst[e * typesize + dstByteOff] |= dstBitMask;
            }
        }
    }
    const size_t tailOff = blockElems * typesize;
    if (tailOff < nbytes) {
        std::memcpy(dst + tailOff, src + tailOff, nbytes - tailOff);
    }
}

bool BloscDecompress(const uint8_t* chunk, size_t chunkLen, uint8_t* dst, size_t expectedNbytes) {
    if (chunkLen < 16u) return false;
    const uint8_t flags = chunk[2];
    const uint8_t typesize = chunk[3];
    uint32_t nbytes = 0u;
    uint32_t blocksize = 0u;
    uint32_t cbytes = 0u;
    std::memcpy(&nbytes, chunk + 4, 4);
    std::memcpy(&blocksize, chunk + 8, 4);
    std::memcpy(&cbytes, chunk + 12, 4);
    if (nbytes != expectedNbytes || cbytes > chunkLen) return false;

    const bool memcpyed = (flags & 0x02u) != 0u;
    if (memcpyed) {
        if (16u + nbytes > chunkLen) return false;
        std::memcpy(dst, chunk + 16, nbytes);
        return true;
    }
    if (blocksize == 0u) return false;

    const bool doShuffle = (flags & 0x01u) != 0u;
    const bool doBitShuffle = (flags & 0x04u) != 0u;
    const uint8_t compId = static_cast<uint8_t>(flags >> 5u);
    const bool splitBlocks = (flags & 0x10u) == 0u;
    const size_t nblocks = (static_cast<size_t>(nbytes) + blocksize - 1u) / blocksize;
    if (16u + nblocks * 4u > chunkLen) return false;

    std::vector<uint8_t> tmpBlock(blocksize);
    for (size_t bi = 0u; bi < nblocks; ++bi) {
        int32_t bstartSigned = 0;
        std::memcpy(&bstartSigned, chunk + 16u + bi * 4u, 4);
        if (bstartSigned < 0 || static_cast<size_t>(bstartSigned) >= chunkLen) return false;
        size_t bpos = static_cast<size_t>(bstartSigned);
        const size_t curBlockBytes =
            std::min(static_cast<size_t>(blocksize), static_cast<size_t>(nbytes) - bi * blocksize);
        uint8_t* rawDst = (doShuffle || doBitShuffle) ? tmpBlock.data() : (dst + bi * blocksize);

        const size_t nSplits = (splitBlocks && !doBitShuffle && typesize > 1u) ? typesize : 1u;
        const size_t splitBytes = curBlockBytes / nSplits;
        for (size_t s = 0u; s < nSplits; ++s) {
            if (bpos + 4u > chunkLen) return false;
            int32_t csizeSigned = 0;
            std::memcpy(&csizeSigned, chunk + bpos, 4);
            bpos += 4u;
            const size_t sLen = (s + 1u == nSplits) ? (curBlockBytes - s * splitBytes) : splitBytes;
            uint8_t* sDst = rawDst + s * splitBytes;
            if (csizeSigned <= 0) {
                // Zero-filled run (negative or zero csize in Blosc indicates constant/zero)
                std::memset(sDst, 0, sLen);
                continue;
            }
            const size_t csize = static_cast<size_t>(csizeSigned);
            if (bpos + csize > chunkLen) return false;
            if (csize == sLen) {
                std::memcpy(sDst, chunk + bpos, sLen);
            } else if (compId == 1u) {
                if (!DecodeLz4Block(chunk + bpos, csize, sDst, sLen)) return false;
            } else if (compId == 3u) {
                if (!ZlibDecompress(chunk + bpos, csize, sDst, sLen)) return false;
            } else if (compId == 0u) {
                if (!DecodeBloscLzBlock(chunk + bpos, csize, sDst, sLen)) return false;
            } else {
                return false;
            }
            bpos += csize;
        }

        if (doBitShuffle) {
            BitUnshuffle(tmpBlock.data(), dst + bi * blocksize, curBlockBytes, typesize);
        } else if (doShuffle) {
            ByteUnshuffle(tmpBlock.data(), dst + bi * blocksize, curBlockBytes, typesize);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Common Channel Classification & Grid Packing
// ---------------------------------------------------------------------------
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
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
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
    uint64_t mask[8]{};        // 512 bits in OpenVDB/NanoVDB Z-fastest order
    std::vector<float> values; // 512 (scalar) or 1536 (vec3) floats in Z-fastest order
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
    // Column-vector 3x4 row-major index-to-world matrix: p_world = M * p_index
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
                int32_t lx = (bit >> 6) & 7;
                int32_t ly = (bit >> 3) & 7;
                int32_t lz = bit & 7;
                int32_t x = leaf.ox + lx;
                int32_t y = leaf.oy + ly;
                int32_t z = leaf.oz + lz;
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

    // Cap extreme sparse extents safely by downsampling only if > 512 per axis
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
                            (*dst)[idx * 3u + 0u] = tile.v[0];
                            (*dst)[idx * 3u + 1u] = tile.v[1];
                            (*dst)[idx * 3u + 2u] = tile.v[2];
                        }
                    }
                }
            }
        }

        for (const SparseLeafBlock& leaf : g.leaves) {
            for (int bit = 0; bit < 512; ++bit) {
                if ((leaf.mask[bit >> 6] & (1ULL << (bit & 63))) == 0ULL) continue;
                int32_t lx = (bit >> 6) & 7;
                int32_t ly = (bit >> 3) & 7;
                int32_t lz = bit & 7;
                int32_t x = leaf.ox + lx;
                int32_t y = leaf.oy + ly;
                int32_t z = leaf.oz + lz;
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
                    (*dst)[idx * 3u + 0u] = leaf.values[static_cast<size_t>(bit) * 3u + 0u];
                    (*dst)[idx * 3u + 1u] = leaf.values[static_cast<size_t>(bit) * 3u + 1u];
                    (*dst)[idx * 3u + 2u] = leaf.values[static_cast<size_t>(bit) * 3u + 2u];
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
        std::memcpy(outGrid->worldFromVolume, xf, sizeof(float) * 12u);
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
    const float* w = grid.worldFromVolume;
    for (int r = 0; r < 3; ++r) {
        const int ro = r * 4;
        for (int c = 0; c < 3; ++c) {
            outM[ro + c] = w[ro + 0] * localIdxToBox[0 + c] + w[ro + 1] * localIdxToBox[4 + c] +
                           w[ro + 2] * localIdxToBox[8 + c];
        }
        outM[ro + 3] = w[ro + 0] * localIdxToBox[3] + w[ro + 1] * localIdxToBox[7] +
                       w[ro + 2] * localIdxToBox[11] + w[ro + 3];
    }
}

// ---------------------------------------------------------------------------
// ASWF OpenVDB (.vdb) Reader & Writer
// ---------------------------------------------------------------------------
constexpr uint64_t kVdbMagic = 0x0000000056444220ULL; // " BDV\0\0\0\0"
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
        out[0] = VolumeHalfToFloat(h);
    } else if (t == VdbElemType::kDouble) {
        double d = 0.0;
        std::memcpy(&d, p, 8);
        out[0] = static_cast<float>(d);
    } else if (t == VdbElemType::kVec3f) {
        std::memcpy(out, p, 12);
    } else if (t == VdbElemType::kVec3Half) {
        uint16_t h[3]{};
        std::memcpy(h, p, 6);
        out[0] = VolumeHalfToFloat(h[0]);
        out[1] = VolumeHalfToFloat(h[1]);
        out[2] = VolumeHalfToFloat(h[2]);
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
        uint16_t h = VolumeFloatToHalf(in[0]);
        std::memcpy(p, &h, 2);
    } else if (t == VdbElemType::kDouble) {
        double d = static_cast<double>(in[0]);
        std::memcpy(p, &d, 8);
    } else if (t == VdbElemType::kVec3f) {
        std::memcpy(p, in, 12);
    } else if (t == VdbElemType::kVec3Half) {
        uint16_t h[3] = {VolumeFloatToHalf(in[0]), VolumeFloatToHalf(in[1]),
                         VolumeFloatToHalf(in[2])};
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
        // OpenVDB stores row-vector 4x4 matrices (p_world = p_index * M); transpose to col-vector.
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 4; ++col) {
                outIndexToWorld[row * 4 + col] = static_cast<float>(m[col * 4 + row]);
            }
        }
        return true;
    }
    if (mapType == "ScaleTranslateMap") {
        double s[3]{};
        double t[3]{};
        if (!r.ReadBytes(s, sizeof(s)) || !r.ReadBytes(t, sizeof(t))) return false;
        // OpenVDB ScaleTranslateMap also stores mScaleValuesInverse (3 doubles) + mVoxelSize (3) +
        // mScaleValuesSquared (3)? No: in OpenVDB ScaleTranslateMap::read reads mTranslation(3),
        // mScaleValues(3) — wait: let's check ScaleTranslateMap::read order:
        // OpenVDB ScaleMap::read reads mScaleValues[3] first, then TranslationMap::read reads
        // mTranslation[3]!
        outIndexToWorld[0] = static_cast<float>(s[0]);
        outIndexToWorld[5] = static_cast<float>(s[1]);
        outIndexToWorld[10] = static_cast<float>(s[2]);
        outIndexToWorld[3] = static_cast<float>(t[0]);
        outIndexToWorld[7] = static_cast<float>(t[1]);
        outIndexToWorld[11] = static_cast<float>(t[2]);
        return true;
    }
    if (mapType == "UniformScaleTranslateMap") {
        double s[3]{};
        double t[3]{};
        // In OpenVDB, UniformScaleTranslateMap inherits ScaleTranslateMap and serializes 3 scale
        // doubles followed by 3 translation doubles!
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

    if ((compression & kVdbCompressBlosc) != 0u) {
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
        return BloscDecompress(src, cLen, outRaw->data(), expectedBytes);
    }
    if ((compression & kVdbCompressZip) != 0u) {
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
        return ZlibDecompress(src, cLen, outRaw->data(), expectedBytes);
    }
    return r.ReadBytes(outRaw->data(), expectedBytes);
}

bool ReadVdbCompressedValues(ByteReader& r, size_t count, VdbElemType elemType,
                             const uint64_t* valueMask, uint32_t compression, uint32_t fileVersion,
                             const float bgVal[3], bool fromLeafBuffer,
                             std::vector<uint8_t>* outValues) {
    const size_t elemBytes = VdbElemBytes(elemType);
    const size_t totalBytes = count * elemBytes;
    outValues->assign(totalBytes, 0u);

    if (fileVersion < 222u) {
        return ReadVdbDataBlob(r, count, elemBytes, compression, outValues);
    }

    uint8_t metadata = 6u;
    (void)fromLeafBuffer;
    if (!r.Read(&metadata)) return false;

    if (metadata == 6u) {
        // NO_MASK_AND_ALL_VALS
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
        // NO_MASK_OR_INACTIVE_VALS: inactive voxels = +background
        inactive0 = plusBg;
    } else if (metadata == 1u) {
        // NO_MASK_AND_MINUS_BG: no bytes in stream; inactive voxels = -background
        inactive0 = minusBg;
    } else if (metadata == 2u) {
        // NO_MASK_AND_ONE_INACTIVE_VAL
        if (!r.ReadBytes(inactive0.data(), elemBytes)) return false;
    } else if (metadata == 3u) {
        // MASK_AND_NO_INACTIVE_VALS: sel ? -background : +background
        inactive0 = plusBg;
        inactive1 = minusBg;
        if (!r.ReadBytes(selMask.data(), selMask.size() * sizeof(uint64_t))) return false;
    } else if (metadata == 4u) {
        // MASK_AND_ONE_INACTIVE_VAL: sel ? inactive0 : +background
        if (!r.ReadBytes(inactive0.data(), elemBytes)) return false;
        if (!r.ReadBytes(selMask.data(), selMask.size() * sizeof(uint64_t))) return false;
    } else if (metadata == 5u) {
        // MASK_AND_TWO_INACTIVE_VALS: sel ? inactive1 : inactive0
        if (!r.ReadBytes(inactive0.data(), elemBytes)) return false;
        if (!r.ReadBytes(inactive1.data(), elemBytes)) return false;
        if (!r.ReadBytes(selMask.data(), selMask.size() * sizeof(uint64_t))) return false;
    } else {
        return false;
    }

    // Count active values in valueMask (if mask compression active)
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

bool LoadVdbFileImpl(const std::string& path, HostVolumeGrid* outGrid) {
    if (outGrid == nullptr) return false;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) return false;
    std::streamsize sz = in.tellg();
    if (sz < 64) return false;
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    if (!in.read(reinterpret_cast<char*>(bytes.data()), sz)) return false;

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

        // Read RootNode background, tile count, child count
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

            std::vector<uint64_t> uChildMask(512u, 0ULL);
            std::vector<uint64_t> uValueMask(512u, 0ULL);
            if (!r.ReadBytes(uChildMask.data(), 4096u) || !r.ReadBytes(uValueMask.data(), 4096u)) {
                return false;
            }
            std::vector<uint8_t> uVals;
            if (!ReadVdbCompressedValues(r, 32768u, treeElem, uValueMask.data(), compression,
                                         fileVersion, bgVal, false, &uVals)) {
                return false;
            }

            for (uint32_t ui = 0u; ui < 32768u; ++ui) {
                const bool hasChild = (uChildMask[ui >> 6u] & (1ULL << (ui & 63u))) != 0ULL;
                const bool hasVal = (uValueMask[ui >> 6u] & (1ULL << (ui & 63u))) != 0ULL;
                int32_t ux = upperOrigin[0] + static_cast<int32_t>((ui >> 10u) & 31u) * 128;
                int32_t uy = upperOrigin[1] + static_cast<int32_t>((ui >> 5u) & 31u) * 128;
                int32_t uz = upperOrigin[2] + static_cast<int32_t>(ui & 31u) * 128;

                if (!hasChild && hasVal) {
                    SparseTileBlock tb{};
                    tb.ox = ux;
                    tb.oy = uy;
                    tb.oz = uz;
                    tb.dim = 128;
                    DecodeVdbElement(uVals.data() + ui * treeElemBytes, treeElem, tb.v);
                    eg.tiles.push_back(tb);
                    continue;
                }
                if (!hasChild) continue;

                // InternalNode<4> (16^3 = 4096 entries)
                std::vector<uint64_t> lChildMask(64u, 0ULL);
                std::vector<uint64_t> lValueMask(64u, 0ULL);
                if (!r.ReadBytes(lChildMask.data(), 512u) ||
                    !r.ReadBytes(lValueMask.data(), 512u)) {
                    return false;
                }
                std::vector<uint8_t> lVals;
                if (!ReadVdbCompressedValues(r, 4096u, treeElem, lValueMask.data(), compression,
                                             fileVersion, bgVal, false, &lVals)) {
                    return false;
                }

                for (uint32_t li = 0u; li < 4096u; ++li) {
                    const bool lHasChild = (lChildMask[li >> 6u] & (1ULL << (li & 63u))) != 0ULL;
                    const bool lHasVal = (lValueMask[li >> 6u] & (1ULL << (li & 63u))) != 0ULL;
                    int32_t lx = ux + static_cast<int32_t>((li >> 8u) & 15u) * 8;
                    int32_t ly = uy + static_cast<int32_t>((li >> 4u) & 15u) * 8;
                    int32_t lz = uz + static_cast<int32_t>(li & 15u) * 8;

                    if (!lHasChild && lHasVal) {
                        SparseTileBlock tb{};
                        tb.ox = lx;
                        tb.oy = ly;
                        tb.oz = lz;
                        tb.dim = 8;
                        DecodeVdbElement(lVals.data() + li * treeElemBytes, treeElem, tb.v);
                        eg.tiles.push_back(tb);
                        continue;
                    }
                    if (!lHasChild) continue;

                    // LeafNode<3> topology: 64-byte valueMask
                    uint64_t topoMask[8]{};
                    if (!r.ReadBytes(topoMask, 64u)) return false;
                    leafOrigins.push_back({lx, ly, lz});
                }
            }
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
                                         bgVal, true, &rawLeaf)) {
                return false;
            }
            lb.values.resize(isVec3 ? 1536u : 512u, 0.0f);
            for (size_t k = 0u; k < 512u; ++k) {
                float tmp[3]{};
                DecodeVdbElement(rawLeaf.data() + k * leafElemBytes, leafElem, tmp);
                if (isVec3) {
                    lb.values[k * 3u + 0u] = tmp[0];
                    lb.values[k * 3u + 1u] = tmp[1];
                    lb.values[k * 3u + 2u] = tmp[2];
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
};

struct BuiltVdbUpper {
    int32_t ox = 0;
    int32_t oy = 0;
    int32_t oz = 0;
    uint64_t childMask[512]{};
    std::map<uint32_t, BuiltVdbLower> lowers;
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

std::vector<WriteChannelSpec> CollectWriteChannels(const HostVolumeGrid& grid) {
    std::vector<WriteChannelSpec> chans;
    const size_t total = static_cast<size_t>(grid.nx) * grid.ny * grid.nz;
    if (grid.density.size() == total) {
        chans.push_back({"density", false, &grid.density});
    }
    if (grid.temperature.size() == total) {
        chans.push_back({"temperature", false, &grid.temperature});
    }
    if (grid.albedo.size() == total * 3u) {
        chans.push_back({"albedo", true, &grid.albedo});
    }
    if (grid.velocity.size() == total * 3u) {
        chans.push_back({"velocity", true, &grid.velocity});
    }
    if (grid.gGrid.size() == total) {
        chans.push_back({"g", false, &grid.gGrid});
    }
    return chans;
}

bool SaveVdbFileImpl(const std::string& path, const HostVolumeGrid& grid, bool compressZlib) {
    const size_t total = static_cast<size_t>(grid.nx) * grid.ny * grid.nz;
    if (grid.nx == 0u || grid.ny == 0u || grid.nz == 0u || grid.density.size() != total) {
        return false;
    }

    std::vector<WriteChannelSpec> chans = CollectWriteChannels(grid);
    if (chans.empty()) return false;

    float idxToWorld[12]{};
    ComputeGridIndexToWorld(grid, idxToWorld);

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

    // File MetaMap (0 entries)
    const uint32_t fileMetaCount = 0u;
    w.Write(fileMetaCount);

    const uint32_t gridCount = static_cast<uint32_t>(chans.size());
    w.Write(gridCount);

    const uint32_t compression = compressZlib ? kVdbCompressZip : 0u;

    for (const WriteChannelSpec& ch : chans) {
        auto uppers = BuildSparse543Hierarchy(grid, ch);

        w.WriteString(ch.name);
        w.WriteString(ch.isVec3 ? "Tree_vec3s_5_4_3" : "Tree_float_5_4_3");
        w.WriteString(""); // instanceParentName

        const size_t posOffsets = w.buf.size();
        const int64_t zeroOff = 0;
        w.Write(zeroOff); // gridPos
        w.Write(zeroOff); // blockPos
        w.Write(zeroOff); // endPos

        const int64_t gridPos = static_cast<int64_t>(w.buf.size());
        w.Write(compression);

        // Grid MetaMap
        const uint32_t gridMetaCount = 2u;
        w.Write(gridMetaCount);
        WriteVdbMetaEntry(w, "name", "string", ch.name.data(),
                          static_cast<uint32_t>(ch.name.size()));
        const std::string gridClass = "fog volume";
        WriteVdbMetaEntry(w, "class", "string", gridClass.data(),
                          static_cast<uint32_t>(gridClass.size()));

        // Transform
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

        // Tree topology
        const uint32_t bufferCount = 1u;
        w.Write(bufferCount);
        const size_t elemBytes = ch.isVec3 ? 12u : 4u;
        std::vector<uint8_t> zeroElem(elemBytes, 0u);
        w.WriteBytes(zeroElem.data(), elemBytes); // background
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
            w.WriteBytes(upper.childMask, 4096u);
            w.WriteBytes(zeroMask512.data(), 4096u);
            w.Write(metaAll);
            if (!WriteVdbDataBlob(w, zeroUpperVals.data(), zeroUpperVals.size(), compression)) {
                return false;
            }

            for (const auto& [lIdx, lower] : upper.lowers) {
                (void)lIdx;
                w.WriteBytes(lower.childMask, 512u);
                w.WriteBytes(zeroMask64.data(), 512u);
                w.Write(metaAll);
                if (!WriteVdbDataBlob(w, zeroLowerVals.data(), zeroLowerVals.size(), compression)) {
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

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) return false;
    out.write(reinterpret_cast<const char*>(w.buf.data()),
              static_cast<std::streamsize>(w.buf.size()));
    return out.good();
}

// ---------------------------------------------------------------------------
// ASWF NanoVDB (.nvdb) ABI v32 Reader & Writer
// ---------------------------------------------------------------------------
constexpr uint64_t kNanoVdbMagicGrid = 0x304244566f6e614eULL; // "NanoVDB0"
constexpr uint64_t kNanoVdbMagicFile = 0x314244566f6e614eULL; // "NanoVDB1"
constexpr uint32_t kNanoGridTypeFloat = 1u;
constexpr uint32_t kNanoGridTypeDouble = 2u;
constexpr uint32_t kNanoGridTypeVec3f = 6u;
constexpr uint32_t kNanoGridTypeHalf = 9u;
constexpr uint32_t kNanoGridTypeFp16 = 15u;

constexpr size_t kNanoGridDataSize = 672u;
constexpr size_t kNanoTreeDataSize = 64u;

uint64_t NanoCoordToKey(int32_t x, int32_t y, int32_t z) {
    uint64_t ux = static_cast<uint64_t>((x >> 12) + (1 << 20)) & 0x1FFFFFULL;
    uint64_t uy = static_cast<uint64_t>((y >> 12) + (1 << 20)) & 0x1FFFFFULL;
    uint64_t uz = static_cast<uint64_t>((z >> 12) + (1 << 20)) & 0x1FFFFFULL;
    return (ux << 42u) | (uy << 21u) | uz;
}

bool ParseSingleNanoVdbGrid(const uint8_t* buf, size_t bufSize, ExtractedGrid* outGrid) {
    if (bufSize < kNanoGridDataSize + kNanoTreeDataSize) return false;
    uint64_t magic = 0ULL;
    uint64_t gridSize = 0ULL;
    std::memcpy(&magic, buf + 0u, 8u);
    std::memcpy(&gridSize, buf + 32u, 8u);
    if (magic != kNanoVdbMagicGrid || gridSize < kNanoGridDataSize + kNanoTreeDataSize ||
        gridSize > bufSize) {
        return false;
    }

    char nameRaw[256]{};
    std::memcpy(nameRaw, buf + 40u, 256u);
    nameRaw[255] = '\0';

    double matD[9]{};
    double vecD[3]{};
    std::memcpy(matD, buf + 384u, sizeof(matD));
    std::memcpy(vecD, buf + 528u, sizeof(vecD));

    float matF[9]{};
    float vecF[3]{};
    std::memcpy(matF, buf + 296u, sizeof(matF));
    std::memcpy(vecF, buf + 368u, sizeof(vecF));

    bool hasDoubleMat = false;
    for (double d : matD) {
        if (std::fabs(d) > 1e-12) hasDoubleMat = true;
    }

    uint32_t gridType = 0u;
    std::memcpy(&gridType, buf + 636u, 4u);
    const bool isVec3 = (gridType == kNanoGridTypeVec3f);
    if (gridType != kNanoGridTypeFloat && gridType != kNanoGridTypeDouble &&
        gridType != kNanoGridTypeVec3f && gridType != kNanoGridTypeHalf &&
        gridType != kNanoGridTypeFp16) {
        return false;
    }

    outGrid->name = nameRaw;
    outGrid->isVec3 = isVec3;
    outGrid->kind = ClassifyChannelName(outGrid->name, isVec3);

    if (hasDoubleMat) {
        for (int r = 0; r < 3; ++r) {
            outGrid->indexToWorld[r * 4 + 0] = static_cast<float>(matD[r * 3 + 0]);
            outGrid->indexToWorld[r * 4 + 1] = static_cast<float>(matD[r * 3 + 1]);
            outGrid->indexToWorld[r * 4 + 2] = static_cast<float>(matD[r * 3 + 2]);
            outGrid->indexToWorld[r * 4 + 3] = static_cast<float>(vecD[r]);
        }
    } else {
        for (int r = 0; r < 3; ++r) {
            outGrid->indexToWorld[r * 4 + 0] = matF[r * 3 + 0];
            outGrid->indexToWorld[r * 4 + 1] = matF[r * 3 + 1];
            outGrid->indexToWorld[r * 4 + 2] = matF[r * 3 + 2];
            outGrid->indexToWorld[r * 4 + 3] = vecF[r];
        }
    }

    // TreeData immediately follows GridData at offset 672
    const uint8_t* treePtr = buf + kNanoGridDataSize;
    uint64_t nodeOffset[4]{};
    uint32_t nodeCount[3]{};
    uint32_t tileCount[3]{};
    std::memcpy(nodeOffset, treePtr + 0u, 32u);
    std::memcpy(nodeCount, treePtr + 32u, 12u);
    std::memcpy(tileCount, treePtr + 44u, 12u);

    const uint32_t leafCount = nodeCount[0];
    size_t leafStride = 0u;
    size_t leafValsOffset = 96u;
    if (gridType == kNanoGridTypeFloat) {
        leafStride = 2144u;
        leafValsOffset = 96u;
    } else if (gridType == kNanoGridTypeDouble) {
        leafStride = 4224u;
        leafValsOffset = 128u;
    } else if (gridType == kNanoGridTypeVec3f) {
        leafStride = 6272u;
        leafValsOffset = 112u;
    } else if (gridType == kNanoGridTypeHalf || gridType == kNanoGridTypeFp16) {
        leafStride = 1120u;
        leafValsOffset = 96u;
    }

    const size_t leavesStart = kNanoGridDataSize + static_cast<size_t>(nodeOffset[0]);
    if (leafCount > 0u && (leavesStart > gridSize || static_cast<size_t>(leafCount) * leafStride >
                                                         (gridSize - leavesStart))) {
        return false;
    }

    outGrid->leaves.reserve(leafCount);
    for (uint32_t li = 0u; li < leafCount; ++li) {
        const uint8_t* lp = buf + leavesStart + static_cast<size_t>(li) * leafStride;
        SparseLeafBlock lb{};
        int32_t bmin[3]{};
        std::memcpy(bmin, lp + 0u, 12u);
        lb.ox = bmin[0] & ~7;
        lb.oy = bmin[1] & ~7;
        lb.oz = bmin[2] & ~7;
        lb.isVec3 = isVec3;
        std::memcpy(lb.mask, lp + 16u, 64u);
        lb.values.resize(isVec3 ? 1536u : 512u, 0.0f);

        const uint8_t* vp = lp + leafValsOffset;
        if (gridType == kNanoGridTypeFloat) {
            std::memcpy(lb.values.data(), vp, 512u * sizeof(float));
        } else if (gridType == kNanoGridTypeDouble) {
            for (size_t k = 0u; k < 512u; ++k) {
                double d = 0.0;
                std::memcpy(&d, vp + k * 8u, 8u);
                lb.values[k] = static_cast<float>(d);
            }
        } else if (gridType == kNanoGridTypeVec3f) {
            std::memcpy(lb.values.data(), vp, 1536u * sizeof(float));
        } else if (gridType == kNanoGridTypeHalf) {
            for (size_t k = 0u; k < 512u; ++k) {
                uint16_t h = 0u;
                std::memcpy(&h, vp + k * 2u, 2u);
                lb.values[k] = VolumeHalfToFloat(h);
            }
        } else if (gridType == kNanoGridTypeFp16) {
            float fpMin = 0.0f;
            float fpQuantum = 0.0f;
            std::memcpy(&fpMin, lp + 80u, 4u);
            std::memcpy(&fpQuantum, lp + 84u, 4u);
            for (size_t k = 0u; k < 512u; ++k) {
                uint16_t code = 0u;
                std::memcpy(&code, vp + k * 2u, 2u);
                lb.values[k] = fpMin + static_cast<float>(code) * fpQuantum;
            }
        }
        outGrid->leaves.push_back(std::move(lb));
    }

    // Parse active constant tiles in Lower<4> (8^3) if present
    const uint32_t lowerCount = nodeCount[1];
    if (tileCount[0] > 0u && lowerCount > 0u) {
        const size_t entrySize = isVec3 ? 16u : 8u;
        const size_t lowerHeader = 24u + 8u + 512u + 512u + 32u;
        const size_t lowerStride = AlignUp32(lowerHeader + 4096u * entrySize);
        const size_t lowerStart = kNanoGridDataSize + static_cast<size_t>(nodeOffset[1]);
        if (lowerStart <= gridSize &&
            static_cast<size_t>(lowerCount) * lowerStride <= (gridSize - lowerStart)) {
            for (uint32_t ni = 0u; ni < lowerCount; ++ni) {
                const uint8_t* np = buf + lowerStart + static_cast<size_t>(ni) * lowerStride;
                int32_t bmin[3]{};
                std::memcpy(bmin, np, 12u);
                const int32_t ox = bmin[0] & ~127;
                const int32_t oy = bmin[1] & ~127;
                const int32_t oz = bmin[2] & ~127;
                uint64_t valMask[64]{};
                uint64_t childMask[64]{};
                std::memcpy(valMask, np + 32u, 512u);
                std::memcpy(childMask, np + 544u, 512u);
                const uint8_t* tablePtr = np + lowerHeader;
                for (uint32_t ti = 0u; ti < 4096u; ++ti) {
                    const bool isActive = (valMask[ti >> 6u] & (1ULL << (ti & 63u))) != 0ULL;
                    const bool isChild = (childMask[ti >> 6u] & (1ULL << (ti & 63u))) != 0ULL;
                    if (!isActive || isChild) continue;
                    SparseTileBlock tb{};
                    tb.ox = ox + static_cast<int32_t>((ti >> 8u) & 15u) * 8;
                    tb.oy = oy + static_cast<int32_t>((ti >> 4u) & 15u) * 8;
                    tb.oz = oz + static_cast<int32_t>(ti & 15u) * 8;
                    tb.dim = 8;
                    if (isVec3) {
                        std::memcpy(tb.v, tablePtr + ti * entrySize, 12u);
                    } else if (gridType == kNanoGridTypeDouble) {
                        double d = 0.0;
                        std::memcpy(&d, tablePtr + ti * entrySize, 8u);
                        tb.v[0] = static_cast<float>(d);
                    } else if (gridType == kNanoGridTypeHalf) {
                        uint16_t h = 0u;
                        std::memcpy(&h, tablePtr + ti * entrySize, 2u);
                        tb.v[0] = VolumeHalfToFloat(h);
                    } else {
                        std::memcpy(&tb.v[0], tablePtr + ti * entrySize, 4u);
                    }
                    outGrid->tiles.push_back(tb);
                }
            }
        }
    }

    return true;
}

bool LoadNanoVdbFileImpl(const std::string& path, HostVolumeGrid* outGrid) {
    if (outGrid == nullptr) return false;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) return false;
    std::streamsize sz = in.tellg();
    if (sz < 44) return false;
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    if (!in.read(reinterpret_cast<char*>(bytes.data()), sz)) return false;

    uint64_t magic = 0ULL;
    std::memcpy(&magic, bytes.data(), 8u);

    std::vector<ExtractedGrid> extracted;

    if (magic == kNanoVdbMagicFile) {
        // "NanoVDB1" FileHeader + FileMetaData[] + compressed/raw grid buffers
        ByteReader r{bytes.data(), bytes.size(), 0u};
        uint64_t fMagic = 0ULL;
        uint32_t fVer = 0u;
        uint16_t gridCount = 0u;
        uint16_t fileCodec = 0u;
        if (!r.Read(&fMagic) || !r.Read(&fVer) || !r.Read(&gridCount) || !r.Read(&fileCodec)) {
            return false;
        }
        struct NanoFileMeta {
            uint64_t gridSize = 0ULL;
            uint64_t fileSize = 0ULL;
            uint16_t codec = 0u;
            std::string name;
        };
        std::vector<NanoFileMeta> metas(gridCount);
        for (uint16_t i = 0u; i < gridCount; ++i) {
            uint64_t nameKey = 0ULL;
            uint64_t voxelCount = 0ULL;
            uint32_t gType = 0u;
            uint32_t gClass = 0u;
            double wBBox[6]{};
            int32_t iBBox[6]{};
            double voxSize[3]{};
            uint32_t nameSize = 0u;
            uint32_t nCount[4]{};
            uint32_t tCount[3]{};
            uint16_t metaCodec = 0u;
            uint16_t pad = 0u;
            uint32_t ver = 0u;
            if (!r.Read(&metas[i].gridSize) || !r.Read(&metas[i].fileSize) || !r.Read(&nameKey) ||
                !r.Read(&voxelCount) || !r.Read(&gType) || !r.Read(&gClass) ||
                !r.ReadBytes(wBBox, sizeof(wBBox)) || !r.ReadBytes(iBBox, sizeof(iBBox)) ||
                !r.ReadBytes(voxSize, sizeof(voxSize)) || !r.Read(&nameSize) ||
                !r.ReadBytes(nCount, sizeof(nCount)) || !r.ReadBytes(tCount, sizeof(tCount)) ||
                !r.Read(&metaCodec) || !r.Read(&pad) || !r.Read(&ver)) {
                return false;
            }
            if (nameSize > 4096u || !r.Ok(nameSize)) return false;
            metas[i].name.assign(reinterpret_cast<const char*>(r.data + r.pos), nameSize);
            r.pos += nameSize;
            metas[i].codec = (metaCodec != 0u) ? metaCodec : fileCodec;
        }

        for (const NanoFileMeta& m : metas) {
            if (!r.Ok(static_cast<size_t>(m.fileSize))) return false;
            const uint8_t* src = r.data + r.pos;
            r.pos += static_cast<size_t>(m.fileSize);
            std::vector<uint8_t> unpacked;
            const uint8_t* gridBuf = src;
            size_t gridBufSize = static_cast<size_t>(m.fileSize);
            if (m.codec == 1u) {
                unpacked.resize(static_cast<size_t>(m.gridSize));
                if (!ZlibDecompress(src, static_cast<size_t>(m.fileSize), unpacked.data(),
                                    unpacked.size())) {
                    return false;
                }
                gridBuf = unpacked.data();
                gridBufSize = unpacked.size();
            } else if (m.codec == 2u) {
                unpacked.resize(static_cast<size_t>(m.gridSize));
                if (!BloscDecompress(src, static_cast<size_t>(m.fileSize), unpacked.data(),
                                     unpacked.size())) {
                    return false;
                }
                gridBuf = unpacked.data();
                gridBufSize = unpacked.size();
            }
            ExtractedGrid eg;
            if (ParseSingleNanoVdbGrid(gridBuf, gridBufSize, &eg)) {
                if (eg.name.empty() && !m.name.empty()) {
                    eg.name = m.name;
                    eg.kind = ClassifyChannelName(eg.name, eg.isVec3);
                }
                extracted.push_back(std::move(eg));
            }
        }
        return PackExtractedGridsToHostVolume(extracted, outGrid);
    }

    if (magic == kNanoVdbMagicGrid || magic == 0x4E616E6F56444230ULL) {
        // Check standard NanoVDB0 concatenated grid buffer(s) first
        if (bytes.size() >= kNanoGridDataSize + kNanoTreeDataSize && magic == kNanoVdbMagicGrid) {
            uint64_t firstGridSize = 0ULL;
            std::memcpy(&firstGridSize, bytes.data() + 32u, 8u);
            if (firstGridSize >= kNanoGridDataSize + kNanoTreeDataSize &&
                firstGridSize <= bytes.size()) {
                size_t cursor = 0u;
                while (cursor + kNanoGridDataSize + kNanoTreeDataSize <= bytes.size()) {
                    uint64_t curMagic = 0ULL;
                    uint64_t curSize = 0ULL;
                    std::memcpy(&curMagic, bytes.data() + cursor, 8u);
                    std::memcpy(&curSize, bytes.data() + cursor + 32u, 8u);
                    if (curMagic != kNanoVdbMagicGrid ||
                        curSize < kNanoGridDataSize + kNanoTreeDataSize ||
                        cursor + curSize > bytes.size()) {
                        break;
                    }
                    ExtractedGrid eg;
                    if (ParseSingleNanoVdbGrid(bytes.data() + cursor, static_cast<size_t>(curSize),
                                               &eg)) {
                        extracted.push_back(std::move(eg));
                    }
                    cursor += static_cast<size_t>(curSize);
                }
                if (!extracted.empty() && PackExtractedGridsToHostVolume(extracted, outGrid)) {
                    return true;
                }
            }
        }

        // Legacy fallback: simple dense uncompressed test .nvdb (magic + dims[3] + bbox[6] +
        // floats)
        if (bytes.size() >= 44u) {
            uint32_t dims[3]{};
            float bbox[6]{};
            std::memcpy(dims, bytes.data() + 8u, 12u);
            std::memcpy(bbox, bytes.data() + 20u, 24u);
            if (dims[0] > 0u && dims[0] <= 2048u && dims[1] > 0u && dims[1] <= 2048u &&
                dims[2] > 0u && dims[2] <= 2048u) {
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
    }

    return false;
}

std::vector<uint8_t> BuildSingleNanoVdbBuffer(const HostVolumeGrid& grid,
                                              const WriteChannelSpec& ch, uint32_t gridIndex,
                                              uint32_t gridCount, const float idxToWorld[12],
                                              uint64_t* outVoxelCount, int32_t outIndexBBox[6],
                                              uint32_t outNodeCounts[4]) {
    auto uppers = BuildSparse543Hierarchy(grid, ch);

    std::vector<const BuiltVdbUpper*> upperList;
    std::vector<const BuiltVdbLower*> lowerList;
    std::vector<const BuiltVdbLeaf*> leafList;
    std::unordered_map<const BuiltVdbUpper*, size_t> upperIdxMap;
    std::unordered_map<const BuiltVdbLower*, size_t> lowerIdxMap;
    std::unordered_map<const BuiltVdbLeaf*, size_t> leafIdxMap;

    int32_t bMin[3] = {0, 0, 0};
    int32_t bMax[3] = {static_cast<int32_t>(grid.nx) - 1, static_cast<int32_t>(grid.ny) - 1,
                       static_cast<int32_t>(grid.nz) - 1};
    uint64_t activeVoxels = 0ULL;

    for (const auto& [uk, up] : uppers) {
        (void)uk;
        upperIdxMap[&up] = upperList.size();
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

    const size_t entrySize = ch.isVec3 ? 16u : 8u;
    const size_t rootHeaderSize = ch.isVec3 ? 96u : 64u;
    const size_t rootTileSize = 32u;
    const size_t rootSize = AlignUp32(rootHeaderSize + upperList.size() * rootTileSize);

    const size_t upperHeaderSize = 24u + 8u + 4096u + 4096u + 32u;
    const size_t upperStride = AlignUp32(upperHeaderSize + 32768u * entrySize);

    const size_t lowerHeaderSize = 24u + 8u + 512u + 512u + 32u;
    const size_t lowerStride = AlignUp32(lowerHeaderSize + 4096u * entrySize);

    const size_t leafStride = ch.isVec3 ? 6272u : 2144u;
    const size_t leafValsOff = ch.isVec3 ? 112u : 96u;

    // Offsets relative to TreeData (byte 672)
    const uint64_t offRoot = kNanoTreeDataSize;
    const uint64_t offUpper = offRoot + rootSize;
    const uint64_t offLower = offUpper + static_cast<uint64_t>(upperList.size()) * upperStride;
    const uint64_t offLeaf = offLower + static_cast<uint64_t>(lowerList.size()) * lowerStride;
    const uint64_t totalSize =
        kNanoGridDataSize + offLeaf + static_cast<uint64_t>(leafList.size()) * leafStride;

    std::vector<uint8_t> buf(static_cast<size_t>(totalSize), 0u);

    // 1. GridData (672 bytes)
    const uint32_t version = (32u << 21u) | (6u << 10u);
    std::memcpy(buf.data() + 0u, &kNanoVdbMagicGrid, 8u);
    std::memcpy(buf.data() + 16u, &version, 4u);
    std::memcpy(buf.data() + 24u, &gridIndex, 4u);
    std::memcpy(buf.data() + 28u, &gridCount, 4u);
    std::memcpy(buf.data() + 32u, &totalSize, 8u);
    std::strncpy(reinterpret_cast<char*>(buf.data() + 40u), ch.name.c_str(), 255u);

    float invIdxToWorld[12]{};
    InvertAffine3x4(idxToWorld, invIdxToWorld);
    float matF[9] = {idxToWorld[0], idxToWorld[1], idxToWorld[2], idxToWorld[4], idxToWorld[5],
                     idxToWorld[6], idxToWorld[8], idxToWorld[9], idxToWorld[10]};
    float invF[9] = {invIdxToWorld[0], invIdxToWorld[1], invIdxToWorld[2],
                     invIdxToWorld[4], invIdxToWorld[5], invIdxToWorld[6],
                     invIdxToWorld[8], invIdxToWorld[9], invIdxToWorld[10]};
    float vecF[3] = {idxToWorld[3], idxToWorld[7], idxToWorld[11]};
    double matD[9]{};
    double invD[9]{};
    double vecD[3]{};
    for (int k = 0; k < 9; ++k) {
        matD[k] = static_cast<double>(matF[k]);
        invD[k] = static_cast<double>(invF[k]);
    }
    for (int k = 0; k < 3; ++k)
        vecD[k] = static_cast<double>(vecF[k]);

    std::memcpy(buf.data() + 296u, matF, sizeof(matF));
    std::memcpy(buf.data() + 332u, invF, sizeof(invF));
    std::memcpy(buf.data() + 368u, vecF, sizeof(vecF));
    std::memcpy(buf.data() + 384u, matD, sizeof(matD));
    std::memcpy(buf.data() + 456u, invD, sizeof(invD));
    std::memcpy(buf.data() + 528u, vecD, sizeof(vecD));

    Point3f wMin = TransformPoint3x4(idxToWorld, Point3f(-0.5f, -0.5f, -0.5f));
    Point3f wMax = TransformPoint3x4(idxToWorld, Point3f(static_cast<float>(grid.nx) - 0.5f,
                                                         static_cast<float>(grid.ny) - 0.5f,
                                                         static_cast<float>(grid.nz) - 0.5f));
    double worldBBox[6] = {std::min(wMin.x, wMax.x), std::min(wMin.y, wMax.y),
                           std::min(wMin.z, wMax.z), std::max(wMin.x, wMax.x),
                           std::max(wMin.y, wMax.y), std::max(wMin.z, wMax.z)};
    double voxSize[3] = {
        std::sqrt(matD[0] * matD[0] + matD[3] * matD[3] + matD[6] * matD[6]),
        std::sqrt(matD[1] * matD[1] + matD[4] * matD[4] + matD[7] * matD[7]),
        std::sqrt(matD[2] * matD[2] + matD[5] * matD[5] + matD[8] * matD[8]),
    };
    const uint32_t gridClass = 2u; // FogVolume
    const uint32_t gridType = ch.isVec3 ? kNanoGridTypeVec3f : kNanoGridTypeFloat;
    std::memcpy(buf.data() + 560u, worldBBox, sizeof(worldBBox));
    std::memcpy(buf.data() + 608u, voxSize, sizeof(voxSize));
    std::memcpy(buf.data() + 632u, &gridClass, 4u);
    std::memcpy(buf.data() + 636u, &gridType, 4u);

    // 2. TreeData (64 bytes at offset 672)
    uint8_t* treePtr = buf.data() + kNanoGridDataSize;
    uint64_t nodeOffsets[4] = {offLeaf, offLower, offUpper, offRoot};
    uint32_t nodeCounts[3] = {static_cast<uint32_t>(leafList.size()),
                              static_cast<uint32_t>(lowerList.size()),
                              static_cast<uint32_t>(upperList.size())};
    std::memcpy(treePtr + 0u, nodeOffsets, sizeof(nodeOffsets));
    std::memcpy(treePtr + 32u, nodeCounts, sizeof(nodeCounts));
    std::memcpy(treePtr + 56u, &activeVoxels, 8u);

    // 3. RootData
    uint8_t* rootPtr = treePtr + offRoot;
    int32_t rootBBox[6] = {bMin[0], bMin[1], bMin[2], bMax[0], bMax[1], bMax[2]};
    const uint32_t rootTableSize = static_cast<uint32_t>(upperList.size());
    std::memcpy(rootPtr + 0u, rootBBox, sizeof(rootBBox));
    std::memcpy(rootPtr + 24u, &rootTableSize, 4u);
    for (size_t ui = 0u; ui < upperList.size(); ++ui) {
        const BuiltVdbUpper* up = upperList[ui];
        uint8_t* tilePtr = rootPtr + rootHeaderSize + ui * rootTileSize;
        uint64_t key = NanoCoordToKey(up->ox, up->oy, up->oz);
        int64_t childOff = static_cast<int64_t>((offUpper + ui * upperStride) - offRoot);
        std::memcpy(tilePtr + 0u, &key, 8u);
        std::memcpy(tilePtr + 8u, &childOff, 8u);
    }

    // 4. Upper InternalNode<5>
    for (size_t ui = 0u; ui < upperList.size(); ++ui) {
        const BuiltVdbUpper* up = upperList[ui];
        const size_t myOff = static_cast<size_t>(offUpper) + ui * upperStride;
        uint8_t* upPtr = treePtr + myOff;
        int32_t uBBox[6] = {up->ox, up->oy, up->oz, up->ox + 4095, up->oy + 4095, up->oz + 4095};
        std::memcpy(upPtr + 0u, uBBox, sizeof(uBBox));
        std::memcpy(upPtr + 32u + 4096u, up->childMask, 4096u);
        uint8_t* tablePtr = upPtr + upperHeaderSize;
        for (const auto& [lIdx, lo] : up->lowers) {
            size_t li = lowerIdxMap[&lo];
            int64_t childOff = static_cast<int64_t>((offLower + li * lowerStride) - myOff);
            std::memcpy(tablePtr + lIdx * entrySize, &childOff, 8u);
        }
    }

    // 5. Lower InternalNode<4>
    for (size_t li = 0u; li < lowerList.size(); ++li) {
        const BuiltVdbLower* lo = lowerList[li];
        const size_t myOff = static_cast<size_t>(offLower) + li * lowerStride;
        uint8_t* loPtr = treePtr + myOff;
        int32_t lBBox[6] = {lo->ox, lo->oy, lo->oz, lo->ox + 127, lo->oy + 127, lo->oz + 127};
        std::memcpy(loPtr + 0u, lBBox, sizeof(lBBox));
        std::memcpy(loPtr + 32u + 512u, lo->childMask, 512u);
        uint8_t* tablePtr = loPtr + lowerHeaderSize;
        for (const auto& [fIdx, lf] : lo->leaves) {
            size_t fi = leafIdxMap[&lf];
            int64_t childOff = static_cast<int64_t>((offLeaf + fi * leafStride) - myOff);
            std::memcpy(tablePtr + fIdx * entrySize, &childOff, 8u);
        }
    }

    // 6. LeafNode<3>
    for (size_t fi = 0u; fi < leafList.size(); ++fi) {
        const BuiltVdbLeaf* lf = leafList[fi];
        uint8_t* lp = treePtr + offLeaf + fi * leafStride;
        int32_t lOrigin[3] = {lf->ox, lf->oy, lf->oz};
        uint8_t dif[3] = {7u, 7u, 7u};
        std::memcpy(lp + 0u, lOrigin, 12u);
        std::memcpy(lp + 12u, dif, 3u);
        std::memcpy(lp + 16u, lf->mask, 64u);
        std::memcpy(lp + leafValsOff, lf->vals.data(), lf->vals.size() * sizeof(float));
    }

    if (outVoxelCount != nullptr) *outVoxelCount = activeVoxels;
    if (outIndexBBox != nullptr) std::memcpy(outIndexBBox, rootBBox, sizeof(rootBBox));
    if (outNodeCounts != nullptr) {
        outNodeCounts[0] = nodeCounts[0];
        outNodeCounts[1] = nodeCounts[1];
        outNodeCounts[2] = nodeCounts[2];
        outNodeCounts[3] = 1u;
    }
    return buf;
}

bool SaveNanoVdbFileImpl(const std::string& path, const HostVolumeGrid& grid, bool compressZip) {
    const size_t total = static_cast<size_t>(grid.nx) * grid.ny * grid.nz;
    if (grid.nx == 0u || grid.ny == 0u || grid.nz == 0u || grid.density.size() != total) {
        return false;
    }

    std::vector<WriteChannelSpec> chans = CollectWriteChannels(grid);
    if (chans.empty()) return false;

    float idxToWorld[12]{};
    ComputeGridIndexToWorld(grid, idxToWorld);

    const uint32_t gridCount = static_cast<uint32_t>(chans.size());
    std::vector<std::vector<uint8_t>> rawBuffers;
    std::vector<uint64_t> voxelCounts(gridCount, 0ULL);
    std::vector<std::array<int32_t, 6>> indexBBoxes(gridCount);
    std::vector<std::array<uint32_t, 4>> nodeCounts(gridCount);
    rawBuffers.reserve(gridCount);

    for (uint32_t i = 0u; i < gridCount; ++i) {
        rawBuffers.push_back(BuildSingleNanoVdbBuffer(grid, chans[i], i, gridCount, idxToWorld,
                                                      &voxelCounts[i], indexBBoxes[i].data(),
                                                      nodeCounts[i].data()));
    }

    ByteWriter w;
    if (!compressZip) {
        for (const auto& b : rawBuffers) {
            w.WriteBytes(b.data(), b.size());
        }
    } else {
        const uint32_t version = (32u << 21u) | (6u << 10u);
        const uint16_t gc16 = static_cast<uint16_t>(gridCount);
        const uint16_t codecZip = 1u;
        w.Write(kNanoVdbMagicFile);
        w.Write(version);
        w.Write(gc16);
        w.Write(codecZip);

        std::vector<std::vector<uint8_t>> compBuffers(gridCount);
        for (uint32_t i = 0u; i < gridCount; ++i) {
            if (!ZlibCompress(rawBuffers[i].data(), rawBuffers[i].size(), &compBuffers[i])) {
                return false;
            }
            const uint64_t gSize = rawBuffers[i].size();
            const uint64_t fSize = compBuffers[i].size();
            const uint64_t nameKey = 0ULL;
            const uint32_t gType = chans[i].isVec3 ? kNanoGridTypeVec3f : kNanoGridTypeFloat;
            const uint32_t gClass = 2u;
            double wBBox[6]{};
            double voxSize[3]{};
            std::memcpy(wBBox, rawBuffers[i].data() + 560u, sizeof(wBBox));
            std::memcpy(voxSize, rawBuffers[i].data() + 608u, sizeof(voxSize));
            const uint32_t nameSize = static_cast<uint32_t>(chans[i].name.size());
            const uint32_t tCount[3] = {0u, 0u, 0u};
            const uint16_t pad = 0u;
            w.Write(gSize);
            w.Write(fSize);
            w.Write(nameKey);
            w.Write(voxelCounts[i]);
            w.Write(gType);
            w.Write(gClass);
            w.WriteBytes(wBBox, sizeof(wBBox));
            w.WriteBytes(indexBBoxes[i].data(), 24u);
            w.WriteBytes(voxSize, sizeof(voxSize));
            w.Write(nameSize);
            w.WriteBytes(nodeCounts[i].data(), 16u);
            w.WriteBytes(tCount, 12u);
            w.Write(codecZip);
            w.Write(pad);
            w.Write(version);
            w.WriteBytes(chans[i].name.data(), nameSize);
        }
        for (const auto& cb : compBuffers) {
            w.WriteBytes(cb.data(), cb.size());
        }
    }

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) return false;
    out.write(reinterpret_cast<const char*>(w.buf.data()),
              static_cast<std::streamsize>(w.buf.size()));
    return out.good();
}

} // namespace

bool LoadVdbFile(const std::string& path, HostVolumeGrid* outGrid) {
    return LoadVdbFileImpl(path, outGrid);
}

bool SaveVdbFile(const std::string& path, const HostVolumeGrid& grid, bool compressZlib) {
    return SaveVdbFileImpl(path, grid, compressZlib);
}

bool LoadNanoVdbFile(const std::string& path, HostVolumeGrid* outGrid) {
    return LoadNanoVdbFileImpl(path, outGrid);
}

bool SaveNanoVdbFile(const std::string& path, const HostVolumeGrid& grid, bool compressZip) {
    return SaveNanoVdbFileImpl(path, grid, compressZip);
}

} // namespace pbrt
