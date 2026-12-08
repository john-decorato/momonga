#include "media/volume_grid.hpp"

#include "core/cuda_check.cuh"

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

cudaTextureObject_t UploadFloat3DTexture(const float* data, uint32_t nx, uint32_t ny, uint32_t nz,
                                         cudaArray_t* outArray) {
    cudaChannelFormatDesc desc = cudaCreateChannelDesc<float>();
    cudaExtent extent = make_cudaExtent(nx, ny, nz);
    cudaArray_t arr = nullptr;
    CUDA_CHECK(cudaMalloc3DArray(&arr, &desc, extent));

    cudaMemcpy3DParms parms{};
    parms.srcPtr =
        make_cudaPitchedPtr(const_cast<float*>(data), static_cast<size_t>(nx) * 4u, nx, ny);
    parms.dstArray = arr;
    parms.extent = extent;
    parms.kind = cudaMemcpyHostToDevice;
    CUDA_CHECK(cudaMemcpy3D(&parms));

    cudaResourceDesc resDesc{};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = arr;

    cudaTextureDesc texDesc{};
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.addressMode[2] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModeLinear;
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = 1;

    cudaTextureObject_t tex = 0;
    CUDA_CHECK(cudaCreateTextureObject(&tex, &resDesc, &texDesc, nullptr));
    *outArray = arr;
    return tex;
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

} // namespace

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

bool SaveVolFile(const std::string& path, const HostVolumeGrid& grid) {
    if (grid.nx == 0u || grid.ny == 0u || grid.nz == 0u ||
        grid.density.size() != static_cast<size_t>(grid.nx) * grid.ny * grid.nz) {
        return false;
    }
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) return false;

    const char magic[4] = {'V', 'O', 'L', '\x03'};
    int32_t encoding = 1; // float32
    int32_t dims[3] = {static_cast<int32_t>(grid.nx), static_cast<int32_t>(grid.ny),
                       static_cast<int32_t>(grid.nz)};
    int32_t channels = 1;
    float bbox[6] = {grid.bMin.x, grid.bMin.y, grid.bMin.z, grid.bMax.x, grid.bMax.y, grid.bMax.z};

    out.write(magic, 4);
    out.write(reinterpret_cast<const char*>(&encoding), 4);
    out.write(reinterpret_cast<const char*>(dims), 12);
    out.write(reinterpret_cast<const char*>(&channels), 4);
    out.write(reinterpret_cast<const char*>(bbox), 24);
    out.write(reinterpret_cast<const char*>(grid.density.data()),
              static_cast<std::streamsize>(grid.density.size() * sizeof(float)));
    return out.good();
}

bool LoadVolumeFile(const std::string& path, HostVolumeGrid* outGrid) {
    if (outGrid == nullptr) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return false;

    std::string ext = LowerExt(path);
    if (ext == ".vol") {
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
        if (!in.good() || encoding != 1 || dims[0] <= 0 || dims[1] <= 0 || dims[2] <= 0 ||
            channels < 1 || channels > 4) {
            return false;
        }
        size_t totalVoxels = static_cast<size_t>(dims[0]) * static_cast<size_t>(dims[1]) *
                             static_cast<size_t>(dims[2]);
        std::vector<float> raw(totalVoxels * static_cast<size_t>(channels));
        in.read(reinterpret_cast<char*>(raw.data()),
                static_cast<std::streamsize>(raw.size() * sizeof(float)));
        if (!in.good()) return false;

        outGrid->nx = static_cast<uint32_t>(dims[0]);
        outGrid->ny = static_cast<uint32_t>(dims[1]);
        outGrid->nz = static_cast<uint32_t>(dims[2]);
        outGrid->bMin = Point3f(bbox[0], bbox[1], bbox[2]);
        outGrid->bMax = Point3f(bbox[3], bbox[4], bbox[5]);
        outGrid->density.resize(totalVoxels);
        outGrid->temperature.clear();
        for (size_t i = 0; i < totalVoxels; ++i) {
            outGrid->density[i] = raw[i * static_cast<size_t>(channels)];
        }
        return true;
    }

    if (ext == ".nvdb") {
        // Basic uncompressed NanoVDB header + dense voxel payload fallback reader
        uint64_t magic = 0ull;
        in.read(reinterpret_cast<char*>(&magic), 8);
        // "NanoVDB0" magic = 0x304244566f6e614EULL or 0x4E616E6F56444230ULL
        if (!in.good() || (magic != 0x304244566f6e614EULL && magic != 0x4E616E6F56444230ULL)) {
            std::fprintf(stderr, "LoadVolumeFile: unsupported NanoVDB header in %s\n",
                         path.c_str());
            return false;
        }
        // Minimal custom uncompressed dense float extension after 8-byte magic if present
        uint32_t dims[3]{};
        float bbox[6]{};
        in.read(reinterpret_cast<char*>(dims), 12);
        in.read(reinterpret_cast<char*>(bbox), 24);
        if (in.good() && dims[0] > 0u && dims[0] <= 2048u && dims[1] > 0u && dims[1] <= 2048u &&
            dims[2] > 0u && dims[2] <= 2048u) {
            size_t totalVoxels = static_cast<size_t>(dims[0]) * dims[1] * dims[2];
            std::vector<float> vals(totalVoxels);
            in.read(reinterpret_cast<char*>(vals.data()),
                    static_cast<std::streamsize>(totalVoxels * sizeof(float)));
            if (in.good()) {
                outGrid->nx = dims[0];
                outGrid->ny = dims[1];
                outGrid->nz = dims[2];
                outGrid->bMin = Point3f(bbox[0], bbox[1], bbox[2]);
                outGrid->bMax = Point3f(bbox[3], bbox[4], bbox[5]);
                outGrid->density = std::move(vals);
                return true;
            }
        }
        std::fprintf(stderr,
                     "LoadVolumeFile: compressed/sparse NanoVDB codec not supported for %s\n",
                     path.c_str());
        return false;
    }

    return false;
}

GpuVolumeSet::~GpuVolumeSet() {
    Clear();
}

void GpuVolumeSet::Clear() {
    for (cudaTextureObject_t tex : texObjects_) {
        if (tex != 0) {
            CUDA_CHECK(cudaDestroyTextureObject(tex));
        }
    }
    texObjects_.clear();
    for (cudaArray_t arr : arrays_) {
        if (arr != nullptr) {
            CUDA_CHECK(cudaFreeArray(arr));
        }
    }
    arrays_.clear();
    dTextures_.Free();
    dMajorants_.Free();
}

void GpuVolumeSet::BuildAndUpload(const std::vector<HostVolumeGrid>& volumes,
                                  const std::vector<GpuMedium>& inMedia,
                                  std::vector<GpuMedium>* outMedia) {
    Clear();
    *outMedia = inMedia;
    if (inMedia.empty()) return;

    std::vector<int32_t> densityTexIds(volumes.size(), -1);
    std::vector<int32_t> tempTexIds(volumes.size(), -1);
    std::vector<uint32_t> majorantOffsets(volumes.size(), 0u);
    std::vector<float> allMajorants;

    for (size_t v = 0; v < volumes.size(); ++v) {
        const HostVolumeGrid& g = volumes[v];
        if (g.nx == 0u || g.ny == 0u || g.nz == 0u || g.density.empty()) continue;

        cudaArray_t dArr = nullptr;
        cudaTextureObject_t dTex = UploadFloat3DTexture(g.density.data(), g.nx, g.ny, g.nz, &dArr);
        arrays_.push_back(dArr);
        densityTexIds[v] = static_cast<int32_t>(texObjects_.size());
        texObjects_.push_back(dTex);

        if (g.temperature.size() == g.density.size()) {
            cudaArray_t tArr = nullptr;
            cudaTextureObject_t tTex =
                UploadFloat3DTexture(g.temperature.data(), g.nx, g.ny, g.nz, &tArr);
            arrays_.push_back(tArr);
            tempTexIds[v] = static_cast<int32_t>(texObjects_.size());
            texObjects_.push_back(tTex);
        }

        majorantOffsets[v] = static_cast<uint32_t>(allMajorants.size());
        size_t base = allMajorants.size();
        allMajorants.resize(base + kMajorantGridVoxels, 0.0f);

        for (uint32_t z = 0u; z < g.nz; ++z) {
            uint32_t cz =
                std::min(kMajorantGridDim - 1u, (z * kMajorantGridDim) / std::max(1u, g.nz));
            for (uint32_t y = 0u; y < g.ny; ++y) {
                uint32_t cy =
                    std::min(kMajorantGridDim - 1u, (y * kMajorantGridDim) / std::max(1u, g.ny));
                for (uint32_t x = 0u; x < g.nx; ++x) {
                    uint32_t cx = std::min(kMajorantGridDim - 1u,
                                           (x * kMajorantGridDim) / std::max(1u, g.nx));
                    float dVal = g.density[(static_cast<size_t>(z) * g.ny + y) * g.nx + x];
                    uint32_t cIdx = (cz * kMajorantGridDim + cy) * kMajorantGridDim + cx;
                    allMajorants[base + cIdx] = std::max(allMajorants[base + cIdx], dVal);
                }
            }
        }
        // Dilate macro-cell maxima by 1 cell in 3x3x3 neighborhood so trilinear filter bleed never
        // crosses into a zero-majorant macro-cell, and add 5% headroom without an artificial 1.05
        // cap.
        std::vector<float> dilated(kMajorantGridVoxels, 0.0f);
        for (uint32_t cz = 0u; cz < kMajorantGridDim; ++cz) {
            for (uint32_t cy = 0u; cy < kMajorantGridDim; ++cy) {
                for (uint32_t cx = 0u; cx < kMajorantGridDim; ++cx) {
                    float mVal = 0.0f;
                    for (int dz = -1; dz <= 1; ++dz) {
                        int nz = static_cast<int>(cz) + dz;
                        if (nz < 0 || nz >= static_cast<int>(kMajorantGridDim)) continue;
                        for (int dy = -1; dy <= 1; ++dy) {
                            int ny = static_cast<int>(cy) + dy;
                            if (ny < 0 || ny >= static_cast<int>(kMajorantGridDim)) continue;
                            for (int dx = -1; dx <= 1; ++dx) {
                                int nx = static_cast<int>(cx) + dx;
                                if (nx < 0 || nx >= static_cast<int>(kMajorantGridDim)) continue;
                                uint32_t nIdx = (static_cast<uint32_t>(nz) * kMajorantGridDim +
                                                 static_cast<uint32_t>(ny)) *
                                                    kMajorantGridDim +
                                                static_cast<uint32_t>(nx);
                                mVal = std::max(mVal, allMajorants[base + nIdx]);
                            }
                        }
                    }
                    uint32_t cIdx = (cz * kMajorantGridDim + cy) * kMajorantGridDim + cx;
                    dilated[cIdx] = (mVal > 0.0f) ? (mVal * 1.05f + 1e-4f) : 0.0f;
                }
            }
        }
        std::copy(dilated.begin(), dilated.end(),
                  allMajorants.begin() + static_cast<std::ptrdiff_t>(base));
    }

    for (GpuMedium& m : *outMedia) {
        if (static_cast<MediumType>(m.type) != MediumType::kHeterogeneousGrid) continue;
        if (m.densityTexId >= 0 && static_cast<size_t>(m.densityTexId) < volumes.size()) {
            size_t volIdx = static_cast<size_t>(m.densityTexId);
            m.bMin = volumes[volIdx].bMin;
            m.bMax = volumes[volIdx].bMax;
            m.isBounded = 1u;
            m.densityTexId = densityTexIds[volIdx];
            m.temperatureTexId = tempTexIds[volIdx];
            m.majorantOffset = majorantOffsets[volIdx];
            float maxSigmaT = MaxComponent((m.sigmaA + m.sigmaS) * m.densityScale);
            m.majorantSigmaT = std::max(1e-4f, maxSigmaT);
            m.gridDim = kMajorantGridDim;
        }
    }

    if (!texObjects_.empty()) {
        dTextures_.Upload(texObjects_);
    }
    if (!allMajorants.empty()) {
        dMajorants_.Upload(allMajorants);
    }
}

} // namespace pbrt
