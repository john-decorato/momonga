#pragma once

#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "media/medium.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace pbrt {

struct HostVolumeGrid {
    uint32_t nx = 0;
    uint32_t ny = 0;
    uint32_t nz = 0;
    Point3f bMin{0.0f, 0.0f, 0.0f};
    Point3f bMax{1.0f, 1.0f, 1.0f};
    std::vector<float> density;
    std::vector<float> temperature; // Normalized or Kelvin values for blackbody emission
};

HostVolumeGrid MakeProceduralCloudVolume(uint32_t nx, uint32_t ny, uint32_t nz, const Point3f& bMin,
                                         const Point3f& bMax, uint32_t seed = 1337u);

HostVolumeGrid MakeProceduralFireVolume(uint32_t nx, uint32_t ny, uint32_t nz, const Point3f& bMin,
                                        const Point3f& bMax, uint32_t seed = 4242u);

// Supports Mitsuba/PBRT binary .vol grids and uncompressed NanoVDB (.nvdb) dense/float grids.
bool LoadVolumeFile(const std::string& path, HostVolumeGrid* outGrid);

// Saves a HostVolumeGrid in Mitsuba/PBRT binary .vol format (float, 1 channel).
bool SaveVolFile(const std::string& path, const HostVolumeGrid& grid);

class GpuVolumeSet {
public:
    GpuVolumeSet() = default;
    ~GpuVolumeSet();

    GpuVolumeSet(const GpuVolumeSet&) = delete;
    GpuVolumeSet& operator=(const GpuVolumeSet&) = delete;

    // Builds 3D CUDA textures + 16^3 macro-cell majorant grids and populates GPU tex/majorant IDs
    // in outMedia (densityVolIndex / tempVolIndex mapped from volumeIndex order).
    void BuildAndUpload(const std::vector<HostVolumeGrid>& volumes,
                        const std::vector<GpuMedium>& inMedia, std::vector<GpuMedium>* outMedia);
    void Clear();

    const cudaTextureObject_t* DeviceTextures() const { return dTextures_.Data(); }
    const float* DeviceMajorants() const { return dMajorants_.Data(); }
    uint32_t TextureCount() const { return static_cast<uint32_t>(texObjects_.size()); }

private:
    std::vector<cudaArray_t> arrays_;
    std::vector<cudaTextureObject_t> texObjects_;
    DeviceBuffer<cudaTextureObject_t> dTextures_;
    DeviceBuffer<float> dMajorants_;
};

} // namespace pbrt
