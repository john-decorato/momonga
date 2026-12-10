#pragma once

#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "media/medium.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace pbrt {

struct HostVolumeGrid {
    uint32_t nx = 0u;
    uint32_t ny = 0u;
    uint32_t nz = 0u;
    Point3f bMin{0.0f, 0.0f, 0.0f};
    Point3f bMax{1.0f, 1.0f, 1.0f};
    std::vector<float> density;
    std::vector<float> temperature; // Normalized or Kelvin values for blackbody emission
    std::vector<float> albedo;      // Optional 3 * nx * ny * nz RGB spatially varying albedo
    std::vector<float> velocity;    // Optional 3 * nx * ny * nz XYZ velocity field
    std::vector<float> gGrid;       // Optional nx * ny * nz spatially varying phase g
    float worldFromVolume[12] = {
        1.0f, 0.0f, 0.0f, 0.0f, //
        0.0f, 1.0f, 0.0f, 0.0f, //
        0.0f, 0.0f, 1.0f, 0.0f,
    };
    bool useFp16 = true;
    bool sparse = true;

    bool HasNonIdentityTransform() const;
};

struct HostSparseVolumeData {
    std::vector<GpuSparseVolumeDesc> descs;
    std::vector<int32_t> brickTables;
    std::vector<uint16_t> brickPool;
    std::vector<float> majorants;
    std::vector<float> maxAlbedoScales;
    uint32_t allocatedBricks = 0u;
    uint32_t totalBricks = 0u;
};

GpuMediumTransform MakeGpuMediumTransformFrom3x4(const float localToWorld[12]);

HostVolumeGrid MakeProceduralCloudVolume(uint32_t nx, uint32_t ny, uint32_t nz, const Point3f& bMin,
                                         const Point3f& bMax, uint32_t seed = 1337u);

HostVolumeGrid MakeProceduralFireVolume(uint32_t nx, uint32_t ny, uint32_t nz, const Point3f& bMin,
                                        const Point3f& bMax, uint32_t seed = 4242u);

// Real ASWF OpenVDB (.vdb), standard sparse NanoVDB (.nvdb), and multi-channel Mitsuba/PBRT (.vol)
bool LoadVdbFile(const std::string& path, HostVolumeGrid* outGrid);
bool SaveVdbFile(const std::string& path, const HostVolumeGrid& grid, bool compressZlib = true);

bool LoadNanoVdbFile(const std::string& path, HostVolumeGrid* outGrid);
bool SaveNanoVdbFile(const std::string& path, const HostVolumeGrid& grid, bool compressZip = false);

bool LoadVolFile(const std::string& path, HostVolumeGrid* outGrid);
bool SaveVolFile(const std::string& path, const HostVolumeGrid& grid, int32_t encoding = 1);

bool LoadVolumeFile(const std::string& path, HostVolumeGrid* outGrid);

// Pure-host sparse 9x9x9 FP16 brick + 2-level majorant builder (shared by GpuVolumeSet & tests)
void BuildHostSparseVolumes(const std::vector<HostVolumeGrid>& volumes,
                            HostSparseVolumeData* outData);

class GpuVolumeSet {
public:
    GpuVolumeSet() = default;
    ~GpuVolumeSet();

    GpuVolumeSet(const GpuVolumeSet&) = delete;
    GpuVolumeSet& operator=(const GpuVolumeSet&) = delete;

    // Builds sparse 9x9x9 FP16 bricks, 2-level (4^3 + 16^3) majorants, and affine transforms.
    void BuildAndUpload(const std::vector<HostVolumeGrid>& volumes,
                        const std::vector<GpuMedium>& inMedia,
                        const std::vector<GpuMediumTransform>& inTransforms,
                        std::vector<GpuMedium>* outMedia, int32_t cameraMediumId = -1,
                        bool hasInterfaceMaterials = false, bool hasMeshBoundedMedia = false);
    void Clear();

    const GpuVolumeResources* DeviceVolumeResources() const { return dVolumeRes_.Data(); }
    const GpuSparseVolumeDesc* DeviceSparseVolumes() const { return dSparseDescs_.Data(); }
    uint32_t SparseVolumeCount() const { return sparseVolumeCount_; }
    const int32_t* DeviceBrickTables() const { return dBrickTables_.Data(); }
    const uint16_t* DeviceBrickPool() const { return dBrickPool_.Data(); }
    const GpuMediumTransform* DeviceTransforms() const { return dTransforms_.Data(); }
    uint32_t TransformCount() const { return transformCount_; }
    const float* DeviceMajorants() const { return dMajorants_.Data(); }
    uint32_t EmissiveCellCount() const { return emissiveCellCount_; }
    float EmissiveTotalPower() const { return emissiveTotalPower_; }
    uint32_t AllocatedBrickCount() const { return allocatedBricks_; }
    uint32_t TotalBrickCount() const { return totalBricks_; }
    size_t GpuMemoryBytes() const { return gpuMemoryBytes_; }

private:
    DeviceBuffer<GpuSparseVolumeDesc> dSparseDescs_;
    DeviceBuffer<int32_t> dBrickTables_;
    DeviceBuffer<uint16_t> dBrickPool_;
    DeviceBuffer<GpuMediumTransform> dTransforms_;
    DeviceBuffer<float> dMajorants_;
    DeviceBuffer<GpuEmissiveVolCell> dEmissiveCells_;
    DeviceBuffer<AliasEntry> dEmissiveAlias_;
    DeviceBuffer<GpuVolumeResources> dVolumeRes_;
    uint32_t sparseVolumeCount_ = 0u;
    uint32_t transformCount_ = 0u;
    uint32_t emissiveCellCount_ = 0u;
    float emissiveTotalPower_ = 0.0f;
    uint32_t allocatedBricks_ = 0u;
    uint32_t totalBricks_ = 0u;
    size_t gpuMemoryBytes_ = 0u;
};

} // namespace pbrt
