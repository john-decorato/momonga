#pragma once

#include "core/device_buffer.cuh"
#include "lights/light_bvh.cuh"
#include "sampling/alias_table.cuh"

#include <cstdint>
#include <vector>

namespace pbrt {

struct HostTexture;

struct LightBVHBuildResult {
    std::vector<LightBVHNode> nodes;
    std::vector<GpuAreaLight> lights;
    std::vector<GpuPunctualLight> punctualLights;
    std::vector<AliasEntry> aliasEntries;
    std::vector<AliasTable2DDesc> aliasDescs;
    std::vector<uint32_t> directionalLightIndices;
    std::vector<float> directionalCdf;
    std::vector<float> directionalPmf;
    float totalPower = 0.0f;
    uint32_t maxDepth = 0;
    bool hasAnalyticLights = false;
};

void BuildAliasTable(const std::vector<float>& weights, std::vector<AliasEntry>* outEntries);

void BuildTexturedAreaLightDists(const std::vector<HostTexture>& textures,
                                 std::vector<GpuAreaLight>* lights,
                                 std::vector<AliasEntry>* outEntries,
                                 std::vector<AliasTable2DDesc>* outDescs);

float ComputePunctualLightPower(const GpuPunctualLight& pl, float sceneRadius = 1.0f);

LightBVHBuildResult BuildLightBVH(std::vector<GpuAreaLight> areaLights,
                                  std::vector<GpuPunctualLight> punctualLights = {},
                                  const std::vector<HostTexture>* textures = nullptr);

class LightBVHResource {
public:
    void BuildAndUpload(std::vector<GpuAreaLight> areaLights,
                        std::vector<GpuPunctualLight> punctualLights = {},
                        const std::vector<HostTexture>* textures = nullptr);
    void Refit(const std::vector<GpuAreaLight>& updatedArea,
               const std::vector<GpuPunctualLight>& updatedPunctual);
    void UploadPrebuilt(LightBVHBuildResult&& built);

    const LightBVHNode* DeviceNodes() const { return dNodes_.Data(); }
    const GpuAreaLight* DeviceLights() const { return dLights_.Data(); }
    const GpuPunctualLight* DevicePunctualLights() const { return dPunctualLights_.Data(); }
    const AliasEntry* DeviceAliasEntries() const { return dAliasEntries_.Data(); }
    const AliasTable2DDesc* DeviceAliasDescs() const { return dAliasDescs_.Data(); }
    const uint32_t* DeviceDirectionalIndices() const { return dDirIndices_.Data(); }
    const float* DeviceDirectionalCdf() const { return dDirCdf_.Data(); }
    const float* DeviceDirectionalPmf() const { return dDirPmf_.Data(); }

    uint32_t NodeCount() const { return static_cast<uint32_t>(hostNodes_.size()); }
    uint32_t LightCount() const { return static_cast<uint32_t>(hostLights_.size()); }
    uint32_t PunctualLightCount() const {
        return static_cast<uint32_t>(hostPunctualLights_.size());
    }
    uint32_t AliasDescCount() const { return static_cast<uint32_t>(hostAliasDescs_.size()); }
    uint32_t DirectionalCount() const { return static_cast<uint32_t>(hostDirIndices_.size()); }
    uint32_t MaxDepth() const { return maxDepth_; }
    float TotalPower() const { return totalPower_; }
    bool HasAnalyticLights() const { return hasAnalyticLights_; }
    float ComputeDirectionalPower(float sceneRadius) const;

    const std::vector<LightBVHNode>& HostNodes() const { return hostNodes_; }
    const std::vector<GpuAreaLight>& HostLights() const { return hostLights_; }
    const std::vector<GpuPunctualLight>& HostPunctualLights() const { return hostPunctualLights_; }
    const std::vector<AliasEntry>& HostAliasEntries() const { return hostAliasEntries_; }
    const std::vector<AliasTable2DDesc>& HostAliasDescs() const { return hostAliasDescs_; }
    const std::vector<uint32_t>& HostDirectionalIndices() const { return hostDirIndices_; }
    const std::vector<float>& HostDirectionalCdf() const { return hostDirCdf_; }
    const std::vector<float>& HostDirectionalPmf() const { return hostDirPmf_; }

private:
    std::vector<LightBVHNode> hostNodes_;
    std::vector<GpuAreaLight> hostLights_;
    std::vector<GpuPunctualLight> hostPunctualLights_;
    std::vector<AliasEntry> hostAliasEntries_;
    std::vector<AliasTable2DDesc> hostAliasDescs_;
    std::vector<uint32_t> hostDirIndices_;
    std::vector<float> hostDirCdf_;
    std::vector<float> hostDirPmf_;

    DeviceBuffer<LightBVHNode> dNodes_;
    DeviceBuffer<GpuAreaLight> dLights_;
    DeviceBuffer<GpuPunctualLight> dPunctualLights_;
    DeviceBuffer<AliasEntry> dAliasEntries_;
    DeviceBuffer<AliasTable2DDesc> dAliasDescs_;
    DeviceBuffer<uint32_t> dDirIndices_;
    DeviceBuffer<float> dDirCdf_;
    DeviceBuffer<float> dDirPmf_;

    float totalPower_ = 0.0f;
    uint32_t maxDepth_ = 0;
    bool hasAnalyticLights_ = false;
};

} // namespace pbrt
