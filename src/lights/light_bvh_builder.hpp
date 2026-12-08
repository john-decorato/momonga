#pragma once

#include "core/device_buffer.cuh"
#include "lights/light_bvh.cuh"

#include <vector>

namespace pbrt {

struct LightBVHBuildResult {
    std::vector<LightBVHNode> nodes;
    std::vector<GpuAreaLight> lights;
    float totalPower = 0.0f;
    uint32_t maxDepth = 0;
};

LightBVHBuildResult BuildLightBVH(std::vector<GpuAreaLight> lights);

class LightBVHResource {
public:
    void BuildAndUpload(std::vector<GpuAreaLight> lights);
    void UploadPrebuilt(LightBVHBuildResult&& built);

    const LightBVHNode* DeviceNodes() const { return dNodes_.Data(); }
    const GpuAreaLight* DeviceLights() const { return dLights_.Data(); }
    uint32_t NodeCount() const { return static_cast<uint32_t>(hostNodes_.size()); }
    uint32_t LightCount() const { return static_cast<uint32_t>(hostLights_.size()); }
    uint32_t MaxDepth() const { return maxDepth_; }
    float TotalPower() const { return totalPower_; }

    const std::vector<LightBVHNode>& HostNodes() const { return hostNodes_; }
    const std::vector<GpuAreaLight>& HostLights() const { return hostLights_; }

private:
    std::vector<LightBVHNode> hostNodes_;
    std::vector<GpuAreaLight> hostLights_;
    DeviceBuffer<LightBVHNode> dNodes_;
    DeviceBuffer<GpuAreaLight> dLights_;
    float totalPower_ = 0.0f;
    uint32_t maxDepth_ = 0;
};

} // namespace pbrt
