#pragma once

#include "core/device_buffer.cuh"
#include "lights/env_map.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace pbrt {

struct HostEnvMap {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<float> rgbaFloat; // width * height * 4 floats (RGBA linear HDR)
};

bool LoadEnvMapFromFile(const std::string& path, HostEnvMap* out);

class EnvMapResource {
public:
    EnvMapResource() = default;
    ~EnvMapResource();

    EnvMapResource(const EnvMapResource&) = delete;
    EnvMapResource& operator=(const EnvMapResource&) = delete;

    void BuildAndUpload(const HostEnvMap& env, float intensity = 1.0f, float rotDeg = 0.0f);
    void Clear();

    void SetIntensity(float intensity) { intensity_ = intensity; }
    void SetRotationDeg(float rotDeg) { rotRad_ = Radians(rotDeg); }

    bool Valid() const { return valid_; }
    DeviceEnvMapView View() const;

    const std::vector<float>& HostMarginalCdf() const { return marginalCdf_; }
    const std::vector<float>& HostCondCdf() const { return condCdf_; }
    uint32_t Width() const { return width_; }
    uint32_t Height() const { return height_; }

private:
    cudaArray_t cuArray_ = nullptr;
    cudaTextureObject_t texObj_ = 0;
    DeviceBuffer<float> dMarginalCdf_;
    DeviceBuffer<float> dCondCdf_;
    std::vector<float> marginalCdf_;
    std::vector<float> condCdf_;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    float intensity_ = 1.0f;
    float rotRad_ = 0.0f;
    bool valid_ = false;
};

} // namespace pbrt
