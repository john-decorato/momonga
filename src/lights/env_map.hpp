#pragma once

#include "core/device_buffer.cuh"
#include "core/transform.hpp"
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

struct HostInfiniteLight {
    HostEnvMap envMap;
    std::string envMapPath;
    float intensity = 1.0f;
    float rotDeg = 0.0f;
    Vec3f tint{1.0f, 1.0f, 1.0f};
    Vec3f rotEulerDeg{0.0f, 0.0f, 0.0f};
    Mat4f lightToWorld = Mat4f::Identity();
    bool hasMatrix = false;
};

bool LoadEnvMapFromFile(const std::string& path, HostEnvMap* out);

class EnvMapResource {
public:
    EnvMapResource() = default;
    ~EnvMapResource();

    EnvMapResource(const EnvMapResource&) = delete;
    EnvMapResource& operator=(const EnvMapResource&) = delete;

    void BuildAndUpload(const HostEnvMap& env, float intensity = 1.0f, float rotDeg = 0.0f,
                        Vec3f tint = Vec3f(1.0f), const Mat4f* lightToWorld = nullptr);
    void Clear();

    void SetIntensity(float intensity) { intensity_ = intensity; }
    void SetRotationDeg(float rotDeg);

    bool Valid() const { return valid_; }
    float TotalFlux(float sceneRadius) const {
        return valid_ ? (kPi * sceneRadius * sceneRadius * unscaledFluxIntegral_ * intensity_)
                      : 0.0f;
    }
    DeviceEnvMapView View() const;
    GpuInfiniteLight ToGpuInfiniteLight(float selectionPmf, float sceneRadius = 1.0f,
                                        uint32_t flags = kInfLightTexEnv) const;

    const std::vector<AliasEntry>& HostAliasTable() const { return aliasTable_; }
    uint32_t Width() const { return width_; }
    uint32_t Height() const { return height_; }
    uint32_t SampleWidth() const { return sampleW_; }
    uint32_t SampleHeight() const { return sampleH_; }
    size_t VramBytes() const { return vramBytes_; }
    bool UsingHalf4() const { return usingHalf4_; }
    Vec3f EffectiveTint() const { return baseTint_ * intensity_; }
    const float* WorldToLight() const { return worldToLight_; }

private:
    void UpdateWorldToLight();

    cudaArray_t cuArray_ = nullptr;
    cudaTextureObject_t texObj_ = 0;
    DeviceBuffer<AliasEntry> dAliasTable_;
    std::vector<AliasEntry> aliasTable_;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t sampleW_ = 0;
    uint32_t sampleH_ = 0;
    float intensity_ = 1.0f;
    float rotDeg_ = 0.0f;
    Vec3f baseTint_{1.0f, 1.0f, 1.0f};
    Mat4f baseLightToWorld_ = Mat4f::Identity();
    float worldToLight_[12]{
        1.0f, 0.0f, 0.0f, 0.0f, //
        0.0f, 1.0f, 0.0f, 0.0f, //
        0.0f, 0.0f, 1.0f, 0.0f, //
    };
    float unscaledFluxIntegral_ = 0.0f;
    size_t vramBytes_ = 0u;
    bool usingHalf4_ = false;
    bool valid_ = false;
};

} // namespace pbrt
