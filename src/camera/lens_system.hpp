#pragma once

#include "camera/lens_presets.hpp"
#include "core/enum_descriptors.hpp"
#include "core/math.cuh"
#include "sampling/alias_table.cuh"
#include "scene/texture.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace pbrt {

inline constexpr std::array<EnumDescriptor<LensPresetId, 1>, 4> kLensPresetDescriptors = {{
    {LensPresetId::kDoubleGauss50mm, "double_gauss_50mm", "Double Gauss 50mm", {"50mm"}},
    {LensPresetId::kWide22mm, "wide_22mm", "Wide 22mm", {"22mm"}},
    {LensPresetId::kTele250mm, "tele_250mm", "Telephoto 250mm", {"250mm"}},
    {LensPresetId::kNone, "none", "None (Pinhole)", {}},
}};

std::optional<uint32_t> TryParseLensPresetName(const std::string& name);

inline constexpr uint32_t kExitPupilZones = 64u;
inline constexpr uint32_t kLensElemFlagStop = 1u << 0u;
inline constexpr uint32_t kLensElemFlagFlat = 1u << 1u;

struct alignas(16) GpuLensElement {
    float curvatureRadiusMm;
    float thicknessMm;
    float ior;
    float semiDiameterMm;
    float abbeVd;
    uint32_t flags;
    float pad0 = 0.0f;
    float pad1 = 0.0f;

    PBRT_HD bool IsFlat() const {
        return (flags & kLensElemFlagFlat) != 0u || fabsf(curvatureRadiusMm) < 1e-4f;
    }
};
static_assert(sizeof(GpuLensElement) == 32, "GpuLensElement must be 32 bytes");
static_assert(alignof(GpuLensElement) == 16, "GpuLensElement must be 16-byte aligned");

struct alignas(16) GpuExitPupilBound {
    float minX;
    float minY;
    float maxX;
    float maxY;
};
static_assert(sizeof(GpuExitPupilBound) == 16, "GpuExitPupilBound must be 16 bytes");
static_assert(alignof(GpuExitPupilBound) == 16, "GpuExitPupilBound must be 16-byte aligned");

struct alignas(16) GpuCameraKeyframe {
    float px;
    float py;
    float pz;
    float time;
    float qx;
    float qy;
    float qz;
    float qw;
};
static_assert(sizeof(GpuCameraKeyframe) == 32, "GpuCameraKeyframe must be 32 bytes");
static_assert(alignof(GpuCameraKeyframe) == 16, "GpuCameraKeyframe must be 16-byte aligned");

struct alignas(16) GpuCameraResources {
    const GpuLensElement* lensElements = nullptr;
    const GpuExitPupilBound* exitPupils = nullptr;
    const AliasEntry* bokehAlias = nullptr;
    const float* bokehMask = nullptr;
    const GpuCameraKeyframe* camKeys = nullptr;
    uint32_t lensElementCount = 0u;
    uint32_t exitPupilZones = 0u;
    uint32_t bokehW = 0u;
    uint32_t bokehH = 0u;
    uint32_t camKeyCount = 0u;
    float lensFilmZMm = 0.0f;
    float lensTotalLenMm = 0.0f;
    float lensStopSemiDiamMm = 0.0f;
    float lensEffFocalMm = 0.0f;
    float exitPupilDiagMm = 0.0f;
    float exitPupilArea0 = 0.0f;
    float pad0 = 0.0f;
    float pad1 = 0.0f;
    float pad2 = 0.0f;
};
static_assert(sizeof(GpuCameraResources) == 96, "GpuCameraResources must be 96 bytes");
static_assert(alignof(GpuCameraResources) == 16, "GpuCameraResources must be 16-byte aligned");

struct LensCardinalPoints {
    float objectPrincipalZMm = 0.0f;
    float objectFocalZMm = 0.0f;
    float imagePrincipalZMm = 0.0f;
    float imageFocalZMm = 0.0f;
    float effFocalLengthMm = 0.0f;
    float infinityBackFocalMm = 0.0f;
    bool valid = false;
};

struct CompiledLensSystem {
    std::vector<GpuLensElement> elements;
    std::vector<GpuExitPupilBound> exitPupils;
    LensCardinalPoints cardinal{};
    uint32_t stopIndex = 0u;
    float physicalStopSemiDiamMm = 0.0f;
    float effectiveStopSemiDiamMm = 0.0f;
    float filmZMm = 0.0f;
    float totalLenMm = 0.0f;
    float halfDiagMm = 0.0f;
    float exitPupilArea0 = 0.0f;
    bool valid = false;

    GpuCameraResources MakeHostResources() const;
};

bool LoadLensPresetElements(LensPresetId presetId, std::vector<LensElement>* out);

bool ParsePbrtLensString(const std::string& text, std::vector<LensElement>* out,
                         bool estimateAbbeIfMissing = false);
bool ParsePbrtLensFile(const std::string& path, std::vector<LensElement>* out,
                       bool estimateAbbeIfMissing = false);

bool ParseZemaxLensString(const std::string& text, std::vector<LensElement>* out,
                          int* outStopIndex = nullptr);
bool ParseZemaxLensFile(const std::string& path, std::vector<LensElement>* out,
                        int* outStopIndex = nullptr);

bool LoadLensElementsAuto(const std::string& lensFileOrPreset, uint32_t fallbackPresetId,
                          std::vector<LensElement>* out, int* outExplicitStop = nullptr);

uint32_t FindLensStopIndex(const std::vector<GpuLensElement>& elements);

LensCardinalPoints ComputeLensCardinalPoints(const std::vector<GpuLensElement>& elements);

float SolveLensFocusZMm(const std::vector<GpuLensElement>& elements, float focalDistanceM,
                        float stopSemiDiamMm, const LensCardinalPoints& cardinal);

void ComputeExitPupilBounds(const std::vector<GpuLensElement>& elements, float filmZMm,
                            float stopSemiDiamMm, float halfDiagMm, uint32_t numZones,
                            std::vector<GpuExitPupilBound>* outBounds);

bool CompileLensSystem(const std::vector<LensElement>& rawElements, float focalDistanceM,
                       float apertureRadiusM, float sensorWidthMm, float aspect,
                       CompiledLensSystem* out, int explicitStopIndex = -1,
                       float explicitHalfDiagMm = 0.0f);

bool BuildBokehApertureData(const HostTexture& tex, std::vector<AliasEntry>* outAlias,
                            std::vector<float>* outMask, uint32_t* outW, uint32_t* outH);

} // namespace pbrt
