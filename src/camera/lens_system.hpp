#pragma once

#include "camera/camera_resources.cuh"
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
