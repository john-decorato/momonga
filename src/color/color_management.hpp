#pragma once

#include "color/color_spaces.cuh"
#include "core/enum_descriptors.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace pbrt {

inline constexpr std::array<EnumDescriptor<ColorSpace>, 4u> kColorSpaceDescriptors{{
    {ColorSpace::kLinearSRGB, "srgb", "Linear sRGB", {"linear-srgb", "rec709", "lin_srgb", ""}},
    {ColorSpace::kACEScg, "acescg", "ACEScg", {"aces-cg", "ap1", "", ""}},
    {ColorSpace::kRec2020, "rec2020", "Rec.2020", {"bt2020", "rec-2020", "bt.2020", ""}},
    {ColorSpace::kDisplayP3, "display-p3", "Display P3", {"p3", "displayp3", "display_p3", ""}},
}};

inline constexpr std::array<EnumDescriptor<AgXLook>, 3u> kAgXLookDescriptors{{
    {AgXLook::kNone, "none", "AgX Base", {"base", "default", "", ""}},
    {AgXLook::kPunchy, "punchy", "AgX Punchy", {"", "", "", ""}},
    {AgXLook::kGolden, "golden", "AgX Golden", {"", "", "", ""}},
}};

struct ColorManagementConfig {
    ColorSpace outputColorSpace = ColorSpace::kLinearSRGB;
    AgXLook agxLook = AgXLook::kNone;
    float whiteBalanceTempK = 6500.0f;
    float whiteBalanceTint = 0.0f;
    float contrast = 1.0f;
    float saturation = 1.0f;
    Vec3f lift{0.0f, 0.0f, 0.0f};
    Vec3f gamma{1.0f, 1.0f, 1.0f};
    Vec3f gain{1.0f, 1.0f, 1.0f};
    float hueShiftDeg = 0.0f;
    std::string ocioConfig;
    std::string ocioInputSpace;
    std::string ocioDisplay;
    std::string ocioView;
    std::string ocioLook;
    std::string lutPath;
    float lutIntensity = 1.0f;

    bool HasColorGrade() const;
    bool HasOcio() const;
    bool HasLut() const;
    std::string CacheKey() const;
};

struct BakedColorLut3D {
    uint32_t size = 0u;
    float domainMin = 0.0f;
    float domainMax = 1.0f;
    LutShaperMode shaperMode = LutShaperMode::kLinear;
    LutStage stage = LutStage::kNone;
    std::vector<float> rgbaData;

    bool Valid() const {
        return size >= 2u && stage != LutStage::kNone &&
               rgbaData.size() == static_cast<size_t>(size) * size * size * 4u;
    }
};

// Bake either an OpenColorIO display/view (+ optional look) transform (log2 EV shaper [-10, 6.5],
// kSceneToDisplayOcio) or a standalone 3D LUT file (.cube/.spi3d/.3dl/.clf/.ctf, linear [0, 1],
// kPostTonemapDisplayLut) into a float4 RGBA 3D LUT laid out with R fastest, G middle, B slowest.
bool BakeColorTransformToLut3D(const ColorManagementConfig& cfg, uint32_t lutSize,
                               BakedColorLut3D* outLut, std::string* outErr = nullptr);

// Evaluate the exact OpenColorIO CPUProcessor directly in-place on packed RGB float pixels.
bool ApplyOcioCpuDirect(const ColorManagementConfig& cfg, float* rgbPixels, size_t pixelCount,
                        std::string* outErr = nullptr);

} // namespace pbrt
