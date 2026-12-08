#pragma once

#include "core/math.cuh"

#include <cstdint>
#include <string>

namespace pbrt {

enum class LensPresetId : uint32_t {
    kNone = 0u,
    kDoubleGauss50mm = 1u,
    kWide22mm = 2u,
    kTele250mm = 3u,
};

struct LensElement {
    float curvatureRadiusMm; // 0.0f denotes flat aperture stop / plane; >0 convex toward +z scene
    float thicknessMm;       // axial distance to next element (or film for last element)
    float ior;               // medium index behind this surface (-z / toward film)
    float semiDiameterMm;    // aperture half-height in mm
    float abbeVd;            // Abbe number Vd for lens spectral dispersion (0 = achromatic/air)
};

inline constexpr uint32_t kMaxLensElements = 7u;

PBRT_HD uint32_t GetLensElementCount(uint32_t presetId) {
    switch (presetId) {
    case 1u:
        return 7u;
    case 2u:
        return 6u;
    case 3u:
        return 5u;
    default:
        return 0u;
    }
}

PBRT_HD float GetLensFocalLengthMm(uint32_t presetId) {
    switch (presetId) {
    case 1u:
        return 50.0f;
    case 2u:
        return 22.0f;
    case 3u:
        return 250.0f;
    default:
        return 50.0f;
    }
}

PBRT_HD LensElement GetLensElement(uint32_t presetId, uint32_t idx) {
    if (presetId == 1u) {
        switch (idx) {
        case 0u:
            return {166.4f, 4.5f, 1.670f, 17.5f, 47.2f};
        case 1u:
            return {448.0f, 0.5f, 1.0f, 17.5f, 0.0f};
        case 2u:
            return {121.6f, 5.5f, 1.670f, 14.5f, 47.2f};
        case 3u:
            return {-153.6f, 3.0f, 1.0f, 14.5f, 0.0f};
        case 4u:
            return {0.0f, 8.0f, 1.0f, 11.0f, 0.0f};
        case 5u:
            return {240.0f, 6.0f, 1.620f, 15.0f, 36.4f};
        case 6u:
            return {-176.0f, 46.0f, 1.0f, 15.0f, 0.0f};
        default:
            break;
        }
    } else if (presetId == 2u) {
        switch (idx) {
        case 0u:
            return {-35.0f, 2.5f, 1.517f, 20.0f, 64.2f};
        case 1u:
            return {26.0f, 4.0f, 1.0f, 16.5f, 0.0f};
        case 2u:
            return {24.0f, 5.0f, 1.658f, 13.5f, 50.9f};
        case 3u:
            return {0.0f, 3.5f, 1.0f, 9.5f, 0.0f};
        case 4u:
            return {32.0f, 4.0f, 1.720f, 12.0f, 29.3f};
        case 5u:
            return {-26.0f, 22.0f, 1.0f, 13.0f, 0.0f};
        default:
            break;
        }
    } else if (presetId == 3u) {
        switch (idx) {
        case 0u:
            return {110.0f, 8.5f, 1.517f, 28.0f, 64.2f};
        case 1u:
            return {-125.0f, 3.5f, 1.673f, 27.5f, 32.2f};
        case 2u:
            return {380.0f, 25.0f, 1.0f, 24.0f, 0.0f};
        case 3u:
            return {0.0f, 15.0f, 1.0f, 14.0f, 0.0f};
        case 4u:
            return {-85.0f, 125.0f, 1.0f, 16.0f, 0.0f};
        default:
            break;
        }
    }
    return LensElement{0.0f, 0.0f, 1.0f, 10.0f, 0.0f};
}

inline uint32_t ParseLensPresetName(const std::string& name) {
    if (name == "double_gauss_50mm" || name == "50mm") return 1u;
    if (name == "wide_22mm" || name == "22mm") return 2u;
    if (name == "tele_250mm" || name == "250mm") return 3u;
    return 0u;
}

} // namespace pbrt
