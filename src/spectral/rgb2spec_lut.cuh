#pragma once

#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kRgb2SpecRes = 16u;
inline constexpr uint32_t kRgb2SpecLutFloats = 36864u;
inline constexpr float kRgb2SpecBMin = 0.015000f;
inline constexpr float kRgb2SpecBMax = 0.998000f;

extern const float kRgb2SpecLutHost[kRgb2SpecLutFloats];

} // namespace pbrt
