#pragma once

#include "accel/bvh_common.cuh"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace pbrt {

enum class RayTraceBackend : int {
    kAuto = 0,
    kOptiX = 1,
    kCWBVH8 = 2,
};

inline std::optional<RayTraceBackend> TryParseBackendName(std::string_view name) {
    auto eqCi = [name](const char* lit) {
        size_t i = 0u;
        while (i < name.size() && lit[i] != '\0') {
            char c = name[i];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c != lit[i]) return false;
            ++i;
        }
        return i == name.size() && lit[i] == '\0';
    };
    if (eqCi("auto")) return RayTraceBackend::kAuto;
    if (eqCi("optix")) return RayTraceBackend::kOptiX;
    if (eqCi("cwbvh") || eqCi("cwbvh8")) return RayTraceBackend::kCWBVH8;
    return std::nullopt;
}

inline const char* BackendToName(RayTraceBackend b) {
    switch (b) {
    case RayTraceBackend::kOptiX:
        return "OptiX";
    case RayTraceBackend::kCWBVH8:
        return "CWBVH8";
    default:
        return "Auto";
    }
}

struct BVHStats {
    uint32_t nodeCount = 0;
    uint32_t triCount = 0;
    uint32_t leafCount = 0;
    uint32_t maxDepth = 0;
    double buildTimeMs = 0.0;
};

} // namespace pbrt
