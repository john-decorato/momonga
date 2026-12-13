#pragma once

#include "gpu/pass_resources.cuh"

#include <string>
#include <vector>

namespace pbrt {

struct LpeSpec {
    std::string name;
    std::string expression;
};

bool CompileLpeSet(const std::vector<LpeSpec>& specs,
                   const std::vector<std::string>& lightGroupNames, GpuLpeDfa* outDfa,
                   std::string* outError = nullptr);

std::string CryptoLayerPrefixId(const std::string& layerName);

} // namespace pbrt
