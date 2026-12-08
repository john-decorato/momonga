#pragma once

#include "scene/scene.hpp"

#include <string>

namespace pbrt {

bool LoadUsdFromString(const std::string& content, const std::string& baseDir, SceneData* outScene);
bool LoadUsdScene(const std::string& path, SceneData* outScene);

} // namespace pbrt
