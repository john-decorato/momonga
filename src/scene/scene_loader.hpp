#pragma once

#include "scene/scene.hpp"

#include <string>
#include <vector>

namespace pbrt {

bool LoadSceneFromFile(const std::string& path, SceneData* outScene);
bool AppendSceneFromFile(const std::string& path, SceneData* targetScene);
bool LoadScenesFromFiles(const std::vector<std::string>& paths, SceneData* outScene);

} // namespace pbrt
