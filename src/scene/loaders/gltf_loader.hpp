#pragma once

#include "scene/scene.hpp"
#include "scene/scene_loader.hpp"

#include <string>

namespace pbrt {

bool LoadGltfScene(const std::string& path, SceneData* out, const SceneLoaderOptions& opts = {});

} // namespace pbrt
