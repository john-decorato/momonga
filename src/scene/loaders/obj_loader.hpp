#pragma once

#include "scene/scene.hpp"

#include <string>

namespace pbrt {

bool LoadObjScene(const std::string& path, SceneData* out);

} // namespace pbrt
