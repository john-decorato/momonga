#pragma once

#include "scene/scene.hpp"

#include <string>

namespace pbrt {

bool LoadPbrtScene(const std::string& path, SceneData* out);

} // namespace pbrt
