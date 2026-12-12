#pragma once

#include "scene/scene.hpp"

#include <string>

namespace pbrt {

bool LoadStlScene(const std::string& path, SceneData* out);

}
