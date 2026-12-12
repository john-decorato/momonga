#pragma once

#include "scene/scene.hpp"

#include <string>

namespace pbrt {

bool LoadFbxScene(const std::string& path, SceneData* out);

}
