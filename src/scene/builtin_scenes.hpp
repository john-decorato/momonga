#pragma once

#include "scene/scene.hpp"

#include <string>

namespace pbrt {

enum class BuiltinSceneId {
    kCornell = 0,
    kMaterials = 1,
    kManyLights = 2,
    kVolumes = 3,
    kShowcase = 4,
};

SceneData CreateBuiltinScene(BuiltinSceneId id);
BuiltinSceneId ParseSceneName(const std::string& name);
const char* SceneIdToName(BuiltinSceneId id);

} // namespace pbrt
