#pragma once

#include "core/enum_descriptors.hpp"
#include "scene/scene.hpp"

#include <array>
#include <optional>
#include <string>

namespace pbrt {

enum class BuiltinSceneId {
    kCornell = 0,
    kMaterials = 1,
    kManyLights = 2,
    kVolumes = 3,
    kShowcase = 4,
};

inline constexpr std::array<EnumDescriptor<BuiltinSceneId, 2>, 5> kBuiltinSceneDescriptors = {{
    {BuiltinSceneId::kCornell, "cornell", "Cornell Box", {}},
    {BuiltinSceneId::kMaterials, "materials", "Material Showcase", {"material"}},
    {BuiltinSceneId::kManyLights, "many_lights", "Many Lights (64)", {"manylights"}},
    {BuiltinSceneId::kVolumes, "volumes", "Volumes & Fire", {"volume"}},
    {BuiltinSceneId::kShowcase, "showcase", "Full Feature Showcase", {}},
}};

SceneData CreateBuiltinScene(BuiltinSceneId id);
std::optional<BuiltinSceneId> TryParseSceneName(const std::string& name);
const char* SceneIdToName(BuiltinSceneId id);

} // namespace pbrt
