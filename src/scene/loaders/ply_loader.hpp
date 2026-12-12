#pragma once

#include "core/transform.hpp"
#include "scene/scene.hpp"

#include <cstdint>
#include <string>

namespace pbrt {

bool LoadPlyMesh(const std::string& path, const Mat4f& xform, uint32_t matId, const Vec3f& emission,
                 SceneData* out, bool flipWinding = false, bool reverseNormals = false,
                 bool smoothNormals = false, float pointRadius = 0.01f);

} // namespace pbrt
