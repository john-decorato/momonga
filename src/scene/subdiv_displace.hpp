#pragma once

#include "accel/embree_bvh_builder.hpp"
#include "scene/texture.hpp"

#include <cstdint>

namespace pbrt {

// Performs `levels` iterations of Loop triangle subdivision over a HostTriangleMesh.
HostTriangleMesh SubdivideLoopMesh(const HostTriangleMesh& in, uint32_t levels = 1u);

// Displaces mesh vertices along interpolated smooth normals according to a height map
// (sampled bilinearly using per-vertex UVs), then recomputes face & vertex normals.
void DisplaceMeshHeight(HostTriangleMesh* mesh, const HostTexture& heightMap, float scale,
                        float midlevel = 0.5f);

} // namespace pbrt
