#pragma once

#include "materials/material.cuh"

#include <string>

namespace pbrt {

bool LoadMaterialXString(const std::string& xmlContent, GpuMaterial* outMat);
bool LoadMaterialXFile(const std::string& path, GpuMaterial* outMat);

} // namespace pbrt
