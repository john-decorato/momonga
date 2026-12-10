#pragma once

#include "materials/material.cuh"

#include <string>
#include <vector>

namespace pbrt {

bool LoadMaterialXString(const std::string& xmlContent, GpuMaterial* outMat,
                         std::vector<GpuMaterial>* outMaterials = nullptr,
                         GpuMaterialExt* outExt = nullptr);
bool LoadMaterialXFile(const std::string& path, GpuMaterial* outMat,
                       std::vector<GpuMaterial>* outMaterials = nullptr,
                       GpuMaterialExt* outExt = nullptr);

} // namespace pbrt
