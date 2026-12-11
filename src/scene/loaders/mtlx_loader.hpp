#pragma once

#include "materials/material.cuh"

#include <string>
#include <vector>

namespace pbrt {

struct SceneData;

struct MaterialXDisplacement {
    std::string mapPath;
    float scale = 1.0f;
    float midlevel = 0.0f;
    bool isVector = false;
    bool vectorObjectSpace = false;
    bool valid = false;
};

struct MaterialXResult {
    GpuMaterial material{};
    GpuMaterialExt materialExt{};
    std::vector<GpuMaterial> extraMaterials;
    MaterialXDisplacement displacement{};
};

bool LoadMaterialXString(const std::string& xmlContent, GpuMaterial* outMat,
                         std::vector<GpuMaterial>* outMaterials = nullptr,
                         GpuMaterialExt* outExt = nullptr,
                         MaterialXDisplacement* outDisp = nullptr);
bool LoadMaterialXFile(const std::string& path, GpuMaterial* outMat,
                       std::vector<GpuMaterial>* outMaterials = nullptr,
                       GpuMaterialExt* outExt = nullptr, MaterialXDisplacement* outDisp = nullptr);

bool LoadMaterialXString(const std::string& xmlContent, MaterialXResult* outResult);
bool LoadMaterialXFile(const std::string& path, MaterialXResult* outResult);
uint32_t AppendMaterialXResult(SceneData* scene, const MaterialXResult& mres);

} // namespace pbrt
