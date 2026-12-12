#pragma once

#include "materials/material.cuh"
#include "scene/procedural_shader.cuh"
#include "scene/texture.hpp"

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace pbrt {

struct SceneData;

struct MaterialDisplacementDesc {
    std::string mapPath;
    float scale = 1.0f;
    float midlevel = 0.0f;
    bool isVector = false;
    bool vectorObjectSpace = false;
    bool valid = false;
};

using MaterialXDisplacement = MaterialDisplacementDesc;

struct MaterialXResult {
    GpuMaterial material{};
    GpuMaterialExt materialExt{};
    std::vector<GpuMaterial> extraMaterials;
    std::vector<GpuMaterialExt> extraMaterialExts;
    MaterialXDisplacement displacement{};
    std::vector<HostTexture> textures;
    std::vector<GpuProceduralNode> proceduralNodes;
    std::vector<GpuColorRampStop> proceduralRampStops;
    std::vector<HostProceduralMaterialBinding> proceduralBindings;
};

using MaterialXLoadResult = MaterialXResult;

enum class MtlxImageUsageHint : uint8_t {
    kColor = 0,
    kData = 1,
    kNormal = 2,
    kOpacity = 3,
    kColorPremultAlpha = 4,
};

struct MtlxCompiledRef {
    int32_t procNodeId = -1;
    int32_t plainTexId = -1;
    bool isPlainImage = false;
    bool isNormalMap = false;
    bool isBumpMap = false;
    bool normalIsWorldSpace = false;
    float normalScale = 1.0f;
    Vec3f constVec{0.0f, 0.0f, 0.0f};
    float constAlpha = 1.0f;
    bool isConstant = false;
    bool valid = false;
};

struct MtlxPortVal {
    bool connected = false;
    MtlxCompiledRef ref{};
    std::string strVal;
    Vec3f vecVal{0.0f, 0.0f, 0.0f};
    float alphaVal = 1.0f;
    bool hasNumeric = false;
    int numComponents = 0;
};

using MtlxPortResolverFn =
    std::function<MtlxPortVal(const std::string& portName, MtlxImageUsageHint hint)>;

MtlxCompiledRef CompileMtlxProceduralNode(
    const std::string& opName, const std::string& valueType, const std::string& outputName,
    const MtlxPortResolverFn& resolvePort, const std::filesystem::path& baseDir,
    SceneTextureCache& texCache, std::vector<HostTexture>* outTextures,
    std::vector<GpuProceduralNode>* outNodes, std::vector<GpuColorRampStop>* outRamps,
    MtlxImageUsageHint usageHint = MtlxImageUsageHint::kColor);

struct MaterialXLibraryEntry {
    std::string name;
    MaterialXResult result{};
};

bool LoadMaterialXString(const std::string& xmlContent, GpuMaterial* outMat,
                         std::vector<GpuMaterial>* outMaterials = nullptr,
                         GpuMaterialExt* outExt = nullptr,
                         MaterialXDisplacement* outDisp = nullptr);

bool LoadMaterialXString(const std::string& xmlContent, MaterialXResult* outResult,
                         const std::string& baseDir = "");
bool LoadMaterialXString(const std::string& xmlContent, MaterialXResult* outResult,
                         const std::string& baseDir, const std::string& targetMaterial);
bool LoadMaterialXFile(const std::string& path, MaterialXResult* outResult);
bool LoadMaterialXFile(const std::string& path, MaterialXResult* outResult,
                       const std::string& targetMaterial);
bool LoadMaterialXLibraryFromString(const std::string& xmlContent,
                                    std::vector<MaterialXLibraryEntry>* outEntries,
                                    const std::string& baseDir = "");
bool LoadMaterialXLibrary(const std::string& path, std::vector<MaterialXLibraryEntry>* outEntries);
uint32_t AppendMaterialXResult(SceneData* scene, const MaterialXResult& mres);

} // namespace pbrt
