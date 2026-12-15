#pragma once

#include "camera/lens_presets.hpp"
#include "core/enum_descriptors.hpp"
#include "core/io_utils.hpp"
#include "gpu/wavefront_integrator.hpp"
#include "scene/scene.hpp"
#include "scene/scene_geometry.hpp"
#include "scene/scene_loader.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace pbrt {

struct PixelCoord {
    uint32_t x = 0u;
    uint32_t y = 0u;

    bool operator==(const PixelCoord&) const = default;
};

struct IntrospectionOptions {
    std::optional<std::string> dumpSceneSummaryPath;
    std::optional<PixelCoord> probePixel;
    std::string probeOutPath = "-";

    bool HasAny() const { return dumpSceneSummaryPath.has_value() || probePixel.has_value(); }
    bool DumpToStdout() const {
        return dumpSceneSummaryPath.has_value() && *dumpSceneSummaryPath == "-";
    }
    bool ProbeToStdout() const { return probePixel.has_value() && probeOutPath == "-"; }
};

struct SceneSummaryOptions {
    std::string sourceLabel;
    uint32_t renderWidth = 0u;
    uint32_t renderHeight = 0u;
    std::vector<std::string> loadWarnings;
};

struct PixelProbeJsonMetadata {
    std::string sceneName;
    std::string backendName;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t spp = 0u;
};

namespace detail {

inline bool ParseStrictUint32Digits(const std::string& token, uint32_t* outVal) {
    if (token.empty() || outVal == nullptr) return false;
    for (unsigned char ch : token) {
        if (ch < '0' || ch > '9') return false;
    }
    errno = 0;
    char* endPtr = nullptr;
    const unsigned long long parsed = std::strtoull(token.c_str(), &endPtr, 10);
    if (endPtr == token.c_str() || *endPtr != '\0' || errno == ERANGE ||
        parsed > static_cast<unsigned long long>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    *outVal = static_cast<uint32_t>(parsed);
    return true;
}

inline void AppendJsonQuoted(std::ostringstream& out, const std::string& s) {
    out << '"' << EscapeJsonString(s) << '"';
}

inline void AppendJsonFloat(std::ostringstream& out, float v) {
    if (!std::isfinite(v)) {
        out << "null";
        return;
    }
    const float clean = (v == 0.0f) ? 0.0f : v;
    out << clean;
}

inline void AppendJsonVec3(std::ostringstream& out, float x, float y, float z) {
    out << '[';
    AppendJsonFloat(out, x);
    out << ", ";
    AppendJsonFloat(out, y);
    out << ", ";
    AppendJsonFloat(out, z);
    out << ']';
}

inline void AppendJsonBool(std::ostringstream& out, bool v) {
    out << (v ? "true" : "false");
}

inline const char* MaterialTypeJsonName(MaterialType t) {
    switch (t) {
    case MaterialType::kMatte:
        return "matte";
    case MaterialType::kMirror:
        return "mirror";
    case MaterialType::kGlass:
        return "glass";
    case MaterialType::kMetal:
        return "metal";
    case MaterialType::kPlastic:
        return "plastic";
    case MaterialType::kPrincipled:
        return "principled";
    case MaterialType::kTranslucent:
        return "translucent";
    case MaterialType::kSubstrate:
        return "substrate";
    case MaterialType::kSubsurface:
        return "subsurface";
    case MaterialType::kHair:
        return "hair";
    case MaterialType::kLayered:
        return "layered";
    case MaterialType::kMix:
        return "mix";
    case MaterialType::kInterface:
        return "interface";
    default:
        return "unknown";
    }
}

inline const char* MaterialCategoryJsonName(MaterialCategory c) {
    switch (c) {
    case MaterialCategory::kMatte:
        return "matte";
    case MaterialCategory::kGlossy:
        return "glossy";
    case MaterialCategory::kGlassMirror:
        return "glass_mirror";
    case MaterialCategory::kSpecial:
        return "special";
    default:
        return "unknown";
    }
}

inline const char* LensPresetJsonName(uint32_t presetId) {
    switch (presetId) {
    case 1u:
        return "double_gauss_50mm";
    case 2u:
        return "wide_22mm";
    case 3u:
        return "tele_250mm";
    default:
        return "none";
    }
}

inline std::vector<const char*> CollectMaterialFlagNames(uint32_t flags) {
    std::vector<const char*> names;
    struct BitName {
        uint32_t bit;
        const char* name;
    };
    static constexpr std::array<BitName, 12> kFlagTable = {{
        {kMatFlagAnisoRoughTex, "aniso_rough_tex"},
        {kMatFlagAlphaMask, "alpha_mask"},
        {kMatFlagDoubleSided, "double_sided"},
        {kMatFlagAlphaBlend, "alpha_blend"},
        {kMatFlagNormalTwoChannel, "normal_two_channel"},
        {kMatFlagThinWalled, "thin_walled"},
        {kMatFlagProcedural, "procedural"},
        {kMatFlagHasExt, "has_ext"},
        {kMatFlagSingleSided, "single_sided"},
        {kMatFlagUnlit, "unlit"},
        {kMatFlagHoldout, "holdout"},
        {kMatFlagShadowCatcher, "shadow_catcher"},
    }};
    for (const BitName& entry : kFlagTable) {
        if ((flags & entry.bit) != 0u) {
            names.push_back(entry.name);
        }
    }
    return names;
}

struct MaterialTexSlot {
    const char* name;
    int32_t texId;
};

inline std::vector<MaterialTexSlot> CollectMaterialTexSlots(const GpuMaterial& mat,
                                                            const GpuMaterialExt* ext) {
    std::vector<MaterialTexSlot> slots;
    auto pushIfBound = [&](const char* name, int32_t id) {
        if (id >= 0) {
            slots.push_back(MaterialTexSlot{name, id});
        }
    };
    pushIfBound("albedo", mat.albedoTexId);
    pushIfBound("roughMetal", mat.roughMetalTexId);
    pushIfBound("specular", mat.specularTexId);
    pushIfBound("bump", mat.bumpTexId);
    pushIfBound("normal", mat.normalTexId);
    pushIfBound("emissive", mat.emissiveTexId);
    if (ext != nullptr) {
        pushIfBound("coat", ext->coatTexId);
        pushIfBound("coatRough", ext->coatRoughTexId);
        pushIfBound("coatNormal", ext->coatNormalTexId);
        pushIfBound("transmission", ext->transmissionTexId);
        pushIfBound("sheenColor", ext->sheenColorTexId);
        pushIfBound("sheenRough", ext->sheenRoughTexId);
        pushIfBound("thickness", ext->thicknessTexId);
        pushIfBound("iridescence", ext->iridescenceTexId);
        pushIfBound("iridescenceThick", ext->iridescenceThickTexId);
        pushIfBound("anisotropy", ext->anisotropyTexId);
        pushIfBound("roughnessU", ext->roughnessUTexId);
        pushIfBound("roughnessV", ext->roughnessVTexId);
        pushIfBound("mixAmount", ext->mixAmountTexId);
        pushIfBound("sssMfp", ext->sssMfpTexId);
        pushIfBound("occlusion", ext->occlusionTexId);
        pushIfBound("specularFactor", ext->specularFactorTexId);
        pushIfBound("diffuseTransmission", ext->diffuseTransmissionTexId);
        pushIfBound("diffuseTransmissionColor", ext->diffuseTransmissionColorTexId);
    }
    return slots;
}

inline Bounds3f TransformAabbCorners(const Bounds3f& localB, const Mat4f& m) {
    Bounds3f out;
    for (int corner = 0; corner < 8; ++corner) {
        const Point3f p((corner & 1) ? localB.pMax.x : localB.pMin.x,
                        (corner & 2) ? localB.pMax.y : localB.pMin.y,
                        (corner & 4) ? localB.pMax.z : localB.pMin.z);
        out.Expand(m.TransformPoint(p));
    }
    return out;
}

} // namespace detail

inline bool ParsePixelCoordArg(const std::string& raw, PixelCoord* out,
                               std::string* errOut = nullptr) {
    if (out == nullptr) return false;
    const std::string trimmed = TrimAscii(raw);
    const size_t commaPos = trimmed.find(',');
    if (trimmed.empty() || commaPos == std::string::npos ||
        trimmed.find(',', commaPos + 1u) != std::string::npos) {
        if (errOut != nullptr) {
            *errOut =
                "Invalid --probe-pixel value '" + raw + "' (expected <x,y> unsigned integers)";
        }
        return false;
    }
    const std::string xStr = trimmed.substr(0u, commaPos);
    const std::string yStr = trimmed.substr(commaPos + 1u);
    uint32_t x = 0u;
    uint32_t y = 0u;
    if (!detail::ParseStrictUint32Digits(xStr, &x) || !detail::ParseStrictUint32Digits(yStr, &y)) {
        if (errOut != nullptr) {
            *errOut =
                "Invalid --probe-pixel value '" + raw + "' (expected <x,y> unsigned integers)";
        }
        return false;
    }
    out->x = x;
    out->y = y;
    return true;
}

inline bool ValidatePixelCoordBounds(PixelCoord coord, uint32_t width, uint32_t height,
                                     std::string* errOut = nullptr) {
    if (width == 0u || height == 0u || coord.x >= width || coord.y >= height) {
        if (errOut != nullptr) {
            std::ostringstream ss;
            ss << "Pixel coordinate (" << coord.x << "," << coord.y
               << ") is out of bounds for resolution " << width << "x" << height
               << " (expected 0 <= x < " << width << ", 0 <= y < " << height << ")";
            *errOut = ss.str();
        }
        return false;
    }
    return true;
}

inline bool ResolveDumpSceneSummaryArg(const std::optional<std::string>& nextArg,
                                       std::string* outPath, bool* outConsumedNext,
                                       std::string* errOut = nullptr) {
    if (outPath == nullptr || outConsumedNext == nullptr) return false;
    if (!nextArg.has_value()) {
        *outPath = "-";
        *outConsumedNext = false;
        return true;
    }
    if (nextArg->empty()) {
        if (errOut != nullptr) {
            *errOut = "Invalid --dump-scene-summary path '' (expected file path or '-')";
        }
        return false;
    }
    if (*nextArg == "-") {
        *outPath = "-";
        *outConsumedNext = true;
        return true;
    }
    if (nextArg->size() >= 2u && (*nextArg)[0] == '-') {
        *outPath = "-";
        *outConsumedNext = false;
        return true;
    }
    *outPath = *nextArg;
    *outConsumedNext = true;
    return true;
}

inline bool ValidateIntrospectionOutputPath(const std::string& path, const char* flagName,
                                            std::string* errOut = nullptr) {
    if (path.empty()) {
        if (errOut != nullptr) {
            *errOut = std::string("Invalid ") + flagName + " path '' (expected file path or '-')";
        }
        return false;
    }
    return true;
}

inline bool WriteJsonOutput(const std::string& path, const std::string& jsonText,
                            std::string* errOut = nullptr) {
    if (path == "-") {
        if (!jsonText.empty()) {
            const size_t written = std::fwrite(jsonText.data(), 1u, jsonText.size(), stdout);
            if (written != jsonText.size()) {
                if (errOut != nullptr) *errOut = "Failed writing JSON to stdout";
                return false;
            }
        }
        std::fflush(stdout);
        return true;
    }
    if (!EnsureParentDirExists(path)) {
        if (errOut != nullptr) *errOut = "Invalid JSON output path '" + path + "'";
        return false;
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        if (errOut != nullptr) *errOut = "Failed to open JSON output file '" + path + "'";
        return false;
    }
    ofs.write(jsonText.data(), static_cast<std::streamsize>(jsonText.size()));
    ofs.flush();
    if (!ofs.good()) {
        if (errOut != nullptr) *errOut = "Failed writing JSON output file '" + path + "'";
        return false;
    }
    return true;
}

inline Bounds3f ComputeSceneWorldBounds(const SceneData& scene,
                                        const std::vector<HostInstanceDesc>& flatInstances) {
    Bounds3f bounds;
    for (const TriGeom& tg : scene.mesh.geom) {
        bounds.Expand(tg.v0);
        bounds.Expand(tg.v1);
        bounds.Expand(tg.v2);
    }

    std::vector<Bounds3f> blasBounds(scene.blasMeshes.size());
    for (size_t bi = 0u; bi < scene.blasMeshes.size(); ++bi) {
        for (const TriGeom& tg : scene.blasMeshes[bi].geom) {
            blasBounds[bi].Expand(tg.v0);
            blasBounds[bi].Expand(tg.v1);
            blasBounds[bi].Expand(tg.v2);
        }
    }
    for (const HostInstanceDesc& inst : flatInstances) {
        if (inst.blasIdx < blasBounds.size() && !blasBounds[inst.blasIdx].Degenerate()) {
            bounds.Expand(detail::TransformAabbCorners(blasBounds[inst.blasIdx], inst.objToWorld));
        }
    }

    ExpandExtraPrimitiveBounds(scene.curves, scene.curveExts, scene.curveMotion, scene.spherePrims,
                               scene.analyticPrims, scene.extraPrimTransforms,
                               scene.extraPrimMotion, &bounds);

    for (const GpuMedium& med : scene.media) {
        if (med.isBounded != 0u && IsFinite(med.bMin) && IsFinite(med.bMax)) {
            const Bounds3f medBounds(med.bMin, med.bMax);
            if (!medBounds.Degenerate()) {
                bounds.Expand(medBounds);
            }
        }
    }
    return bounds;
}

inline std::vector<std::string>
CollectSceneTextureWarnings(const SceneData& scene,
                            const std::vector<std::string>& initialWarnings) {
    std::vector<std::string> warnings;
    std::unordered_set<std::string> seen;
    auto pushUnique = [&](const std::string& msg) {
        if (!msg.empty() && seen.insert(msg).second) {
            warnings.push_back(msg);
        }
    };
    for (const std::string& w : initialWarnings) {
        pushUnique(w);
    }

    const size_t texCount = scene.textures.size();
    for (size_t ti = 0u; ti < texCount; ++ti) {
        const HostTexture& tex = scene.textures[ti];
        if (!tex.Valid()) {
            pushUnique("Texture #" + std::to_string(ti) +
                       " has no valid pixel/compressed/UDIM payload (will fall back to 1x1 white)");
            continue;
        }
        if (tex.udim.Active()) {
            size_t missingTiles = 0u;
            size_t outOfRangeTiles = 0u;
            for (int32_t tileId : tex.udim.tileTexIds) {
                if (tileId < 0) {
                    ++missingTiles;
                } else if (static_cast<size_t>(tileId) >= texCount) {
                    ++outOfRangeTiles;
                }
            }
            if (missingTiles > 0u) {
                pushUnique("UDIM texture #" + std::to_string(ti) + " has " +
                           std::to_string(missingTiles) + " empty/missing tile slot(s)");
            }
            if (outOfRangeTiles > 0u) {
                pushUnique("UDIM texture #" + std::to_string(ti) + " references " +
                           std::to_string(outOfRangeTiles) + " out-of-range tile texture ID(s)");
            }
        }
    }

    for (size_t mi = 0u; mi < scene.materials.size(); ++mi) {
        const GpuMaterial& mat = scene.materials[mi];
        const GpuMaterialExt* ext =
            ((mat.flags & kMatFlagHasExt) != 0u && mi < scene.materialExt.size())
                ? &scene.materialExt[mi]
                : nullptr;
        for (const detail::MaterialTexSlot& slot : detail::CollectMaterialTexSlots(mat, ext)) {
            if (static_cast<size_t>(slot.texId) >= texCount) {
                pushUnique("Material #" + std::to_string(mi) + " slot '" + slot.name +
                           "' references out-of-range texture ID " + std::to_string(slot.texId));
            }
        }
    }

    for (size_t li = 0u; li < scene.infiniteLights.size(); ++li) {
        const HostInfiniteLight& il = scene.infiniteLights[li];
        if (!il.envMapPath.empty() &&
            (il.envMap.width == 0u || il.envMap.height == 0u || il.envMap.rgbaFloat.empty())) {
            pushUnique("Environment map #" + std::to_string(li) + " ('" + il.envMapPath +
                       "') failed to load or is empty");
        }
    }
    const CameraParams& cam = scene.ActiveCamera();
    if (!cam.apertureMapPath.empty() && !cam.apertureMap.Valid()) {
        pushUnique("Camera aperture map '" + cam.apertureMapPath + "' failed to load or is empty");
    }
    return warnings;
}

inline std::string BuildSceneSummaryJson(const SceneData& scene,
                                         const SceneSummaryOptions& opts = {}) {
    std::vector<HostInstanceDesc> flatInstances;
    FlattenInstanceHierarchies(scene, &flatInstances);

    const uint64_t flatTriCount = static_cast<uint64_t>(scene.mesh.geom.size());
    uint64_t uniqueBlasTriCount = 0ull;
    for (const HostTriangleMesh& bm : scene.blasMeshes) {
        uniqueBlasTriCount += static_cast<uint64_t>(bm.geom.size());
    }
    uint64_t instancedTriCount = 0ull;
    for (const HostInstanceDesc& inst : flatInstances) {
        if (inst.blasIdx < scene.blasMeshes.size()) {
            instancedTriCount += static_cast<uint64_t>(scene.blasMeshes[inst.blasIdx].geom.size());
        }
    }
    const uint64_t totalTriCount = flatTriCount + instancedTriCount;
    const uint64_t uniqueVertexCount = (flatTriCount + uniqueBlasTriCount) * 3ull;
    const uint64_t effectiveVertexCount = totalTriCount * 3ull;
    const uint64_t meshCount =
        (scene.mesh.geom.empty() ? 0ull : 1ull) + static_cast<uint64_t>(scene.blasMeshes.size());

    std::array<uint32_t, 4> catCounts = {0u, 0u, 0u, 0u};
    for (const GpuMaterial& mat : scene.materials) {
        if (mat.category < catCounts.size()) {
            ++catCounts[mat.category];
        }
    }

    std::vector<Vec3f> matAreaEmit(scene.materials.size(), Vec3f(0.0f));
    std::vector<uint8_t> matHasAreaEmit(scene.materials.size(), 0u);
    auto scanMeshLights = [&](const HostTriangleMesh& hm) {
        for (const TriShading& ts : hm.shading) {
            if (ts.lightId >= 0 && static_cast<size_t>(ts.lightId) < scene.areaLights.size() &&
                ts.matId < scene.materials.size() && matHasAreaEmit[ts.matId] == 0u) {
                const GpuAreaLight& al = scene.areaLights[static_cast<size_t>(ts.lightId)];
                if (Luminance(al.radiance) > 0.0f || al.emissiveTexId >= 0) {
                    matAreaEmit[ts.matId] = al.radiance;
                    matHasAreaEmit[ts.matId] = 1u;
                }
            }
        }
    };
    scanMeshLights(scene.mesh);
    for (const HostTriangleMesh& bm : scene.blasMeshes) {
        scanMeshLights(bm);
    }

    const Bounds3f worldBounds = ComputeSceneWorldBounds(scene, flatInstances);
    const bool boundsValid = !worldBounds.Degenerate();
    const Point3f bMin = boundsValid ? worldBounds.pMin : Point3f(0.0f, 0.0f, 0.0f);
    const Point3f bMax = boundsValid ? worldBounds.pMax : Point3f(0.0f, 0.0f, 0.0f);
    const Vec3f bDiag = boundsValid ? worldBounds.Diagonal() : Vec3f(0.0f, 0.0f, 0.0f);
    const float bDiagLen = boundsValid ? Length(bDiag) : 0.0f;

    const CameraParams& cam = scene.ActiveCamera();
    const uint32_t activeCamIdx = scene.ActiveCameraIndex();
    const std::string activeCamName =
        (activeCamIdx < scene.cameras.size() && !scene.cameras[activeCamIdx].name.empty())
            ? scene.cameras[activeCamIdx].name
            : "Default";

    uint32_t validTexCount = 0u;
    uint32_t invalidTexCount = 0u;
    uint32_t udimTexCount = 0u;
    for (const HostTexture& tex : scene.textures) {
        if (tex.Valid()) {
            ++validTexCount;
            if (tex.udim.Active()) ++udimTexCount;
        } else {
            ++invalidTexCount;
        }
    }
    const std::vector<std::string> texWarnings =
        CollectSceneTextureWarnings(scene, opts.loadWarnings);

    const uint32_t outW = (opts.renderWidth > 0u) ? opts.renderWidth : scene.filmWidth;
    const uint32_t outH = (opts.renderHeight > 0u) ? opts.renderHeight : scene.filmHeight;
    const std::string sourceStr =
        !opts.sourceLabel.empty() ? opts.sourceLabel : (!scene.name.empty() ? scene.name : "scene");

    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(7);

    out << "{\n";
    out << "  \"scene\": {\n";
    out << "    \"name\": ";
    detail::AppendJsonQuoted(out, scene.name);
    out << ",\n";
    out << "    \"source\": ";
    detail::AppendJsonQuoted(out, sourceStr);
    out << ",\n";
    out << "    \"resolution\": { \"width\": " << outW << ", \"height\": " << outH << " }\n";
    out << "  },\n";

    const uint64_t extraTotal = static_cast<uint64_t>(scene.spherePrims.size()) +
                                static_cast<uint64_t>(scene.curves.size()) +
                                static_cast<uint64_t>(scene.analyticPrims.size());
    out << "  \"geometry\": {\n";
    out << "    \"triangleCount\": " << totalTriCount << ",\n";
    out << "    \"flatTriangleCount\": " << flatTriCount << ",\n";
    out << "    \"uniqueBlasTriangleCount\": " << uniqueBlasTriCount << ",\n";
    out << "    \"vertexCount\": " << uniqueVertexCount << ",\n";
    out << "    \"effectiveVertexCount\": " << effectiveVertexCount << ",\n";
    out << "    \"meshCount\": " << meshCount << ",\n";
    out << "    \"blasMeshCount\": " << scene.blasMeshes.size() << ",\n";
    out << "    \"instanceCount\": " << flatInstances.size() << ",\n";
    out << "    \"directInstanceCount\": " << scene.instances.size() << ",\n";
    out << "    \"groupInstanceCount\": " << scene.groupInstances.size() << ",\n";
    out << "    \"extraPrimitives\": {\n";
    out << "      \"total\": " << extraTotal << ",\n";
    out << "      \"spheres\": " << scene.spherePrims.size() << ",\n";
    out << "      \"curves\": " << scene.curves.size() << ",\n";
    out << "      \"analyticShapes\": " << scene.analyticPrims.size() << "\n";
    out << "    }\n";
    out << "  },\n";

    out << "  \"materials\": {\n";
    out << "    \"count\": " << scene.materials.size() << ",\n";
    out << "    \"byCategory\": {\n";
    out << "      \"matte\": " << catCounts[static_cast<size_t>(MaterialCategory::kMatte)] << ",\n";
    out << "      \"glossy\": " << catCounts[static_cast<size_t>(MaterialCategory::kGlossy)]
        << ",\n";
    out << "      \"glass_mirror\": "
        << catCounts[static_cast<size_t>(MaterialCategory::kGlassMirror)] << ",\n";
    out << "      \"special\": " << catCounts[static_cast<size_t>(MaterialCategory::kSpecial)]
        << "\n";
    out << "    },\n";
    out << "    \"table\": [";
    if (!scene.materials.empty()) {
        out << "\n";
        for (size_t i = 0u; i < scene.materials.size(); ++i) {
            const GpuMaterial& mat = scene.materials[i];
            const GpuMaterialExt* ext =
                ((mat.flags & kMatFlagHasExt) != 0u && i < scene.materialExt.size())
                    ? &scene.materialExt[i]
                    : nullptr;
            const std::string matName =
                (i < scene.materialNames.size() && !scene.materialNames[i].empty())
                    ? scene.materialNames[i]
                    : ("material_" + std::to_string(i));
            const std::vector<const char*> flagNames = detail::CollectMaterialFlagNames(mat.flags);
            Vec3f emissive(0.0f);
            bool isEmissive = ResolveMaterialEmission(scene, static_cast<uint32_t>(i), &emissive);
            if (!isEmissive && i < matHasAreaEmit.size() && matHasAreaEmit[i] != 0u) {
                emissive = matAreaEmit[i];
                isEmissive = true;
            }
            const std::vector<detail::MaterialTexSlot> texSlots =
                detail::CollectMaterialTexSlots(mat, ext);

            out << "      {\n";
            out << "        \"index\": " << i << ",\n";
            out << "        \"name\": ";
            detail::AppendJsonQuoted(out, matName);
            out << ",\n";
            out << "        \"type\": ";
            detail::AppendJsonQuoted(
                out, detail::MaterialTypeJsonName(static_cast<MaterialType>(mat.type)));
            out << ",\n";
            out << "        \"category\": ";
            detail::AppendJsonQuoted(
                out, detail::MaterialCategoryJsonName(static_cast<MaterialCategory>(mat.category)));
            out << ",\n";
            out << "        \"flagsMask\": " << mat.flags << ",\n";
            out << "        \"flags\": [";
            for (size_t fi = 0u; fi < flagNames.size(); ++fi) {
                if (fi > 0u) out << ", ";
                detail::AppendJsonQuoted(out, flagNames[fi]);
            }
            out << "],\n";
            out << "        \"albedo\": ";
            detail::AppendJsonVec3(out, mat.albedo.x, mat.albedo.y, mat.albedo.z);
            out << ",\n";
            out << "        \"roughness\": ";
            detail::AppendJsonFloat(out, mat.roughness);
            out << ",\n";
            out << "        \"roughnessV\": ";
            detail::AppendJsonFloat(out, mat.roughnessV);
            out << ",\n";
            out << "        \"metallic\": ";
            detail::AppendJsonFloat(out, mat.metallic);
            out << ",\n";
            out << "        \"ior\": ";
            detail::AppendJsonFloat(out, mat.eta);
            out << ",\n";
            out << "        \"isEmissive\": ";
            detail::AppendJsonBool(out, isEmissive);
            out << ",\n";
            out << "        \"emissive\": ";
            detail::AppendJsonVec3(out, emissive.x, emissive.y, emissive.z);
            out << ",\n";
            out << "        \"textureIds\": {";
            for (size_t si = 0u; si < texSlots.size(); ++si) {
                if (si > 0u) out << ", ";
                detail::AppendJsonQuoted(out, texSlots[si].name);
                out << ": " << texSlots[si].texId;
            }
            out << "}\n";
            out << "      }" << (i + 1u < scene.materials.size() ? "," : "") << "\n";
        }
        out << "    ]\n";
    } else {
        out << "]\n";
    }
    out << "  },\n";

    out << "  \"lights\": {\n";
    out << "    \"areaLightCount\": " << scene.areaLights.size() << ",\n";
    out << "    \"punctualLightCount\": " << scene.punctualLights.size() << ",\n";
    out << "    \"infiniteLightCount\": " << scene.infiniteLights.size() << ",\n";
    out << "    \"portalLightCount\": " << scene.portals.size() << ",\n";
    out << "    \"hasEnvMap\": ";
    detail::AppendJsonBool(out, scene.HasEnvMap());
    out << ",\n";
    out << "    \"enableSky\": ";
    detail::AppendJsonBool(out, scene.enableSky);
    out << ",\n";
    out << "    \"usePhysicalSky\": ";
    detail::AppendJsonBool(out, scene.usePhysicalSky);
    out << ",\n";
    out << "    \"envMapPath\": ";
    detail::AppendJsonQuoted(out, scene.PrimaryEnvMapPath());
    out << "\n";
    out << "  },\n";

    out << "  \"volumes\": {\n";
    out << "    \"mediaCount\": " << scene.media.size() << ",\n";
    out << "    \"volumeGridCount\": " << scene.volumes.size() << ",\n";
    out << "    \"cameraMediumId\": " << scene.cameraMediumId << "\n";
    out << "  },\n";

    out << "  \"worldBounds\": {\n";
    out << "    \"valid\": ";
    detail::AppendJsonBool(out, boundsValid);
    out << ",\n";
    out << "    \"min\": ";
    detail::AppendJsonVec3(out, bMin.x, bMin.y, bMin.z);
    out << ",\n";
    out << "    \"max\": ";
    detail::AppendJsonVec3(out, bMax.x, bMax.y, bMax.z);
    out << ",\n";
    out << "    \"diagonal\": ";
    detail::AppendJsonVec3(out, bDiag.x, bDiag.y, bDiag.z);
    out << ",\n";
    out << "    \"diagonalLength\": ";
    detail::AppendJsonFloat(out, bDiagLen);
    out << "\n";
    out << "  },\n";

    out << "  \"camera\": {\n";
    out << "    \"name\": ";
    detail::AppendJsonQuoted(out, activeCamName);
    out << ",\n";
    out << "    \"activeIndex\": " << activeCamIdx << ",\n";
    out << "    \"cameraCount\": " << scene.cameras.size() << ",\n";
    out << "    \"type\": ";
    detail::AppendJsonQuoted(out, EnumCliName(kCameraTypeDescriptors, cam.type));
    out << ",\n";
    out << "    \"position\": ";
    detail::AppendJsonVec3(out, cam.position.x, cam.position.y, cam.position.z);
    out << ",\n";
    out << "    \"lookAt\": ";
    detail::AppendJsonVec3(out, cam.lookAt.x, cam.lookAt.y, cam.lookAt.z);
    out << ",\n";
    out << "    \"up\": ";
    detail::AppendJsonVec3(out, cam.up.x, cam.up.y, cam.up.z);
    out << ",\n";
    out << "    \"fov\": ";
    detail::AppendJsonFloat(out, cam.vfovDeg);
    out << ",\n";
    out << "    \"lens\": {\n";
    out << "      \"lensRadius\": ";
    detail::AppendJsonFloat(out, cam.lensRadius);
    out << ",\n";
    out << "      \"focalDistance\": ";
    detail::AppendJsonFloat(out, cam.focalDistance);
    out << ",\n";
    out << "      \"focalLengthMm\": ";
    detail::AppendJsonFloat(out, cam.focalLengthMm);
    out << ",\n";
    out << "      \"sensorWidthMm\": ";
    detail::AppendJsonFloat(out, cam.sensorWidthMm);
    out << ",\n";
    out << "      \"apertureBlades\": " << cam.apertureBlades << ",\n";
    out << "      \"apertureRotation\": ";
    detail::AppendJsonFloat(out, cam.apertureRotation);
    out << ",\n";
    out << "      \"vignetteStrength\": ";
    detail::AppendJsonFloat(out, cam.vignetteStrength);
    out << ",\n";
    out << "      \"lensPresetId\": " << cam.lensPresetId << ",\n";
    out << "      \"lensPreset\": ";
    detail::AppendJsonQuoted(out, detail::LensPresetJsonName(cam.lensPresetId));
    out << ",\n";
    out << "      \"lensFile\": ";
    detail::AppendJsonQuoted(out, cam.lensFile);
    out << ",\n";
    out << "      \"apertureMapPath\": ";
    detail::AppendJsonQuoted(out, cam.apertureMapPath);
    out << ",\n";
    out << "      \"shutterOpen\": ";
    detail::AppendJsonFloat(out, cam.shutterOpen);
    out << ",\n";
    out << "      \"shutterClose\": ";
    detail::AppendJsonFloat(out, cam.shutterClose);
    out << "\n";
    out << "    }\n";
    out << "  },\n";

    out << "  \"textures\": {\n";
    out << "    \"count\": " << scene.textures.size() << ",\n";
    out << "    \"validCount\": " << validTexCount << ",\n";
    out << "    \"invalidCount\": " << invalidTexCount << ",\n";
    out << "    \"udimCount\": " << udimTexCount << ",\n";
    out << "    \"warningCount\": " << texWarnings.size() << ",\n";
    out << "    \"warnings\": [";
    if (!texWarnings.empty()) {
        out << "\n";
        for (size_t wi = 0u; wi < texWarnings.size(); ++wi) {
            out << "      ";
            detail::AppendJsonQuoted(out, texWarnings[wi]);
            out << (wi + 1u < texWarnings.size() ? "," : "") << "\n";
        }
        out << "    ]\n";
    } else {
        out << "]\n";
    }
    out << "  }\n";
    out << "}\n";
    return out.str();
}

inline std::string BuildPixelProbeJson(const PixelProbeResult& film,
                                       const PixelPathTraceResult& trace,
                                       const PixelProbeJsonMetadata& meta = {}) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(7);

    const bool filmHasNonFinite =
        film.hasNonFinite || !IsFinite(film.linearRgb) ||
        (film.hasDenoised && !IsFinite(film.denoisedRgb)) || !std::isfinite(film.luminance) ||
        !IsFinite(film.albedo) || !IsFinite(film.normal) || !std::isfinite(film.depth) ||
        !IsFinite(film.worldPos) || !std::isfinite(film.roughness) || !std::isfinite(film.metallic);

    bool traceHasNonFinite = trace.hasNonFinite;
    for (const PixelBounceTrace& b : trace.bounces) {
        if (b.hasNonFinite || !IsFinite(b.rayOrigin) || !IsFinite(b.rayDir) ||
            !std::isfinite(b.tHit) || !IsFinite(b.shadingNormal) || !IsFinite(b.geoNormal) ||
            !IsFinite(b.throughputRGB) || !IsFinite(b.emissionRGB) || !std::isfinite(b.bsdfPdf) ||
            !IsFinite(b.nextDir)) {
            traceHasNonFinite = true;
            break;
        }
    }

    const uint32_t px = film.valid ? film.x : trace.x;
    const uint32_t py = film.valid ? film.y : trace.y;

    out << "{\n";
    out << "  \"scene\": ";
    detail::AppendJsonQuoted(out, meta.sceneName);
    out << ",\n";
    out << "  \"backend\": ";
    detail::AppendJsonQuoted(out, meta.backendName);
    out << ",\n";
    out << "  \"resolution\": { \"width\": " << meta.width << ", \"height\": " << meta.height
        << " },\n";
    out << "  \"spp\": " << meta.spp << ",\n";
    out << "  \"pixel\": { \"x\": " << px << ", \"y\": " << py << " },\n";
    out << "  \"hasNonFinite\": ";
    detail::AppendJsonBool(out, filmHasNonFinite || traceHasNonFinite);
    out << ",\n";

    out << "  \"film\": {\n";
    out << "    \"valid\": ";
    detail::AppendJsonBool(out, film.valid);
    out << ",\n";
    out << "    \"hasHit\": ";
    detail::AppendJsonBool(out, film.hasHit);
    out << ",\n";
    out << "    \"beautyRGB\": ";
    detail::AppendJsonVec3(out, film.linearRgb.x, film.linearRgb.y, film.linearRgb.z);
    out << ",\n";
    out << "    \"hasDenoised\": ";
    detail::AppendJsonBool(out, film.hasDenoised);
    out << ",\n";
    out << "    \"denoisedRGB\": ";
    if (film.hasDenoised) {
        detail::AppendJsonVec3(out, film.denoisedRgb.x, film.denoisedRgb.y, film.denoisedRgb.z);
    } else {
        out << "null";
    }
    out << ",\n";
    out << "    \"luminance\": ";
    detail::AppendJsonFloat(out, film.luminance);
    out << ",\n";
    out << "    \"albedo\": ";
    detail::AppendJsonVec3(out, film.albedo.x, film.albedo.y, film.albedo.z);
    out << ",\n";
    out << "    \"normal\": ";
    detail::AppendJsonVec3(out, film.normal.x, film.normal.y, film.normal.z);
    out << ",\n";
    out << "    \"depth\": ";
    detail::AppendJsonFloat(out, film.depth);
    out << ",\n";
    out << "    \"worldPos\": ";
    detail::AppendJsonVec3(out, film.worldPos.x, film.worldPos.y, film.worldPos.z);
    out << ",\n";
    out << "    \"roughness\": ";
    detail::AppendJsonFloat(out, film.roughness);
    out << ",\n";
    out << "    \"metallic\": ";
    detail::AppendJsonFloat(out, film.metallic);
    out << ",\n";
    out << "    \"objectId\": " << film.objectId << ",\n";
    out << "    \"hitSamples\": " << film.hitCount << ",\n";
    out << "    \"pixelSamples\": " << film.sampleCount << ",\n";
    out << "    \"hasNonFinite\": ";
    detail::AppendJsonBool(out, filmHasNonFinite);
    out << "\n";
    out << "  },\n";

    out << "  \"pathTrace\": {\n";
    out << "    \"valid\": ";
    detail::AppendJsonBool(out, trace.valid);
    out << ",\n";
    out << "    \"sampleIndex\": " << trace.sampleIndex << ",\n";
    out << "    \"maxDepth\": " << trace.maxDepth << ",\n";
    out << "    \"maxRecordedBounces\": " << trace.maxRecordedBounces << ",\n";
    out << "    \"bounceCount\": " << trace.bounces.size() << ",\n";
    out << "    \"truncated\": ";
    detail::AppendJsonBool(out, trace.truncated);
    out << ",\n";
    out << "    \"hasNonFinite\": ";
    detail::AppendJsonBool(out, traceHasNonFinite);
    out << ",\n";
    out << "    \"bounces\": [";
    if (!trace.bounces.empty()) {
        out << "\n";
        for (size_t i = 0u; i < trace.bounces.size(); ++i) {
            const PixelBounceTrace& b = trace.bounces[i];
            const bool bounceNonFinite = b.hasNonFinite || !IsFinite(b.rayOrigin) ||
                                         !IsFinite(b.rayDir) || !std::isfinite(b.tHit) ||
                                         !IsFinite(b.shadingNormal) || !IsFinite(b.geoNormal) ||
                                         !IsFinite(b.throughputRGB) || !IsFinite(b.emissionRGB) ||
                                         !std::isfinite(b.bsdfPdf) || !IsFinite(b.nextDir);
            out << "      {\n";
            out << "        \"bounce\": " << b.bounce << ",\n";
            out << "        \"rayOrigin\": ";
            detail::AppendJsonVec3(out, b.rayOrigin.x, b.rayOrigin.y, b.rayOrigin.z);
            out << ",\n";
            out << "        \"rayDir\": ";
            detail::AppendJsonVec3(out, b.rayDir.x, b.rayDir.y, b.rayDir.z);
            out << ",\n";
            out << "        \"hit\": ";
            detail::AppendJsonBool(out, b.hit);
            out << ",\n";
            out << "        \"tHit\": ";
            detail::AppendJsonFloat(out, b.tHit);
            out << ",\n";
            out << "        \"primId\": " << b.primId << ",\n";
            out << "        \"instanceId\": " << b.instanceId << ",\n";
            out << "        \"materialId\": " << b.materialId << ",\n";
            out << "        \"materialCategory\": ";
            detail::AppendJsonQuoted(out, ProbeMaterialCategoryName(b.materialCategory));
            out << ",\n";
            out << "        \"shadingNormal\": ";
            detail::AppendJsonVec3(out, b.shadingNormal.x, b.shadingNormal.y, b.shadingNormal.z);
            out << ",\n";
            out << "        \"geoNormal\": ";
            detail::AppendJsonVec3(out, b.geoNormal.x, b.geoNormal.y, b.geoNormal.z);
            out << ",\n";
            out << "        \"throughputRGB\": ";
            detail::AppendJsonVec3(out, b.throughputRGB.x, b.throughputRGB.y, b.throughputRGB.z);
            out << ",\n";
            out << "        \"emissionRGB\": ";
            detail::AppendJsonVec3(out, b.emissionRGB.x, b.emissionRGB.y, b.emissionRGB.z);
            out << ",\n";
            out << "        \"bsdfPdf\": ";
            detail::AppendJsonFloat(out, b.bsdfPdf);
            out << ",\n";
            out << "        \"nextDir\": ";
            detail::AppendJsonVec3(out, b.nextDir.x, b.nextDir.y, b.nextDir.z);
            out << ",\n";
            out << "        \"terminatedReason\": ";
            detail::AppendJsonQuoted(out, ProbeTerminatedReasonName(b.terminatedReason));
            out << ",\n";
            out << "        \"hasNonFinite\": ";
            detail::AppendJsonBool(out, bounceNonFinite);
            out << "\n";
            out << "      }" << (i + 1u < trace.bounces.size() ? "," : "") << "\n";
        }
        out << "    ]\n";
    } else {
        out << "]\n";
    }
    out << "  }\n";
    out << "}\n";
    return out.str();
}

} // namespace pbrt
