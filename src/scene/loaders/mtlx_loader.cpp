#include "scene/loaders/mtlx_loader.hpp"

#include "scene/scene.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>

namespace pbrt {

namespace {

std::string ToLowerStr(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string ExtractXmlTagName(const std::string& tag) {
    size_t i = 0u;
    while (i < tag.size() && std::isspace(static_cast<unsigned char>(tag[i])))
        ++i;
    size_t start = i;
    if (i < tag.size() && tag[i] == '/') ++i;
    while (i < tag.size() && !std::isspace(static_cast<unsigned char>(tag[i])) && tag[i] != '/')
        ++i;
    return ToLowerStr(tag.substr(start, i - start));
}

bool IsSelfClosingTag(const std::string& tag) {
    size_t i = tag.size();
    while (i > 0u && std::isspace(static_cast<unsigned char>(tag[i - 1u])))
        --i;
    return i > 0u && tag[i - 1u] == '/';
}

std::string ExtractXmlAttr(const std::string& tag, const std::string& attrName) {
    std::string pat = attrName + "=";
    size_t searchPos = 0u;
    while (searchPos < tag.size()) {
        size_t pos = tag.find(pat, searchPos);
        if (pos == std::string::npos) return "";
        if (pos > 0u && !std::isspace(static_cast<unsigned char>(tag[pos - 1u]))) {
            searchPos = pos + 1u;
            continue;
        }
        size_t q = pos + pat.size();
        while (q < tag.size() && std::isspace(static_cast<unsigned char>(tag[q])))
            ++q;
        if (q >= tag.size() || (tag[q] != '"' && tag[q] != '\'')) {
            searchPos = pos + 1u;
            continue;
        }
        char quote = tag[q];
        size_t endQ = tag.find(quote, q + 1u);
        if (endQ == std::string::npos) return "";
        return tag.substr(q + 1u, endQ - q - 1u);
    }
    return "";
}

float ParseFloatAttr(const std::string& s, float defVal) {
    if (s.empty()) return defVal;
    char* endPtr = nullptr;
    float v = std::strtof(s.c_str(), &endPtr);
    return (endPtr == s.c_str()) ? defVal : v;
}

Vec3f ParseVec3Attr(const std::string& s, const Vec3f& defVal) {
    if (s.empty()) return defVal;
    Vec3f out = defVal;
    const char* p = s.c_str();
    for (int i = 0; i < 3; ++i) {
        while (*p != '\0' && (std::isspace(static_cast<unsigned char>(*p)) || *p == ','))
            ++p;
        if (*p == '\0') break;
        char* endPtr = nullptr;
        float v = std::strtof(p, &endPtr);
        if (endPtr == p) break;
        out[i] = v;
        p = endPtr;
    }
    return out;
}

struct ParsedDispNode {
    std::string name;
    std::string mapRefNode;
    std::string mapRefGraph;
    std::string mapRefOutput;
    std::string directFile;
    float scale = 1.0f;
    float midlevel = 0.0f;
    bool isVector = false;
    bool vectorObjectSpace = false;
};

} // namespace

bool LoadMaterialXString(const std::string& xmlContent, GpuMaterial* outMat,
                         std::vector<GpuMaterial>* outMaterials, GpuMaterialExt* outExt,
                         MaterialXDisplacement* outDisp) {
    if (outMat == nullptr || xmlContent.empty()) return false;
    GpuMaterialExt matExt{};
    InitDefaultMaterialExt(&matExt);
    if (outDisp != nullptr) *outDisp = MaterialXDisplacement{};

    bool foundSurface = false;
    bool inSurface = false;
    bool isExplicitLayer = false;
    std::unordered_map<std::string, std::string> inputs;

    std::unordered_map<std::string, std::string> imageFiles;
    std::unordered_map<std::string, std::string> graphOutFiles;
    std::unordered_map<std::string, ParsedDispNode> dispNodes;
    std::string firstDispName;
    std::string matDispShaderName;

    std::string curNodeGraph;
    std::string curImageNode;
    std::string curDispNode;
    bool inSurfaceMat = false;

    size_t pos = 0u;
    while (pos < xmlContent.size()) {
        size_t lt = xmlContent.find('<', pos);
        if (lt == std::string::npos) break;
        size_t gt = xmlContent.find('>', lt + 1u);
        if (gt == std::string::npos) break;
        std::string tag = xmlContent.substr(lt + 1u, gt - lt - 1u);
        pos = gt + 1u;

        std::string tagName = ExtractXmlTagName(tag);
        if (tagName.empty() || tagName[0] == '!' || tagName[0] == '?') continue;
        const bool selfClosing = IsSelfClosingTag(tag);

        if (tagName == "standard_surface" || tagName == "open_pbr_surface") {
            foundSurface = true;
            inSurface = !selfClosing;
        } else if (tagName == "/standard_surface" || tagName == "/open_pbr_surface" ||
                   tagName == "/layer" || tagName == "/dielectric_bsdf") {
            inSurface = false;
        } else if (tagName == "layer" || tagName == "dielectric_bsdf") {
            foundSurface = true;
            inSurface = !selfClosing;
            isExplicitLayer = true;
        } else if (tagName == "nodegraph") {
            curNodeGraph = selfClosing ? "" : ExtractXmlAttr(tag, "name");
        } else if (tagName == "/nodegraph") {
            curNodeGraph.clear();
        } else if (tagName == "image" || tagName == "tiledimage") {
            std::string name = ExtractXmlAttr(tag, "name");
            std::string file = ExtractXmlAttr(tag, "file");
            if (!name.empty() && !file.empty()) {
                imageFiles[name] = file;
                if (!curNodeGraph.empty()) graphOutFiles[curNodeGraph] = file;
            }
            if (!selfClosing) curImageNode = name;
        } else if (tagName == "/image" || tagName == "/tiledimage") {
            curImageNode.clear();
        } else if (tagName == "output" && !curNodeGraph.empty()) {
            std::string outName = ExtractXmlAttr(tag, "name");
            std::string nodename = ExtractXmlAttr(tag, "nodename");
            auto it = imageFiles.find(nodename);
            if (it != imageFiles.end()) {
                graphOutFiles[curNodeGraph] = it->second;
                if (!outName.empty()) {
                    std::string outKey = curNodeGraph;
                    outKey.push_back(':');
                    outKey += outName;
                    graphOutFiles[outKey] = it->second;
                }
            }
        } else if (tagName == "displacement" || tagName == "vector_displacement" ||
                   tagName == "vectordisplacement") {
            std::string name = ExtractXmlAttr(tag, "name");
            if (name.empty()) name = "__disp_" + std::to_string(dispNodes.size());
            ParsedDispNode dn{};
            dn.name = name;
            dn.isVector = (tagName != "displacement");
            std::string sc = ExtractXmlAttr(tag, "scale");
            if (!sc.empty()) dn.scale = ParseFloatAttr(sc, 1.0f);
            std::string file = ExtractXmlAttr(tag, "file");
            if (!file.empty()) dn.directFile = file;
            dispNodes[name] = dn;
            if (firstDispName.empty()) firstDispName = name;
            if (!selfClosing) curDispNode = name;
        } else if (tagName == "/displacement" || tagName == "/vector_displacement" ||
                   tagName == "/vectordisplacement") {
            curDispNode.clear();
        } else if (tagName == "surfacematerial") {
            inSurfaceMat = !selfClosing;
        } else if (tagName == "/surfacematerial") {
            inSurfaceMat = false;
        } else if (tagName == "input") {
            std::string name = ExtractXmlAttr(tag, "name");
            std::string val = ExtractXmlAttr(tag, "value");
            std::string nodename = ExtractXmlAttr(tag, "nodename");
            std::string nodegraph = ExtractXmlAttr(tag, "nodegraph");
            std::string output = ExtractXmlAttr(tag, "output");

            if (inSurface && !name.empty() && !val.empty()) {
                inputs[name] = val;
            } else if (!curImageNode.empty() && name == "file" && !val.empty()) {
                imageFiles[curImageNode] = val;
                if (!curNodeGraph.empty()) graphOutFiles[curNodeGraph] = val;
            } else if (!curDispNode.empty()) {
                ParsedDispNode& dn = dispNodes[curDispNode];
                std::string lowName = ToLowerStr(name);
                if (lowName == "displacement" || lowName == "vector" || lowName == "height") {
                    if (!nodename.empty()) dn.mapRefNode = nodename;
                    if (!nodegraph.empty()) dn.mapRefGraph = nodegraph;
                    if (!output.empty()) dn.mapRefOutput = output;
                    std::string typeAttr = ToLowerStr(ExtractXmlAttr(tag, "type"));
                    if (typeAttr == "vector3") dn.isVector = true;
                    if (!val.empty() && nodename.empty() && nodegraph.empty()) {
                        char* endPtr = nullptr;
                        float numV = std::strtof(val.c_str(), &endPtr);
                        if (endPtr == val.c_str() || (*endPtr != '\0' && *endPtr != ',')) {
                            dn.directFile = val;
                        } else if (typeAttr == "float" && std::fabs(numV) > 0.0f) {
                            dn.scale *= numV;
                        }
                    }
                } else if (lowName == "scale" && !val.empty()) {
                    dn.scale = ParseFloatAttr(val, dn.scale);
                } else if (lowName == "midlevel" && !val.empty()) {
                    dn.midlevel = ParseFloatAttr(val, dn.midlevel);
                } else if (lowName == "space" && !val.empty()) {
                    dn.vectorObjectSpace = (ToLowerStr(val) == "object");
                }
            } else if (inSurfaceMat && name == "displacementshader" && !nodename.empty()) {
                matDispShaderName = nodename;
            }
        }
    }

    if (outDisp != nullptr && !dispNodes.empty()) {
        const std::string& chosen =
            (!matDispShaderName.empty() && dispNodes.find(matDispShaderName) != dispNodes.end())
                ? matDispShaderName
                : firstDispName;
        auto dit = dispNodes.find(chosen);
        if (dit != dispNodes.end()) {
            const ParsedDispNode& dn = dit->second;
            outDisp->scale = dn.scale;
            outDisp->midlevel = dn.midlevel;
            outDisp->isVector = dn.isVector;
            outDisp->vectorObjectSpace = dn.vectorObjectSpace;
            outDisp->valid = true;
            if (!dn.directFile.empty()) {
                outDisp->mapPath = dn.directFile;
            } else if (!dn.mapRefNode.empty()) {
                auto iit = imageFiles.find(dn.mapRefNode);
                if (iit != imageFiles.end()) outDisp->mapPath = iit->second;
            } else if (!dn.mapRefGraph.empty()) {
                if (!dn.mapRefOutput.empty()) {
                    std::string outKey = dn.mapRefGraph;
                    outKey.push_back(':');
                    outKey += dn.mapRefOutput;
                    auto git = graphOutFiles.find(outKey);
                    if (git != graphOutFiles.end()) outDisp->mapPath = git->second;
                }
                if (outDisp->mapPath.empty()) {
                    auto git = graphOutFiles.find(dn.mapRefGraph);
                    if (git != graphOutFiles.end()) outDisp->mapPath = git->second;
                }
            }
        }
    }

    if (!foundSurface && inputs.empty()) {
        if (!dispNodes.empty()) {
            *outMat = MakePrincipledMaterial(Vec3f(0.8f), 0.0f, 0.25f, 1.5f);
            if (outExt != nullptr) *outExt = matExt;
            return true;
        }
        return false;
    }

    Vec3f baseColor = ParseVec3Attr(inputs["base_color"], Vec3f(0.8f));
    float baseWeight = ParseFloatAttr(inputs["base"], 1.0f);
    if (inputs.count("base_weight") > 0) baseWeight = ParseFloatAttr(inputs["base_weight"], 1.0f);
    baseColor *= baseWeight;

    float metalness =
        Clamp(ParseFloatAttr(inputs["metalness"], ParseFloatAttr(inputs["base_metalness"], 0.0f)),
              0.0f, 1.0f);
    float rough = Clamp(ParseFloatAttr(inputs["specular_roughness"], 0.25f), 0.0f, 1.0f);
    float ior = fmaxf(1.01f, ParseFloatAttr(inputs["specular_IOR"],
                                            ParseFloatAttr(inputs["specular_ior"], 1.5f)));
    float transmission = Clamp(
        ParseFloatAttr(inputs["transmission"], ParseFloatAttr(inputs["transmission_weight"], 0.0f)),
        0.0f, 1.0f);
    float sssW =
        ParseFloatAttr(inputs["subsurface"], ParseFloatAttr(inputs["subsurface_weight"], 0.0f));

    float coatWeight = Clamp(
        ParseFloatAttr(inputs["coat"], ParseFloatAttr(inputs["coat_weight"], 0.0f)), 0.0f, 1.0f);
    float coatRough = Clamp(ParseFloatAttr(inputs["coat_roughness"], 0.1f), 0.0f, 1.0f);
    float coatIor =
        fmaxf(1.0f, ParseFloatAttr(inputs["coat_IOR"], ParseFloatAttr(inputs["coat_ior"], 1.5f)));
    float coatThickness = fmaxf(
        0.0f, ParseFloatAttr(inputs["coat_thickness"], ParseFloatAttr(inputs["thickness"], 0.01f)));
    Vec3f coatColor = ClampVec(ParseVec3Attr(inputs["coat_color"], Vec3f(1.0f)), 1e-4f, 1.0f);
    Vec3f coatSigma(0.0f);
    if (inputs.count("attenuation_sigma") > 0) {
        coatSigma = Max(ParseVec3Attr(inputs["attenuation_sigma"], Vec3f(0.0f)), Vec3f(0.0f));
    } else if (coatColor.x < 0.999f || coatColor.y < 0.999f || coatColor.z < 0.999f) {
        coatSigma = Vec3f(-std::log(coatColor.x), -std::log(coatColor.y), -std::log(coatColor.z));
    }

    GpuMaterial baseMat{};
    if (sssW > 0.1f) {
        Vec3f sssRad = ParseVec3Attr(inputs["subsurface_radius"], Vec3f(0.05f));
        float sssScale = fmaxf(1e-4f, ParseFloatAttr(inputs["subsurface_scale"], 1.0f));
        float sssAniso =
            Clamp(ParseFloatAttr(inputs["subsurface_anisotropy"], 0.0f), -0.99f, 0.99f);
        baseMat = MakeSubsurfaceMaterial(baseColor, sssRad * sssW, ior, sssAniso);
        baseMat.roughness = rough;
        baseMat.roughnessV = rough;
        matExt.sssScale = sssScale;
        std::string sssType;
        if (inputs.count("subsurface_type") > 0) {
            sssType = inputs["subsurface_type"];
        } else if (inputs.count("subsurface_mode") > 0) {
            sssType = inputs["subsurface_mode"];
        }
        sssType = ToLowerStr(sssType);
        if (sssType == "diffusion" || sssType == "burley") {
            matExt.sssMode = 2u;
        } else if (sssType == "standard" || sssType == "classical") {
            matExt.sssMode = 1u;
        } else {
            matExt.sssMode = 0u;
        }
        if (MaterialExtHasNonDefault(matExt)) {
            baseMat.flags |= kMatFlagHasExt;
        }
    } else if (transmission > 0.5f && metalness < 0.2f) {
        baseMat = MakeGlassMaterial(baseColor, ior, rough);
    } else if (isExplicitLayer && metalness <= 0.01f) {
        baseMat = MakeMatteMaterial(
            baseColor, Clamp(ParseFloatAttr(inputs["diffuse_roughness"], 0.0f), 0.0f, 1.0f));
    } else {
        baseMat = MakePrincipledMaterial(baseColor, metalness, rough, ior);
    }

    float sheenW = Clamp(
        ParseFloatAttr(inputs["sheen"], ParseFloatAttr(inputs["fuzz_weight"], 0.0f)), 0.0f, 1.0f);
    if (sheenW > 0.0f) {
        baseMat.sheenColor =
            ParseVec3Attr(inputs["sheen_color"], ParseVec3Attr(inputs["fuzz_color"], Vec3f(1.0f))) *
            sheenW;
        baseMat.sheenRoughness =
            Clamp(ParseFloatAttr(inputs["sheen_roughness"],
                                 ParseFloatAttr(inputs["fuzz_roughness"], 0.35f)),
                  0.02f, 1.0f);
    }

    float thinFilmThick = ParseFloatAttr(inputs["thin_film_thickness"], 0.0f);
    float thinFilmW = ParseFloatAttr(inputs["thin_film_weight"], 1.0f);
    float thinFilmIor = fmaxf(1.05f, ParseFloatAttr(inputs["thin_film_ior"], 1.4f));
    if (thinFilmThick > 1.0f && thinFilmW > 1e-4f) {
        baseMat.iridescenceThicknessNm = thinFilmThick;
        baseMat.iridescence = Clamp(thinFilmW, 0.0f, 1.0f);
        baseMat.iridescenceIor = thinFilmIor;
    }

    baseMat.dispersionAbbe = fmaxf(0.0f, ParseFloatAttr(inputs["dispersion_abbe_number"], 0.0f));

    bool promoteToLayered =
        isExplicitLayer || (outMaterials != nullptr && coatWeight >= 0.99f && sssW <= 0.1f);
    if (promoteToLayered) {
        uint32_t botId = 0xFFFFFFFFu;
        if (outMaterials != nullptr) {
            botId = static_cast<uint32_t>(outMaterials->size());
            outMaterials->push_back(baseMat);
        }
        *outMat = MakeLayeredMaterial(botId, coatIor, coatRough, coatThickness, coatSigma);
        outMat->albedo = baseMat.albedo;
        if (thinFilmThick > 1.0f && thinFilmW > 1e-4f) {
            outMat->iridescenceThicknessNm = thinFilmThick;
            outMat->iridescence = Clamp(thinFilmW, 0.0f, 1.0f);
            outMat->iridescenceIor = thinFilmIor;
        }
        if (outExt != nullptr) *outExt = matExt;
        return true;
    }

    baseMat.clearcoat = coatWeight;
    baseMat.clearcoatRoughness = Clamp(coatRough, 0.01f, 1.0f);
    *outMat = baseMat;
    if (outExt != nullptr) *outExt = matExt;
    return true;
}

bool LoadMaterialXFile(const std::string& path, GpuMaterial* outMat,
                       std::vector<GpuMaterial>* outMaterials, GpuMaterialExt* outExt,
                       MaterialXDisplacement* outDisp) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    if (!LoadMaterialXString(ss.str(), outMat, outMaterials, outExt, outDisp)) {
        return false;
    }
    if (outDisp != nullptr && outDisp->valid && !outDisp->mapPath.empty()) {
        std::filesystem::path mp(outDisp->mapPath);
        if (mp.is_relative()) {
            std::filesystem::path resolved = std::filesystem::path(path).parent_path() / mp;
            if (std::filesystem::exists(resolved)) {
                outDisp->mapPath = resolved.string();
            }
        }
    }
    return true;
}

bool LoadMaterialXString(const std::string& xmlContent, MaterialXResult* outResult) {
    if (outResult == nullptr) return false;
    *outResult = MaterialXResult{};
    return LoadMaterialXString(xmlContent, &outResult->material, &outResult->extraMaterials,
                               &outResult->materialExt, &outResult->displacement);
}

bool LoadMaterialXFile(const std::string& path, MaterialXResult* outResult) {
    if (outResult == nullptr) return false;
    *outResult = MaterialXResult{};
    return LoadMaterialXFile(path, &outResult->material, &outResult->extraMaterials,
                             &outResult->materialExt, &outResult->displacement);
}

uint32_t AppendMaterialXResult(SceneData* scene, const MaterialXResult& mres) {
    if (scene == nullptr) return 0u;
    const uint32_t newMatId = static_cast<uint32_t>(scene->materials.size());
    GpuMaterial gm = mres.material;
    std::vector<GpuMaterial> extras = mres.extraMaterials;
    if (!extras.empty()) {
        const uint32_t extraBase = newMatId + 1u;
        if (gm.layerBottomMatId != 0xFFFFFFFFu) {
            gm.layerBottomMatId += extraBase;
        }
        for (GpuMaterial& em : extras) {
            if (em.layerBottomMatId != 0xFFFFFFFFu) {
                em.layerBottomMatId += extraBase;
            }
        }
    }
    scene->materials.push_back(gm);
    if (!extras.empty()) {
        scene->materials.insert(scene->materials.end(), extras.begin(), extras.end());
    }
    GpuMaterialExt defExt{};
    InitDefaultMaterialExt(&defExt);
    if (scene->materialExt.size() <= newMatId) {
        scene->materialExt.resize(static_cast<size_t>(newMatId) + 1u, defExt);
    }
    scene->materialExt[newMatId] = mres.materialExt;
    if (scene->materialExt.size() < scene->materials.size()) {
        scene->materialExt.resize(scene->materials.size(), defExt);
    }
    return newMatId;
}

} // namespace pbrt
