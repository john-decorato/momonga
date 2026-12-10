#include "scene/loaders/mtlx_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>

namespace pbrt {

namespace {

std::string ExtractXmlAttr(const std::string& tag, const std::string& attrName) {
    std::string pat = attrName + "=";
    size_t pos = tag.find(pat);
    if (pos == std::string::npos) return "";
    size_t q = pos + pat.size();
    while (q < tag.size() && std::isspace(static_cast<unsigned char>(tag[q])))
        ++q;
    if (q >= tag.size() || (tag[q] != '"' && tag[q] != '\'')) return "";
    char quote = tag[q];
    size_t endQ = tag.find(quote, q + 1);
    if (endQ == std::string::npos) return "";
    return tag.substr(q + 1, endQ - q - 1);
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

} // namespace

bool LoadMaterialXString(const std::string& xmlContent, GpuMaterial* outMat,
                         std::vector<GpuMaterial>* outMaterials, GpuMaterialExt* outExt) {
    if (outMat == nullptr || xmlContent.empty()) return false;
    GpuMaterialExt matExt{};
    InitDefaultMaterialExt(&matExt);

    bool foundSurface = false;
    bool isExplicitLayer = false;
    std::unordered_map<std::string, std::string> inputs;

    size_t pos = 0;
    while (pos < xmlContent.size()) {
        size_t lt = xmlContent.find('<', pos);
        if (lt == std::string::npos) break;
        size_t gt = xmlContent.find('>', lt + 1);
        if (gt == std::string::npos) break;
        std::string tag = xmlContent.substr(lt + 1, gt - lt - 1);
        pos = gt + 1;

        if (tag.find("standard_surface") != std::string::npos ||
            tag.find("open_pbr_surface") != std::string::npos) {
            foundSurface = true;
        } else if (tag.rfind("layer ", 0) == 0 || tag == "layer" ||
                   tag.find("dielectric_bsdf") != std::string::npos) {
            foundSurface = true;
            isExplicitLayer = true;
        } else if (foundSurface && (tag.rfind("/standard_surface", 0) == 0 ||
                                    tag.rfind("/open_pbr_surface", 0) == 0)) {
            break;
        } else if (foundSurface && tag.rfind("input", 0) == 0) {
            std::string name = ExtractXmlAttr(tag, "name");
            std::string val = ExtractXmlAttr(tag, "value");
            if (!name.empty() && !val.empty()) {
                inputs[name] = val;
            }
        }
    }

    if (!foundSurface && inputs.empty()) return false;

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
        std::transform(sssType.begin(), sssType.end(), sssType.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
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
        return true;
    }

    baseMat.clearcoat = coatWeight;
    baseMat.clearcoatRoughness = Clamp(coatRough, 0.01f, 1.0f);
    *outMat = baseMat;
    if (outExt != nullptr) *outExt = matExt;
    return true;
}

bool LoadMaterialXFile(const std::string& path, GpuMaterial* outMat,
                       std::vector<GpuMaterial>* outMaterials, GpuMaterialExt* outExt) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    return LoadMaterialXString(ss.str(), outMat, outMaterials, outExt);
}

} // namespace pbrt
