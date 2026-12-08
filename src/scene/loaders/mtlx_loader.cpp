#include "scene/loaders/mtlx_loader.hpp"

#include <algorithm>
#include <cctype>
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

bool LoadMaterialXString(const std::string& xmlContent, GpuMaterial* outMat) {
    if (outMat == nullptr || xmlContent.empty()) return false;

    bool foundSurface = false;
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

    if (transmission > 0.5f && metalness < 0.2f) {
        *outMat = MakeGlassMaterial(baseColor, ior, rough);
    } else {
        *outMat = MakePrincipledMaterial(baseColor, metalness, rough, ior);
    }

    outMat->clearcoat = Clamp(
        ParseFloatAttr(inputs["coat"], ParseFloatAttr(inputs["coat_weight"], 0.0f)), 0.0f, 1.0f);
    outMat->clearcoatRoughness = Clamp(ParseFloatAttr(inputs["coat_roughness"], 0.1f), 0.01f, 1.0f);

    float sheenW = Clamp(ParseFloatAttr(inputs["sheen"], 0.0f), 0.0f, 1.0f);
    if (sheenW > 0.0f) {
        outMat->sheenColor = ParseVec3Attr(inputs["sheen_color"], Vec3f(1.0f)) * sheenW;
        outMat->sheenRoughness =
            Clamp(ParseFloatAttr(inputs["sheen_roughness"], 0.35f), 0.02f, 1.0f);
    }

    outMat->iridescenceThicknessNm = ParseFloatAttr(inputs["thin_film_thickness"], 0.0f);
    if (outMat->iridescenceThicknessNm > 1.0f) {
        outMat->iridescence = 1.0f;
        outMat->iridescenceIor = fmaxf(1.05f, ParseFloatAttr(inputs["thin_film_ior"], 1.4f));
    }

    outMat->dispersionAbbe = fmaxf(0.0f, ParseFloatAttr(inputs["dispersion_abbe_number"], 0.0f));

    float sssW = ParseFloatAttr(inputs["subsurface"], 0.0f);
    if (sssW > 0.1f) {
        Vec3f sssRad = ParseVec3Attr(inputs["subsurface_radius"], Vec3f(0.05f));
        *outMat = MakeSubsurfaceMaterial(baseColor, sssRad * sssW, ior);
    }
    return true;
}

bool LoadMaterialXFile(const std::string& path, GpuMaterial* outMat) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    return LoadMaterialXString(ss.str(), outMat);
}

} // namespace pbrt
