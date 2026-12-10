#include "scene/loaders/usd_loader.hpp"

#include "core/transform.hpp"
#include "lights/ies_loader.hpp"
#include "media/volume_grid.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace pbrt {

namespace {

std::string TrimStr(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b])))
        ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])))
        --e;
    return s.substr(b, e - b);
}

std::string StripUsdComments(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    bool inStr = false;
    for (size_t i = 0; i < src.size(); ++i) {
        char c = src[i];
        if (c == '"') {
            inStr = !inStr;
            out.push_back(c);
        } else if (!inStr && c == '#') {
            while (i < src.size() && src[i] != '\n')
                ++i;
            out.push_back('\n');
        } else {
            out.push_back(c);
        }
    }
    return out;
}

std::vector<float> ParseNumberList(const std::string& text) {
    std::vector<float> vals;
    const char* p = text.c_str();
    while (*p != '\0') {
        while (*p != '\0' && (std::isspace(static_cast<unsigned char>(*p)) || *p == '(' ||
                              *p == ')' || *p == '[' || *p == ']' || *p == ',')) {
            ++p;
        }
        if (*p == '\0') break;
        char* endPtr = nullptr;
        float v = std::strtof(p, &endPtr);
        if (endPtr == p) {
            ++p;
        } else {
            vals.push_back(v);
            p = endPtr;
        }
    }
    return vals;
}

std::vector<int> ParseIntList(const std::string& text) {
    std::vector<int> vals;
    const char* p = text.c_str();
    while (*p != '\0') {
        while (*p != '\0' && (std::isspace(static_cast<unsigned char>(*p)) || *p == '[' ||
                              *p == ']' || *p == ',')) {
            ++p;
        }
        if (*p == '\0') break;
        char* endPtr = nullptr;
        long v = std::strtol(p, &endPtr, 10);
        if (endPtr == p) {
            ++p;
        } else {
            vals.push_back(static_cast<int>(v));
            p = endPtr;
        }
    }
    return vals;
}

std::string ExtractQuoted(const std::string& s) {
    size_t a = s.find('"');
    if (a == std::string::npos) return "";
    size_t b = s.find('"', a + 1);
    if (b == std::string::npos) return "";
    return s.substr(a + 1, b - a - 1);
}

std::string ExtractAnglePath(const std::string& s) {
    size_t a = s.find('<');
    if (a == std::string::npos) return "";
    size_t b = s.find('>', a + 1);
    if (b == std::string::npos) return "";
    return s.substr(a + 1, b - a - 1);
}

std::string ExtractUsdAssetPath(const std::string& s) {
    size_t a = s.find('@');
    if (a != std::string::npos) {
        size_t b = s.find('@', a + 1);
        if (b != std::string::npos) return s.substr(a + 1, b - a - 1);
    }
    std::string quoted = ExtractQuoted(s);
    if (!quoted.empty()) return quoted;
    return ExtractAnglePath(s);
}

bool ParseUsdBool(const std::string& s) {
    std::string t = TrimStr(s);
    for (char& c : t) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (t == "true") return true;
    if (t == "false") return false;
    return std::strtol(t.c_str(), nullptr, 10) != 0;
}

std::string ExtractAfterEquals(const std::string& stmt, const std::string& fullBody,
                               size_t stmtPos) {
    size_t eq = stmt.find('=');
    if (eq == std::string::npos) return "";
    std::string rhs = TrimStr(stmt.substr(eq + 1));
    if (!rhs.empty() && rhs.front() == '[' && rhs.find(']') == std::string::npos) {
        size_t absStart = stmtPos + eq + 1;
        size_t closeBracket = fullBody.find(']', absStart);
        if (closeBracket != std::string::npos) {
            rhs = fullBody.substr(absStart, closeBracket - absStart + 1);
        }
    }
    return rhs;
}

struct UsdScope {
    std::string type;
    std::string name;
    std::string primPath;
    std::string parentPath;
    Mat4f localXform = Mat4f::Identity();
    Mat4f worldXform = Mat4f::Identity();
    std::vector<Point3f> points;
    std::vector<int> faceCounts;
    std::vector<int> faceIndices;
    std::vector<Normal3f> normals;
    std::vector<Vec2f> uvs;
    std::string matBinding;
    bool hasMaterialProps = false;
    Vec3f diffuseColor{0.65f, 0.65f, 0.65f};
    float metallic = 0.0f;
    float roughness = 0.4f;
    float ior = 1.5f;
    float opacity = 1.0f;
    float clearcoat = 0.0f;
    float clearcoatRoughness = 0.1f;
    Vec3f emissiveColor{0.0f};
    float lightIntensity = 1.0f;
    float lightExposure = 0.0f;
    float lightRadius = 0.25f;
    float rectWidth = 1.0f;
    float rectHeight = 1.0f;
    Vec3f lightColor{1.0f};
    bool treatAsPoint = false;
    bool hasConeAngle = false;
    float coneAngleDeg = 90.0f;
    float coneSoftness = 0.0f;
    std::string iesFile;
    bool iesNormalize = false;
    std::string goboFile;
    bool hasGoboAspect = false;
    float goboAspect = 1.0f;
    float goboRollDeg = 0.0f;
    std::string rectTexFile;
    float focalLength = 50.0f;
    float focusDistance = 1e6f;
    float fStop = 0.0f;
    std::string vdbFilePath;
    std::string vdbFieldName;
};

void ParseUsdBlock(const std::string& src, size_t start, size_t end, const std::string& parentPath,
                   const Mat4f& parentXform, std::vector<UsdScope>* allPrims) {
    size_t i = start;
    UsdScope* curMatOwner = nullptr;
    if (!allPrims->empty() && allPrims->back().primPath == parentPath) {
        curMatOwner = &allPrims->back();
    }

    while (i < end) {
        while (i < end && std::isspace(static_cast<unsigned char>(src[i])))
            ++i;
        if (i >= end) break;

        if (src.compare(i, 3, "def") == 0 &&
            (i + 3 >= end || std::isspace(static_cast<unsigned char>(src[i + 3])))) {
            size_t brace = src.find('{', i);
            if (brace == std::string::npos || brace >= end) break;
            std::string header = TrimStr(src.substr(i, brace - i));

            // Header format: def TypeName "PrimName"
            std::istringstream iss(header);
            std::string kw, primType;
            iss >> kw >> primType;
            std::string primName = ExtractQuoted(header);
            if (primName.empty()) primName = "Prim";

            // Find optional metadata (...) before '{'
            size_t metaStart = header.find('(');
            if (metaStart != std::string::npos && primName == "Prim") {
                std::string beforeMeta = TrimStr(header.substr(0, metaStart));
                primName = ExtractQuoted(beforeMeta);
            }

            // Skip header metadata parens matching inside outer block cleanly
            int depth = 1;
            size_t b = brace + 1;
            while (b < end && depth > 0) {
                if (src[b] == '{')
                    ++depth;
                else if (src[b] == '}')
                    --depth;
                ++b;
            }
            size_t blockClose = (b > brace) ? (b - 1) : end;

            UsdScope sc;
            sc.type = primType;
            sc.name = primName;
            sc.primPath = (parentPath == "/" ? "" : parentPath) + "/" + primName;
            sc.parentPath = parentPath;
            sc.worldXform = parentXform;

            // Pre-scan attributes in [brace+1, blockClose) before child defs to get local xform
            size_t p = brace + 1;
            while (p < blockClose) {
                while (p < blockClose && std::isspace(static_cast<unsigned char>(src[p])))
                    ++p;
                if (p >= blockClose) break;
                if (src.compare(p, 3, "def") == 0 &&
                    (p + 3 >= blockClose || std::isspace(static_cast<unsigned char>(src[p + 3])))) {
                    size_t childBrace = src.find('{', p);
                    if (childBrace == std::string::npos || childBrace >= blockClose) break;
                    int cd = 1;
                    size_t cp = childBrace + 1;
                    while (cp < blockClose && cd > 0) {
                        if (src[cp] == '{')
                            ++cd;
                        else if (src[cp] == '}')
                            --cd;
                        ++cp;
                    }
                    p = cp;
                    continue;
                }
                size_t lineEnd = src.find('\n', p);
                if (lineEnd == std::string::npos || lineEnd > blockClose) lineEnd = blockClose;
                std::string line = TrimStr(src.substr(p, lineEnd - p));
                std::string rhs = ExtractAfterEquals(line, src, p);
                size_t advancePos = lineEnd + 1;
                if (line.find('=') != std::string::npos && rhs.find(']') != std::string::npos &&
                    line.find(']') == std::string::npos) {
                    size_t rb = src.find(']', p);
                    if (rb != std::string::npos && rb < blockClose) advancePos = rb + 1;
                }

                if (line.find("xformOp:transform") != std::string::npos) {
                    auto m = ParseNumberList(rhs);
                    if (m.size() >= 16) {
                        Mat4f mat;
                        // USD uses row-vector row-major matrices -> transpose to column-vector
                        // Mat4f
                        for (int r = 0; r < 4; ++r)
                            for (int c = 0; c < 4; ++c)
                                mat(r, c) = m[static_cast<size_t>(c) * 4u + static_cast<size_t>(r)];
                        sc.localXform = sc.localXform * mat;
                    }
                } else if (line.find("xformOp:translate") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (v.size() >= 3)
                        sc.localXform = sc.localXform * Mat4f::Translate({v[0], v[1], v[2]});
                } else if (line.find("xformOp:rotateXYZ") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (v.size() >= 3) {
                        sc.localXform = sc.localXform * Mat4f::Rotate(v[2], {0.0f, 0.0f, 1.0f}) *
                                        Mat4f::Rotate(v[1], {0.0f, 1.0f, 0.0f}) *
                                        Mat4f::Rotate(v[0], {1.0f, 0.0f, 0.0f});
                    }
                } else if (line.find("xformOp:scale") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (v.size() >= 3)
                        sc.localXform = sc.localXform * Mat4f::Scale({v[0], v[1], v[2]});
                } else if (line.find("points") != std::string::npos &&
                           line.find("[]") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    for (size_t k = 0; k + 2 < v.size(); k += 3) {
                        sc.points.emplace_back(v[k], v[k + 1], v[k + 2]);
                    }
                } else if (line.find("faceVertexCounts") != std::string::npos) {
                    sc.faceCounts = ParseIntList(rhs);
                } else if (line.find("faceVertexIndices") != std::string::npos) {
                    sc.faceIndices = ParseIntList(rhs);
                } else if (line.find("normals") != std::string::npos &&
                           line.find("[]") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    for (size_t k = 0; k + 2 < v.size(); k += 3) {
                        sc.normals.emplace_back(Normalize(Vec3f(v[k], v[k + 1], v[k + 2])));
                    }
                } else if (line.find("primvars:st") != std::string::npos &&
                           line.find("[]") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    for (size_t k = 0; k + 1 < v.size(); k += 2) {
                        sc.uvs.emplace_back(v[k], v[k + 1]);
                    }
                } else if (line.find("material:binding") != std::string::npos) {
                    sc.matBinding = ExtractAnglePath(rhs);
                } else if (line.find("inputs:diffuseColor") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (v.size() >= 3 && curMatOwner != nullptr) {
                        curMatOwner->diffuseColor = Vec3f(v[0], v[1], v[2]);
                        curMatOwner->hasMaterialProps = true;
                    }
                } else if (line.find("inputs:metallic") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty() && curMatOwner != nullptr) {
                        curMatOwner->metallic = v[0];
                        curMatOwner->hasMaterialProps = true;
                    }
                } else if (line.find("inputs:roughness") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty() && curMatOwner != nullptr) {
                        curMatOwner->roughness = v[0];
                        curMatOwner->hasMaterialProps = true;
                    }
                } else if (line.find("inputs:ior") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty() && curMatOwner != nullptr) {
                        curMatOwner->ior = v[0];
                        curMatOwner->hasMaterialProps = true;
                    }
                } else if (line.find("inputs:opacity") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty() && curMatOwner != nullptr) {
                        curMatOwner->opacity = v[0];
                        curMatOwner->hasMaterialProps = true;
                    }
                } else if (line.find("inputs:clearcoatRoughness") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty() && curMatOwner != nullptr)
                        curMatOwner->clearcoatRoughness = v[0];
                } else if (line.find("inputs:clearcoat") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty() && curMatOwner != nullptr) curMatOwner->clearcoat = v[0];
                } else if (line.find("inputs:emissiveColor") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (v.size() >= 3 && curMatOwner != nullptr) {
                        curMatOwner->emissiveColor = Vec3f(v[0], v[1], v[2]);
                        curMatOwner->hasMaterialProps = true;
                    }
                } else if (line.find("inputs:intensity") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty()) sc.lightIntensity = v[0];
                } else if (line.find("inputs:exposure") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty()) sc.lightExposure = v[0];
                } else if (line.find("inputs:radius") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty()) sc.lightRadius = v[0];
                } else if (line.find("inputs:width") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty()) sc.rectWidth = v[0];
                } else if (line.find("inputs:height") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty()) sc.rectHeight = v[0];
                } else if (line.find("inputs:color") != std::string::npos &&
                           line.find("colorTemperature") == std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (v.size() >= 3) sc.lightColor = Vec3f(v[0], v[1], v[2]);
                } else if (line.find("treatAsPoint") != std::string::npos) {
                    sc.treatAsPoint = ParseUsdBool(rhs);
                } else if (line.find("inputs:shaping:cone:angle") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty()) {
                        sc.coneAngleDeg = v[0];
                        sc.hasConeAngle = true;
                    }
                } else if (line.find("inputs:shaping:cone:softness") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty()) sc.coneSoftness = v[0];
                } else if (line.find("inputs:shaping:ies:file") != std::string::npos) {
                    sc.iesFile = ExtractUsdAssetPath(rhs);
                } else if (line.find("inputs:shaping:ies:normalize") != std::string::npos) {
                    sc.iesNormalize = ParseUsdBool(rhs);
                } else if (line.find("inputs:shaping:gobo:file") != std::string::npos) {
                    sc.goboFile = ExtractUsdAssetPath(rhs);
                } else if (line.find("inputs:shaping:gobo:aspect") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty()) {
                        sc.goboAspect = v[0];
                        sc.hasGoboAspect = true;
                    }
                } else if (line.find("inputs:shaping:gobo:roll") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty()) sc.goboRollDeg = v[0];
                } else if (line.find("inputs:texture:file") != std::string::npos) {
                    sc.rectTexFile = ExtractUsdAssetPath(rhs);
                } else if (line.find("focalLength") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty()) sc.focalLength = v[0];
                } else if (line.find("focusDistance") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty()) sc.focusDistance = v[0];
                } else if (line.find("fStop") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty()) sc.fStop = v[0];
                } else if (line.find("filePath") != std::string::npos) {
                    sc.vdbFilePath = ExtractUsdAssetPath(rhs);
                } else if (line.find("fieldName") != std::string::npos) {
                    sc.vdbFieldName = ExtractQuoted(rhs);
                }
                p = advancePos;
            }

            sc.worldXform = parentXform * sc.localXform;
            size_t myIdx = allPrims->size();
            allPrims->push_back(sc);
            ParseUsdBlock(src, brace + 1, blockClose, sc.primPath, sc.worldXform, allPrims);
            i = blockClose + 1;
            (void)myIdx;
        } else {
            size_t nl = src.find('\n', i);
            i = (nl == std::string::npos) ? end : (nl + 1);
        }
    }
}

} // namespace

bool LoadUsdFromString(const std::string& content, const std::string& baseDir,
                       SceneData* outScene) {
    if (outScene == nullptr || content.empty()) return false;
    std::string clean = StripUsdComments(content);

    std::vector<UsdScope> prims;
    ParseUsdBlock(clean, 0, clean.size(), "/", Mat4f::Identity(), &prims);
    if (prims.empty()) return false;

    std::unordered_map<std::string, uint32_t> matPathToId;
    uint32_t defaultMatId = static_cast<uint32_t>(outScene->materials.size());
    outScene->materials.push_back(MakePrincipledMaterial(Vec3f(0.7f), 0.0f, 0.4f));

    for (const UsdScope& s : prims) {
        if (s.type == "Material") {
            GpuMaterial gm{};
            if (s.opacity < 0.5f && s.metallic < 0.2f) {
                gm = MakeGlassMaterial(s.diffuseColor, s.ior, s.roughness);
            } else {
                gm = MakePrincipledMaterial(s.diffuseColor, s.metallic, s.roughness, s.ior);
                gm.clearcoat = s.clearcoat;
                gm.clearcoatRoughness = s.clearcoatRoughness;
            }
            matPathToId[s.primPath] = static_cast<uint32_t>(outScene->materials.size());
            outScene->materials.push_back(gm);
        }
    }

    for (const UsdScope& s : prims) {
        if (s.type == "Mesh" && !s.points.empty() && !s.faceIndices.empty()) {
            uint32_t matId = defaultMatId;
            if (!s.matBinding.empty()) {
                auto mit = matPathToId.find(s.matBinding);
                if (mit != matPathToId.end()) matId = mit->second;
            }
            Mat4f invXform = s.worldXform.Inverse();
            std::vector<Point3f> wPts(s.points.size());
            for (size_t k = 0; k < s.points.size(); ++k) {
                wPts[k] = s.worldXform.TransformPoint(s.points[k]);
            }

            size_t idxCursor = 0;
            std::vector<int> fallbackCounts;
            const std::vector<int>* counts = &s.faceCounts;
            if (counts->empty()) {
                fallbackCounts.assign(s.faceIndices.size() / 3u, 3);
                counts = &fallbackCounts;
            }
            for (int fc : *counts) {
                if (fc < 3 || idxCursor + static_cast<size_t>(fc) > s.faceIndices.size()) {
                    idxCursor += static_cast<size_t>(std::max(0, fc));
                    continue;
                }
                int i0 = s.faceIndices[idxCursor];
                for (int t = 1; t + 1 < fc; ++t) {
                    int i1 = s.faceIndices[idxCursor + static_cast<size_t>(t)];
                    int i2 = s.faceIndices[idxCursor + static_cast<size_t>(t + 1)];
                    if (i0 < 0 || i1 < 0 || i2 < 0 || static_cast<size_t>(i0) >= wPts.size() ||
                        static_cast<size_t>(i1) >= wPts.size() ||
                        static_cast<size_t>(i2) >= wPts.size()) {
                        continue;
                    }
                    Vec3f gn = Cross(wPts[i1] - wPts[i0], wPts[i2] - wPts[i0]);
                    if (LengthSquared(gn) < 1e-16f) continue;
                    Normal3f flatN = Normalize(gn);
                    Normal3f n0 = (s.normals.size() == s.points.size())
                                      ? s.worldXform.TransformNormal(s.normals[i0], invXform)
                                      : flatN;
                    Normal3f n1 = (s.normals.size() == s.points.size())
                                      ? s.worldXform.TransformNormal(s.normals[i1], invXform)
                                      : flatN;
                    Normal3f n2 = (s.normals.size() == s.points.size())
                                      ? s.worldXform.TransformNormal(s.normals[i2], invXform)
                                      : flatN;
                    Vec2f uv0 = (s.uvs.size() == s.points.size()) ? s.uvs[i0] : Vec2f(0.0f);
                    Vec2f uv1 = (s.uvs.size() == s.points.size()) ? s.uvs[i1] : Vec2f(0.0f);
                    Vec2f uv2 = (s.uvs.size() == s.points.size()) ? s.uvs[i2] : Vec2f(0.0f);
                    AddTriangle(*outScene, wPts[i0], wPts[i1], wPts[i2], n0, n1, n2, uv0, uv1, uv2,
                                matId);
                }
                idxCursor += static_cast<size_t>(fc);
            }
        } else if (s.type == "SphereLight" || s.type == "DiskLight") {
            auto resolveAsset = [&](const std::string& rel) -> std::string {
                if (rel.empty()) return "";
                std::filesystem::path p(rel);
                if (p.is_relative() && !baseDir.empty()) {
                    return (std::filesystem::path(baseDir) / p).string();
                }
                return p.string();
            };
            Vec3f baseColorInt = s.lightColor * s.lightIntensity * std::exp2(s.lightExposure);
            GpuPunctualLight pl{};
            if (s.type == "DiskLight") {
                pl.type = static_cast<uint32_t>(PunctualLightType::kDisk);
            } else {
                pl.type = static_cast<uint32_t>(s.treatAsPoint ? PunctualLightType::kPoint
                                                               : PunctualLightType::kSphere);
            }
            pl.position = s.worldXform.TransformPoint(Point3f(0.0f));
            Vec3f dir = s.worldXform.TransformVector(Vec3f(0.0f, 0.0f, -1.0f));
            pl.direction =
                (LengthSquared(dir) > 1e-12f) ? Normalize(dir) : Vec3f(0.0f, 0.0f, -1.0f);
            Vec3f eu = s.worldXform.TransformVector(Vec3f(1.0f, 0.0f, 0.0f));
            pl.edgeU = (LengthSquared(eu) > 1e-12f) ? Normalize(eu) : Vec3f(1.0f, 0.0f, 0.0f);
            pl.colorIntensity = baseColorInt;
            pl.radius = std::max(0.01f, s.lightRadius);

            if (s.hasConeAngle) {
                pl.type = static_cast<uint32_t>(PunctualLightType::kSpot);
                float outerDeg = Clamp(s.coneAngleDeg, 0.0f, 180.0f);
                float soft = Clamp(s.coneSoftness, 0.0f, 1.0f);
                float innerDeg = outerDeg * (1.0f - soft);
                pl.cosOuter = std::cos(Radians(outerDeg));
                pl.cosInner = std::cos(Radians(innerDeg));
            }
            const std::string goboRel =
                !s.goboFile.empty() ? s.goboFile : (s.hasConeAngle ? s.rectTexFile : "");
            if (!s.iesFile.empty()) {
                std::string iesPath = resolveAsset(s.iesFile);
                HostTexture iesTex;
                IESProfileInfo info{};
                if (LoadIESProfileFromFile(iesPath, &iesTex, nullptr, &info, 0.0f, baseDir)) {
                    int32_t texId = static_cast<int32_t>(outScene->textures.size());
                    outScene->textures.push_back(std::move(iesTex));
                    pl.SetProfileTexId(texId);
                    pl.flags |= kPunctualFlagScalarProfile;
                    if (s.iesNormalize) {
                        pl.colorIntensity =
                            pl.colorIntensity * (1.0f / std::max(1e-6f, info.fluxScale));
                    } else {
                        pl.colorIntensity *= info.tiltMultiplier;
                    }
                }
            } else if (!goboRel.empty()) {
                std::string goboPath = resolveAsset(goboRel);
                HostTexture goboTex;
                if (LoadTextureFromFile(goboPath, true, &goboTex)) {
                    goboTex.wrap = TextureWrap::kBlack;
                    goboTex.wrapV = TextureWrap::kBlack;
                    float texAspect = (goboTex.height > 0u) ? (static_cast<float>(goboTex.width) /
                                                               static_cast<float>(goboTex.height))
                                                            : 1.0f;
                    int32_t texId = static_cast<int32_t>(outScene->textures.size());
                    outScene->textures.push_back(std::move(goboTex));
                    pl.SetProfileTexId(texId);
                    pl.type = static_cast<uint32_t>(PunctualLightType::kSpot);
                    pl.flags |= kPunctualFlagGobo;
                    pl.goboAspect = s.hasGoboAspect ? std::max(1e-4f, s.goboAspect) : texAspect;
                    pl.goboRollRad = Radians(s.goboRollDeg);
                    if (!s.hasConeAngle) {
                        pl.cosOuter = std::cos(Radians(45.0f));
                        pl.cosInner = pl.cosOuter;
                    }
                }
            }
            outScene->punctualLights.push_back(pl);
        } else if (s.type == "PortalLight") {
            Vec3f edgeU = s.worldXform.TransformVector(Vec3f(s.rectWidth, 0.0f, 0.0f));
            Vec3f edgeV = s.worldXform.TransformVector(Vec3f(0.0f, s.rectHeight, 0.0f));
            Point3f center = s.worldXform.TransformPoint(Point3f(0.0f));
            Point3f v0 = center - 0.5f * edgeU - 0.5f * edgeV;
            Point3f v1 = v0 + edgeU;
            Point3f v2 = v1 + edgeV;
            Point3f v3 = v0 + edgeV;
            GpuPortalLight portal = MakePortalLight(v0, v1, v2, v3);
            if (portal.area > 1e-8f) {
                outScene->portals.push_back(portal);
            }
        } else if (s.type == "DistantLight") {
            GpuPunctualLight pl{};
            pl.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
            Vec3f dir = s.worldXform.TransformVector(Vec3f(0.0f, 0.0f, -1.0f));
            pl.direction =
                (LengthSquared(dir) > 1e-12f) ? Normalize(dir) : Vec3f(0.0f, 0.0f, -1.0f);
            pl.colorIntensity = s.lightColor * s.lightIntensity * std::exp2(s.lightExposure);
            outScene->punctualLights.push_back(pl);
        } else if (s.type == "RectLight") {
            GpuPunctualLight pl{};
            pl.type = static_cast<uint32_t>(PunctualLightType::kQuad);
            Vec3f dir = s.worldXform.TransformVector(Vec3f(0.0f, 0.0f, -1.0f));
            pl.direction =
                (LengthSquared(dir) > 1e-12f) ? Normalize(dir) : Vec3f(0.0f, 0.0f, -1.0f);
            pl.edgeU = s.worldXform.TransformVector(Vec3f(s.rectWidth, 0.0f, 0.0f));
            pl.edgeV = s.worldXform.TransformVector(Vec3f(0.0f, s.rectHeight, 0.0f));
            Point3f center = s.worldXform.TransformPoint(Point3f(0.0f));
            pl.position = center - 0.5f * pl.edgeU - 0.5f * pl.edgeV;
            pl.colorIntensity = s.lightColor * s.lightIntensity * std::exp2(s.lightExposure);
            if (!s.rectTexFile.empty()) {
                std::filesystem::path p(s.rectTexFile);
                std::string texPath = (p.is_relative() && !baseDir.empty())
                                          ? (std::filesystem::path(baseDir) / p).string()
                                          : p.string();
                HostTexture tex;
                if (LoadTextureFromFile(texPath, true, &tex)) {
                    tex.wrap = TextureWrap::kClamp;
                    int32_t texId = static_cast<int32_t>(outScene->textures.size());
                    outScene->textures.push_back(std::move(tex));
                    pl.SetProfileTexId(texId);
                }
            }
            outScene->punctualLights.push_back(pl);
        } else if (s.type == "DomeLight") {
            HostInfiniteLight il;
            il.intensity = 1.0f;
            il.tint = s.lightColor * s.lightIntensity * std::exp2(s.lightExposure);
            il.lightToWorld = s.worldXform;
            il.hasMatrix = true;
            bool loaded = false;
            if (!s.rectTexFile.empty()) {
                std::filesystem::path p(s.rectTexFile);
                std::string texPath = (p.is_relative() && !baseDir.empty())
                                          ? (std::filesystem::path(baseDir) / p).string()
                                          : p.string();
                if (LoadEnvMapFromFile(texPath, &il.envMap)) {
                    il.envMapPath = texPath;
                    loaded = true;
                }
            }
            if (!loaded) {
                il.envMap.width = 4u;
                il.envMap.height = 2u;
                il.envMap.rgbaFloat.assign(32ull, 1.0f);
            }
            outScene->infiniteLights.push_back(std::move(il));
        } else if (s.type == "Camera") {
            CameraParams cam;
            cam.position = s.worldXform.TransformPoint(Point3f(0.0f));
            Vec3f fwd = Normalize(s.worldXform.TransformVector(Vec3f(0.0f, 0.0f, -1.0f)));
            cam.lookAt = cam.position + fwd;
            cam.up = Normalize(s.worldXform.TransformVector(Vec3f(0.0f, 1.0f, 0.0f)));
            float fl = std::max(5.0f, s.focalLength);
            cam.vfovDeg = (2.0f * std::atan(12.0f / fl)) * (180.0f / kPi);
            cam.focalDistance = s.focusDistance;
            if (s.fStop > 0.0f) cam.lensRadius = (fl * 0.001f) / (2.0f * s.fStop);
            outScene->defaultCamera = cam;
            outScene->cameras.push_back({s.name, cam});
            outScene->hasCamera = true;
        } else if (s.type == "Volume") {
            std::string vdbRel = s.vdbFilePath;
            for (const UsdScope& child : prims) {
                if (child.type == "OpenVDBAsset" && child.parentPath == s.primPath &&
                    !child.vdbFilePath.empty()) {
                    vdbRel = child.vdbFilePath;
                    if (child.vdbFieldName == "density" || child.vdbFieldName.empty()) {
                        break;
                    }
                }
            }
            if (!vdbRel.empty()) {
                std::filesystem::path fp(vdbRel);
                std::string resolved = (fp.is_relative() && !baseDir.empty())
                                           ? (std::filesystem::path(baseDir) / fp).string()
                                           : fp.string();
                HostVolumeGrid vol;
                if (LoadVolumeFile(resolved, &vol) ||
                    (fp.is_relative() && LoadVolumeFile(vdbRel, &vol))) {
                    GpuMedium med{};
                    med.type = static_cast<uint32_t>(MediumType::kHeterogeneousGrid);
                    med.sigmaA = Vec3f(0.05f);
                    med.sigmaS = Vec3f(1.0f);
                    med.g = 0.0f;
                    med.densityScale = 1.0f;
                    med.bMin = vol.bMin;
                    med.bMax = vol.bMax;
                    med.isBounded = 1u;
                    med.volumeIdx = static_cast<int32_t>(outScene->volumes.size());
                    bool nonId = false;
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 4; ++c) {
                            float expected = (r == c) ? 1.0f : 0.0f;
                            if (std::fabs(s.worldXform(r, c) - expected) > 1e-6f) nonId = true;
                        }
                    }
                    if (nonId) {
                        float m3x4[12];
                        for (int r = 0; r < 3; ++r) {
                            for (int c = 0; c < 4; ++c) {
                                m3x4[r * 4 + c] = s.worldXform(r, c);
                            }
                        }
                        med.transformIdx = static_cast<int32_t>(outScene->mediumTransforms.size());
                        outScene->mediumTransforms.push_back(MakeGpuMediumTransformFrom3x4(m3x4));
                    }
                    outScene->volumes.push_back(std::move(vol));
                    outScene->media.push_back(med);
                }
            }
        }
    }

    return !outScene->mesh.geom.empty() || !outScene->media.empty();
}

bool LoadUsdScene(const std::string& path, SceneData* outScene) {
    std::ifstream in(path);
    if (!in.is_open()) {
        std::fprintf(stderr, "[USDLoader] Failed to open %s\n", path.c_str());
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string baseDir = std::filesystem::path(path).parent_path().string();
    return LoadUsdFromString(ss.str(), baseDir, outScene);
}

} // namespace pbrt
