#include "scene/loaders/usd_loader.hpp"

#include "core/io_utils.hpp"
#include "core/transform.hpp"
#include "lights/ies_loader.hpp"
#include "media/volume_grid.hpp"
#include "scene/loaders/loader_utils.hpp"
#include "scene/loaders/mtlx_loader.hpp"
#include "scene/scene_geometry.hpp"
#include "scene/scene_loader.hpp"
#include "scene/subdiv_displace.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace pbrt {

namespace {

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
    std::string t = TrimAscii(s);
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
    std::string rhs = TrimAscii(stmt.substr(eq + 1));
    if (!rhs.empty() && rhs.front() == '[' && rhs.find(']') == std::string::npos) {
        size_t absStart = stmtPos + eq + 1;
        size_t closeBracket = fullBody.find(']', absStart);
        if (closeBracket != std::string::npos) {
            rhs = fullBody.substr(absStart, closeBracket - absStart + 1);
        }
    }
    return rhs;
}

struct UsdAttrVal {
    std::string typeName;
    std::string rawRhs;
    std::string strVal;
    std::vector<float> nums;
    bool hasValue = false;
    bool hasBool = false;
    bool boolVal = false;
    bool isConnect = false;
    std::string connectPrim;
    std::string connectPort;
};

struct UsdScope {
    std::string type;
    std::string name;
    std::string primPath;
    std::string parentPath;
    std::string infoId;
    std::vector<std::pair<std::string, UsdAttrVal>> attrs;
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
    std::string subdivScheme;
    int subdivLevels = -1;
    std::vector<int> creaseIndices;
    std::vector<int> creaseLengths;
    std::vector<float> creaseSharpnesses;
    std::vector<int> cornerIndices;
    std::vector<float> cornerSharpnesses;
    std::string interpolateBoundary;
    std::string fvLinearInterpolation;
    MaterialDisplacementDesc displacement{};
    std::string mtlxFile;

    const UsdAttrVal* FindAttr(const std::string& propName) const {
        for (const auto& kv : attrs) {
            if (kv.first == propName) return &kv.second;
        }
        return nullptr;
    }

    UsdAttrVal& GetOrAddAttr(const std::string& propName) {
        for (auto& kv : attrs) {
            if (kv.first == propName) return kv.second;
        }
        attrs.emplace_back(propName, UsdAttrVal{});
        return attrs.back().second;
    }
};

std::string ResolveUsdConnectPrimPath(std::string relPath, const std::string& parentPath) {
    if (relPath.empty() || relPath[0] == '/') return relPath;
    std::string base = (parentPath == "/") ? "" : parentPath;
    while (relPath.rfind("../", 0u) == 0u) {
        relPath = relPath.substr(3u);
        size_t sl = base.rfind('/');
        base = (sl == std::string::npos) ? "" : base.substr(0u, sl);
    }
    if (relPath.rfind("./", 0u) == 0u) {
        relPath = relPath.substr(2u);
    }
    return base + "/" + relPath;
}

bool ParseUsdAttrStmt(const std::string& line, const std::string& rhs,
                      const std::string& parentPath, std::string* outPropName,
                      std::string* outTypeName, bool* outIsConnect, UsdAttrVal* outParsed) {
    size_t eq = line.find('=');
    if (eq == std::string::npos) return false;
    const std::string lhs = TrimAscii(line.substr(0u, eq));
    if (lhs.empty()) return false;

    std::istringstream lss(lhs);
    std::vector<std::string> toks;
    std::string tok;
    while (lss >> tok) {
        toks.push_back(tok);
    }
    if (toks.empty()) return false;

    std::string propSpec = toks.back();
    std::string typeName;
    if (toks.size() >= 2u) {
        const std::string& prev = toks[toks.size() - 2u];
        if (prev != "uniform" && prev != "custom" && prev != "prepend" && prev != "append" &&
            prev != "add" && prev != "delete") {
            typeName = prev;
        }
    }

    bool isConnect = false;
    constexpr const char kConnSuffix[] = ".connect";
    constexpr size_t kConnLen = sizeof(kConnSuffix) - 1u;
    if (propSpec.size() > kConnLen &&
        propSpec.compare(propSpec.size() - kConnLen, kConnLen, kConnSuffix) == 0) {
        isConnect = true;
        propSpec = propSpec.substr(0u, propSpec.size() - kConnLen);
    }

    *outPropName = propSpec;
    *outTypeName = typeName;
    *outIsConnect = isConnect;

    UsdAttrVal parsed{};
    parsed.typeName = typeName;
    parsed.rawRhs = rhs;
    if (isConnect) {
        std::string target = ExtractAnglePath(rhs);
        if (!target.empty()) {
            parsed.isConnect = true;
            size_t outPos = target.find(".outputs:");
            size_t inPos = target.find(".inputs:");
            if (outPos != std::string::npos) {
                parsed.connectPrim =
                    ResolveUsdConnectPrimPath(target.substr(0u, outPos), parentPath);
                parsed.connectPort = target.substr(outPos + 9u);
            } else if (inPos != std::string::npos) {
                parsed.connectPrim =
                    ResolveUsdConnectPrimPath(target.substr(0u, inPos), parentPath);
                parsed.connectPort = "inputs:" + target.substr(inPos + 8u);
            } else {
                size_t dotPos = target.rfind('.');
                if (dotPos != std::string::npos) {
                    parsed.connectPrim =
                        ResolveUsdConnectPrimPath(target.substr(0u, dotPos), parentPath);
                    parsed.connectPort = target.substr(dotPos + 1u);
                } else {
                    parsed.connectPrim = ResolveUsdConnectPrimPath(target, parentPath);
                }
            }
        }
    } else {
        parsed.hasValue = true;
        const bool hasStringToken = (rhs.find('@') != std::string::npos) ||
                                    (rhs.find('"') != std::string::npos) ||
                                    (rhs.find('<') != std::string::npos);
        if (hasStringToken) {
            parsed.strVal = ExtractUsdAssetPath(rhs);
        } else {
            parsed.nums = ParseNumberList(rhs);
            const std::string lowRhs = ToLowerAscii(TrimAscii(rhs));
            if (lowRhs == "true") {
                parsed.hasBool = true;
                parsed.boolVal = true;
            } else if (lowRhs == "false") {
                parsed.hasBool = true;
                parsed.boolVal = false;
            } else if (typeName == "token" && !lowRhs.empty()) {
                parsed.strVal = TrimAscii(rhs);
            }
        }
    }
    *outParsed = std::move(parsed);
    return true;
}

void RecordUsdAttr(UsdScope* sc, const std::string& propName, const UsdAttrVal& val) {
    if (sc == nullptr || propName.empty()) return;
    UsdAttrVal& dst = sc->GetOrAddAttr(propName);
    if (dst.typeName.empty()) dst.typeName = val.typeName;
    if (val.isConnect) {
        dst.isConnect = true;
        dst.connectPrim = val.connectPrim;
        dst.connectPort = val.connectPort;
    } else {
        dst.hasValue = val.hasValue;
        dst.rawRhs = val.rawRhs;
        dst.strVal = val.strVal;
        dst.nums = val.nums;
        dst.hasBool = val.hasBool;
        dst.boolVal = val.boolVal;
    }
}

void ParseUsdBlock(const std::string& src, size_t start, size_t end, const std::string& parentPath,
                   const Mat4f& parentXform, std::vector<UsdScope>* allPrims) {
    size_t i = start;
    size_t curMatOwnerIdx = std::string::npos;
    if (!allPrims->empty() && allPrims->back().primPath == parentPath) {
        curMatOwnerIdx = allPrims->size() - 1u;
    }
    auto curMatOwner = [&]() -> UsdScope* {
        return (curMatOwnerIdx < allPrims->size()) ? &(*allPrims)[curMatOwnerIdx] : nullptr;
    };

    while (i < end) {
        while (i < end && std::isspace(static_cast<unsigned char>(src[i])))
            ++i;
        if (i >= end) break;

        if (src.compare(i, 3, "def") == 0 &&
            (i + 3 >= end || std::isspace(static_cast<unsigned char>(src[i + 3])))) {
            size_t brace = src.find('{', i);
            if (brace == std::string::npos || brace >= end) break;
            std::string header = TrimAscii(src.substr(i, brace - i));

            // Header format: def TypeName "PrimName"
            std::istringstream iss(header);
            std::string kw, primType;
            iss >> kw >> primType;
            std::string primName = ExtractQuoted(header);
            if (primName.empty()) primName = "Prim";

            // Find optional metadata (...) before '{'
            size_t metaStart = header.find('(');
            if (metaStart != std::string::npos && primName == "Prim") {
                std::string beforeMeta = TrimAscii(header.substr(0, metaStart));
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
            std::string lastAttrProp;
            int attrMetaParenDepth = 0;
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
                    attrMetaParenDepth = 0;
                    lastAttrProp.clear();
                    continue;
                }
                size_t lineEnd = src.find('\n', p);
                if (lineEnd == std::string::npos || lineEnd > blockClose) lineEnd = blockClose;
                std::string line = TrimAscii(src.substr(p, lineEnd - p));
                std::string rhs = ExtractAfterEquals(line, src, p);
                size_t advancePos = lineEnd + 1;
                if (line.find('=') != std::string::npos && rhs.find(']') != std::string::npos &&
                    line.find(']') == std::string::npos) {
                    size_t rb = src.find(']', p);
                    if (rb != std::string::npos && rb < blockClose) advancePos = rb + 1;
                }

                if (attrMetaParenDepth > 0) {
                    std::string propName, typeName;
                    bool isConn = false;
                    UsdAttrVal parsedMeta{};
                    if (ParseUsdAttrStmt(line, rhs, sc.parentPath, &propName, &typeName, &isConn,
                                         &parsedMeta)) {
                        if (propName == "colorSpace" && lastAttrProp == "inputs:file" &&
                            !parsedMeta.strVal.empty() &&
                            sc.FindAttr("inputs:sourceColorSpace") == nullptr) {
                            UsdAttrVal csVal{};
                            csVal.typeName = "token";
                            csVal.hasValue = true;
                            csVal.strVal = parsedMeta.strVal;
                            RecordUsdAttr(&sc, "inputs:sourceColorSpace", csVal);
                        }
                    }
                    for (char ch : line) {
                        if (ch == '(')
                            ++attrMetaParenDepth;
                        else if (ch == ')' && attrMetaParenDepth > 0)
                            --attrMetaParenDepth;
                    }
                    p = advancePos;
                    continue;
                }

                std::string propName, typeName;
                bool isConn = false;
                UsdAttrVal parsedAttr{};
                if (ParseUsdAttrStmt(line, rhs, sc.parentPath, &propName, &typeName, &isConn,
                                     &parsedAttr)) {
                    RecordUsdAttr(&sc, propName, parsedAttr);
                    lastAttrProp = propName;
                    if (!rhs.empty() && rhs.back() == '(') {
                        attrMetaParenDepth = 1;
                    }
                    if (!isConn && propName == "info:id" && !parsedAttr.strVal.empty()) {
                        sc.infoId = parsedAttr.strVal;
                    }
                } else {
                    lastAttrProp.clear();
                }

                if (isConn) {
                    p = advancePos;
                    continue;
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
                } else if (propName == "inputs:diffuseColor") {
                    if (parsedAttr.nums.size() >= 3 && curMatOwner() != nullptr) {
                        curMatOwner()->diffuseColor =
                            Vec3f(parsedAttr.nums[0], parsedAttr.nums[1], parsedAttr.nums[2]);
                        curMatOwner()->hasMaterialProps = true;
                    }
                } else if (propName == "inputs:metallic") {
                    if (!parsedAttr.nums.empty() && curMatOwner() != nullptr) {
                        curMatOwner()->metallic = parsedAttr.nums[0];
                        curMatOwner()->hasMaterialProps = true;
                    }
                } else if (propName == "inputs:roughness") {
                    if (!parsedAttr.nums.empty() && curMatOwner() != nullptr) {
                        curMatOwner()->roughness = parsedAttr.nums[0];
                        curMatOwner()->hasMaterialProps = true;
                    }
                } else if (propName == "inputs:ior") {
                    if (!parsedAttr.nums.empty() && curMatOwner() != nullptr) {
                        curMatOwner()->ior = parsedAttr.nums[0];
                        curMatOwner()->hasMaterialProps = true;
                    }
                } else if (propName == "inputs:opacity") {
                    if (!parsedAttr.nums.empty() && curMatOwner() != nullptr) {
                        curMatOwner()->opacity = parsedAttr.nums[0];
                        curMatOwner()->hasMaterialProps = true;
                    }
                } else if (propName == "inputs:clearcoatRoughness") {
                    if (!parsedAttr.nums.empty() && curMatOwner() != nullptr)
                        curMatOwner()->clearcoatRoughness = parsedAttr.nums[0];
                } else if (propName == "inputs:clearcoat") {
                    if (!parsedAttr.nums.empty() && curMatOwner() != nullptr)
                        curMatOwner()->clearcoat = parsedAttr.nums[0];
                } else if (propName == "inputs:emissiveColor") {
                    if (parsedAttr.nums.size() >= 3 && curMatOwner() != nullptr) {
                        curMatOwner()->emissiveColor =
                            Vec3f(parsedAttr.nums[0], parsedAttr.nums[1], parsedAttr.nums[2]);
                        curMatOwner()->hasMaterialProps = true;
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
                } else if (line.find("subdivisionScheme") != std::string::npos) {
                    sc.subdivScheme = ExtractQuoted(rhs);
                } else if (line.find("creaseIndices") != std::string::npos) {
                    sc.creaseIndices = ParseIntList(rhs);
                } else if (line.find("creaseLengths") != std::string::npos) {
                    sc.creaseLengths = ParseIntList(rhs);
                } else if (line.find("creaseSharpnesses") != std::string::npos) {
                    sc.creaseSharpnesses = ParseNumberList(rhs);
                } else if (line.find("cornerIndices") != std::string::npos) {
                    sc.cornerIndices = ParseIntList(rhs);
                } else if (line.find("cornerSharpnesses") != std::string::npos) {
                    sc.cornerSharpnesses = ParseNumberList(rhs);
                } else if (line.find("interpolateBoundary") != std::string::npos) {
                    sc.interpolateBoundary = ExtractQuoted(rhs);
                } else if (line.find("faceVaryingLinearInterpolation") != std::string::npos) {
                    sc.fvLinearInterpolation = ExtractQuoted(rhs);
                } else if (line.find("subdivLevels") != std::string::npos) {
                    auto v = ParseIntList(rhs);
                    if (!v.empty()) sc.subdivLevels = v[0];
                } else if (line.find("displacementScale") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty()) {
                        sc.displacement.scale = v[0];
                        if (curMatOwner() != nullptr) curMatOwner()->displacement.scale = v[0];
                    }
                } else if (line.find("displacementMidlevel") != std::string::npos) {
                    auto v = ParseNumberList(rhs);
                    if (!v.empty()) {
                        sc.displacement.midlevel = v[0];
                        if (curMatOwner() != nullptr) curMatOwner()->displacement.midlevel = v[0];
                    }
                } else if (propName == "inputs:displacement") {
                    std::string ap = parsedAttr.strVal;
                    if (!ap.empty()) {
                        sc.displacement.mapPath = ap;
                        sc.displacement.valid = true;
                        if (curMatOwner() != nullptr) {
                            curMatOwner()->displacement.mapPath = ap;
                            curMatOwner()->displacement.valid = true;
                        }
                    }
                } else if (line.find("mtlx:sourceAsset") != std::string::npos ||
                           line.find(".mtlx") != std::string::npos) {
                    std::string ap = ExtractUsdAssetPath(rhs);
                    if (!ap.empty()) {
                        sc.mtlxFile = ap;
                        if (curMatOwner() != nullptr) curMatOwner()->mtlxFile = ap;
                    }
                }
                p = advancePos;
            }

            sc.worldXform = parentXform * sc.localXform;
            allPrims->push_back(sc);
            ParseUsdBlock(src, brace + 1, blockClose, sc.primPath, sc.worldXform, allPrims);
            i = blockClose + 1;
        } else {
            size_t nl = src.find('\n', i);
            i = (nl == std::string::npos) ? end : (nl + 1);
        }
    }
}

bool ParseNdShaderInfoId(const std::string& infoId, std::string* outOp, std::string* outValueType) {
    if (infoId.rfind("ND_", 0u) != 0u) return false;
    const std::string body = infoId.substr(3u);
    const std::string low = ToLowerAscii(body);
    if (low == "normalmap") {
        *outOp = "normalmap";
        *outValueType = "vector3";
        return true;
    }
    static constexpr const char* kTypeSuffixes[] = {
        "displacementshader",
        "surfaceshader",
        "volumeshader",
        "color3fa",
        "color4fa",
        "vector3fa",
        "vector2fa",
        "matrix33",
        "matrix44",
        "vector2",
        "vector3",
        "vector4",
        "color3",
        "color4",
        "filename",
        "integer",
        "boolean",
        "string",
        "float",
    };
    std::string op = low;
    std::string vt;
    for (const char* suf : kTypeSuffixes) {
        std::string needle = std::string("_") + suf;
        if (op.size() > needle.size() &&
            op.compare(op.size() - needle.size(), needle.size(), needle) == 0) {
            vt = suf;
            op = op.substr(0u, op.size() - needle.size());
            break;
        }
    }
    if (op.rfind("convert_", 0u) == 0u) {
        op = "convert";
    } else if (op.rfind("swizzle_", 0u) == 0u) {
        op = "swizzle";
    } else if (op.rfind("extract_", 0u) == 0u) {
        op = "extract";
    } else if (op.rfind("separate3_", 0u) == 0u) {
        op = "separate3";
    } else if (op.rfind("separate4_", 0u) == 0u) {
        op = "separate4";
    } else if (op.rfind("combine3_", 0u) == 0u) {
        op = "combine3";
    }
    *outOp = op;
    *outValueType = vt;
    return !op.empty();
}

bool IsApproxUsdTangentNormalScaleBias(const Vec3f& scale, const Vec3f& bias) {
    const bool isUnit = (std::fabs(scale.x - 1.0f) < 1e-4f && std::fabs(scale.y - 1.0f) < 1e-4f &&
                         std::fabs(scale.z - 1.0f) < 1e-4f && std::fabs(bias.x) < 1e-4f &&
                         std::fabs(bias.y) < 1e-4f && std::fabs(bias.z) < 1e-4f);
    const bool isUnpack = (std::fabs(scale.x - 2.0f) < 1e-4f && std::fabs(scale.y - 2.0f) < 1e-4f &&
                           std::fabs(scale.z - 2.0f) < 1e-4f && std::fabs(bias.x + 1.0f) < 1e-4f &&
                           std::fabs(bias.y + 1.0f) < 1e-4f && std::fabs(bias.z + 1.0f) < 1e-4f);
    return isUnit || isUnpack;
}

class UsdShaderCompiler {
public:
    UsdShaderCompiler(const std::unordered_map<std::string, const UsdScope*>& primMap,
                      const std::filesystem::path& baseDir, SceneTextureCache& texCache,
                      SceneData* outScene)
        : primMap_(primMap), baseDir_(baseDir), texCache_(texCache), outScene_(outScene),
          builder_(&outScene->proceduralNodes, &outScene->proceduralRampStops) {}

    MtlxCompiledRef CompileOutput(const std::string& primPath, const std::string& rawOutPort,
                                  MtlxImageUsageHint usageHint) {
        if (primPath.empty() || outScene_ == nullptr) return MtlxCompiledRef{};
        const Key k{primPath, rawOutPort, static_cast<uint8_t>(usageHint)};
        auto cached = cache_.find(k);
        if (cached != cache_.end()) return cached->second;
        if (!visiting_.insert(k).second) return MtlxCompiledRef{};

        MtlxCompiledRef result = CompileUncached(primPath, rawOutPort, usageHint);
        visiting_.erase(k);
        cache_[k] = result;
        return result;
    }

    static bool AttrVecVal(const UsdAttrVal* attr, Vec3f* outVec, float* outAlpha) {
        if (attr == nullptr || !attr->hasValue || attr->nums.empty()) return false;
        if (attr->nums.size() == 1u) {
            *outVec = Vec3f(attr->nums[0]);
            *outAlpha = 1.0f;
        } else if (attr->nums.size() == 2u) {
            *outVec = Vec3f(attr->nums[0], attr->nums[1], 0.0f);
            *outAlpha = 1.0f;
        } else {
            *outVec = Vec3f(attr->nums[0], attr->nums[1], attr->nums[2]);
            *outAlpha = (attr->nums.size() >= 4u) ? attr->nums[3] : 1.0f;
        }
        return true;
    }

private:
    struct Key {
        std::string primPath;
        std::string outPort;
        uint8_t hint = 0u;
        bool operator==(const Key& o) const {
            return primPath == o.primPath && outPort == o.outPort && hint == o.hint;
        }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const {
            size_t h = std::hash<std::string>{}(k.primPath);
            h ^= std::hash<std::string>{}(k.outPort) + 0x9e3779b9u + (h << 6u) + (h >> 2u);
            h ^= std::hash<uint8_t>{}(k.hint) + 0x9e3779b9u + (h << 6u) + (h >> 2u);
            return h;
        }
    };

    const UsdScope* FindPrim(const std::string& path) const {
        auto it = primMap_.find(path);
        return (it != primMap_.end()) ? it->second : nullptr;
    }

    MtlxPortVal ResolvePort(const UsdScope& sc, const std::string& propName,
                            MtlxImageUsageHint hint) {
        MtlxPortVal pv{};
        const UsdAttrVal* attr = sc.FindAttr(propName);
        if (attr == nullptr) return pv;
        if (attr->hasValue) {
            pv.strVal = attr->strVal;
            pv.numComponents = static_cast<int>(attr->nums.size());
            pv.hasNumeric = AttrVecVal(attr, &pv.vecVal, &pv.alphaVal);
        }
        if (attr->isConnect && !attr->connectPrim.empty()) {
            MtlxCompiledRef sub = CompileOutput(attr->connectPrim, attr->connectPort, hint);
            if (sub.valid) {
                pv.connected = true;
                pv.ref = sub;
            }
        }
        return pv;
    }

    MtlxCompiledRef CompileUncached(const std::string& primPath, const std::string& rawOutPort,
                                    MtlxImageUsageHint usageHint) {
        MtlxCompiledRef out{};
        const UsdScope* sc = FindPrim(primPath);
        if (sc == nullptr) return out;

        if (rawOutPort.rfind("inputs:", 0u) == 0u) {
            MtlxPortVal ipv = ResolvePort(*sc, rawOutPort, usageHint);
            if (ipv.connected) return ipv.ref;
            if (ipv.hasNumeric) {
                out.procNodeId = builder_.EmitConstant(ipv.vecVal, ipv.alphaVal);
                out.constVec = ipv.vecVal;
                out.constAlpha = ipv.alphaVal;
                out.isConstant = true;
                out.valid = true;
            }
            return out;
        }

        if (sc->type == "NodeGraph" || sc->type == "Material") {
            const std::string outName = rawOutPort.empty() ? "out" : rawOutPort;
            const UsdAttrVal* outAttr = sc->FindAttr("outputs:" + outName);
            if (outAttr == nullptr) outAttr = sc->FindAttr("outputs:out");
            if (outAttr == nullptr) outAttr = sc->FindAttr("outputs:result");
            if (outAttr == nullptr) outAttr = sc->FindAttr("outputs:rgb");
            if (outAttr != nullptr && outAttr->isConnect) {
                return CompileOutput(outAttr->connectPrim, outAttr->connectPort, usageHint);
            }
            return out;
        }

        const std::string idLow = ToLowerAscii(sc->infoId);

        if (idLow == "usdprimvarreader_float2" || idLow == "usdprimvarreader_float3" ||
            idLow == "usdprimvarreader_float") {
            const UsdAttrVal* vnAttr = sc->FindAttr("inputs:varname");
            const std::string vn = vnAttr ? ToLowerAscii(vnAttr->strVal) : "st";
            uint32_t coordMode = 2u;
            if (vn == "p" || vn == "position") {
                coordMode = 0u;
            } else if (vn == "n" || vn == "normal") {
                coordMode = 3u;
            }
            out.procNodeId = builder_.EmitCoord(coordMode);
            out.valid = true;
            return out;
        }

        if (idLow == "usdtransform2d") {
            MtlxPortVal inPort = ResolvePort(*sc, "inputs:in", MtlxImageUsageHint::kData);
            MtlxPortVal scPort = ResolvePort(*sc, "inputs:scale", MtlxImageUsageHint::kData);
            MtlxPortVal rotPort = ResolvePort(*sc, "inputs:rotation", MtlxImageUsageHint::kData);
            MtlxPortVal trPort = ResolvePort(*sc, "inputs:translation", MtlxImageUsageHint::kData);

            int32_t inUv = (inPort.connected && inPort.ref.procNodeId >= 0)
                               ? inPort.ref.procNodeId
                               : builder_.EmitCoord(2u);
            Vec2f uvScale(1.0f, 1.0f);
            if (scPort.hasNumeric) {
                uvScale = (scPort.numComponents == 1) ? Vec2f(scPort.vecVal.x, scPort.vecVal.x)
                                                      : Vec2f(scPort.vecVal.x, scPort.vecVal.y);
            }
            const float rotDeg = rotPort.hasNumeric ? rotPort.vecVal.x : 0.0f;
            const Vec2f uvTrans =
                trPort.hasNumeric ? Vec2f(trPort.vecVal.x, trPort.vecVal.y) : Vec2f(0.0f, 0.0f);
            out.procNodeId = builder_.EmitUvTransform(inUv, uvScale, Radians(rotDeg), uvTrans);
            out.valid = true;
            return out;
        }

        if (idLow == "usduvtexture") {
            const UsdAttrVal* fileAttr = sc->FindAttr("inputs:file");
            const std::string filePath = (fileAttr != nullptr) ? fileAttr->strVal : "";
            const UsdAttrVal* wsAttr = sc->FindAttr("inputs:wrapS");
            const UsdAttrVal* wtAttr = sc->FindAttr("inputs:wrapT");
            const UsdAttrVal* flAttr = sc->FindAttr("inputs:filtertype");
            if (flAttr == nullptr) flAttr = sc->FindAttr("inputs:filter");
            const UsdAttrVal* csAttr = sc->FindAttr("inputs:sourceColorSpace");
            const UsdAttrVal* scAttr = sc->FindAttr("inputs:scale");
            const UsdAttrVal* biAttr = sc->FindAttr("inputs:bias");

            const TextureWrap wrapU = (wsAttr != nullptr && !wsAttr->strVal.empty())
                                          ? ParseWrapModeString(wsAttr->strVal)
                                          : TextureWrap::kRepeat;
            const TextureWrap wrapV = (wtAttr != nullptr && !wtAttr->strVal.empty())
                                          ? ParseWrapModeString(wtAttr->strVal)
                                          : TextureWrap::kRepeat;
            const TextureFilter filt = (flAttr != nullptr && !flAttr->strVal.empty())
                                           ? ParseFilterModeString(flAttr->strVal)
                                           : TextureFilter::kLinear;

            const std::string portLow = ToLowerAscii(rawOutPort);
            int outChan = -1;
            if (portLow == "r")
                outChan = 0;
            else if (portLow == "g")
                outChan = 1;
            else if (portLow == "b")
                outChan = 2;
            else if (portLow == "a")
                outChan = 3;

            const std::string csLow = (csAttr != nullptr) ? ToLowerAscii(csAttr->strVal) : "";
            bool isSRGB = ((usageHint == MtlxImageUsageHint::kColor ||
                            usageHint == MtlxImageUsageHint::kColorPremultAlpha) &&
                           outChan != 3);
            if (csLow == "raw" || csLow == "linear" || csLow == "lin_rec709" || csLow == "none") {
                isSRGB = false;
            } else if (csLow == "srgb") {
                isSRGB = (outChan != 3);
            }

            TextureMipMode mipMode = TextureMipMode::kStandard;
            if (usageHint == MtlxImageUsageHint::kNormal) {
                mipMode = TextureMipMode::kNormalToksvig;
                isSRGB = false;
            } else if (usageHint == MtlxImageUsageHint::kOpacity) {
                mipMode = TextureMipMode::kPremultipliedAlpha;
                isSRGB = false;
            } else if (usageHint == MtlxImageUsageHint::kColorPremultAlpha) {
                mipMode = TextureMipMode::kPremultipliedAlpha;
            } else if (usageHint == MtlxImageUsageHint::kData) {
                isSRGB = false;
            }

            const int32_t texId =
                LoadSceneTextureRelativeOrRaw(texCache_, filePath, baseDir_, isSRGB,
                                              &outScene_->textures, wrapU, wrapV, filt, mipMode);

            MtlxPortVal stPort = ResolvePort(*sc, "inputs:st", MtlxImageUsageHint::kData);
            int32_t uvNode = -1;
            bool hasUvXform = false;
            if (stPort.connected && stPort.ref.procNodeId >= 0) {
                const size_t stIdx = static_cast<size_t>(stPort.ref.procNodeId);
                if (stIdx < outScene_->proceduralNodes.size()) {
                    const GpuProceduralNode& stNode = outScene_->proceduralNodes[stIdx];
                    const bool isDefaultUv =
                        (stNode.type == static_cast<uint32_t>(ProceduralNodeType::kCoord) &&
                         stNode.mode == 2u);
                    if (!isDefaultUv) {
                        uvNode = stPort.ref.procNodeId;
                        hasUvXform = true;
                    }
                }
            }

            Vec3f scVec(1.0f);
            float scA = 1.0f;
            if (AttrVecVal(scAttr, &scVec, &scA) && scAttr->nums.size() == 1u) {
                scA = scAttr->nums[0];
            }
            Vec3f biVec(0.0f);
            float biA = 0.0f;
            if (AttrVecVal(biAttr, &biVec, &biA) && biAttr->nums.size() == 1u) {
                biA = biAttr->nums[0];
            }

            if (usageHint == MtlxImageUsageHint::kNormal &&
                IsApproxUsdTangentNormalScaleBias(scVec, biVec)) {
                out.procNodeId = builder_.EmitImage(texId, uvNode, 5u);
                out.plainTexId = texId;
                out.isPlainImage = (texId >= 0) && !hasUvXform;
                out.isNormalMap = true;
                out.valid = (texId >= 0 || out.procNodeId >= 0);
                return out;
            }

            const uint32_t imgMode = (outChan >= 0) ? static_cast<uint32_t>(outChan + 1) : 0u;
            int32_t imgNode = builder_.EmitImage(texId, uvNode, imgMode);

            Vec3f effScale = scVec;
            Vec3f effBias = biVec;
            if (outChan == 0) {
                effScale = Vec3f(scVec.x);
                effBias = Vec3f(biVec.x);
            } else if (outChan == 1) {
                effScale = Vec3f(scVec.y);
                effBias = Vec3f(biVec.y);
            } else if (outChan == 2) {
                effScale = Vec3f(scVec.z);
                effBias = Vec3f(biVec.z);
            } else if (outChan == 3) {
                effScale = Vec3f(scA);
                effBias = Vec3f(biA);
            }
            const bool hasScale =
                (std::fabs(effScale.x - 1.0f) > 1e-4f || std::fabs(effScale.y - 1.0f) > 1e-4f ||
                 std::fabs(effScale.z - 1.0f) > 1e-4f);
            const bool hasBias = (std::fabs(effBias.x) > 1e-4f || std::fabs(effBias.y) > 1e-4f ||
                                  std::fabs(effBias.z) > 1e-4f);

            int32_t finalNode = imgNode;
            if (hasScale) {
                finalNode = builder_.EmitMath(1u, finalNode, -1, -1, Vec3f(0.0f), effScale);
            }
            if (hasBias) {
                finalNode = builder_.EmitMath(0u, finalNode, -1, -1, Vec3f(0.0f), effBias);
            }

            out.procNodeId = finalNode;
            out.plainTexId = texId;
            out.isPlainImage = (texId >= 0) && !hasUvXform && !hasScale && !hasBias &&
                               (outChan < 0 || usageHint != MtlxImageUsageHint::kColor);
            out.valid = (texId >= 0 || out.procNodeId >= 0);
            return out;
        }

        std::string ndOp, ndValueType;
        if (ParseNdShaderInfoId(sc->infoId, &ndOp, &ndValueType)) {
            auto resolver = [&](const std::string& port, MtlxImageUsageHint subHint) {
                return ResolvePort(*sc, "inputs:" + port, subHint);
            };
            return CompileMtlxProceduralNode(
                ndOp, ndValueType, rawOutPort, resolver, baseDir_, texCache_, &outScene_->textures,
                &outScene_->proceduralNodes, &outScene_->proceduralRampStops, usageHint);
        }

        return out;
    }

    const std::unordered_map<std::string, const UsdScope*>& primMap_;
    const std::filesystem::path& baseDir_;
    SceneTextureCache& texCache_;
    SceneData* outScene_ = nullptr;
    ProceduralGraphBuilder builder_;
    std::unordered_map<Key, MtlxCompiledRef, KeyHash> cache_;
    std::unordered_set<Key, KeyHash> visiting_;
};

const UsdScope*
FindUsdSurfaceShader(const UsdScope& matScope, const std::vector<UsdScope>& prims,
                     const std::unordered_map<std::string, const UsdScope*>& primMap,
                     const UsdScope** outDispShader = nullptr) {
    auto followConn = [&](const UsdAttrVal* a) -> const UsdScope* {
        if (a == nullptr || !a->isConnect) return nullptr;
        auto it = primMap.find(a->connectPrim);
        if (it == primMap.end()) return nullptr;
        const UsdScope* target = it->second;
        while (target != nullptr && target->type == "NodeGraph") {
            const UsdAttrVal* ngOut = target->FindAttr("outputs:surface");
            if (ngOut == nullptr) ngOut = target->FindAttr("outputs:mtlx:surface");
            if (ngOut == nullptr || !ngOut->isConnect) break;
            auto nit = primMap.find(ngOut->connectPrim);
            target = (nit != primMap.end()) ? nit->second : nullptr;
        }
        return target;
    };

    if (outDispShader != nullptr) {
        const UsdAttrVal* dConn = matScope.FindAttr("outputs:displacement");
        if (dConn == nullptr) dConn = matScope.FindAttr("outputs:mtlx:displacement");
        if (dConn != nullptr && dConn->isConnect) {
            auto dit = primMap.find(dConn->connectPrim);
            if (dit != primMap.end()) *outDispShader = dit->second;
        }
    }

    const UsdAttrVal* sConn = matScope.FindAttr("outputs:surface");
    if (sConn == nullptr) sConn = matScope.FindAttr("outputs:mtlx:surface");
    if (const UsdScope* linked = followConn(sConn)) {
        return linked;
    }

    const std::string prefix = matScope.primPath + "/";
    const UsdScope* fallbackChild = nullptr;
    for (const UsdScope& c : prims) {
        if (c.type != "Shader" || c.primPath.rfind(prefix, 0u) != 0u) continue;
        const std::string lowId = ToLowerAscii(c.infoId);
        if (lowId == "usdpreviewsurface" || lowId.rfind("nd_standard_surface", 0u) == 0u ||
            lowId.rfind("nd_open_pbr_surface", 0u) == 0u) {
            return &c;
        }
        if (fallbackChild == nullptr && c.parentPath == matScope.primPath &&
            (c.FindAttr("inputs:diffuseColor") != nullptr ||
             c.FindAttr("inputs:base_color") != nullptr ||
             c.FindAttr("inputs:roughness") != nullptr ||
             c.FindAttr("inputs:specular_roughness") != nullptr)) {
            fallbackChild = &c;
        }
    }
    return fallbackChild;
}

bool HasProceduralChannelOnMat(const SceneData* scene, uint32_t matId, ProceduralChannel ch) {
    if (scene == nullptr) return false;
    for (const HostProceduralMaterialBinding& b : scene->proceduralBindings) {
        if (b.matId == matId) {
            return b.channelNode[static_cast<size_t>(ch)] >= 0;
        }
    }
    return false;
}

std::string FindUsdMtlxFile(const UsdScope& matScope, const std::vector<UsdScope>& prims) {
    if (!matScope.mtlxFile.empty()) return matScope.mtlxFile;
    const std::string prefix = matScope.primPath + "/";
    for (const UsdScope& c : prims) {
        if (c.primPath.rfind(prefix, 0u) == 0u && !c.mtlxFile.empty()) {
            return c.mtlxFile;
        }
    }
    return "";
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
    struct UsdMatDispInfo {
        MaterialDisplacementDesc disp{};
        Vec3f emission{0.0f};
    };
    std::unordered_map<std::string, UsdMatDispInfo> matPathDisp;
    uint32_t defaultMatId = outScene->AddMaterial(MakePrincipledMaterial(Vec3f(0.7f), 0.0f, 0.4f));
    const std::filesystem::path basePath(baseDir);

    std::unordered_map<std::string, const UsdScope*> primByPath;
    for (const UsdScope& s : prims) {
        primByPath[s.primPath] = &s;
    }

    SceneTextureCache texCache;
    UsdShaderCompiler shaderCompiler(primByPath, basePath, texCache, outScene);

    for (const UsdScope& s : prims) {
        if (s.type == "Material") {
            GpuMaterial gm{};
            UsdMatDispInfo mdi{};
            mdi.disp = s.displacement;
            mdi.emission = s.emissiveColor;

            bool loadedMtlx = false;
            MaterialXResult mres;
            const std::string mtlxPath = FindUsdMtlxFile(s, prims);
            if (!mtlxPath.empty()) {
                std::string mp = ResolveRelativeAssetPath(mtlxPath, basePath);
                if (LoadMaterialXFile(mp, &mres) || LoadMaterialXFile(mtlxPath, &mres)) {
                    if (mres.displacement.valid && mdi.disp.mapPath.empty()) {
                        mdi.disp = mres.displacement;
                    }
                    loadedMtlx = true;
                }
            }
            if (loadedMtlx) {
                const uint32_t mId = AppendMaterialXResult(outScene, mres);
                matPathToId[s.primPath] = mId;
                const bool hasProcEmit =
                    HasProceduralChannelOnMat(outScene, mId, ProceduralChannel::kEmission);
                const bool hasTexEmit = (mId < outScene->materials.size() &&
                                         outScene->materials[mId].emissiveTexId >= 0);
                if (hasProcEmit || hasTexEmit) {
                    mdi.emission = Vec3f(0.0f);
                }
            } else {
                const UsdScope* dispShader = nullptr;
                const UsdScope* surfShader =
                    FindUsdSurfaceShader(s, prims, primByPath, &dispShader);
                const UsdScope& propSrc = (surfShader != nullptr) ? *surfShader : s;

                auto getScalarProp = [&](std::initializer_list<const char*> names, float defVal) {
                    for (const char* nm : names) {
                        if (const UsdAttrVal* a = propSrc.FindAttr(nm)) {
                            if (a->hasValue && !a->nums.empty()) return a->nums[0];
                        }
                    }
                    return defVal;
                };
                auto getVec3Prop = [&](std::initializer_list<const char*> names, Vec3f defVal) {
                    for (const char* nm : names) {
                        if (const UsdAttrVal* a = propSrc.FindAttr(nm)) {
                            Vec3f v(0.0f);
                            float alpha = 1.0f;
                            if (UsdShaderCompiler::AttrVecVal(a, &v, &alpha)) return v;
                        }
                    }
                    return defVal;
                };
                auto findConnProp =
                    [&](std::initializer_list<const char*> names) -> const UsdAttrVal* {
                    for (const char* nm : names) {
                        if (const UsdAttrVal* a = propSrc.FindAttr(nm)) {
                            if (a->isConnect && !a->connectPrim.empty()) return a;
                        }
                    }
                    return nullptr;
                };
                auto compileFirst = [&](std::initializer_list<const char*> names,
                                        MtlxImageUsageHint hint) -> MtlxCompiledRef {
                    if (const UsdAttrVal* a = findConnProp(names)) {
                        return shaderCompiler.CompileOutput(a->connectPrim, a->connectPort, hint);
                    }
                    return MtlxCompiledRef{};
                };

                Vec3f diffCol =
                    getVec3Prop({"inputs:diffuseColor", "inputs:base_color"}, s.diffuseColor);
                float metallicVal = getScalarProp(
                    {"inputs:metallic", "inputs:metalness", "inputs:base_metalness"}, s.metallic);
                float roughVal =
                    getScalarProp({"inputs:roughness", "inputs:specular_roughness"}, s.roughness);
                float iorVal = getScalarProp({"inputs:ior", "inputs:specular_IOR"}, s.ior);
                float opVal =
                    getScalarProp({"inputs:opacity", "inputs:geometry_opacity"}, s.opacity);
                float coatVal = getScalarProp(
                    {"inputs:clearcoat", "inputs:coat", "inputs:coat_weight"}, s.clearcoat);
                float coatRoughVal = getScalarProp(
                    {"inputs:clearcoatRoughness", "inputs:coat_roughness"}, s.clearcoatRoughness);
                Vec3f emitVal =
                    getVec3Prop({"inputs:emissiveColor", "inputs:emission_color"}, s.emissiveColor);
                float opThresh = getScalarProp({"inputs:opacityThreshold"}, 0.0f);
                const UsdAttrVal* opThreshAttr = propSrc.FindAttr("inputs:opacityThreshold");
                const bool hasOpThresh = (opThreshAttr != nullptr && opThreshAttr->hasValue &&
                                          !opThreshAttr->nums.empty());

                const UsdAttrVal* albConn =
                    findConnProp({"inputs:diffuseColor", "inputs:base_color"});
                const UsdAttrVal* opConn =
                    findConnProp({"inputs:opacity", "inputs:geometry_opacity"});
                bool samePlainBaseOpacity = false;
                if (albConn != nullptr && opConn != nullptr &&
                    albConn->connectPrim == opConn->connectPrim) {
                    const std::string pA = ToLowerAscii(albConn->connectPort);
                    const std::string pO = ToLowerAscii(opConn->connectPort);
                    if ((pA.empty() || pA == "rgb" || pA == "out" || pA == "result") &&
                        (pO == "a" || pO == pA)) {
                        samePlainBaseOpacity = true;
                    }
                }

                MtlxCompiledRef rAlb =
                    compileFirst({"inputs:diffuseColor", "inputs:base_color"},
                                 samePlainBaseOpacity ? MtlxImageUsageHint::kColorPremultAlpha
                                                      : MtlxImageUsageHint::kColor);
                if (samePlainBaseOpacity && !(rAlb.valid && rAlb.isPlainImage)) {
                    samePlainBaseOpacity = false;
                }
                MtlxCompiledRef rOp =
                    samePlainBaseOpacity
                        ? rAlb
                        : compileFirst({"inputs:opacity", "inputs:geometry_opacity"},
                                       MtlxImageUsageHint::kOpacity);
                MtlxCompiledRef rRough = compileFirst(
                    {"inputs:roughness", "inputs:specular_roughness"}, MtlxImageUsageHint::kData);
                MtlxCompiledRef rMetal =
                    compileFirst({"inputs:metallic", "inputs:metalness", "inputs:base_metalness"},
                                 MtlxImageUsageHint::kData);
                MtlxCompiledRef rNorm =
                    compileFirst({"inputs:normal"}, MtlxImageUsageHint::kNormal);
                MtlxCompiledRef rEmit = compileFirst(
                    {"inputs:emissiveColor", "inputs:emission_color"}, MtlxImageUsageHint::kColor);
                MtlxCompiledRef rCoat =
                    compileFirst({"inputs:clearcoat", "inputs:coat", "inputs:coat_weight"},
                                 MtlxImageUsageHint::kData);
                MtlxCompiledRef rCoatRough =
                    compileFirst({"inputs:clearcoatRoughness", "inputs:coat_roughness"},
                                 MtlxImageUsageHint::kData);

                MtlxCompiledRef rDisp{};
                float dispScale = s.displacement.valid ? s.displacement.scale : 1.0f;
                const UsdAttrVal* dispConn = findConnProp({"inputs:displacement"});
                if (dispConn == nullptr) dispConn = s.FindAttr("inputs:displacement");
                if (dispConn != nullptr && dispConn->isConnect) {
                    rDisp = shaderCompiler.CompileOutput(
                        dispConn->connectPrim, dispConn->connectPort, MtlxImageUsageHint::kData);
                } else if (dispShader != nullptr) {
                    const std::string dispIdLow = ToLowerAscii(dispShader->infoId);
                    if (dispIdLow.rfind("nd_displacement", 0u) == 0u) {
                        if (const UsdAttrVal* dsAttr = dispShader->FindAttr("inputs:scale")) {
                            if (dsAttr->hasValue && !dsAttr->nums.empty()) {
                                dispScale = dsAttr->nums[0];
                            }
                        }
                        const UsdAttrVal* dIn = dispShader->FindAttr("inputs:displacement");
                        if (dIn != nullptr && dIn->isConnect) {
                            rDisp = shaderCompiler.CompileOutput(dIn->connectPrim, dIn->connectPort,
                                                                 MtlxImageUsageHint::kData);
                        } else if (dIn != nullptr && dIn->hasValue && !dIn->nums.empty()) {
                            ProceduralGraphBuilder tmpB(&outScene->proceduralNodes,
                                                        &outScene->proceduralRampStops);
                            rDisp.procNodeId = tmpB.EmitConstant(Vec3f(dIn->nums[0]), 1.0f);
                            rDisp.valid = true;
                        }
                    } else {
                        rDisp = shaderCompiler.CompileOutput(dispShader->primPath, "out",
                                                             MtlxImageUsageHint::kData);
                    }
                }

                const bool hasAnyGraph = rAlb.valid || rOp.valid || rRough.valid || rMetal.valid ||
                                         rNorm.valid || rEmit.valid || rCoat.valid ||
                                         rCoatRough.valid || rDisp.valid;

                if (!hasAnyGraph && opVal < 0.5f && metallicVal < 0.2f && !hasOpThresh) {
                    gm = MakeGlassMaterial(diffCol, iorVal, roughVal);
                } else {
                    gm = MakePrincipledMaterial(diffCol, metallicVal, roughVal, iorVal);
                    gm.clearcoat = coatVal;
                    gm.clearcoatRoughness = Clamp(coatRoughVal, 0.01f, 1.0f);
                    gm.opacity = Clamp(opVal, 0.0f, 1.0f);
                    if (hasOpThresh && opThresh > 0.0f) {
                        gm.flags |= kMatFlagAlphaMask;
                        gm.alphaCutoff = Clamp(opThresh, 0.001f, 0.999f);
                    }
                }

                HostProceduralMaterialBinding procBind{};
                bool hasProcBind = false;
                auto bindProc = [&](ProceduralChannel ch, int32_t nodeId) {
                    if (nodeId >= 0) {
                        procBind.channelNode[static_cast<size_t>(ch)] = nodeId;
                        hasProcBind = true;
                    }
                };

                if (rAlb.valid) {
                    if (rAlb.isPlainImage && rAlb.plainTexId >= 0) {
                        gm.albedoTexId = rAlb.plainTexId;
                        gm.albedo = Vec3f(1.0f);
                    } else if (rAlb.procNodeId >= 0) {
                        gm.albedo = Vec3f(1.0f);
                        bindProc(ProceduralChannel::kAlbedo, rAlb.procNodeId);
                    }
                }
                if (rRough.valid && rRough.procNodeId >= 0) {
                    bindProc(ProceduralChannel::kRoughness, rRough.procNodeId);
                }
                if (rMetal.valid && rMetal.procNodeId >= 0) {
                    bindProc(ProceduralChannel::kMetallic, rMetal.procNodeId);
                }
                if (rNorm.valid) {
                    if (rNorm.isBumpMap) {
                        procBind.bumpStrength = rNorm.normalScale;
                        if (rNorm.isPlainImage && rNorm.plainTexId >= 0) {
                            gm.bumpTexId = rNorm.plainTexId;
                            gm.normalScale = rNorm.normalScale;
                        } else if (rNorm.procNodeId >= 0) {
                            bindProc(ProceduralChannel::kBump, rNorm.procNodeId);
                        }
                    } else if (rNorm.isPlainImage && rNorm.plainTexId >= 0) {
                        gm.normalTexId = rNorm.plainTexId;
                        gm.normalScale = rNorm.normalScale;
                        if (IsTwoChannelNormalTexture(outScene->textures, rNorm.plainTexId)) {
                            gm.flags |= kMatFlagNormalTwoChannel;
                        }
                    } else if (rNorm.procNodeId >= 0) {
                        bindProc(ProceduralChannel::kNormal, rNorm.procNodeId);
                        gm.normalScale = rNorm.normalScale;
                        if (static_cast<size_t>(rNorm.procNodeId) <
                            outScene->proceduralNodes.size()) {
                            const GpuProceduralNode& rn =
                                outScene->proceduralNodes[static_cast<size_t>(rNorm.procNodeId)];
                            if (rn.type == static_cast<uint32_t>(ProceduralNodeType::kTriplanar) &&
                                (rn.mode == 1u || rn.mode == 2u)) {
                                procBind.normalIsWorldSpace = true;
                            }
                        }
                    }
                }
                if (rCoat.valid && rCoat.procNodeId >= 0) {
                    bindProc(ProceduralChannel::kClearcoat, rCoat.procNodeId);
                }
                if (rCoatRough.valid && rCoatRough.procNodeId >= 0) {
                    bindProc(ProceduralChannel::kClearcoatRough, rCoatRough.procNodeId);
                }
                if (rOp.valid) {
                    gm.flags |= kMatFlagAlphaMask;
                    gm.alphaCutoff = hasOpThresh ? Clamp(opThresh, 0.001f, 0.999f) : 0.5f;
                    if (!samePlainBaseOpacity && rOp.procNodeId >= 0) {
                        bindProc(ProceduralChannel::kOpacity, rOp.procNodeId);
                    }
                }

                GpuMaterialExt matExt{};
                InitDefaultMaterialExt(&matExt);
                const float emWeight =
                    getScalarProp({"inputs:emission_luminance", "inputs:emission"}, 1.0f);
                if (rEmit.valid && emWeight > 0.0f) {
                    if (rEmit.isPlainImage && rEmit.plainTexId >= 0) {
                        gm.emissiveTexId = rEmit.plainTexId;
                        matExt.emissionColor = Vec3f(1.0f);
                        matExt.emissionScale = emWeight;
                    } else if (rEmit.procNodeId >= 0) {
                        bindProc(ProceduralChannel::kEmission, rEmit.procNodeId);
                        matExt.emissionColor = Vec3f(1.0f);
                        matExt.emissionScale = emWeight;
                    }
                    mdi.emission = Vec3f(0.0f);
                } else {
                    mdi.emission = (emWeight > 0.0f) ? emitVal : Vec3f(0.0f);
                }

                if (rDisp.valid && rDisp.procNodeId >= 0) {
                    bindProc(ProceduralChannel::kDisplacement, rDisp.procNodeId);
                    mdi.disp.valid = true;
                    mdi.disp.mapPath.clear();
                    mdi.disp.scale = dispScale;
                }

                if (hasProcBind) {
                    gm.flags |= kMatFlagProcedural;
                }
                if (MaterialExtHasNonDefault(matExt)) {
                    gm.flags |= kMatFlagHasExt;
                }

                const uint32_t newMatId =
                    outScene->AddMaterial(gm, MaterialExtHasNonDefault(matExt) ? &matExt : nullptr);
                if (hasProcBind) {
                    procBind.matId = newMatId;
                    outScene->proceduralBindings.push_back(procBind);
                }
                matPathToId[s.primPath] = newMatId;
            }
            if (mdi.disp.valid || !mdi.disp.mapPath.empty() || Luminance(mdi.emission) > 0.0f) {
                matPathDisp[s.primPath] = mdi;
            }
        }
    }
    for (const UsdScope& s : prims) {
        if (s.type == "Mesh" && !s.points.empty() && !s.faceIndices.empty()) {
            uint32_t matId = defaultMatId;
            UsdMatDispInfo matDisp{};
            if (!s.matBinding.empty()) {
                auto mit = matPathToId.find(s.matBinding);
                if (mit != matPathToId.end()) matId = mit->second;
                auto dit = matPathDisp.find(s.matBinding);
                if (dit != matPathDisp.end()) matDisp = dit->second;
            }

            std::vector<int> fallbackCounts;
            const std::vector<int>* counts = &s.faceCounts;
            if (counts->empty()) {
                fallbackCounts.assign(s.faceIndices.size() / 3u, 3);
                counts = &fallbackCounts;
            }

            HostPolyMesh poly;
            poly.positions = s.points;
            const bool hasVertNorm = (s.normals.size() == s.points.size());
            const bool hasFvNorm = (!hasVertNorm && s.normals.size() == s.faceIndices.size());
            const bool hasVertUv = (s.uvs.size() == s.points.size());
            const bool hasFvUv = (!hasVertUv && s.uvs.size() == s.faceIndices.size());

            size_t idxCursor = 0u;
            for (int fc : *counts) {
                if (fc < 3 || idxCursor + static_cast<size_t>(fc) > s.faceIndices.size()) {
                    idxCursor += static_cast<size_t>(std::max(0, fc));
                    continue;
                }
                bool validFace = true;
                for (int k = 0; k < fc; ++k) {
                    int vi = s.faceIndices[idxCursor + static_cast<size_t>(k)];
                    if (vi < 0 || static_cast<size_t>(vi) >= s.points.size()) {
                        validFace = false;
                        break;
                    }
                }
                if (validFace) {
                    poly.faceVertexCounts.push_back(static_cast<uint32_t>(fc));
                    poly.faceMatIds.push_back(matId);
                    for (int k = 0; k < fc; ++k) {
                        size_t cIdx = idxCursor + static_cast<size_t>(k);
                        uint32_t vi = static_cast<uint32_t>(s.faceIndices[cIdx]);
                        poly.faceVertexIndices.push_back(vi);
                        if (hasVertNorm) {
                            poly.fvNormals.push_back(s.normals[vi]);
                        } else if (hasFvNorm) {
                            poly.fvNormals.push_back(s.normals[cIdx]);
                        }
                        if (hasVertUv) {
                            poly.fvUvs.push_back(s.uvs[vi]);
                        } else if (hasFvUv) {
                            poly.fvUvs.push_back(s.uvs[cIdx]);
                        }
                    }
                }
                idxCursor += static_cast<size_t>(fc);
            }

            if (!s.creaseIndices.empty() && !s.creaseLengths.empty() &&
                !s.creaseSharpnesses.empty()) {
                size_t totalCreaseEdges = 0u;
                for (int cl : s.creaseLengths) {
                    if (cl >= 2) totalCreaseEdges += static_cast<size_t>(cl - 1);
                }
                const bool perEdgeSharp = (s.creaseSharpnesses.size() == totalCreaseEdges &&
                                           s.creaseSharpnesses.size() != s.creaseLengths.size());
                size_t ciCursor = 0u;
                size_t edgeCursor = 0u;
                for (size_t c = 0u; c < s.creaseLengths.size(); ++c) {
                    int cl = s.creaseLengths[c];
                    if (cl < 2 || ciCursor + static_cast<size_t>(cl) > s.creaseIndices.size()) {
                        ciCursor += static_cast<size_t>(std::max(0, cl));
                        continue;
                    }
                    for (int k = 0; k + 1 < cl; ++k) {
                        int v0 = s.creaseIndices[ciCursor + static_cast<size_t>(k)];
                        int v1 = s.creaseIndices[ciCursor + static_cast<size_t>(k + 1)];
                        float sh =
                            perEdgeSharp
                                ? s.creaseSharpnesses[std::min(edgeCursor,
                                                               s.creaseSharpnesses.size() - 1u)]
                                : s.creaseSharpnesses[std::min(c, s.creaseSharpnesses.size() - 1u)];
                        if (v0 >= 0 && v1 >= 0 && static_cast<size_t>(v0) < s.points.size() &&
                            static_cast<size_t>(v1) < s.points.size() && sh > 0.0f) {
                            poly.creases.push_back(
                                {static_cast<uint32_t>(v0), static_cast<uint32_t>(v1), sh});
                        }
                        ++edgeCursor;
                    }
                    ciCursor += static_cast<size_t>(cl);
                }
            }
            for (size_t ci = 0u; ci < std::min(s.cornerIndices.size(), s.cornerSharpnesses.size());
                 ++ci) {
                int vi = s.cornerIndices[ci];
                if (vi >= 0 && static_cast<size_t>(vi) < s.points.size() &&
                    s.cornerSharpnesses[ci] > 0.0f) {
                    poly.corners.push_back({static_cast<uint32_t>(vi), s.cornerSharpnesses[ci]});
                }
            }

            std::string schemeLow = ToLowerAscii(s.subdivScheme);
            SubdivScheme scheme = SubdivScheme::kNone;
            if (schemeLow == "catmullclark") {
                scheme = SubdivScheme::kCatmullClark;
            } else if (schemeLow == "loop") {
                scheme = SubdivScheme::kLoop;
            }

            SubdivOptions sOpts;
            sOpts.scheme = scheme;
            sOpts.levels = (s.subdivLevels >= 0) ? static_cast<uint32_t>(s.subdivLevels)
                                                 : ((scheme != SubdivScheme::kNone) ? 2u : 0u);
            std::string bndLow = ToLowerAscii(s.interpolateBoundary);
            if (bndLow == "none") {
                sOpts.boundaryRule = SubdivBoundaryRule::kNone;
            } else if (bndLow == "edgeonly") {
                sOpts.boundaryRule = SubdivBoundaryRule::kEdgeOnly;
            } else {
                sOpts.boundaryRule = SubdivBoundaryRule::kEdgeAndCorner;
            }
            std::string fvLow = ToLowerAscii(s.fvLinearInterpolation);
            if (fvLow == "all") {
                sOpts.fvRule = FaceVaryingRule::kAll;
            } else if (fvLow == "cornersonly") {
                sOpts.fvRule = FaceVaryingRule::kCornersOnly;
            } else if (fvLow == "boundaries") {
                sOpts.fvRule = FaceVaryingRule::kBoundaries;
            } else if (fvLow == "none") {
                sOpts.fvRule = FaceVaryingRule::kNone;
            } else {
                sOpts.fvRule = FaceVaryingRule::kCornersPlus1;
            }
            sOpts.preserveHardEdges = true;

            if (scheme == SubdivScheme::kCatmullClark && sOpts.levels > 0u) {
                poly = SubdivideCatmullClarkPolyMesh(poly, sOpts);
            } else if (scheme == SubdivScheme::kLoop && sOpts.levels > 0u) {
                poly = SubdivideLoopPolyMesh(poly, sOpts);
            }

            HostTriangleMesh triMesh = TriangulatePolyMesh(poly, sOpts.preserveHardEdges);
            TransformTriangleMeshInPlace(&triMesh, s.worldXform);

            const MaterialDisplacementDesc& activeDisp =
                !s.displacement.mapPath.empty() ? s.displacement : matDisp.disp;
            if (!activeDisp.mapPath.empty()) {
                (void)ApplyDisplacementBinding(&triMesh, activeDisp, basePath);
            } else if (activeDisp.valid) {
                DisplaceMeshProcedural(&triMesh, *outScene, ToDisplacementOptions(activeDisp, true),
                                       matId);
                for (HostProceduralMaterialBinding& pb : outScene->proceduralBindings) {
                    if (pb.matId == matId &&
                        pb.channelNode[static_cast<size_t>(ProceduralChannel::kDisplacement)] >=
                            0) {
                        pb.displacementApplied = true;
                    }
                }
            }

            for (size_t k = 0u; k < triMesh.geom.size(); ++k) {
                const TriGeom& tg = triMesh.geom[k];
                const TriShading& ts = triMesh.shading[k];
                AddTriangle(*outScene, tg.v0, tg.v1, tg.v2, ts.n0, ts.n1, ts.n2, ts.uv0, ts.uv1,
                            ts.uv2, matId, matDisp.emission);
            }
        } else if (s.type == "SphereLight" || s.type == "DiskLight") {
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
                (void)AttachIESProfileToLight(outScene, &pl,
                                              ResolveRelativeAssetPath(s.iesFile, basePath),
                                              baseDir, 0.0f, s.iesNormalize);
            } else if (!goboRel.empty()) {
                const std::optional<float> optAspect =
                    s.hasGoboAspect ? std::optional<float>(s.goboAspect) : std::nullopt;
                (void)AttachGoboTextureToLight(outScene, &pl,
                                               ResolveRelativeAssetPath(goboRel, basePath),
                                               optAspect, s.goboRollDeg, !s.hasConeAngle, 90.0f);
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
                std::string texPath = ResolveRelativeAssetPath(s.rectTexFile, basePath);
                int32_t texId =
                    texCache.LoadFromFile(texPath, true, &outScene->textures, TextureWrap::kClamp);
                if (texId >= 0) {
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
                std::string texPath = ResolveRelativeAssetPath(s.rectTexFile, basePath);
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
            outScene->cameras.emplace_back(NamedCamera{s.name, cam});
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
                HostVolumeGrid vol;
                if (LoadVolumeGridRelativeOrRaw(vdbRel, basePath, &vol)) {
                    GpuMedium med{};
                    med.sigmaA = Vec3f(0.05f);
                    med.sigmaS = Vec3f(1.0f);
                    med.g = 0.0f;
                    med.densityScale = 1.0f;
                    (void)RegisterHeterogeneousVolumeMedium(outScene, std::move(vol), med,
                                                            s.worldXform);
                }
            }
        }
    }

    return outScene->HasRenderableContent();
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
