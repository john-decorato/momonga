#include "scene/loaders/mtlx_loader.hpp"

#include "core/io_utils.hpp"
#include "scene/loaders/loader_utils.hpp"
#include "scene/scene.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace pbrt {

namespace {

struct XmlElem {
    std::string tag;
    std::vector<std::pair<std::string, std::string>> attrs;
    std::vector<XmlElem> children;

    std::string Attr(const std::string& key) const {
        for (const auto& kv : attrs) {
            if (kv.first == key) return kv.second;
        }
        return "";
    }

    void SetAttr(const std::string& key, std::string val) {
        for (auto& kv : attrs) {
            if (kv.first == key) {
                kv.second = std::move(val);
                return;
            }
        }
        attrs.emplace_back(key, std::move(val));
    }
};

std::string DecodeXmlEntities(const std::string& raw) {
    if (raw.find('&') == std::string::npos) return raw;
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0u; i < raw.size(); ++i) {
        if (raw[i] == '&') {
            if (raw.compare(i, 4u, "&lt;") == 0) {
                out.push_back('<');
                i += 3u;
                continue;
            }
            if (raw.compare(i, 4u, "&gt;") == 0) {
                out.push_back('>');
                i += 3u;
                continue;
            }
            if (raw.compare(i, 5u, "&amp;") == 0) {
                out.push_back('&');
                i += 4u;
                continue;
            }
            if (raw.compare(i, 6u, "&quot;") == 0) {
                out.push_back('"');
                i += 5u;
                continue;
            }
            if (raw.compare(i, 6u, "&apos;") == 0) {
                out.push_back('\'');
                i += 5u;
                continue;
            }
        }
        out.push_back(raw[i]);
    }
    return out;
}

void ParseXmlAttributes(const std::string& inner, size_t startPos, XmlElem* outElem) {
    size_t i = startPos;
    const size_t n = inner.size();
    while (i < n) {
        while (i < n && (std::isspace(static_cast<unsigned char>(inner[i])) || inner[i] == '/'))
            ++i;
        if (i >= n) break;
        const size_t kStart = i;
        while (i < n && !std::isspace(static_cast<unsigned char>(inner[i])) && inner[i] != '=' &&
               inner[i] != '/') {
            ++i;
        }
        const std::string key = ToLowerAscii(inner.substr(kStart, i - kStart));
        while (i < n && std::isspace(static_cast<unsigned char>(inner[i])))
            ++i;
        if (i >= n || inner[i] != '=') continue;
        ++i;
        while (i < n && std::isspace(static_cast<unsigned char>(inner[i])))
            ++i;
        if (i >= n || (inner[i] != '"' && inner[i] != '\'')) continue;
        const char quote = inner[i++];
        const size_t vStart = i;
        while (i < n && inner[i] != quote)
            ++i;
        if (i > vStart || i < n) {
            outElem->SetAttr(key, DecodeXmlEntities(inner.substr(vStart, i - vStart)));
        }
        if (i < n && inner[i] == quote) ++i;
    }
}

size_t FindTagClose(const std::string& xml, size_t start) {
    char inQuote = 0;
    for (size_t i = start; i < xml.size(); ++i) {
        char c = xml[i];
        if (inQuote != 0) {
            if (c == inQuote) inQuote = 0;
        } else if (c == '"' || c == '\'') {
            inQuote = c;
        } else if (c == '>') {
            return i;
        }
    }
    return std::string::npos;
}

XmlElem ParseXmlDocument(const std::string& xml) {
    XmlElem root;
    root.tag = "__root__";
    std::vector<XmlElem*> stack;
    stack.push_back(&root);

    size_t pos = 0u;
    while (pos < xml.size()) {
        size_t lt = xml.find('<', pos);
        if (lt == std::string::npos) break;
        if (xml.compare(lt, 4u, "<!--") == 0) {
            size_t endC = xml.find("-->", lt + 4u);
            pos = (endC == std::string::npos) ? xml.size() : (endC + 3u);
            continue;
        }
        if (xml.compare(lt, 2u, "<?") == 0) {
            size_t endP = xml.find("?>", lt + 2u);
            pos = (endP == std::string::npos) ? xml.size() : (endP + 2u);
            continue;
        }
        if (xml.compare(lt, 2u, "<!") == 0) {
            size_t gt = FindTagClose(xml, lt + 2u);
            pos = (gt == std::string::npos) ? xml.size() : (gt + 1u);
            continue;
        }
        size_t gt = FindTagClose(xml, lt + 1u);
        if (gt == std::string::npos) break;
        pos = gt + 1u;

        std::string inner = TrimAscii(xml.substr(lt + 1u, gt - lt - 1u));
        if (inner.empty()) continue;

        if (inner[0] == '/') {
            std::string closeName = ToLowerAscii(TrimAscii(inner.substr(1u)));
            for (size_t k = stack.size(); k > 1u; --k) {
                if (stack[k - 1u]->tag == closeName) {
                    stack.resize(k - 1u);
                    break;
                }
            }
            continue;
        }

        const bool selfClosing = (!inner.empty() && inner.back() == '/');
        if (selfClosing) {
            inner.pop_back();
            inner = TrimAscii(inner);
        }
        size_t sp = 0u;
        while (sp < inner.size() && !std::isspace(static_cast<unsigned char>(inner[sp])))
            ++sp;
        XmlElem elem;
        elem.tag = ToLowerAscii(inner.substr(0u, sp));
        if (sp < inner.size()) {
            ParseXmlAttributes(inner, sp, &elem);
        }

        XmlElem* parent = stack.back();
        parent->children.push_back(std::move(elem));
        if (!selfClosing) {
            stack.push_back(&parent->children.back());
        }
    }
    return root;
}

float ParseFloatStr(const std::string& s, float defVal) {
    if (s.empty()) return defVal;
    char* endPtr = nullptr;
    float v = std::strtof(s.c_str(), &endPtr);
    return (endPtr == s.c_str()) ? defVal : v;
}

bool ParseVectorValues(const std::string& s, Vec3f* outVec, float* outAlpha, int* outCount) {
    if (s.empty() || outVec == nullptr) return false;
    float vals[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    int count = 0;
    const char* p = s.c_str();
    while (*p != '\0' && count < 4) {
        while (*p != '\0' && (std::isspace(static_cast<unsigned char>(*p)) || *p == ','))
            ++p;
        if (*p == '\0') break;
        char* endPtr = nullptr;
        float v = std::strtof(p, &endPtr);
        if (endPtr == p) break;
        vals[count++] = v;
        p = endPtr;
    }
    if (count == 0) return false;
    if (count == 1) {
        *outVec = Vec3f(vals[0], vals[0], vals[0]);
        if (outAlpha != nullptr) *outAlpha = vals[0];
    } else if (count == 2) {
        *outVec = Vec3f(vals[0], vals[1], 0.0f);
        if (outAlpha != nullptr) *outAlpha = 1.0f;
    } else {
        *outVec = Vec3f(vals[0], vals[1], vals[2]);
        if (outAlpha != nullptr) *outAlpha = (count >= 4) ? vals[3] : 1.0f;
    }
    if (outCount != nullptr) *outCount = count;
    return true;
}

struct MtlxParsedGraph {
    std::string name;
    std::unordered_map<std::string, const XmlElem*> nodes;
    std::unordered_map<std::string, const XmlElem*> outputs;
    std::unordered_map<std::string, const XmlElem*> inputs;
    const XmlElem* firstOutput = nullptr;
};

struct MtlxNodeInfo {
    const XmlElem* elem = nullptr;
    const XmlElem* findInput(const std::string& name) const {
        if (elem == nullptr) return nullptr;
        const std::string low = ToLowerAscii(name);
        for (const XmlElem& ch : elem->children) {
            if (ch.tag == "input" && ToLowerAscii(ch.Attr("name")) == low) {
                return &ch;
            }
        }
        return nullptr;
    }
    std::string attrOrInput(const std::string& name) const {
        if (elem == nullptr) return "";
        const std::string low = ToLowerAscii(name);
        std::string a = elem->Attr(low);
        if (!a.empty()) return a;
        if (const XmlElem* in = findInput(low)) {
            std::string v = in->Attr("value");
            if (!v.empty()) return v;
        }
        return "";
    }
};

struct MtlxDocIndex {
    std::unordered_map<std::string, MtlxParsedGraph> graphs;
    std::unordered_map<std::string, const XmlElem*> topNodes;
    std::vector<const XmlElem*> surfaces;
    std::unordered_map<std::string, const XmlElem*> surfacesByName;
    std::vector<const XmlElem*> displacements;
    std::unordered_map<std::string, const XmlElem*> displacementsByName;
    std::vector<const XmlElem*> surfaceMaterials;
};

void CollectXmlElements(const XmlElem& parent, MtlxDocIndex* idx) {
    for (const XmlElem& ch : parent.children) {
        if (ch.tag == "nodegraph") {
            MtlxParsedGraph g;
            g.name = ch.Attr("name");
            for (const XmlElem& gc : ch.children) {
                if (gc.tag == "output") {
                    std::string on = gc.Attr("name");
                    if (!on.empty()) g.outputs[on] = &gc;
                    if (g.firstOutput == nullptr) g.firstOutput = &gc;
                } else if (gc.tag == "input") {
                    std::string in = gc.Attr("name");
                    if (!in.empty()) g.inputs[in] = &gc;
                } else {
                    std::string nn = gc.Attr("name");
                    if (!nn.empty()) g.nodes[nn] = &gc;
                }
            }
            if (!g.name.empty()) {
                idx->graphs[g.name] = std::move(g);
            }
        } else if (ch.tag == "standard_surface" || ch.tag == "open_pbr_surface" ||
                   ch.tag == "layer" || ch.tag == "dielectric_bsdf") {
            idx->surfaces.push_back(&ch);
            std::string nm = ch.Attr("name");
            if (!nm.empty()) idx->surfacesByName[nm] = &ch;
        } else if (ch.tag == "displacement" || ch.tag == "vector_displacement" ||
                   ch.tag == "vectordisplacement") {
            idx->displacements.push_back(&ch);
            std::string nm = ch.Attr("name");
            if (!nm.empty()) idx->displacementsByName[nm] = &ch;
        } else if (ch.tag == "surfacematerial") {
            idx->surfaceMaterials.push_back(&ch);
        } else if (ch.tag == "materialx" || ch.tag == "__root__") {
            CollectXmlElements(ch, idx);
        } else {
            std::string nm = ch.Attr("name");
            if (!nm.empty()) {
                idx->topNodes[nm] = &ch;
            }
        }
    }
}

int32_t EnsureNodeId(const MtlxPortVal& p, const Vec3f& defVec, float defAlpha,
                     Vec3f* outConstVec = nullptr, float* outConstAlpha = nullptr) {
    if (p.connected && p.ref.valid) {
        if (p.ref.procNodeId >= 0) {
            if (outConstVec != nullptr) *outConstVec = p.ref.constVec;
            if (outConstAlpha != nullptr) *outConstAlpha = p.ref.constAlpha;
            return p.ref.procNodeId;
        }
        if (outConstVec != nullptr) *outConstVec = p.ref.constVec;
        if (outConstAlpha != nullptr) *outConstAlpha = p.ref.constAlpha;
        return -1;
    }
    if (p.hasNumeric) {
        if (outConstVec != nullptr) *outConstVec = p.vecVal;
        if (outConstAlpha != nullptr) *outConstAlpha = p.alphaVal;
        return -1;
    }
    if (outConstVec != nullptr) *outConstVec = defVec;
    if (outConstAlpha != nullptr) *outConstAlpha = defAlpha;
    return -1;
}

int ChannelCharToIndex(char ch) {
    char l = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (l == 'r' || l == 'x') return 0;
    if (l == 'g' || l == 'y') return 1;
    if (l == 'b' || l == 'z') return 2;
    if (l == 'a' || l == 'w') return 3;
    return -1;
}

int OutputNameToChannelIdx(const std::string& outName) {
    const std::string low = ToLowerAscii(outName);
    if (low == "outr" || low == "outx" || low == "r" || low == "x") return 0;
    if (low == "outg" || low == "outy" || low == "g" || low == "y") return 1;
    if (low == "outb" || low == "outz" || low == "b" || low == "z") return 2;
    if (low == "outa" || low == "outw" || low == "a" || low == "w") return 3;
    return -1;
}

uint32_t ResolveMathOpMode(const std::string& op) {
    if (op == "add") return 0u;
    if (op == "multiply") return 1u;
    if (op == "subtract") return 2u;
    if (op == "divide") return 3u;
    if (op == "power") return 4u;
    if (op == "min") return 5u;
    if (op == "max") return 6u;
    if (op == "clamp") return 7u;
    if (op == "absval") return 8u;
    if (op == "sin") return 9u;
    if (op == "cos") return 10u;
    if (op == "smoothstep") return 11u;
    if (op == "remap") return 12u;
    if (op == "dotproduct") return 13u;
    if (op == "crossproduct") return 14u;
    if (op == "normalize") return 15u;
    if (op == "magnitude") return 16u;
    if (op == "luminance") return 17u;
    if (op == "invert") return 18u;
    if (op == "floor") return 19u;
    if (op == "modulo" || op == "fract") return 20u;
    if (op == "sqrt") return 21u;
    if (op == "exp") return 22u;
    return 0xFFFFFFFFu;
}

class MtlxCompiler {
public:
    MtlxCompiler(const MtlxDocIndex& doc, const std::filesystem::path& baseDir,
                 SceneTextureCache& texCache, MaterialXResult* res)
        : doc_(doc), baseDir_(baseDir), texCache_(texCache), res_(res) {}

    MtlxCompiledRef CompileInputPort(const XmlElem* inputElem, const MtlxParsedGraph* curGraph,
                                     MtlxImageUsageHint hint) {
        if (inputElem == nullptr) return {};
        std::string ngName = inputElem->Attr("nodegraph");
        std::string nodeName = inputElem->Attr("nodename");
        std::string outName = inputElem->Attr("output");
        std::string ifaceName = inputElem->Attr("interfacename");

        if (!ifaceName.empty() && curGraph != nullptr) {
            auto iit = curGraph->inputs.find(ifaceName);
            if (iit != curGraph->inputs.end()) {
                return CompileInputPort(iit->second, nullptr, hint);
            }
        }
        if (!ngName.empty()) {
            return CompileGraphOutput(ngName, outName, hint);
        }
        if (!nodeName.empty()) {
            return CompileNode(curGraph, nodeName, outName, hint);
        }
        return {};
    }

    MtlxCompiledRef CompileGraphOutput(const std::string& graphName, const std::string& outName,
                                       MtlxImageUsageHint hint) {
        auto git = doc_.graphs.find(graphName);
        if (git == doc_.graphs.end()) return {};
        const MtlxParsedGraph& g = git->second;
        const XmlElem* outElem = nullptr;
        if (!outName.empty()) {
            auto oit = g.outputs.find(outName);
            if (oit != g.outputs.end()) outElem = oit->second;
        }
        if (outElem == nullptr) outElem = g.firstOutput;
        if (outElem == nullptr) return {};

        std::string targetNode = outElem->Attr("nodename");
        std::string targetOut = outElem->Attr("output");
        if (!targetNode.empty()) {
            return CompileNode(&g, targetNode, targetOut, hint);
        }
        return CompileInputPort(outElem, &g, hint);
    }

    MtlxCompiledRef CompileNode(const MtlxParsedGraph* g, const std::string& nodeName,
                                const std::string& outName, MtlxImageUsageHint hint) {
        if (nodeName.empty()) return {};
        const XmlElem* nodeElem = nullptr;
        std::string graphKey;
        if (g != nullptr) {
            auto nit = g->nodes.find(nodeName);
            if (nit != g->nodes.end()) {
                nodeElem = nit->second;
                graphKey = g->name;
            }
        }
        if (nodeElem == nullptr) {
            auto tit = doc_.topNodes.find(nodeName);
            if (tit != doc_.topNodes.end()) {
                nodeElem = tit->second;
                g = nullptr;
            }
        }
        if (nodeElem == nullptr) return {};

        const std::string memoKey = graphKey + "|" + nodeName + "|" + outName + "|" +
                                    std::to_string(static_cast<int>(hint));
        auto mit = memo_.find(memoKey);
        if (mit != memo_.end()) return mit->second;
        if (visiting_.count(memoKey) > 0u) return {};
        visiting_.insert(memoKey);

        MtlxNodeInfo ni{nodeElem};
        auto resolvePort = [&](const std::string& portName,
                               MtlxImageUsageHint subHint) -> MtlxPortVal {
            MtlxPortVal pv;
            const std::string low = ToLowerAscii(portName);
            if (const XmlElem* inElem = ni.findInput(low)) {
                pv.strVal = inElem->Attr("value");
                if (pv.strVal.empty()) pv.strVal = inElem->Attr("file");
                pv.hasNumeric =
                    ParseVectorValues(pv.strVal, &pv.vecVal, &pv.alphaVal, &pv.numComponents);
                if (!inElem->Attr("nodename").empty() || !inElem->Attr("nodegraph").empty() ||
                    !inElem->Attr("interfacename").empty()) {
                    pv.ref = CompileInputPort(inElem, g, subHint);
                    pv.connected = pv.ref.valid;
                }
                if (pv.strVal.empty() && low == "file") {
                    pv.strVal = inElem->Attr("value");
                }
                if (low == "colorspace" && pv.strVal.empty()) {
                    if (const XmlElem* fIn = ni.findInput("file")) {
                        pv.strVal = fIn->Attr("colorspace");
                    }
                }
            }
            if (pv.strVal.empty()) {
                pv.strVal = nodeElem->Attr(low);
                if (!pv.strVal.empty()) {
                    pv.hasNumeric =
                        ParseVectorValues(pv.strVal, &pv.vecVal, &pv.alphaVal, &pv.numComponents);
                }
            }
            return pv;
        };

        std::string valueType = ToLowerAscii(nodeElem->Attr("type"));
        MtlxCompiledRef compiled = CompileMtlxProceduralNode(
            nodeElem->tag, valueType, outName, resolvePort, baseDir_, texCache_, &res_->textures,
            &res_->proceduralNodes, &res_->proceduralRampStops, hint);

        visiting_.erase(memoKey);
        memo_[memoKey] = compiled;
        return compiled;
    }

private:
    const MtlxDocIndex& doc_;
    std::filesystem::path baseDir_;
    SceneTextureCache& texCache_;
    MaterialXResult* res_ = nullptr;
    std::unordered_map<std::string, MtlxCompiledRef> memo_;
    std::unordered_set<std::string> visiting_;
};

} // namespace

MtlxCompiledRef
CompileMtlxProceduralNode(const std::string& rawOpName, const std::string& rawValueType,
                          const std::string& outputName, const MtlxPortResolverFn& resolvePort,
                          const std::filesystem::path& baseDir, SceneTextureCache& texCache,
                          std::vector<HostTexture>* outTextures,
                          std::vector<GpuProceduralNode>* outNodes,
                          std::vector<GpuColorRampStop>* outRamps, MtlxImageUsageHint usageHint) {
    MtlxCompiledRef out{};
    if (outNodes == nullptr || outRamps == nullptr) return out;
    const std::string op = ToLowerAscii(rawOpName);
    const std::string valueType = ToLowerAscii(rawValueType);
    ProceduralGraphBuilder builder(outNodes, outRamps);

    if (op == "constant") {
        MtlxPortVal pv = resolvePort("value", usageHint);
        const Vec3f c = pv.hasNumeric ? pv.vecVal : Vec3f(0.0f);
        const float a = pv.hasNumeric ? pv.alphaVal : 1.0f;
        out.procNodeId = builder.EmitConstant(c, a);
        out.constVec = c;
        out.constAlpha = a;
        out.isConstant = true;
        out.valid = true;
        return out;
    }

    if (op == "texcoord") {
        out.procNodeId = builder.EmitCoord(2u);
        out.valid = true;
        return out;
    }
    if (op == "position") {
        std::string sp = ToLowerAscii(resolvePort("space", usageHint).strVal);
        out.procNodeId = builder.EmitCoord((sp == "world") ? 1u : 0u);
        out.valid = true;
        return out;
    }
    if (op == "normal") {
        std::string sp = ToLowerAscii(resolvePort("space", usageHint).strVal);
        out.procNodeId = builder.EmitCoord((sp == "geometric") ? 4u : 3u);
        out.valid = true;
        return out;
    }
    if (op == "viewdirection") {
        out.procNodeId = builder.EmitCoord(5u);
        out.valid = true;
        return out;
    }

    if (op == "image" || op == "tiledimage") {
        MtlxPortVal fPort = resolvePort("file", usageHint);
        MtlxPortVal uAddr = resolvePort("uaddressmode", usageHint);
        MtlxPortVal vAddr = resolvePort("vaddressmode", usageHint);
        MtlxPortVal filtPort = resolvePort("filtertype", usageHint);
        MtlxPortVal csPort = resolvePort("colorspace", usageHint);
        MtlxPortVal defPort = resolvePort("default", usageHint);
        MtlxPortVal tilingPort = resolvePort("uvtiling", MtlxImageUsageHint::kData);
        MtlxPortVal offsetPort = resolvePort("uvoffset", MtlxImageUsageHint::kData);
        MtlxPortVal tcPort = resolvePort("texcoord", MtlxImageUsageHint::kData);

        const TextureWrap wrapU =
            uAddr.strVal.empty() ? TextureWrap::kRepeat : ParseWrapModeString(uAddr.strVal);
        const TextureWrap wrapV = vAddr.strVal.empty() ? wrapU : ParseWrapModeString(vAddr.strVal);
        const TextureFilter filt = ParseFilterModeString(filtPort.strVal);

        const std::string csLow = ToLowerAscii(csPort.strVal);
        const bool isColorHint = (usageHint == MtlxImageUsageHint::kColor ||
                                  usageHint == MtlxImageUsageHint::kColorPremultAlpha);
        bool isSRGB =
            (isColorHint && (valueType.empty() || valueType == "color3" || valueType == "color4"));
        if (csLow == "raw" || csLow == "linear" || csLow == "lin_rec709" || csLow == "none") {
            isSRGB = false;
        } else if (csLow == "srgb_texture" || csLow == "srgb") {
            isSRGB = true;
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

        const int32_t texId = LoadSceneTextureRelativeOrRaw(
            texCache, fPort.strVal, baseDir, isSRGB, outTextures, wrapU, wrapV, filt, mipMode);

        const Vec2f uvScale =
            tilingPort.hasNumeric ? Vec2f(tilingPort.vecVal.x, tilingPort.vecVal.y) : Vec2f(1.0f);
        const Vec2f uvOff =
            offsetPort.hasNumeric ? Vec2f(offsetPort.vecVal.x, offsetPort.vecVal.y) : Vec2f(0.0f);
        const bool hasUvTransform = tcPort.connected || (std::fabs(uvScale.x - 1.0f) > 1e-5f) ||
                                    (std::fabs(uvScale.y - 1.0f) > 1e-5f) ||
                                    (std::fabs(uvOff.x) > 1e-5f) || (std::fabs(uvOff.y) > 1e-5f);

        int32_t uvNode = -1;
        if (hasUvTransform) {
            int32_t inUv = tcPort.connected ? tcPort.ref.procNodeId : -1;
            if (std::fabs(uvScale.x - 1.0f) > 1e-5f || std::fabs(uvScale.y - 1.0f) > 1e-5f ||
                std::fabs(uvOff.x) > 1e-5f || std::fabs(uvOff.y) > 1e-5f) {
                uvNode = builder.EmitUvTransform(inUv, uvScale, 0.0f, uvOff);
            } else {
                uvNode = inUv;
            }
        }

        uint32_t mode = 0u;
        int outChan = OutputNameToChannelIdx(outputName);
        if (outChan >= 0) {
            mode = static_cast<uint32_t>(outChan + 1);
        } else if (valueType == "float") {
            mode = 1u;
        }

        const Vec3f fb = defPort.hasNumeric ? defPort.vecVal : Vec3f(1.0f);
        const float fbA = defPort.hasNumeric ? defPort.alphaVal : 1.0f;
        out.procNodeId = builder.EmitImage(texId, uvNode, mode, fb, fbA);
        out.plainTexId = texId;
        out.isPlainImage = (texId >= 0) && !hasUvTransform && (mode == 0u || !isColorHint);
        out.valid = true;
        return out;
    }

    if (op == "triplanarprojection") {
        MtlxPortVal fPort = resolvePort("file", usageHint);
        if (fPort.strVal.empty()) fPort = resolvePort("filex", usageHint);
        MtlxPortVal uAddr = resolvePort("uaddressmode", usageHint);
        MtlxPortVal vAddr = resolvePort("vaddressmode", usageHint);
        MtlxPortVal filtPort = resolvePort("filtertype", usageHint);
        MtlxPortVal blendPort = resolvePort("blend", MtlxImageUsageHint::kData);
        MtlxPortVal posPort = resolvePort("position", MtlxImageUsageHint::kData);

        const TextureWrap wrapU =
            uAddr.strVal.empty() ? TextureWrap::kRepeat : ParseWrapModeString(uAddr.strVal);
        const TextureWrap wrapV = vAddr.strVal.empty() ? wrapU : ParseWrapModeString(vAddr.strVal);
        const TextureFilter filt = ParseFilterModeString(filtPort.strVal);
        const bool isSRGB = (usageHint == MtlxImageUsageHint::kColor);
        const TextureMipMode mipMode = (usageHint == MtlxImageUsageHint::kNormal)
                                           ? TextureMipMode::kNormalToksvig
                                           : TextureMipMode::kStandard;
        const int32_t texId = LoadSceneTextureRelativeOrRaw(
            texCache, fPort.strVal, baseDir, isSRGB, outTextures, wrapU, wrapV, filt, mipMode);

        float blend = blendPort.hasNumeric ? blendPort.vecVal.x : 0.2f;
        float sharpness = (blend > 1.0f) ? blend : (1.0f / std::max(0.05f, blend));

        GpuProceduralNode tri{};
        tri.type = static_cast<uint32_t>(ProceduralNodeType::kTriplanar);
        tri.texId = texId;
        tri.inputA = posPort.connected ? posPort.ref.procNodeId : -1;
        if (tri.inputA >= 0 && static_cast<size_t>(tri.inputA) < outNodes->size()) {
            const GpuProceduralNode& posNode = (*outNodes)[static_cast<size_t>(tri.inputA)];
            if (posNode.type == static_cast<uint32_t>(ProceduralNodeType::kCoord) &&
                posNode.mode == 1u) {
                tri.coordSpace = static_cast<uint32_t>(ProceduralCoordSpace::kWorld);
            }
        }
        tri.mode = (usageHint == MtlxImageUsageHint::kNormal) ? 2u : 0u;
        tri.scale = 1.0f;
        tri.param0 = sharpness;
        tri.colorA = Vec3f(1.0f);
        out.procNodeId = builder.PushNode(tri);
        out.valid = true;
        return out;
    }

    if (op == "noise3d" || op == "fractal3d") {
        MtlxPortVal posPort = resolvePort("position", MtlxImageUsageHint::kData);
        MtlxPortVal ampPort = resolvePort("amplitude", MtlxImageUsageHint::kData);
        MtlxPortVal octPort = resolvePort("octaves", MtlxImageUsageHint::kData);
        MtlxPortVal lacPort = resolvePort("lacunarity", MtlxImageUsageHint::kData);
        MtlxPortVal dimPort = resolvePort("diminish", MtlxImageUsageHint::kData);
        MtlxPortVal pivPort = resolvePort("pivot", MtlxImageUsageHint::kData);

        const float amp = ampPort.hasNumeric ? ampPort.vecVal.x : 1.0f;
        const float piv = pivPort.hasNumeric ? pivPort.vecVal.x : 0.0f;

        GpuProceduralNode n{};
        n.type = static_cast<uint32_t>((op == "fractal3d") ? ProceduralNodeType::kFbm3D
                                                           : ProceduralNodeType::kPerlin3D);
        n.inputA = posPort.connected ? posPort.ref.procNodeId : -1;
        n.scale = 1.0f;
        n.octaves = static_cast<uint32_t>(std::clamp(
            static_cast<int>(std::lround(octPort.hasNumeric ? octPort.vecVal.x : 3.0f)), 1, 8));
        n.lacunarity = std::max(1.0f, lacPort.hasNumeric ? lacPort.vecVal.x : 2.0f);
        n.gain = Clamp(dimPort.hasNumeric ? dimPort.vecVal.x : 0.5f, 0.0f, 1.0f);
        if (std::fabs(piv) > 1e-6f) {
            n.colorA = Vec3f(piv - 0.5f * amp);
            n.colorB = Vec3f(piv + 0.5f * amp);
        } else {
            n.colorA = Vec3f(0.0f);
            n.colorB = Vec3f(amp);
        }
        int32_t nodeId = builder.PushNode(n);
        if (ampPort.connected && ampPort.ref.procNodeId >= 0) {
            nodeId =
                builder.EmitMath(1u, nodeId, ampPort.ref.procNodeId, -1, Vec3f(0.0f), Vec3f(0.0f));
        }
        out.procNodeId = nodeId;
        out.valid = true;
        return out;
    }

    if (op == "cellnoise3d" || op == "worleynoise3d") {
        MtlxPortVal posPort = resolvePort("position", MtlxImageUsageHint::kData);
        MtlxPortVal jitPort = resolvePort("jitter", MtlxImageUsageHint::kData);
        MtlxPortVal stylePort = resolvePort("style", MtlxImageUsageHint::kData);

        GpuProceduralNode n{};
        n.type = static_cast<uint32_t>(ProceduralNodeType::kVoronoi3D);
        n.inputA = posPort.connected ? posPort.ref.procNodeId : -1;
        n.scale = 1.0f;
        n.param1 = Clamp(jitPort.hasNumeric ? jitPort.vecVal.x : 1.0f, 0.0f, 1.0f);
        if (op == "cellnoise3d") {
            n.mode = 3u;
        } else {
            int st = stylePort.hasNumeric ? static_cast<int>(std::lround(stylePort.vecVal.x)) : 0;
            n.mode = static_cast<uint32_t>(std::clamp(st, 0, 2));
            n.colorA = Vec3f(0.0f);
            n.colorB = Vec3f(1.0f);
        }
        out.procNodeId = builder.PushNode(n);
        out.valid = true;
        return out;
    }

    if (op == "ramplr" || op == "ramptb" || op == "ramp4") {
        MtlxPortVal tcPort = resolvePort("texcoord", MtlxImageUsageHint::kData);
        int32_t coordNode = tcPort.connected ? tcPort.ref.procNodeId : builder.EmitCoord(2u);

        auto buildRamp1D = [&](const std::string& kA, const std::string& kB, int axis) -> int32_t {
            MtlxPortVal pA = resolvePort(kA, usageHint);
            MtlxPortVal pB = resolvePort(kB, usageHint);
            Vec3f cA(0.0f);
            Vec3f cB(1.0f);
            int32_t nA = EnsureNodeId(pA, Vec3f(0.0f), 1.0f, &cA);
            int32_t nB = EnsureNodeId(pB, Vec3f(1.0f), 1.0f, &cB);
            int32_t tNode = builder.EmitExtractChannel(coordNode, axis);
            if (nA < 0 && nB < 0) {
                return builder.EmitColorRamp(tNode,
                                             {GpuColorRampStop{0.0f, cA.x, cA.y, cA.z},
                                              GpuColorRampStop{1.0f, cB.x, cB.y, cB.z}},
                                             0u);
            }
            int32_t fac = builder.EmitColorRamp(tNode,
                                                {GpuColorRampStop{0.0f, 0.0f, 0.0f, 0.0f},
                                                 GpuColorRampStop{1.0f, 1.0f, 1.0f, 1.0f}},
                                                0u);
            return builder.EmitMix(nA, nB, fac, cA, cB, 0.5f, 0u);
        };

        if (op == "ramplr") {
            out.procNodeId = buildRamp1D("valuel", "valuer", 0);
        } else if (op == "ramptb") {
            out.procNodeId = buildRamp1D("valueb", "valuet", 1);
        } else {
            MtlxPortVal pBL = resolvePort("valuebl", usageHint);
            MtlxPortVal pBR = resolvePort("valuebr", usageHint);
            MtlxPortVal pTL = resolvePort("valuetl", usageHint);
            MtlxPortVal pTR = resolvePort("valuetr", usageHint);
            Vec3f cBL, cBR, cTL, cTR;
            int32_t nBL = EnsureNodeId(pBL, Vec3f(0.0f), 1.0f, &cBL);
            int32_t nBR = EnsureNodeId(pBR, Vec3f(1.0f), 1.0f, &cBR);
            int32_t nTL = EnsureNodeId(pTL, Vec3f(0.0f), 1.0f, &cTL);
            int32_t nTR = EnsureNodeId(pTR, Vec3f(1.0f), 1.0f, &cTR);
            int32_t uNode = builder.EmitExtractChannel(coordNode, 0);
            int32_t vNode = builder.EmitExtractChannel(coordNode, 1);
            int32_t uRamp = builder.EmitColorRamp(uNode,
                                                  {GpuColorRampStop{0.0f, 0.0f, 0.0f, 0.0f},
                                                   GpuColorRampStop{1.0f, 1.0f, 1.0f, 1.0f}},
                                                  0u);
            int32_t bot = (nBL < 0 && nBR < 0)
                              ? builder.EmitColorRamp(uNode,
                                                      {GpuColorRampStop{0.0f, cBL.x, cBL.y, cBL.z},
                                                       GpuColorRampStop{1.0f, cBR.x, cBR.y, cBR.z}},
                                                      0u)
                              : builder.EmitMix(nBL, nBR, uRamp, cBL, cBR, 0.5f, 0u);
            int32_t top = (nTL < 0 && nTR < 0)
                              ? builder.EmitColorRamp(uNode,
                                                      {GpuColorRampStop{0.0f, cTL.x, cTL.y, cTL.z},
                                                       GpuColorRampStop{1.0f, cTR.x, cTR.y, cTR.z}},
                                                      0u)
                              : builder.EmitMix(nTL, nTR, uRamp, cTL, cTR, 0.5f, 0u);
            out.procNodeId = builder.EmitMix(bot, top, vNode, Vec3f(0.0f), Vec3f(1.0f), 0.5f, 0u);
        }
        out.valid = true;
        return out;
    }

    if (op == "mix") {
        MtlxPortVal fgPort = resolvePort("fg", usageHint);
        MtlxPortVal bgPort = resolvePort("bg", usageHint);
        MtlxPortVal mixPort = resolvePort("mix", MtlxImageUsageHint::kData);
        Vec3f cBg, cFg, cFac;
        int32_t nBg = EnsureNodeId(bgPort, Vec3f(0.0f), 1.0f, &cBg);
        int32_t nFg = EnsureNodeId(fgPort, Vec3f(1.0f), 1.0f, &cFg);
        int32_t nFac = EnsureNodeId(mixPort, Vec3f(0.0f), 1.0f, &cFac);
        out.procNodeId = builder.EmitMix(nBg, nFg, nFac, cBg, cFg, cFac.x, 0u);
        out.valid = true;
        return out;
    }

    if (op == "hsvadjust") {
        MtlxPortVal inPort = resolvePort("in", usageHint);
        MtlxPortVal amtPort = resolvePort("amount", MtlxImageUsageHint::kData);
        Vec3f cIn(0.0f);
        int32_t nIn = EnsureNodeId(inPort, Vec3f(0.0f), 1.0f, &cIn);
        Vec3f hsvAmt = amtPort.hasNumeric ? amtPort.vecVal : Vec3f(0.0f, 1.0f, 1.0f);
        GpuProceduralNode hsv{};
        hsv.type = static_cast<uint32_t>(ProceduralNodeType::kHsv);
        hsv.inputA = nIn;
        hsv.colorA = cIn;
        hsv.offset = hsvAmt;
        hsv.param0 = 1.0f;
        out.procNodeId = builder.PushNode(hsv);
        out.valid = true;
        return out;
    }

    if (op == "normalmap") {
        MtlxPortVal inPort = resolvePort("in", MtlxImageUsageHint::kNormal);
        MtlxPortVal scalePort = resolvePort("scale", MtlxImageUsageHint::kData);
        const float sc = scalePort.hasNumeric ? scalePort.vecVal.x : 1.0f;
        out.normalScale = sc;
        out.isNormalMap = true;
        if (inPort.connected && inPort.ref.valid) {
            if (inPort.ref.isPlainImage && inPort.ref.plainTexId >= 0) {
                out.plainTexId = inPort.ref.plainTexId;
                out.isPlainImage = true;
                out.procNodeId = builder.EmitImage(inPort.ref.plainTexId, -1, 5u);
                out.valid = true;
                return out;
            }
            int32_t nId = inPort.ref.procNodeId;
            if (nId >= 0 && static_cast<size_t>(nId) < outNodes->size() &&
                (*outNodes)[static_cast<size_t>(nId)].type ==
                    static_cast<uint32_t>(ProceduralNodeType::kImage) &&
                (*outNodes)[static_cast<size_t>(nId)].mode == 0u) {
                (*outNodes)[static_cast<size_t>(nId)].mode = 5u;
            }
            out.procNodeId = nId;
            out.valid = (nId >= 0);
            return out;
        }
        return out;
    }

    if (op == "bump") {
        MtlxPortVal hPort = resolvePort("height", MtlxImageUsageHint::kData);
        MtlxPortVal scalePort = resolvePort("scale", MtlxImageUsageHint::kData);
        out.normalScale = scalePort.hasNumeric ? scalePort.vecVal.x : 1.0f;
        out.isBumpMap = true;
        if (hPort.connected && hPort.ref.valid) {
            out.procNodeId = hPort.ref.procNodeId;
            out.plainTexId = hPort.ref.plainTexId;
            out.isPlainImage = hPort.ref.isPlainImage;
            out.valid = true;
        }
        return out;
    }

    if (op == "convert") {
        MtlxPortVal inPort = resolvePort("in", usageHint);
        if (inPort.connected && inPort.ref.valid) {
            out = inPort.ref;
            return out;
        }
        if (inPort.hasNumeric) {
            out.procNodeId = builder.EmitConstant(inPort.vecVal, inPort.alphaVal);
            out.constVec = inPort.vecVal;
            out.constAlpha = inPort.alphaVal;
            out.isConstant = true;
            out.valid = true;
        }
        return out;
    }

    if (op == "extract") {
        MtlxPortVal inPort = resolvePort("in", usageHint);
        MtlxPortVal idxPort = resolvePort("index", MtlxImageUsageHint::kData);
        int idx = idxPort.hasNumeric ? static_cast<int>(std::lround(idxPort.vecVal.x)) : 0;
        Vec3f cIn(0.0f);
        int32_t nIn = EnsureNodeId(inPort, Vec3f(0.0f), 1.0f, &cIn);
        if (nIn >= 0) {
            out.procNodeId = builder.EmitExtractChannel(nIn, idx);
        } else {
            float v = (idx == 0) ? cIn.x : ((idx == 1) ? cIn.y : ((idx == 2) ? cIn.z : 1.0f));
            out.procNodeId = builder.EmitConstant(Vec3f(v), v);
        }
        out.valid = true;
        return out;
    }

    if (op == "separate3" || op == "separate4") {
        MtlxPortVal inPort = resolvePort("in", usageHint);
        int ch = std::max(0, OutputNameToChannelIdx(outputName));
        Vec3f cIn(0.0f);
        int32_t nIn = EnsureNodeId(inPort, Vec3f(0.0f), 1.0f, &cIn);
        if (nIn >= 0) {
            out.procNodeId = builder.EmitExtractChannel(nIn, ch);
        } else {
            float v = (ch == 0) ? cIn.x : ((ch == 1) ? cIn.y : ((ch == 2) ? cIn.z : 1.0f));
            out.procNodeId = builder.EmitConstant(Vec3f(v), v);
        }
        out.valid = true;
        return out;
    }

    if (op == "combine3") {
        MtlxPortVal p1 = resolvePort("in1", MtlxImageUsageHint::kData);
        MtlxPortVal p2 = resolvePort("in2", MtlxImageUsageHint::kData);
        MtlxPortVal p3 = resolvePort("in3", MtlxImageUsageHint::kData);
        Vec3f c1, c2, c3;
        int32_t n1 = EnsureNodeId(p1, Vec3f(0.0f), 1.0f, &c1);
        int32_t n2 = EnsureNodeId(p2, Vec3f(0.0f), 1.0f, &c2);
        int32_t n3 = EnsureNodeId(p3, Vec3f(0.0f), 1.0f, &c3);
        out.procNodeId = builder.EmitCombine3(n1, n2, n3, Vec3f(c1.x, c2.x, c3.x));
        out.valid = true;
        return out;
    }

    if (op == "swizzle") {
        MtlxPortVal inPort = resolvePort("in", usageHint);
        std::string ch = resolvePort("channels", MtlxImageUsageHint::kData).strVal;
        Vec3f cIn(0.0f);
        int32_t nIn = EnsureNodeId(inPort, Vec3f(0.0f), 1.0f, &cIn);
        if (ch.empty() || nIn < 0) {
            out.procNodeId = (nIn >= 0) ? nIn : builder.EmitConstant(cIn);
            out.valid = true;
            return out;
        }
        if (ch.size() == 1u) {
            int ci = std::max(0, ChannelCharToIndex(ch[0]));
            out.procNodeId = builder.EmitExtractChannel(nIn, ci);
            out.valid = true;
            return out;
        }
        int c0 = std::max(0, ChannelCharToIndex(ch[0]));
        int c1 = (ch.size() >= 2u) ? std::max(0, ChannelCharToIndex(ch[1])) : c0;
        int c2 = (ch.size() >= 3u) ? std::max(0, ChannelCharToIndex(ch[2])) : c0;
        int32_t e0 = builder.EmitExtractChannel(nIn, c0);
        int32_t e1 = builder.EmitExtractChannel(nIn, c1);
        int32_t e2 = builder.EmitExtractChannel(nIn, c2);
        out.procNodeId = builder.EmitCombine3(e0, e1, e2, Vec3f(0.0f));
        out.valid = true;
        return out;
    }

    const uint32_t mathMode = ResolveMathOpMode(op);
    if (mathMode != 0xFFFFFFFFu) {
        MtlxPortVal pA = resolvePort("in1", usageHint);
        if (!pA.connected && !pA.hasNumeric) pA = resolvePort("in", usageHint);
        MtlxPortVal pB = resolvePort("in2", usageHint);

        if (op == "clamp" || op == "smoothstep") {
            MtlxPortVal pLo = resolvePort("low", MtlxImageUsageHint::kData);
            MtlxPortVal pHi = resolvePort("high", MtlxImageUsageHint::kData);
            Vec3f cA, cLo, cHi;
            int32_t nA = EnsureNodeId(pA, Vec3f(0.0f), 1.0f, &cA);
            int32_t nLo = EnsureNodeId(pLo, Vec3f(0.0f), 1.0f, &cLo);
            int32_t nHi = EnsureNodeId(pHi, Vec3f(1.0f), 1.0f, &cHi);
            out.procNodeId = builder.EmitMath(mathMode, nA, nLo, nHi, cA, cLo, cLo.x, cHi.x);
            out.valid = true;
            return out;
        }

        if (op == "remap") {
            MtlxPortVal pInLo = resolvePort("inlow", MtlxImageUsageHint::kData);
            MtlxPortVal pInHi = resolvePort("inhigh", MtlxImageUsageHint::kData);
            MtlxPortVal pOutLo = resolvePort("outlow", MtlxImageUsageHint::kData);
            MtlxPortVal pOutHi = resolvePort("outhigh", MtlxImageUsageHint::kData);
            Vec3f cA, cIL, cIH, cOL, cOH;
            int32_t nA = EnsureNodeId(pA, Vec3f(0.0f), 1.0f, &cA);
            int32_t nIL = EnsureNodeId(pInLo, Vec3f(0.0f), 1.0f, &cIL);
            int32_t nIH = EnsureNodeId(pInHi, Vec3f(1.0f), 1.0f, &cIH);
            int32_t nOL = EnsureNodeId(pOutLo, Vec3f(0.0f), 1.0f, &cOL);
            int32_t nOH = EnsureNodeId(pOutHi, Vec3f(1.0f), 1.0f, &cOH);
            if (nIL < 0 && nIH < 0 && nOL < 0 && nOH < 0 &&
                (std::fabs(cOL.x) > 1e-6f || std::fabs(cOH.x) > 1e-6f)) {
                out.procNodeId = builder.EmitMath(12u, nA, -1, -1, cA, Vec3f(0.0f), cIL.x, cIH.x,
                                                  Vec3f(cOL.x, cOH.x, 0.0f));
            } else {
                int32_t num = builder.EmitMath(2u, nA, nIL, -1, cA, cIL);
                int32_t den = builder.EmitMath(2u, nIH, nIL, -1, cIH, cIL);
                int32_t norm = builder.EmitMath(3u, num, den, -1, Vec3f(0.0f), Vec3f(1.0f));
                int32_t span = builder.EmitMath(2u, nOH, nOL, -1, cOH, cOL);
                int32_t scaled = builder.EmitMath(1u, norm, span, -1, Vec3f(0.0f), Vec3f(1.0f));
                out.procNodeId = builder.EmitMath(0u, nOL, scaled, -1, cOL, Vec3f(0.0f));
            }
            out.valid = true;
            return out;
        }

        if (op == "invert") {
            MtlxPortVal pAmt = resolvePort("amount", MtlxImageUsageHint::kData);
            Vec3f cA, cAmt;
            int32_t nA = EnsureNodeId(pA, Vec3f(0.0f), 1.0f, &cA);
            int32_t nAmt = EnsureNodeId(pAmt, Vec3f(1.0f), 1.0f, &cAmt);
            if (nAmt < 0 && std::fabs(cAmt.x - 1.0f) < 1e-5f && std::fabs(cAmt.y - 1.0f) < 1e-5f &&
                std::fabs(cAmt.z - 1.0f) < 1e-5f) {
                out.procNodeId = builder.EmitMath(18u, nA, -1, -1, cA, Vec3f(1.0f));
            } else {
                out.procNodeId = builder.EmitMath(2u, nAmt, nA, -1, cAmt, cA);
            }
            out.valid = true;
            return out;
        }

        if (op == "modulo") {
            Vec3f cA, cB;
            int32_t nA = EnsureNodeId(pA, Vec3f(0.0f), 1.0f, &cA);
            int32_t nB = EnsureNodeId(pB, Vec3f(1.0f), 1.0f, &cB);
            if (nB < 0 && std::fabs(cB.x - 1.0f) < 1e-5f && std::fabs(cB.y - 1.0f) < 1e-5f &&
                std::fabs(cB.z - 1.0f) < 1e-5f) {
                out.procNodeId = builder.EmitMath(20u, nA, -1, -1, cA, Vec3f(1.0f));
            } else {
                int32_t div = builder.EmitMath(3u, nA, nB, -1, cA, cB);
                int32_t frac = builder.EmitMath(20u, div, -1, -1, Vec3f(0.0f), Vec3f(1.0f));
                out.procNodeId = builder.EmitMath(1u, frac, nB, -1, Vec3f(0.0f), cB);
            }
            out.valid = true;
            return out;
        }

        Vec3f defB(0.0f);
        if (mathMode == 1u || mathMode == 3u || mathMode == 4u) defB = Vec3f(1.0f);
        Vec3f cA, cB;
        float aA = 1.0f;
        float aB = 1.0f;
        int32_t nA = EnsureNodeId(pA, Vec3f(0.0f), 1.0f, &cA, &aA);
        int32_t nB = EnsureNodeId(pB, defB, 1.0f, &cB, &aB);
        out.procNodeId = builder.EmitMath(mathMode, nA, nB, -1, cA, cB, aA, aB);
        out.valid = true;
        return out;
    }

    return out;
}

bool LoadMaterialXString(const std::string& xmlContent, MaterialXResult* outResult,
                         const std::string& baseDir) {
    if (outResult == nullptr || xmlContent.empty()) return false;
    *outResult = MaterialXResult{};

    const XmlElem xmlRoot = ParseXmlDocument(xmlContent);
    MtlxDocIndex doc;
    CollectXmlElements(xmlRoot, &doc);

    const XmlElem* chosenSurface = doc.surfaces.empty() ? nullptr : doc.surfaces.front();
    const XmlElem* chosenDisp = doc.displacements.empty() ? nullptr : doc.displacements.front();
    if (!doc.surfaceMaterials.empty()) {
        MtlxNodeInfo sm{doc.surfaceMaterials.front()};
        if (const XmlElem* ssIn = sm.findInput("surfaceshader")) {
            auto sit = doc.surfacesByName.find(ssIn->Attr("nodename"));
            if (sit != doc.surfacesByName.end()) chosenSurface = sit->second;
        }
        if (const XmlElem* dsIn = sm.findInput("displacementshader")) {
            auto dit = doc.displacementsByName.find(dsIn->Attr("nodename"));
            if (dit != doc.displacementsByName.end()) chosenDisp = dit->second;
        }
    }

    if (chosenSurface == nullptr && chosenDisp == nullptr) return false;

    const std::filesystem::path basePath(baseDir);
    SceneTextureCache texCache;
    MtlxCompiler compiler(doc, basePath, texCache, outResult);

    int32_t procDispNode = -1;
    if (chosenDisp != nullptr) {
        MtlxNodeInfo dn{chosenDisp};
        MaterialXDisplacement& md = outResult->displacement;
        md.valid = true;
        md.isVector = (chosenDisp->tag != "displacement");
        md.scale = ParseFloatStr(dn.attrOrInput("scale"), 1.0f);
        md.midlevel = ParseFloatStr(dn.attrOrInput("midlevel"), 0.0f);
        md.vectorObjectSpace = (ToLowerAscii(dn.attrOrInput("space")) == "object");

        const XmlElem* dispIn = dn.findInput("displacement");
        if (dispIn == nullptr) dispIn = dn.findInput("vector");
        if (dispIn == nullptr) dispIn = dn.findInput("height");
        if (dispIn != nullptr) {
            if (ToLowerAscii(dispIn->Attr("type")) == "vector3") md.isVector = true;
            if (!dispIn->Attr("nodename").empty() || !dispIn->Attr("nodegraph").empty()) {
                MtlxCompiledRef dRef =
                    compiler.CompileInputPort(dispIn, nullptr, MtlxImageUsageHint::kData);
                const XmlElem* plainImgElem = nullptr;
                if (!dispIn->Attr("nodegraph").empty()) {
                    auto git = doc.graphs.find(dispIn->Attr("nodegraph"));
                    if (git != doc.graphs.end()) {
                        const XmlElem* oe = nullptr;
                        if (!dispIn->Attr("output").empty()) {
                            auto oit = git->second.outputs.find(dispIn->Attr("output"));
                            if (oit != git->second.outputs.end()) oe = oit->second;
                        } else {
                            oe = git->second.firstOutput;
                        }
                        if (oe != nullptr) {
                            auto nit = git->second.nodes.find(oe->Attr("nodename"));
                            if (nit != git->second.nodes.end()) plainImgElem = nit->second;
                        }
                    }
                } else if (!dispIn->Attr("nodename").empty()) {
                    auto tit = doc.topNodes.find(dispIn->Attr("nodename"));
                    if (tit != doc.topNodes.end()) plainImgElem = tit->second;
                }
                const bool targetIsSimpleImg =
                    (plainImgElem != nullptr &&
                     (plainImgElem->tag == "image" || plainImgElem->tag == "tiledimage") &&
                     (dRef.isPlainImage || dRef.plainTexId < 0));
                if (targetIsSimpleImg) {
                    md.mapPath = MtlxNodeInfo{plainImgElem}.attrOrInput("file");
                }
                if (dRef.valid && md.mapPath.empty() && dRef.procNodeId >= 0) {
                    procDispNode = dRef.procNodeId;
                }
            } else {
                std::string valStr = dispIn->Attr("value");
                if (!valStr.empty()) {
                    char* endPtr = nullptr;
                    float numV = std::strtof(valStr.c_str(), &endPtr);
                    if (endPtr == valStr.c_str() || (*endPtr != '\0' && *endPtr != ',')) {
                        md.mapPath = valStr;
                    } else if (ToLowerAscii(dispIn->Attr("type")) == "float" &&
                               std::fabs(numV) > 0.0f) {
                        md.scale *= numV;
                    }
                }
            }
        }
        if (md.mapPath.empty() && !chosenDisp->Attr("file").empty()) {
            md.mapPath = chosenDisp->Attr("file");
        }
    }

    if (chosenSurface == nullptr) {
        outResult->material = MakePrincipledMaterial(Vec3f(0.8f), 0.0f, 0.25f, 1.5f);
        InitDefaultMaterialExt(&outResult->materialExt);
        if (procDispNode >= 0) {
            HostProceduralMaterialBinding& pb =
                EnsureProceduralMaterialBinding(&outResult->proceduralBindings, 0u);
            pb.channelNode[static_cast<size_t>(ProceduralChannel::kDisplacement)] = procDispNode;
            outResult->material.flags |= kMatFlagProcedural;
        }
        return true;
    }

    MtlxNodeInfo surf{chosenSurface};
    const bool isExplicitLayer =
        (chosenSurface->tag == "layer" || chosenSurface->tag == "dielectric_bsdf");

    auto getScalar = [&](const std::string& name, float def) -> float {
        return ParseFloatStr(surf.attrOrInput(name), def);
    };
    auto getVec3 = [&](const std::string& name, const Vec3f& def) -> Vec3f {
        Vec3f v = def;
        if (ParseVectorValues(surf.attrOrInput(name), &v, nullptr, nullptr)) return v;
        return def;
    };
    auto hasInput = [&](const std::string& name) -> bool {
        return surf.findInput(name) != nullptr || !chosenSurface->Attr(ToLowerAscii(name)).empty();
    };
    auto compileSurfPort = [&](const std::string& name,
                               MtlxImageUsageHint hint) -> MtlxCompiledRef {
        if (const XmlElem* inElem = surf.findInput(name)) {
            if (!inElem->Attr("nodename").empty() || !inElem->Attr("nodegraph").empty()) {
                return compiler.CompileInputPort(inElem, nullptr, hint);
            }
        }
        return {};
    };
    auto compileFirstPort = [&](std::initializer_list<const char*> names,
                                MtlxImageUsageHint hint) -> MtlxCompiledRef {
        for (const char* nm : names) {
            MtlxCompiledRef r = compileSurfPort(nm, hint);
            if (r.valid) return r;
        }
        return {};
    };

    float baseWeight =
        hasInput("base_weight") ? getScalar("base_weight", 1.0f) : getScalar("base", 1.0f);
    Vec3f baseColor = getVec3("base_color", Vec3f(0.8f)) * baseWeight;
    float metalness = Clamp(hasInput("metalness") ? getScalar("metalness", 0.0f)
                                                  : getScalar("base_metalness", 0.0f),
                            0.0f, 1.0f);
    float rough = Clamp(getScalar("specular_roughness", 0.25f), 0.0f, 1.0f);
    float ior = fmaxf(1.01f, hasInput("specular_ior") ? getScalar("specular_ior", 1.5f)
                                                      : getScalar("specular_IOR", 1.5f));
    float transmission = Clamp(hasInput("transmission") ? getScalar("transmission", 0.0f)
                                                        : getScalar("transmission_weight", 0.0f),
                               0.0f, 1.0f);
    float sssW = hasInput("subsurface") ? getScalar("subsurface", 0.0f)
                                        : getScalar("subsurface_weight", 0.0f);
    float coatWeight = Clamp(
        hasInput("coat") ? getScalar("coat", 0.0f) : getScalar("coat_weight", 0.0f), 0.0f, 1.0f);
    float coatRough = Clamp(getScalar("coat_roughness", 0.1f), 0.0f, 1.0f);
    float coatIor = fmaxf(1.0f, hasInput("coat_ior") ? getScalar("coat_ior", 1.5f)
                                                     : getScalar("coat_IOR", 1.5f));
    float coatThickness =
        fmaxf(0.0f, hasInput("coat_thickness") ? getScalar("coat_thickness", 0.01f)
                                               : getScalar("thickness", 0.01f));
    Vec3f coatColor = ClampVec(getVec3("coat_color", Vec3f(1.0f)), 1e-4f, 1.0f);
    Vec3f coatSigma(0.0f);
    if (hasInput("attenuation_sigma")) {
        coatSigma = Max(getVec3("attenuation_sigma", Vec3f(0.0f)), Vec3f(0.0f));
    } else if (coatColor.x < 0.999f || coatColor.y < 0.999f || coatColor.z < 0.999f) {
        coatSigma = Vec3f(-std::log(coatColor.x), -std::log(coatColor.y), -std::log(coatColor.z));
    }

    GpuMaterialExt matExt{};
    InitDefaultMaterialExt(&matExt);

    GpuMaterial baseMat{};
    if (sssW > 0.1f) {
        Vec3f sssRad = getVec3("subsurface_radius", Vec3f(0.05f));
        float sssScale = fmaxf(1e-4f, getScalar("subsurface_scale", 1.0f));
        float sssAniso = Clamp(getScalar("subsurface_anisotropy", 0.0f), -0.99f, 0.99f);
        baseMat = MakeSubsurfaceMaterial(baseColor, sssRad * sssW, ior, sssAniso);
        baseMat.roughness = rough;
        baseMat.roughnessV = rough;
        matExt.sssScale = sssScale;
        std::string sssType =
            ToLowerAscii(hasInput("subsurface_type") ? surf.attrOrInput("subsurface_type")
                                                     : surf.attrOrInput("subsurface_mode"));
        if (sssType == "diffusion" || sssType == "burley") {
            matExt.sssMode = 2u;
        } else if (sssType == "standard" || sssType == "classical") {
            matExt.sssMode = 1u;
        } else {
            matExt.sssMode = 0u;
        }
    } else if (transmission > 0.5f && metalness < 0.2f) {
        baseMat = MakeGlassMaterial(baseColor, ior, rough);
    } else if (isExplicitLayer && metalness <= 0.01f) {
        baseMat =
            MakeMatteMaterial(baseColor, Clamp(getScalar("diffuse_roughness", 0.0f), 0.0f, 1.0f));
    } else {
        baseMat = MakePrincipledMaterial(baseColor, metalness, rough, ior);
    }

    float sheenW = Clamp(
        hasInput("sheen") ? getScalar("sheen", 0.0f) : getScalar("fuzz_weight", 0.0f), 0.0f, 1.0f);
    if (sheenW > 0.0f) {
        Vec3f shCol = hasInput("sheen_color") ? getVec3("sheen_color", Vec3f(1.0f))
                                              : getVec3("fuzz_color", Vec3f(1.0f));
        baseMat.sheenColor = shCol * sheenW;
        baseMat.sheenRoughness =
            Clamp(hasInput("sheen_roughness") ? getScalar("sheen_roughness", 0.35f)
                                              : getScalar("fuzz_roughness", 0.35f),
                  0.02f, 1.0f);
    }

    float thinFilmThick = getScalar("thin_film_thickness", 0.0f);
    float thinFilmW = getScalar("thin_film_weight", 1.0f);
    float thinFilmIor = fmaxf(1.05f, getScalar("thin_film_ior", 1.4f));
    if (thinFilmThick > 1.0f && thinFilmW > 1e-4f) {
        baseMat.iridescenceThicknessNm = thinFilmThick;
        baseMat.iridescence = Clamp(thinFilmW, 0.0f, 1.0f);
        baseMat.iridescenceIor = thinFilmIor;
    }
    baseMat.dispersionAbbe = fmaxf(0.0f, getScalar("dispersion_abbe_number", 0.0f));

    const XmlElem* baseIn = surf.findInput("base_color");
    const XmlElem* opIn = surf.findInput("opacity");
    if (opIn == nullptr) opIn = surf.findInput("geometry_opacity");
    bool samePlainBaseOpacity = false;
    if (baseIn != nullptr && opIn != nullptr) {
        std::string bGraph = baseIn->Attr("nodegraph");
        std::string bNode = baseIn->Attr("nodename");
        std::string oGraph = opIn->Attr("nodegraph");
        std::string oNode = opIn->Attr("nodename");
        if ((!bNode.empty() && bNode == oNode && bGraph == oGraph) ||
            (!bGraph.empty() && bGraph == oGraph &&
             baseIn->Attr("output") == opIn->Attr("output"))) {
            samePlainBaseOpacity = true;
        }
    }

    MtlxCompiledRef rBase =
        compileSurfPort("base_color", samePlainBaseOpacity ? MtlxImageUsageHint::kColorPremultAlpha
                                                           : MtlxImageUsageHint::kColor);
    if (samePlainBaseOpacity && !(rBase.valid && rBase.isPlainImage)) {
        samePlainBaseOpacity = false;
    }
    MtlxCompiledRef rOpacity =
        samePlainBaseOpacity
            ? rBase
            : compileFirstPort({"opacity", "geometry_opacity"}, MtlxImageUsageHint::kOpacity);
    MtlxCompiledRef rMetal =
        compileFirstPort({"metalness", "base_metalness"}, MtlxImageUsageHint::kData);
    MtlxCompiledRef rRough = compileSurfPort("specular_roughness", MtlxImageUsageHint::kData);
    MtlxCompiledRef rNorm = compileSurfPort("normal", MtlxImageUsageHint::kNormal);
    MtlxCompiledRef rCoat = compileFirstPort({"coat", "coat_weight"}, MtlxImageUsageHint::kData);
    MtlxCompiledRef rCoatRough = compileSurfPort("coat_roughness", MtlxImageUsageHint::kData);
    MtlxCompiledRef rSheenCol =
        compileFirstPort({"sheen_color", "fuzz_color"}, MtlxImageUsageHint::kColor);
    MtlxCompiledRef rSheenRough =
        compileFirstPort({"sheen_roughness", "fuzz_roughness"}, MtlxImageUsageHint::kData);
    MtlxCompiledRef rThinThick = compileSurfPort("thin_film_thickness", MtlxImageUsageHint::kData);
    MtlxCompiledRef rThinWeight =
        compileFirstPort({"iridescence", "thin_film_weight"}, MtlxImageUsageHint::kData);
    MtlxCompiledRef rEmit = compileSurfPort("emission_color", MtlxImageUsageHint::kColor);
    MtlxCompiledRef rSss = compileSurfPort("subsurface_radius", MtlxImageUsageHint::kColor);

    HostProceduralMaterialBinding bind;
    bind.matId = 0u;
    bind.albedoReplace = true;
    bool hasProcGraph = false;

    auto bindChannel = [&](ProceduralChannel ch, int32_t nodeId) {
        if (nodeId >= 0) {
            bind.channelNode[static_cast<size_t>(ch)] = nodeId;
            hasProcGraph = true;
        }
    };

    if (rBase.valid) {
        if (rBase.isPlainImage && rBase.plainTexId >= 0) {
            baseMat.albedoTexId = rBase.plainTexId;
            baseMat.albedo = Vec3f(baseWeight);
        } else if (rBase.procNodeId >= 0) {
            int32_t colNode = rBase.procNodeId;
            if (std::fabs(baseWeight - 1.0f) > 1e-4f) {
                ProceduralGraphBuilder b(&outResult->proceduralNodes,
                                         &outResult->proceduralRampStops);
                colNode = b.EmitMath(1u, colNode, -1, -1, Vec3f(0.0f), Vec3f(baseWeight));
            }
            bindChannel(ProceduralChannel::kAlbedo, colNode);
        }
    }

    if (rMetal.valid && rMetal.procNodeId >= 0) {
        bindChannel(ProceduralChannel::kMetallic, rMetal.procNodeId);
    }
    if (rRough.valid && rRough.procNodeId >= 0) {
        bindChannel(ProceduralChannel::kRoughness, rRough.procNodeId);
    }

    if (rNorm.valid) {
        if (rNorm.isBumpMap) {
            bind.bumpStrength = rNorm.normalScale;
            if (rNorm.isPlainImage && rNorm.plainTexId >= 0) {
                baseMat.bumpTexId = rNorm.plainTexId;
                baseMat.normalScale = rNorm.normalScale;
            } else if (rNorm.procNodeId >= 0) {
                bindChannel(ProceduralChannel::kBump, rNorm.procNodeId);
            }
        } else if (rNorm.isPlainImage && rNorm.plainTexId >= 0) {
            baseMat.normalTexId = rNorm.plainTexId;
            baseMat.normalScale = rNorm.normalScale;
            if (IsTwoChannelNormalTexture(outResult->textures, rNorm.plainTexId)) {
                baseMat.flags |= kMatFlagNormalTwoChannel;
            }
        } else if (rNorm.procNodeId >= 0) {
            bindChannel(ProceduralChannel::kNormal, rNorm.procNodeId);
            baseMat.normalScale = rNorm.normalScale;
            if (static_cast<size_t>(rNorm.procNodeId) < outResult->proceduralNodes.size()) {
                const GpuProceduralNode& rn =
                    outResult->proceduralNodes[static_cast<size_t>(rNorm.procNodeId)];
                if (rn.type == static_cast<uint32_t>(ProceduralNodeType::kTriplanar) &&
                    (rn.mode == 1u || rn.mode == 2u)) {
                    bind.normalIsWorldSpace = true;
                }
            }
        }
    }

    if (rCoat.valid) {
        if (rCoat.isPlainImage && rCoat.plainTexId >= 0) {
            matExt.coatTexId = rCoat.plainTexId;
            baseMat.flags |= kMatFlagClearcoatTex;
            if (coatWeight <= 0.0f) coatWeight = 1.0f;
        } else if (rCoat.procNodeId >= 0) {
            bindChannel(ProceduralChannel::kClearcoat, rCoat.procNodeId);
        }
    }
    if (rCoatRough.valid) {
        if (rCoatRough.isPlainImage && rCoatRough.plainTexId >= 0) {
            matExt.coatRoughTexId = rCoatRough.plainTexId;
        } else if (rCoatRough.procNodeId >= 0) {
            bindChannel(ProceduralChannel::kClearcoatRough, rCoatRough.procNodeId);
        }
    }

    if (rSheenCol.valid) {
        if (rSheenCol.isPlainImage && rSheenCol.plainTexId >= 0) {
            matExt.sheenColorTexId = rSheenCol.plainTexId;
            baseMat.flags |= kMatFlagSheenTex;
            if (Luminance(baseMat.sheenColor) <= 0.0f) baseMat.sheenColor = Vec3f(1.0f);
        } else if (rSheenCol.procNodeId >= 0) {
            bindChannel(ProceduralChannel::kSheen, rSheenCol.procNodeId);
        }
    }
    if (rSheenRough.valid) {
        if (rSheenRough.isPlainImage && rSheenRough.plainTexId >= 0) {
            matExt.sheenRoughTexId = rSheenRough.plainTexId;
        } else if (rSheenRough.procNodeId >= 0) {
            bindChannel(ProceduralChannel::kSheenRough, rSheenRough.procNodeId);
        }
    }

    if (rThinThick.valid) {
        if (rThinThick.isPlainImage && rThinThick.plainTexId >= 0) {
            matExt.iridescenceThickTexId = rThinThick.plainTexId;
        } else if (rThinThick.procNodeId >= 0) {
            bindChannel(ProceduralChannel::kIridescenceThick, rThinThick.procNodeId);
            if (!rThinWeight.valid && baseMat.iridescence <= 0.0f) {
                baseMat.iridescence = 1.0f;
            }
        }
    }
    if (rThinWeight.valid) {
        if (rThinWeight.isPlainImage && rThinWeight.plainTexId >= 0) {
            matExt.iridescenceTexId = rThinWeight.plainTexId;
            baseMat.flags |= kMatFlagIridescenceTex;
        } else if (rThinWeight.procNodeId >= 0) {
            bindChannel(ProceduralChannel::kIridescence, rThinWeight.procNodeId);
        }
    }

    if (rEmit.valid) {
        float emWeight = hasInput("emission_luminance")
                             ? getScalar("emission_luminance", 1.0f)
                             : (hasInput("emission") ? getScalar("emission", 1.0f) : 1.0f);
        if (emWeight > 0.0f) {
            if (rEmit.isPlainImage && rEmit.plainTexId >= 0) {
                baseMat.emissiveTexId = rEmit.plainTexId;
                matExt.emissionColor = Vec3f(1.0f);
                matExt.emissionScale = emWeight;
            } else if (rEmit.procNodeId >= 0) {
                bindChannel(ProceduralChannel::kEmission, rEmit.procNodeId);
                matExt.emissionColor = Vec3f(1.0f);
                matExt.emissionScale = emWeight;
            }
        }
    } else if (hasInput("emission_color")) {
        float emWeight = hasInput("emission_luminance")
                             ? getScalar("emission_luminance", 1.0f)
                             : (hasInput("emission") ? getScalar("emission", 1.0f) : 1.0f);
        Vec3f ec = getVec3("emission_color", Vec3f(0.0f));
        if (Luminance(ec) > 0.0f && emWeight > 0.0f) {
            matExt.emissionColor = ec;
            matExt.emissionScale = emWeight;
        }
    }

    if (rOpacity.valid) {
        baseMat.flags |= kMatFlagAlphaMask;
        if (!samePlainBaseOpacity && rOpacity.procNodeId >= 0) {
            bindChannel(ProceduralChannel::kOpacity, rOpacity.procNodeId);
        }
    } else if (hasInput("opacity") || hasInput("geometry_opacity")) {
        float opVal = Clamp(hasInput("opacity") ? getScalar("opacity", 1.0f)
                                                : getScalar("geometry_opacity", 1.0f),
                            0.0f, 1.0f);
        baseMat.opacity = opVal;
        if (opVal < 0.999f && transmission <= 0.5f) {
            baseMat.flags |= kMatFlagAlphaMask;
        }
    }

    if (rSss.valid) {
        if (rSss.isPlainImage && rSss.plainTexId >= 0) {
            matExt.sssMfpTexId = rSss.plainTexId;
        } else if (rSss.procNodeId >= 0) {
            bindChannel(ProceduralChannel::kSss, rSss.procNodeId);
        }
    }

    if (procDispNode >= 0) {
        bindChannel(ProceduralChannel::kDisplacement, procDispNode);
    }

    if (hasProcGraph) {
        baseMat.flags |= kMatFlagProcedural;
        outResult->proceduralBindings.push_back(bind);
    }

    if (MaterialExtHasNonDefault(matExt)) {
        baseMat.flags |= kMatFlagHasExt;
    }

    const bool promoteToLayered =
        !hasProcGraph && (isExplicitLayer || (coatWeight >= 0.99f && sssW <= 0.1f));
    if (promoteToLayered) {
        uint32_t botId = 0xFFFFFFFFu;
        botId = static_cast<uint32_t>(outResult->extraMaterials.size());
        outResult->extraMaterials.push_back(baseMat);
        outResult->material =
            MakeLayeredMaterial(botId, coatIor, coatRough, coatThickness, coatSigma);
        outResult->material.albedo = baseMat.albedo;
        outResult->material.albedoTexId = baseMat.albedoTexId;
        outResult->material.normalTexId = baseMat.normalTexId;
        outResult->material.bumpTexId = baseMat.bumpTexId;
        outResult->material.normalScale = baseMat.normalScale;
        outResult->material.flags |=
            (baseMat.flags &
             (kMatFlagHasExt | kMatFlagAlphaMask | kMatFlagNormalTwoChannel | kMatFlagProcedural));
        if (thinFilmThick > 1.0f && thinFilmW > 1e-4f) {
            outResult->material.iridescenceThicknessNm = thinFilmThick;
            outResult->material.iridescence = Clamp(thinFilmW, 0.0f, 1.0f);
            outResult->material.iridescenceIor = thinFilmIor;
        }
        outResult->materialExt = matExt;
        return true;
    }

    if (isExplicitLayer && static_cast<MaterialType>(baseMat.type) == MaterialType::kMatte) {
        baseMat.type = static_cast<uint32_t>(MaterialType::kPrincipled);
        baseMat.category = static_cast<uint32_t>(MaterialCategory::kGlossy);
        baseMat.specular = Vec3f(1.0f);
        baseMat.roughness = rough;
        baseMat.roughnessV = rough;
        baseMat.metallic = metalness;
        baseMat.eta = ior;
    }
    baseMat.clearcoat = coatWeight;
    baseMat.clearcoatRoughness = Clamp(coatRough, 0.01f, 1.0f);
    outResult->material = baseMat;
    outResult->materialExt = matExt;
    return true;
}

bool LoadMaterialXString(const std::string& xmlContent, GpuMaterial* outMat,
                         std::vector<GpuMaterial>* outMaterials, GpuMaterialExt* outExt,
                         MaterialXDisplacement* outDisp) {
    if (outMat == nullptr || xmlContent.empty()) return false;
    MaterialXResult res;
    if (!LoadMaterialXString(xmlContent, &res, "")) return false;
    *outMat = res.material;
    if (outMaterials != nullptr) {
        outMaterials->insert(outMaterials->end(), res.extraMaterials.begin(),
                             res.extraMaterials.end());
    }
    if (outExt != nullptr) *outExt = res.materialExt;
    if (outDisp != nullptr) *outDisp = res.displacement;
    return true;
}

bool LoadMaterialXFile(const std::string& path, MaterialXResult* outResult) {
    if (outResult == nullptr) return false;
    *outResult = MaterialXResult{};
    std::string xmlText;
    if (!ReadTextFile(path, &xmlText)) return false;
    const std::filesystem::path parentDir = std::filesystem::path(path).parent_path();
    if (!LoadMaterialXString(xmlText, outResult, parentDir.string())) {
        return false;
    }
    if (outResult->displacement.valid && !outResult->displacement.mapPath.empty()) {
        std::string resolved = ResolveRelativeAssetPath(outResult->displacement.mapPath, parentDir);
        if (IsUdimTexturePattern(resolved) || std::filesystem::exists(resolved)) {
            outResult->displacement.mapPath = std::move(resolved);
        }
    }
    return true;
}

} // namespace pbrt
