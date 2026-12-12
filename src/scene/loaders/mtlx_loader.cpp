#include "scene/loaders/mtlx_loader.hpp"

#include "core/io_utils.hpp"
#include "scene/loaders/loader_utils.hpp"
#include "scene/scene.hpp"

#include <pugixml.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace pbrt {

namespace {

constexpr auto kHCol = MtlxImageUsageHint::kColor;
constexpr auto kHDat = MtlxImageUsageHint::kData;
constexpr auto kHNrm = MtlxImageUsageHint::kNormal;
constexpr auto kHOpc = MtlxImageUsageHint::kOpacity;
constexpr auto kHPrm = MtlxImageUsageHint::kColorPremultAlpha;

using NT = ProceduralNodeType;
using CS = ProceduralCoordSpace;
using Ch = ProceduralChannel;
using MT = MaterialType;
using MC = MaterialCategory;
using Path = std::filesystem::path;
using Str = std::string;
using SV = std::string_view;
using Xml = pugi::xml_node;
using Ref = MtlxCompiledRef;
using Names = std::initializer_list<const char*>;

template <typename E> constexpr uint32_t U32(E e) {
    return static_cast<uint32_t>(e);
}

GpuProceduralNode* NodeAt(std::vector<GpuProceduralNode>* ns, int32_t id) {
    return (ns != nullptr && id >= 0 && size_t(id) < ns->size()) ? &(*ns)[size_t(id)] : nullptr;
}

Str LocalTagLower(const Xml& n) {
    if (!n) return "";
    const Str raw = ToLowerAscii(n.name());
    if (raw == "xi:include" || (raw.size() > 8u && raw.ends_with(":include"))) return "xi:include";
    const size_t c = raw.find(':');
    return (c != Str::npos) ? raw.substr(c + 1u) : raw;
}

pugi::xml_attribute FindAttrCI(const Xml& n, const char* key) {
    if (!n || key == nullptr) return {};
    if (auto a = n.attribute(key)) return a;
    for (const auto& a : n.attributes())
        if (ToLowerAscii(a.name()) == key) return a;
    return {};
}

Str GetAttrCI(const Xml& n, const char* key) {
    const auto a = FindAttrCI(n, key);
    return a ? Str(a.value()) : Str{};
}

bool HasAttrCI(const Xml& n, const char* key) {
    return bool(FindAttrCI(n, key));
}

bool ParseBoolStr(const Str& raw, bool defVal = false) {
    const Str low = ToLowerAscii(TrimAscii(raw));
    if (low == "true" || low == "1" || low == "yes" || low == "on") return true;
    return (low == "false" || low == "0" || low == "no" || low == "off") ? false : defVal;
}

float ParseFloatStr(const Str& s, float defVal) {
    if (s.empty()) return defVal;
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    return (end == s.c_str()) ? defVal : v;
}

bool ParseVec(const Str& s, Vec3f* outV, float* outA = nullptr, int* outN = nullptr) {
    if (s.empty() || outV == nullptr) return false;
    float v[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    int n = 0;
    for (const char* p = s.c_str(); *p != '\0' && n < 4;) {
        while (*p != '\0' && (std::isspace(static_cast<unsigned char>(*p)) || *p == ','))
            ++p;
        char* end = nullptr;
        const float f = std::strtof(p, &end);
        if (end == p) break;
        v[n++] = f;
        p = end;
    }
    if (n == 0) return false;
    *outV = (n == 1) ? Vec3f(v[0]) : ((n == 2) ? Vec3f(v[0], v[1], 0.0f) : Vec3f(v[0], v[1], v[2]));
    if (outA != nullptr) *outA = (n == 1) ? v[0] : ((n >= 4) ? v[3] : 1.0f);
    if (outN != nullptr) *outN = n;
    return true;
}

int ChannelIdx(char ch) {
    const size_t pos = SV("rgbaxyzw").find(char(std::tolower(static_cast<unsigned char>(ch))));
    return (pos != SV::npos) ? int(pos & 3u) : -1;
}

int OutputChanIdx(const Str& outName) {
    const Str low = ToLowerAscii(outName);
    if (low.size() == 1u) return ChannelIdx(low[0]);
    return (low.size() == 4u && low.starts_with("out")) ? ChannelIdx(low[3]) : -1;
}

bool TryGetPortVec(const MtlxPortVal& p, Vec3f* outV, int* outC = nullptr) {
    if (p.hasNumeric) {
        *outV = p.vecVal;
        if (outC != nullptr) *outC = p.numComponents;
        return true;
    }
    if (!p.connected || !p.ref.valid || !p.ref.isConstant) return false;
    *outV = p.ref.constVec;
    if (outC != nullptr)
        *outC =
            (std::fabs(outV->x - outV->y) > 1e-6f || std::fabs(outV->x - outV->z) > 1e-6f) ? 2 : 1;
    return true;
}

int32_t EnsureNodeId(const MtlxPortVal& p, const Vec3f& defV, float defA = 1.0f,
                     Vec3f* outC = nullptr, float* outA = nullptr) {
    if (p.connected && p.ref.valid) {
        if (outC != nullptr) *outC = p.ref.constVec;
        if (outA != nullptr) *outA = p.ref.constAlpha;
        return p.ref.procNodeId;
    }
    if (outC != nullptr) *outC = p.hasNumeric ? p.vecVal : defV;
    if (outA != nullptr) *outA = p.hasNumeric ? p.alphaVal : defA;
    return -1;
}

Ref MakeNodeRef(int32_t id) {
    Ref r{};
    r.procNodeId = id;
    r.valid = (id >= 0);
    return r;
}

Ref MakeConstRef(ProceduralGraphBuilder& b, const Vec3f& c, float a = 1.0f) {
    Ref r = MakeNodeRef(b.EmitConstant(c, a));
    r.constVec = c;
    r.constAlpha = a;
    r.isConstant = true;
    return r;
}

bool IsUv1Node(std::vector<GpuProceduralNode>* nodes, int32_t id) {
    const auto* n = NodeAt(nodes, id);
    return n != nullptr &&
           (n->coordSpace == U32(CS::kUv1) || (n->type == U32(NT::kCoord) && n->mode == 6u));
}

Vec3f RgbToHsvHost(const Vec3f& rgb) {
    const float mx = std::max({rgb.x, rgb.y, rgb.z}), d = mx - std::min({rgb.x, rgb.y, rgb.z});
    float h = 0.0f;
    if (d > 1e-6f) {
        h = (mx == rgb.x)
                ? ((rgb.y - rgb.z) / d + (rgb.y < rgb.z ? 6.0f : 0.0f))
                : ((mx == rgb.y) ? ((rgb.z - rgb.x) / d + 2.0f) : ((rgb.x - rgb.y) / d + 4.0f));
        h = (h / 6.0f) - std::floor(h / 6.0f);
    }
    return Vec3f(h, (mx > 1e-6f) ? (d / mx) : 0.0f, mx);
}

struct MtlxElemRef {
    Xml node;
    Str tag, filePrefix;
    Path sourceDir;
};

struct MtlxNodeDef {
    Str name, node, type;
    std::unordered_map<Str, Xml> inputs;
};

struct MtlxParsedGraph {
    Str name, nodedef, filePrefix;
    Path sourceDir;
    const MtlxParsedGraph* parent = nullptr;
    std::unordered_map<Str, MtlxElemRef> nodes, outputs, inputs;
    std::unordered_map<Str, std::unique_ptr<MtlxParsedGraph>> subGraphs;
    MtlxElemRef firstOutput{};
};

struct MtlxDocIndex {
    std::vector<std::unique_ptr<pugi::xml_document>> ownedDocs;
    std::unordered_map<Str, std::unique_ptr<MtlxParsedGraph>> graphs;
    std::unordered_map<Str, const MtlxParsedGraph*> graphsByNodedef;
    std::unordered_map<Str, MtlxElemRef> topNodes;
    std::vector<MtlxElemRef> surfaces, displacements, surfaceMaterials;
    std::unordered_map<Str, MtlxNodeDef> nodeDefsByName;
    std::unordered_map<Str, const MtlxNodeDef*> nodeDefsByNode;
    std::unordered_set<Str> visitedIncludes;
};

const MtlxElemRef* FindElemByName(const std::vector<MtlxElemRef>& list, const Str& name,
                                  bool allowCI = false) {
    if (name.empty()) return nullptr;
    for (size_t i = list.size(); i-- > 0u;)
        if (GetAttrCI(list[i].node, "name") == name) return &list[i];
    if (allowCI) {
        const Str low = ToLowerAscii(name);
        for (const auto& e : list)
            if (ToLowerAscii(GetAttrCI(e.node, "name")) == low) return &e;
    }
    return nullptr;
}

Str ConcatPrefix(const Str& a, const Str& b) {
    return b.empty() ? a : (a.empty() ? b : (a + b));
}

Str ResolvePrefixedPath(const Str& rawFile, const Str& pfx, const Path& srcDir,
                        const Path& rootDir) {
    Str trimmed = TrimAscii(rawFile);
    if (trimmed.empty() || Path(trimmed).is_absolute()) return trimmed;
    Str comb = pfx + trimmed;
    const bool slash = !pfx.empty() && SV("/\\_-").find(pfx.back()) == SV::npos;
    const Str joined = slash ? (pfx + "/" + trimmed) : Str{};
    std::error_code ec;
    for (const Path& base : {srcDir, rootDir}) {
        if (base.empty()) continue;
        for (const Str& rel : {comb, joined}) {
            if (rel.empty()) continue;
            const Path cand = base / Path(rel);
            if (!IsUdimTexturePattern(cand.string()) && !std::filesystem::exists(cand, ec))
                continue;
            if (base == srcDir && base != rootDir) {
                const Path absP = std::filesystem::absolute(cand, ec);
                return (!ec && !absP.empty()) ? absP.lexically_normal().string() : cand.string();
            }
            return rel;
        }
    }
    return comb;
}

Str CanonicalKey(const Path& p) {
    std::error_code ec;
    const Path c = std::filesystem::weakly_canonical(p, ec);
    Str s = (ec || c.empty() ? p.lexically_normal() : c).generic_string();
#ifdef _WIN32
    s = ToLowerAscii(std::move(s));
#endif
    return s;
}

bool IsSurfaceOrBsdfTag(const Str& tag, const Xml& n) {
    static constexpr SV kTags =
        "|standard_surface|open_pbr_surface|gltf_pbr|usd_preview_surface|usdpreviewsurface|"
        "surface|lama_surface|thin_surface|layer|dielectric_bsdf|conductor_bsdf|"
        "oren_nayar_diffuse_bsdf|burley_diffuse_bsdf|translucent_bsdf|sheen_bsdf|"
        "thin_film_bsdf|generalized_schlick_bsdf|subsurface_bsdf|uniform_edf|conical_edf|"
        "generalized_schlick_edf|";
    if (!tag.empty() && kTags.find("|" + tag + "|") != SV::npos) return true;
    const Str ty = ToLowerAscii(GetAttrCI(n, "type"));
    return (tag == "mix") ? (ty == "bsdf" || ty == "edf") : (ty == "surfaceshader");
}

const MtlxNodeDef* FindNodeDef(const MtlxDocIndex& doc, const MtlxElemRef& elem) {
    if (const Str nd = ToLowerAscii(GetAttrCI(elem.node, "nodedef")); !nd.empty())
        if (auto it = doc.nodeDefsByName.find(nd); it != doc.nodeDefsByName.end())
            return &it->second;
    if (const Str ty = ToLowerAscii(GetAttrCI(elem.node, "type")); !ty.empty())
        if (auto it = doc.nodeDefsByNode.find(elem.tag + "|" + ty); it != doc.nodeDefsByNode.end())
            return it->second;
    auto it = doc.nodeDefsByNode.find(elem.tag);
    return (it != doc.nodeDefsByNode.end()) ? it->second : nullptr;
}

struct MtlxNodeInfo {
    MtlxElemRef ref{};
    const MtlxDocIndex* doc = nullptr;

    Xml findOwnInput(const Str& name) const {
        if (!ref.node) return {};
        const Str low = ToLowerAscii(name);
        for (const Xml& ch : ref.node.children())
            if (ch.type() == pugi::node_element && LocalTagLower(ch) == "input" &&
                ToLowerAscii(GetAttrCI(ch, "name")) == low)
                return ch;
        return {};
    }
    Xml findNodeDefInput(const Str& name) const {
        const MtlxNodeDef* nd = (doc != nullptr && ref.node) ? FindNodeDef(*doc, ref) : nullptr;
        if (nd == nullptr) return {};
        auto it = nd->inputs.find(ToLowerAscii(name));
        return (it != nd->inputs.end()) ? it->second : Xml{};
    }
    Xml findInput(const Str& name) const {
        Xml own = findOwnInput(name);
        return own ? own : findNodeDefInput(name);
    }
    Str attrOrInput(const Str& name) const {
        if (!ref.node) return "";
        const Str low = ToLowerAscii(name);
        auto vf = [](const Xml& n) {
            Str v = GetAttrCI(n, "value");
            return v.empty() ? GetAttrCI(n, "file") : v;
        };
        if (Xml own = findOwnInput(low))
            if (Str v = vf(own); !v.empty()) return v;
        if (Str a = GetAttrCI(ref.node, low.c_str()); !a.empty()) return a;
        if (Xml ndIn = findNodeDefInput(low)) return vf(ndIn);
        return "";
    }
    bool has(const Str& name) const {
        const Str low = ToLowerAscii(name);
        return findOwnInput(low) || HasAttrCI(ref.node, low.c_str()) || findNodeDefInput(low);
    }
};

void CollectXml(const Xml& parent, const Str& pfx, const Path& srcDir, const Path& rootDir,
                MtlxDocIndex* idx, int depth);

void CollectNodeGraph(const Xml& ngNode, const Str& pfx, const Path& srcDir,
                      MtlxParsedGraph* parentGraph, MtlxDocIndex* idx) {
    auto g = std::make_unique<MtlxParsedGraph>();
    g->name = GetAttrCI(ngNode, "name");
    g->nodedef = ToLowerAscii(GetAttrCI(ngNode, "nodedef"));
    g->filePrefix = ConcatPrefix(pfx, GetAttrCI(ngNode, "fileprefix"));
    g->sourceDir = srcDir;
    g->parent = parentGraph;
    for (const Xml& gc : ngNode.children()) {
        if (gc.type() != pugi::node_element) continue;
        const Str tag = LocalTagLower(gc);
        if (tag == "nodegraph") {
            CollectNodeGraph(gc, g->filePrefix, srcDir, g.get(), idx);
            continue;
        }
        const Str nm = GetAttrCI(gc, "name");
        const MtlxElemRef er{gc, tag, ConcatPrefix(g->filePrefix, GetAttrCI(gc, "fileprefix")),
                             srcDir};
        if (tag == "output") {
            if (!nm.empty()) g->outputs[nm] = er;
            if (!g->firstOutput.node) g->firstOutput = er;
        } else if (!nm.empty())
            ((tag == "input") ? g->inputs : g->nodes)[nm] = er;
    }
    if (!g->nodedef.empty()) idx->graphsByNodedef[g->nodedef] = g.get();
    if (!g->name.empty())
        ((parentGraph != nullptr) ? parentGraph->subGraphs : idx->graphs)[g->name] = std::move(g);
}

bool LoadXmlIntoIndex(const Str& xml, const Path& srcDir, const Path& rootDir, MtlxDocIndex* idx,
                      int depth, const Str& pfx = "") {
    if (xml.empty() || idx == nullptr || depth > 64) return false;
    auto doc = std::make_unique<pugi::xml_document>();
    if (!doc->load_buffer(xml.data(), xml.size(), pugi::parse_default)) return false;
    const Xml root = *doc;
    idx->ownedDocs.push_back(std::move(doc));
    CollectXml(root, pfx, srcDir, rootDir, idx, depth);
    return true;
}

void CollectXml(const Xml& parent, const Str& pfx, const Path& srcDir, const Path& rootDir,
                MtlxDocIndex* idx, int depth) {
    for (const Xml& ch : parent.children()) {
        if (ch.type() != pugi::node_element) continue;
        const Str tag = LocalTagLower(ch);
        if (tag == "xi:include") {
            const Str href = TrimAscii(GetAttrCI(ch, "href"));
            if (href.empty() || depth >= 64) continue;
            std::error_code ec;
            const Path hp(href);
            Path res = hp.is_absolute() ? hp : (srcDir / hp);
            if (!hp.is_absolute() && !std::filesystem::exists(res, ec) && !rootDir.empty())
                res = rootDir / hp;
            Str incXml;
            if (idx->visitedIncludes.insert(CanonicalKey(res)).second &&
                ReadTextFile(res.string(), &incXml))
                LoadXmlIntoIndex(incXml, res.parent_path(), rootDir, idx, depth + 1,
                                 GetAttrCI(ch, "fileprefix"));
            continue;
        }
        const Str curPfx = ConcatPrefix(pfx, GetAttrCI(ch, "fileprefix"));
        if (tag == "materialx") {
            CollectXml(ch, curPfx, srcDir, rootDir, idx, depth);
        } else if (tag == "nodedef") {
            MtlxNodeDef nd{ToLowerAscii(GetAttrCI(ch, "name")),
                           ToLowerAscii(GetAttrCI(ch, "node")),
                           ToLowerAscii(GetAttrCI(ch, "type")),
                           {}};
            for (const Xml& inN : ch.children())
                if (inN.type() == pugi::node_element && LocalTagLower(inN) == "input")
                    if (const Str nm = ToLowerAscii(GetAttrCI(inN, "name")); !nm.empty())
                        nd.inputs[nm] = inN;
            if (!nd.name.empty()) {
                const Str k = nd.name;
                const MtlxNodeDef* st = &(idx->nodeDefsByName[k] = std::move(nd));
                if (!st->node.empty()) {
                    if (!st->type.empty()) idx->nodeDefsByNode[st->node + "|" + st->type] = st;
                    idx->nodeDefsByNode.try_emplace(st->node, st);
                }
            }
        } else if (tag == "nodegraph") {
            CollectNodeGraph(ch, pfx, srcDir, nullptr, idx);
        } else {
            const Str nm = GetAttrCI(ch, "name");
            const MtlxElemRef er{ch, tag, curPfx, srcDir};
            if (tag == "surfacematerial")
                idx->surfaceMaterials.push_back(er);
            else if (tag == "displacement" || tag == "vector_displacement" ||
                     tag == "vectordisplacement")
                idx->displacements.push_back(er);
            else {
                if (IsSurfaceOrBsdfTag(tag, ch)) idx->surfaces.push_back(er);
                if (!nm.empty()) idx->topNodes[nm] = er;
            }
        }
    }
}

uint32_t ResolveMathMode(const Str& op) {
    static constexpr struct {
        const char* name;
        uint32_t mode;
    } kTbl[] = {{"add", 0u},         {"multiply", 1u},   {"subtract", 2u},    {"divide", 3u},
                {"power", 4u},       {"min", 5u},        {"max", 6u},         {"clamp", 7u},
                {"absval", 8u},      {"abs", 8u},        {"sin", 9u},         {"cos", 10u},
                {"smoothstep", 11u}, {"remap", 12u},     {"dotproduct", 13u}, {"crossproduct", 14u},
                {"normalize", 15u},  {"magnitude", 16u}, {"luminance", 17u},  {"invert", 18u},
                {"floor", 19u},      {"modulo", 20u},    {"fract", 20u},      {"sqrt", 21u},
                {"exp", 22u}};
    for (const auto& e : kTbl)
        if (op == e.name) return e.mode;
    return 0xFFFFFFFFu;
}

struct MtlxProcCtx {
    const MtlxPortResolverFn& resolve;
    const Path& baseDir;
    SceneTextureCache& texCache;
    std::vector<HostTexture>* outTextures = nullptr;
    std::vector<GpuProceduralNode>* outNodes = nullptr;
    ProceduralGraphBuilder b;
    MtlxImageUsageHint hint = kHDat;

    MtlxPortVal P(const char* k, MtlxImageUsageHint h) const { return resolve(k, h); }
    MtlxPortVal D(const char* k) const { return resolve(k, kHDat); }
    Str S(const char* k) const { return ToLowerAscii(TrimAscii(D(k).strVal)); }
    float F(const char* k, float def) const {
        const auto p = D(k);
        return p.hasNumeric ? p.vecVal.x : def;
    }
    Vec2f V2(const char* k, const Vec2f& def, bool splat = false) const {
        Vec3f v(0.0f);
        int comp = 0;
        if (!TryGetPortVec(D(k), &v, &comp)) return def;
        return (splat && comp == 1) ? Vec2f(v.x, v.x) : Vec2f(v.x, v.y);
    }
    int32_t In(const char* k, const Vec3f& def, Vec3f* c, MtlxImageUsageHint h = kHDat,
               float* a = nullptr) const {
        return EnsureNodeId(P(k, h), def, 1.0f, c, a);
    }
    int32_t M(uint32_t mode, int32_t inA, int32_t inB = -1, const Vec3f& cA = Vec3f(0.0f),
              const Vec3f& cB = Vec3f(0.0f), float p0 = 0.0f, float p1 = 1.0f) {
        return b.EmitMath(mode, inA, inB, -1, cA, cB, p0, p1);
    }
    int UvSet(const MtlxPortVal& tc) const {
        return (tc.connected && IsUv1Node(outNodes, tc.ref.procNodeId)) ? 1 : 0;
    }
    int32_t LoadTex(const Str& file, const Str& valType, bool tri) {
        const Str uS = P("uaddressmode", hint).strVal, vS = P("vaddressmode", hint).strVal;
        const TextureWrap wU = uS.empty() ? TextureWrap::kRepeat : ParseWrapModeString(uS);
        const TextureWrap wV = vS.empty() ? wU : ParseWrapModeString(vS);
        bool srgb = tri ? (hint == kHCol)
                        : ((hint == kHCol || hint == kHPrm) &&
                           (valType.empty() || valType == "color3" || valType == "color4"));
        if (!tri) {
            const Str cs = ToLowerAscii(P("colorspace", hint).strVal);
            if (cs == "raw" || cs == "linear" || cs == "lin_rec709" || cs == "none")
                srgb = false;
            else if (cs == "srgb_texture" || cs == "srgb")
                srgb = true;
        }
        auto mip = TextureMipMode::kStandard;
        if (hint == kHNrm)
            mip = TextureMipMode::kNormalToksvig;
        else if (hint == kHOpc || hint == kHPrm)
            mip = TextureMipMode::kPremultipliedAlpha;
        if (hint == kHNrm || hint == kHOpc || hint == kHDat) srgb = false;
        return LoadSceneTextureRelativeOrRaw(texCache, file, baseDir, srgb, outTextures, wU, wV,
                                             ParseFilterModeString(P("filtertype", hint).strVal),
                                             mip);
    }
    int32_t EmitRange(const MtlxPortVal& pIn, bool withGammaClamp) {
        Vec3f cIn(0.0f), cIL(0.0f), cIH(1.0f), cOL(0.0f), cOH(1.0f);
        const int32_t nIn = EnsureNodeId(pIn, Vec3f(0.0f), 1.0f, &cIn);
        const int32_t nIL = In("inlow", Vec3f(0.0f), &cIL), nIH = In("inhigh", Vec3f(1.0f), &cIH);
        const int32_t nOL = In("outlow", Vec3f(0.0f), &cOL), nOH = In("outhigh", Vec3f(1.0f), &cOH);
        int32_t t =
            M(3u, M(2u, nIn, nIL, cIn, cIL), M(2u, nIH, nIL, cIH, cIL), Vec3f(0.0f), Vec3f(1.0f));
        if (withGammaClamp) {
            if (ParseBoolStr(D("doclamp").strVal)) t = M(7u, t);
            Vec3f cG(1.0f);
            if (const int32_t nG = In("gamma", Vec3f(1.0f), &cG); nG >= 0)
                t = M(4u, t, M(3u, -1, nG, Vec3f(1.0f), Vec3f(1.0f)), Vec3f(0.0f), Vec3f(1.0f));
            else if (LengthSquared(cG - Vec3f(1.0f)) > 1e-10f)
                t = M(4u, t, -1, Vec3f(0.0f), Vec3f(1.0f) / Max(cG, Vec3f(1e-4f)));
        }
        return M(0u, nOL, M(1u, t, M(2u, nOH, nOL, cOH, cOL), Vec3f(0.0f), Vec3f(1.0f)), cOL);
    }

    Ref Compile(const Str& op, const Str& valType, const Str& outName) {
        if (op == "texcoord")
            return MakeNodeRef(b.EmitCoord(std::lround(F("index", 0.0f)) == 1 ? 6u : 2u));
        if (op == "position") return MakeNodeRef(b.EmitCoord(S("space") == "world" ? 1u : 0u));
        if (op == "normal") return MakeNodeRef(b.EmitCoord(S("space") == "geometric" ? 4u : 3u));
        if (op == "viewdirection") return MakeNodeRef(b.EmitCoord(5u));
        if (op == "tangent" || op == "bitangent") {
            const int32_t ns = b.EmitCoord(3u);
            const int32_t c1 = M(14u, ns, -1, Vec3f(0.0f), Vec3f(0.0f, 0.0f, 1.0f));
            const int32_t c2 = M(14u, ns, -1, Vec3f(0.0f), Vec3f(0.0f, 1.0f, 0.0f));
            const int32_t w1 = M(7u, M(1u, M(16u, c1), -1, Vec3f(0.0f), Vec3f(1e4f)));
            const int32_t tg = M(15u, b.EmitMix(c2, c1, w1, Vec3f(0.0f), Vec3f(0.0f), 0.5f, 0u));
            return MakeNodeRef((op == "tangent") ? tg : M(15u, M(14u, ns, tg)));
        }
        if (op == "geompropvalue") {
            const Str gp = S("geomprop"), gk = "|" + gp + "|";
            if (gp == "p" || gp == "position")
                return MakeNodeRef(b.EmitCoord(S("space") == "world" ? 1u : 0u));
            if (SV("|uv|uv0|st|st0|texcoord|").find(gk) != SV::npos)
                return MakeNodeRef(b.EmitCoord(2u));
            if (SV("|uv1|st1|texcoord1|").find(gk) != SV::npos) return MakeNodeRef(b.EmitCoord(6u));
            if (gp == "n" || gp == "normal") return MakeNodeRef(b.EmitCoord(3u));
            if (gp == "ng" || gp == "geomnormal" || gp == "geometricnormal")
                return MakeNodeRef(b.EmitCoord(4u));
            const auto dp = D("default");
            return MakeConstRef(b, dp.hasNumeric ? dp.vecVal : Vec3f(0.0f),
                                dp.hasNumeric ? dp.alphaVal : 1.0f);
        }
        if (op == "place2d") {
            const auto tc = D("texcoord");
            const int uvSet = UvSet(tc);
            const int32_t inUv = tc.connected ? tc.ref.procNodeId : b.EmitCoord(uvSet ? 6u : 2u);
            Vec3f rotV(0.0f);
            const float rot = TryGetPortVec(D("rotate"), &rotV) ? rotV.x : 0.0f;
            return MakeNodeRef(b.EmitUvTransform(inUv, V2("scale", Vec2f(1.0f), true), Radians(rot),
                                                 V2("offset", Vec2f(0.0f)),
                                                 V2("pivot", Vec2f(0.0f)), uvSet));
        }
        if (op == "image" || op == "tiledimage") {
            const int32_t texId = LoadTex(P("file", hint).strVal, valType, false);
            Vec2f uvSc = V2("uvtiling", Vec2f(1.0f), true);
            if (op == "tiledimage") {
                const Vec2f imgSz = V2("realworldimagesize", Vec2f(1.0f)),
                            tileSz = V2("realworldtilesize", Vec2f(1.0f));
                if (imgSz.x > 1e-6f && tileSz.x > 0.0f) uvSc.x *= tileSz.x / imgSz.x;
                if (imgSz.y > 1e-6f && tileSz.y > 0.0f) uvSc.y *= tileSz.y / imgSz.y;
            }
            const Vec2f uvOff = V2("uvoffset", Vec2f(0.0f));
            const auto tc = D("texcoord");
            const bool constX = std::fabs(uvSc.x - 1.0f) > 1e-5f ||
                                std::fabs(uvSc.y - 1.0f) > 1e-5f || std::fabs(uvOff.x) > 1e-5f ||
                                std::fabs(uvOff.y) > 1e-5f;
            const int uvSet = UvSet(tc), ch = OutputChanIdx(outName);
            const int32_t inUv = tc.connected ? tc.ref.procNodeId : -1;
            const int32_t uvN =
                constX ? b.EmitUvTransform(inUv, uvSc, 0.0f, uvOff, Vec2f(0.0f), uvSet) : inUv;
            const uint32_t mode = (ch >= 0) ? U32(ch + 1) : ((valType == "float") ? 1u : 0u);
            const auto dp = P("default", hint);
            Ref out =
                MakeNodeRef(b.EmitImage(texId, uvN, mode, dp.hasNumeric ? dp.vecVal : Vec3f(1.0f),
                                        dp.hasNumeric ? dp.alphaVal : 1.0f, uvSet));
            out.plainTexId = texId;
            out.isPlainImage = (texId >= 0) && !tc.connected && !constX && (mode == 0u);
            return out;
        }
        if (op == "triplanarprojection") {
            Str f = P("file", hint).strVal;
            if (f.empty()) f = P("filex", hint).strVal;
            const auto posP = D("position");
            const float bl = F("blend", 0.2f);
            GpuProceduralNode tri{};
            tri.type = U32(NT::kTriplanar);
            tri.texId = LoadTex(f, valType, true);
            tri.inputA = posP.connected ? posP.ref.procNodeId : -1;
            if (const auto* pn = NodeAt(outNodes, tri.inputA);
                pn != nullptr && pn->type == U32(NT::kCoord) && pn->mode == 1u)
                tri.coordSpace = U32(CS::kWorld);
            tri.mode = (hint == kHNrm) ? 2u : 0u;
            tri.param0 = (bl > 1.0f) ? bl : (1.0f / std::max(0.05f, bl));
            tri.colorA = Vec3f(1.0f);
            return MakeNodeRef(b.PushNode(tri));
        }

        static constexpr struct {
            const char* n;
            uint8_t k;
            bool d2;
        } kNoises[] = {{"noise2d", 1, true},       {"noise3d", 1, false},
                       {"fractal2d", 2, true},     {"fractal3d", 2, false},
                       {"worleynoise2d", 3, true}, {"worleynoise3d", 3, false},
                       {"cellnoise2d", 4, true},   {"cellnoise3d", 4, false}};
        for (const auto& e : kNoises) {
            if (op != e.n) continue;
            const auto cp = D(e.d2 ? "texcoord" : "position");
            const bool hasC = cp.connected && cp.ref.procNodeId >= 0;
            const int uvSet = (hasC && e.d2) ? UvSet(cp) : 0;
            GpuProceduralNode n{};
            n.inputA = hasC ? cp.ref.procNodeId : (e.d2 ? b.EmitCoord(2u) : -1);
            n.coordSpace = U32(e.d2 ? (uvSet ? CS::kUv1 : CS::kUv) : CS::kObjectPref);
            if (e.k <= 2u) {
                const auto ampP = D("amplitude");
                const float amp = ampP.hasNumeric ? ampP.vecVal.x : 1.0f, piv = F("pivot", 0.0f);
                n.type = U32((e.k == 2u) ? NT::kFbm3D : NT::kPerlin3D);
                n.octaves = U32(std::clamp(int(std::lround(F("octaves", 3.0f))), 1, 8));
                n.lacunarity = std::max(1.0f, F("lacunarity", 2.0f));
                n.gain = Clamp(F("diminish", 0.5f), 0.0f, 1.0f);
                n.colorA = (std::fabs(piv) > 1e-6f) ? Vec3f(piv - 0.5f * amp) : Vec3f(0.0f);
                n.colorB = (std::fabs(piv) > 1e-6f) ? Vec3f(piv + 0.5f * amp) : Vec3f(amp);
                const int32_t id = b.PushNode(n);
                return MakeNodeRef((ampP.connected && ampP.ref.procNodeId >= 0)
                                       ? M(1u, id, ampP.ref.procNodeId)
                                       : id);
            }
            n.type = U32(NT::kVoronoi3D);
            n.param1 = Clamp(F("jitter", 1.0f), 0.0f, 1.0f);
            if (e.k == 4u) {
                n.mode = 3u;
            } else {
                const auto sp = D("style");
                const Str low = ToLowerAscii(TrimAscii(sp.strVal));
                n.mode = U32(sp.hasNumeric ? std::clamp(int(std::lround(sp.vecVal.x)), 0, 2)
                                           : (low.find("f2") != Str::npos
                                                  ? (low.find("f1") != Str::npos ? 2 : 1)
                                                  : 0));
                n.colorB = Vec3f(1.0f);
            }
            return MakeNodeRef(b.PushNode(n));
        }
        if (op == "checkerboard") {
            Vec3f c1(1.0f), c2(0.0f);
            const int32_t n1 = In("color1", Vec3f(1.0f), &c1, hint),
                          n2 = In("color2", Vec3f(0.0f), &c2, hint);
            const Vec2f sc = V2("uvtiling", Vec2f(8.0f), true), off = V2("uvoffset", Vec2f(0.0f));
            const auto tc = D("texcoord");
            const int uvSet = UvSet(tc);
            const int32_t uvB = tc.connected ? tc.ref.procNodeId : b.EmitCoord(uvSet ? 6u : 2u);
            GpuProceduralNode chk{};
            chk.type = U32(NT::kChecker3D);
            chk.mode = 1u;
            chk.coordSpace = U32(uvSet ? CS::kUv1 : CS::kUv);
            if (tc.connected || std::fabs(sc.x - sc.y) > 1e-5f || std::fabs(off.x) > 1e-5f ||
                std::fabs(off.y) > 1e-5f)
                chk.inputA = b.EmitUvTransform(uvB, sc, 0.0f, off, Vec2f(0.0f), uvSet);
            else
                chk.scale = sc.x;
            const bool dyn = (n1 >= 0 || n2 >= 0);
            chk.colorA = dyn ? Vec3f(0.0f) : c2;
            chk.colorB = dyn ? Vec3f(1.0f) : c1;
            const int32_t id = b.PushNode(chk);
            return MakeNodeRef(dyn ? b.EmitMix(n2, n1, id, c2, c1, 0.5f, 0u) : id);
        }
        if (op == "ramplr" || op == "ramptb" || op == "ramp4") {
            const auto tc = D("texcoord");
            const int32_t cn = tc.connected ? tc.ref.procNodeId : b.EmitCoord(2u);
            auto r1D = [&](const char* kA, const char* kB, int32_t tN) {
                Vec3f cA(0.0f), cB(1.0f);
                const int32_t nA = In(kA, Vec3f(0.0f), &cA, hint),
                              nB = In(kB, Vec3f(1.0f), &cB, hint);
                if (nA < 0 && nB < 0)
                    return b.EmitColorRamp(tN, {{0, cA.x, cA.y, cA.z}, {1, cB.x, cB.y, cB.z}}, 0u);
                const int32_t f = b.EmitColorRamp(tN, {{0, 0, 0, 0}, {1, 1, 1, 1}}, 0u);
                return b.EmitMix(nA, nB, f, cA, cB, 0.5f, 0u);
            };
            const int32_t uN = b.EmitExtractChannel(cn, 0), vN = b.EmitExtractChannel(cn, 1);
            if (op == "ramplr") return MakeNodeRef(r1D("valuel", "valuer", uN));
            if (op == "ramptb") return MakeNodeRef(r1D("valueb", "valuet", vN));
            return MakeNodeRef(b.EmitMix(r1D("valuebl", "valuebr", uN),
                                         r1D("valuetl", "valuetr", uN), vN, Vec3f(0.0f),
                                         Vec3f(1.0f), 0.5f, 0u));
        }
        if (op == "constant") {
            const auto pv = P("value", hint);
            return MakeConstRef(b, pv.hasNumeric ? pv.vecVal : Vec3f(0.0f),
                                pv.hasNumeric ? pv.alphaVal : 1.0f);
        }
        if (op == "ambientocclusion") {
            GpuProceduralNode ao{};
            ao.type = U32(NT::kAmbientOcclusion);
            ao.colorB = Vec3f(1.0f);
            return MakeNodeRef(b.PushNode(ao));
        }
        if (op == "mix") {
            Vec3f cBg(0.0f), cFg(1.0f), cF(0.0f);
            const int32_t nBg = In("bg", Vec3f(0.0f), &cBg, hint),
                          nFg = In("fg", Vec3f(1.0f), &cFg, hint);
            return MakeNodeRef(
                b.EmitMix(nBg, nFg, In("mix", Vec3f(0.0f), &cF), cBg, cFg, cF.x, 0u));
        }
        if (op == "hsvadjust" || op == "rgbtohsv" || op == "hsvtorgb") {
            const auto inP = P("in", (op == "hsvtorgb") ? kHDat : hint);
            GpuProceduralNode hsv{};
            hsv.type = U32(NT::kHsv);
            hsv.param0 = 1.0f;
            Vec3f cIn(0.0f);
            if (op == "hsvadjust") {
                hsv.inputA = EnsureNodeId(inP, Vec3f(0.0f), 1.0f, &cIn);
                hsv.colorA = cIn;
                const auto amt = D("amount");
                hsv.offset = amt.hasNumeric ? amt.vecVal : Vec3f(0.0f, 1.0f, 1.0f);
                return MakeNodeRef(b.PushNode(hsv));
            }
            if (TryGetPortVec(inP, &cIn)) {
                if (op == "rgbtohsv") return MakeConstRef(b, RgbToHsvHost(cIn));
                hsv.colorA = Vec3f(1.0f, 0.0f, 0.0f);
                hsv.offset = cIn;
                return MakeNodeRef(b.PushNode(hsv));
            }
            const int32_t nIn = EnsureNodeId(inP, Vec3f(0.0f));
            return MakeNodeRef((nIn >= 0) ? nIn : b.EmitConstant(Vec3f(0.0f)));
        }
        if (op == "saturate") {
            Vec3f cIn(0.0f), cAmt(1.0f);
            const int32_t nIn = In("in", Vec3f(0.0f), &cIn, hint),
                          nAmt = In("amount", Vec3f(1.0f), &cAmt);
            const int32_t lum = M(17u, nIn, -1, cIn);
            return MakeNodeRef(M(0u, lum, M(1u, M(2u, nIn, lum, cIn), nAmt, Vec3f(0.0f), cAmt)));
        }
        if (op == "contrast") {
            Vec3f cIn(0.0f), cAmt(1.0f), cPiv(0.5f);
            const int32_t nIn = In("in", Vec3f(0.0f), &cIn, hint),
                          nAmt = In("amount", Vec3f(1.0f), &cAmt),
                          nPiv = In("pivot", Vec3f(0.5f), &cPiv);
            return MakeNodeRef(M(0u, M(1u, M(2u, nIn, nPiv, cIn, cPiv), nAmt, Vec3f(0.0f), cAmt),
                                 nPiv, Vec3f(0.0f), cPiv));
        }
        if (op == "range") return MakeNodeRef(EmitRange(P("in", hint), true));
        if (op == "premult" || op == "unpremult") {
            const auto inP = P("in", hint);
            if (inP.connected && inP.ref.valid && !inP.ref.isConstant && inP.ref.procNodeId >= 0)
                return MakeNodeRef(inP.ref.procNodeId);
            Vec3f v(0.0f);
            if (!TryGetPortVec(inP, &v)) return {};
            const float a = inP.connected ? inP.ref.constAlpha : inP.alphaVal;
            return MakeConstRef(b, (op == "unpremult") ? ((a > 1e-6f) ? (v / a) : v) : (v * a), a);
        }
        if (op == "normalmap") {
            const auto inP = P("in", kHNrm);
            const Str sp = S("space");
            const Vec2f sc = V2("scale", Vec2f(1.0f), true);
            const bool isWorld = (sp == "world"), aniso = std::fabs(sc.x - sc.y) > 1e-5f;
            Ref out{};
            out.isNormalMap = true;
            out.normalIsWorldSpace = isWorld;
            out.normalScale = aniso ? 1.0f : sc.x;
            if (!inP.connected || !inP.ref.valid) return out;
            if (inP.ref.isPlainImage && inP.ref.plainTexId >= 0 && !isWorld && sp != "object" &&
                !aniso) {
                out.plainTexId = inP.ref.plainTexId;
                out.isPlainImage = out.valid = true;
                out.procNodeId = b.EmitImage(inP.ref.plainTexId, -1, 5u);
                return out;
            }
            int32_t nId = inP.ref.procNodeId;
            bool signedN = false;
            if (auto* rn = NodeAt(outNodes, nId)) {
                if (rn->type == U32(NT::kImage)) {
                    if (rn->mode == 0u) rn->mode = 5u;
                    signedN = (rn->mode == 5u);
                } else if (rn->type == U32(NT::kTriplanar) && (rn->mode == 1u || rn->mode == 2u))
                    signedN = out.normalIsWorldSpace = true;
            }
            if (!signedN && nId >= 0)
                nId = M(15u, M(2u, M(1u, nId, -1, Vec3f(0.0f), Vec3f(2.0f)), -1, Vec3f(0.0f),
                               Vec3f(1.0f)));
            if (aniso && nId >= 0)
                nId = M(15u, M(1u, nId, -1, Vec3f(0.0f), Vec3f(sc.x, sc.y, 1.0f)));
            out.procNodeId = nId;
            out.valid = (nId >= 0);
            return out;
        }
        if (op == "bump") {
            const auto hP = D("height");
            Ref out = (hP.connected && hP.ref.valid) ? hP.ref : Ref{};
            out.normalScale = F("scale", 1.0f);
            out.isBumpMap = true;
            return out;
        }
        if (op == "convert") {
            const auto inP = P("in", hint);
            if (inP.connected && inP.ref.valid) return inP.ref;
            return inP.hasNumeric ? MakeConstRef(b, inP.vecVal, inP.alphaVal) : Ref{};
        }
        if (op == "extract" || op == "separate2" || op == "separate3" || op == "separate4" ||
            op == "swizzle") {
            Vec3f cIn(0.0f);
            float aIn = 1.0f;
            const int32_t nIn = In("in", Vec3f(0.0f), &cIn, hint, &aIn);
            auto pk = [&](int ci) {
                return (ci == 0) ? cIn.x : ((ci == 1) ? cIn.y : ((ci == 2) ? cIn.z : aIn));
            };
            int idx = (op == "extract") ? int(std::lround(F("index", 0.0f)))
                                        : std::max(0, OutputChanIdx(outName));
            if (op == "swizzle") {
                const Str ch = D("channels").strVal;
                if (ch.empty()) return MakeNodeRef((nIn >= 0) ? nIn : b.EmitConstant(cIn, aIn));
                idx = std::max(0, ChannelIdx(ch[0]));
                if (ch.size() > 1u) {
                    const int c1 = std::max(0, ChannelIdx(ch[1]));
                    const int c2 = (ch.size() >= 3u) ? std::max(0, ChannelIdx(ch[2])) : idx;
                    if (nIn < 0) return MakeNodeRef(b.EmitConstant(Vec3f(pk(idx), pk(c1), pk(c2))));
                    return MakeNodeRef(b.EmitCombine3(b.EmitExtractChannel(nIn, idx),
                                                      b.EmitExtractChannel(nIn, c1),
                                                      b.EmitExtractChannel(nIn, c2), Vec3f(0.0f)));
                }
            }
            return MakeNodeRef((nIn >= 0) ? b.EmitExtractChannel(nIn, idx)
                                          : b.EmitConstant(Vec3f(pk(idx)), pk(idx)));
        }
        if (op == "combine2" || op == "combine3" || op == "combine4") {
            Vec3f c1(0.0f), c2(0.0f), c3(0.0f), c4(1.0f);
            const int32_t n1 = In("in1", Vec3f(0.0f), &c1), n2 = In("in2", Vec3f(0.0f), &c2);
            const int32_t n3 = (op == "combine2") ? -1 : In("in3", Vec3f(0.0f), &c3);
            const int32_t n4 = (op == "combine4") ? In("in4", Vec3f(1.0f), &c4) : -1;
            int32_t comb =
                b.EmitCombine3(n1, n2, n3, Vec3f(c1.x, c2.x, (op == "combine2") ? 0.0f : c3.x));
            if (op == "combine4" && n4 < 0 && std::fabs(c4.x - 1.0f) > 1e-6f)
                comb = M(1u, comb, -1, Vec3f(0.0f), Vec3f(1.0f), 0.0f, c4.x);
            return MakeNodeRef(comb);
        }
        auto fwd = [&](const MtlxPortVal& p) {
            if (p.connected && p.ref.valid) return p.ref;
            return MakeConstRef(b, p.hasNumeric ? p.vecVal : Vec3f(0.0f),
                                p.hasNumeric ? p.alphaVal : 1.0f);
        };
        if (op == "switch") {
            const auto w = D("which");
            const int idx =
                (!w.connected && w.hasNumeric) ? std::max(0, int(std::lround(w.vecVal.x))) : 0;
            MtlxPortVal sel = resolve("in" + std::to_string(idx + 1), hint);
            if (!sel.connected && !sel.hasNumeric && idx != 0) sel = P("in1", hint);
            return fwd(sel);
        }
        if (op == "ifequal" || op == "ifgreater" || op == "ifgreatereq") {
            const float v1 = F("value1", 0.0f), v2 = F("value2", 0.0f);
            const bool first = (op == "ifequal") ? (std::fabs(v1 - v2) <= 1e-6f)
                                                 : ((op == "ifgreater") ? (v1 > v2) : (v1 >= v2));
            return fwd(P(first ? "in1" : "in2", hint));
        }

        MtlxPortVal pA = P("in1", hint);
        if (!pA.connected && !pA.hasNumeric) pA = P("in", hint);
        const auto pB = P("in2", hint);
        if (op == "round") {
            Vec3f cA(0.0f);
            return MakeNodeRef(
                M(19u, M(0u, EnsureNodeId(pA, Vec3f(0.0f), 1.0f, &cA), -1, cA, Vec3f(0.5f))));
        }
        if (op == "atan2") {
            Vec3f cY(0.0f), cX(1.0f);
            EnsureNodeId(pA, Vec3f(0.0f), 1.0f, &cY);
            EnsureNodeId(pB, Vec3f(1.0f), 1.0f, &cX);
            return MakeConstRef(
                b, Vec3f(std::atan2(cY.x, cX.x), std::atan2(cY.y, cX.y), std::atan2(cY.z, cX.z)));
        }
        const uint32_t mm = ResolveMathMode(op);
        if (mm == 0xFFFFFFFFu) return {};
        if (op == "clamp" || op == "smoothstep") {
            Vec3f cA(0.0f), cLo(0.0f), cHi(1.0f);
            const int32_t nA = EnsureNodeId(pA, Vec3f(0.0f), 1.0f, &cA);
            return MakeNodeRef(b.EmitMath(mm, nA, In("low", Vec3f(0.0f), &cLo),
                                          In("high", Vec3f(1.0f), &cHi), cA, cLo, cLo.x, cHi.x));
        }
        if (op == "remap") return MakeNodeRef(EmitRange(pA, false));
        if (op == "invert") {
            Vec3f cA(0.0f), cAmt(1.0f);
            const int32_t nA = EnsureNodeId(pA, Vec3f(0.0f), 1.0f, &cA),
                          nAmt = In("amount", Vec3f(1.0f), &cAmt);
            if (nAmt < 0 && LengthSquared(cAmt - Vec3f(1.0f)) < 1e-10f)
                return MakeNodeRef(M(18u, nA, -1, cA, Vec3f(1.0f)));
            return MakeNodeRef(M(2u, nAmt, nA, cAmt, cA));
        }
        if (op == "modulo") {
            Vec3f cA(0.0f), cB(1.0f);
            const int32_t nA = EnsureNodeId(pA, Vec3f(0.0f), 1.0f, &cA),
                          nB = EnsureNodeId(pB, Vec3f(1.0f), 1.0f, &cB);
            if (nB < 0 && LengthSquared(cB - Vec3f(1.0f)) < 1e-10f)
                return MakeNodeRef(M(20u, nA, -1, cA, Vec3f(1.0f)));
            return MakeNodeRef(M(1u, M(20u, M(3u, nA, nB, cA, cB), -1, Vec3f(0.0f), Vec3f(1.0f)),
                                 nB, Vec3f(0.0f), cB));
        }
        Vec3f cA(0.0f), cB(0.0f);
        float aA = 1.0f, aB = 1.0f;
        const int32_t nA = EnsureNodeId(pA, Vec3f(0.0f), 1.0f, &cA, &aA);
        const int32_t nB = EnsureNodeId(pB, Vec3f((mm == 1u || mm == 3u || mm == 4u) ? 1.0f : 0.0f),
                                        1.0f, &cB, &aB);
        return MakeNodeRef(M(mm, nA, nB, cA, cB, aA, aB));
    }
};

class MtlxCompiler {
public:
    using IfaceMap = std::unordered_map<Str, MtlxPortVal>;

    MtlxCompiler(const MtlxDocIndex& doc, const Path& baseDir, SceneTextureCache& texCache,
                 MaterialXResult* res)
        : doc_(doc), baseDir_(baseDir), texCache_(texCache), res_(res) {}

    const MtlxParsedGraph* ResolveGraph(const MtlxParsedGraph* curGraph, const Str& name) const {
        if (name.empty()) return nullptr;
        auto walk = [](const MtlxParsedGraph* cur, const Str& rel) {
            for (size_t pos = 0u; pos < rel.size() && cur != nullptr;) {
                const size_t sl = rel.find('/', pos);
                auto sit = cur->subGraphs.find(sl == Str::npos ? rel.substr(pos)
                                                               : rel.substr(pos, sl - pos));
                if (sit == cur->subGraphs.end())
                    return static_cast<const MtlxParsedGraph*>(nullptr);
                cur = sit->second.get();
                if (sl == Str::npos) break;
                pos = sl + 1u;
            }
            return cur;
        };
        for (const auto* g = curGraph; g != nullptr; g = g->parent)
            if (const auto* f = walk(g, name)) return f;
        const size_t sl = name.find('/');
        auto git = doc_.graphs.find(sl == Str::npos ? name : name.substr(0u, sl));
        if (git == doc_.graphs.end()) return nullptr;
        return (sl == Str::npos) ? git->second.get()
                                 : walk(git->second.get(), name.substr(sl + 1u));
    }

    MtlxPortVal ResolveInputPort(const Xml& inElem, const MtlxElemRef& ownerRef,
                                 const MtlxParsedGraph* curGraph, const IfaceMap* overrides,
                                 MtlxImageUsageHint hint, bool isFile) {
        MtlxPortVal pv{};
        if (!inElem) return pv;
        if (const Str iface = GetAttrCI(inElem, "interfacename"); !iface.empty()) {
            if (overrides != nullptr)
                if (auto it = overrides->find(ToLowerAscii(iface)); it != overrides->end())
                    return it->second;
            if (curGraph != nullptr)
                if (auto it = curGraph->inputs.find(iface); it != curGraph->inputs.end())
                    return ResolveInputPort(it->second.node, it->second, curGraph->parent, nullptr,
                                            hint, isFile);
        }
        const Str pfx = ConcatPrefix(ownerRef.filePrefix, GetAttrCI(inElem, "fileprefix"));
        Str raw = GetAttrCI(inElem, "value");
        if (raw.empty()) raw = GetAttrCI(inElem, "file");
        pv.strVal = (isFile && !raw.empty())
                        ? ResolvePrefixedPath(raw, pfx, ownerRef.sourceDir, baseDir_)
                        : raw;
        pv.hasNumeric = ParseVec(pv.strVal, &pv.vecVal, &pv.alphaVal, &pv.numComponents);
        const Str ng = GetAttrCI(inElem, "nodegraph"), nn = GetAttrCI(inElem, "nodename"),
                  out = GetAttrCI(inElem, "output");
        if (!ng.empty()) {
            if (const auto* g = ResolveGraph(curGraph, ng)) {
                pv.ref = CompileGraphOut(*g, out, nullptr, hint);
                pv.connected = pv.ref.valid;
            }
        } else if (!nn.empty()) {
            pv.ref = CompileNode(curGraph, nn, out, overrides, hint);
            pv.connected = pv.ref.valid;
        }
        return pv;
    }

    Ref CompileInputPort(const Xml& inElem, const MtlxElemRef& ownerRef,
                         const MtlxParsedGraph* curGraph, const IfaceMap* overrides,
                         MtlxImageUsageHint hint) {
        if (!inElem) return {};
        const auto pv = ResolveInputPort(inElem, ownerRef, curGraph, overrides, hint, false);
        if (pv.connected) return pv.ref;
        if (!GetAttrCI(inElem, "interfacename").empty() && pv.hasNumeric) {
            auto b = B();
            return MakeConstRef(b, pv.vecVal, pv.alphaVal);
        }
        return {};
    }

    Ref CompileGraphOut(const MtlxParsedGraph& g, const Str& outName, const IfaceMap* overrides,
                        MtlxImageUsageHint hint) {
        auto oit = outName.empty() ? g.outputs.end() : g.outputs.find(outName);
        const MtlxElemRef& oRef = (oit != g.outputs.end()) ? oit->second : g.firstOutput;
        const void* key = oRef.node ? oRef.node.internal_object() : nullptr;
        if (key == nullptr || depth_ >= 64u || !visitingOut_.insert(key).second) return {};
        ++depth_;
        Ref res{};
        Vec3f cv(0.0f);
        float ca = 1.0f;
        if (const Str tn = GetAttrCI(oRef.node, "nodename"); !tn.empty())
            res = CompileNode(&g, tn, GetAttrCI(oRef.node, "output"), overrides, hint);
        else if (!GetAttrCI(oRef.node, "nodegraph").empty() ||
                 !GetAttrCI(oRef.node, "interfacename").empty())
            res = CompileInputPort(oRef.node, oRef, &g, overrides, hint);
        else if (ParseVec(GetAttrCI(oRef.node, "value"), &cv, &ca)) {
            auto b = B();
            res = MakeConstRef(b, cv, ca);
        }
        --depth_;
        visitingOut_.erase(key);
        return res;
    }

    Ref CompileNode(const MtlxParsedGraph* g, const Str& nodeName, const Str& outName,
                    const IfaceMap* overrides, MtlxImageUsageHint hint) {
        if (nodeName.empty()) return {};
        const MtlxParsedGraph* owner = nullptr;
        const MtlxElemRef* elemRef = nullptr;
        for (const auto* cg = g; cg != nullptr; cg = cg->parent) {
            if (auto nit = cg->nodes.find(nodeName); nit != cg->nodes.end()) {
                owner = cg;
                elemRef = &nit->second;
                break;
            }
        }
        if (elemRef == nullptr)
            if (auto tit = doc_.topNodes.find(nodeName); tit != doc_.topNodes.end())
                elemRef = &tit->second;
        if (elemRef == nullptr || !elemRef->node) return {};

        const Str key = ((owner != nullptr) ? owner->name : Str{}) + "|" + nodeName + "|" +
                        outName + "|" + std::to_string(int(hint));
        if (overrides == nullptr)
            if (auto mit = memo_.find(key); mit != memo_.end()) return mit->second;
        if (!visiting_.insert(key).second) return {};

        const MtlxNodeInfo ni{*elemRef, &doc_};
        auto resolvePort = [&](const Str& portName, MtlxImageUsageHint subHint) {
            const Str low = ToLowerAscii(portName);
            const bool isFile =
                (low == "file" || low == "filex" || low == "filey" || low == "filez");
            MtlxPortVal pv{};
            if (Xml ownIn = ni.findOwnInput(low))
                pv = ResolveInputPort(ownIn, *elemRef, owner, overrides, subHint, isFile);
            if (low == "colorspace" && pv.strVal.empty())
                if (Xml fIn = ni.findOwnInput("file")) pv.strVal = GetAttrCI(fIn, "colorspace");
            if (pv.strVal.empty() && !pv.connected) {
                if (const Str a = GetAttrCI(elemRef->node, low.c_str()); !a.empty()) {
                    pv.strVal = isFile ? ResolvePrefixedPath(a, elemRef->filePrefix,
                                                             elemRef->sourceDir, baseDir_)
                                       : a;
                    pv.hasNumeric =
                        ParseVec(pv.strVal, &pv.vecVal, &pv.alphaVal, &pv.numComponents);
                } else if (Xml ndIn = ni.findNodeDefInput(low)) {
                    MtlxElemRef ndRef{ndIn, "input", elemRef->filePrefix, elemRef->sourceDir};
                    pv = ResolveInputPort(ndIn, ndRef, nullptr, nullptr, subHint, isFile);
                }
            }
            return pv;
        };

        Ref compiled = CompileMtlxProceduralNode(
            elemRef->tag, ToLowerAscii(GetAttrCI(elemRef->node, "type")), outName, resolvePort,
            elemRef->sourceDir.empty() ? baseDir_ : elemRef->sourceDir, texCache_, &res_->textures,
            &res_->proceduralNodes, &res_->proceduralRampStops, hint);

        if (!compiled.valid) {
            if (const MtlxNodeDef* nd = FindNodeDef(doc_, *elemRef)) {
                if (auto git = doc_.graphsByNodedef.find(nd->name);
                    git != doc_.graphsByNodedef.end() && git->second != nullptr) {
                    IfaceMap sub;
                    for (const auto& kv : nd->inputs)
                        sub[kv.first] = resolvePort(kv.first, hint);
                    for (const Xml& ch : elemRef->node.children())
                        if (ch.type() == pugi::node_element && LocalTagLower(ch) == "input")
                            if (const Str nm = ToLowerAscii(GetAttrCI(ch, "name")); !nm.empty())
                                sub[nm] = resolvePort(nm, hint);
                    compiled = CompileGraphOut(*git->second, outName, &sub, hint);
                }
            }
        }
        visiting_.erase(key);
        if (overrides == nullptr) memo_[key] = compiled;
        return compiled;
    }

private:
    ProceduralGraphBuilder B() { return {&res_->proceduralNodes, &res_->proceduralRampStops}; }
    const MtlxDocIndex& doc_;
    Path baseDir_;
    SceneTextureCache& texCache_;
    MaterialXResult* res_ = nullptr;
    std::unordered_map<Str, Ref> memo_;
    std::unordered_set<Str> visiting_;
    std::unordered_set<const void*> visitingOut_;
    uint32_t depth_ = 0u;
};

void ArtisticMetalToConductor(const Vec3f& refl, const Vec3f& edge, Vec3f* outEta, Vec3f* outK) {
    const Vec3f r = ClampVec(refl, 0.0f, 0.9999f), g = ClampVec(edge, 0.0f, 1.0f);
    auto solve = [](float rc, float gc, float* nOut, float* kOut) {
        const float sr = std::sqrt(rc);
        const float n =
            Lerp(gc, (1.0f + sr) / std::max(1e-4f, 1.0f - sr), (1.0f - rc) / (1.0f + rc));
        *nOut = n;
        *kOut = std::sqrt(std::max(0.0f, ((n + 1.0f) * (n + 1.0f) * rc - (n - 1.0f) * (n - 1.0f)) /
                                             std::max(1e-4f, 1.0f - rc)));
    };
    solve(r.x, g.x, &outEta->x, &outK->x);
    solve(r.y, g.y, &outEta->y, &outK->y);
    solve(r.z, g.z, &outEta->z, &outK->z);
}

struct CompiledSurfaceMat {
    GpuMaterial mat{};
    GpuMaterialExt ext{};
    HostProceduralMaterialBinding bind{};
    bool hasProcGraph = false;
};

class MtlxSurfaceCompiler {
public:
    MtlxSurfaceCompiler(const MtlxDocIndex& doc, MtlxCompiler& procCompiler,
                        MaterialXResult* outResult)
        : doc_(doc), proc_(procCompiler), res_(outResult) {}

    bool CompileRoot(const MtlxElemRef& surfRef, int32_t procDispNode) {
        CompiledSurfaceMat root{};
        InitDefaultMaterialExt(&root.ext);
        root.bind.albedoReplace = true;
        if (surfRef.node) {
            if (!CompileElement(surfRef, 0u, &root)) return false;
        } else {
            root.mat = MakePrincipledMaterial(Vec3f(0.8f), 0.0f, 0.25f, 1.5f);
        }
        BindCh(&root, ProceduralChannel::kDisplacement, procDispNode);
        Finalize(0u, &root);
        res_->material = root.mat;
        res_->materialExt = root.ext;
        return true;
    }

private:
    const MtlxDocIndex& doc_;
    MtlxCompiler& proc_;
    MaterialXResult* res_ = nullptr;
    std::unordered_set<const void*> visitingBsdfs_;

    struct VisitGuard {
        std::unordered_set<const void*>& set;
        const void* key;
        bool ok = false;
        VisitGuard(std::unordered_set<const void*>& s, const pugi::xml_node& n)
            : set(s), key(n ? n.internal_object() : nullptr),
              ok(key != nullptr && s.insert(key).second) {}
        ~VisitGuard() {
            if (ok) set.erase(key);
        }
    };

    struct Reader {
        MtlxNodeInfo ni;
        MtlxSurfaceCompiler& sc;

        bool has(Names ns) const {
            return std::any_of(ns.begin(), ns.end(), [&](const char* k) { return ni.has(k); });
        }
        bool lit(Names ns) const {
            return std::any_of(ns.begin(), ns.end(), [&](const char* k) {
                const pugi::xml_node in = ni.findOwnInput(k);
                return (in && HasAttrCI(in, "value")) || HasAttrCI(ni.ref.node, k);
            });
        }
        std::string str(Names ns) const {
            for (const char* k : ns)
                if (ni.has(k)) return ni.attrOrInput(k);
            return "";
        }
        MtlxCompiledRef port(const char* k, MtlxImageUsageHint h) const {
            if (pugi::xml_node in = ni.findOwnInput(k))
                if (!GetAttrCI(in, "nodename").empty() || !GetAttrCI(in, "nodegraph").empty())
                    return sc.proc_.CompileInputPort(in, ni.ref, nullptr, nullptr, h);
            return {};
        }
        MtlxCompiledRef fport(Names ns, MtlxImageUsageHint h) const {
            for (const char* k : ns)
                if (MtlxCompiledRef r = port(k, h); r.valid) return r;
            return {};
        }
        float f(Names ns, float def, float lo = -1e30f, float hi = 1e30f,
                MtlxCompiledRef* out = nullptr, MtlxImageUsageHint h = kHDat) const {
            float v = ParseFloatStr(str(ns), def);
            if (out != nullptr) {
                *out = fport(ns, h);
                if (out->valid && out->isConstant) v = out->constVec.x;
            }
            return Clamp(v, lo, hi);
        }
        Vec3f c(Names ns, const Vec3f& def, MtlxCompiledRef* out = nullptr,
                MtlxImageUsageHint h = kHCol) const {
            Vec3f v = def;
            ParseVec(str(ns), &v);
            if (out != nullptr) {
                *out = fport(ns, h);
                if (out->valid && out->isConstant) v = out->constVec;
            }
            return v;
        }
        std::pair<float, float> roughUV(const char* k, float def) const {
            Vec3f v(def);
            int cnt = 0;
            if (!ParseVec(ni.attrOrInput(k), &v, nullptr, &cnt)) return {def, def};
            const float u = Clamp(v.x, 0.0f, 1.0f);
            return {u, (cnt >= 2) ? Clamp(v.y, 0.0f, 1.0f) : u};
        }
    };

    Reader R(const MtlxElemRef& ref) { return Reader{MtlxNodeInfo{ref, &doc_}, *this}; }

    int32_t EmitMul(int32_t inA, int32_t inB, const Vec3f& cB) {
        ProceduralGraphBuilder b(&res_->proceduralNodes, &res_->proceduralRampStops);
        return b.EmitMath(1u, inA, inB, -1, Vec3f(0.0f), cB, 0.0f, 1.0f);
    }
    void Finalize(uint32_t matIdx, CompiledSurfaceMat* sm) {
        if (sm->hasProcGraph) {
            sm->mat.flags |= kMatFlagProcedural;
            sm->bind.matId = matIdx;
            res_->proceduralBindings.push_back(sm->bind);
        }
        if (MaterialExtHasNonDefault(sm->ext)) sm->mat.flags |= kMatFlagHasExt;
    }
    uint32_t AppendExtra(CompiledSurfaceMat* child) {
        const uint32_t idx = static_cast<uint32_t>(res_->extraMaterials.size());
        Finalize(1u + idx, child);
        res_->extraMaterials.push_back(child->mat);
        res_->extraMaterialExts.push_back(child->ext);
        return idx;
    }
    static void BindCh(CompiledSurfaceMat* sm, ProceduralChannel ch, int32_t id) {
        if (id >= 0) {
            sm->bind.channelNode[static_cast<size_t>(ch)] = id;
            sm->hasProcGraph = true;
        }
    }
    static void BindProc(const MtlxCompiledRef& r, ProceduralChannel ch, CompiledSurfaceMat* sm) {
        if (r.valid && !r.isConstant) BindCh(sm, ch, r.procNodeId);
    }
    static void BindTex(const MtlxCompiledRef& r, int32_t* f, uint32_t* fl = nullptr,
                        uint32_t b = 0u) {
        if (r.valid && !r.isConstant && r.plainTexId >= 0) {
            *f = r.plainTexId;
            if (fl != nullptr) *fl |= b;
        }
    }
    static void BindTexOrProc(const MtlxCompiledRef& r, int32_t* f, ProceduralChannel ch,
                              CompiledSurfaceMat* sm, uint32_t fl = 0u) {
        if (!r.valid || r.isConstant) return;
        if (r.isPlainImage && r.plainTexId >= 0) {
            *f = r.plainTexId;
            sm->mat.flags |= fl;
        } else {
            BindCh(sm, ch, r.procNodeId);
        }
    }
    static void BindOpacity(const MtlxCompiledRef& rOp, float op, bool hasOp, bool skipProc,
                            bool allowMask, CompiledSurfaceMat* sm) {
        if (rOp.valid && !rOp.isConstant) {
            sm->mat.flags |= kMatFlagAlphaMask;
            if (!skipProc) BindCh(sm, ProceduralChannel::kOpacity, rOp.procNodeId);
        } else if (rOp.valid || hasOp) {
            sm->mat.opacity = op;
            if (op < 0.999f && allowMask) sm->mat.flags |= kMatFlagAlphaMask;
        }
    }
    static Vec3f BeerLambert(const Vec3f& col, float dist = 1.0f) {
        const Vec3f tc = ClampVec(col, 1e-4f, 1.0f);
        return Vec3f(-std::log(tc.x) / dist, -std::log(tc.y) / dist, -std::log(tc.z) / dist);
    }
    static std::pair<float, float> ApplyAniso(float rough, float aniso) {
        const float a = Clamp(aniso, -0.99f, 0.99f);
        if (std::fabs(a) <= 1e-5f) return {rough, rough};
        const float s = std::sqrt(std::sqrt(std::max(1e-4f, 1.0f - 0.9f * std::fabs(a))));
        return (a >= 0.0f) ? std::pair{Clamp(rough / s, 0.0f, 1.0f), Clamp(rough * s, 0.0f, 1.0f)}
                           : std::pair{Clamp(rough * s, 0.0f, 1.0f), Clamp(rough / s, 0.0f, 1.0f)};
    }
    static void ApplyThinFilm(float thickNm, float weight, float ior, CompiledSurfaceMat* sm) {
        if (thickNm > 1.0f && weight > 1e-4f) {
            sm->mat.iridescenceThicknessNm = thickNm;
            sm->mat.iridescence = Clamp(weight, 0.0f, 1.0f);
            sm->mat.iridescenceIor = std::max(1.05f, ior);
        }
    }
    static bool SameImgSrc(const pugi::xml_node& a, const pugi::xml_node& b) {
        if (!a || !b) return false;
        const std::string aG = GetAttrCI(a, "nodegraph"), bG = GetAttrCI(b, "nodegraph");
        const std::string aN = GetAttrCI(a, "nodename"), bN = GetAttrCI(b, "nodename");
        if (!aN.empty() && aN == bN && aG == bG) return true;
        const std::string aO = GetAttrCI(a, "output"), bO = GetAttrCI(b, "output");
        return !aG.empty() && aG == bG && (aO == bO || (ToLowerAscii(bO) == "outa" && aO.empty()));
    }

    struct TexBind {
        const char* p;
        MtlxImageUsageHint h;
        int32_t* f;
        uint32_t fl;
    };

    const MtlxElemRef* ResolveChild(const MtlxNodeInfo& ni, Names ports) const {
        pugi::xml_node inEl;
        for (const char* p : ports) {
            inEl = ni.findInput(p);
            if (inEl) break;
        }
        if (!inEl) return nullptr;
        std::string nm = GetAttrCI(inEl, "nodename");
        if (nm.empty()) {
            if (const MtlxParsedGraph* g =
                    proc_.ResolveGraph(nullptr, GetAttrCI(inEl, "nodegraph"))) {
                const std::string on = GetAttrCI(inEl, "output");
                auto oit = on.empty() ? g->outputs.end() : g->outputs.find(on);
                const MtlxElemRef& oe = (oit != g->outputs.end()) ? oit->second : g->firstOutput;
                if (oe.node) nm = GetAttrCI(oe.node, "nodename");
            }
        }
        if (nm.empty()) return nullptr;
        if (const MtlxElemRef* s = FindElemByName(doc_.surfaces, nm)) return s;
        auto tit = doc_.topNodes.find(nm);
        return (tit != doc_.topNodes.end()) ? &tit->second : nullptr;
    }

    static float F0ToIor(const Vec3f& f0) {
        const float s = std::sqrt(Clamp(Luminance(f0), 0.001f, 0.98f));
        return (1.0f + s) / std::max(1e-3f, 1.0f - s);
    }

    void BindNormal(const MtlxCompiledRef& rN, CompiledSurfaceMat* sm) {
        if (!rN.valid) return;
        if (rN.isBumpMap) {
            sm->bind.bumpStrength = rN.normalScale;
            if (rN.isPlainImage && rN.plainTexId >= 0) {
                sm->mat.bumpTexId = rN.plainTexId;
                sm->mat.normalScale = rN.normalScale;
            } else {
                BindCh(sm, Ch::kBump, rN.procNodeId);
            }
        } else if (rN.isPlainImage && rN.plainTexId >= 0 && !rN.normalIsWorldSpace) {
            sm->mat.normalTexId = rN.plainTexId;
            sm->mat.normalScale = rN.normalScale;
            if (IsTwoChannelNormalTexture(res_->textures, rN.plainTexId))
                sm->mat.flags |= kMatFlagNormalTwoChannel;
        } else if (rN.procNodeId >= 0) {
            BindCh(sm, Ch::kNormal, rN.procNodeId);
            sm->mat.normalScale = rN.normalScale;
            const auto* pn = NodeAt(&res_->proceduralNodes, rN.procNodeId);
            if (rN.normalIsWorldSpace || (pn != nullptr && pn->type == U32(NT::kTriplanar) &&
                                          (pn->mode == 1u || pn->mode == 2u)))
                sm->bind.normalIsWorldSpace = true;
        }
    }

    void BindWeightedColor(const MtlxCompiledRef& rCol, const Vec3f& rawCol,
                           const MtlxCompiledRef& rW, float weight, int32_t* texF, Vec3f* colF,
                           Ch ch, uint32_t flag, CompiledSurfaceMat* sm) {
        if (rCol.valid && rCol.isConstant && !rW.valid) {
            *colF = rCol.constVec * weight;
            return;
        }
        const bool dynW = rW.valid && !rW.isConstant && rW.procNodeId >= 0;
        if (rCol.valid && !rCol.isConstant) {
            if (rCol.isPlainImage && rCol.plainTexId >= 0 && !dynW) {
                *texF = rCol.plainTexId;
                sm->mat.flags |= flag;
                *colF = Vec3f(weight);
            } else if (rCol.procNodeId >= 0) {
                int32_t n = rCol.procNodeId;
                if (dynW)
                    n = EmitMul(n, rW.procNodeId, Vec3f(1.0f));
                else if (std::fabs(weight - 1.0f) > 1e-4f)
                    n = EmitMul(n, -1, Vec3f(weight));
                BindCh(sm, ch, n);
            }
        } else if (dynW) {
            BindCh(sm, ch, EmitMul(rW.procNodeId, -1, rawCol));
        }
    }

    void BindEmission(const MtlxCompiledRef& rCol, const Vec3f& colVal,
                      const MtlxCompiledRef& rScale, float scaleVal, CompiledSurfaceMat* sm) {
        if (scaleVal <= 0.0f) return;
        const bool dynS = rScale.valid && !rScale.isConstant && rScale.procNodeId >= 0;
        if (rCol.valid && !rCol.isConstant) {
            if (rCol.isPlainImage && rCol.plainTexId >= 0 && !dynS) {
                sm->mat.emissiveTexId = rCol.plainTexId;
                sm->mat.flags |= kMatFlagHasExt;
            } else if (rCol.procNodeId >= 0) {
                BindCh(sm, Ch::kEmission,
                       dynS ? EmitMul(rCol.procNodeId, rScale.procNodeId, Vec3f(1.0f))
                            : rCol.procNodeId);
            } else {
                return;
            }
            sm->ext.emissionColor = Vec3f(1.0f);
            sm->ext.emissionScale = scaleVal;
        } else if (Luminance(colVal) > 0.0f) {
            if (dynS) {
                BindCh(sm, Ch::kEmission, EmitMul(rScale.procNodeId, -1, colVal));
                sm->ext.emissionColor = Vec3f(1.0f);
                sm->ext.emissionScale = 1.0f;
            } else {
                sm->ext.emissionColor = colVal;
                sm->ext.emissionScale = scaleVal;
            }
        }
    }

    void WrapAsLayered(CompiledSurfaceMat* baseSm, float coatIor, float rU, float rV, float thick,
                       const Vec3f& sigma, const Vec3f& coatCol, bool keepTF,
                       CompiledSurfaceMat* outSm) {
        GpuMaterial m =
            MakeLayeredMaterial(AppendExtra(baseSm), coatIor, 0.5f * (rU + rV), thick, sigma);
        const GpuMaterial& bm = baseSm->mat;
        m.roughness = rU;
        m.roughnessV = rV;
        m.albedo = bm.albedo;
        m.albedoTexId = bm.albedoTexId;
        m.normalTexId = bm.normalTexId;
        m.bumpTexId = bm.bumpTexId;
        m.normalScale = bm.normalScale;
        m.opacity = bm.opacity;
        m.flags |= (bm.flags & (kMatFlagAlphaMask | kMatFlagNormalTwoChannel | kMatFlagThinWalled |
                                (keepTF ? kMatFlagHasExt : 0u)));
        if (keepTF) {
            m.iridescence = bm.iridescence;
            m.iridescenceIor = bm.iridescenceIor;
            m.iridescenceThicknessNm = bm.iridescenceThicknessNm;
        }
        outSm->mat = m;
        outSm->ext.coatColor = coatCol;
        outSm->ext.coatIor = coatIor;
    }

    void ApplyEdfNode(const MtlxElemRef& edfRef, CompiledSurfaceMat* sm) {
        VisitGuard guard(visitingBsdfs_, edfRef.node);
        if (!guard.ok) return;
        const Reader r = R(edfRef);
        if (edfRef.tag == "mix") {
            CompiledSurfaceMat bg{}, fg{};
            InitDefaultMaterialExt(&bg.ext);
            InitDefaultMaterialExt(&fg.ext);
            if (const MtlxElemRef* b = ResolveChild(r.ni, {"bg"})) ApplyEdfNode(*b, &bg);
            if (const MtlxElemRef* f = ResolveChild(r.ni, {"fg"})) ApplyEdfNode(*f, &fg);
            sm->ext.emissionColor =
                Lerp(r.f({"mix"}, 0.0f, 0.0f, 1.0f), bg.ext.emissionColor * bg.ext.emissionScale,
                     fg.ext.emissionColor * fg.ext.emissionScale);
            sm->ext.emissionScale = 1.0f;
        } else {
            MtlxCompiledRef rCol{}, rInt{};
            const Vec3f ec = r.c({"color"}, Vec3f(1.0f), &rCol);
            BindEmission(rCol, ec, {}, r.f({"intensity"}, 1.0f, 0.0f, 1e30f, &rInt), sm);
        }
    }

    bool CompileElement(const MtlxElemRef& ref, uint32_t matIdx, CompiledSurfaceMat* outSm) {
        if (outSm == nullptr) return false;
        VisitGuard guard(visitingBsdfs_, ref.node);
        if (!guard.ok) return false;
        const std::string& t = ref.tag;
        if (t == "open_pbr_surface" || t == "standard_surface") return CompileOpenPbr(ref, outSm);
        if (t == "gltf_pbr") return CompileGltfPbr(ref, outSm);
        if (t == "usd_preview_surface" || t == "usdpreviewsurface")
            return CompileUsdPrev(ref, outSm);
        if (t == "layer") return CompileLayerBsdf(ref, outSm);
        if (t == "mix") return CompileMixBsdf(ref, outSm);

        const Reader r = R(ref);
        if (t == "surface" || t == "lama_surface" || t == "thin_surface") {
            const MtlxElemRef *bsdf = ResolveChild(r.ni, {"bsdf"}),
                              *edf = ResolveChild(r.ni, {"edf"});
            if (bsdf != nullptr) {
                if (!CompileElement(*bsdf, matIdx, outSm)) return false;
            } else {
                outSm->mat = MakeMatteMaterial(edf != nullptr ? Vec3f(0.0f) : Vec3f(0.8f));
            }
            if (edf != nullptr) ApplyEdfNode(*edf, outSm);
            MtlxCompiledRef rOp{};
            const float op = r.f({"opacity"}, 1.0f, 0.0f, 1.0f, &rOp, kHOpc);
            BindOpacity(rOp, op, r.ni.has("opacity"), false, true, outSm);
            return true;
        }
        if (t == "thin_film_bsdf") {
            if (const MtlxElemRef* in = ResolveChild(r.ni, {"bsdf", "base", "in"})) {
                if (!CompileElement(*in, matIdx, outSm)) return false;
            } else {
                outSm->mat = MakePrincipledMaterial(Vec3f(0.8f), 0.0f, 0.25f, 1.5f);
            }
            ApplyThinFilm(r.f({"thickness"}, 500.0f), 1.0f, r.f({"ior"}, 1.5f, 1.05f), outSm);
            return true;
        }
        if (t == "uniform_edf" || t == "conical_edf" || t == "generalized_schlick_edf") {
            outSm->mat = MakeMatteMaterial(Vec3f(0.0f));
            ApplyEdfNode(ref, outSm);
            return true;
        }

        const float w = r.f({"weight"}, 1.0f, 0.0f, 1.0f);
        GpuMaterial& m = outSm->mat;
        if (t == "dielectric_bsdf") {
            const Vec3f eff = ClampVec(r.c({"tint"}, Vec3f(1.0f)) * w, 0.0f, 1.0f);
            const float ior = r.f({"ior"}, 1.5f, 1.001f);
            const auto [rU, rV] = r.roughUV("roughness", 0.0f);
            std::string sm = ToUpperAscii(TrimAscii(r.ni.attrOrInput("scatter_mode")));
            if (sm.empty()) sm = "R";
            m = (sm == "RT") ? MakeGlassMaterial(eff, eff, ior, rU, rV)
                             : ((sm == "T") ? MakeGlassMaterial(Vec3f(0.0f), eff, ior, rU, rV)
                                            : MakePlasticMaterial(Vec3f(0.0f), eff, rU, ior, rV));
            if (r.ni.has("thinfilm_thickness"))
                ApplyThinFilm(r.f({"thinfilm_thickness"}, 0.0f), 1.0f,
                              r.f({"thinfilm_ior"}, 1.5f, 1.05f), outSm);
            if (const MtlxCompiledRef rT = r.port("tint", kHCol); rT.valid && !rT.isConstant) {
                if (sm == "R" && rT.isPlainImage && rT.plainTexId >= 0) {
                    m.specularTexId = rT.plainTexId;
                    m.specular = Vec3f(w);
                } else if (sm != "R") {
                    BindWeightedColor(rT, Vec3f(1.0f), {}, w, &m.albedoTexId, &m.albedo,
                                      Ch::kAlbedo, 0u, outSm);
                }
            }
            BindProc(r.port("roughness", kHDat), Ch::kRoughness, outSm);
        } else if (t == "conductor_bsdf") {
            const auto [rU, rV] = r.roughUV("roughness", 0.05f);
            Vec3f eta(0.2f), k(3.0f);
            const MtlxElemRef* artRef = nullptr;
            if (pugi::xml_node iorIn = r.ni.findOwnInput("ior"))
                if (auto tit = doc_.topNodes.find(GetAttrCI(iorIn, "nodename"));
                    tit != doc_.topNodes.end() && tit->second.tag == "artistic_ior")
                    artRef = &tit->second;
            if (artRef != nullptr ||
                (r.has({"reflectivity", "edge_color"}) && !r.ni.has("extinction"))) {
                const Reader aR = (artRef != nullptr) ? R(*artRef) : r;
                ArtisticMetalToConductor(aR.c({"reflectivity"}, Vec3f(0.8f)),
                                         aR.c({"edge_color"}, Vec3f(1.0f)), &eta, &k);
            } else {
                eta = r.c({"ior"}, eta);
                k = r.c({"extinction"}, k);
            }
            m = MakeMetalMaterial(Max(eta, Vec3f(1e-3f)), Max(k, Vec3f(0.0f)), rU, rV);
            if (w < 0.999f) m.albedo *= w;
            BindProc(r.port("roughness", kHDat), Ch::kRoughness, outSm);
        } else if (t == "oren_nayar_diffuse_bsdf" || t == "burley_diffuse_bsdf") {
            m = MakeMatteMaterial(r.c({"color"}, Vec3f(0.18f)) * w,
                                  r.f({"roughness"}, 0.0f, 0.0f, 1.0f));
            BindWeightedColor(r.port("color", kHCol), Vec3f(1.0f), {}, w, &m.albedoTexId, &m.albedo,
                              Ch::kAlbedo, 0u, outSm);
            BindProc(r.port("roughness", kHDat), Ch::kRoughness, outSm);
        } else if (t == "translucent_bsdf") {
            m = MakeTranslucentMaterial(Vec3f(0.0f), r.c({"color"}, Vec3f(1.0f)) * w);
            BindWeightedColor(r.port("color", kHCol), Vec3f(1.0f), {}, w, &m.albedoTexId, &m.k,
                              Ch::kAlbedo, 0u, outSm);
        } else if (t == "sheen_bsdf") {
            m = MakePrincipledMaterial(Vec3f(0.0f), 0.0f, 1.0f, 1.0f);
            m.specularFactor = 0.0f;
            m.sheenColor = r.c({"color"}, Vec3f(1.0f)) * w;
            m.sheenRoughness = r.f({"roughness"}, 0.3f, 0.02f, 1.0f);
            if (w > 0.0f)
                BindWeightedColor(r.port("color", kHCol), Vec3f(1.0f), {}, w,
                                  &outSm->ext.sheenColorTexId, &m.sheenColor, Ch::kSheen,
                                  kMatFlagSheenTex, outSm);
        } else if (t == "generalized_schlick_bsdf") {
            const Vec3f f0 = ClampVec(r.c({"color0"}, Vec3f(1.0f)) * w, 0.0f, 1.0f);
            const Vec3f f90 = ClampVec(r.c({"color90"}, Vec3f(1.0f)) * w, 0.0f, 1.0f);
            const auto [rU, rV] = r.roughUV("roughness", 0.05f);
            const std::string sm = ToUpperAscii(TrimAscii(r.ni.attrOrInput("scatter_mode")));
            if (sm == "RT" || sm == "T") {
                m = MakeGlassMaterial((sm == "RT") ? f90 : Vec3f(0.0f), f0, F0ToIor(f0), rU, rV);
            } else {
                m = MakePrincipledMaterial(f0, 1.0f, rU, 1.5f, rV);
                const Vec3f fT =
                    f0 + (f90 - f0) * std::pow(1.0f - 0.1391731f, r.f({"exponent"}, 5.0f, 0.1f));
                const Vec3f fS = f0 + (Vec3f(1.0f) - f0) * 0.46266437f;
                m.specular = r.ni.has("color82")
                                 ? ClampVec(r.c({"color82"}, Vec3f(1.0f)), 0.0f, 1.0f)
                                 : ClampVec(fT / Max(fS, Vec3f(1e-4f)), 0.0f, 1.0f);
                outSm->ext.specularTintFactor = 1.0f;
            }
        } else if (t == "subsurface_bsdf") {
            m = MakeSubsurfaceMaterial(r.c({"color"}, Vec3f(0.18f)) * w,
                                       Max(r.c({"radius"}, Vec3f(1.0f)) * w, Vec3f(1e-4f)), 1.35f,
                                       r.f({"anisotropy"}, 0.0f, -0.99f, 0.99f));
            BindWeightedColor(r.port("color", kHCol), Vec3f(1.0f), {}, w, &m.albedoTexId, &m.albedo,
                              Ch::kAlbedo, 0u, outSm);
            BindTexOrProc(r.port("radius", kHCol), &outSm->ext.sssMfpTexId, Ch::kSss, outSm);
        } else {
            const MtlxNodeDef* nd = FindNodeDef(doc_, ref);
            return (ToLowerAscii(GetAttrCI(ref.node, "type")) == "surfaceshader" ||
                    (nd != nullptr && nd->type == "surfaceshader")) &&
                   CompileOpenPbr(ref, outSm);
        }
        BindNormal(r.port("normal", kHNrm), outSm);
        return true;
    }

    bool CompileLayerBsdf(const MtlxElemRef& ref, CompiledSurfaceMat* outSm) {
        const Reader r = R(ref);
        const MtlxElemRef *top = ResolveChild(r.ni, {"top"}), *base = ResolveChild(r.ni, {"base"});
        CompiledSurfaceMat baseSm{};
        InitDefaultMaterialExt(&baseSm.ext);
        if (base == nullptr ||
            !CompileElement(*base, 1u + U32(res_->extraMaterials.size()), &baseSm))
            baseSm.mat = MakeMatteMaterial(Vec3f(0.8f));

        float cIor = 1.5f, cRU = 0.05f, cRV = 0.05f, cThick = 0.01f, tfT = 0.0f, tfIor = 1.5f;
        Vec3f cSigma(0.0f), cCol(1.0f);
        MtlxCompiledRef rTopN{}, rTopR{};
        if (top != nullptr) {
            const Reader tR = R(*top);
            if (top->tag == "sheen_bsdf") {
                *outSm = baseSm;
                if (outSm->mat.type == U32(MT::kMatte)) {
                    outSm->mat.type = U32(MT::kPrincipled);
                    outSm->mat.category = U32(MC::kGlossy);
                    outSm->mat.specularFactor = 0.0f;
                }
                outSm->mat.sheenColor =
                    tR.c({"color"}, Vec3f(1.0f)) * tR.f({"weight"}, 1.0f, 0.0f, 1.0f);
                outSm->mat.sheenRoughness = tR.f({"roughness"}, 0.3f, 0.02f, 1.0f);
                return true;
            }
            const MtlxElemRef* dielRef = top;
            if (top->tag == "thin_film_bsdf") {
                tfT = tR.f({"thickness"}, 500.0f);
                tfIor = tR.f({"ior"}, 1.5f, 1.05f);
                dielRef = ResolveChild(tR.ni, {"bsdf", "base"});
                if (dielRef == nullptr) {
                    *outSm = baseSm;
                    ApplyThinFilm(tfT, 1.0f, tfIor, outSm);
                    return true;
                }
            }
            const Reader dR = R(*dielRef);
            if (dielRef->tag == "generalized_schlick_bsdf") {
                cIor = F0ToIor(dR.c({"color0"}, Vec3f(0.04f)));
            } else {
                cIor = dR.f({"ior"}, 1.5f, 1.0f);
                if (dR.ni.has("tint")) {
                    cCol = ClampVec(dR.c({"tint"}, Vec3f(1.0f)), 0.0f, 1.0f);
                    if (cCol.x < 0.999f || cCol.y < 0.999f || cCol.z < 0.999f)
                        cSigma = BeerLambert(cCol);
                }
                cThick = dR.f({"thickness"}, 0.01f, 0.0f);
                if (dR.ni.has("thinfilm_thickness")) {
                    tfT = dR.f({"thinfilm_thickness"}, 0.0f);
                    tfIor = dR.f({"thinfilm_ior"}, 1.5f, 1.05f);
                }
            }
            std::tie(cRU, cRV) = dR.roughUV("roughness", 0.05f);
            rTopN = dR.port("normal", kHNrm);
            rTopR = dR.port("roughness", kHDat);
        }

        const bool cantLayer =
            baseSm.hasProcGraph || ((baseSm.mat.flags & kMatFlagProcedural) != 0u) ||
            Luminance(baseSm.ext.emissionColor) > 0.0f || baseSm.mat.emissiveTexId >= 0 ||
            ((baseSm.mat.flags & kMatFlagAlphaBlend) != 0u);
        if (cantLayer && baseSm.mat.type != U32(MT::kMix) && baseSm.mat.type != U32(MT::kHair)) {
            *outSm = baseSm;
            if (outSm->mat.type != U32(MT::kPrincipled)) {
                outSm->mat.type = U32(MT::kPrincipled);
                outSm->mat.category = U32(MC::kGlossy);
            }
            outSm->mat.clearcoat = 1.0f;
            outSm->mat.clearcoatRoughness = Clamp(0.5f * (cRU + cRV), 0.01f, 1.0f);
            outSm->ext.coatColor = cCol;
            outSm->ext.coatIor = cIor;
            ApplyThinFilm(tfT, 1.0f, tfIor, outSm);
            BindProc(rTopR, Ch::kClearcoatRough, outSm);
            return true;
        }
        WrapAsLayered(&baseSm, cIor, cRU, cRV, cThick, cSigma, cCol, false, outSm);
        ApplyThinFilm(tfT, 1.0f, tfIor, outSm);
        BindNormal(rTopN, outSm);
        BindProc(rTopR, Ch::kRoughness, outSm);
        return true;
    }

    bool CompileMixBsdf(const MtlxElemRef& ref, CompiledSurfaceMat* outSm) {
        const Reader r = R(ref);
        auto child = [&](const char* p, CompiledSurfaceMat* dst) {
            InitDefaultMaterialExt(&dst->ext);
            const MtlxElemRef* cr = ResolveChild(r.ni, {p});
            if (cr == nullptr)
                dst->mat = MakeMatteMaterial(Vec3f(0.0f));
            else if (!CompileElement(*cr, 1u + U32(res_->extraMaterials.size()), dst))
                dst->mat = MakeMatteMaterial(Vec3f(0.5f));
            return AppendExtra(dst);
        };
        CompiledSurfaceMat bg{}, fg{};
        const uint32_t bgIdx = child("bg", &bg), fgIdx = child("fg", &fg);
        MtlxCompiledRef rMix{};
        float mixV = r.f({"mix"}, 0.0f, 0.0f, 1.0f, &rMix);
        if (rMix.valid && !rMix.isConstant && rMix.plainTexId >= 0) {
            outSm->ext.mixAmountTexId = rMix.plainTexId;
            if (!r.ni.has("mix") || mixV <= 0.0f) mixV = 1.0f;
        }
        outSm->mat = MakeMixMaterial(Lerp(mixV, bg.mat.albedo, fg.mat.albedo));
        outSm->ext.mixAmount = mixV;
        outSm->ext.mixMatId0 = 1u + bgIdx;
        outSm->ext.mixMatId1 = 1u + fgIdx;
        return true;
    }

    bool CompileOpenPbr(const MtlxElemRef& ref, CompiledSurfaceMat* outSm) {
        const Reader r = R(ref);
        const bool isOpbr = (ref.tag == "open_pbr_surface");
        MtlxCompiledRef rBaseW{}, rMet{}, rSpW{}, rSpC{}, rRgh{}, rTrW{}, rTrC{}, rSssW{};
        MtlxCompiledRef rCoat{}, rCoatR{}, rShW{}, rShC{}, rShR{}, rTfT{}, rTfW{}, rEmC{}, rEmL{};

        const float baseW = r.f({"base_weight", "base"}, 1.0f, -1e30f, 1e30f, &rBaseW);
        const Vec3f rawBase = r.c({"base_color"}, Vec3f(0.8f));
        Vec3f baseCol = rawBase * baseW;
        const float metal = r.f({"metalness", "base_metalness"}, 0.0f, 0.0f, 1.0f, &rMet);
        const float specW = r.f({"specular_weight", "specular"}, 1.0f, 0.0f, 1.0f, &rSpW);
        const Vec3f specCol = r.c({"specular_color"}, Vec3f(1.0f), &rSpC);
        float rough = r.f({"specular_roughness"}, 0.25f, 0.0f, 1.0f, &rRgh);
        if (!r.ni.has("specular_roughness") && !rRgh.valid &&
            r.has({"base_diffuse_roughness", "diffuse_roughness"}) && specW <= 0.001f)
            rough = r.f({"base_diffuse_roughness", "diffuse_roughness"}, 0.0f, 0.0f, 1.0f);
        const auto [rU, rV] =
            ApplyAniso(rough, r.f({"specular_roughness_anisotropy", "specular_anisotropy"}, 0.0f,
                                  -0.99f, 0.99f));
        const float ior = r.f({"specular_ior"}, 1.5f, 1.01f);

        float trans = r.f({"transmission", "transmission_weight"}, 0.0f, 0.0f, 1.0f, &rTrW);
        if (rTrW.valid && !rTrW.isConstant && trans <= 0.0f) trans = 1.0f;
        const Vec3f transCol = r.c({"transmission_color"}, Vec3f(1.0f), &rTrC);
        const float transDepth = r.f({"transmission_depth"}, 0.0f, 0.0f);

        const float sssW = r.f({"subsurface", "subsurface_weight"}, 0.0f, 0.0f, 1.0f, &rSssW);
        const Vec3f sssAlb =
            r.ni.has("subsurface_color") ? r.c({"subsurface_color"}, baseCol) : baseCol;
        Vec3f sssRad = r.c({"subsurface_radius"}, Vec3f(0.05f));
        float sssScale = r.f({"subsurface_radius_scale", "subsurface_scale"}, 1.0f, 1e-4f);
        if (isOpbr && r.ni.has("subsurface_radius_scale")) {
            sssRad = r.c({"subsurface_radius_scale"}, Vec3f(1.0f, 0.5f, 0.25f));
            sssScale = r.f({"subsurface_radius"}, 1.0f, 1e-4f);
        } else if (isOpbr && !r.ni.has("subsurface_scale")) {
            Vec3f rv(1.0f);
            int rc = 0;
            if (ParseVec(r.ni.attrOrInput("subsurface_radius"), &rv, nullptr, &rc) && rc == 1) {
                sssRad = Vec3f(1.0f, 0.5f, 0.25f);
                sssScale = std::max(1e-4f, rv.x);
            }
        }
        const float sssAniso =
            r.f({"subsurface_scatter_anisotropy", "subsurface_anisotropy"}, 0.0f, -0.99f, 0.99f);
        const std::string sssT = ToLowerAscii(r.str({"subsurface_type", "subsurface_mode"}));
        const uint32_t sssMode = (sssT == "diffusion" || sssT == "burley")
                                     ? 2u
                                     : ((sssT == "standard" || sssT == "classical") ? 1u : 0u);

        float coatW = r.f({"coat", "coat_weight"}, 0.0f, 0.0f, 1.0f, &rCoat);
        float coatR = r.f({"coat_roughness"}, 0.1f, 0.0f, 1.0f, &rCoatR);
        if (rCoatR.valid && rCoatR.isPlainImage && !r.lit({"coat_roughness"})) coatR = 1.0f;
        const float coatIor = r.f({"coat_ior"}, 1.5f, 1.0f),
                    coatAniso =
                        r.f({"coat_roughness_anisotropy", "coat_anisotropy"}, 0.0f, -0.95f, 0.95f),
                    coatDark = r.f({"coat_darkening"}, 1.0f, 0.0f, 1.0f),
                    coatThick = r.f({"coat_thickness", "thickness"}, 0.01f, 0.0f);
        const Vec3f coatCol = ClampVec(r.c({"coat_color"}, Vec3f(1.0f)), 0.0f, 1.0f);
        const Vec3f coatSigma =
            r.ni.has("attenuation_sigma")
                ? Max(r.c({"attenuation_sigma"}, Vec3f(0.0f)), Vec3f(0.0f))
                : ((coatCol.x < 0.999f || coatCol.y < 0.999f || coatCol.z < 0.999f)
                       ? BeerLambert(coatCol)
                       : Vec3f(0.0f));

        float sheenW = r.f({"sheen", "fuzz_weight"}, 0.0f, 0.0f, 1.0f, &rShW);
        if (rShW.valid && !rShW.isConstant) sheenW = 1.0f;
        float tfThick = r.f({"thin_film_thickness"}, isOpbr ? 0.5f : 0.0f, -1e30f, 1e30f, &rTfT);
        float tfW =
            r.f({"thin_film_weight", "iridescence"},
                (r.ni.has("thin_film_thickness") || rTfT.valid) ? 1.0f : 0.0f, 0.0f, 1.0f, &rTfW);
        if (rTfW.valid && !rTfW.isConstant) tfW = 1.0f;
        if (isOpbr)
            tfThick = (r.has({"thin_film_thickness", "thin_film_weight", "iridescence"}) ||
                       rTfT.valid || rTfW.valid)
                          ? ((tfThick <= 10.0f) ? (tfThick * 1000.0f) : tfThick)
                          : 0.0f;

        pugi::xml_node opIn = r.ni.findOwnInput("opacity");
        if (!opIn) opIn = r.ni.findOwnInput("geometry_opacity");
        bool sameBaseOp = SameImgSrc(r.ni.findOwnInput("base_color"), opIn);
        const MtlxCompiledRef rBase = r.port("base_color", sameBaseOp ? kHPrm : kHCol);
        if (sameBaseOp && !(rBase.valid && rBase.isPlainImage)) sameBaseOp = false;
        if (rBase.valid && rBase.isConstant) baseCol = rBase.constVec * baseW;
        const MtlxCompiledRef rOp =
            sameBaseOp ? rBase : r.fport({"opacity", "geometry_opacity"}, kHOpc);

        const bool noDyn =
            !rMet.valid && !rCoat.valid && !rShW.valid && !rTrW.valid && !rSssW.valid;
        const bool pureBase = noDyn && metal <= 0.001f && coatW <= 0.001f && sheenW <= 0.001f;
        GpuMaterial& m = outSm->mat;
        GpuMaterialExt& ext = outSm->ext;
        if (pureBase && sssW >= 0.99f && trans <= 0.001f) {
            m = MakeSubsurfaceMaterial(sssAlb, sssRad * sssW, ior, sssAniso);
            m.roughness = rU;
            m.roughnessV = rV;
            ext.sssScale = sssScale;
            ext.sssMode = sssMode;
        } else if (pureBase && trans >= 0.99f && sssW <= 0.001f) {
            const Vec3f kt = (transDepth > 1e-6f)
                                 ? Vec3f(1.0f)
                                 : (r.ni.has("transmission_color")
                                        ? transCol
                                        : (r.ni.has("base_color") ? baseCol : Vec3f(1.0f)));
            m = MakeGlassMaterial(Vec3f(1.0f), kt, ior, rU, rV);
        } else {
            const Vec3f alb = (trans > 0.0f && r.ni.has("transmission_color") &&
                               transDepth <= 1e-6f && !r.ni.has("base_color"))
                                  ? Lerp(trans, baseCol, transCol)
                                  : baseCol;
            m = MakePrincipledMaterial(alb, metal, rU, ior, rV);
            m.specularFactor = specW;
            m.specular = specCol;
            ext.transmissionWeight = trans;
            ext.subsurfaceWeight = sssW;
            if (sssW > 0.0f || rSssW.valid) {
                m.sssMeanFreePath = sssRad * std::max(sssW, 0.01f);
                m.sssAnisotropy = sssAniso;
                ext.sssScale = sssScale;
                ext.sssMode = sssMode;
            }
            if (trans > 0.0f || sssW > 0.0f || rTrW.valid) m.category = U32(MC::kSpecial);
        }

        if (transDepth > 1e-6f) m.attenuationSigma = BeerLambert(transCol, transDepth);
        m.dispersionAbbe =
            r.f({"transmission_dispersion_abbe_number", "dispersion_abbe_number"}, 0.0f, 0.0f);
        ext.anisotropyRotation =
            r.f({"specular_roughness_anisotropy_rotation", "specular_rotation"}, 0.0f) *
            (2.0f * kPi);
        ext.coatColor = coatCol;
        ext.coatIor = coatIor;
        ext.coatAnisotropy = coatAniso;
        ext.coatDarkening = coatDark;
        if (ParseBoolStr(r.ni.attrOrInput("geometry_thin_walled")) ||
            ParseBoolStr(r.ni.attrOrInput("thin_walled")))
            m.flags |= kMatFlagThinWalled;

        if (sheenW > 0.0f) {
            const Vec3f shCol = r.c({"sheen_color", "fuzz_color"}, Vec3f(1.0f), &rShC);
            m.sheenColor = shCol * sheenW;
            m.sheenRoughness =
                r.f({"sheen_roughness", "fuzz_roughness"}, 0.35f, 0.02f, 1.0f, &rShR);
            if (rShR.valid && rShR.isPlainImage && !r.lit({"sheen_roughness", "fuzz_roughness"}))
                m.sheenRoughness = 1.0f;
            BindWeightedColor(rShC, shCol, rShW, sheenW, &ext.sheenColorTexId, &m.sheenColor,
                              Ch::kSheen, kMatFlagSheenTex, outSm);
            BindTexOrProc(rShR, &ext.sheenRoughTexId, Ch::kSheenRough, outSm);
        }
        ApplyThinFilm(tfThick, tfW, r.f({"thin_film_ior"}, 1.4f, 1.05f), outSm);

        BindWeightedColor(rBase, rawBase, rBaseW, baseW, &m.albedoTexId, &m.albedo, Ch::kAlbedo, 0u,
                          outSm);
        BindProc(rMet, Ch::kMetallic, outSm);
        BindProc(rRgh, Ch::kRoughness, outSm);
        BindTex(rSpC, &m.specularTexId);
        BindTex(rSpW, &ext.specularFactorTexId);
        if (rTrW.valid && !rTrW.isConstant && rTrW.plainTexId >= 0) {
            ext.transmissionTexId = rTrW.plainTexId;
            m.flags |= kMatFlagTransmissionTex;
            if (m.extraTexId < 0) m.extraTexId = rTrW.plainTexId;
        }
        BindNormal(r.fport({"geometry_normal", "normal"}, kHNrm), outSm);
        if (const MtlxCompiledRef rCN = r.fport({"geometry_coat_normal", "coat_normal"}, kHNrm);
            rCN.valid && rCN.plainTexId >= 0) {
            ext.coatNormalTexId = rCN.plainTexId;
            ext.coatNormalScale = rCN.normalScale;
        }
        BindTexOrProc(rCoat, &ext.coatTexId, Ch::kClearcoat, outSm, kMatFlagClearcoatTex);
        if (rCoat.valid && !rCoat.isConstant && rCoat.isPlainImage && rCoat.plainTexId >= 0 &&
            coatW <= 0.0f)
            coatW = 1.0f;
        BindTexOrProc(rCoatR, &ext.coatRoughTexId, Ch::kClearcoatRough, outSm);
        BindTexOrProc(rTfT, &ext.iridescenceThickTexId, Ch::kIridescenceThick, outSm);
        if (rTfT.valid && !rTfT.isConstant && !rTfT.isPlainImage && rTfT.procNodeId >= 0 &&
            !rTfW.valid && m.iridescence <= 0.0f)
            m.iridescence = 1.0f;
        BindTexOrProc(rTfW, &ext.iridescenceTexId, Ch::kIridescence, outSm, kMatFlagIridescenceTex);
        BindTexOrProc(r.port("subsurface_radius", kHCol), &ext.sssMfpTexId, Ch::kSss, outSm);

        const Vec3f emCol = r.c({"emission_color"}, Vec3f(1.0f), &rEmC);
        float emLum = r.f({"emission_luminance", "emission"}, 0.0f, -1e30f, 1e30f, &rEmL);
        if (rEmL.valid && !rEmL.isConstant) emLum = 1.0f;
        BindEmission(rEmC, emCol, rEmL, emLum, outSm);

        const float op = rOp.valid ? Clamp(rOp.constVec.x, 0.0f, 1.0f)
                                   : r.f({"opacity", "geometry_opacity"}, 1.0f, 0.0f, 1.0f);
        BindOpacity(rOp, op, r.has({"opacity", "geometry_opacity"}), sameBaseOp, trans <= 0.5f,
                    outSm);

        if (!outSm->hasProcGraph && (m.flags & kMatFlagProcedural) == 0u && coatW >= 0.99f &&
            sssW <= 0.01f && trans <= 0.01f && Luminance(ext.emissionColor) <= 0.0f &&
            m.emissiveTexId < 0 && (m.flags & kMatFlagAlphaBlend) == 0u && !rCoat.valid &&
            !rCoatR.valid && ext.coatNormalTexId < 0 && std::fabs(coatAniso) < 1e-4f &&
            std::fabs(coatDark - 1.0f) < 1e-4f) {
            CompiledSurfaceMat botCopy{m, ext, {}, false};
            WrapAsLayered(&botCopy, coatIor, coatR, coatR, coatThick, coatSigma, coatCol, true,
                          outSm);
            return true;
        }
        m.clearcoat = coatW;
        m.clearcoatRoughness = Clamp(coatR, 0.01f, 1.0f);
        return true;
    }

    bool CompileGltfPbr(const MtlxElemRef& ref, CompiledSurfaceMat* outSm) {
        const Reader r = R(ref);
        MtlxCompiledRef rBase{}, rEm{};
        const Vec3f baseCol = r.c({"base_color"}, Vec3f(1.0f), &rBase);
        const float metal = r.f({"metallic"}, 1.0f, 0.0f, 1.0f), ior = r.f({"ior"}, 1.5f, 1.01f),
                    trans = r.f({"transmission"}, 0.0f, 0.0f, 1.0f),
                    thick = r.f({"thickness"}, 0.0f, 0.0f),
                    coatW = r.f({"clearcoat"}, 0.0f, 0.0f, 1.0f);
        const Vec3f sheenCol = r.c({"sheen_color"}, Vec3f(0.0f));
        const auto [rU, rV] = ApplyAniso(r.f({"roughness"}, 1.0f, 0.0f, 1.0f),
                                         r.f({"anisotropy_strength"}, 0.0f, 0.0f, 1.0f));
        GpuMaterial& m = outSm->mat;
        GpuMaterialExt& ext = outSm->ext;
        if (!(rBase.valid && !rBase.isConstant) && trans >= 0.99f && metal <= 0.001f &&
            coatW <= 0.001f && Luminance(sheenCol) <= 1e-4f) {
            m = MakeGlassMaterial(Vec3f(1.0f), baseCol, ior, rU, rV);
            if (thick <= 0.0f) m.flags |= kMatFlagThinWalled;
        } else {
            m = MakePrincipledMaterial(baseCol, metal, rU, ior, rV);
            m.specularFactor = r.f({"specular"}, 1.0f, 0.0f, 1.0f);
            m.specular = r.c({"specular_color"}, Vec3f(1.0f));
            ext.transmissionWeight = trans;
            if (trans > 0.0f) {
                m.category = U32(MC::kSpecial);
                if (thick <= 0.0f) m.flags |= kMatFlagThinWalled;
            }
        }
        if (const float d = r.f({"attenuation_distance"}, 0.0f); d > 1e-6f)
            m.attenuationSigma = BeerLambert(r.c({"attenuation_color"}, Vec3f(1.0f)), d);
        if (const float disp = r.f({"dispersion"}, 0.0f, 0.0f); disp > 1e-5f)
            m.dispersionAbbe = Clamp(20.0f / disp, 10.0f, 100.0f);
        m.clearcoat = coatW;
        m.clearcoatRoughness = r.f({"clearcoat_roughness"}, 0.0f, 0.01f, 1.0f);
        m.sheenColor = sheenCol;
        m.sheenRoughness = r.f({"sheen_roughness"}, 0.0f, 0.02f, 1.0f);
        ApplyThinFilm(r.f({"iridescence_thickness"}, 100.0f, 0.0f),
                      r.f({"iridescence"}, 0.0f, 0.0f, 1.0f), r.f({"iridescence_ior"}, 1.3f, 1.05f),
                      outSm);
        ext.anisotropyRotation = r.f({"anisotropy_rotation"}, 0.0f);

        BindWeightedColor(rBase, Vec3f(1.0f), {}, 1.0f, &m.albedoTexId, &m.albedo, Ch::kAlbedo, 0u,
                          outSm);
        BindProc(r.port("metallic", kHDat), Ch::kMetallic, outSm);
        BindProc(r.port("roughness", kHDat), Ch::kRoughness, outSm);
        BindNormal(r.port("normal", kHNrm), outSm);
        const TexBind kTM[] = {
            {"occlusion", kHDat, &ext.occlusionTexId, 0u},
            {"clearcoat", kHDat, &ext.coatTexId, kMatFlagClearcoatTex},
            {"clearcoat_roughness", kHDat, &ext.coatRoughTexId, 0u},
            {"clearcoat_normal", kHNrm, &ext.coatNormalTexId, 0u},
            {"specular_color", kHCol, &m.specularTexId, 0u},
            {"specular", kHDat, &ext.specularFactorTexId, 0u},
            {"transmission", kHDat, &ext.transmissionTexId, kMatFlagTransmissionTex}};
        for (const auto& e : kTM)
            BindTex(r.port(e.p, e.h), e.f, &m.flags, e.fl);

        const Vec3f emCol = r.c({"emissive"}, Vec3f(0.0f), &rEm);
        BindEmission(rEm, emCol, {}, r.f({"emissive_strength"}, 1.0f, 0.0f), outSm);

        const float alpha = r.f({"alpha"}, 1.0f, 0.0f, 1.0f);
        const int aMode = int(std::lround(r.f({"alpha_mode"}, 0.0f)));
        m.opacity = alpha;
        m.alphaCutoff = r.f({"alpha_cutoff"}, 0.5f, 0.0f, 1.0f);
        const MtlxCompiledRef rA = r.port("alpha", kHOpc);
        if (aMode == 1 || (aMode == 0 && (rA.valid || alpha < 0.999f))) {
            m.flags |= kMatFlagAlphaMask;
            BindCh(outSm, Ch::kOpacity, rA.procNodeId);
        } else if (aMode == 2) {
            m.flags |= kMatFlagAlphaBlend;
            BindCh(outSm, Ch::kOpacity, rA.procNodeId);
        }
        return true;
    }

    bool CompileUsdPrev(const MtlxElemRef& ref, CompiledSurfaceMat* outSm) {
        const Reader r = R(ref);
        const Vec3f diff = r.c({"diffusecolor"}, Vec3f(0.18f));
        const float rough = r.f({"roughness"}, 0.5f, 0.0f, 1.0f), ior = r.f({"ior"}, 1.5f, 1.01f),
                    op = r.f({"opacity"}, 1.0f, 0.0f, 1.0f),
                    opT = r.f({"opacitythreshold"}, 0.0f, 0.0f, 1.0f);
        GpuMaterial& m = outSm->mat;
        if (std::lround(r.f({"usespecularworkflow"}, 0.0f)) != 0) {
            m = MakeSubstrateMaterial(diff, r.c({"specularcolor"}, Vec3f(0.0f)), rough);
            m.eta = ior;
        } else {
            m = MakePrincipledMaterial(diff, r.f({"metallic"}, 0.0f, 0.0f, 1.0f), rough, ior);
        }
        m.clearcoat = r.f({"clearcoat"}, 0.0f, 0.0f, 1.0f);
        m.clearcoatRoughness = r.f({"clearcoatroughness"}, 0.01f, 0.01f, 1.0f);
        m.opacity = op;
        m.alphaCutoff = (opT > 0.0f) ? opT : 0.5f;

        BindWeightedColor(r.port("diffusecolor", kHCol), Vec3f(1.0f), {}, 1.0f, &m.albedoTexId,
                          &m.albedo, Ch::kAlbedo, 0u, outSm);
        BindProc(r.port("metallic", kHDat), Ch::kMetallic, outSm);
        BindProc(r.port("roughness", kHDat), Ch::kRoughness, outSm);
        BindTex(r.port("specularcolor", kHCol), &m.specularTexId);
        BindNormal(r.port("normal", kHNrm), outSm);
        BindTex(r.port("occlusion", kHDat), &outSm->ext.occlusionTexId);

        MtlxCompiledRef rEm{};
        const Vec3f emCol = r.c({"emissivecolor"}, Vec3f(0.0f), &rEm);
        BindEmission(rEm, emCol, {}, 1.0f, outSm);

        const MtlxCompiledRef rOp = r.port("opacity", kHOpc);
        if (opT > 0.0f || rOp.valid) {
            m.flags |= kMatFlagAlphaMask;
            BindCh(outSm, Ch::kOpacity, rOp.procNodeId);
        } else if (op < 0.999f) {
            m.flags |= kMatFlagAlphaBlend;
        }
        return true;
    }
};

MtlxElemRef FindSimpleImageTarget(const MtlxDocIndex& doc, const pugi::xml_node& dispIn,
                                  bool* outChanExt) {
    if (outChanExt != nullptr) *outChanExt = false;
    const std::string outP = GetAttrCI(dispIn, "output");
    if (OutputChanIdx(outP) > 0 && outChanExt != nullptr) *outChanExt = true;
    if (const std::string ng = GetAttrCI(dispIn, "nodegraph"); !ng.empty()) {
        auto git = doc.graphs.find(ng);
        if (git == doc.graphs.end()) return {};
        const MtlxParsedGraph& g = *git->second;
        auto oit = outP.empty() ? g.outputs.end() : g.outputs.find(outP);
        const MtlxElemRef& oe = (oit != g.outputs.end()) ? oit->second : g.firstOutput;
        if (!oe.node) return {};
        if (OutputChanIdx(GetAttrCI(oe.node, "output")) > 0 && outChanExt != nullptr)
            *outChanExt = true;
        auto nit = g.nodes.find(GetAttrCI(oe.node, "nodename"));
        return (nit != g.nodes.end()) ? nit->second : MtlxElemRef{};
    }
    if (const std::string nn = GetAttrCI(dispIn, "nodename"); !nn.empty())
        if (auto tit = doc.topNodes.find(nn); tit != doc.topNodes.end()) return tit->second;
    return {};
}

std::unordered_set<std::string> CollectChildBsdfNames(const MtlxDocIndex& doc) {
    std::unordered_set<std::string> refs;
    for (const MtlxElemRef& s : doc.surfaces) {
        const MtlxNodeInfo ni{s, &doc};
        for (const char* p : {"top", "base", "fg", "bg", "bsdf", "edf", "in"})
            if (pugi::xml_node in = ni.findOwnInput(p))
                if (const std::string nm = GetAttrCI(in, "nodename"); !nm.empty()) refs.insert(nm);
    }
    return refs;
}

void ResolveDispOnDisk(MaterialXResult* res, const std::filesystem::path& baseDir) {
    if (!res->displacement.valid || res->displacement.mapPath.empty()) return;
    std::string resolved = ResolveRelativeAssetPath(res->displacement.mapPath, baseDir);
    std::error_code ec;
    if (IsUdimTexturePattern(resolved) || std::filesystem::exists(resolved, ec))
        res->displacement.mapPath = std::move(resolved);
}

bool CompileSelectedMaterial(const MtlxDocIndex& doc, const std::filesystem::path& baseDir,
                             const MtlxElemRef* chosenMat, const MtlxElemRef* explicitSurf,
                             MaterialXResult* outResult) {
    if (outResult == nullptr) return false;
    *outResult = MaterialXResult{};
    MtlxElemRef surf{}, disp{};
    if (chosenMat != nullptr && chosenMat->node) {
        const MtlxNodeInfo sm{*chosenMat, &doc};
        if (pugi::xml_node ss = sm.findInput("surfaceshader"))
            if (const MtlxElemRef* s = FindElemByName(doc.surfaces, GetAttrCI(ss, "nodename")))
                surf = *s;
        if (pugi::xml_node ds = sm.findInput("displacementshader"))
            if (const MtlxElemRef* d = FindElemByName(doc.displacements, GetAttrCI(ds, "nodename")))
                disp = *d;
    } else {
        if (explicitSurf != nullptr && explicitSurf->node) {
            surf = *explicitSurf;
        } else if (!doc.surfaces.empty()) {
            const auto refs = CollectChildBsdfNames(doc);
            surf = doc.surfaces.front();
            for (const MtlxElemRef& s : doc.surfaces)
                if (const std::string nm = GetAttrCI(s.node, "name");
                    nm.empty() || refs.count(nm) == 0u) {
                    surf = s;
                    break;
                }
        }
        if (!doc.displacements.empty()) disp = doc.displacements.front();
    }
    if (!surf.node && !disp.node) return false;

    SceneTextureCache texCache;
    MtlxCompiler procCompiler(doc, baseDir, texCache, outResult);
    int32_t procDispNode = -1;
    if (disp.node) {
        const MtlxNodeInfo dn{disp, &doc};
        MaterialXDisplacement& md = outResult->displacement;
        md.valid = true;
        md.isVector = (disp.tag != "displacement");
        md.scale = ParseFloatStr(dn.attrOrInput("scale"), 1.0f);
        md.midlevel = ParseFloatStr(dn.attrOrInput("midlevel"), 0.0f);
        md.vectorObjectSpace = (ToLowerAscii(dn.attrOrInput("space")) == "object");

        pugi::xml_node dispIn = dn.findInput("displacement");
        if (!dispIn) dispIn = dn.findInput("vector");
        if (!dispIn) dispIn = dn.findInput("height");
        if (dispIn) {
            if (ToLowerAscii(GetAttrCI(dispIn, "type")) == "vector3") md.isVector = true;
            if (!GetAttrCI(dispIn, "nodename").empty() || !GetAttrCI(dispIn, "nodegraph").empty()) {
                const MtlxCompiledRef dRef =
                    procCompiler.CompileInputPort(dispIn, disp, nullptr, nullptr, kHDat);
                bool chanExt = false;
                const MtlxElemRef img = FindSimpleImageTarget(doc, dispIn, &chanExt);
                if (img.node && (img.tag == "image" || img.tag == "tiledimage") && !chanExt &&
                    (dRef.isPlainImage || dRef.plainTexId < 0))
                    md.mapPath = ResolvePrefixedPath(MtlxNodeInfo{img, &doc}.attrOrInput("file"),
                                                     img.filePrefix, img.sourceDir, baseDir);
                if (dRef.valid && md.mapPath.empty() && dRef.procNodeId >= 0)
                    procDispNode = dRef.procNodeId;
            } else if (const std::string v = GetAttrCI(dispIn, "value"); !v.empty()) {
                char* endP = nullptr;
                const float num = std::strtof(v.c_str(), &endP);
                if (endP == v.c_str() || (*endP != '\0' && *endP != ','))
                    md.mapPath = ResolvePrefixedPath(v, disp.filePrefix, disp.sourceDir, baseDir);
                else if (ToLowerAscii(GetAttrCI(dispIn, "type")) == "float" &&
                         std::fabs(num) > 0.0f)
                    md.scale *= num;
            }
        }
        if (md.mapPath.empty() && !GetAttrCI(disp.node, "file").empty())
            md.mapPath = ResolvePrefixedPath(GetAttrCI(disp.node, "file"), disp.filePrefix,
                                             disp.sourceDir, baseDir);
    }
    return MtlxSurfaceCompiler(doc, procCompiler, outResult).CompileRoot(surf, procDispNode);
}

bool ParseMtlxDoc(const std::string& xml, const std::filesystem::path& baseDir,
                  const std::string& rootFile, MtlxDocIndex* outDoc) {
    if (xml.empty() || outDoc == nullptr) return false;
    if (!rootFile.empty()) outDoc->visitedIncludes.insert(CanonicalKey(rootFile));
    return LoadXmlIntoIndex(xml, baseDir, baseDir, outDoc, 0);
}

bool LoadMaterialXCommon(const std::string& xml, const std::filesystem::path& baseDir,
                         const std::string& rootFile, const std::string& targetMat,
                         bool resolveDisp, MaterialXResult* outResult) {
    if (outResult == nullptr || xml.empty()) return false;
    *outResult = MaterialXResult{};
    MtlxDocIndex doc;
    if (!ParseMtlxDoc(xml, baseDir, rootFile, &doc)) return false;
    const MtlxElemRef *chosenMat = nullptr, *chosenSurf = nullptr;
    if (targetMat.empty()) {
        if (!doc.surfaceMaterials.empty()) chosenMat = &doc.surfaceMaterials.front();
    } else {
        chosenMat = FindElemByName(doc.surfaceMaterials, targetMat, true);
        if (chosenMat == nullptr) {
            chosenSurf = FindElemByName(doc.surfaces, targetMat, true);
            if (chosenSurf == nullptr) return false;
        }
    }
    if (!CompileSelectedMaterial(doc, baseDir, chosenMat, chosenSurf, outResult)) return false;
    if (resolveDisp) ResolveDispOnDisk(outResult, baseDir);
    return true;
}

bool CompileDocLibrary(const MtlxDocIndex& doc, const std::filesystem::path& baseDir,
                       bool resolveDisp, std::vector<MaterialXLibraryEntry>* outEntries) {
    if (outEntries == nullptr) return false;
    outEntries->clear();
    auto push = [&](const std::string& name, const MtlxElemRef* mat, const MtlxElemRef* surf) {
        MaterialXLibraryEntry entry{name, {}};
        if (CompileSelectedMaterial(doc, baseDir, mat, surf, &entry.result)) {
            if (resolveDisp) ResolveDispOnDisk(&entry.result, baseDir);
            outEntries->push_back(std::move(entry));
        }
    };
    if (!doc.surfaceMaterials.empty()) {
        for (const MtlxElemRef& sm : doc.surfaceMaterials)
            push(GetAttrCI(sm.node, "name"), &sm, nullptr);
        return !outEntries->empty();
    }
    const auto refs = CollectChildBsdfNames(doc);
    for (const MtlxElemRef& s : doc.surfaces) {
        const std::string nm = GetAttrCI(s.node, "name");
        if (nm.empty() || refs.count(nm) == 0u) push(nm, nullptr, &s);
    }
    return !outEntries->empty();
}

} // namespace

MtlxCompiledRef
CompileMtlxProceduralNode(const std::string& rawOpName, const std::string& rawValueType,
                          const std::string& outputName, const MtlxPortResolverFn& resolvePort,
                          const std::filesystem::path& baseDir, SceneTextureCache& texCache,
                          std::vector<HostTexture>* outTextures,
                          std::vector<GpuProceduralNode>* outNodes,
                          std::vector<GpuColorRampStop>* outRamps, MtlxImageUsageHint usageHint) {
    if (outNodes == nullptr || outRamps == nullptr) return {};
    MtlxProcCtx ctx{resolvePort, baseDir,  texCache,
                    outTextures, outNodes, ProceduralGraphBuilder(outNodes, outRamps),
                    usageHint};
    return ctx.Compile(ToLowerAscii(rawOpName), ToLowerAscii(rawValueType), outputName);
}

bool LoadMaterialXString(const std::string& xmlContent, MaterialXResult* outResult,
                         const std::string& baseDir) {
    return LoadMaterialXString(xmlContent, outResult, baseDir, std::string{});
}

bool LoadMaterialXString(const std::string& xmlContent, MaterialXResult* outResult,
                         const std::string& baseDir, const std::string& targetMaterial) {
    return LoadMaterialXCommon(xmlContent, std::filesystem::path(baseDir), "", targetMaterial,
                               false, outResult);
}

bool LoadMaterialXString(const std::string& xmlContent, GpuMaterial* outMat,
                         std::vector<GpuMaterial>* outMaterials, GpuMaterialExt* outExt,
                         MaterialXDisplacement* outDisp) {
    if (outMat == nullptr || xmlContent.empty()) return false;
    MaterialXResult res;
    if (!LoadMaterialXString(xmlContent, &res, "", "")) return false;
    *outMat = res.material;
    if (outMaterials != nullptr)
        outMaterials->insert(outMaterials->end(), res.extraMaterials.begin(),
                             res.extraMaterials.end());
    if (outExt != nullptr) *outExt = res.materialExt;
    if (outDisp != nullptr) *outDisp = res.displacement;
    return true;
}

bool LoadMaterialXFile(const std::string& path, MaterialXResult* outResult) {
    return LoadMaterialXFile(path, outResult, std::string{});
}

bool LoadMaterialXFile(const std::string& path, MaterialXResult* outResult,
                       const std::string& targetMaterial) {
    std::string xml;
    if (outResult == nullptr || !ReadTextFile(path, &xml)) return false;
    return LoadMaterialXCommon(xml, std::filesystem::path(path).parent_path(), path, targetMaterial,
                               true, outResult);
}

bool LoadMaterialXLibraryFromString(const std::string& xmlContent,
                                    std::vector<MaterialXLibraryEntry>* outEntries,
                                    const std::string& baseDir) {
    if (outEntries == nullptr || xmlContent.empty()) return false;
    MtlxDocIndex doc;
    return ParseMtlxDoc(xmlContent, std::filesystem::path(baseDir), "", &doc) &&
           CompileDocLibrary(doc, std::filesystem::path(baseDir), false, outEntries);
}

bool LoadMaterialXLibrary(const std::string& path, std::vector<MaterialXLibraryEntry>* outEntries) {
    std::string xml;
    if (outEntries == nullptr || !ReadTextFile(path, &xml)) return false;
    const std::filesystem::path dir = std::filesystem::path(path).parent_path();
    MtlxDocIndex doc;
    return ParseMtlxDoc(xml, dir, path, &doc) && CompileDocLibrary(doc, dir, true, outEntries);
}

} // namespace pbrt
