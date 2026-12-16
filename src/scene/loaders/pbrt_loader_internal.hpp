#pragma once

#include "camera/lens_presets.hpp"
#include "core/enum_descriptors.hpp"
#include "core/io_utils.hpp"
#include "core/quaternion.cuh"
#include "core/transform.hpp"
#include "lights/ies_loader.hpp"
#include "materials/microfacet.cuh"
#include "materials/sss.cuh"
#include "media/volume_grid.hpp"
#include "scene/loaders/loader_utils.hpp"
#include "scene/loaders/pbrt_loader.hpp"
#include "scene/loaders/ply_loader.hpp"
#include "scene/procedural_graph.hpp"
#include "scene/scene_geometry.hpp"
#include "scene/scene_loader.hpp"
#include "scene/subdiv_displace.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace pbrt {
namespace pbrt_detail {

namespace fs = std::filesystem;

struct Token {
    enum class Kind : uint8_t { kWord, kString, kLBracket, kRBracket };
    Kind kind = Kind::kWord;
    std::string text;
    uint32_t dirIdx = 0u;
};

struct PbrtMeasuredMediumPreset {
    const char* name = nullptr;
    Vec3f sigmaA;
    Vec3f sigmaS;
    float g = 0.0f;
};

struct ParamValue {
    std::string type;
    std::vector<float> floats;
    std::vector<int> ints;
    std::vector<std::string> strings;
};

std::string ToLower(std::string s);
std::string ResolveAssetOrRaw(const std::string& raw, const fs::path& dir);
bool ExpandPbrtIncludesRecursive(const fs::path& filePath, std::vector<fs::path>& dirTable,
                                 std::unordered_set<std::string>& activeIncludes,
                                 std::vector<Token>& outTokens, bool* outCycle);
const PbrtMeasuredMediumPreset* LookupMediumPreset(const std::string& raw);
float InvertSingleScatterToSurfaceAlbedo(float alpha);
int32_t PushSpectralCurve(SceneData* out, SpectralCurveType type, uint32_t off, uint32_t cnt,
                          float p0 = 0.0f);
int32_t RegisterSellmeierSpd(SceneData* out, const float* bc, size_t n);

struct PbrtParams {
    std::unordered_map<std::string, ParamValue> m;
    fs::path dir;
    PbrtParams() = default;
    PbrtParams(const PbrtParams&) = default;
    PbrtParams& operator=(const PbrtParams&) = default;
    PbrtParams(PbrtParams&&) noexcept(false) = default;
    PbrtParams& operator=(PbrtParams&&) noexcept(false) = default;
    ~PbrtParams() = default;

    const ParamValue* Find(const std::string& k) const {
        auto it = m.find(ToLower(k));
        return (it != m.end()) ? &it->second : nullptr;
    }
    bool Has(const std::string& k) const { return Find(k) != nullptr; }
    const ParamValue* First(std::initializer_list<const char*> ks) const {
        for (const char* k : ks)
            if (const ParamValue* pv = Find(k)) return pv;
        return nullptr;
    }
    const char* FirstKey(std::initializer_list<const char*> ks) const {
        for (const char* k : ks)
            if (Has(k)) return k;
        return nullptr;
    }
    float Flt(std::initializer_list<const char*> ks, float def = 0.0f) const {
        for (const char* k : ks) {
            if (const ParamValue* pv = Find(k)) {
                if (!pv->floats.empty()) return pv->floats[0];
                if (!pv->ints.empty()) return static_cast<float>(pv->ints[0]);
            }
        }
        return def;
    }
    float Flt(const std::string& k, float def = 0.0f) const { return Flt({k.c_str()}, def); }
    int Int(std::initializer_list<const char*> ks, int def = 0) const {
        for (const char* k : ks) {
            if (const ParamValue* pv = Find(k)) {
                if (!pv->ints.empty()) return pv->ints[0];
                if (!pv->floats.empty()) return static_cast<int>(pv->floats[0]);
            }
        }
        return def;
    }
    int Int(const std::string& k, int def = 0) const { return Int({k.c_str()}, def); }
    bool Bool(const std::string& k, bool def = false) const {
        const ParamValue* pv = Find(k);
        if (!pv) return def;
        if (!pv->strings.empty()) return ParseBoolAscii(pv->strings[0], def);
        return !pv->ints.empty() ? (pv->ints[0] != 0)
                                 : (!pv->floats.empty() ? (pv->floats[0] != 0.0f) : def);
    }
    std::string Str(std::initializer_list<const char*> ks, const std::string& def = "") const {
        for (const char* k : ks)
            if (const ParamValue* pv = Find(k); pv && !pv->strings.empty()) return pv->strings[0];
        return def;
    }
    std::string Str(const std::string& k, const std::string& def = "") const {
        return Str({k.c_str()}, def);
    }
    std::string Tex(const std::string& k) const {
        const ParamValue* pv = Find(k);
        return (pv && pv->type == "texture" && !pv->strings.empty()) ? pv->strings[0] : "";
    }
    Point3f Pt3(const std::string& k, const Point3f& def) const {
        const ParamValue* pv = Find(k);
        return (pv && pv->floats.size() >= 3u)
                   ? Point3f(pv->floats[0], pv->floats[1], pv->floats[2])
                   : def;
    }
    bool ExtractSpdPairs(const ParamValue& pv, std::vector<float>* out) const;
    Vec3f Spec(const std::string& k, const Vec3f& def = Vec3f(0.0f)) const;
    int32_t Spd(const std::string& k, SceneData* out, float scale = 1.0f) const;
};

bool IsDirective(const Token& t);
PbrtParams ParseParams(const std::vector<Token>& tokens, size_t& pos, const fs::path& dir);
Mat4f MakeLookAtWorldToCam(const Point3f& eye, const Point3f& look, const Vec3f& upIn);
void ExtractCameraFromWorldToCam(const Mat4f& worldToCam, CameraParams* cam);
bool HasSplitMotionDifference(const Mat4f& a, const Mat4f& b);
bool TryExtractUniformPositiveSphereScale(const Mat4f& m, float* outScale);
float ReadTokenFloat(const std::vector<Token>& tokens, size_t& pos);
std::string ReadOptStr(const std::vector<Token>& tokens, size_t& pos, const std::string& def = "");

struct PbrtTexture {
    bool isFloat = false;
    bool hasImageSpec = false;
    bool imageGamma = true;
    bool hasImage = false;
    bool isConstNode = false;
    std::string imagePath;
    fs::path sourceDir;
    TextureWrap wrap = TextureWrap::kRepeat;
    TextureFilter filter = TextureFilter::kLinear;
    float scaleVal = 1.0f;
    float uscale = 1.0f;
    float vscale = 1.0f;
    float udelta = 0.0f;
    float vdelta = 0.0f;
    float constFloat = 1.0f;
    HostTexture image;
    Vec3f constColor{1.0f};
    int32_t uploadedId = -1;
    int32_t procNodeId = -1;

    bool HasImage() const { return hasImageSpec || hasImage; }
    bool HasUvTransform() const {
        return IsNonIdentityUvTransform({uscale, vscale}, {udelta, vdelta});
    }
    bool HasImageTransform() const {
        return std::fabs(scaleVal - 1.0f) > 1e-5f || HasUvTransform();
    }
    bool IsProceduralGraph() const { return procNodeId >= 0 && !isConstNode && !HasImage(); }
    bool NeedsProcNode() const {
        return IsProceduralGraph() || (HasImage() && HasImageTransform());
    }
    bool NeedsProcOrUdim() const {
        return NeedsProcNode() || (HasImage() && IsUdimTexturePattern(imagePath));
    }
};
using PbrtTexMap = std::unordered_map<std::string, PbrtTexture>;

int32_t EnsurePbrtImageUploaded(PbrtTexture& t, const fs::path& fallbackDir,
                                SceneTextureCache& texCache, SceneData* out,
                                TextureMipMode mm = TextureMipMode::kStandard);
int32_t EnsurePbrtProcNode(PbrtTexture& t, const fs::path& dir, SceneTextureCache& texCache,
                           SceneData* out, TextureMipMode mm = TextureMipMode::kStandard);
int32_t BakeRoughnessTexture(PbrtTexture& uTex, PbrtTexture& vTex, bool remap, const fs::path& dir,
                             SceneTextureCache& texCache, SceneData* out);
int32_t BakeProcScalarTexture(PbrtTexture& pt, const fs::path& dir, SceneTextureCache& texCache,
                              SceneData* out, uint32_t res = 128u);

void ResolveNormalOrBumpSlot(const PbrtParams& p, const std::string& key, PbrtTexMap& texMap,
                             SceneTextureCache& texCache, SceneData* out, bool isNormal,
                             int32_t* ioTex, int32_t* ioProc);
void ApplyPbrtNormalAndBump(const PbrtParams& p, PbrtTexMap& texMap, SceneTextureCache& texCache,
                            SceneData* out, int32_t* bumpTex, int32_t* normTex, int32_t* procBump,
                            int32_t* procNorm);
void ApplyPbrtAlphaParam(const PbrtParams& p, PbrtTexMap& texMap, SceneTextureCache& texCache,
                         SceneData* out, GpuMaterial* gm, int32_t* outProcOp,
                         TextureMipMode albMip = TextureMipMode::kStandard,
                         const std::string& albName = "", int32_t albTex = -1);
uint32_t BuildPbrtMaterial(const std::string& matType, const PbrtParams& p, PbrtTexMap& texMap,
                           SceneTextureCache& texCache,
                           const std::unordered_map<std::string, uint32_t>& namedMaterials,
                           SceneData* out);

enum class ActiveTransformMode : uint8_t { kAll = 0, kStartTime = 1, kEndTime = 2 };

struct TransformState {
    Mat4f ctm = Mat4f::Identity();
    Mat4f ctmEnd = Mat4f::Identity();
    bool hasSplitMotion = false;
    bool endCtmTouched = false;
};

struct GraphicsState {
    TransformState xf;
    uint32_t currentMatId = 0u;
    Vec3f areaLightEmission{0.0f};
    int32_t areaLightSpdId = -1;
    bool areaLightDoubleSided = false;
    bool hasAreaLightPower = false;
    bool reverseOrientation = false;
    float areaLightPower = 0.0f;
    std::string insideMedium;
    std::string outsideMedium;

    const Mat4f& CtmStart() const { return xf.ctm; }
    const Mat4f& CtmEnd() const { return xf.hasSplitMotion ? xf.ctmEnd : xf.ctm; }
    bool HasMotion() const {
        return xf.hasSplitMotion && HasSplitMotionDifference(CtmStart(), CtmEnd());
    }
};

struct PbrtMatDisplacement {
    std::string texRef;
    MaterialDisplacementDesc desc{};
};

PbrtMatDisplacement ExtractPbrtDisplacement(const PbrtParams& p, bool isMaterial = false);

template <typename T> struct CapturedPrim {
    T prim{};
    Mat4f s = Mat4f::Identity();
    Mat4f e = Mat4f::Identity();
    bool hasMotion = false;
    bool rev = false;
};

struct PbrtObjectTemplate {
    HostTriangleMesh mesh;
    std::vector<TriGeomMotion> triMotion;
    std::vector<TriNormalMotion> triNormalMotion;
    bool hasTriMotion = false;
    int32_t blasIdx = -1;
    int32_t nextAreaLightId = 0;
    std::vector<CapturedPrim<std::pair<GpuCurve, GpuCurveExt>>> curves;
    std::vector<CapturedPrim<GpuSpherePrim>> spheres;
    std::vector<CapturedPrim<GpuAnalyticPrim>> analytics;
};

struct EmissiveMatKey {
    uint32_t baseMatId = 0u;
    Vec3f emission{0.0f};
    int32_t spdId = -1;
    bool doubleSided = false;
    bool operator<(const EmissiveMatKey& r) const {
        return std::tie(baseMatId, emission.x, emission.y, emission.z, spdId, doubleSided) <
               std::tie(r.baseMatId, r.emission.x, r.emission.y, r.emission.z, r.spdId,
                        r.doubleSided);
    }
};

struct PbrtLoaderState {
    SceneData* out = nullptr;
    uint32_t defaultMatId = 0u;
    GraphicsState state;
    std::vector<GraphicsState> attrStack;
    std::vector<TransformState> xformStack;
    std::unordered_map<std::string, std::pair<Mat4f, Mat4f>> namedCoordSystems;
    std::unordered_map<std::string, uint32_t> namedMaterials;
    std::unordered_map<std::string, uint32_t> namedMedia;
    std::unordered_map<uint32_t, PbrtMatDisplacement> matDisplacements;
    std::map<std::tuple<uint32_t, int32_t, int32_t>, uint32_t> mediumMatCache;
    std::map<EmissiveMatKey, uint32_t> emissiveMatCache;
    std::map<std::tuple<uint32_t, int32_t, int32_t, int32_t, int32_t, float, bool>, uint32_t>
        shapeNormalCache;
    std::map<std::tuple<uint32_t, int32_t, int32_t, float, float, float, int32_t, bool>, uint32_t>
        multiMatBlasCache;
    PbrtTexMap texMap;
    SceneTextureCache texCache;
    std::unordered_map<std::string, PbrtObjectTemplate> objectTemplates;
    std::vector<std::pair<Mat4f, Mat4f>> instMotionPairs;
    bool anyInstanceHasMotion = false;
    bool inWorld = false;
    bool preWorldTransformDirty = false;
    bool preWorldEndDirty = false;
    std::string activeObjectName;
    PbrtObjectTemplate* activeObj = nullptr;
    ActiveTransformMode activeTransformMode = ActiveTransformMode::kAll;

    std::pair<float, float> ResolveMotionBounds() const {
        const CameraParams& c = out->ActiveCamera();
        return (c.shutterClose > c.shutterOpen)
                   ? std::pair<float, float>{c.shutterOpen, c.shutterClose}
                   : std::pair<float, float>{0.0f, 1.0f};
    }

    void ApplyTransform(const Mat4f& m, bool replace);
    void SyncPreWorldCamera();
    void ResolveMediumIds(int32_t* inId, int32_t* outId) const;
    uint32_t ApplyMediumPairToMat(uint32_t baseMatId, int32_t inId, int32_t outId);
    uint32_t PushMotionIf(bool hasMot, const Mat4f& s, const Mat4f& e);
    void EmitExtraCurve(GpuCurve cv, GpuCurveExt ext, const Mat4f& s, const Mat4f& e, bool hasMot);
    void EmitExtraSphereOrAnalytic(bool isSph, GpuSpherePrim sp, GpuAnalyticPrim ap, const Mat4f& s,
                                   const Mat4f& e, bool rev, bool hasMot);
};

bool HandlePbrtLight(PbrtLoaderState& st, const std::string& cmd, const fs::path& curDir,
                     const std::vector<Token>& tokens, size_t& pos);
bool HandlePbrtObjectInstance(PbrtLoaderState& st, const std::string& cmd,
                              const std::vector<Token>& tokens, size_t& pos);
void HandlePbrtShape(PbrtLoaderState& st, const fs::path& curDir, const std::vector<Token>& tokens,
                     size_t& pos);

} // namespace pbrt_detail
} // namespace pbrt
