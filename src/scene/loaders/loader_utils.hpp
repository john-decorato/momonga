#pragma once

#include "core/io_utils.hpp"
#include "core/transform.hpp"
#include "media/volume_grid.hpp"
#include "scene/loaders/mtlx_loader.hpp"
#include "scene/scene.hpp"
#include "scene/scene_geometry.hpp"
#include "scene/subdiv_displace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace pbrt {

inline TextureWrap ParseWrapModeString(const std::string& raw) {
    const std::string w = ToLowerAscii(TrimAscii(raw));
    if (w == "clamp") return TextureWrap::kClamp;
    if (w == "black" || w == "constant") return TextureWrap::kBlack;
    if (w == "mirror" || w == "mirrored_repeat") return TextureWrap::kMirror;
    return TextureWrap::kRepeat;
}

inline TextureFilter ParseFilterModeString(const std::string& raw) {
    const std::string f = ToLowerAscii(TrimAscii(raw));
    if (f == "point" || f == "nearest" || f == "closest") return TextureFilter::kPoint;
    return TextureFilter::kLinear;
}

inline bool ParseBoolAscii(const std::string& raw, bool defVal = false) {
    const std::string low = ToLowerAscii(TrimAscii(raw));
    if (low == "true" || low == "1" || low == "yes" || low == "on") return true;
    if (low == "false" || low == "0" || low == "no" || low == "off") return false;
    return defVal;
}

inline bool ResolveTextureSRGB(const std::string& colorSpace, bool defaultSRGB) {
    const std::string cs = ToLowerAscii(TrimAscii(colorSpace));
    if (cs == "srgb" || cs == "srgb_texture") return true;
    if (cs == "raw" || cs == "linear" || cs == "lin_rec709" || cs == "none") return false;
    return defaultSRGB;
}

inline TextureMipMode MipModeFromImageUsageHint(MtlxImageUsageHint hint) {
    if (hint == MtlxImageUsageHint::kNormal) return TextureMipMode::kNormalToksvig;
    if (hint == MtlxImageUsageHint::kOpacity || hint == MtlxImageUsageHint::kColorPremultAlpha) {
        return TextureMipMode::kPremultipliedAlpha;
    }
    return TextureMipMode::kStandard;
}

inline std::string CanonicalAssetKey(const std::filesystem::path& p) {
    std::error_code ec;
    const std::filesystem::path c = std::filesystem::weakly_canonical(p, ec);
    std::string s = (ec || c.empty() ? p.lexically_normal() : c).generic_string();
#ifdef _WIN32
    s = ToLowerAscii(std::move(s));
#endif
    return s;
}

inline SubdivBoundaryRule ParseSubdivBoundaryRule(const std::string& raw) {
    const std::string bnd = ToLowerAscii(TrimAscii(raw));
    if (bnd == "none") return SubdivBoundaryRule::kNone;
    if (bnd == "edgeonly") return SubdivBoundaryRule::kEdgeOnly;
    return SubdivBoundaryRule::kEdgeAndCorner;
}

inline FaceVaryingRule ParseFaceVaryingRule(const std::string& raw) {
    const std::string fv = ToLowerAscii(TrimAscii(raw));
    if (fv == "all") return FaceVaryingRule::kAll;
    if (fv == "corners" || fv == "cornersonly") return FaceVaryingRule::kCornersOnly;
    if (fv == "boundaries") return FaceVaryingRule::kBoundaries;
    if (fv == "none") return FaceVaryingRule::kNone;
    return FaceVaryingRule::kCornersPlus1;
}

inline bool IsNonIdentityUvTransform(const Vec2f& scale, const Vec2f& offset, float rotRad = 0.0f) {
    return std::fabs(scale.x - 1.0f) > 1e-5f || std::fabs(scale.y - 1.0f) > 1e-5f ||
           std::fabs(offset.x) > 1e-5f || std::fabs(offset.y) > 1e-5f || std::fabs(rotRad) > 1e-5f;
}

inline Vec3f ComputeBeerLambertSigma(const Vec3f& color, float distance = 1.0f) {
    const float d = std::max(1e-6f, distance);
    const Vec3f tc = ClampVec(color, 1e-4f, 1.0f);
    return Vec3f(-std::log(tc.x) / d, -std::log(tc.y) / d, -std::log(tc.z) / d);
}

inline float ShininessToRoughness(float shininess, float minRough = 0.02f) {
    return Clamp(std::sqrt(2.0f / (std::max(0.0f, shininess) + 2.0f)), minRough, 1.0f);
}

inline uint32_t ParseSssModeString(const std::string& raw) {
    const std::string m = ToLowerAscii(TrimAscii(raw));
    if (m == "diffusion" || m == "burley") return 2u;
    if (m == "standard" || m == "classical") return 1u;
    return 0u;
}

inline HostEnvMap MakeConstantWhiteEnvMap(uint32_t w = 4u, uint32_t h = 2u) {
    HostEnvMap env;
    env.width = w;
    env.height = h;
    env.rgbaFloat.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 1.0f);
    return env;
}

inline bool IsTwoChannelNormalTexture(const std::vector<HostTexture>& textures, int32_t texId) {
    if (texId < 0 || static_cast<size_t>(texId) >= textures.size()) return false;
    const HostTexture& tex = textures[static_cast<size_t>(texId)];
    if (tex.bcFormat == CompressedTexFormat::kBC5 || tex.bcFormat == CompressedTexFormat::kBC5S) {
        return true;
    }
    if (tex.udim.Active()) {
        for (int32_t tileId : tex.udim.tileTexIds) {
            if (tileId >= 0 && static_cast<size_t>(tileId) < textures.size()) {
                const CompressedTexFormat fmt = textures[static_cast<size_t>(tileId)].bcFormat;
                if (fmt == CompressedTexFormat::kBC5 || fmt == CompressedTexFormat::kBC5S) {
                    return true;
                }
            }
        }
    }
    return false;
}

inline std::string ResolveRelativeAssetPath(const std::string& rawPath,
                                            const std::filesystem::path& baseDir) {
    if (rawPath.empty()) return "";
    const std::filesystem::path p(rawPath);
    return (p.is_relative() && !baseDir.empty()) ? (baseDir / p).string() : p.string();
}

template <typename LoadFn>
inline int32_t TryLoadIdRelativeOrRaw(const std::string& rawPath,
                                      const std::filesystem::path& baseDir, LoadFn&& loadFn) {
    if (rawPath.empty()) return -1;
    const std::filesystem::path p(rawPath);
    if (p.is_relative() && !baseDir.empty()) {
        if (const int32_t id = loadFn((baseDir / p).string()); id >= 0) return id;
    }
    return loadFn(rawPath);
}

template <typename LoadFn>
inline bool TryLoadBoolRelativeOrRaw(const std::string& rawPath,
                                     const std::filesystem::path& baseDir, LoadFn&& loadFn) {
    if (rawPath.empty()) return false;
    const std::filesystem::path p(rawPath);
    if (p.is_relative() && !baseDir.empty() && loadFn((baseDir / p).string())) return true;
    return loadFn(rawPath);
}

inline int32_t LoadSceneTextureRelativeOrRaw(SceneTextureCache& cache, const std::string& rawPath,
                                             const std::filesystem::path& baseDir, bool isSRGB,
                                             std::vector<HostTexture>* outTextures,
                                             TextureWrap wrapU = TextureWrap::kRepeat,
                                             TextureWrap wrapV = TextureWrap::kSameAsU,
                                             TextureFilter filter = TextureFilter::kLinear,
                                             TextureMipMode mipMode = TextureMipMode::kStandard) {
    if (outTextures == nullptr) return -1;
    return TryLoadIdRelativeOrRaw(rawPath, baseDir, [&](const std::string& p) {
        return cache.LoadFromFile(p, isSRGB, outTextures, wrapU, wrapV, filter, mipMode);
    });
}

inline void RemapIdOffset(int32_t* id, int32_t offset) {
    if (id != nullptr && *id >= 0) *id += offset;
}

inline void RemapMaterialTextureIds(GpuMaterial* m, int32_t texOffset, int32_t procOffset) {
    if (m == nullptr) return;
    for (int32_t* p : {&m->albedoTexId, &m->roughMetalTexId, &m->specularTexId, &m->bumpTexId,
                       &m->normalTexId, &m->emissiveTexId}) {
        RemapIdOffset(p, texOffset);
    }
    RemapIdOffset(&m->proceduralNodeIdx, procOffset);
}

inline void RemapMaterialExtTextureIds(GpuMaterialExt* ext, int32_t texOffset) {
    if (ext == nullptr) return;
    for (int32_t* p :
         {&ext->coatTexId, &ext->coatRoughTexId, &ext->coatNormalTexId, &ext->transmissionTexId,
          &ext->sheenColorTexId, &ext->sheenRoughTexId, &ext->thicknessTexId,
          &ext->iridescenceTexId, &ext->iridescenceThickTexId, &ext->anisotropyTexId,
          &ext->roughnessUTexId, &ext->roughnessVTexId, &ext->mixAmountTexId, &ext->sssMfpTexId,
          &ext->occlusionTexId, &ext->specularFactorTexId, &ext->diffuseTransmissionTexId,
          &ext->diffuseTransmissionColorTexId}) {
        RemapIdOffset(p, texOffset);
    }
}

inline void RemapProceduralNodeOffsets(GpuProceduralNode* pn, int32_t procOffset, int32_t texOffset,
                                       uint32_t rampOffset) {
    if (pn == nullptr) return;
    for (int32_t* p : {&pn->inputA, &pn->inputB, &pn->inputC})
        RemapIdOffset(p, procOffset);
    RemapIdOffset(&pn->texId, texOffset);
    if (pn->rampCount > 0u) pn->rampStart += rampOffset;
}

inline void RemapProceduralBindingOffsets(HostProceduralMaterialBinding* pb, uint32_t matOffset,
                                          int32_t procOffset) {
    if (pb == nullptr) return;
    pb->matId += matOffset;
    for (int32_t& chNode : pb->channelNode) {
        RemapIdOffset(&chNode, procOffset);
    }
}

inline HostProceduralMaterialBinding&
EnsureProceduralMaterialBinding(std::vector<HostProceduralMaterialBinding>* bindings,
                                uint32_t matId) {
    for (HostProceduralMaterialBinding& pb : *bindings) {
        if (pb.matId == matId) return pb;
    }
    HostProceduralMaterialBinding nb;
    nb.matId = matId;
    nb.albedoReplace = true;
    bindings->push_back(nb);
    return bindings->back();
}

inline bool HasAnyProceduralChannel(const HostProceduralMaterialBinding& binding) {
    for (int32_t nodeId : binding.channelNode) {
        if (nodeId >= 0) return true;
    }
    return false;
}

inline bool BindProceduralChannel(HostProceduralMaterialBinding* binding, ProceduralChannel ch,
                                  int32_t nodeId) {
    if (binding == nullptr || nodeId < 0) return false;
    binding->channelNode[static_cast<size_t>(ch)] = nodeId;
    return true;
}

inline void BindNormalTextureWithFlags(GpuMaterial* gm, const std::vector<HostTexture>& textures,
                                       int32_t normalTexId) {
    if (gm == nullptr) return;
    gm->normalTexId = normalTexId;
    if (normalTexId >= 0 && IsTwoChannelNormalTexture(textures, normalTexId)) {
        gm->flags |= kMatFlagNormalTwoChannel;
    } else {
        gm->flags &= ~kMatFlagNormalTwoChannel;
    }
}

inline void ApplyMaterialEmissionExt(GpuMaterial* gm, GpuMaterialExt* ext, const Vec3f& color,
                                     float scale = 1.0f, int32_t emissiveTexId = -1) {
    if (gm != nullptr && emissiveTexId >= 0) gm->emissiveTexId = emissiveTexId;
    if (ext != nullptr) {
        ext->emissionColor = color;
        ext->emissionScale = scale;
    }
}

inline uint32_t FinalizeSceneMaterial(SceneData* scene, GpuMaterial gm,
                                      const GpuMaterialExt* ext = nullptr,
                                      const HostProceduralMaterialBinding* procBind = nullptr,
                                      const GpuMaterialSpectral* spectral = nullptr,
                                      bool forceExt = false) {
    if (scene == nullptr) return 0u;
    const bool hasProc = (procBind != nullptr && HasAnyProceduralChannel(*procBind));
    if (hasProc) gm.flags |= kMatFlagProcedural;
    const bool useExt = (ext != nullptr) && (forceExt || MaterialExtHasNonDefault(*ext));
    if (useExt) gm.flags |= kMatFlagHasExt;
    const uint32_t matId = scene->AddMaterial(gm, useExt ? ext : nullptr, spectral);
    if (hasProc) {
        HostProceduralMaterialBinding bound = *procBind;
        bound.matId = matId;
        scene->proceduralBindings.push_back(bound);
    }
    return matId;
}

inline bool BindCompiledNormalOrBump(const MtlxCompiledRef& rN,
                                     const std::vector<HostTexture>& textures,
                                     const std::vector<GpuProceduralNode>& procNodes,
                                     GpuMaterial* gm, HostProceduralMaterialBinding* procBind) {
    if (!rN.valid || gm == nullptr || procBind == nullptr) return false;
    gm->normalScale = rN.normalScale;
    if (rN.isBumpMap) {
        procBind->bumpStrength = rN.normalScale;
        if (rN.isPlainImage && rN.plainTexId >= 0) {
            gm->bumpTexId = rN.plainTexId;
            return false;
        }
        return BindProceduralChannel(procBind, ProceduralChannel::kBump, rN.procNodeId);
    }
    if (rN.isPlainImage && rN.plainTexId >= 0 && !rN.normalIsWorldSpace) {
        BindNormalTextureWithFlags(gm, textures, rN.plainTexId);
        return false;
    }
    if (rN.procNodeId >= 0) {
        BindProceduralChannel(procBind, ProceduralChannel::kNormal, rN.procNodeId);
        const size_t idx = static_cast<size_t>(rN.procNodeId);
        const bool isWorldTriplanar =
            idx < procNodes.size() &&
            procNodes[idx].type == static_cast<uint32_t>(ProceduralNodeType::kTriplanar) &&
            (procNodes[idx].mode == 1u || procNodes[idx].mode == 2u);
        if (rN.normalIsWorldSpace || isWorldTriplanar) {
            procBind->normalIsWorldSpace = true;
        }
        return true;
    }
    return false;
}

struct TextureAlphaInfo {
    bool alphaVaries = false;
    bool hasFractionalOpacity = false;
};

inline TextureAlphaInfo InspectTextureAlpha(const HostTexture& tex, bool useAlpha = true) {
    TextureAlphaInfo res{};
    if (tex.width == 0u || tex.height == 0u || tex.udim.Active()) return res;
    for (uint32_t y = 0u; y < tex.height; ++y) {
        for (uint32_t x = 0u; x < tex.width; ++x) {
            const Vec4f c = tex.FetchLinearTexel(x, y);
            if (c.w < 0.995f) res.alphaVaries = true;
            const float v = useAlpha ? c.w : (0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z);
            if (v > 0.02f && v < 0.98f) res.hasFractionalOpacity = true;
            if (res.alphaVaries && res.hasFractionalOpacity) return res;
        }
    }
    return res;
}

inline Vec4f SampleTextureAtPixel(const HostTexture& tex, uint32_t x, uint32_t y, uint32_t targetW,
                                  uint32_t targetH,
                                  const Vec4f& fallback = Vec4f(1.0f, 1.0f, 1.0f, 1.0f)) {
    if (tex.width == targetW && tex.height == targetH) {
        return tex.FetchLinearTexel(x, y);
    }
    return tex.SampleBilinear(Vec2f((static_cast<float>(x) + 0.5f) / static_cast<float>(targetW),
                                    (static_cast<float>(y) + 0.5f) / static_cast<float>(targetH)),
                              fallback);
}

inline bool ComputeMaxTextureDimensions(const HostTexture* a, const HostTexture* b, uint32_t* outW,
                                        uint32_t* outH) {
    uint32_t w = 0u;
    uint32_t h = 0u;
    for (const HostTexture* t : {a, b}) {
        if (t != nullptr && !t->udim.Active()) {
            w = std::max(w, t->width);
            h = std::max(h, t->height);
        }
    }
    if (outW != nullptr) *outW = w;
    if (outH != nullptr) *outH = h;
    return w > 0u && h > 0u;
}

template <typename PixelFn>
inline HostTexture BakeLinearHostTexture(uint32_t w, uint32_t h, TextureWrap wrapU,
                                         TextureWrap wrapV, TextureFilter filter,
                                         PixelFn&& evalPixel) {
    HostTexture tex;
    tex.width = w;
    tex.height = h;
    tex.wrap = wrapU;
    tex.wrapV = wrapV;
    tex.filter = filter;
    tex.rgbaLinear.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const Vec4f px = evalPixel(x, y);
            float* dst =
                &tex.rgbaLinear[(static_cast<size_t>(y) * static_cast<size_t>(w) + x) * 4u];
            dst[0] = px.x;
            dst[1] = px.y;
            dst[2] = px.z;
            dst[3] = px.w;
        }
    }
    return tex;
}

template <typename PixelFn>
inline int32_t AppendBakedLinearTexture(std::vector<HostTexture>* outTextures, uint32_t w,
                                        uint32_t h, TextureWrap wrapU, TextureWrap wrapV,
                                        TextureFilter filter, PixelFn&& evalPixel) {
    if (outTextures == nullptr || w == 0u || h == 0u) return -1;
    outTextures->push_back(
        BakeLinearHostTexture(w, h, wrapU, wrapV, filter, std::forward<PixelFn>(evalPixel)));
    return static_cast<int32_t>(outTextures->size() - 1u);
}

inline uint32_t CloneMaterialWithProcedural(SceneData* scene, uint32_t srcMatId) {
    const uint32_t newMatId = scene->CloneMaterial(srcMatId);
    for (size_t i = 0u; i < scene->proceduralBindings.size(); ++i) {
        if (scene->proceduralBindings[i].matId == srcMatId) {
            HostProceduralMaterialBinding copy = scene->proceduralBindings[i];
            copy.matId = newMatId;
            scene->proceduralBindings.push_back(copy);
            break;
        }
    }
    return newMatId;
}

class ProceduralGraphBuilder {
public:
    ProceduralGraphBuilder(std::vector<GpuProceduralNode>* nodes,
                           std::vector<GpuColorRampStop>* rampStops)
        : nodes_(nodes), rampStops_(rampStops) {
        coordCache_.fill(-1);
    }

    int32_t PushNode(const GpuProceduralNode& n) {
        if (nodes_ == nullptr) return -1;
        const int32_t idx = static_cast<int32_t>(nodes_->size());
        nodes_->push_back(n);
        return idx;
    }

    int32_t EmitConstant(const Vec3f& c, float alpha = 1.0f) {
        GpuProceduralNode n{};
        n.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        n.colorA = c;
        n.param0 = alpha;
        return PushNode(n);
    }

    int32_t EmitCoord(uint32_t mode) {
        if (mode < coordCache_.size() && coordCache_[mode] >= 0) {
            return coordCache_[mode];
        }
        GpuProceduralNode n{};
        n.type = static_cast<uint32_t>(ProceduralNodeType::kCoord);
        n.mode = mode;
        ProceduralCoordSpace space = ProceduralCoordSpace::kObjectPref;
        if (mode == 1u) {
            space = ProceduralCoordSpace::kWorld;
        } else if (mode == 2u) {
            space = ProceduralCoordSpace::kUv;
        } else if (mode == 6u) {
            space = ProceduralCoordSpace::kUv1;
        }
        n.coordSpace = static_cast<uint32_t>(space);
        int32_t id = PushNode(n);
        if (mode < coordCache_.size()) coordCache_[mode] = id;
        return id;
    }

    int32_t EmitUvTransform(int32_t inUvNode, const Vec2f& scale, float rotRad, const Vec2f& trans,
                            const Vec2f& pivot = Vec2f(0.0f, 0.0f), int uvSet = 0) {
        GpuProceduralNode n{};
        n.type = static_cast<uint32_t>(ProceduralNodeType::kUvTransform);
        n.inputA = inUvNode;
        n.scale = 1.0f;
        n.colorA = Vec3f(scale.x, scale.y, 0.0f);
        n.colorB = Vec3f(pivot.x, pivot.y, 0.0f);
        n.param0 = rotRad;
        n.offset = Vec3f(trans.x, trans.y, 0.0f);
        n.coordSpace = static_cast<uint32_t>((uvSet == 1) ? ProceduralCoordSpace::kUv1
                                                          : ProceduralCoordSpace::kUv);
        return PushNode(n);
    }

    int32_t EmitImage(int32_t texId, int32_t inUvNode, uint32_t mode = 0u,
                      const Vec3f& fallback = Vec3f(1.0f), float fallbackAlpha = 1.0f,
                      int uvSet = 0) {
        GpuProceduralNode n{};
        n.type = static_cast<uint32_t>(ProceduralNodeType::kImage);
        n.texId = texId;
        n.inputA = inUvNode;
        n.mode = mode;
        n.scale = 1.0f;
        n.colorA = fallback;
        n.param0 = fallbackAlpha;
        n.coordSpace = static_cast<uint32_t>((uvSet == 1) ? ProceduralCoordSpace::kUv1
                                                          : ProceduralCoordSpace::kUv);
        return PushNode(n);
    }

    int32_t EmitMath(uint32_t mode, int32_t inA, int32_t inB, int32_t inC, const Vec3f& cA,
                     const Vec3f& cB, float p0 = 0.0f, float p1 = 1.0f,
                     const Vec3f& offset = Vec3f(0.0f)) {
        GpuProceduralNode n{};
        n.type = static_cast<uint32_t>(ProceduralNodeType::kMath);
        n.mode = mode;
        n.inputA = inA;
        n.inputB = inB;
        n.inputC = inC;
        n.colorA = cA;
        n.colorB = cB;
        n.param0 = p0;
        n.param1 = p1;
        n.offset = offset;
        return PushNode(n);
    }

    int32_t EmitExtractChannel(int32_t inNode, int chanIdx) {
        if (inNode >= 0 && nodes_ != nullptr && static_cast<size_t>(inNode) < nodes_->size()) {
            const GpuProceduralNode& src = (*nodes_)[static_cast<size_t>(inNode)];
            if (src.type == static_cast<uint32_t>(ProceduralNodeType::kImage) && src.mode == 0u &&
                chanIdx >= 0 && chanIdx <= 3) {
                GpuProceduralNode copy = src;
                copy.mode = static_cast<uint32_t>(chanIdx + 1);
                return PushNode(copy);
            }
        }
        static constexpr Vec3f kAxes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        return (chanIdx >= 0 && chanIdx < 3)
                   ? EmitMath(13u, inNode, -1, -1, Vec3f(0.0f), kAxes[chanIdx])
                   : inNode;
    }

    int32_t EmitCombine3(int32_t xNode, int32_t yNode, int32_t zNode, const Vec3f& cFallback) {
        auto term = [&](int32_t n, const Vec3f& axis, float fb) {
            return (n >= 0) ? EmitMath(1u, EmitExtractChannel(n, 0), -1, -1, Vec3f(0.0f), axis)
                            : EmitConstant(axis * fb);
        };
        const int32_t xy = EmitMath(0u, term(xNode, {1, 0, 0}, cFallback.x),
                                    term(yNode, {0, 1, 0}, cFallback.y), -1, Vec3f(0), Vec3f(0));
        return EmitMath(0u, xy, term(zNode, {0, 0, 1}, cFallback.z), -1, Vec3f(0), Vec3f(0));
    }

    int32_t EmitColorRamp(int32_t inTNode, const std::vector<GpuColorRampStop>& stops,
                          uint32_t mode = 0u, float p0 = 0.0f, float p1 = 1.0f) {
        if (rampStops_ == nullptr || stops.empty()) return -1;
        const uint32_t start = static_cast<uint32_t>(rampStops_->size());
        rampStops_->insert(rampStops_->end(), stops.begin(), stops.end());
        GpuProceduralNode n{};
        n.type = static_cast<uint32_t>(ProceduralNodeType::kColorRamp);
        n.inputA = inTNode;
        n.rampStart = start;
        n.rampCount = static_cast<uint32_t>(stops.size());
        n.mode = mode;
        n.param0 = p0;
        n.param1 = p1;
        return PushNode(n);
    }

    int32_t EmitMix(int32_t inA, int32_t inB, int32_t inFac, const Vec3f& cA, const Vec3f& cB,
                    float fac = 0.5f, uint32_t mode = 0u) {
        GpuProceduralNode n{};
        n.type = static_cast<uint32_t>(ProceduralNodeType::kMix);
        n.inputA = inA;
        n.inputB = inB;
        n.inputC = inFac;
        n.colorA = cA;
        n.colorB = cB;
        n.param0 = fac;
        n.mode = mode;
        return PushNode(n);
    }

    int32_t EmitDotPattern(int32_t inUvNode, const Vec2f& scale, const Vec2f& offset,
                           int32_t insideNode, const Vec3f& insideC, int32_t outsideNode,
                           const Vec3f& outsideC) {
        int32_t uvBase = (inUvNode >= 0) ? inUvNode : EmitCoord(2u);
        int32_t uvScaled = IsNonIdentityUvTransform(scale, offset)
                               ? EmitUvTransform(uvBase, scale, 0.0f, offset)
                               : uvBase;
        GpuProceduralNode vor{};
        vor.type = static_cast<uint32_t>(ProceduralNodeType::kVoronoi3D);
        vor.inputA = uvScaled;
        vor.scale = 1.0f;
        vor.offset = Vec3f(0.0f, 0.0f, 0.5f);
        vor.mode = 0u;
        vor.param1 = 0.0f;
        vor.colorA = Vec3f(0.0f);
        vor.colorB = Vec3f(1.0f);
        vor.coordSpace = static_cast<uint32_t>(ProceduralCoordSpace::kUv);
        int32_t distNode = PushNode(vor);
        int32_t maskNode = EmitMath(11u, distNode, -1, -1, Vec3f(0.0f), Vec3f(0.0f), 0.36f, 0.30f);
        return EmitMix(outsideNode, insideNode, maskNode, outsideC, insideC, 0.5f, 0u);
    }

private:
    std::vector<GpuProceduralNode>* nodes_ = nullptr;
    std::vector<GpuColorRampStop>* rampStops_ = nullptr;
    std::array<int32_t, 7> coordCache_{};
};

inline bool LoadTextureRelativeOrRaw(const std::string& rawPath,
                                     const std::filesystem::path& baseDir, bool isSRGB,
                                     HostTexture* outTex) {
    return outTex != nullptr &&
           TryLoadBoolRelativeOrRaw(rawPath, baseDir, [&](const std::string& p) {
               return LoadTextureFromFile(p, isSRGB, outTex);
           });
}

inline bool LoadVolumeGridRelativeOrRaw(const std::string& rawPath,
                                        const std::filesystem::path& baseDir,
                                        HostVolumeGrid* outVol) {
    return outVol != nullptr &&
           TryLoadBoolRelativeOrRaw(
               rawPath, baseDir, [&](const std::string& p) { return LoadVolumeFile(p, outVol); });
}

inline DisplacementOptions ToDisplacementOptions(const MaterialDisplacementDesc& disp,
                                                 bool recomputeNormals = true) {
    return {disp.scale, disp.midlevel, disp.isVector, disp.vectorObjectSpace, recomputeNormals};
}

inline bool ApplyDisplacementBinding(HostTriangleMesh* mesh, const MaterialDisplacementDesc& disp,
                                     const std::filesystem::path& baseDir,
                                     bool recomputeNormals = true) {
    if (mesh == nullptr || disp.mapPath.empty()) return false;
    if (IsUdimTexturePattern(disp.mapPath)) {
        std::vector<HostTexture> udimTexs;
        const int32_t uid =
            TryLoadIdRelativeOrRaw(disp.mapPath, baseDir, [&](const std::string& p) {
                return LoadUdimTextureFromPattern(p, false, &udimTexs);
            });
        if (uid < 0 || static_cast<size_t>(uid) >= udimTexs.size()) return false;
        DisplaceMesh(mesh, udimTexs[static_cast<size_t>(uid)],
                     ToDisplacementOptions(disp, recomputeNormals), &udimTexs);
        return true;
    }
    HostTexture dispTex;
    if (!LoadTextureRelativeOrRaw(disp.mapPath, baseDir, false, &dispTex)) return false;
    DisplaceMesh(mesh, dispTex, ToDisplacementOptions(disp, recomputeNormals));
    return true;
}

inline void SyncAreaLightFromTriangle(SceneData* scene, const TriGeom& tg, const TriShading& ts) {
    if (scene == nullptr) return;
    const int32_t lid = ts.lightId;
    if (lid < 0 || static_cast<size_t>(lid) >= scene->areaLights.size()) return;
    GpuAreaLight& al = scene->areaLights[static_cast<size_t>(lid)];
    al.v0 = tg.v0;
    al.v1 = tg.v1;
    al.v2 = tg.v2;
    Normal3f gn;
    float a2 = 0.0f;
    if (ComputeTriangleGeomNormal(al.v0, al.v1, al.v2, &gn, &a2)) {
        al.normal = gn;
        al.area = 0.5f * a2;
        al.power = (al.IsDoubleSided() ? 2.0f : 1.0f) * kPi * al.area * Luminance(al.radiance);
    }
}

inline void MarkProceduralDisplacementApplied(SceneData* scene, uint32_t matId) {
    if (scene == nullptr) return;
    for (HostProceduralMaterialBinding& pb : scene->proceduralBindings) {
        if (pb.matId == matId &&
            pb.channelNode[static_cast<size_t>(ProceduralChannel::kDisplacement)] >= 0) {
            pb.displacementApplied = true;
        }
    }
}

template <typename DisplaceFn>
inline void DisplaceMeshSlice(HostTriangleMesh* mesh, size_t startTri, DisplaceFn&& fn,
                              SceneData* syncAreaLightScene = nullptr) {
    if (mesh == nullptr || startTri >= mesh->geom.size() ||
        mesh->geom.size() != mesh->shading.size()) {
        return;
    }
    const size_t sliceN = mesh->geom.size() - startTri;
    HostTriangleMesh slice;
    slice.geom.assign(mesh->geom.begin() + static_cast<std::ptrdiff_t>(startTri), mesh->geom.end());
    slice.shading.assign(mesh->shading.begin() + static_cast<std::ptrdiff_t>(startTri),
                         mesh->shading.end());
    fn(&slice);
    for (size_t k = 0u; k < sliceN; ++k) {
        mesh->geom[startTri + k] = slice.geom[k];
        mesh->shading[startTri + k] = slice.shading[k];
        if (syncAreaLightScene != nullptr) {
            SyncAreaLightFromTriangle(syncAreaLightScene, mesh->geom[startTri + k],
                                      mesh->shading[startTri + k]);
        }
    }
}

template <typename DisplaceFn>
inline void DisplaceSceneMeshIndices(SceneData* scene, const std::vector<size_t>& triIndices,
                                     DisplaceFn&& fn) {
    if (scene == nullptr || triIndices.empty() ||
        scene->mesh.geom.size() != scene->mesh.shading.size()) {
        return;
    }
    HostTriangleMesh slice;
    slice.geom.reserve(triIndices.size());
    slice.shading.reserve(triIndices.size());
    for (size_t idx : triIndices) {
        slice.geom.push_back(scene->mesh.geom[idx]);
        slice.shading.push_back(scene->mesh.shading[idx]);
    }
    fn(&slice);
    for (size_t k = 0u; k < triIndices.size(); ++k) {
        const size_t ti = triIndices[k];
        scene->mesh.geom[ti] = slice.geom[k];
        scene->mesh.shading[ti] = slice.shading[k];
        SyncAreaLightFromTriangle(scene, scene->mesh.geom[ti], scene->mesh.shading[ti]);
    }
}

inline bool
ApplyMaterialDisplacementToMesh(HostTriangleMesh* mesh, const MaterialDisplacementDesc& disp,
                                const std::filesystem::path& baseDir, SceneData* scene = nullptr,
                                bool recomputeNormals = true, uint32_t matIdOverride = ~0u) {
    if (mesh == nullptr || !disp.valid) return false;
    if (!disp.mapPath.empty()) {
        return ApplyDisplacementBinding(mesh, disp, baseDir, recomputeNormals);
    }
    if (scene == nullptr || (matIdOverride == ~0u && mesh->shading.empty())) return false;
    const uint32_t matId = (matIdOverride != ~0u) ? matIdOverride : mesh->shading[0].matId;
    DisplaceMeshProcedural(mesh, *scene, ToDisplacementOptions(disp, recomputeNormals), matId);
    MarkProceduralDisplacementApplied(scene, matId);
    return true;
}

inline void AppendMeshTriangle(HostTriangleMesh* mesh, const Point3f& v0, const Point3f& v1,
                               const Point3f& v2, const Normal3f& n0, const Normal3f& n1,
                               const Normal3f& n2, const Vec2f& uv0, const Vec2f& uv1,
                               const Vec2f& uv2, uint32_t matId, int32_t lightId, bool alphaTested,
                               const Normal3f& geomNormal) {
    if (mesh == nullptr) return;
    TriGeom tg{};
    tg.v0 = v0;
    tg.origTriIdx = static_cast<uint32_t>(mesh->geom.size());
    tg.v1 = v1;
    tg.flags = alphaTested ? kTriFlagAlphaMask : kTriFlagNone;
    tg.v2 = v2;
    mesh->geom.push_back(tg);

    TriShading ts{};
    ts.n0 = Normalize(n0);
    ts.n1 = Normalize(n1);
    ts.n2 = Normalize(n2);
    ts.matId = matId;
    ts.lightId = lightId;
    ts.geomNormal = geomNormal;
    ts.uv0 = uv0;
    ts.uv1 = uv1;
    ts.uv2 = uv2;
    mesh->shading.push_back(ts);
}

inline uint32_t PackVertexColorRGBA8(float r, float g, float b, float a = 1.0f) {
    auto quant = [](float v) -> uint32_t {
        float clamped = Clamp(v, 0.0f, 1.0f);
        return static_cast<uint32_t>(std::lround(clamped * 255.0f)) & 0xFFu;
    };
    return quant(r) | (quant(g) << 8u) | (quant(b) << 16u) | (quant(a) << 24u);
}

inline void ForwardTriangleVertexExtra(HostTriangleMesh* mesh, const TriVertexExtra* e) {
    if (mesh == nullptr) return;
    const bool hasAny = (e != nullptr && e->extraFlags != 0u);
    if (!hasAny && mesh->vertexExtra.empty()) return;
    TriVertexExtra defVe{};
    defVe.vcol0 = defVe.vcol1 = defVe.vcol2 = 0xFFFFFFFFu;
    if (mesh->vertexExtra.size() + 1u < mesh->geom.size()) {
        mesh->vertexExtra.resize(mesh->geom.size() - 1u, defVe);
    }
    mesh->vertexExtra.push_back(hasAny ? *e : defVe);
}

inline void AppendTriangleVertexExtra(HostTriangleMesh* mesh, bool writeTangents, const Vec4f& t0,
                                      const Vec4f& t1, const Vec4f& t2, bool writeUv1,
                                      const Vec2f& uv1_0, const Vec2f& uv1_1, const Vec2f& uv1_2,
                                      bool writeVcol, uint32_t c0, uint32_t c1, uint32_t c2) {
    TriVertexExtra ve{};
    ve.vcol0 = ve.vcol1 = ve.vcol2 = 0xFFFFFFFFu;
    if (writeTangents) {
        ve.tangent0 = t0;
        ve.tangent1 = t1;
        ve.tangent2 = t2;
        ve.extraFlags |= kTriExtraTangents;
    }
    if (writeUv1) {
        ve.uv1_0 = uv1_0;
        ve.uv1_1 = uv1_1;
        ve.uv1_2 = uv1_2;
        ve.extraFlags |= kTriExtraUv1;
    }
    if (writeVcol) {
        ve.vcol0 = c0;
        ve.vcol1 = c1;
        ve.vcol2 = c2;
        ve.extraFlags |= kTriExtraVcol;
    }
    ForwardTriangleVertexExtra(mesh, &ve);
}

inline void AppendTriangleVertexColors(HostTriangleMesh* mesh, bool writeVcol, uint32_t c0,
                                       uint32_t c1, uint32_t c2) {
    TriVertexExtra ve{};
    ve.vcol0 = writeVcol ? c0 : 0xFFFFFFFFu;
    ve.vcol1 = writeVcol ? c1 : 0xFFFFFFFFu;
    ve.vcol2 = writeVcol ? c2 : 0xFFFFFFFFu;
    if (writeVcol) ve.extraFlags = kTriExtraVcol;
    ForwardTriangleVertexExtra(mesh, &ve);
}

inline Vec4f TransformTangentVec4(const Mat4f& xform, const Vec4f& t, bool flipHandedness = false) {
    Vec3f tv = xform.TransformVector(Vec3f(t.x, t.y, t.z));
    const float l2 = LengthSquared(tv);
    const float sign = flipHandedness ? -t.w : t.w;
    if (l2 > 1e-12f) {
        tv = tv / std::sqrt(l2);
        return Vec4f(tv.x, tv.y, tv.z, sign);
    }
    return Vec4f(t.x, t.y, t.z, sign);
}

template <typename ForEachTriFn>
inline void AccumulateSmoothVertexNormals(size_t vertCount, const std::vector<Point3f>& positions,
                                          ForEachTriFn&& forEachTri,
                                          std::vector<Normal3f>* outNormals,
                                          std::vector<uint8_t>* outValid = nullptr) {
    std::vector<Vec3f> acc(vertCount, Vec3f(0.0f));
    forEachTri([&](uint32_t i0, uint32_t i1, uint32_t i2) {
        if (i0 >= vertCount || i1 >= vertCount || i2 >= vertCount) return;
        const Point3f& v0 = positions[i0];
        const Point3f& v1 = positions[i1];
        const Point3f& v2 = positions[i2];
        if (!ComputeTriangleGeomNormal(v0, v1, v2, nullptr)) return;
        const Vec3f areaN = Cross(v1 - v0, v2 - v0);
        acc[i0] += areaN;
        acc[i1] += areaN;
        acc[i2] += areaN;
    });
    outNormals->assign(vertCount, Normal3f(0.0f, 1.0f, 0.0f));
    if (outValid != nullptr) outValid->assign(vertCount, 0u);
    for (size_t i = 0u; i < vertCount; ++i) {
        if (LengthSquared(acc[i]) > 1e-16f) {
            (*outNormals)[i] = Normal3f(Normalize(acc[i]));
            if (outValid != nullptr) (*outValid)[i] = 1u;
        }
    }
}

inline void TransformTriangleMeshInPlace(HostTriangleMesh* mesh, const Mat4f& xform,
                                         bool reverseNormals = false) {
    if (mesh == nullptr) return;
    const Mat4f invXform = xform.Inverse();
    const size_t n = std::min(mesh->geom.size(), mesh->shading.size());
    const bool hasExtra = (mesh->vertexExtra.size() >= n);
    for (size_t k = 0u; k < n; ++k) {
        TriGeom& tg = mesh->geom[k];
        TriShading& ts = mesh->shading[k];
        tg.v0 = xform.TransformPoint(tg.v0);
        tg.v1 = xform.TransformPoint(tg.v1);
        tg.v2 = xform.TransformPoint(tg.v2);
        ts.n0 = xform.TransformNormal(ts.n0, invXform);
        ts.n1 = xform.TransformNormal(ts.n1, invXform);
        ts.n2 = xform.TransformNormal(ts.n2, invXform);
        if (reverseNormals) {
            ts.n0 = -ts.n0;
            ts.n1 = -ts.n1;
            ts.n2 = -ts.n2;
        }
        if (hasExtra) {
            TriVertexExtra& ve = mesh->vertexExtra[k];
            if ((ve.extraFlags & kTriExtraTangents) != 0u) {
                ve.tangent0 = TransformTangentVec4(xform, ve.tangent0);
                ve.tangent1 = TransformTangentVec4(xform, ve.tangent1);
                ve.tangent2 = TransformTangentVec4(xform, ve.tangent2);
            }
        }
        ComputeTriangleGeomNormal(tg.v0, tg.v1, tg.v2, &ts.geomNormal);
    }
}

inline void AttachMediumTransformIfNonIdentity(SceneData* scene, GpuMedium* med,
                                               const Mat4f& localToWorld) {
    if (scene == nullptr || med == nullptr) return;
    if (IsIdentityAffine3x4(localToWorld.Data())) return;
    med->transformIdx = static_cast<int32_t>(scene->mediumTransforms.size());
    scene->mediumTransforms.push_back(
        MakeGpuMediumTransformFrom3x4(Affine3x4::FromMat4f(localToWorld)));
}

inline uint32_t RegisterHeterogeneousVolumeMedium(SceneData* scene, HostVolumeGrid&& vol,
                                                  GpuMedium med, const Mat4f& localToWorld) {
    if (scene == nullptr) return 0u;
    med.type = static_cast<uint32_t>(MediumType::kHeterogeneousGrid);
    med.bMin = vol.bMin;
    med.bMax = vol.bMax;
    med.isBounded = 1u;
    med.volumeIdx = static_cast<int32_t>(scene->volumes.size());
    AttachMediumTransformIfNonIdentity(scene, &med, localToWorld);
    scene->volumes.push_back(std::move(vol));
    const uint32_t medIdx = static_cast<uint32_t>(scene->media.size());
    scene->media.push_back(med);
    return medIdx;
}

} // namespace pbrt
