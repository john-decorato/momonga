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

inline int32_t LoadSceneTextureRelativeOrRaw(SceneTextureCache& cache, const std::string& rawPath,
                                             const std::filesystem::path& baseDir, bool isSRGB,
                                             std::vector<HostTexture>* outTextures,
                                             TextureWrap wrapU = TextureWrap::kRepeat,
                                             TextureWrap wrapV = TextureWrap::kSameAsU,
                                             TextureFilter filter = TextureFilter::kLinear,
                                             TextureMipMode mipMode = TextureMipMode::kStandard) {
    if (rawPath.empty() || outTextures == nullptr) return -1;
    std::filesystem::path p(rawPath);
    if (p.is_relative() && !baseDir.empty()) {
        int32_t id = cache.LoadFromFile((baseDir / p).string(), isSRGB, outTextures, wrapU, wrapV,
                                        filter, mipMode);
        if (id >= 0) return id;
    }
    return cache.LoadFromFile(rawPath, isSRGB, outTextures, wrapU, wrapV, filter, mipMode);
}

inline void RemapIdOffset(int32_t* id, int32_t offset) {
    if (id != nullptr && *id >= 0) {
        *id += offset;
    }
}

inline void RemapMaterialTextureIds(GpuMaterial* m, int32_t texOffset, int32_t procOffset) {
    if (m == nullptr) return;
    RemapIdOffset(&m->albedoTexId, texOffset);
    RemapIdOffset(&m->roughMetalTexId, texOffset);
    RemapIdOffset(&m->specularTexId, texOffset);
    RemapIdOffset(&m->bumpTexId, texOffset);
    RemapIdOffset(&m->normalTexId, texOffset);
    RemapIdOffset(&m->emissiveTexId, texOffset);
    RemapIdOffset(&m->extraTexId, texOffset);
    RemapIdOffset(&m->proceduralNodeIdx, procOffset);
}

inline void RemapMaterialExtTextureIds(GpuMaterialExt* ext, int32_t texOffset) {
    if (ext == nullptr) return;
    RemapIdOffset(&ext->coatTexId, texOffset);
    RemapIdOffset(&ext->coatRoughTexId, texOffset);
    RemapIdOffset(&ext->coatNormalTexId, texOffset);
    RemapIdOffset(&ext->transmissionTexId, texOffset);
    RemapIdOffset(&ext->sheenColorTexId, texOffset);
    RemapIdOffset(&ext->sheenRoughTexId, texOffset);
    RemapIdOffset(&ext->thicknessTexId, texOffset);
    RemapIdOffset(&ext->iridescenceTexId, texOffset);
    RemapIdOffset(&ext->iridescenceThickTexId, texOffset);
    RemapIdOffset(&ext->anisotropyTexId, texOffset);
    RemapIdOffset(&ext->roughnessUTexId, texOffset);
    RemapIdOffset(&ext->roughnessVTexId, texOffset);
    RemapIdOffset(&ext->mixAmountTexId, texOffset);
    RemapIdOffset(&ext->sssMfpTexId, texOffset);
    RemapIdOffset(&ext->occlusionTexId, texOffset);
    RemapIdOffset(&ext->specularFactorTexId, texOffset);
    RemapIdOffset(&ext->diffuseTransmissionTexId, texOffset);
    RemapIdOffset(&ext->diffuseTransmissionColorTexId, texOffset);
}

inline void RemapProceduralNodeOffsets(GpuProceduralNode* pn, int32_t procOffset, int32_t texOffset,
                                       uint32_t rampOffset) {
    if (pn == nullptr) return;
    RemapIdOffset(&pn->inputA, procOffset);
    RemapIdOffset(&pn->inputB, procOffset);
    RemapIdOffset(&pn->inputC, procOffset);
    RemapIdOffset(&pn->texId, texOffset);
    if (pn->rampCount > 0u) {
        pn->rampStart += rampOffset;
    }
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

    int32_t AddUvTransform(int32_t inUvNode, const Vec2f& scale, float rotRad, const Vec2f& trans,
                           const Vec2f& pivot = Vec2f(0.0f, 0.0f), int uvSet = 0) {
        return EmitUvTransform(inUvNode, scale, rotRad, trans, pivot, uvSet);
    }

    int32_t AddImage(int32_t texId, int32_t inUvNode, uint32_t mode = 0u,
                     const Vec3f& fallback = Vec3f(1.0f), float fallbackAlpha = 1.0f,
                     int uvSet = 0) {
        return EmitImage(texId, inUvNode, mode, fallback, fallbackAlpha, uvSet);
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
        if (chanIdx == 0) {
            return EmitMath(13u, inNode, -1, -1, Vec3f(0.0f), Vec3f(1.0f, 0.0f, 0.0f));
        }
        if (chanIdx == 1) {
            return EmitMath(13u, inNode, -1, -1, Vec3f(0.0f), Vec3f(0.0f, 1.0f, 0.0f));
        }
        if (chanIdx == 2) {
            return EmitMath(13u, inNode, -1, -1, Vec3f(0.0f), Vec3f(0.0f, 0.0f, 1.0f));
        }
        return inNode;
    }

    int32_t EmitCombine3(int32_t xNode, int32_t yNode, int32_t zNode, const Vec3f& cFallback) {
        const int32_t xTerm = (xNode >= 0) ? EmitMath(1u, EmitExtractChannel(xNode, 0), -1, -1,
                                                      Vec3f(0.0f), Vec3f(1.0f, 0.0f, 0.0f))
                                           : EmitConstant(Vec3f(cFallback.x, 0.0f, 0.0f));
        const int32_t yTerm = (yNode >= 0) ? EmitMath(1u, EmitExtractChannel(yNode, 0), -1, -1,
                                                      Vec3f(0.0f), Vec3f(0.0f, 1.0f, 0.0f))
                                           : EmitConstant(Vec3f(0.0f, cFallback.y, 0.0f));
        const int32_t zTerm = (zNode >= 0) ? EmitMath(1u, EmitExtractChannel(zNode, 0), -1, -1,
                                                      Vec3f(0.0f), Vec3f(0.0f, 0.0f, 1.0f))
                                           : EmitConstant(Vec3f(0.0f, 0.0f, cFallback.z));
        const int32_t xy = EmitMath(0u, xTerm, yTerm, -1, Vec3f(0.0f), Vec3f(0.0f));
        return EmitMath(0u, xy, zTerm, -1, Vec3f(0.0f), Vec3f(0.0f));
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
        int32_t uvScaled =
            (std::fabs(scale.x - 1.0f) > 1e-5f || std::fabs(scale.y - 1.0f) > 1e-5f ||
             std::fabs(offset.x) > 1e-5f || std::fabs(offset.y) > 1e-5f)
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

inline std::string ResolveRelativeAssetPath(const std::string& rawPath,
                                            const std::filesystem::path& baseDir) {
    if (rawPath.empty()) return "";
    std::filesystem::path p(rawPath);
    if (p.is_relative() && !baseDir.empty()) {
        return (baseDir / p).string();
    }
    return p.string();
}

inline bool LoadTextureRelativeOrRaw(const std::string& rawPath,
                                     const std::filesystem::path& baseDir, bool isSRGB,
                                     HostTexture* outTex) {
    if (rawPath.empty() || outTex == nullptr) return false;
    std::filesystem::path p(rawPath);
    if (p.is_relative() && !baseDir.empty()) {
        if (LoadTextureFromFile((baseDir / p).string(), isSRGB, outTex)) {
            return true;
        }
    }
    return LoadTextureFromFile(rawPath, isSRGB, outTex);
}

inline bool LoadVolumeGridRelativeOrRaw(const std::string& rawPath,
                                        const std::filesystem::path& baseDir,
                                        HostVolumeGrid* outVol) {
    if (rawPath.empty() || outVol == nullptr) return false;
    std::filesystem::path p(rawPath);
    if (p.is_relative() && !baseDir.empty()) {
        if (LoadVolumeFile((baseDir / p).string(), outVol)) {
            return true;
        }
    }
    return LoadVolumeFile(rawPath, outVol);
}

inline DisplacementOptions ToDisplacementOptions(const MaterialDisplacementDesc& disp,
                                                 bool recomputeNormals = true) {
    DisplacementOptions opts;
    opts.scale = disp.scale;
    opts.midlevel = disp.midlevel;
    opts.isVector = disp.isVector;
    opts.vectorObjectSpace = disp.vectorObjectSpace;
    opts.recomputeNormals = recomputeNormals;
    return opts;
}

inline bool ApplyDisplacementBinding(HostTriangleMesh* mesh, const MaterialDisplacementDesc& disp,
                                     const std::filesystem::path& baseDir,
                                     bool recomputeNormals = true) {
    if (mesh == nullptr || disp.mapPath.empty()) return false;
    if (IsUdimTexturePattern(disp.mapPath)) {
        std::vector<HostTexture> udimTexs;
        int32_t uid = -1;
        std::filesystem::path p(disp.mapPath);
        if (p.is_relative() && !baseDir.empty()) {
            uid = LoadUdimTextureFromPattern((baseDir / p).string(), false, &udimTexs);
        }
        if (uid < 0) {
            uid = LoadUdimTextureFromPattern(disp.mapPath, false, &udimTexs);
        }
        if (uid < 0 || static_cast<size_t>(uid) >= udimTexs.size()) {
            return false;
        }
        DisplaceMesh(mesh, udimTexs[static_cast<size_t>(uid)],
                     ToDisplacementOptions(disp, recomputeNormals), &udimTexs);
        return true;
    }
    HostTexture dispTex;
    if (!LoadTextureRelativeOrRaw(disp.mapPath, baseDir, false, &dispTex)) {
        return false;
    }
    DisplaceMesh(mesh, dispTex, ToDisplacementOptions(disp, recomputeNormals));
    return true;
}

template <typename DisplaceFn>
inline void DisplaceSceneMeshSliceWith(SceneData* scene, size_t startTri, DisplaceFn&& fn) {
    if (scene == nullptr || startTri >= scene->mesh.geom.size() ||
        scene->mesh.geom.size() != scene->mesh.shading.size()) {
        return;
    }
    const size_t sliceN = scene->mesh.geom.size() - startTri;
    HostTriangleMesh slice;
    slice.geom.assign(scene->mesh.geom.begin() + static_cast<std::ptrdiff_t>(startTri),
                      scene->mesh.geom.end());
    slice.shading.assign(scene->mesh.shading.begin() + static_cast<std::ptrdiff_t>(startTri),
                         scene->mesh.shading.end());
    fn(&slice);
    for (size_t k = 0u; k < sliceN; ++k) {
        scene->mesh.geom[startTri + k] = slice.geom[k];
        scene->mesh.shading[startTri + k] = slice.shading[k];
        const int32_t lid = slice.shading[k].lightId;
        if (lid >= 0 && static_cast<size_t>(lid) < scene->areaLights.size()) {
            GpuAreaLight& al = scene->areaLights[static_cast<size_t>(lid)];
            al.v0 = slice.geom[k].v0;
            al.v1 = slice.geom[k].v1;
            al.v2 = slice.geom[k].v2;
            Normal3f gn;
            float a2 = 0.0f;
            if (ComputeTriangleGeomNormal(al.v0, al.v1, al.v2, &gn, &a2)) {
                al.normal = gn;
                al.area = 0.5f * a2;
                al.power =
                    (al.IsDoubleSided() ? 2.0f : 1.0f) * kPi * al.area * Luminance(al.radiance);
            }
        }
    }
}

inline void DisplaceSceneMeshSlice(SceneData* scene, size_t startTri, const HostTexture& dispTex,
                                   const DisplacementOptions& opts) {
    DisplaceSceneMeshSliceWith(scene, startTri, [&](HostTriangleMesh* slice) {
        DisplaceMesh(slice, dispTex, opts, &scene->textures);
    });
}

inline void DisplaceSceneMeshSliceProcedural(SceneData* scene, size_t startTri, uint32_t matId,
                                             const DisplacementOptions& opts) {
    DisplaceSceneMeshSliceWith(scene, startTri, [&](HostTriangleMesh* slice) {
        DisplaceMeshProcedural(slice, *scene, opts, matId);
    });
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

inline Vec3f SafeNormalize(const Vec3f& v, const Vec3f& fallback = Vec3f(0.0f, 1.0f, 0.0f)) {
    const float l2 = LengthSquared(v);
    if (l2 > 1e-16f && std::isfinite(l2)) {
        return v / std::sqrt(l2);
    }
    return fallback;
}

inline Normal3f SafeNormalize(const Normal3f& n,
                              const Normal3f& fallback = Normal3f(0.0f, 1.0f, 0.0f)) {
    const float l2 = LengthSquared(n);
    if (l2 > 1e-16f && std::isfinite(l2)) {
        return n / std::sqrt(l2);
    }
    return fallback;
}

inline void AppendTriangleVertexExtra(HostTriangleMesh* mesh, bool writeTangents, const Vec4f& t0,
                                      const Vec4f& t1, const Vec4f& t2, bool writeUv1,
                                      const Vec2f& uv1_0, const Vec2f& uv1_1, const Vec2f& uv1_2,
                                      bool writeVcol, uint32_t c0, uint32_t c1, uint32_t c2) {
    if (mesh == nullptr ||
        (!writeTangents && !writeUv1 && !writeVcol && mesh->vertexExtra.empty())) {
        return;
    }
    TriVertexExtra defVe{};
    defVe.vcol0 = 0xFFFFFFFFu;
    defVe.vcol1 = 0xFFFFFFFFu;
    defVe.vcol2 = 0xFFFFFFFFu;
    if (mesh->vertexExtra.size() + 1u < mesh->geom.size()) {
        mesh->vertexExtra.resize(mesh->geom.size() - 1u, defVe);
    }
    TriVertexExtra ve = defVe;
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
    mesh->vertexExtra.push_back(ve);
}

inline void AppendTriangleTangents(HostTriangleMesh* mesh, bool writeTangents, const Vec4f& t0,
                                   const Vec4f& t1, const Vec4f& t2) {
    AppendTriangleVertexExtra(mesh, writeTangents, t0, t1, t2, false, Vec2f(0.0f), Vec2f(0.0f),
                              Vec2f(0.0f), false, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
}

inline void TransformTriangleMeshInPlace(HostTriangleMesh* mesh, const Mat4f& xform,
                                         bool reverseNormals = false) {
    if (mesh == nullptr) return;
    const Mat4f invXform = xform.Inverse();
    const size_t n = std::min(mesh->geom.size(), mesh->shading.size());
    const bool hasExtra = (mesh->vertexExtra.size() >= n);
    auto transformTangent = [&](Vec4f& t) {
        Vec3f tv = xform.TransformVector(Vec3f(t.x, t.y, t.z));
        float l2 = LengthSquared(tv);
        if (l2 > 1e-12f) {
            tv = tv / std::sqrt(l2);
            t.x = tv.x;
            t.y = tv.y;
            t.z = tv.z;
        }
    };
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
                transformTangent(ve.tangent0);
                transformTangent(ve.tangent1);
                transformTangent(ve.tangent2);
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
