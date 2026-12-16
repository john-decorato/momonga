#include "scene/loaders/obj_loader.hpp"

#include "core/io_utils.hpp"
#include "scene/loaders/loader_utils.hpp"
#include "scene/scene_geometry.hpp"

#define FASTFLOAT_CONSTEXPR_FEATURE_DETECT_H
#define FASTFLOAT_CONSTEXPR14 constexpr
#define FASTFLOAT_HAS_BIT_CAST 0
#define FASTFLOAT_HAS_IS_CONSTANT_EVALUATED 0
#define FASTFLOAT_IF_CONSTEXPR17(x) if (x)
#define FASTFLOAT_CONSTEXPR20
#define FASTFLOAT_IS_CONSTEXPR 0
#define FASTFLOAT_DETAIL_MUST_DEFINE_CONSTEXPR_VARIABLE 0
#define TINYOBJLOADER_IMPLEMENTATION
#include <tiny_obj_loader.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <unordered_map>
#include <vector>

namespace pbrt {
namespace {

struct ObjOpt {
    static float F(tinyobj::real_t x) { return static_cast<float>(x); }
    static Vec3f V(const tinyobj::real_t v[3]) { return Vec3f(F(v[0]), F(v[1]), F(v[2])); }
    static bool Uv(const tinyobj::texture_option_t& o) {
        return IsNonIdentityUvTransform(Vec2f(F(o.scale[0]), F(o.scale[1])),
                                        Vec2f(F(o.origin_offset[0]), F(o.origin_offset[1])));
    }
    static bool Mm(const tinyobj::texture_option_t& o) {
        return std::fabs(o.brightness) > 1e-5f || std::fabs(o.contrast - 1.0f) > 1e-5f;
    }
    static int32_t UvNode(ProceduralGraphBuilder& b, const tinyobj::texture_option_t& o) {
        if (!Uv(o)) return -1;
        return b.EmitUvTransform(b.EmitCoord(2u), Vec2f(F(o.scale[0]), F(o.scale[1])), 0.0f,
                                 Vec2f(F(o.origin_offset[0]), F(o.origin_offset[1])));
    }
    static uint64_t SmoothKey(int vi, uint32_t sg) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(vi)) << 32u) | sg;
    }
};

float SampleChannelAtPixel(const HostTexture& tex, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                           const tinyobj::texture_option_t& opt, bool alphaVaries) {
    const Vec4f c = SampleTextureAtPixel(tex, x, y, w, h);
    float raw = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
    if (opt.imfchan == 'r')
        raw = c.x;
    else if (opt.imfchan == 'g')
        raw = c.y;
    else if (opt.imfchan == 'b' || opt.imfchan == 'z')
        raw = c.z;
    else if (opt.imfchan == 'm' && alphaVaries)
        raw = c.w;
    return Clamp(ObjOpt::F(opt.brightness) + ObjOpt::F(opt.contrast) * raw, 0.0f, 1.0f);
}

int32_t BuildObjProcNode(ProceduralGraphBuilder& b, int32_t texId,
                         const tinyobj::texture_option_t& opt, bool alphaVaries, bool isScalar,
                         const Vec3f& tint) {
    uint32_t mode = isScalar ? 1u : 0u;
    if (opt.imfchan == 'r')
        mode = 1u;
    else if (opt.imfchan == 'g')
        mode = 2u;
    else if (opt.imfchan == 'b' || opt.imfchan == 'z')
        mode = 3u;
    else if (opt.imfchan == 'm')
        mode = alphaVaries ? 4u : 0u;
    else if (opt.imfchan == 'l')
        mode = 0u;

    int32_t node = b.EmitImage(texId, ObjOpt::UvNode(b, opt), mode, Vec3f(1.0f), 1.0f);
    if ((isScalar && mode == 0u) || (!isScalar && opt.imfchan == 'l')) {
        node = b.EmitMath(17u, node, -1, -1, Vec3f(0.0f), Vec3f(0.0f));
    }
    const float con = ObjOpt::F(opt.contrast), bri = ObjOpt::F(opt.brightness);
    if (std::fabs(con - 1.0f) > 1e-5f) {
        node = b.EmitMath(1u, node, -1, -1, Vec3f(0.0f), Vec3f(con), 0.0f, con);
    }
    if (std::fabs(bri) > 1e-5f) {
        node = b.EmitMath(0u, node, -1, -1, Vec3f(0.0f), Vec3f(bri), 0.0f, 1.0f);
    }
    if (isScalar) {
        node = b.EmitMath(7u, node, -1, -1, Vec3f(0.0f), Vec3f(0.0f), 0.0f, 1.0f);
        if (std::fabs(tint.x - 1.0f) > 1e-5f) {
            node = b.EmitMath(1u, node, -1, -1, Vec3f(0.0f), Vec3f(tint.x), 0.0f, tint.x);
        }
    } else if (std::fabs(tint.x - 1.0f) > 1e-4f || std::fabs(tint.y - 1.0f) > 1e-4f ||
               std::fabs(tint.z - 1.0f) > 1e-4f) {
        node = b.EmitMath(1u, node, -1, -1, Vec3f(0.0f), tint, 0.0f, 1.0f);
    }
    return node;
}

int32_t BakeScalarOrMappedTexture(int32_t texId, const tinyobj::texture_option_t& opt,
                                  bool alphaVaries, float nsScalar, bool convertNs,
                                  std::vector<HostTexture>* outTex) {
    if (texId < 0 || !outTex || static_cast<size_t>(texId) >= outTex->size()) {
        return convertNs ? -1 : texId;
    }
    if (!convertNs) {
        const bool customChan = (opt.imfchan == 'g' || opt.imfchan == 'b' || opt.imfchan == 'z' ||
                                 (opt.imfchan == 'm' && alphaVaries));
        if (!customChan && !ObjOpt::Mm(opt)) return texId;
    }
    const HostTexture& src = (*outTex)[static_cast<size_t>(texId)];
    if (src.width == 0u || src.height == 0u || src.udim.Active()) return convertNs ? -1 : texId;
    const float nsBase = std::max(0.0f, nsScalar);
    const TextureWrap w = opt.clamp ? TextureWrap::kClamp : TextureWrap::kRepeat;
    return AppendBakedLinearTexture(
        outTex, src.width, src.height, w, w, TextureFilter::kLinear, [&](uint32_t x, uint32_t y) {
            float v = SampleChannelAtPixel(src, x, y, src.width, src.height, opt, alphaVaries);
            if (convertNs) v = ShininessToRoughness(nsBase * v);
            return Vec4f(v, v, v, 1.0f);
        });
}

struct ObjMatDispInfo {
    uint32_t gpuMatId = 0u;
    std::string rawPath;
    tinyobj::texture_option_t opt{};
    bool hasProcedural = false;
};

struct ObjMaterialTable {
    uint32_t defaultMatId = 0u;
    std::vector<uint32_t> objToGpuMat;
    std::vector<Vec3f> matEmissions;
    std::vector<ObjMatDispInfo> dispJobs;
};

void ApplyObjMaterialDisplacement(SceneData* out, const ObjMatDispInfo& disp,
                                  const std::filesystem::path& baseDir) {
    if (!out || out->mesh.geom.empty()) return;
    const float scale =
        (std::fabs(disp.opt.bump_multiplier) > 1e-6f) ? ObjOpt::F(disp.opt.bump_multiplier) : 1.0f;
    const MaterialDisplacementDesc desc{
        disp.hasProcedural ? std::string{} : disp.rawPath, scale, 0.0f, false, false, true};
    std::vector<size_t> tris;
    tris.reserve(out->mesh.shading.size());
    for (size_t i = 0u; i < out->mesh.shading.size(); ++i) {
        if (out->mesh.shading[i].matId == disp.gpuMatId) tris.push_back(i);
    }
    DisplaceSceneMeshIndices(out, tris, [&](HostTriangleMesh* slice) {
        (void)ApplyMaterialDisplacementToMesh(slice, desc, baseDir, out, true, disp.gpuMatId);
    });
}

struct ObjMatTexIds {
    int32_t albedoTex = -1;
    int32_t specTex = -1;
    int32_t bumpTex = -1;
    int32_t normalTex = -1;
    int32_t nsRoughTex = -1;
    int32_t rawPrTex = -1;
    int32_t rawPmTex = -1;
    int32_t sheenTex = -1;
    int32_t emitTex = -1;
    int32_t alphaTex = -1;
    int32_t dispTex = -1;
};

bool ObjTexAlphaVaries(const SceneData& out, int32_t tid) {
    return tid >= 0 &&
           InspectTextureAlpha(out.textures[static_cast<size_t>(tid)], false).alphaVaries;
}

ObjMatTexIds LoadObjMaterialTextures(const tinyobj::material_t& m,
                                     const std::filesystem::path& baseDir,
                                     SceneTextureCache& texCache, SceneData* out) {
    auto loadTex = [&](const std::string& name, const tinyobj::texture_option_t& opt, bool srgb,
                       TextureMipMode mip = TextureMipMode::kStandard) -> int32_t {
        if (name.empty()) return -1;
        const TextureWrap w = opt.clamp ? TextureWrap::kClamp : TextureWrap::kRepeat;
        return LoadSceneTextureRelativeOrRaw(texCache, name, baseDir,
                                             ResolveTextureSRGB(opt.colorspace, srgb),
                                             &out->textures, w, w, TextureFilter::kLinear, mip);
    };

    ObjMatTexIds t{};
    t.albedoTex = loadTex(m.diffuse_texname, m.diffuse_texopt, true);
    t.specTex = loadTex(m.specular_texname, m.specular_texopt, true);
    const int32_t rawBumpTex = loadTex(m.bump_texname, m.bump_texopt, false);
    t.bumpTex =
        BakeScalarOrMappedTexture(rawBumpTex, m.bump_texopt, ObjTexAlphaVaries(*out, rawBumpTex),
                                  0.0f, false, &out->textures);
    t.normalTex = loadTex(m.normal_texname, m.normal_texopt, false, TextureMipMode::kNormalToksvig);
    const int32_t rawNsTex =
        loadTex(m.specular_highlight_texname, m.specular_highlight_texopt, false);
    t.nsRoughTex = (rawNsTex >= 0 && m.roughness_texname.empty())
                       ? BakeScalarOrMappedTexture(rawNsTex, m.specular_highlight_texopt,
                                                   ObjTexAlphaVaries(*out, rawNsTex),
                                                   ObjOpt::F(m.shininess), true, &out->textures)
                       : -1;
    t.rawPrTex = loadTex(m.roughness_texname, m.roughness_texopt, false);
    t.rawPmTex = loadTex(m.metallic_texname, m.metallic_texopt, false);
    t.sheenTex = loadTex(m.sheen_texname, m.sheen_texopt, true);
    t.emitTex = loadTex(m.emissive_texname, m.emissive_texopt, true);
    t.alphaTex = loadTex(m.alpha_texname, m.alpha_texopt, false);
    t.dispTex = loadTex(m.displacement_texname, m.displacement_texopt, false);
    return t;
}

void BuildObjBaseMaterial(const tinyobj::material_t& m, const ObjMatTexIds& t, const Vec3f& kd,
                          const Vec3f& ks, const Vec3f& tf, bool isGlass, bool hasPbr,
                          SceneData* out, GpuMaterial* gm, GpuMaterialExt* ext) {
    using O = ObjOpt;
    const float rough = (m.roughness > 0.0f)
                            ? Clamp(O::F(m.roughness), 0.02f, 1.0f)
                            : ShininessToRoughness(std::max(1.0f, O::F(m.shininess)));
    const float ior = (m.ior > 1.0f) ? O::F(m.ior) : 1.5f;

    if (isGlass) {
        *gm =
            MakeGlassMaterial((Luminance(tf) > 0.01f) ? tf : Vec3f(0.96f, 0.99f, 0.99f), ior,
                              (m.roughness > 0.005f) ? Clamp(O::F(m.roughness), 0.0f, 1.0f) : 0.0f);
    } else if (hasPbr) {
        *gm = MakePrincipledMaterial(kd, Clamp(O::F(m.metallic), 0.0f, 1.0f), rough, ior);
        if (t.specTex >= 0) {
            gm->specularTexId = t.specTex;
            gm->specular = (Luminance(ks) > 1e-4f) ? ks : Vec3f(1.0f);
        }
        if (m.sheen > 0.0f) gm->sheenColor = Vec3f(Clamp(O::F(m.sheen), 0.0f, 1.0f));
        if (m.clearcoat_thickness > 0.0f) {
            gm->clearcoat = Clamp(O::F(m.clearcoat_thickness), 0.0f, 1.0f);
            gm->clearcoatRoughness = Clamp(O::F(m.clearcoat_roughness), 0.01f, 1.0f);
        }
        if (m.anisotropy > 0.0f) {
            gm->roughnessV = Clamp(
                gm->roughness * (1.0f - 0.9f * Clamp(O::F(m.anisotropy), 0.0f, 1.0f)), 0.02f, 1.0f);
        }
        if (std::fabs(O::F(m.anisotropy_rotation)) > 1e-5f) {
            ext->anisotropyRotation = O::F(m.anisotropy_rotation) * 2.0f * kPi;
        }
    } else if (Luminance(ks) > 0.04f && m.shininess > 2.0f) {
        *gm = MakePlasticMaterial(kd, ks, rough, ior);
    } else {
        *gm = MakeMatteMaterial(kd, 0.0f);
    }

    gm->albedoTexId = t.albedoTex;
    gm->bumpTexId = t.bumpTex;
    BindNormalTextureWithFlags(gm, out->textures, t.normalTex);
    if (t.normalTex >= 0 &&
        (std::fabs(O::F(m.normal_texopt.bump_multiplier) - 1.0f) > 1e-5f || t.bumpTex < 0)) {
        gm->normalScale = std::max(0.0f, O::F(m.normal_texopt.bump_multiplier));
    } else if (t.bumpTex >= 0) {
        gm->normalScale = std::max(0.0f, O::F(m.bump_texopt.bump_multiplier));
    }
}

void BindObjRoughMetalAndSurfaceMaps(const tinyobj::material_t& m, const ObjMatTexIds& t,
                                     SceneData* out, ProceduralGraphBuilder& pb, GpuMaterial* gm,
                                     GpuMaterialExt* ext, HostProceduralMaterialBinding* procBind) {
    using O = ObjOpt;
    auto bindUvImg = [&](ProceduralChannel ch, int32_t tid, const tinyobj::texture_option_t& opt,
                         uint32_t mode, const Vec3f& fb) {
        BindProceduralChannel(procBind, ch, pb.EmitImage(tid, O::UvNode(pb, opt), mode, fb));
    };

    if (t.rawPrTex >= 0 || t.rawPmTex >= 0) {
        const HostTexture* prP =
            (t.rawPrTex >= 0) ? &out->textures[static_cast<size_t>(t.rawPrTex)] : nullptr;
        const HostTexture* pmP =
            (t.rawPmTex >= 0) ? &out->textures[static_cast<size_t>(t.rawPmTex)] : nullptr;
        const bool prA = ObjTexAlphaVaries(*out, t.rawPrTex);
        const bool pmA = ObjTexAlphaVaries(*out, t.rawPmTex);
        const float rMul = (m.roughness > 0.0f) ? Clamp(O::F(m.roughness), 0.02f, 1.0f) : 1.0f;
        const float mMul = (m.metallic > 0.0f) ? Clamp(O::F(m.metallic), 0.0f, 1.0f) : 1.0f;
        uint32_t w = 0u;
        uint32_t h = 0u;
        if (ComputeMaxTextureDimensions(prP, pmP, &w, &h)) {
            const TextureWrap rmW =
                ((prP && m.roughness_texopt.clamp) || (pmP && m.metallic_texopt.clamp))
                    ? TextureWrap::kClamp
                    : TextureWrap::kRepeat;
            gm->roughMetalTexId = AppendBakedLinearTexture(
                &out->textures, w, h, rmW, rmW, TextureFilter::kLinear,
                [&](uint32_t x, uint32_t y) {
                    const float rv =
                        prP ? SampleChannelAtPixel(*prP, x, y, w, h, m.roughness_texopt, prA)
                            : 1.0f;
                    const float mv =
                        pmP ? SampleChannelAtPixel(*pmP, x, y, w, h, m.metallic_texopt, pmA) : 1.0f;
                    return Vec4f(0.0f, rv, mv, 1.0f);
                });
            if (t.rawPrTex >= 0) gm->roughness = gm->roughnessV = rMul;
            if (t.rawPmTex >= 0) gm->metallic = mMul;
        }
        if (t.rawPrTex >= 0 && O::Uv(m.roughness_texopt)) {
            BindProceduralChannel(
                procBind, ProceduralChannel::kRoughness,
                BuildObjProcNode(pb, t.rawPrTex, m.roughness_texopt, prA, true, Vec3f(rMul)));
        }
        if (t.rawPmTex >= 0 && O::Uv(m.metallic_texopt)) {
            BindProceduralChannel(
                procBind, ProceduralChannel::kMetallic,
                BuildObjProcNode(pb, t.rawPmTex, m.metallic_texopt, pmA, true, Vec3f(mMul)));
        }
    } else if (t.nsRoughTex >= 0) {
        ext->roughnessUTexId = ext->roughnessVTexId = t.nsRoughTex;
        gm->roughness = gm->roughnessV = 1.0f;
        if (O::Uv(m.specular_highlight_texopt)) {
            bindUvImg(ProceduralChannel::kRoughness, t.nsRoughTex, m.specular_highlight_texopt, 2u,
                      Vec3f(1.0f));
        }
    }

    if (t.bumpTex >= 0 && O::Uv(m.bump_texopt)) {
        bindUvImg(ProceduralChannel::kBump, t.bumpTex, m.bump_texopt, 1u, Vec3f(0.0f));
        gm->bumpTexId = -1;
    }
    if (t.normalTex >= 0 && O::Uv(m.normal_texopt)) {
        bindUvImg(ProceduralChannel::kNormal, t.normalTex, m.normal_texopt, 5u, Vec3f(0, 0, 1));
        BindNormalTextureWithFlags(gm, out->textures, -1);
    }
}

void BindObjSheenEmitAlphaDisp(const tinyobj::material_t& m, const ObjMatTexIds& t, bool isGlass,
                               float dissolve, SceneData* out, ProceduralGraphBuilder& pb,
                               GpuMaterial* gm, GpuMaterialExt* ext,
                               HostProceduralMaterialBinding* procBind, Vec3f* ke) {
    using O = ObjOpt;
    if (t.sheenTex >= 0) {
        ext->sheenColorTexId = t.sheenTex;
        if (Luminance(gm->sheenColor) < 1e-4f) gm->sheenColor = Vec3f(1.0f);
        if (O::Uv(m.sheen_texopt) || O::Mm(m.sheen_texopt)) {
            BindProceduralChannel(procBind, ProceduralChannel::kSheen,
                                  BuildObjProcNode(pb, t.sheenTex, m.sheen_texopt,
                                                   ObjTexAlphaVaries(*out, t.sheenTex), false,
                                                   gm->sheenColor));
        }
    }

    bool procEmit = false;
    int32_t finalEmitTex = t.emitTex;
    if (t.emitTex >= 0) {
        if (Luminance(*ke) <= 1e-6f) *ke = Vec3f(1.0f);
        if (O::Uv(m.emissive_texopt) || O::Mm(m.emissive_texopt)) {
            BindProceduralChannel(procBind, ProceduralChannel::kEmission,
                                  BuildObjProcNode(pb, t.emitTex, m.emissive_texopt,
                                                   ObjTexAlphaVaries(*out, t.emitTex), false, *ke));
            finalEmitTex = -1;
            procEmit = true;
        }
    }
    if (t.emitTex >= 0 || Luminance(*ke) > 0.0f) {
        ApplyMaterialEmissionExt(gm, ext, procEmit ? Vec3f(1.0f) : *ke, 1.0f, finalEmitTex);
    }

    if (t.alphaTex >= 0) {
        const HostTexture& aH = out->textures[static_cast<size_t>(t.alphaTex)];
        const bool useA = (m.alpha_texopt.imfchan == 'm' || m.alpha_texopt.imfchan == '\0') &&
                          InspectTextureAlpha(aH, true).alphaVaries;
        const TextureAlphaInfo aScan = InspectTextureAlpha(aH, useA);
        BindProceduralChannel(
            procBind, ProceduralChannel::kOpacity,
            BuildObjProcNode(pb, t.alphaTex, m.alpha_texopt, useA, true, Vec3f(dissolve)));
        gm->opacity = dissolve;
        gm->flags |= (aScan.hasFractionalOpacity || dissolve < 0.999f) ? kMatFlagAlphaBlend
                                                                       : kMatFlagAlphaMask;
    } else if (!isGlass && dissolve < 0.999f) {
        gm->opacity = dissolve;
        gm->flags |= kMatFlagAlphaBlend;
    }

    if (t.dispTex >= 0 && !out->textures[static_cast<size_t>(t.dispTex)].udim.Active()) {
        BindProceduralChannel(procBind, ProceduralChannel::kDisplacement,
                              BuildObjProcNode(pb, t.dispTex, m.displacement_texopt,
                                               ObjTexAlphaVaries(*out, t.dispTex), true,
                                               Vec3f(1.0f)));
    }
}

ObjMaterialTable ConvertObjMaterials(const std::vector<tinyobj::material_t>& objMats,
                                     const std::filesystem::path& baseDir, SceneData* out) {
    using O = ObjOpt;
    SceneTextureCache texCache;
    ProceduralGraphBuilder pb(&out->proceduralNodes, &out->proceduralRampStops);
    ObjMaterialTable tbl{};
    tbl.matEmissions.assign(objMats.size(), Vec3f(0.0f));
    tbl.objToGpuMat.assign(objMats.size(), 0u);
    tbl.defaultMatId = out->AddMaterial(MakeMatteMaterial(Vec3f(0.73f)));

    for (size_t i = 0u; i < objMats.size(); ++i) {
        const tinyobj::material_t& m = objMats[i];
        Vec3f kd = O::V(m.diffuse);
        const Vec3f ks = O::V(m.specular);
        Vec3f ke = O::V(m.emission);
        const Vec3f tf = O::V(m.transmittance);

        const ObjMatTexIds t = LoadObjMaterialTextures(m, baseDir, texCache, out);
        if (t.albedoTex >= 0 && Luminance(kd) < 1e-4f) kd = Vec3f(1.0f);

        const float dissolve = Clamp(O::F(m.dissolve), 0.0f, 1.0f);
        const bool isGlass = (m.illum == 4 || m.illum == 6 || m.illum == 7 || m.illum == 9) ||
                             (std::fabs(O::F(m.ior) - 1.0f) > 1e-3f && Luminance(tf) > 1e-4f &&
                              (tf.x < 0.99f || tf.y < 0.99f || tf.z < 0.99f));
        const bool hasPbr = m.roughness > 0.0f || m.metallic > 0.0f || m.sheen > 0.0f ||
                            m.clearcoat_thickness > 0.0f || m.anisotropy > 0.0f ||
                            t.rawPrTex >= 0 || t.rawPmTex >= 0 || t.specTex >= 0 ||
                            t.sheenTex >= 0 || t.nsRoughTex >= 0;

        GpuMaterial gm{};
        GpuMaterialExt ext{};
        InitDefaultMaterialExt(&ext);
        BuildObjBaseMaterial(m, t, kd, ks, tf, isGlass, hasPbr, out, &gm, &ext);

        HostProceduralMaterialBinding procBind{};
        procBind.albedoReplace = true;
        procBind.bumpStrength = gm.normalScale;

        if (t.albedoTex >= 0) {
            const TextureAlphaInfo scan =
                InspectTextureAlpha(out->textures[static_cast<size_t>(t.albedoTex)], true);
            const char ch = m.diffuse_texopt.imfchan;
            if (O::Uv(m.diffuse_texopt) || O::Mm(m.diffuse_texopt) || ch == 'r' || ch == 'g' ||
                ch == 'b' || ch == 'l') {
                BindProceduralChannel(&procBind, ProceduralChannel::kAlbedo,
                                      BuildObjProcNode(pb, t.albedoTex, m.diffuse_texopt,
                                                       scan.alphaVaries, false, kd));
            }
            if (!isGlass && t.alphaTex < 0 && dissolve >= 0.999f && scan.alphaVaries) {
                gm.flags |= scan.hasFractionalOpacity ? kMatFlagAlphaBlend : kMatFlagAlphaMask;
            }
        }

        BindObjRoughMetalAndSurfaceMaps(m, t, out, pb, &gm, &ext, &procBind);
        BindObjSheenEmitAlphaDisp(m, t, isGlass, dissolve, out, pb, &gm, &ext, &procBind, &ke);

        const uint32_t gpuMatId = FinalizeSceneMaterial(out, gm, &ext, &procBind);
        tbl.objToGpuMat[i] = gpuMatId;
        tbl.matEmissions[i] = ke;
        if (t.dispTex >= 0) {
            tbl.dispJobs.push_back(
                ObjMatDispInfo{gpuMatId, m.displacement_texname, m.displacement_texopt,
                               !out->textures[static_cast<size_t>(t.dispTex)].udim.Active()});
        }
    }
    return tbl;
}

void EmitObjTriangles(const tinyobj::attrib_t& attrib, const std::vector<tinyobj::shape_t>& shapes,
                      const ObjMaterialTable& mats, SceneData* out) {
    using O = ObjOpt;
    const size_t numV = attrib.vertices.size() / 3u, numN = attrib.normals.size() / 3u;
    const size_t numUv = attrib.texcoords.size() / 2u, numCol = attrib.colors.size() / 3u;
    bool hasVcol = false;
    for (size_t v = 0u; v < numCol; ++v) {
        const Vec3f c = O::V(&attrib.colors[3u * v]);
        if (std::fabs(c.x - 1.0f) > 1e-4f || std::fabs(c.y - 1.0f) > 1e-4f ||
            std::fabs(c.z - 1.0f) > 1e-4f) {
            hasVcol = true;
            break;
        }
    }

    auto forEachTri = [&](auto&& fn) {
        for (const auto& shape : shapes) {
            size_t off = 0u;
            for (size_t f = 0u; f < shape.mesh.num_face_vertices.size(); ++f) {
                const size_t fv = static_cast<size_t>(shape.mesh.num_face_vertices[f]);
                if (fv == 3u && off + 3u <= shape.mesh.indices.size()) {
                    tinyobj::index_t idx[3]{};
                    Point3f v[3]{};
                    bool ok = true;
                    for (size_t c = 0u; c < 3u; ++c) {
                        idx[c] = shape.mesh.indices[off + c];
                        if (idx[c].vertex_index < 0 ||
                            static_cast<size_t>(idx[c].vertex_index) >= numV) {
                            ok = false;
                            break;
                        }
                        v[c] = Point3f(
                            O::V(&attrib.vertices[3u * static_cast<size_t>(idx[c].vertex_index)]));
                    }
                    if (ok) {
                        const uint32_t sg = (f < shape.mesh.smoothing_group_ids.size())
                                                ? shape.mesh.smoothing_group_ids[f]
                                                : 0u;
                        fn(shape, f, sg, idx, v);
                    }
                }
                off += fv;
            }
        }
    };

    std::unordered_map<uint64_t, Vec3f> smoothAccum;
    forEachTri([&](const tinyobj::shape_t&, size_t, uint32_t sg, const tinyobj::index_t idx[3],
                   const Point3f v[3]) {
        if (sg == 0u) return;
        const Vec3f areaN = Cross(v[1] - v[0], v[2] - v[0]);
        if (LengthSquared(areaN) <= kMinTriangleArea2Sq) return;
        for (size_t c = 0u; c < 3u; ++c) {
            if (idx[c].normal_index < 0 || static_cast<size_t>(idx[c].normal_index) >= numN) {
                smoothAccum[O::SmoothKey(idx[c].vertex_index, sg)] += areaN;
            }
        }
    });

    forEachTri([&](const tinyobj::shape_t& shape, size_t f, uint32_t sg,
                   const tinyobj::index_t idx[3], const Point3f v[3]) {
        Normal3f flatN;
        if (!ComputeTriangleGeomNormal(v[0], v[1], v[2], &flatN)) return;
        const int mi = (f < shape.mesh.material_ids.size()) ? shape.mesh.material_ids[f] : -1;
        const bool okMat = (mi >= 0 && static_cast<size_t>(mi) < mats.objToGpuMat.size());
        const uint32_t matId =
            okMat ? mats.objToGpuMat[static_cast<size_t>(mi)] : mats.defaultMatId;
        const Vec3f emit = okMat ? mats.matEmissions[static_cast<size_t>(mi)] : Vec3f(0.0f);

        Normal3f n[3];
        Vec2f uv[3];
        uint32_t vcol[3] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        for (size_t c = 0u; c < 3u; ++c) {
            if (idx[c].texcoord_index >= 0 && static_cast<size_t>(idx[c].texcoord_index) < numUv) {
                const size_t ti = static_cast<size_t>(idx[c].texcoord_index);
                uv[c] = Vec2f(O::F(attrib.texcoords[2u * ti]),
                              1.0f - O::F(attrib.texcoords[2u * ti + 1u]));
            } else {
                uv[c] = Vec2f(0.0f);
            }
            const size_t vi = static_cast<size_t>(idx[c].vertex_index);
            if (hasVcol && vi < numCol) {
                const Vec3f col = O::V(&attrib.colors[3u * vi]);
                vcol[c] = PackVertexColorRGBA8(col.x, col.y, col.z, 1.0f);
            }
            if (idx[c].normal_index >= 0 && static_cast<size_t>(idx[c].normal_index) < numN) {
                const Normal3f rn(
                    O::V(&attrib.normals[3u * static_cast<size_t>(idx[c].normal_index)]));
                n[c] = (LengthSquared(rn) > 1e-12f) ? Normalize(rn) : flatN;
            } else if (sg > 0u) {
                auto sit = smoothAccum.find(O::SmoothKey(idx[c].vertex_index, sg));
                n[c] = (sit != smoothAccum.end() && LengthSquared(sit->second) > 1e-16f)
                           ? Normal3f(Normalize(sit->second))
                           : flatN;
            } else {
                n[c] = flatN;
            }
        }
        const size_t prev = out->mesh.geom.size();
        AddTriangle(*out, v[0], v[1], v[2], n[0], n[1], n[2], uv[0], uv[1], uv[2], matId, emit);
        if (hasVcol && out->mesh.geom.size() > prev) {
            AppendTriangleVertexColors(&out->mesh, true, vcol[0], vcol[1], vcol[2]);
        }
    });
}

} // namespace

bool LoadObjScene(const std::string& path, SceneData* out) {
    if (!out) return false;
    const std::filesystem::path baseDir = std::filesystem::path(path).parent_path();

    tinyobj::ObjReaderConfig config;
    config.mtl_search_path = baseDir.string();
    config.triangulate = config.vertex_color = true;
    tinyobj::ObjReader reader;
    if (!reader.ParseFromFile(path, config)) {
        std::fprintf(stderr, "[OBJ] Failed to load %s: %s\n", path.c_str(), reader.Error().c_str());
        return false;
    }
    if (!reader.Warning().empty()) {
        std::fprintf(stderr, "[OBJ] Warning (%s): %s\n", path.c_str(), reader.Warning().c_str());
    }

    const ObjMaterialTable mats = ConvertObjMaterials(reader.GetMaterials(), baseDir, out);
    EmitObjTriangles(reader.GetAttrib(), reader.GetShapes(), mats, out);
    for (const ObjMatDispInfo& disp : mats.dispJobs)
        ApplyObjMaterialDisplacement(out, disp, baseDir);
    return !out->mesh.geom.empty();
}

} // namespace pbrt
