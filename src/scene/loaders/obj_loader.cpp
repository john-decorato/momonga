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
        return std::fabs(o.origin_offset[0]) > 1e-5f || std::fabs(o.origin_offset[1]) > 1e-5f ||
               std::fabs(o.scale[0] - 1.0f) > 1e-5f || std::fabs(o.scale[1] - 1.0f) > 1e-5f;
    }
    static bool Mm(const tinyobj::texture_option_t& o) {
        return std::fabs(o.brightness) > 1e-5f || std::fabs(o.contrast - 1.0f) > 1e-5f;
    }
    static bool IsSRGB(const tinyobj::texture_option_t& o, bool def) {
        const std::string cs = ToLowerAscii(TrimAscii(o.colorspace));
        if (cs == "srgb" || cs == "srgb_texture") return true;
        if (cs == "linear" || cs == "raw" || cs == "lin_rec709" || cs == "none") return false;
        return def;
    }
    static int32_t UvNode(ProceduralGraphBuilder& b, const tinyobj::texture_option_t& o) {
        if (!Uv(o)) return -1;
        return b.AddUvTransform(b.EmitCoord(2u), Vec2f(F(o.scale[0]), F(o.scale[1])), 0.0f,
                                Vec2f(F(o.origin_offset[0]), F(o.origin_offset[1])));
    }
    static uint64_t SmoothKey(int vi, uint32_t sg) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(vi)) << 32u) | sg;
    }
};

struct AlphaScanResult {
    bool alphaVaries = false;
    bool hasFractionalOpacity = false;
};

AlphaScanResult InspectTextureAlpha(const HostTexture& tex, bool useAlpha) {
    AlphaScanResult res{};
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

float SampleChannelAtPixel(const HostTexture& tex, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                           const tinyobj::texture_option_t& opt, bool alphaVaries) {
    const Vec4f c =
        (tex.width == w && tex.height == h)
            ? tex.FetchLinearTexel(x, y)
            : tex.SampleBilinear(Vec2f((static_cast<float>(x) + 0.5f) / static_cast<float>(w),
                                       (static_cast<float>(y) + 0.5f) / static_cast<float>(h)),
                                 Vec4f(1.0f, 1.0f, 1.0f, 1.0f));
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

    int32_t node = b.AddImage(texId, ObjOpt::UvNode(b, opt), mode, Vec3f(1.0f), 1.0f);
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

template <typename PixelFn>
int32_t BakeLinearTexture(uint32_t w, uint32_t h, bool clamp, std::vector<HostTexture>* outTex,
                          PixelFn&& evalPixel) {
    if (!outTex || w == 0u || h == 0u) return -1;
    HostTexture tex;
    tex.width = w;
    tex.height = h;
    tex.wrap = tex.wrapV = clamp ? TextureWrap::kClamp : TextureWrap::kRepeat;
    tex.filter = TextureFilter::kLinear;
    tex.rgbaLinear.resize(static_cast<size_t>(w) * h * 4u);
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const Vec4f px = evalPixel(x, y);
            const size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
            tex.rgbaLinear[idx] = px.x;
            tex.rgbaLinear[idx + 1u] = px.y;
            tex.rgbaLinear[idx + 2u] = px.z;
            tex.rgbaLinear[idx + 3u] = px.w;
        }
    }
    const int32_t id = static_cast<int32_t>(outTex->size());
    outTex->push_back(std::move(tex));
    return id;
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
    return BakeLinearTexture(src.width, src.height, opt.clamp, outTex, [&](uint32_t x, uint32_t y) {
        float v = SampleChannelAtPixel(src, x, y, src.width, src.height, opt, alphaVaries);
        if (convertNs) v = Clamp(std::sqrt(2.0f / (nsBase * v + 2.0f)), 0.02f, 1.0f);
        return Vec4f(v, v, v, 1.0f);
    });
}

struct ObjMatDispInfo {
    uint32_t gpuMatId = 0u;
    std::string rawPath;
    tinyobj::texture_option_t opt{};
    bool hasProcedural = false;
};

void ApplyObjMaterialDisplacement(SceneData* out, const ObjMatDispInfo& disp,
                                  const std::filesystem::path& baseDir) {
    if (!out || out->mesh.geom.empty()) return;
    DisplacementOptions dOpts{};
    dOpts.scale =
        (std::fabs(disp.opt.bump_multiplier) > 1e-6f) ? ObjOpt::F(disp.opt.bump_multiplier) : 1.0f;
    dOpts.midlevel = 0.0f;
    dOpts.recomputeNormals = true;

    std::vector<size_t> tris;
    tris.reserve(out->mesh.shading.size());
    for (size_t i = 0u; i < out->mesh.shading.size(); ++i) {
        if (out->mesh.shading[i].matId == disp.gpuMatId) tris.push_back(i);
    }
    if (tris.empty()) return;

    HostTriangleMesh slice;
    slice.geom.reserve(tris.size());
    slice.shading.reserve(tris.size());
    for (size_t idx : tris) {
        slice.geom.push_back(out->mesh.geom[idx]);
        slice.shading.push_back(out->mesh.shading[idx]);
    }
    if (disp.hasProcedural) {
        DisplaceMeshProcedural(&slice, *out, dOpts, disp.gpuMatId);
        for (auto& pb : out->proceduralBindings) {
            if (pb.matId == disp.gpuMatId) pb.displacementApplied = true;
        }
    } else {
        MaterialDisplacementDesc desc{disp.rawPath, dOpts.scale, dOpts.midlevel,
                                      false,        false,       true};
        (void)ApplyDisplacementBinding(&slice, desc, baseDir, true);
    }
    for (size_t k = 0u; k < tris.size(); ++k) {
        const size_t ti = tris[k];
        out->mesh.geom[ti] = slice.geom[k];
        out->mesh.shading[ti] = slice.shading[k];
        const int32_t lid = out->mesh.shading[ti].lightId;
        if (lid >= 0 && static_cast<size_t>(lid) < out->areaLights.size()) {
            GpuAreaLight& al = out->areaLights[static_cast<size_t>(lid)];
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

    using O = ObjOpt;
    const tinyobj::attrib_t& attrib = reader.GetAttrib();
    const auto& shapes = reader.GetShapes();
    const auto& objMats = reader.GetMaterials();

    SceneTextureCache texCache;
    ProceduralGraphBuilder pb(&out->proceduralNodes, &out->proceduralRampStops);
    std::vector<Vec3f> matEmissions(objMats.size(), Vec3f(0.0f));
    std::vector<uint32_t> objToGpuMat(objMats.size(), 0u);
    std::vector<ObjMatDispInfo> dispJobs;
    const uint32_t defaultMatId = out->AddMaterial(MakeMatteMaterial(Vec3f(0.73f)));

    auto texAt = [&](int32_t id) -> const HostTexture& {
        return out->textures[static_cast<size_t>(id)];
    };
    auto loadTex = [&](const std::string& name, const tinyobj::texture_option_t& opt, bool srgb,
                       TextureMipMode mip = TextureMipMode::kStandard) -> int32_t {
        if (name.empty()) return -1;
        const TextureWrap w = opt.clamp ? TextureWrap::kClamp : TextureWrap::kRepeat;
        return LoadSceneTextureRelativeOrRaw(texCache, name, baseDir, O::IsSRGB(opt, srgb),
                                             &out->textures, w, w, TextureFilter::kLinear, mip);
    };
    auto alphaVar = [&](int32_t tid) {
        return tid >= 0 && InspectTextureAlpha(texAt(tid), false).alphaVaries;
    };

    for (size_t i = 0u; i < objMats.size(); ++i) {
        const tinyobj::material_t& m = objMats[i];
        Vec3f kd = O::V(m.diffuse), ks = O::V(m.specular), ke = O::V(m.emission),
              tf = O::V(m.transmittance);

        const int32_t albedoTex = loadTex(m.diffuse_texname, m.diffuse_texopt, true);
        if (albedoTex >= 0 && Luminance(kd) < 1e-4f) kd = Vec3f(1.0f);
        const int32_t specTex = loadTex(m.specular_texname, m.specular_texopt, true);
        const int32_t rawBumpTex = loadTex(m.bump_texname, m.bump_texopt, false);
        const int32_t bumpTex = BakeScalarOrMappedTexture(
            rawBumpTex, m.bump_texopt, alphaVar(rawBumpTex), 0.0f, false, &out->textures);
        const int32_t normalTex =
            loadTex(m.normal_texname, m.normal_texopt, false, TextureMipMode::kNormalToksvig);
        const int32_t rawNsTex =
            loadTex(m.specular_highlight_texname, m.specular_highlight_texopt, false);
        const int32_t nsRoughTex =
            (rawNsTex >= 0 && m.roughness_texname.empty())
                ? BakeScalarOrMappedTexture(rawNsTex, m.specular_highlight_texopt,
                                            alphaVar(rawNsTex), O::F(m.shininess), true,
                                            &out->textures)
                : -1;
        const int32_t rawPrTex = loadTex(m.roughness_texname, m.roughness_texopt, false);
        const int32_t rawPmTex = loadTex(m.metallic_texname, m.metallic_texopt, false);
        const int32_t sheenTex = loadTex(m.sheen_texname, m.sheen_texopt, true);
        const int32_t emitTex = loadTex(m.emissive_texname, m.emissive_texopt, true);
        const int32_t alphaTex = loadTex(m.alpha_texname, m.alpha_texopt, false);
        const int32_t dispTex = loadTex(m.displacement_texname, m.displacement_texopt, false);

        const float rough =
            (m.roughness > 0.0f)
                ? Clamp(O::F(m.roughness), 0.02f, 1.0f)
                : Clamp(std::sqrt(2.0f / (std::max(1.0f, O::F(m.shininess)) + 2.0f)), 0.02f, 1.0f);
        const float ior = (m.ior > 1.0f) ? O::F(m.ior) : 1.5f;
        const float dissolve = Clamp(O::F(m.dissolve), 0.0f, 1.0f);
        const bool isGlass = (m.illum == 4 || m.illum == 6 || m.illum == 7 || m.illum == 9) ||
                             (std::fabs(O::F(m.ior) - 1.0f) > 1e-3f && Luminance(tf) > 1e-4f &&
                              (tf.x < 0.99f || tf.y < 0.99f || tf.z < 0.99f));
        const bool hasPbr = m.roughness > 0.0f || m.metallic > 0.0f || m.sheen > 0.0f ||
                            m.clearcoat_thickness > 0.0f || m.anisotropy > 0.0f || rawPrTex >= 0 ||
                            rawPmTex >= 0 || specTex >= 0 || sheenTex >= 0 || nsRoughTex >= 0;

        GpuMaterial gm{};
        GpuMaterialExt ext{};
        InitDefaultMaterialExt(&ext);
        bool hasExt = false;

        if (isGlass) {
            gm = MakeGlassMaterial((Luminance(tf) > 0.01f) ? tf : Vec3f(0.96f, 0.99f, 0.99f), ior,
                                   (m.roughness > 0.005f) ? Clamp(O::F(m.roughness), 0.0f, 1.0f)
                                                          : 0.0f);
        } else if (hasPbr) {
            gm = MakePrincipledMaterial(kd, Clamp(O::F(m.metallic), 0.0f, 1.0f), rough, ior);
            if (specTex >= 0) {
                gm.specularTexId = specTex;
                gm.specular = (Luminance(ks) > 1e-4f) ? ks : Vec3f(1.0f);
            }
            if (m.sheen > 0.0f) gm.sheenColor = Vec3f(Clamp(O::F(m.sheen), 0.0f, 1.0f));
            if (m.clearcoat_thickness > 0.0f) {
                gm.clearcoat = Clamp(O::F(m.clearcoat_thickness), 0.0f, 1.0f);
                gm.clearcoatRoughness = Clamp(O::F(m.clearcoat_roughness), 0.01f, 1.0f);
            }
            if (m.anisotropy > 0.0f) {
                gm.roughnessV =
                    Clamp(gm.roughness * (1.0f - 0.9f * Clamp(O::F(m.anisotropy), 0.0f, 1.0f)),
                          0.02f, 1.0f);
            }
            if (std::fabs(O::F(m.anisotropy_rotation)) > 1e-5f) {
                ext.anisotropyRotation = O::F(m.anisotropy_rotation) * 2.0f * kPi;
                hasExt = true;
            }
        } else if (Luminance(ks) > 0.04f && m.shininess > 2.0f) {
            gm = MakePlasticMaterial(kd, ks, rough, ior);
        } else {
            gm = MakeMatteMaterial(kd, 0.0f);
        }

        gm.albedoTexId = albedoTex;
        gm.bumpTexId = bumpTex;
        gm.normalTexId = normalTex;
        if (normalTex >= 0 && IsTwoChannelNormalTexture(out->textures, normalTex)) {
            gm.flags |= kMatFlagNormalTwoChannel;
        }
        if (normalTex >= 0 &&
            (std::fabs(O::F(m.normal_texopt.bump_multiplier) - 1.0f) > 1e-5f || bumpTex < 0)) {
            gm.normalScale = std::max(0.0f, O::F(m.normal_texopt.bump_multiplier));
        } else if (bumpTex >= 0) {
            gm.normalScale = std::max(0.0f, O::F(m.bump_texopt.bump_multiplier));
        }

        HostProceduralMaterialBinding procBind{};
        procBind.albedoReplace = true;
        procBind.bumpStrength = gm.normalScale;
        bool hasProc = false;
        auto bind = [&](ProceduralChannel ch, int32_t node) {
            procBind.channelNode[static_cast<size_t>(ch)] = node;
            hasProc = true;
        };
        auto bindUvImg = [&](ProceduralChannel ch, int32_t tid,
                             const tinyobj::texture_option_t& opt, uint32_t mode, const Vec3f& fb) {
            bind(ch, pb.AddImage(tid, O::UvNode(pb, opt), mode, fb, 1.0f));
        };

        if (albedoTex >= 0) {
            const AlphaScanResult scan = InspectTextureAlpha(texAt(albedoTex), true);
            const char ch = m.diffuse_texopt.imfchan;
            if (O::Uv(m.diffuse_texopt) || O::Mm(m.diffuse_texopt) || ch == 'r' || ch == 'g' ||
                ch == 'b' || ch == 'l') {
                bind(ProceduralChannel::kAlbedo, BuildObjProcNode(pb, albedoTex, m.diffuse_texopt,
                                                                  scan.alphaVaries, false, kd));
            }
            if (!isGlass && alphaTex < 0 && dissolve >= 0.999f && scan.alphaVaries) {
                gm.flags |= scan.hasFractionalOpacity ? kMatFlagAlphaBlend : kMatFlagAlphaMask;
            }
        }

        if (rawPrTex >= 0 || rawPmTex >= 0) {
            const HostTexture* prP = (rawPrTex >= 0) ? &texAt(rawPrTex) : nullptr;
            const HostTexture* pmP = (rawPmTex >= 0) ? &texAt(rawPmTex) : nullptr;
            const bool prA = alphaVar(rawPrTex), pmA = alphaVar(rawPmTex);
            const float rMul = (m.roughness > 0.0f) ? Clamp(O::F(m.roughness), 0.02f, 1.0f) : 1.0f;
            const float mMul = (m.metallic > 0.0f) ? Clamp(O::F(m.metallic), 0.0f, 1.0f) : 1.0f;
            uint32_t w = 0u, h = 0u;
            for (const HostTexture* t : {prP, pmP}) {
                if (t && !t->udim.Active()) {
                    w = std::max(w, t->width);
                    h = std::max(h, t->height);
                }
            }
            const bool rmClamp =
                (prP && m.roughness_texopt.clamp) || (pmP && m.metallic_texopt.clamp);
            if (const int32_t rm = BakeLinearTexture(
                    w, h, rmClamp, &out->textures,
                    [&](uint32_t x, uint32_t y) {
                        const float rv =
                            prP ? SampleChannelAtPixel(*prP, x, y, w, h, m.roughness_texopt, prA)
                                : 1.0f;
                        const float mv =
                            pmP ? SampleChannelAtPixel(*pmP, x, y, w, h, m.metallic_texopt, pmA)
                                : 1.0f;
                        return Vec4f(0.0f, rv, mv, 1.0f);
                    });
                rm >= 0) {
                gm.roughMetalTexId = rm;
                if (rawPrTex >= 0) gm.roughness = gm.roughnessV = rMul;
                if (rawPmTex >= 0) gm.metallic = mMul;
            }
            if (rawPrTex >= 0 && O::Uv(m.roughness_texopt)) {
                bind(ProceduralChannel::kRoughness,
                     BuildObjProcNode(pb, rawPrTex, m.roughness_texopt, prA, true, Vec3f(rMul)));
            }
            if (rawPmTex >= 0 && O::Uv(m.metallic_texopt)) {
                bind(ProceduralChannel::kMetallic,
                     BuildObjProcNode(pb, rawPmTex, m.metallic_texopt, pmA, true, Vec3f(mMul)));
            }
        } else if (nsRoughTex >= 0) {
            ext.roughnessUTexId = ext.roughnessVTexId = nsRoughTex;
            hasExt = true;
            gm.roughness = gm.roughnessV = 1.0f;
            if (O::Uv(m.specular_highlight_texopt)) {
                bindUvImg(ProceduralChannel::kRoughness, nsRoughTex, m.specular_highlight_texopt,
                          2u, Vec3f(1.0f));
            }
        }

        if (bumpTex >= 0 && O::Uv(m.bump_texopt)) {
            bindUvImg(ProceduralChannel::kBump, bumpTex, m.bump_texopt, 1u, Vec3f(0.0f));
            gm.bumpTexId = -1;
        }
        if (normalTex >= 0 && O::Uv(m.normal_texopt)) {
            bindUvImg(ProceduralChannel::kNormal, normalTex, m.normal_texopt, 5u, Vec3f(0, 0, 1));
            gm.normalTexId = -1;
            gm.flags &= ~kMatFlagNormalTwoChannel;
        }

        if (sheenTex >= 0) {
            ext.sheenColorTexId = sheenTex;
            gm.flags |= kMatFlagSheenTex;
            hasExt = true;
            if (Luminance(gm.sheenColor) < 1e-4f) gm.sheenColor = Vec3f(1.0f);
            if (O::Uv(m.sheen_texopt) || O::Mm(m.sheen_texopt)) {
                bind(ProceduralChannel::kSheen,
                     BuildObjProcNode(pb, sheenTex, m.sheen_texopt, alphaVar(sheenTex), false,
                                      gm.sheenColor));
            }
        }

        bool procEmit = false;
        if (emitTex >= 0) {
            gm.emissiveTexId = emitTex;
            if (Luminance(ke) <= 1e-6f) ke = Vec3f(1.0f);
            if (O::Uv(m.emissive_texopt) || O::Mm(m.emissive_texopt)) {
                bind(ProceduralChannel::kEmission, BuildObjProcNode(pb, emitTex, m.emissive_texopt,
                                                                    alphaVar(emitTex), false, ke));
                gm.emissiveTexId = -1;
                procEmit = true;
            }
        }
        if (emitTex >= 0 || Luminance(ke) > 0.0f) {
            ext.emissionColor = procEmit ? Vec3f(1.0f) : ke;
            ext.emissionScale = 1.0f;
            hasExt = true;
        }

        if (alphaTex >= 0) {
            const HostTexture& aH = texAt(alphaTex);
            const bool useA = (m.alpha_texopt.imfchan == 'm' || m.alpha_texopt.imfchan == '\0') &&
                              InspectTextureAlpha(aH, true).alphaVaries;
            const AlphaScanResult aScan = InspectTextureAlpha(aH, useA);
            bind(ProceduralChannel::kOpacity,
                 BuildObjProcNode(pb, alphaTex, m.alpha_texopt, useA, true, Vec3f(dissolve)));
            gm.opacity = dissolve;
            gm.flags |= (aScan.hasFractionalOpacity || dissolve < 0.999f) ? kMatFlagAlphaBlend
                                                                          : kMatFlagAlphaMask;
        } else if (!isGlass && dissolve < 0.999f) {
            gm.opacity = dissolve;
            gm.flags |= kMatFlagAlphaBlend;
        }

        if (dispTex >= 0 && !texAt(dispTex).udim.Active()) {
            bind(ProceduralChannel::kDisplacement,
                 BuildObjProcNode(pb, dispTex, m.displacement_texopt, alphaVar(dispTex), true,
                                  Vec3f(1.0f)));
        }

        if (hasProc) gm.flags |= kMatFlagProcedural;
        if (hasExt) gm.flags |= kMatFlagHasExt;

        const uint32_t gpuMatId = out->AddMaterial(gm, hasExt ? &ext : nullptr);
        objToGpuMat[i] = gpuMatId;
        matEmissions[i] = ke;
        if (hasProc) {
            procBind.matId = gpuMatId;
            out->proceduralBindings.push_back(procBind);
        }
        if (dispTex >= 0) {
            dispJobs.push_back(ObjMatDispInfo{gpuMatId, m.displacement_texname,
                                              m.displacement_texopt,
                                              !texAt(dispTex).udim.Active()});
        }
    }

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
        const bool okMat = (mi >= 0 && static_cast<size_t>(mi) < objToGpuMat.size());
        const uint32_t matId = okMat ? objToGpuMat[static_cast<size_t>(mi)] : defaultMatId;
        const Vec3f emit = okMat ? matEmissions[static_cast<size_t>(mi)] : Vec3f(0.0f);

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
            AppendTriangleVertexExtra(&out->mesh, false, Vec4f(), Vec4f(), Vec4f(), false, Vec2f(),
                                      Vec2f(), Vec2f(), true, vcol[0], vcol[1], vcol[2]);
        }
    });

    for (const ObjMatDispInfo& disp : dispJobs)
        ApplyObjMaterialDisplacement(out, disp, baseDir);
    return !out->mesh.geom.empty();
}

} // namespace pbrt
