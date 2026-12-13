#include "scene/loaders/fbx_loader.hpp"

#include "core/io_utils.hpp"
#include "scene/loaders/loader_utils.hpp"
#include "scene/scene_geometry.hpp"

#include <ufbx.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace pbrt {
namespace {

struct U {
    static float F(ufbx_real v) { return static_cast<float>(v); }
    static std::string Str(ufbx_string s) {
        return (s.data && s.length) ? std::string(s.data, s.length) : std::string();
    }
    static Vec3f V3(ufbx_vec3 v) { return Vec3f(F(v.x), F(v.y), F(v.z)); }
    static Vec2f V2(ufbx_vec2 v) { return Vec2f(F(v.x), F(v.y)); }
    static Vec3f Vert3(const ufbx_vertex_vec3& a, uint32_t i) {
        return V3(ufbx_get_vertex_vec3(&a, i));
    }
    static Mat4f Mat(const ufbx_matrix& m) {
        Mat4f out;
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 3; ++r)
                out(r, c) = F(m.v[c * 3 + r]);
        return out;
    }
    static Vec3f Axis(ufbx_coordinate_axis ax) {
        static constexpr Vec3f kAx[6] = {{1, 0, 0},  {-1, 0, 0}, {0, 1, 0},
                                         {0, -1, 0}, {0, 0, 1},  {0, 0, -1}};
        const int i = static_cast<int>(ax);
        return (i >= 0 && i < 6) ? kAx[i] : Vec3f(0.0f);
    }
    static const ufbx_texture* Tex(const ufbx_material_map& m) {
        return (m.texture_enabled && m.texture) ? m.texture : nullptr;
    }
    static float Real(const ufbx_material_map& m, float def, float lo = 0.0f, float hi = 1.0f) {
        return m.has_value ? Clamp(F(m.value_real), lo, hi) : def;
    }
    static const ufbx_texture* Unwrap(const ufbx_texture* t) {
        for (int d = 0; d < 8 && t; ++d) {
            if (t->type == UFBX_TEXTURE_FILE) return t;
            if (t->type == UFBX_TEXTURE_SHADER && t->shader && t->shader->main_texture)
                t = t->shader->main_texture;
            else if (t->type == UFBX_TEXTURE_LAYERED && t->layers.count &&
                     t->layers.data[t->layers.count - 1u].texture &&
                     t->layers.data[t->layers.count - 1u].texture != t)
                t = t->layers.data[t->layers.count - 1u].texture;
            else if (t->file_textures.count && t->file_textures.data[0])
                return t->file_textures.data[0];
            else
                break;
        }
        return t;
    }
};

struct FbxTexLoader {
    const ufbx_scene* scene = nullptr;
    std::filesystem::path baseDir;
    SceneTextureCache* cache = nullptr;
    std::vector<HostTexture>* outTex = nullptr;

    int32_t Load(const ufbx_texture* raw, bool srgb = false,
                 TextureMipMode mip = TextureMipMode::kStandard) const {
        const ufbx_texture* tex = U::Unwrap(raw);
        if (!scene || !tex || !cache || !outTex) return -1;
        const TextureWrap wU =
            (tex->wrap_u == UFBX_WRAP_CLAMP) ? TextureWrap::kClamp : TextureWrap::kRepeat;
        const TextureWrap wV =
            (tex->wrap_v == UFBX_WRAP_CLAMP) ? TextureWrap::kClamp : TextureWrap::kRepeat;
        const ufbx_texture_file* tf =
            (tex->has_file && tex->file_index < scene->texture_files.count)
                ? &scene->texture_files.data[tex->file_index]
                : nullptr;
        const ufbx_blob b = (tex->content.data && tex->content.size)
                                ? tex->content
                                : (tf ? tf->content : ufbx_blob{});
        if (b.data && b.size)
            if (const int32_t id =
                    cache->LoadFromMemory(static_cast<const uint8_t*>(b.data), b.size, srgb, outTex,
                                          wU, wV, TextureFilter::kLinear, mip);
                id >= 0)
                return id;
        for (const ufbx_string& s :
             {tex->relative_filename, tex->filename, tex->absolute_filename,
              tf ? tf->relative_filename : ufbx_string{}, tf ? tf->filename : ufbx_string{},
              tf ? tf->absolute_filename : ufbx_string{}})
            if (const std::string p = U::Str(s); !p.empty())
                if (const int32_t id = LoadSceneTextureRelativeOrRaw(
                        *cache, p, baseDir, srgb, outTex, wU, wV, TextureFilter::kLinear, mip);
                    id >= 0)
                    return id;
        return -1;
    }
    int32_t Map(const ufbx_material_map& m, bool srgb = false,
                TextureMipMode mip = TextureMipMode::kStandard) const {
        return Load(U::Tex(m), srgb, mip);
    }
    int32_t Pair(const ufbx_material_map& a, const ufbx_material_map& b, bool srgb = false,
                 TextureMipMode mip = TextureMipMode::kStandard) const {
        return Load(U::Tex(a) ? U::Tex(a) : U::Tex(b), srgb, mip);
    }
    Vec3f ColorPair(const ufbx_material_map& pbrC, const ufbx_material_map& fbxC,
                    const ufbx_material_map& pbrF, const ufbx_material_map& fbxF, const Vec3f& defC,
                    bool clampFac, int32_t* outId, const ufbx_texture** outRaw = nullptr,
                    float* outFac = nullptr) const {
        const auto& c = (pbrC.has_value || pbrC.texture) ? pbrC : fbxC;
        const auto& f = pbrF.has_value ? pbrF : fbxF;
        const float fac = f.has_value ? U::F(f.value_real) : 1.0f;
        const ufbx_texture* raw = U::Tex(c) ? U::Tex(c) : U::Tex(fbxC);
        if (outRaw) *outRaw = raw;
        if (outFac) *outFac = fac;
        if (outId) *outId = Load(raw, true);
        return (c.has_value ? U::V3(c.value_vec3) : defC) * (clampFac ? std::max(0.0f, fac) : fac);
    }
    int32_t PackRoughMetal(int32_t rawR, bool rIsGloss, int32_t rawM) const {
        const HostTexture* rTex = rawR >= 0 ? &(*outTex)[static_cast<size_t>(rawR)] : nullptr;
        const HostTexture* mTex = rawM >= 0 ? &(*outTex)[static_cast<size_t>(rawM)] : nullptr;
        uint32_t w = 0u, h = 0u;
        for (const HostTexture* t : {rTex, mTex})
            if (t && !t->udim.Active()) {
                w = std::max(w, t->width);
                h = std::max(h, t->height);
            }
        if (!w || !h) return -1;
        HostTexture p;
        p.width = w;
        p.height = h;
        p.wrap = p.wrapV = TextureWrap::kRepeat;
        p.filter = TextureFilter::kLinear;
        p.rgbaLinear.resize(static_cast<size_t>(w) * h * 4u);
        auto sample = [&](const HostTexture& t, uint32_t x, uint32_t y) {
            return (t.width == w && t.height == h)
                       ? t.FetchLinearTexel(x, y)
                       : t.SampleBilinear(
                             Vec2f((static_cast<float>(x) + 0.5f) / static_cast<float>(w),
                                   (static_cast<float>(y) + 0.5f) / static_cast<float>(h)),
                             Vec4f(1, 1, 1, 1));
        };
        for (uint32_t y = 0u; y < h; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                const float g = rTex ? Clamp(sample(*rTex, x, y).y, 0.0f, 1.0f) : 1.0f;
                float* dst = &p.rgbaLinear[(static_cast<size_t>(y) * w + x) * 4u];
                dst[0] = 0.0f;
                dst[1] = (rTex && rIsGloss) ? (1.0f - g) : g;
                dst[2] = mTex ? Clamp(sample(*mTex, x, y).z, 0.0f, 1.0f) : 1.0f;
                dst[3] = 1.0f;
            }
        }
        outTex->push_back(std::move(p));
        return static_cast<int32_t>(outTex->size() - 1u);
    }
};

struct FbxMatRecord {
    uint32_t gpuMatId = 0u;
    Vec3f emission{0.0f};
    bool isEmissive = false;
    bool alphaTested = false;
    std::string secondaryUvSetName;
};

FbxMatRecord ConvertUfbxMaterial(const FbxTexLoader& tl, const ufbx_material* m,
                                 ProceduralGraphBuilder& pb, SceneData* out) {
    FbxMatRecord rec{};
    if (!m || !out) return rec;
    const auto& pbr = m->pbr;
    const auto& fbx = m->fbx;

    int32_t albedoTex = -1;
    const ufbx_texture* baseTexObj = nullptr;
    Vec3f baseCol = tl.ColorPair(pbr.base_color, fbx.diffuse_color, pbr.base_factor,
                                 fbx.diffuse_factor, Vec3f(0.73f), false, &albedoTex, &baseTexObj);
    if (albedoTex >= 0 && Luminance(baseCol) < 1e-4f) baseCol = Vec3f(1.0f);
    if (const ufbx_texture* ft = U::Unwrap(baseTexObj); ft && ft->uv_set.length)
        rec.secondaryUvSetName = U::Str(ft->uv_set);

    const bool usePbrR = (pbr.roughness.has_value || pbr.roughness.texture);
    const bool useGloss = !usePbrR && (pbr.glossiness.has_value || pbr.glossiness.texture);
    const bool roughIsGloss = useGloss || m->features.roughness_as_glossiness.enabled;
    const ufbx_material_map& rMap = useGloss ? pbr.glossiness : pbr.roughness;
    const bool hasRVal = (usePbrR || useGloss) && rMap.has_value;
    float rough = 0.4f;
    if (hasRVal)
        rough = roughIsGloss ? (1.0f - U::F(rMap.value_real)) : U::F(rMap.value_real);
    else if (usePbrR)
        rough = 1.0f;
    else if (!useGloss && fbx.specular_exponent.has_value)
        rough = std::sqrt(2.0f / (std::max(0.0f, U::F(fbx.specular_exponent.value_real)) + 2.0f));
    rough = Clamp(rough, 0.02f, 1.0f);

    const float metal = U::Real(pbr.metalness, 0.0f),
                transW = U::Real(pbr.transmission_factor, 0.0f);
    const float ior =
        pbr.specular_ior.has_value ? std::max(1.01f, U::F(pbr.specular_ior.value_real)) : 1.5f;
    const int32_t rawRTex = tl.Load((usePbrR || useGloss) ? U::Tex(rMap) : nullptr);
    const int32_t rawMTex = tl.Map(pbr.metalness), transTex = tl.Map(pbr.transmission_factor);
    const int32_t normalTex =
        tl.Pair(pbr.normal_map, fbx.normal_map, false, TextureMipMode::kNormalToksvig);
    const int32_t bumpTex = (normalTex < 0) ? tl.Map(fbx.bump) : -1;
    const bool isUnlit = m->features.unlit.enabled;
    auto active = [&](const ufbx_material_map& f, const ufbx_material_map& t) {
        return !isUnlit && ((f.has_value && f.value_real > 1e-4) || U::Tex(t));
    };
    const bool hasCoat = active(pbr.coat_factor, pbr.coat_factor);
    const bool hasSheen = active(pbr.sheen_factor, pbr.sheen_color);
    const bool pureGlass =
        !isUnlit && transW >= 0.99f && metal < 0.05f && transTex < 0 && !hasCoat && !hasSheen;

    GpuMaterial gm{};
    GpuMaterialExt ext{};
    InitDefaultMaterialExt(&ext);
    bool hasExt = false;
    auto setExt = [&](auto& field, auto val) {
        field = val;
        hasExt = true;
    };
    auto bindExt = [&](int32_t* dst, const ufbx_material_map& map, bool srgb = false,
                       TextureMipMode mip = TextureMipMode::kStandard) {
        const int32_t id = tl.Map(map, srgb, mip);
        if (id >= 0) setExt(*dst, id);
        return id >= 0;
    };

    if (isUnlit)
        gm = MakeMatteMaterial(baseCol);
    else if (pureGlass)
        gm = MakeGlassMaterial(
            pbr.transmission_color.has_value ? U::V3(pbr.transmission_color.value_vec3) : baseCol,
            ior, rough);
    else {
        gm = MakePrincipledMaterial(baseCol, metal, rough, ior);
        if (transW > 1e-4f || transTex >= 0) {
            setExt(ext.transmissionWeight, transW > 0.0f ? transW : 1.0f);
            ext.transmissionTexId = transTex;
        }
    }
    gm.albedoTexId = albedoTex;
    gm.normalTexId = normalTex;
    gm.bumpTexId = bumpTex;
    if (normalTex >= 0 && IsTwoChannelNormalTexture(out->textures, normalTex))
        gm.flags |= kMatFlagNormalTwoChannel;
    if (bumpTex >= 0 && fbx.bump_factor.has_value)
        gm.normalScale = std::max(0.0f, U::F(fbx.bump_factor.value_real));

    if (!isUnlit && (rawRTex >= 0 || rawMTex >= 0)) {
        if (const int32_t rm = tl.PackRoughMetal(rawRTex, roughIsGloss, rawMTex); rm >= 0) {
            gm.roughMetalTexId = rm;
            if (rawRTex >= 0) gm.roughness = gm.roughnessV = hasRVal ? rough : 1.0f;
            if (rawMTex >= 0)
                gm.metallic = (pbr.metalness.has_value && metal > 0.0f) ? metal : 1.0f;
        }
    }
    if (hasCoat) {
        gm.clearcoat = U::Real(pbr.coat_factor, 1.0f);
        gm.clearcoatRoughness = U::Real(pbr.coat_roughness, 0.05f, 0.01f, 1.0f);
        if (pbr.coat_color.has_value) setExt(ext.coatColor, U::V3(pbr.coat_color.value_vec3));
        if (pbr.coat_ior.has_value)
            setExt(ext.coatIor, std::max(1.01f, U::F(pbr.coat_ior.value_real)));
        bindExt(&ext.coatTexId, pbr.coat_factor);
        bindExt(&ext.coatRoughTexId, pbr.coat_roughness);
        bindExt(&ext.coatNormalTexId, pbr.coat_normal, false, TextureMipMode::kNormalToksvig);
    }
    if (hasSheen) {
        gm.sheenColor =
            (pbr.sheen_color.has_value ? U::V3(pbr.sheen_color.value_vec3) : Vec3f(1.0f)) *
            U::Real(pbr.sheen_factor, 1.0f);
        gm.sheenRoughness = U::Real(pbr.sheen_roughness, 0.5f, 0.02f, 1.0f);
        if (bindExt(&ext.sheenColorTexId, pbr.sheen_color, true)) {
            gm.flags |= kMatFlagSheenTex;
            if (Luminance(gm.sheenColor) < 1e-4f) gm.sheenColor = Vec3f(1.0f);
        }
        bindExt(&ext.sheenRoughTexId, pbr.sheen_roughness);
    }
    if (!isUnlit) {
        if (bindExt(&ext.occlusionTexId, pbr.ambient_occlusion))
            ext.occlusionStrength = U::Real(pbr.ambient_occlusion, 1.0f);
        if (!pureGlass) {
            const int32_t st = tl.Pair(pbr.specular_color, fbx.specular_color, true);
            if (st >= 0) gm.specularTexId = st;
        }
        int32_t emitTex = -1;
        float emFac = 1.0f;
        Vec3f emitCol =
            tl.ColorPair(pbr.emission_color, fbx.emission_color, pbr.emission_factor,
                         fbx.emission_factor, Vec3f(0.0f), true, &emitTex, nullptr, &emFac);
        if (emitTex >= 0 && Luminance(emitCol) < 1e-6f && emFac > 0.0f) emitCol = Vec3f(emFac);
        if (emitTex >= 0 || Luminance(emitCol) > 0.0f) {
            gm.emissiveTexId = emitTex;
            setExt(ext.emissionColor, emitCol);
            ext.emissionScale = 1.0f;
            rec.emission = emitCol;
            rec.isEmissive = true;
        }
    }

    const float opacity =
        pbr.opacity.has_value
            ? U::Real(pbr.opacity, 1.0f)
            : (fbx.transparency_factor.has_value
                   ? Clamp(1.0f - U::F(fbx.transparency_factor.value_real), 0.0f, 1.0f)
                   : 1.0f);
    const int32_t opTex = tl.Map(pbr.opacity);
    HostProceduralMaterialBinding procBind{};
    procBind.albedoReplace = true;
    bool hasProc = false;
    if (opTex >= 0) {
        const HostTexture& ot = out->textures[static_cast<size_t>(opTex)];
        bool hasA = false;
        for (uint32_t y = 0u; y < ot.height && !hasA && !ot.udim.Active(); ++y)
            for (uint32_t x = 0u; x < ot.width && !hasA; ++x)
                hasA = (ot.FetchLinearTexel(x, y).w < 0.995f);
        int32_t opNode = pb.AddImage(opTex, -1, hasA ? 4u : 1u, Vec3f(1.0f), 1.0f);
        if (opacity < 0.999f)
            opNode = pb.EmitMath(1u, opNode, -1, -1, Vec3f(0.0f), Vec3f(opacity), 0.0f, opacity);
        procBind.channelNode[static_cast<size_t>(ProceduralChannel::kOpacity)] = opNode;
        hasProc = rec.alphaTested = true;
        gm.opacity = opacity;
        gm.flags |= kMatFlagProcedural | kMatFlagAlphaBlend;
    } else if (!pureGlass && opacity < 0.999f) {
        gm.opacity = opacity;
        gm.flags |= kMatFlagAlphaBlend;
        rec.alphaTested = true;
    }
    if (m->features.double_sided.enabled) gm.flags |= kMatFlagDoubleSided;
    if (isUnlit) gm.flags |= kMatFlagUnlit;
    if (hasExt) gm.flags |= kMatFlagHasExt;
    rec.gpuMatId = out->AddMaterial(gm, hasExt ? &ext : nullptr);
    if (hasProc) {
        procBind.matId = rec.gpuMatId;
        out->proceduralBindings.push_back(procBind);
    }
    return rec;
}

using FbxMatMap = std::unordered_map<const ufbx_material*, FbxMatRecord>;

uint32_t ResolveFbxPartMat(const ufbx_node* node, const ufbx_mesh* mesh, uint32_t partIdx,
                           const FbxMatMap& matMap, uint32_t defMatId, FbxMatRecord* outRec) {
    const ufbx_material* mat =
        (node && partIdx < node->materials.count)   ? node->materials.data[partIdx]
        : (mesh && partIdx < mesh->materials.count) ? mesh->materials.data[partIdx]
                                                    : nullptr;
    if (mat)
        if (auto it = matMap.find(mat); it != matMap.end()) {
            if (outRec) *outRec = it->second;
            return it->second.gpuMatId;
        }
    if (outRec) *outRec = FbxMatRecord{defMatId, Vec3f(0.0f), false, false, ""};
    return defMatId;
}

void EmitUfbxMeshGeometry(const ufbx_mesh* mesh, const ufbx_node* matNode, const Mat4f* xform,
                          const FbxMatMap& matMap, uint32_t defMatId, SceneData* outScene,
                          HostTriangleMesh* blasMesh, bool* outAnyAlpha) {
    if (!mesh || !mesh->vertex_position.exists || (!outScene && !blasMesh)) return;
    const bool detNeg = (xform && xform->Determinant3x3() < 0.0f);
    const Mat4f invW = xform ? xform->Inverse() : Mat4f::Identity();
    const bool hasN = mesh->vertex_normal.exists, hasUv0 = mesh->vertex_uv.exists;
    const bool hasUv1 = (mesh->uv_sets.count > 1u && mesh->uv_sets.data[1].vertex_uv.exists);
    const bool hasT = mesh->vertex_tangent.exists, hasB = mesh->vertex_bitangent.exists;
    const bool hasVc = mesh->vertex_color.exists;
    std::vector<uint32_t> triIdx(std::max<size_t>(3u, mesh->max_face_triangles * 3u));
    int32_t blasLightId = 0;

    const size_t nParts = std::max<size_t>(1u, mesh->material_parts.count);
    for (size_t pi = 0u; pi < nParts; ++pi) {
        const ufbx_mesh_part* part =
            mesh->material_parts.count ? &mesh->material_parts.data[pi] : nullptr;
        const size_t faceCount = part ? part->face_indices.count : mesh->num_faces;
        FbxMatRecord rec{};
        const uint32_t matId =
            ResolveFbxPartMat(matNode, mesh, part ? part->index : 0u, matMap, defMatId, &rec);
        if (hasUv1 && outScene && !rec.secondaryUvSetName.empty() &&
            rec.secondaryUvSetName == U::Str(mesh->uv_sets.data[1].name) &&
            rec.secondaryUvSetName != U::Str(mesh->uv_sets.data[0].name))
            outScene->EnsureMaterialExt(matId).uvSetMask |= 1u;
        if (outAnyAlpha && rec.alphaTested) *outAnyAlpha = true;

        for (size_t fi = 0u; fi < faceCount; ++fi) {
            const uint32_t fIdx = part ? part->face_indices.data[fi] : static_cast<uint32_t>(fi);
            if (fIdx >= mesh->faces.count ||
                (mesh->face_hole.count > fIdx && mesh->face_hole.data[fIdx]))
                continue;
            const ufbx_face face = mesh->faces.data[fIdx];
            if (face.num_indices < 3u) continue;
            const uint32_t nTris = ufbx_triangulate_face(triIdx.data(), triIdx.size(), mesh, face);
            for (uint32_t t = 0u; t < nTris; ++t) {
                const size_t base = static_cast<size_t>(t) * 3u;
                const uint32_t ci[3] = {triIdx[base], triIdx[base + (detNeg ? 2u : 1u)],
                                        triIdx[base + (detNeg ? 1u : 2u)]};
                Point3f v[3];
                for (int c = 0; c < 3; ++c) {
                    const Point3f lp(U::Vert3(mesh->vertex_position, ci[c]));
                    v[c] = xform ? xform->TransformPoint(lp) : lp;
                }
                Normal3f geomN;
                if (!ComputeTriangleGeomNormal(v[0], v[1], v[2], &geomN)) continue;

                Normal3f n[3] = {geomN, geomN, geomN};
                Vec2f uv0[3]{}, uv1[3]{};
                Vec4f tang[3] = {Vec4f(1, 0, 0, 1), Vec4f(1, 0, 0, 1), Vec4f(1, 0, 0, 1)};
                uint32_t vc[3] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
                for (int c = 0; c < 3; ++c) {
                    const uint32_t idx = ci[c];
                    if (hasUv0) uv0[c] = U::V2(ufbx_get_vertex_vec2(&mesh->vertex_uv, idx));
                    if (hasUv1)
                        uv1[c] = U::V2(ufbx_get_vertex_vec2(&mesh->uv_sets.data[1].vertex_uv, idx));
                    if (hasVc) {
                        const ufbx_vec4 col = ufbx_get_vertex_vec4(&mesh->vertex_color, idx);
                        vc[c] = PackVertexColorRGBA8(U::F(col.x), U::F(col.y), U::F(col.z),
                                                     U::F(col.w));
                    }
                    if (hasN) {
                        const Normal3f rn(U::Vert3(mesh->vertex_normal, idx));
                        if (LengthSquared(rn) > 1e-12f)
                            n[c] =
                                xform ? xform->TransformNormal(Normalize(rn), invW) : Normalize(rn);
                    }
                    if (hasT) {
                        Vec3f tw = U::Vert3(mesh->vertex_tangent, idx);
                        if (xform) tw = xform->TransformVector(tw);
                        float sign = detNeg ? -1.0f : 1.0f;
                        if (hasB) {
                            Vec3f bw = U::Vert3(mesh->vertex_bitangent, idx);
                            if (xform) bw = xform->TransformVector(bw);
                            if (Dot(Cross(n[c], tw), bw) < 0.0f) sign = -sign;
                        }
                        tw = (LengthSquared(tw) > 1e-12f) ? Normalize(tw) : Vec3f(1, 0, 0);
                        tang[c] = Vec4f(tw.x, tw.y, tw.z, sign);
                    }
                }

                HostTriangleMesh* dst = blasMesh ? blasMesh : &outScene->mesh;
                const size_t prev = dst->geom.size();
                if (!blasMesh)
                    AddTriangle(*outScene, v[0], v[1], v[2], n[0], n[1], n[2], uv0[0], uv0[1],
                                uv0[2], matId, rec.emission);
                else
                    AppendMeshTriangle(blasMesh, v[0], v[1], v[2], n[0], n[1], n[2], uv0[0], uv0[1],
                                       uv0[2], matId, rec.isEmissive ? blasLightId++ : -1,
                                       rec.alphaTested, geomN);
                if (dst->geom.size() > prev &&
                    (hasT || hasUv1 || hasVc || !dst->vertexExtra.empty()))
                    AppendTriangleVertexExtra(dst, hasT, tang[0], tang[1], tang[2], hasUv1, uv1[0],
                                              uv1[1], uv1[2], hasVc, vc[0], vc[1], vc[2]);
            }
        }
    }
}

void EmitUfbxLight(const ufbx_node* node, SceneData* out) {
    if (!node || !node->light || !node->visible || !out || !node->light->cast_light) return;
    const ufbx_light* l = node->light;
    const Mat4f wm = U::Mat(node->geometry_to_world);
    const Vec3f ci = U::V3(l->color) * std::max(0.0f, U::F(l->intensity));
    if (Luminance(ci) <= 0.0f) return;

    GpuPunctualLight pl{};
    pl.position = wm.TransformPoint(Point3f(0.0f));
    const Vec3f dr = wm.TransformVector(U::V3(l->local_direction));
    pl.direction = (LengthSquared(dr) > 1e-12f) ? Normalize(dr) : Vec3f(0, -1, 0);
    pl.colorIntensity = ci;

    if (l->type == UFBX_LIGHT_POINT) {
        pl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
    } else if (l->type == UFBX_LIGHT_DIRECTIONAL) {
        pl.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
    } else if (l->type == UFBX_LIGHT_SPOT) {
        pl.type = static_cast<uint32_t>(PunctualLightType::kSpot);
        const float outDeg = l->outer_angle > 0.0 ? U::F(l->outer_angle) : 45.0f;
        const float inDeg = std::clamp(U::F(l->inner_angle), 0.0f, outDeg);
        pl.cosOuter = std::cos(Radians(0.5f * outDeg));
        pl.cosInner =
            std::max(std::cos(Radians(0.5f * inDeg)), std::min(1.0f, pl.cosOuter + 1e-4f));
    } else if (l->type == UFBX_LIGHT_AREA) {
        const float sx = std::max(1e-3f, Length(Vec3f(wm(0, 0), wm(1, 0), wm(2, 0))));
        const float sy = std::max(1e-3f, Length(Vec3f(wm(0, 1), wm(1, 1), wm(2, 1))));
        const float sz = std::max(1e-3f, Length(Vec3f(wm(0, 2), wm(1, 2), wm(2, 2))));
        if (l->area_shape == UFBX_LIGHT_AREA_SHAPE_SPHERE) {
            pl.type = static_cast<uint32_t>(PunctualLightType::kSphere);
            pl.radius = std::max(1e-3f, 0.5f * std::max({sx, sy, sz}));
        } else {
            pl.type = static_cast<uint32_t>(PunctualLightType::kQuad);
            const Frame f = Frame::FromZ(pl.direction);
            pl.edgeU = f.x * sx;
            pl.edgeV = f.y * sy;
            pl.position = pl.position - 0.5f * (pl.edgeU + pl.edgeV);
        }
    } else
        return;
    out->punctualLights.push_back(pl);
}

void EmitUfbxCamera(const ufbx_node* node, const std::string& defCamName, SceneData* out) {
    if (!node || !node->camera || !out) return;
    const ufbx_camera* cam = node->camera;
    const Mat4f wm = U::Mat(node->geometry_to_world);
    auto axis = [&](ufbx_coordinate_axis ax, const Vec3f& def, bool neg, float* sc) {
        const Vec3f loc = neg ? -U::Axis(ax) : U::Axis(ax);
        const Vec3f raw = wm.TransformVector((LengthSquared(loc) > 1e-6f) ? loc : def);
        const float l2 = LengthSquared(raw);
        *sc = (l2 > 1e-12f) ? std::sqrt(l2) : 1.0f;
        return (l2 > 1e-12f) ? (raw / *sc) : def;
    };
    float fSc = 1.0f, uSc = 1.0f, rSc = 1.0f;
    const Vec3f fwd = axis(cam->projection_axes.front, Vec3f(0, 0, -1), true, &fSc);
    const Vec3f up = axis(cam->projection_axes.up, Vec3f(0, 1, 0), false, &uSc);
    (void)axis(cam->projection_axes.right, Vec3f(1, 0, 0), false, &rSc);

    CameraParams cp{};
    cp.position = wm.TransformPoint(Point3f(0.0f));
    cp.lookAt = cp.position + fwd;
    if (const ufbx_node* tgt = ufbx_as_node(
            ufbx_find_prop_element(&node->element, "LookAtProperty", UFBX_ELEMENT_NODE)))
        cp.lookAt = U::Mat(tgt->node_to_world).TransformPoint(Point3f(0.0f));
    cp.up = up;
    cp.clipNear = std::max(0.0f, U::F(cam->near_plane)) * fSc;
    cp.clipFar = std::max(0.0f, U::F(cam->far_plane)) * fSc;
    if (cam->focal_length_mm > 0.0) cp.focalLengthMm = U::F(cam->focal_length_mm);

    if (cam->projection_mode == UFBX_PROJECTION_MODE_ORTHOGRAPHIC) {
        cp.type = CameraType::kOrthographic;
        const float ox =
            (cam->orthographic_size.x > 0.0 ? U::F(cam->orthographic_size.x) : 1.0f) * rSc;
        const float oy =
            (cam->orthographic_size.y > 0.0 ? U::F(cam->orthographic_size.y) : 1.0f) * uSc;
        const float sw[4] = {-ox, ox, -oy, oy};
        std::copy_n(sw, 4, cp.screenWindow);
        cp.hasScreenWindow = true;
    } else {
        cp.type = CameraType::kPerspective;
        float vfov = U::F(cam->field_of_view_deg.y);
        if ((vfov <= 0.5f || vfov >= 179.0f) && cam->field_of_view_deg.x > 0.5 &&
            cam->aspect_ratio > 1e-4) {
            const double halfX = Radians(0.5f * U::F(cam->field_of_view_deg.x));
            vfov = static_cast<float>(2.0 * std::atan(std::tan(halfX) / cam->aspect_ratio) *
                                      (180.0 / kPi));
        }
        cp.vfovDeg = (vfov > 0.5f && vfov < 179.0f) ? vfov : 42.0f;
    }

    std::string name = U::Str(cam->name);
    if (name.empty()) name = U::Str(node->name);
    if (name.empty()) name = "Camera " + std::to_string(out->cameras.size());
    if (!defCamName.empty() && name == defCamName)
        out->activeCameraIndex = static_cast<uint32_t>(out->cameras.size());
    out->cameras.push_back(NamedCamera{name, cp});
}

} // namespace

bool LoadFbxScene(const std::string& path, SceneData* out) {
    if (!out) return false;
    ufbx_load_opts opts{};
    opts.target_axes = opts.target_camera_axes = opts.target_light_axes =
        ufbx_axes_right_handed_y_up;
    opts.target_unit_meters = 1.0f;
    opts.space_conversion = UFBX_SPACE_CONVERSION_ADJUST_TRANSFORMS;
    opts.generate_missing_normals = opts.use_blender_pbr_material =
        opts.ignore_missing_external_files = true;
    ufbx_error error{};
    std::unique_ptr<ufbx_scene, decltype(&ufbx_free_scene)> fbx(
        ufbx_load_file(path.c_str(), &opts, &error), &ufbx_free_scene);
    if (!fbx) {
        char errBuf[512]{};
        ufbx_format_error(errBuf, sizeof(errBuf), &error);
        std::fprintf(stderr, "[FBX] Failed to load %s: %s\n", path.c_str(), errBuf);
        return false;
    }
    SceneTextureCache texCache;
    FbxTexLoader tl{fbx.get(), std::filesystem::path(path).parent_path(), &texCache,
                    &out->textures};
    ProceduralGraphBuilder pb(&out->proceduralNodes, &out->proceduralRampStops);
    const uint32_t defMatId = out->AddMaterial(MakePrincipledMaterial(Vec3f(0.73f), 0.0f, 0.4f));
    FbxMatMap matMap;
    matMap.reserve(fbx->materials.count);
    for (size_t i = 0u; i < fbx->materials.count; ++i)
        if (const ufbx_material* m = fbx->materials.data[i])
            matMap.emplace(m, ConvertUfbxMaterial(tl, m, pb, out));

    for (size_t mi = 0u; mi < fbx->meshes.count; ++mi) {
        const ufbx_mesh* mesh = fbx->meshes.data[mi];
        if (!mesh) continue;
        std::vector<const ufbx_node*> vis;
        for (size_t ii = 0u; ii < mesh->instances.count; ++ii)
            if (const ufbx_node* n = mesh->instances.data[ii]; n && n->visible) vis.push_back(n);
        if (vis.empty()) continue;

        const ufbx_node* ref = vis[0];
        bool sameMats = true, singleMat = (mesh->material_parts.count <= 1u);
        for (size_t ii = 1u; ii < vis.size(); ++ii) {
            const ufbx_node* n = vis[ii];
            if (n->materials.count != ref->materials.count ||
                !std::equal(ref->materials.data, ref->materials.data + ref->materials.count,
                            n->materials.data))
                sameMats = false;
            if (n->materials.count > 1u) singleMat = false;
        }
        if (vis.size() > 1u && (sameMats || singleMat)) {
            HostTriangleMesh blas;
            bool anyAlpha = false;
            EmitUfbxMeshGeometry(mesh, ref, nullptr, matMap, defMatId, out, &blas, &anyAlpha);
            if (blas.geom.empty()) continue;
            const uint32_t blasIdx = static_cast<uint32_t>(out->blasMeshes.size());
            out->blasMeshes.push_back(std::move(blas));
            for (const ufbx_node* inst : vis) {
                HostInstanceDesc d{};
                d.blasIdx = blasIdx;
                d.objToWorld = U::Mat(inst->geometry_to_world);
                d.forceAlphaTest = anyAlpha;
                if (!sameMats && inst->materials.count == 1u) {
                    FbxMatRecord ov{};
                    d.materialOverride = ResolveFbxPartMat(inst, mesh, 0u, matMap, defMatId, &ov);
                    d.forceAlphaTest |= ov.alphaTested;
                }
                out->instances.push_back(d);
            }
        } else {
            for (const ufbx_node* inst : vis) {
                const Mat4f w = U::Mat(inst->geometry_to_world);
                EmitUfbxMeshGeometry(mesh, inst, &w, matMap, defMatId, out, nullptr, nullptr);
            }
        }
    }

    const std::string defCam = U::Str(fbx->settings.default_camera);
    for (size_t ni = 0u; ni < fbx->nodes.count; ++ni)
        if (const ufbx_node* node = fbx->nodes.data[ni]) {
            if (node->light) EmitUfbxLight(node, out);
            if (node->camera) EmitUfbxCamera(node, defCam, out);
        }
    return out->HasRenderableContent();
}

} // namespace pbrt
