#include "scene/loaders/gltf_loader.hpp"

#include "core/transform.hpp"
#include "lights/ies_loader.hpp"
#include "scene/animation.hpp"
#include "scene/loaders/loader_utils.hpp"
#include "scene/scene_geometry.hpp"
#include "scene/scene_loader.hpp"

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>
#include <draco/compression/decode.h>
#include <meshoptimizer.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace pbrt {

namespace {

struct CgltfDataGuard {
    cgltf_data* data = nullptr;
    std::deque<std::vector<uint8_t>> meshoptBuffers;
    std::vector<cgltf_buffer_view*> patchedViews;
    ~CgltfDataGuard() {
        for (cgltf_buffer_view* bv : patchedViews)
            if (bv != nullptr) bv->data = nullptr;
        if (data != nullptr) cgltf_free(data);
    }
};

struct GltfTexViewInfo {
    int32_t texId = -1;
    int uvSet = 0;
    bool hasTransform = false;
    cgltf_texture_transform transform{};
};

struct GltfMatMeta {
    uint32_t matId = 0u;
    Vec3f emission{0.0f};
    GltfTexViewInfo emissiveTv{};
    bool skipFullyTransparent = false, useUniformUv0Transform = false;
    cgltf_texture_transform uniformTransform{};
    float baseAlphaFactor = 1.0f;
    cgltf_alpha_mode alphaMode = cgltf_alpha_mode_opaque;
    float alphaCutoffRaw = 0.5f;
    bool hasAlphaTex = false;
};

struct DecodedPrimData {
    uint32_t vertCount = 0u;
    std::vector<Point3f> rawPositions;
    std::vector<Normal3f> rawNormals;
    std::vector<Vec4f> rawTangents, color0;
    std::vector<Vec2f> uv0, uv1;
    std::vector<std::array<uint16_t, 8>> joints;
    std::vector<std::array<float, 8>> weights;
    std::vector<uint32_t> indices;
    bool hasNormals = false, hasTangents = false, hasUv0 = false, hasUv1 = false;
    bool hasColor0 = false, color0HasAlpha = false, hasSkinWeights = false, hasIndices = false;
};

struct PendingPointerChannel {
    size_t clipIdx = 0u;
    AnimPropertyTarget target = AnimPropertyTarget::kNone;
    uint32_t rawIdx = 0u, samplerIdx = 0u;
};

struct GltfLoadContext {
    const cgltf_data* data = nullptr;
    std::filesystem::path baseDir;
    SceneLoaderOptions opts{};
    std::optional<cgltf_size> activeVariantIdx;
    SceneData* out = nullptr;
    uint32_t defaultMatId = 0u;
    std::unordered_map<const cgltf_material*, GltfMatMeta> matMetaMap;
    std::vector<uint32_t> gltfMatToSceneMatId;
    bool hasAnimOrDeform = false;
    std::vector<PendingPointerChannel> pendingPointerChannels;
    std::vector<uint8_t> animatedGltfLights;
    std::vector<int32_t> gltfLightToPunctualIdx, gltfCamToSceneCamIdx;
};

Vec3f ToVec3(const float v[3]) {
    return Vec3f(v[0], v[1], v[2]);
}
bool IsTriPrim(cgltf_primitive_type t) {
    return t == cgltf_primitive_type_triangles || t == cgltf_primitive_type_triangle_strip ||
           t == cgltf_primitive_type_triangle_fan;
}
template <typename T> int32_t ArrayIndex(const T* base, cgltf_size count, const T* ptr) {
    return (base && ptr && ptr >= base && ptr < base + count) ? static_cast<int32_t>(ptr - base)
                                                              : -1;
}
AnimNode* GetAnimNode(SceneData* out, int32_t idx) {
    return (idx >= 0 && static_cast<size_t>(idx) < out->animation.nodes.size())
               ? &out->animation.nodes[static_cast<size_t>(idx)]
               : nullptr;
}
bool IsLightPointerTarget(AnimPropertyTarget t) {
    return t == AnimPropertyTarget::kLightIntensity || t == AnimPropertyTarget::kLightColor ||
           t == AnimPropertyTarget::kLightRange || t == AnimPropertyTarget::kLightSpotInnerCone ||
           t == AnimPropertyTarget::kLightSpotOuterCone;
}
const uint8_t* SafeBufferViewData(const cgltf_buffer_view* bv) {
    return (bv && (bv->data || bv->buffer)) ? cgltf_buffer_view_data(bv) : nullptr;
}

bool TextureTransformsEqual(const cgltf_texture_transform& a, const cgltf_texture_transform& b) {
    return std::fabs(a.offset[0] - b.offset[0]) <= 1e-6f &&
           std::fabs(a.offset[1] - b.offset[1]) <= 1e-6f &&
           std::fabs(a.scale[0] - b.scale[0]) <= 1e-6f &&
           std::fabs(a.scale[1] - b.scale[1]) <= 1e-6f &&
           std::fabs(a.rotation - b.rotation) <= 1e-6f;
}

Vec2f ApplyGltfTextureTransform(const Vec2f& uv, const cgltf_texture_transform& t) {
    const float c = cosf(t.rotation), s = sinf(t.rotation);
    const float su = uv.x * t.scale[0], sv = uv.y * t.scale[1];
    return Vec2f(su * c + sv * s + t.offset[0], -su * s + sv * c + t.offset[1]);
}

GltfTexViewInfo ParseGltfTexView(const cgltf_texture_view* view, int32_t texId) {
    GltfTexViewInfo info{};
    info.texId = texId;
    if (view == nullptr || texId < 0) return info;
    const int uv = (view->has_transform && view->transform.has_texcoord) ? view->transform.texcoord
                                                                         : view->texcoord;
    info.uvSet = (uv == 1) ? 1 : 0;
    static constexpr cgltf_texture_transform kId{{0.0f, 0.0f}, 0.0f, {1.0f, 1.0f}, 0, 0};
    if (view->has_transform && !TextureTransformsEqual(view->transform, kId)) {
        info.hasTransform = true;
        info.transform = view->transform;
    }
    return info;
}

bool DecodeBase64DataUri(const char* uri, std::vector<uint8_t>* outBytes) {
    if (uri == nullptr || outBytes == nullptr) return false;
    const char* comma = std::strchr(uri, ',');
    if (comma == nullptr || static_cast<size_t>(comma - uri) < 5u) return false;
    const std::string hdr = ToLowerAscii(std::string(uri, static_cast<size_t>(comma - uri)));
    if (hdr.compare(0, 5, "data:") != 0 || hdr.find(";base64") == std::string::npos) return false;
    std::string clean;
    clean.reserve(std::strlen(comma + 1));
    for (const char* p = comma + 1; *p != '\0' && *p != '='; ++p) {
        if (std::isspace(static_cast<unsigned char>(*p)) == 0)
            clean.push_back(*p == '-' ? '+' : (*p == '_' ? '/' : *p));
    }
    if (clean.size() < 2u || (clean.size() & 3u) == 1u) return false;
    const cgltf_size outSize = (clean.size() * 3u) / 4u;
    cgltf_options opts{};
    void* buf = nullptr;
    if (cgltf_load_buffer_base64(&opts, outSize, clean.c_str(), &buf) != cgltf_result_success ||
        buf == nullptr)
        return false;
    const auto* bytes = static_cast<const uint8_t*>(buf);
    outBytes->assign(bytes, bytes + outSize);
    std::free(buf);
    return !outBytes->empty();
}

bool TryFindJsonKeyColon(const std::string& json, const char* key, size_t* outPos) {
    const std::string q = std::string("\"") + key + "\"";
    for (size_t p = json.find(q); p != std::string::npos; p = json.find(q, p + q.size())) {
        size_t c = p + q.size();
        while (c < json.size() && std::isspace(static_cast<unsigned char>(json[c])) != 0)
            ++c;
        if (c < json.size() && json[c] == ':') {
            for (++c; c < json.size() && std::isspace(static_cast<unsigned char>(json[c])) != 0;)
                ++c;
            *outPos = c;
            return true;
        }
    }
    return false;
}

bool TryExtractJsonString(const std::string& json, const char* key, std::string* outStr) {
    size_t c = 0u;
    if (!TryFindJsonKeyColon(json, key, &c) || c >= json.size() || json[c] != '"') return false;
    std::string res;
    for (++c; c < json.size() && json[c] != '"'; ++c) {
        if (json[c] == '\\' && c + 1u < json.size()) ++c;
        res.push_back(json[c]);
    }
    if (c >= json.size() || json[c] != '"' || res.empty()) return false;
    *outStr = std::move(res);
    return true;
}

bool TryExtractJsonNum(const std::string& json, const char* key, double* outVal) {
    size_t c = 0u;
    if (!TryFindJsonKeyColon(json, key, &c)) return false;
    char* end = nullptr;
    const double v = std::strtod(json.c_str() + c, &end);
    if (end == json.c_str() + c) return false;
    *outVal = v;
    return true;
}

std::string ExtractExtrasJson(const cgltf_data* data, const cgltf_extras& ex) {
    return (data && data->json && ex.start_offset < ex.end_offset)
               ? std::string(data->json + ex.start_offset, ex.end_offset - ex.start_offset)
               : (ex.data ? std::string(ex.data) : std::string());
}

const cgltf_image* ResolveDdsExtensionImage(const cgltf_data* data, const cgltf_texture* tex) {
    if (!data || !tex || !data->images) return nullptr;
    for (cgltf_size ei = 0; ei < tex->extensions_count; ++ei) {
        const cgltf_extension& ext = tex->extensions[ei];
        double idx = -1.0;
        if (ext.name && ext.data && std::strcmp(ext.name, "MSFT_texture_dds") == 0 &&
            TryExtractJsonNum(std::string(ext.data), "source", &idx) && idx >= 0.0 &&
            static_cast<cgltf_size>(idx) < data->images_count)
            return &data->images[static_cast<cgltf_size>(idx)];
    }
    return nullptr;
}

int32_t LoadGltfTexture(const std::filesystem::path& baseDir, const cgltf_data* data,
                        const cgltf_texture* tex, bool isSRGB, SceneTextureCache& cache,
                        std::unordered_map<uint64_t, int32_t>& memo, SceneData* out,
                        TextureMipMode mip = TextureMipMode::kStandard) {
    if (tex == nullptr || out == nullptr) return -1;
    auto toWrap = [](cgltf_wrap_mode m) {
        return (m == cgltf_wrap_mode_clamp_to_edge)     ? TextureWrap::kClamp
               : (m == cgltf_wrap_mode_mirrored_repeat) ? TextureWrap::kMirror
                                                        : TextureWrap::kRepeat;
    };
    const cgltf_sampler* smp = tex->sampler;
    const TextureWrap wU = smp ? toWrap(smp->wrap_s) : TextureWrap::kRepeat;
    const TextureWrap wV = smp ? toWrap(smp->wrap_t) : TextureWrap::kRepeat;
    const bool minPt = smp && (smp->min_filter == cgltf_filter_type_nearest ||
                               smp->min_filter == cgltf_filter_type_nearest_mipmap_nearest ||
                               smp->min_filter == cgltf_filter_type_nearest_mipmap_linear);
    const TextureFilter flt = (smp && (smp->mag_filter == cgltf_filter_type_nearest ||
                                       (smp->mag_filter == cgltf_filter_type_undefined && minPt)))
                                  ? TextureFilter::kPoint
                                  : TextureFilter::kLinear;
    const uint32_t kFlags = static_cast<uint32_t>(isSRGB) | (static_cast<uint32_t>(wU) << 1u) |
                            (static_cast<uint32_t>(wV) << 5u) | (static_cast<uint32_t>(flt) << 9u) |
                            (static_cast<uint32_t>(mip) << 12u);
    auto loadMem = [&](const uint8_t* p, size_t n) {
        return cache.LoadFromMemory(p, n, isSRGB, &out->textures, wU, wV, flt, mip);
    };
    auto loadFile = [&](const std::string& p) {
        return cache.LoadFromFile(p, isSRGB, &out->textures, wU, wV, flt, mip);
    };
    const cgltf_image* const cands[4] = {
        ResolveDdsExtensionImage(data, tex),
        tex->has_basisu ? tex->basisu_image : nullptr,
        tex->has_webp ? tex->webp_image : nullptr,
        tex->image,
    };
    for (const cgltf_image* img : cands) {
        const int32_t imgIdx = ArrayIndex(data->images, data->images_count, img);
        if (img == nullptr || imgIdx < 0) continue;
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(imgIdx)) << 32u) | kFlags;
        if (auto mit = memo.find(key); mit != memo.end()) {
            if (mit->second >= 0) return mit->second;
            continue;
        }
        int32_t id = -1;
        if (img->buffer_view != nullptr && img->buffer_view->size > 0) {
            if (const uint8_t* b = SafeBufferViewData(img->buffer_view))
                id = loadMem(b, img->buffer_view->size);
        }
        if (id < 0 && img->uri != nullptr) {
            std::vector<uint8_t> uriBytes;
            if (DecodeBase64DataUri(img->uri, &uriBytes)) {
                id = loadMem(uriBytes.data(), uriBytes.size());
            } else {
                std::string dec(img->uri);
                dec.resize(cgltf_decode_uri(dec.data()));
                id = loadFile((baseDir / dec).string());
                if (id < 0 && dec != img->uri) id = loadFile((baseDir / img->uri).string());
            }
        }
        memo[key] = id;
        if (id >= 0) return id;
    }
    return -1;
}

bool DecodeMeshoptBufferViews(CgltfDataGuard* guard) {
    if (guard == nullptr || guard->data == nullptr) return false;
    for (cgltf_size i = 0; i < guard->data->buffer_views_count; ++i) {
        cgltf_buffer_view& bv = guard->data->buffer_views[i];
        if (!bv.has_meshopt_compression) continue;
        const cgltf_meshopt_compression& mc = bv.meshopt_compression;
        if (mc.buffer == nullptr || mc.buffer->data == nullptr || mc.offset > mc.buffer->size ||
            mc.size > mc.buffer->size - mc.offset || mc.count == 0 || mc.stride == 0 ||
            mc.count > (std::numeric_limits<size_t>::max() / mc.stride))
            return false;
        const auto* src = static_cast<const unsigned char*>(mc.buffer->data) + mc.offset;
        std::vector<uint8_t> dec(mc.count * mc.stride);
        int rc = -1;
        if (mc.mode == cgltf_meshopt_compression_mode_attributes)
            rc = meshopt_decodeVertexBuffer(dec.data(), mc.count, mc.stride, src, mc.size);
        else if (mc.mode == cgltf_meshopt_compression_mode_triangles)
            rc = meshopt_decodeIndexBuffer(dec.data(), mc.count, mc.stride, src, mc.size);
        else if (mc.mode == cgltf_meshopt_compression_mode_indices)
            rc = meshopt_decodeIndexSequence(dec.data(), mc.count, mc.stride, src, mc.size);
        if (rc != 0) return false;
        static constexpr std::array<void (*)(void*, size_t, size_t), 5> kFilters = {
            nullptr, meshopt_decodeFilterOct, meshopt_decodeFilterQuat, meshopt_decodeFilterExp,
            meshopt_decodeFilterColor};
        const auto fi = static_cast<size_t>(mc.filter);
        if (fi < kFilters.size() && kFilters[fi] != nullptr)
            kFilters[fi](dec.data(), mc.count, mc.stride);
        guard->meshoptBuffers.push_back(std::move(dec));
        bv.data = guard->meshoptBuffers.back().data();
        bv.size = guard->meshoptBuffers.back().size();
        guard->patchedViews.push_back(&bv);
    }
    return true;
}

int32_t BuildSpecGlossRoughnessTexture(int32_t sgTexId, float glossFactor, SceneData* out,
                                       std::unordered_map<uint64_t, int32_t>& cache) {
    if (out == nullptr || sgTexId < 0 || static_cast<size_t>(sgTexId) >= out->textures.size())
        return -1;
    const float gFac = Clamp(glossFactor, 0.0f, 1.0f);
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(sgTexId)) << 32u) |
                         static_cast<uint32_t>(std::lround(gFac * 65535.0f));
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    const HostTexture& sg = out->textures[static_cast<size_t>(sgTexId)];
    if (sg.width == 0u || sg.height == 0u || !sg.Valid()) return -1;
    const int32_t id = AppendBakedLinearTexture(
        &out->textures, sg.width, sg.height, sg.wrap, sg.wrapV, sg.filter,
        [&](uint32_t x, uint32_t y) {
            const float r = Clamp(1.0f - gFac * sg.FetchLinearTexel(x, y).w, 0.02f, 1.0f);
            return Vec4f(r, r, r, 1.0f);
        });
    return cache[key] = id;
}

bool ParseKhrAnimationPointer(const std::string& ptr, AnimPropertyTarget* outTarget,
                              uint32_t* outRawIdx) {
    if (outTarget == nullptr || outRawIdx == nullptr || ptr.empty()) return false;
    std::string_view sv(ptr);
    static constexpr std::string_view kExt = "/extensions/KHR_lights_punctual";
    if (sv.starts_with(kExt)) sv.remove_prefix(kExt.size());

    using APT = AnimPropertyTarget;
    struct Rule {
        std::string_view pfx{}, sfx{};
        APT tgt = APT::kNone;
    };
    static constexpr Rule kRules[] = {
        {"/lights/", "intensity", APT::kLightIntensity},
        {"/lights/", "color", APT::kLightColor},
        {"/lights/", "range", APT::kLightRange},
        {"/lights/", "spot/innerConeAngle", APT::kLightSpotInnerCone},
        {"/lights/", "spot/outerConeAngle", APT::kLightSpotOuterCone},
        {"/cameras/", "perspective/yfov", APT::kCameraFovY},
        {"/cameras/", "perspective/aspectRatio", APT::kCameraAspect},
        {"/cameras/", "focalDistance", APT::kCameraFocalDistance},
        {"/cameras/", "apertureRadius", APT::kCameraApertureRadius},
        {"/materials/", "pbrMetallicRoughness/baseColorFactor", APT::kMaterialBaseColor},
        {"/materials/", "pbrMetallicRoughness/roughnessFactor", APT::kMaterialRoughness},
        {"/materials/", "pbrMetallicRoughness/metallicFactor", APT::kMaterialMetallic},
        {"/materials/", "emissiveFactor", APT::kMaterialEmissive},
        {"/materials/", "opacity", APT::kMaterialOpacity},
        {"/materials/", "extensions/KHR_materials_ior/ior", APT::kMaterialIor},
    };
    for (const Rule& r : kRules) {
        if (!sv.starts_with(r.pfx)) continue;
        const size_t slash = sv.find('/', r.pfx.size());
        if (slash == std::string_view::npos || slash == r.pfx.size() ||
            sv.substr(slash + 1u) != r.sfx)
            continue;
        const std::string num(sv.substr(r.pfx.size(), slash - r.pfx.size()));
        char* end = nullptr;
        const unsigned long idx = std::strtoul(num.c_str(), &end, 10);
        if (end != num.c_str() + num.size()) continue;
        *outRawIdx = static_cast<uint32_t>(idx);
        *outTarget = r.tgt;
        return true;
    }
    return false;
}

std::optional<cgltf_size> ResolveGltfVariantIndex(const cgltf_data* data,
                                                  const std::string& variantOpt) {
    if (data == nullptr || variantOpt.empty() || data->variants == nullptr) return std::nullopt;
    for (cgltf_size i = 0; i < data->variants_count; ++i)
        if (data->variants[i].name != nullptr && variantOpt == data->variants[i].name) return i;
    char* end = nullptr;
    const unsigned long idx = std::strtoul(variantOpt.c_str(), &end, 10);
    if (std::isdigit(static_cast<unsigned char>(variantOpt[0])) != 0 &&
        end == variantOpt.c_str() + variantOpt.size() &&
        static_cast<cgltf_size>(idx) < data->variants_count)
        return static_cast<cgltf_size>(idx);
    return std::nullopt;
}

const cgltf_material* ResolvePrimitiveMaterial(const cgltf_primitive& prim,
                                               std::optional<cgltf_size> activeVariant) {
    if (activeVariant.has_value() && prim.mappings != nullptr) {
        for (cgltf_size mi = 0; mi < prim.mappings_count; ++mi)
            if (static_cast<cgltf_size>(prim.mappings[mi].variant) == *activeVariant &&
                prim.mappings[mi].material != nullptr)
                return prim.mappings[mi].material;
    }
    return prim.material;
}

template <typename ReadFloatFn, typename ReadUintFn>
bool DecodeGltfAttribute(cgltf_attribute_type type, cgltf_int index, uint32_t count, int maxComps,
                         bool colorHasAlpha, float nScale, bool skipIfPresent,
                         ReadFloatFn&& readFloat, ReadUintFn&& readUint, DecodedPrimData* out) {
    if (type == cgltf_attribute_type_position) {
        if (skipIfPresent) return false;
        for (uint32_t v = 0u; v < count; ++v) {
            float p[4]{};
            readFloat(v, p);
            out->rawPositions[v] = Point3f(p[0], p[1], p[2]);
        }
        return true;
    }
    if (type == cgltf_attribute_type_normal) {
        if (skipIfPresent && out->hasNormals) return false;
        out->rawNormals.assign(out->vertCount, Normal3f(0.0f));
        for (uint32_t v = 0u; v < count; ++v) {
            float n[4]{};
            readFloat(v, n);
            if (const Normal3f nr(n[0], n[1], n[2]); LengthSquared(nr) > 1e-12f)
                out->rawNormals[v] = Normalize(nr);
        }
        out->hasNormals = true;
    } else if (type == cgltf_attribute_type_tangent) {
        if (skipIfPresent && out->hasTangents) return false;
        for (uint32_t v = 0u; v < count; ++v) {
            float tv[4]{1.0f, 0.0f, 0.0f, 1.0f};
            readFloat(v, tv);
            if (const Vec3f tr = ToVec3(tv); LengthSquared(tr) > 1e-12f) {
                const Vec3f u = Normalize(tr);
                out->rawTangents[v] = Vec4f(u.x, u.y, u.z, (tv[3] < 0.0f) ? -1.0f : 1.0f);
            }
        }
        out->hasTangents = true;
    } else if (type == cgltf_attribute_type_texcoord && (index == 0 || index == 1)) {
        auto& dst = (index == 0) ? out->uv0 : out->uv1;
        bool& flag = (index == 0) ? out->hasUv0 : out->hasUv1;
        if (skipIfPresent && flag) return false;
        dst.assign(out->vertCount, Vec2f(0.0f));
        for (uint32_t v = 0u; v < count; ++v) {
            float t[4]{};
            readFloat(v, t);
            dst[v] = Vec2f(t[0] * nScale, t[1] * nScale);
        }
        flag = true;
    } else if (type == cgltf_attribute_type_color && index == 0) {
        if (skipIfPresent && out->hasColor0) return false;
        out->color0.assign(out->vertCount, Vec4f(1.0f, 1.0f, 1.0f, 1.0f));
        out->color0HasAlpha = colorHasAlpha;
        for (uint32_t v = 0u; v < count; ++v) {
            float c[4]{1.0f, 1.0f, 1.0f, 1.0f};
            readFloat(v, c);
            for (int k = 0; k < maxComps; ++k)
                c[k] = Clamp(c[k] * nScale, 0.0f, 1.0f);
            out->color0[v] = Vec4f(c[0], c[1], c[2], c[3]);
        }
        out->hasColor0 = true;
    } else if ((type == cgltf_attribute_type_joints || type == cgltf_attribute_type_weights) &&
               (index == 0 || index == 1)) {
        if (out->joints.size() < out->vertCount) {
            out->joints.resize(out->vertCount);
            out->weights.resize(out->vertCount);
        }
        const size_t base = (index == 1) ? 4u : 0u;
        const size_t maxK = (maxComps > 0) ? static_cast<size_t>(maxComps) : 0u;
        for (uint32_t v = 0u; v < count; ++v) {
            if (type == cgltf_attribute_type_joints) {
                uint32_t jv[4]{};
                readUint(v, jv);
                for (size_t k = 0u; k < maxK; ++k)
                    out->joints[v][base + k] = static_cast<uint16_t>(jv[k]);
            } else {
                float w[4]{};
                readFloat(v, w);
                for (size_t k = 0u; k < maxK; ++k)
                    out->weights[v][base + k] = w[k] * nScale;
            }
        }
        out->hasSkinWeights = true;
    }
    return false;
}

void PopulateAttributeFromAccessor(const cgltf_attribute& attr, DecodedPrimData* out,
                                   bool skipPos = true) {
    if (attr.data == nullptr || out == nullptr) return;
    if (SafeBufferViewData(attr.data->buffer_view) == nullptr && !attr.data->is_sparse) return;
    const cgltf_accessor* acc = attr.data;
    const uint32_t count = static_cast<uint32_t>(std::min<cgltf_size>(out->vertCount, acc->count));
    const int c4 = static_cast<int>(std::min<cgltf_size>(4u, cgltf_num_components(acc->type)));
    DecodeGltfAttribute(
        attr.type, attr.index, count, c4, acc->type == cgltf_type_vec4, 1.0f, skipPos,
        [&](uint32_t v, float* d) {
            cgltf_accessor_read_float(acc, v, d, static_cast<cgltf_size>(c4));
        },
        [&](uint32_t v, uint32_t* d) {
            cgltf_uint tmp[4]{};
            cgltf_accessor_read_uint(acc, v, tmp, static_cast<cgltf_size>(c4));
            for (int k = 0; k < c4; ++k)
                d[k] = static_cast<uint32_t>(tmp[k]);
        },
        out);
}

bool DecodePrimitive(const cgltf_data* data, const cgltf_primitive& prim, DecodedPrimData* out) {
    if (out == nullptr) return false;
    auto initOut = [&](uint32_t n) {
        *out = DecodedPrimData{};
        out->vertCount = n;
        out->rawPositions.assign(n, Point3f(0.0f));
        out->rawTangents.assign(n, Vec4f(1.0f, 0.0f, 0.0f, 1.0f));
    };

    if (prim.has_draco_mesh_compression) {
        const cgltf_draco_mesh_compression& dr = prim.draco_mesh_compression;
        const uint8_t* raw = (data && dr.buffer_view && dr.buffer_view->size > 0)
                                 ? SafeBufferViewData(dr.buffer_view)
                                 : nullptr;
        if (raw == nullptr) return false;
        draco::DecoderBuffer decBuf;
        decBuf.Init(reinterpret_cast<const char*>(raw), dr.buffer_view->size);
        auto gType = draco::Decoder::GetEncodedGeometryType(&decBuf);
        if (!gType.ok()) return false;
        draco::Decoder decoder;
        std::unique_ptr<draco::Mesh> dMesh;
        std::unique_ptr<draco::PointCloud> dPc;
        const draco::PointCloud* pc = nullptr;
        if (gType.value() == draco::TRIANGULAR_MESH) {
            if (auto r = decoder.DecodeMeshFromBuffer(&decBuf); r.ok() && r.value())
                pc = (dMesh = std::move(r).value()).get();
        } else if (gType.value() == draco::POINT_CLOUD) {
            if (auto r = decoder.DecodePointCloudFromBuffer(&decBuf); r.ok() && r.value())
                pc = (dPc = std::move(r).value()).get();
        }
        if (pc == nullptr || pc->num_points() == 0u) return false;
        const uint32_t vCount = static_cast<uint32_t>(pc->num_points());
        initOut(vCount);
        if (dMesh != nullptr && dMesh->num_faces() > 0) {
            out->indices.reserve(static_cast<size_t>(dMesh->num_faces()) * 3u);
            for (draco::FaceIndex::ValueType f = 0; f < dMesh->num_faces(); ++f) {
                const auto& fc = dMesh->face(draco::FaceIndex(f));
                out->indices.insert(out->indices.end(),
                                    {fc[0].value(), fc[1].value(), fc[2].value()});
            }
            out->hasIndices = true;
        }
        bool hasPos = false;
        for (cgltf_size dai = 0; dai < dr.attributes_count; ++dai) {
            const cgltf_attribute& da = dr.attributes[dai];
            const int32_t uid = ArrayIndex(data->accessors, data->accessors_count, da.data);
            const draco::PointAttribute* pa =
                (uid >= 0) ? pc->GetAttributeByUniqueId(static_cast<uint32_t>(uid)) : nullptr;
            if (pa == nullptr) continue;
            const cgltf_accessor* orig = cgltf_find_accessor(&prim, da.type, da.index);
            const int8_t c4 = std::min<int8_t>(pa->num_components(), 4);
            const bool colAlpha =
                pa->num_components() >= 4 || (orig != nullptr && orig->type == cgltf_type_vec4);
            float nScale = 1.0f;
            if (orig != nullptr && orig->normalized != 0 && !pa->normalized()) {
                const draco::DataType dt = pa->data_type();
                nScale = (dt == draco::DT_UINT8)    ? 1.0f / 255.0f
                         : (dt == draco::DT_UINT16) ? 1.0f / 65535.0f
                         : (dt == draco::DT_INT8)   ? 1.0f / 127.0f
                         : (dt == draco::DT_INT16)  ? 1.0f / 32767.0f
                                                    : 1.0f;
            }
            hasPos |= DecodeGltfAttribute(
                da.type, da.index, vCount, static_cast<int>(c4), colAlpha, nScale, false,
                [&](uint32_t v, float* d) {
                    pa->ConvertValue<float>(pa->mapped_index(draco::PointIndex(v)), c4, d);
                },
                [&](uint32_t v, uint32_t* d) {
                    pa->ConvertValue<uint32_t>(pa->mapped_index(draco::PointIndex(v)), c4, d);
                },
                out);
        }
        if (!hasPos) return false;
        for (cgltf_size ai = 0; ai < prim.attributes_count; ++ai)
            PopulateAttributeFromAccessor(prim.attributes[ai], out);
        return true;
    }

    const cgltf_accessor* posAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_position, 0);
    if (posAcc == nullptr || posAcc->count == 0 ||
        (SafeBufferViewData(posAcc->buffer_view) == nullptr && !posAcc->is_sparse))
        return false;
    initOut(static_cast<uint32_t>(posAcc->count));
    for (cgltf_size ai = 0; ai < prim.attributes_count; ++ai)
        PopulateAttributeFromAccessor(prim.attributes[ai], out,
                                      prim.attributes[ai].type != cgltf_attribute_type_position);
    if (prim.indices != nullptr && prim.indices->count > 0 &&
        (SafeBufferViewData(prim.indices->buffer_view) != nullptr || prim.indices->is_sparse)) {
        out->indices.resize(prim.indices->count);
        for (cgltf_size k = 0; k < prim.indices->count; ++k)
            out->indices[k] = static_cast<uint32_t>(cgltf_accessor_read_index(prim.indices, k));
        out->hasIndices = true;
    }
    return true;
}

struct GltfProcBinder {
    ProceduralGraphBuilder builder;
    HostProceduralMaterialBinding binding{};
    bool anyUv1 = false, anyTransform = false, anyUntransformed = false, allTransformsMatch = true;
    cgltf_texture_transform uniformTransform{};
    bool active = false, needsProc = false, nativeUv0 = false, nativeUv1 = false;

    explicit GltfProcBinder(SceneData* out)
        : builder(&out->proceduralNodes, &out->proceduralRampStops) {
        binding.albedoReplace = true;
    }
    void Observe(const GltfTexViewInfo& tv) {
        if (tv.texId < 0) return;
        if (tv.uvSet != 0) anyUv1 = true;
        if (!tv.hasTransform) {
            anyUntransformed = true;
            return;
        }
        if (!anyTransform)
            uniformTransform = tv.transform;
        else if (!TextureTransformsEqual(uniformTransform, tv.transform))
            allTransformsMatch = false;
        anyTransform = true;
    }
    bool UseUniformUv0() const {
        return !anyUv1 && anyTransform && !anyUntransformed && allTransformsMatch;
    }
    void FinalizeMode() { needsProc = anyUv1 || (anyTransform && !UseUniformUv0()); }
    static bool IsNonDefault(const GltfTexViewInfo& tv) {
        return tv.texId >= 0 && (tv.uvSet != 0 || tv.hasTransform);
    }
    int32_t Sample(const GltfTexViewInfo& tv, uint32_t mode, const Vec3f& fb = Vec3f(1.0f)) {
        const int32_t coord =
            (tv.hasTransform || tv.uvSet == 1) ? builder.EmitCoord(tv.uvSet == 1 ? 6u : 2u) : -1;
        const int32_t uvNode =
            tv.hasTransform
                ? builder.EmitUvTransform(
                      coord, Vec2f(tv.transform.scale[0], tv.transform.scale[1]),
                      -tv.transform.rotation, Vec2f(tv.transform.offset[0], tv.transform.offset[1]),
                      Vec2f(0.0f), tv.uvSet)
                : coord;
        return builder.EmitImage(tv.texId, uvNode, mode, fb, 1.0f, tv.uvSet);
    }
    int32_t Mul(int32_t a, const Vec3f& s, float alpha = 1.0f) {
        return builder.EmitMath(1u, a, -1, -1, Vec3f(1.0f), s, 1.0f, alpha);
    }
    void BindNode(ProceduralChannel ch, int32_t nodeId) {
        if (BindProceduralChannel(&binding, ch, nodeId)) active = true;
    }
};

bool BindGltfTexView(GltfProcBinder* b, const GltfTexViewInfo& tv, int32_t* nativeTexId,
                     std::optional<ProceduralChannel> ch = std::nullopt, uint32_t mode = 0u,
                     const Vec3f& scale = Vec3f(1.0f), float scaleA = 1.0f, bool mul = true,
                     const Vec3f& fb = Vec3f(1.0f), float remapLo = 0.0f) {
    if (tv.texId < 0) return false;
    if (b->needsProc && ch.has_value() && GltfProcBinder::IsNonDefault(tv)) {
        int32_t node = b->Sample(tv, mode, fb);
        if (remapLo > 0.0f) {
            node = b->builder.EmitMath(12u, node, -1, -1, Vec3f(0.0f), Vec3f(1.0f), 0.0f, 1.0f,
                                       Vec3f(remapLo, scale.x, 0.0f));
        } else if (mul) {
            node = b->Mul(node, scale, scaleA);
        }
        b->BindNode(*ch, node);
        if (nativeTexId != nullptr) *nativeTexId = -1;
        return true;
    }
    if (nativeTexId != nullptr) {
        *nativeTexId = tv.texId;
        (tv.uvSet == 1 ? b->nativeUv1 : b->nativeUv0) = true;
    }
    return false;
}

struct GltfMatViews {
    GltfTexViewInfo base{}, mr{}, sgCol{}, sgGloss{}, norm{}, occ{}, emit{};
    GltfTexViewInfo coat{}, coatR{}, coatN{}, sheenC{}, sheenR{}, irid{}, iridT{};
    GltfTexViewInfo trans{}, volT{}, aniso{}, specF{}, specC{}, dt{}, dtC{};
};

struct GltfExtFlags {
    bool spec = false, coat = false, sheen = false, irid = false, aniso = false, trans = false,
         dt = false;
};

void ApplyGltfPbrExtensions(const cgltf_material& m, const GltfMatViews& tv, const GltfExtFlags& fl,
                            GltfProcBinder* binder, GpuMaterial* gm, GpuMaterialExt* ext) {
    using PC = ProceduralChannel;
    auto bindN = [&](const GltfTexViewInfo& t, int32_t* d) { BindGltfTexView(binder, t, d); };
    auto bindS = [&](const GltfTexViewInfo& t, int32_t* d, PC ch, uint32_t md, float s) {
        return BindGltfTexView(binder, t, d, ch, md, Vec3f(s), s);
    };
    const auto& cc = m.clearcoat;
    const auto& sh = m.sheen;
    const auto& ir = m.iridescence;
    const auto& dt = m.diffuse_transmission;

    if (fl.spec) {
        gm->specularFactor = Clamp(m.specular.specular_factor, 0.0f, 1.0f);
        gm->specular = ToVec3(m.specular.specular_color_factor);
        bindN(tv.specC, &gm->specularTexId);
        bindN(tv.specF, &ext->specularFactorTexId);
    }
    if (fl.coat) {
        gm->clearcoat = Clamp(cc.clearcoat_factor, 0.0f, 1.0f);
        gm->clearcoatRoughness = Clamp(cc.clearcoat_roughness_factor, 0.02f, 1.0f);
        bindS(tv.coat, &ext->coatTexId, PC::kClearcoat, 1u, gm->clearcoat);
        bindS(tv.coatR, &ext->coatRoughTexId, PC::kClearcoatRough, 2u, gm->clearcoatRoughness);
        bindN(tv.coatN, &ext->coatNormalTexId);
        if (tv.coatN.texId >= 0) ext->coatNormalScale = cc.clearcoat_normal_texture.scale;
    }
    if (fl.sheen) {
        gm->sheenColor = ToVec3(sh.sheen_color_factor);
        gm->sheenRoughness = Clamp(sh.sheen_roughness_factor, 0.02f, 1.0f);
        BindGltfTexView(binder, tv.sheenC, &ext->sheenColorTexId, PC::kSheen, 0u, gm->sheenColor);
        bindS(tv.sheenR, &ext->sheenRoughTexId, PC::kSheenRough, 4u, gm->sheenRoughness);
    }
    if (fl.irid) {
        gm->iridescence = Clamp(ir.iridescence_factor, 0.0f, 1.0f);
        gm->iridescenceIor = std::max(1.01f, ir.iridescence_ior);
        gm->iridescenceThicknessNm = std::max(1.0f, ir.iridescence_thickness_max);
        ext->iridescenceThicknessMinNm = std::max(0.0f, ir.iridescence_thickness_min);
        bindS(tv.irid, &ext->iridescenceTexId, PC::kIridescence, 1u, gm->iridescence);
        BindGltfTexView(binder, tv.iridT, &ext->iridescenceThickTexId, PC::kIridescenceThick, 2u,
                        Vec3f(gm->iridescenceThicknessNm), gm->iridescenceThicknessNm, true,
                        Vec3f(1.0f), ext->iridescenceThicknessMinNm);
    }
    if (fl.aniso) {
        ext->anisotropyRotation = m.anisotropy.anisotropy_rotation;
        bindN(tv.aniso, &ext->anisotropyTexId);
    }
    if (fl.trans) {
        ext->transmissionWeight = Clamp(m.transmission.transmission_factor, 0.0f, 1.0f);
        bindN(tv.trans, &ext->transmissionTexId);
    }
    if (fl.dt) {
        ext->diffuseTransmissionWeight = Clamp(dt.diffuse_transmission_factor, 0.0f, 1.0f);
        ext->diffuseTransmissionColor = ToVec3(dt.diffuse_transmission_color_factor);
        bindN(tv.dt, &ext->diffuseTransmissionTexId);
        bindN(tv.dtC, &ext->diffuseTransmissionColorTexId);
    }
}

struct GltfBaseParams {
    Vec3f baseColor{0.8f};
    Vec3f specColor{0.04f};
    float alphaFactor = 1.0f;
    float metallic = 0.0f;
    float roughness = 0.5f;
    bool useSG = false;
};

void LoadGltfMaterialViews(GltfLoadContext* ctx, const cgltf_material& m, bool lit,
                           TextureMipMode baseMip, SceneTextureCache& imgCache,
                           std::unordered_map<uint64_t, int32_t>& imgMemo,
                           std::unordered_map<uint64_t, int32_t>& sgRoughMemo,
                           GltfProcBinder* binder, GltfBaseParams* outBase, GltfMatViews* outTv) {
    const cgltf_data* data = ctx->data;
    SceneData* out = ctx->out;
    auto loadTv = [&](const cgltf_texture_view& view, bool srgb, bool cond = true,
                      TextureMipMode mip = TextureMipMode::kStandard) {
        if (!cond) return GltfTexViewInfo{};
        const GltfTexViewInfo info =
            ParseGltfTexView(&view, LoadGltfTexture(ctx->baseDir, data, view.texture, srgb,
                                                    imgCache, imgMemo, out, mip));
        binder->Observe(info);
        return info;
    };

    GltfBaseParams bp{};
    GltfMatViews tv{};
    if (m.has_pbr_specular_glossiness) {
        bp.useSG = true;
        const auto& sg = m.pbr_specular_glossiness;
        bp.baseColor = ToVec3(sg.diffuse_factor);
        bp.alphaFactor = sg.diffuse_factor[3];
        bp.roughness = Clamp(1.0f - sg.glossiness_factor, 0.02f, 1.0f);
        bp.specColor = ToVec3(sg.specular_factor);
        tv.base = loadTv(sg.diffuse_texture, true, true, baseMip);
        tv.sgCol = loadTv(sg.specular_glossiness_texture, true, lit);
        if (tv.sgCol.texId >= 0) {
            tv.sgGloss =
                ParseGltfTexView(&sg.specular_glossiness_texture,
                                 BuildSpecGlossRoughnessTexture(
                                     tv.sgCol.texId, sg.glossiness_factor, out, sgRoughMemo));
        }
    } else if (m.has_pbr_metallic_roughness) {
        const auto& p = m.pbr_metallic_roughness;
        bp.baseColor = ToVec3(p.base_color_factor);
        bp.alphaFactor = p.base_color_factor[3];
        bp.metallic = p.metallic_factor;
        bp.roughness = p.roughness_factor;
        tv.base = loadTv(p.base_color_texture, true, true, baseMip);
        tv.mr = loadTv(p.metallic_roughness_texture, false, lit);
    }

    const auto& cc = m.clearcoat;
    const auto& sh = m.sheen;
    const auto& ir = m.iridescence;
    const auto& dt = m.diffuse_transmission;
    const auto kTok = TextureMipMode::kNormalToksvig;
    const bool hasSpecExt = lit && !bp.useSG && m.has_specular;
    const bool hasDtExt = lit && m.has_diffuse_transmission != 0;

    tv.norm = loadTv(m.normal_texture, false, lit, kTok);
    tv.occ = loadTv(m.occlusion_texture, false, lit);
    tv.emit = loadTv(m.emissive_texture, true, lit);
    tv.coat = loadTv(cc.clearcoat_texture, false, lit && m.has_clearcoat);
    tv.coatR = loadTv(cc.clearcoat_roughness_texture, false, lit && m.has_clearcoat);
    tv.coatN = loadTv(cc.clearcoat_normal_texture, false, lit && m.has_clearcoat, kTok);
    tv.sheenC = loadTv(sh.sheen_color_texture, true, lit && m.has_sheen);
    tv.sheenR = loadTv(sh.sheen_roughness_texture, false, lit && m.has_sheen);
    tv.irid = loadTv(ir.iridescence_texture, false, lit && m.has_iridescence);
    tv.iridT = loadTv(ir.iridescence_thickness_texture, false, lit && m.has_iridescence);
    tv.trans = loadTv(m.transmission.transmission_texture, false, lit && m.has_transmission);
    tv.volT = loadTv(m.volume.thickness_texture, false, lit && m.has_volume);
    tv.aniso = loadTv(m.anisotropy.anisotropy_texture, false, lit && m.has_anisotropy);
    tv.specF = loadTv(m.specular.specular_texture, false, hasSpecExt);
    tv.specC = loadTv(m.specular.specular_color_texture, true, hasSpecExt);
    tv.dt = loadTv(dt.diffuse_transmission_texture, false, hasDtExt);
    tv.dtC = loadTv(dt.diffuse_transmission_color_texture, true, hasDtExt);
    binder->FinalizeMode();
    *outBase = bp;
    *outTv = tv;
}

void BuildGltfBaseAndVolume(const cgltf_material& m, const GltfBaseParams& bp,
                            const GltfMatViews& tv, const GltfExtFlags& fl, bool isUnlit,
                            bool pureGlass, GltfProcBinder* binder, GpuMaterial* gm,
                            GpuMaterialExt* ext) {
    const bool lit = !isUnlit;
    const float ior = m.has_ior ? m.ior.ior : 1.5f;
    if (isUnlit) {
        *gm = MakeMatteMaterial(bp.baseColor);
        gm->flags |= kMatFlagUnlit;
    } else if (pureGlass) {
        const float gR = (bp.roughness > 0.01f) ? Clamp(bp.roughness, 0.0f, 1.0f) : 0.0f;
        *gm = MakeGlassMaterial(
            bp.baseColor * Clamp(m.transmission.transmission_factor, 0.0f, 1.0f), ior, gR);
    } else if (bp.useSG && !fl.trans && !fl.coat && !fl.sheen && !fl.irid && !fl.aniso && !fl.dt) {
        const float rB = (tv.sgGloss.texId >= 0) ? 1.0f : Clamp(bp.roughness, 0.02f, 1.0f);
        *gm = MakeSubstrateMaterial(bp.baseColor, bp.specColor, rB, rB);
    } else {
        const float rB =
            (bp.useSG && tv.sgGloss.texId >= 0) ? 1.0f : Clamp(bp.roughness, 0.02f, 1.0f);
        float rU = rB;
        if (m.has_anisotropy && m.anisotropy.anisotropy_strength > 0.0f) {
            const float s = Clamp(m.anisotropy.anisotropy_strength, 0.0f, 1.0f);
            rU = Clamp(std::sqrt(Lerp(s * s, rB * rB, 1.0f)), 0.02f, 1.0f);
        }
        *gm = MakePrincipledMaterial(bp.baseColor, Clamp(bp.metallic, 0.0f, 1.0f), rU, ior, rB);
        if (bp.useSG) {
            gm->specular = bp.specColor;
            gm->specularFactor = 1.0f;
        }
        ApplyGltfPbrExtensions(m, tv, fl, binder, gm, ext);
    }
    if (lit && bp.useSG) BindGltfTexView(binder, tv.sgCol, &gm->specularTexId);

    if (lit && (pureGlass || fl.trans || fl.dt)) {
        if (!m.has_volume || (m.volume.thickness_factor <= 0.0f && tv.volT.texId < 0)) {
            gm->flags |= kMatFlagThinWalled;
        } else {
            gm->layerThickness = std::max(0.0f, m.volume.thickness_factor);
            BindGltfTexView(binder, tv.volT, &ext->thicknessTexId);
            if (const float d = m.volume.attenuation_distance; std::isfinite(d) && d > 1e-6f) {
                gm->attenuationSigma =
                    ComputeBeerLambertSigma(ToVec3(m.volume.attenuation_color), d);
            }
        }
    }
    if (lit && m.has_dispersion && m.dispersion.dispersion > 0.0f)
        gm->dispersionAbbe = Clamp(20.0f / m.dispersion.dispersion, 10.0f, 100.0f);
}

void BindGltfBaseAndRoughnessChannels(const cgltf_material& m, const GltfBaseParams& bp,
                                      const GltfMatViews& tv, bool lit, GltfProcBinder* binder,
                                      GpuMaterial* gm, GpuMaterialExt* ext) {
    using PC = ProceduralChannel;
    const bool routeBase = binder->needsProc && GltfProcBinder::IsNonDefault(tv.base);
    const bool routeOcc = binder->needsProc && lit && GltfProcBinder::IsNonDefault(tv.occ);
    if (lit && tv.occ.texId >= 0)
        ext->occlusionStrength = Clamp(m.occlusion_texture.scale, 0.0f, 1.0f);
    if (routeBase || routeOcc) {
        int32_t alb = (tv.base.texId >= 0)
                          ? binder->Mul(binder->Sample(tv.base, 0u), bp.baseColor, bp.alphaFactor)
                          : binder->builder.EmitConstant(bp.baseColor, bp.alphaFactor);
        if (routeOcc) {
            const int32_t mod =
                binder->builder.EmitMix(binder->Sample(tv.occ, 1u), -1, -1, Vec3f(0.0f),
                                        Vec3f(1.0f), 1.0f - ext->occlusionStrength, 0u);
            alb = binder->builder.EmitMath(1u, alb, mod, -1, Vec3f(1.0f), Vec3f(1.0f));
        } else if (lit) {
            BindGltfTexView(binder, tv.occ, &ext->occlusionTexId);
        }
        binder->BindNode(PC::kAlbedo, alb);
        if (tv.base.texId >= 0 && m.alpha_mode != cgltf_alpha_mode_opaque) {
            binder->BindNode(PC::kOpacity,
                             (m.alpha_mode == cgltf_alpha_mode_mask || bp.alphaFactor >= 0.9999f)
                                 ? binder->Sample(tv.base, 0u)
                                 : binder->Mul(binder->Sample(tv.base, 4u), Vec3f(bp.alphaFactor),
                                               bp.alphaFactor));
        }
    } else {
        BindGltfTexView(binder, tv.base, &gm->albedoTexId);
        if (lit) BindGltfTexView(binder, tv.occ, &ext->occlusionTexId);
    }

    if (lit && bp.useSG && tv.sgGloss.texId >= 0) {
        if (!BindGltfTexView(binder, tv.sgGloss, &ext->roughnessUTexId, PC::kRoughness, 2u,
                             Vec3f(1.0f), 1.0f, false))
            ext->roughnessVTexId = ext->roughnessUTexId;
    } else if (lit && !bp.useSG && tv.mr.texId >= 0) {
        if (BindGltfTexView(binder, tv.mr, &gm->roughMetalTexId, PC::kRoughness, 2u,
                            Vec3f(Clamp(bp.roughness, 0.02f, 1.0f)),
                            Clamp(bp.roughness, 0.02f, 1.0f))) {
            BindGltfTexView(binder, tv.mr, nullptr, PC::kMetallic, 3u,
                            Vec3f(Clamp(bp.metallic, 0.0f, 1.0f)), Clamp(bp.metallic, 0.0f, 1.0f));
        }
    }
}

void ApplyGltfNormalEmitAndAlpha(const cgltf_material& m, const GltfBaseParams& bp,
                                 const GltfMatViews& tv, bool lit, SceneData* out,
                                 GltfProcBinder* binder, GpuMaterial* gm, GpuMaterialExt* ext,
                                 Vec3f* outEmit, bool* outSkipTransparent) {
    using PC = ProceduralChannel;
    Vec3f emit(0.0f);
    if (lit) {
        gm->normalScale = (tv.norm.texId >= 0) ? m.normal_texture.scale : 1.0f;
        if (!BindGltfTexView(binder, tv.norm, &gm->normalTexId, PC::kNormal, 5u, Vec3f(1.0f), 1.0f,
                             false, Vec3f(0.0f, 0.0f, 1.0f))) {
            BindNormalTextureWithFlags(gm, out->textures, gm->normalTexId);
        }
        emit = ToVec3(m.emissive_factor) *
               (m.has_emissive_strength ? m.emissive_strength.emissive_strength : 1.0f);
        if (Luminance(emit) > 0.0f) {
            const bool procEm =
                BindGltfTexView(binder, tv.emit, &gm->emissiveTexId, PC::kEmission, 0u, emit);
            ApplyMaterialEmissionExt(gm, ext, procEm ? Vec3f(1.0f) : emit, 1.0f);
        }
    }

    bool skipTransparent = false;
    if (m.alpha_mode == cgltf_alpha_mode_mask) {
        gm->flags |= kMatFlagAlphaMask;
        gm->alphaCutoff =
            (bp.alphaFactor > 1e-6f) ? Clamp(m.alpha_cutoff / bp.alphaFactor, 0.0f, 1.001f) : 2.0f;
        skipTransparent = (tv.base.texId < 0 && bp.alphaFactor < m.alpha_cutoff);
    } else if (m.alpha_mode == cgltf_alpha_mode_blend) {
        gm->flags |= kMatFlagAlphaBlend;
        gm->opacity = Clamp(bp.alphaFactor, 0.0f, 1.0f);
        skipTransparent = (tv.base.texId < 0 && bp.alphaFactor <= 1e-4f);
    }
    if (m.double_sided) gm->flags |= kMatFlagDoubleSided;
    if (binder->nativeUv1 && !binder->nativeUv0) ext->uvSetMask |= 1u;
    *outEmit = emit;
    *outSkipTransparent = skipTransparent;
}

GltfMatMeta ConvertSingleGltfMaterial(GltfLoadContext* ctx, const cgltf_material& m,
                                      SceneTextureCache& imgCache,
                                      std::unordered_map<uint64_t, int32_t>& imgMemo,
                                      std::unordered_map<uint64_t, int32_t>& sgRoughMemo) {
    SceneData* out = ctx->out;
    const bool isUnlit = (m.unlit != 0);
    const bool lit = !isUnlit;
    const TextureMipMode baseMip =
        (m.alpha_mode == cgltf_alpha_mode_mask || m.alpha_mode == cgltf_alpha_mode_blend)
            ? TextureMipMode::kPremultipliedAlpha
            : TextureMipMode::kStandard;

    GltfProcBinder binder(out);
    GltfBaseParams bp{};
    GltfMatViews tv{};
    LoadGltfMaterialViews(ctx, m, lit, baseMip, imgCache, imgMemo, sgRoughMemo, &binder, &bp, &tv);

    GpuMaterial gm{};
    GpuMaterialExt ext{};
    InitDefaultMaterialExt(&ext);
    auto hasExt = [&](bool flag, float val, const GltfTexViewInfo& t) {
        return lit && flag && (val > 0.0f || t.texId >= 0);
    };

    const bool hasSpecExt = lit && !bp.useSG && m.has_specular;
    const bool hasDtExt = lit && m.has_diffuse_transmission != 0;
    const GltfExtFlags fl{
        hasSpecExt,
        hasExt(m.has_clearcoat, m.clearcoat.clearcoat_factor, tv.coat),
        hasExt(m.has_sheen, Luminance(ToVec3(m.sheen.sheen_color_factor)), tv.sheenC),
        hasExt(m.has_iridescence, m.iridescence.iridescence_factor, tv.irid),
        hasExt(m.has_anisotropy, m.anisotropy.anisotropy_strength, tv.aniso) ||
            (lit && m.has_anisotropy && std::fabs(m.anisotropy.anisotropy_rotation) > 1e-6f),
        hasExt(m.has_transmission, m.transmission.transmission_factor, tv.trans),
        hasExt(hasDtExt, m.diffuse_transmission.diffuse_transmission_factor, tv.dt)};
    const bool pureGlass = fl.trans && !bp.useSG && bp.metallic <= 1e-4f && tv.mr.texId < 0 &&
                           m.transmission.transmission_factor >= 0.999f && tv.trans.texId < 0 &&
                           !fl.coat && !fl.sheen && !fl.irid && !fl.aniso && !fl.spec && !fl.dt &&
                           !binder.needsProc;

    BuildGltfBaseAndVolume(m, bp, tv, fl, isUnlit, pureGlass, &binder, &gm, &ext);
    BindGltfBaseAndRoughnessChannels(m, bp, tv, lit, &binder, &gm, &ext);

    Vec3f emit(0.0f);
    bool skipTransparent = false;
    ApplyGltfNormalEmitAndAlpha(m, bp, tv, lit, out, &binder, &gm, &ext, &emit, &skipTransparent);

    const uint32_t sceneMatId = FinalizeSceneMaterial(out, gm, &ext, &binder.binding);
    return GltfMatMeta{sceneMatId,
                       emit,
                       Luminance(emit) > 0.0f ? tv.emit : GltfTexViewInfo{},
                       skipTransparent,
                       binder.UseUniformUv0(),
                       binder.uniformTransform,
                       bp.alphaFactor,
                       m.alpha_mode,
                       m.alpha_cutoff,
                       tv.base.texId >= 0};
}

void ConvertGltfMaterials(GltfLoadContext* ctx) {
    SceneTextureCache imgCache;
    std::unordered_map<uint64_t, int32_t> imgMemo, sgRoughMemo;
    ctx->gltfMatToSceneMatId.assign(ctx->data->materials_count, 0u);
    ctx->defaultMatId = ctx->out->AddMaterial(MakePrincipledMaterial(Vec3f(0.8f), 0.0f, 0.5f));
    for (cgltf_size i = 0; i < ctx->data->materials_count; ++i) {
        const cgltf_material& m = ctx->data->materials[i];
        GltfMatMeta meta = ConvertSingleGltfMaterial(ctx, m, imgCache, imgMemo, sgRoughMemo);
        ctx->gltfMatToSceneMatId[i] = meta.matId;
        ctx->matMetaMap[&m] = meta;
    }
}

void ConvertGltfAnimations(GltfLoadContext* ctx) {
    const cgltf_data* data = ctx->data;
    SceneData* out = ctx->out;

    ctx->animatedGltfLights.assign(data->lights_count, 0u);
    ctx->gltfLightToPunctualIdx.assign(data->lights_count, -1);
    ctx->gltfCamToSceneCamIdx.assign(data->cameras_count, -1);
    ctx->hasAnimOrDeform = data->animations_count > 0 || data->skins_count > 0;
    for (cgltf_size mi = 0; !ctx->hasAnimOrDeform && mi < data->meshes_count; ++mi)
        for (cgltf_size pi = 0; pi < data->meshes[mi].primitives_count; ++pi)
            if (data->meshes[mi].primitives[pi].targets_count > 0) ctx->hasAnimOrDeform = true;
    if (!ctx->hasAnimOrDeform || data->nodes_count == 0) return;

    out->animation.nodes.resize(data->nodes_count);
    out->animation.skins.resize(data->skins_count);
    for (cgltf_size si = 0; si < data->skins_count; ++si) {
        const cgltf_skin& gs = data->skins[si];
        AnimSkin& sk = out->animation.skins[si];
        sk.jointNodes.resize(gs.joints_count, -1);
        sk.inverseBindMatrices.resize(gs.joints_count, Mat4f::Identity());
        for (cgltf_size ji = 0; ji < gs.joints_count; ++ji) {
            sk.jointNodes[ji] = ArrayIndex(data->nodes, data->nodes_count, gs.joints[ji]);
            if (gs.inverse_bind_matrices != nullptr) {
                cgltf_float m16[16]{};
                cgltf_accessor_read_float(gs.inverse_bind_matrices, ji, m16, 16);
                sk.inverseBindMatrices[ji] = Mat4f::FromColMajor(m16);
            }
        }
    }

    for (cgltf_size ni = 0; ni < data->nodes_count; ++ni) {
        const cgltf_node& gn = data->nodes[ni];
        AnimNode& an = out->animation.nodes[ni];
        an.parentIdx = ArrayIndex(data->nodes, data->nodes_count, gn.parent);
        an.skinIdx = ArrayIndex(data->skins, data->skins_count, gn.skin);
        if (gn.has_matrix) {
            const Mat4f lm = Mat4f::FromColMajor(gn.matrix);
            an.hasBaseMatrix = true;
            an.baseMatrix = Affine3x4::FromMat4f(lm);
            const GpuDecomposedTransform d = DecomposeAffine3x4ToSRT(lm.Data(), 0.0f);
            an.baseT = Vec3f(d.tx, d.ty, d.tz);
            const float q[4] = {d.qx, d.qy, d.qz, d.qw};
            std::memcpy(an.baseR, q, sizeof(q));
            an.baseS = Vec3f(d.sx, d.sy, d.sz);
        } else {
            if (gn.has_translation) an.baseT = ToVec3(gn.translation);
            if (gn.has_rotation) std::memcpy(an.baseR, gn.rotation, sizeof(an.baseR));
            if (gn.has_scale) an.baseS = ToVec3(gn.scale);
        }
        if (gn.weights_count > 0 && gn.weights != nullptr)
            an.baseMorphWeights.assign(gn.weights, gn.weights + gn.weights_count);
        else if (gn.mesh != nullptr && gn.mesh->weights_count > 0 && gn.mesh->weights != nullptr)
            an.baseMorphWeights.assign(gn.mesh->weights, gn.mesh->weights + gn.mesh->weights_count);
    }

    for (cgltf_size ai = 0; ai < data->animations_count; ++ai) {
        const cgltf_animation& ga = data->animations[ai];
        AnimClip clip{};
        if (ga.name != nullptr && ga.name[0] != '\0') clip.name = ga.name;
        clip.samplers.resize(ga.samplers_count);
        for (cgltf_size si = 0; si < ga.samplers_count; ++si) {
            const cgltf_animation_sampler& gs = ga.samplers[si];
            AnimSampler& dst = clip.samplers[si];
            dst.interp = (gs.interpolation == cgltf_interpolation_type_step) ? AnimInterpType::kStep
                         : (gs.interpolation == cgltf_interpolation_type_cubic_spline)
                             ? AnimInterpType::kCubicSpline
                             : AnimInterpType::kLinear;
            if (gs.input != nullptr && gs.input->count > 0) {
                dst.times.resize(gs.input->count);
                cgltf_accessor_unpack_floats(gs.input, dst.times.data(), dst.times.size());
                for (float t : dst.times)
                    clip.duration = std::max(clip.duration, t);
            }
            if (gs.output != nullptr && gs.output->count > 0) {
                const cgltf_size comp = cgltf_num_components(gs.output->type);
                dst.components = static_cast<uint32_t>(std::max<cgltf_size>(1, comp));
                dst.values.resize(gs.output->count * dst.components);
                if (comp > 0)
                    cgltf_accessor_unpack_floats(gs.output, dst.values.data(), dst.values.size());
            }
        }

        const size_t pendingStart = ctx->pendingPointerChannels.size();
        const size_t clipOutIdx = out->animation.clips.size();
        for (cgltf_size ci = 0; ci < ga.channels_count; ++ci) {
            const cgltf_animation_channel& gc = ga.channels[ci];
            const int32_t sampIdx = ArrayIndex(ga.samplers, ga.samplers_count, gc.sampler);
            if (sampIdx < 0) continue;

            bool handledPtr = false;
            for (cgltf_size ei = 0; ei < gc.extensions_count; ++ei) {
                const cgltf_extension& ext = gc.extensions[ei];
                std::string ptrStr;
                AnimPropertyTarget tgt = AnimPropertyTarget::kNone;
                uint32_t rawIdx = 0u;
                if (ext.name != nullptr && ext.data != nullptr &&
                    std::strcmp(ext.name, "KHR_animation_pointer") == 0 &&
                    TryExtractJsonString(std::string(ext.data), "pointer", &ptrStr) &&
                    ParseKhrAnimationPointer(ptrStr, &tgt, &rawIdx)) {
                    ctx->pendingPointerChannels.push_back(
                        {clipOutIdx, tgt, rawIdx, static_cast<uint32_t>(sampIdx)});
                    if (IsLightPointerTarget(tgt) && rawIdx < ctx->animatedGltfLights.size())
                        ctx->animatedGltfLights[rawIdx] = 1u;
                    handledPtr = true;
                }
            }
            if (handledPtr) continue;

            const int32_t nodeIdx = ArrayIndex(data->nodes, data->nodes_count, gc.target_node);
            if (nodeIdx < 0 || gc.target_path < cgltf_animation_path_type_translation ||
                gc.target_path > cgltf_animation_path_type_weights) {
                continue;
            }
            static constexpr std::array<AnimPathType, 4> kPaths = {
                AnimPathType::kTranslation, AnimPathType::kRotation, AnimPathType::kScale,
                AnimPathType::kWeights};
            clip.channels.push_back({nodeIdx,
                                     kPaths[static_cast<size_t>(
                                         gc.target_path - cgltf_animation_path_type_translation)],
                                     static_cast<uint32_t>(sampIdx)});
        }
        if (!clip.channels.empty() || ctx->pendingPointerChannels.size() > pendingStart)
            out->animation.clips.push_back(std::move(clip));
    }
}

template <typename Fn>
void ForEachTriangleIndex(cgltf_primitive_type type, const DecodedPrimData& decoded, Fn&& fn) {
    auto idxAt = [&](size_t k) {
        return decoded.hasIndices ? decoded.indices[k] : static_cast<uint32_t>(k);
    };
    const size_t n =
        decoded.hasIndices ? decoded.indices.size() : static_cast<size_t>(decoded.vertCount);
    if (type == cgltf_primitive_type_triangles) {
        for (size_t k = 0u; k + 2u < n; k += 3u)
            fn(idxAt(k), idxAt(k + 1u), idxAt(k + 2u));
    } else if (type == cgltf_primitive_type_triangle_strip) {
        for (size_t k = 0u; k + 2u < n; ++k) {
            const size_t o = k & 1u;
            fn(idxAt(k), idxAt(k + 1u + o), idxAt(k + 2u - o));
        }
    } else if (type == cgltf_primitive_type_triangle_fan && n >= 3u) {
        for (size_t k = 1u; k + 1u < n; ++k)
            fn(idxAt(0u), idxAt(k), idxAt(k + 1u));
    }
}

DeformableMeshBinding BuildDeformableBinding(const cgltf_primitive& prim,
                                             const DecodedPrimData& decoded, int32_t animNodeIdx,
                                             uint32_t triStart, bool* outMorphHasTangents) {
    const uint32_t vCount = decoded.vertCount;
    DeformableMeshBinding dm{};
    dm.nodeIdx = animNodeIdx;
    dm.triStart = triStart;
    dm.restVerts.resize(vCount);
    std::vector<Normal3f> fbNorms;
    std::vector<uint8_t> fbValid;
    if (!decoded.hasNormals &&
        (decoded.hasIndices ? decoded.indices.size() : static_cast<size_t>(vCount)) >= 3u) {
        AccumulateSmoothVertexNormals(
            vCount, decoded.rawPositions,
            [&](auto&& fn) { ForEachTriangleIndex(prim.type, decoded, fn); }, &fbNorms, &fbValid);
    }
    for (uint32_t v = 0u; v < vCount; ++v) {
        auto& rv = dm.restVerts[v];
        rv.basePos = decoded.rawPositions[v];
        rv.baseNormal =
            (decoded.hasNormals && LengthSquared(decoded.rawNormals[v]) > 1e-12f)
                ? decoded.rawNormals[v]
                : ((v < fbValid.size() && fbValid[v] != 0u) ? fbNorms[v]
                                                            : Normal3f(0.0f, 1.0f, 0.0f));
        rv.baseTangent = decoded.rawTangents[v];
        if (!decoded.hasSkinWeights) continue;
        float wSum = 0.0f;
        for (size_t k = 0u; k < 8u; ++k) {
            rv.joints[k] = decoded.joints[v][k];
            rv.weights[k] = std::max(0.0f, decoded.weights[v][k]);
            wSum += rv.weights[k];
        }
        if (wSum > 1e-6f)
            for (float& w : rv.weights)
                w /= wSum;
    }
    for (cgltf_size ti = 0; ti < prim.targets_count; ++ti) {
        MorphTargetData mt{};
        for (cgltf_size ai = 0; ai < prim.targets[ti].attributes_count; ++ai) {
            const cgltf_attribute& ta = prim.targets[ti].attributes[ai];
            std::vector<Vec3f>* dst = (ta.data == nullptr)                         ? nullptr
                                      : (ta.type == cgltf_attribute_type_position) ? &mt.posDeltas
                                      : (ta.type == cgltf_attribute_type_normal) ? &mt.normalDeltas
                                      : (ta.type == cgltf_attribute_type_tangent)
                                          ? &mt.tangentDeltas
                                          : nullptr;
            if (dst == nullptr) continue;
            if (ta.type == cgltf_attribute_type_tangent) *outMorphHasTangents = true;
            dst->assign(vCount, Vec3f(0.0f));
            const cgltf_size cnt = std::min<cgltf_size>(vCount, ta.data->count);
            for (cgltf_size v = 0; v < cnt; ++v) {
                float d[3]{};
                cgltf_accessor_read_float(ta.data, v, d, 3);
                (*dst)[v] = ToVec3(d);
            }
        }
        dm.morphTargets.push_back(std::move(mt));
    }
    return dm;
}

void EmitGltfPointOrLinePrimitive(const cgltf_primitive& prim, const DecodedPrimData& decoded,
                                  const std::vector<Point3f>& positions,
                                  const std::vector<Normal3f>& normals, uint32_t primMatId,
                                  float primRadius, SceneData* out) {
    const uint32_t vCount = decoded.vertCount;
    auto idxAt = [&](size_t k) {
        return decoded.hasIndices ? decoded.indices[k] : static_cast<uint32_t>(k);
    };
    const size_t sCount = decoded.hasIndices ? decoded.indices.size() : static_cast<size_t>(vCount);
    if (prim.type == cgltf_primitive_type_points) {
        for (size_t k = 0u; k < sCount; ++k) {
            const uint32_t vi = idxAt(k);
            if (vi >= vCount) continue;
            const Point3f& p = positions[vi];
            const Normal3f n = (decoded.hasNormals && LengthSquared(normals[vi]) > 1e-12f)
                                   ? normals[vi]
                                   : Normal3f(0.0f);
            out->analyticPrims.push_back(GpuAnalyticPrim{
                static_cast<uint32_t>(AnalyticPrimType::kPoint), primMatId, 0u, 0u, p.x, p.y, p.z,
                primRadius, n.x, n.y, n.z, kInvalidExtraIndex, kInvalidExtraIndex, 0u, 0u, 0u});
        }
        return;
    }
    if (sCount < 2u) return;
    auto emitSeg = [&](uint32_t ia, uint32_t ib) {
        if (ia >= vCount || ib >= vCount) return;
        const Point3f &a = positions[ia], &b = positions[ib];
        if (LengthSquared(b - a) <= 1e-16f) return;
        const float w = 2.0f * primRadius;
        out->AddCurve(GpuCurve{a, w, Point3f(Lerp(1.0f / 3.0f, Vec3f(a), Vec3f(b))), w,
                               Point3f(Lerp(2.0f / 3.0f, Vec3f(a), Vec3f(b))), primMatId, b,
                               PackCurveFlags(CurveBasis::kBezier, CurveType::kCylinder)});
    };
    const size_t step = (prim.type == cgltf_primitive_type_lines) ? 2u : 1u;
    for (size_t k = 0u; k + 1u < sCount; k += step)
        emitSeg(idxAt(k), idxAt(k + 1u));
    if (prim.type == cgltf_primitive_type_line_loop && sCount >= 3u)
        emitSeg(idxAt(sCount - 1u), idxAt(0u));
}

void ConvertGltfMeshes(GltfLoadContext* ctx, const cgltf_mesh* mesh, const Mat4f& worldMat,
                       HostTriangleMesh* dstMesh, int32_t animNodeIdx = -1,
                       bool nodeHasSkin = false) {
    SceneData* out = ctx->out;
    int32_t nextBlasLightId = 0;
    const float primRadius = std::max(1e-5f, ctx->opts.pointRadius);
    const Mat4f invMat = worldMat.Inverse();
    const bool flipWinding = (worldMat.Determinant3x3() < 0.0f);

    for (cgltf_size pi = 0; pi < mesh->primitives_count; ++pi) {
        const cgltf_primitive& prim = mesh->primitives[pi];
        const bool isTri = IsTriPrim(prim.type);
        const bool isLine = prim.type == cgltf_primitive_type_lines ||
                            prim.type == cgltf_primitive_type_line_strip ||
                            prim.type == cgltf_primitive_type_line_loop;
        const bool isPoint = prim.type == cgltf_primitive_type_points;
        if (!isTri && !isLine && !isPoint) continue;

        GltfMatMeta meta{};
        meta.matId = ctx->defaultMatId;
        if (const cgltf_material* gm = ResolvePrimitiveMaterial(prim, ctx->activeVariantIdx)) {
            if (auto mit = ctx->matMetaMap.find(gm); mit != ctx->matMetaMap.end())
                meta = mit->second;
        }
        if (meta.skipFullyTransparent) continue;

        DecodedPrimData decoded{};
        if (!DecodePrimitive(ctx->data, prim, &decoded) || decoded.vertCount == 0u) continue;

        const uint32_t vCount = decoded.vertCount;
        std::vector<Point3f> positions(vCount);
        std::vector<Normal3f> normals(vCount);
        std::vector<Vec4f> tangents(vCount, Vec4f(1.0f, 0.0f, 0.0f, 1.0f));
        std::vector<uint32_t> packedVcols(decoded.hasColor0 ? vCount : 0u, 0xFFFFFFFFu);

        for (uint32_t v = 0u; v < vCount; ++v) {
            positions[v] = worldMat.TransformPoint(decoded.rawPositions[v]);
            if (decoded.hasNormals && LengthSquared(decoded.rawNormals[v]) > 1e-12f)
                normals[v] = worldMat.TransformNormal(decoded.rawNormals[v], invMat);
            if (decoded.hasTangents)
                tangents[v] = TransformTangentVec4(worldMat, decoded.rawTangents[v], flipWinding);
            if (decoded.hasUv0 && meta.useUniformUv0Transform)
                decoded.uv0[v] = ApplyGltfTextureTransform(decoded.uv0[v], meta.uniformTransform);
            if (decoded.hasColor0) {
                const Vec4f& c = decoded.color0[v];
                packedVcols[v] = PackVertexColorRGBA8(c.x, c.y, c.z, c.w);
            }
        }

        const bool isMask = meta.alphaMode == cgltf_alpha_mode_mask;
        const bool isBlend = meta.alphaMode == cgltf_alpha_mode_blend;
        auto culledByAlpha = [&](float maxA) {
            return !meta.hasAlphaTex &&
                   ((isMask && meta.baseAlphaFactor * maxA < meta.alphaCutoffRaw) ||
                    (isBlend && meta.baseAlphaFactor * maxA <= 1e-4f));
        };

        uint32_t primMatId = meta.matId;
        if (decoded.hasColor0 && decoded.color0HasAlpha && (isMask || isBlend) &&
            primMatId < out->materials.size()) {
            float minA = 1.0f, maxA = 0.0f;
            for (const Vec4f& c : decoded.color0) {
                minA = std::min(minA, c.w);
                maxA = std::max(maxA, c.w);
            }
            if (culledByAlpha(maxA)) continue;
            if (maxA - minA <= 1e-3f && minA < 0.9999f) {
                const float sA = Clamp(minA, 0.0f, 1.0f);
                primMatId = CloneMaterialWithProcedural(out, primMatId);
                GpuMaterial& cm = out->materials[primMatId];
                if (isBlend)
                    cm.opacity = Clamp(cm.opacity * sA, 0.0f, 1.0f);
                else
                    cm.alphaCutoff = (sA > 1e-6f) ? Clamp(cm.alphaCutoff / sA, 0.0f, 1.001f) : 2.0f;
            }
        }

        if (isPoint || isLine) {
            if (dstMesh == nullptr)
                EmitGltfPointOrLinePrimitive(prim, decoded, positions, normals, primMatId,
                                             primRadius, out);
            continue;
        }

        bool morphHasTangents = false;
        const bool recordDeform = dstMesh == nullptr && ctx->hasAnimOrDeform && animNodeIdx >= 0 &&
                                  (decoded.hasSkinWeights || nodeHasSkin ||
                                   prim.targets_count > 0 || !out->animation.clips.empty());
        DeformableMeshBinding dm =
            recordDeform ? BuildDeformableBinding(prim, decoded, animNodeIdx,
                                                  static_cast<uint32_t>(out->mesh.geom.size()),
                                                  &morphHasTangents)
                         : DeformableMeshBinding{};

        const bool writeTan = decoded.hasTangents || morphHasTangents;
        const bool writeUv1 = decoded.hasUv1, writeVcol = decoded.hasColor0;
        const bool hasEmit = Luminance(meta.emission) > 0.0f;
        const bool alphaTested =
            primMatId < out->materials.size() &&
            (out->materials[primMatId].flags & (kMatFlagAlphaMask | kMatFlagAlphaBlend)) != 0u;
        const HostTexture* emTex =
            (hasEmit && meta.emissiveTv.texId >= 0 &&
             static_cast<size_t>(meta.emissiveTv.texId) < out->textures.size())
                ? &out->textures[static_cast<size_t>(meta.emissiveTv.texId)]
                : nullptr;
        HostTriangleMesh* targetMesh = (dstMesh != nullptr) ? dstMesh : &out->mesh;

        auto uv0At = [&](uint32_t vi) { return decoded.hasUv0 ? decoded.uv0[vi] : Vec2f(0.0f); };
        auto uv1At = [&](uint32_t vi) { return writeUv1 ? decoded.uv1[vi] : Vec2f(0.0f); };
        auto vcAt = [&](uint32_t vi) { return writeVcol ? packedVcols[vi] : 0xFFFFFFFFu; };
        auto emUvAt = [&](uint32_t vi) {
            const Vec2f uv = (meta.emissiveTv.uvSet == 1 && writeUv1) ? decoded.uv1[vi] : uv0At(vi);
            return (meta.emissiveTv.hasTransform && !meta.useUniformUv0Transform)
                       ? ApplyGltfTextureTransform(uv, meta.emissiveTv.transform)
                       : uv;
        };

        ForEachTriangleIndex(prim.type, decoded, [&](uint32_t i0, uint32_t i1, uint32_t i2) {
            if (i0 >= vCount || i1 >= vCount || i2 >= vCount) return;
            if (flipWinding) std::swap(i1, i2);
            if (decoded.hasColor0 && decoded.color0HasAlpha &&
                culledByAlpha(
                    std::max({decoded.color0[i0].w, decoded.color0[i1].w, decoded.color0[i2].w})))
                return;
            const Point3f &p0 = positions[i0], &p1 = positions[i1], &p2 = positions[i2];
            Normal3f flatN{};
            if (!ComputeTriangleGeomNormal(p0, p1, p2, &flatN)) return;
            auto nAt = [&](uint32_t vi) {
                return (decoded.hasNormals && LengthSquared(normals[vi]) > 1e-12f) ? normals[vi]
                                                                                   : flatN;
            };
            const Normal3f n0 = nAt(i0), n1 = nAt(i1), n2 = nAt(i2);
            const Vec2f t0 = uv0At(i0), t1 = uv0At(i1), t2 = uv0At(i2);

            Vec3f triEmit = meta.emission;
            float fluxScale = 1.0f;
            if (emTex != nullptr) {
                const Vec2f u0 = emUvAt(i0), u1 = emUvAt(i1), u2 = emUvAt(i2);
                float sumLum = 0.0f;
                for (const Vec2f& uv : {u0, u1, u2, (u0 + u1 + u2) * (1.0f / 3.0f),
                                        0.5f * (u0 + u1), 0.5f * (u1 + u2), 0.5f * (u2 + u0)}) {
                    const Vec4f c = emTex->SampleBilinear(uv);
                    sumLum += Luminance(Vec3f(c.x, c.y, c.z));
                }
                const float avg = sumLum / 7.0f;
                if (avg <= 1e-6f)
                    triEmit = Vec3f(0.0f);
                else
                    fluxScale = avg;
            }
            if (dstMesh != nullptr) {
                AppendMeshTriangle(dstMesh, p0, p1, p2, n0, n1, n2, t0, t1, t2, primMatId,
                                   (hasEmit && Luminance(triEmit) > 0.0f) ? nextBlasLightId++ : -1,
                                   alphaTested, flatN);
            } else {
                AddTriangle(*out, p0, p1, p2, n0, n1, n2, t0, t1, t2, primMatId, triEmit,
                            fluxScale);
                if (recordDeform) {
                    dm.triVertIndices.insert(dm.triVertIndices.end(), {i0, i1, i2});
                    ++dm.triCount;
                }
            }
            AppendTriangleVertexExtra(targetMesh, writeTan, tangents[i0], tangents[i1],
                                      tangents[i2], writeUv1, uv1At(i0), uv1At(i1), uv1At(i2),
                                      writeVcol, vcAt(i0), vcAt(i1), vcAt(i2));
        });
        if (recordDeform && dm.triCount > 0u)
            out->animation.deformBindings.push_back(std::move(dm));
    }
}

void ConvertGltfCamerasAndLights(GltfLoadContext* ctx, const cgltf_node* node,
                                 const Mat4f& worldMat, int32_t animNodeIdx) {
    const cgltf_data* data = ctx->data;
    SceneData* out = ctx->out;
    AnimNode* animNode = GetAnimNode(out, animNodeIdx);

    if (node->light != nullptr) {
        const cgltf_light* l = node->light;
        const int32_t rawIdx = ArrayIndex(data->lights, data->lights_count, l);
        const bool isAnim = rawIdx >= 0 &&
                            static_cast<size_t>(rawIdx) < ctx->animatedGltfLights.size() &&
                            ctx->animatedGltfLights[static_cast<size_t>(rawIdx)] != 0u;
        const Vec3f colorInt = ToVec3(l->color) * l->intensity;
        if (((l->intensity > 0.0f && Luminance(colorInt) > 0.0f) || isAnim) &&
            (l->type == cgltf_light_type_directional || l->type == cgltf_light_type_point ||
             l->type == cgltf_light_type_spot)) {
            GpuPunctualLight pl{};
            pl.position = worldMat.TransformPoint(Point3f(0.0f));
            pl.direction = SafeNormalize(worldMat.TransformVector(Vec3f(0.0f, 0.0f, -1.0f)),
                                         Vec3f(0.0f, -1.0f, 0.0f));
            pl.edgeU = SafeNormalize(worldMat.TransformVector(Vec3f(1.0f, 0.0f, 0.0f)),
                                     Vec3f(1.0f, 0.0f, 0.0f));
            pl.colorIntensity = colorInt;
            pl.range = std::max(0.0f, l->range);
            pl.type = static_cast<uint32_t>(
                (l->type == cgltf_light_type_directional) ? PunctualLightType::kDirectional
                : (l->type == cgltf_light_type_point)     ? PunctualLightType::kPoint
                                                          : PunctualLightType::kSpot);
            if (l->type == cgltf_light_type_spot) {
                pl.cosOuter = cosf(l->spot_outer_cone_angle);
                pl.cosInner = std::max(cosf(l->spot_inner_cone_angle), pl.cosOuter + 1e-4f);
            }

            std::string extras = ExtractExtrasJson(data, l->extras);
            if (extras.empty()) extras = ExtractExtrasJson(data, node->extras);
            if (!extras.empty()) {
                std::string rel;
                if (TryExtractJsonString(extras, "ies", &rel) ||
                    TryExtractJsonString(extras, "iesProfile", &rel))
                    (void)AttachIESProfileToLight(out, &pl,
                                                  ResolveRelativeAssetPath(rel, ctx->baseDir),
                                                  ctx->baseDir.string());
                else if (TryExtractJsonString(extras, "gobo", &rel) ||
                         TryExtractJsonString(extras, "goboTexture", &rel))
                    (void)AttachGoboTextureToLight(
                        out, &pl, ResolveRelativeAssetPath(rel, ctx->baseDir), std::nullopt, 0.0f,
                        l->type != cgltf_light_type_spot, 90.0f);
                double val = 0.0;
                if (TryExtractJsonNum(extras, "goboAspect", &val))
                    pl.goboAspect = std::max(1e-4f, static_cast<float>(val));
                if (TryExtractJsonNum(extras, "goboRoll", &val))
                    pl.goboRollRad = Radians(static_cast<float>(val));
            }
            const uint32_t plIdx = static_cast<uint32_t>(out->punctualLights.size());
            out->punctualLights.push_back(pl);
            if (rawIdx >= 0 && static_cast<size_t>(rawIdx) < ctx->gltfLightToPunctualIdx.size())
                ctx->gltfLightToPunctualIdx[static_cast<size_t>(rawIdx)] =
                    static_cast<int32_t>(plIdx);
            if (out->animation.lightBases.size() <= plIdx)
                out->animation.lightBases.resize(static_cast<size_t>(plIdx) + 1u);
            out->animation.lightBases[plIdx] = AnimLightBase{ToVec3(l->color), l->intensity, true};
            if (animNode != nullptr)
                animNode->punctualLightIndices.push_back(static_cast<int32_t>(plIdx));
        }
    }

    if (node->camera != nullptr && (node->camera->type == cgltf_camera_type_perspective ||
                                    node->camera->type == cgltf_camera_type_orthographic)) {
        const Point3f pos = worldMat.TransformPoint(Point3f(0.0f));
        CameraParams cp{};
        cp.position = pos;
        cp.lookAt = pos + SafeNormalize(worldMat.TransformVector(Vec3f(0.0f, 0.0f, -1.0f)),
                                        Vec3f(0.0f, 0.0f, -1.0f));
        cp.up = SafeNormalize(worldMat.TransformVector(Vec3f(0.0f, 1.0f, 0.0f)),
                              Vec3f(0.0f, 1.0f, 0.0f));
        auto setWin = [&](float rx, float ry) {
            const float w[4] = {-rx, rx, -ry, ry};
            std::memcpy(cp.screenWindow, w, sizeof(w));
            cp.hasScreenWindow = true;
        };
        float zNear = 0.0f, zFar = 0.0f;
        if (node->camera->type == cgltf_camera_type_perspective) {
            const auto& p = node->camera->data.perspective;
            cp.type = CameraType::kPerspective;
            const float deg = p.yfov * (180.0f / kPi);
            cp.vfovDeg = (deg > 0.5f && deg < 179.0f) ? deg : 42.0f;
            if (p.has_aspect_ratio && p.aspect_ratio > 0.0f) setWin(p.aspect_ratio, 1.0f);
            zNear = p.znear;
            if (p.has_zfar) zFar = p.zfar;
        } else {
            const auto& o = node->camera->data.orthographic;
            cp.type = CameraType::kOrthographic;
            setWin(o.xmag, o.ymag);
            zNear = o.znear;
            zFar = o.zfar;
        }
        if (zNear > 0.0f) cp.clipNear = zNear;
        if (zFar > 0.0f) cp.clipFar = zFar;
        const char* rawName = (node->camera->name && node->camera->name[0]) ? node->camera->name
                              : (node->name && node->name[0])               ? node->name
                                                                            : nullptr;
        const std::string camName =
            rawName ? std::string(rawName) : ("Camera " + std::to_string(out->cameras.size()));
        const uint32_t camIdx = static_cast<uint32_t>(out->cameras.size());
        out->cameras.push_back(NamedCamera{camName, cp});
        const int32_t rawCam = ArrayIndex(data->cameras, data->cameras_count, node->camera);
        if (rawCam >= 0 && static_cast<size_t>(rawCam) < ctx->gltfCamToSceneCamIdx.size())
            ctx->gltfCamToSceneCamIdx[static_cast<size_t>(rawCam)] = static_cast<int32_t>(camIdx);
        if (animNode != nullptr) animNode->cameraIndices.push_back(static_cast<int32_t>(camIdx));
    }
}

void ConvertGltfNodesAndInstances(GltfLoadContext* ctx) {
    const cgltf_data* data = ctx->data;
    SceneData* out = ctx->out;

    const cgltf_scene* scene = nullptr;
    if (data->scenes != nullptr && data->scenes_count > 0) {
        scene = (ctx->opts.gltfSceneIndex.has_value() && *ctx->opts.gltfSceneIndex >= 0 &&
                 static_cast<cgltf_size>(*ctx->opts.gltfSceneIndex) < data->scenes_count)
                    ? &data->scenes[*ctx->opts.gltfSceneIndex]
                    : ((data->scene != nullptr) ? data->scene : &data->scenes[0]);
    }
    if (scene == nullptr) return;

    auto hasJoints = [](const cgltf_attribute* a, cgltf_size n) {
        for (cgltf_size i = 0; i < n; ++i)
            if (a[i].type == cgltf_attribute_type_joints) return true;
        return false;
    };
    auto isUninstantiableMesh = [&](const cgltf_mesh* mesh) {
        if (mesh == nullptr) return true;
        for (cgltf_size pi = 0; pi < mesh->primitives_count; ++pi) {
            const cgltf_primitive& pr = mesh->primitives[pi];
            if (!IsTriPrim(pr.type) || pr.targets_count > 0 ||
                hasJoints(pr.attributes, pr.attributes_count) ||
                (pr.has_draco_mesh_compression &&
                 hasJoints(pr.draco_mesh_compression.attributes,
                           pr.draco_mesh_compression.attributes_count))) {
                return true;
            }
        }
        return false;
    };

    std::vector<uint32_t> meshUseCount(data->meshes_count, 0u);
    std::vector<uint8_t> uninstantiable(data->meshes_count, 0u);
    auto countUses = [&](auto& self, const cgltf_node* node) -> void {
        if (const int32_t mi = ArrayIndex(data->meshes, data->meshes_count, node->mesh); mi >= 0) {
            uint32_t add = 1u;
            if (node->has_mesh_gpu_instancing) {
                for (cgltf_size ai = 0; ai < node->mesh_gpu_instancing.attributes_count; ++ai)
                    if (const cgltf_accessor* acc = node->mesh_gpu_instancing.attributes[ai].data) {
                        add = static_cast<uint32_t>(acc->count);
                        break;
                    }
            }
            meshUseCount[static_cast<size_t>(mi)] += add;
            if (node->skin != nullptr || node->weights_count > 0 ||
                isUninstantiableMesh(node->mesh))
                uninstantiable[static_cast<size_t>(mi)] = 1u;
        }
        for (cgltf_size c = 0; c < node->children_count; ++c)
            self(self, node->children[c]);
    };
    for (cgltf_size n = 0; n < scene->nodes_count; ++n)
        countUses(countUses, scene->nodes[n]);

    std::vector<int32_t> meshToBlasIdx(data->meshes_count, -1);
    for (cgltf_size mi = 0; mi < data->meshes_count; ++mi) {
        const cgltf_mesh* mesh = &data->meshes[mi];
        const uint32_t uses = meshUseCount[mi];
        if (uninstantiable[mi] != 0u || uses < 2u) continue;
        cgltf_size tris = 0;
        for (cgltf_size pi = 0; pi < mesh->primitives_count; ++pi) {
            const cgltf_primitive& pr = mesh->primitives[pi];
            if (const cgltf_accessor* cnt =
                    pr.indices ? pr.indices
                               : cgltf_find_accessor(&pr, cgltf_attribute_type_position, 0))
                tris += cnt->count / 3;
        }
        if (tris * uses >= 64u || uses >= 8u) {
            HostTriangleMesh localMesh{};
            ConvertGltfMeshes(ctx, mesh, Mat4f::Identity(), &localMesh);
            if (!localMesh.geom.empty()) {
                meshToBlasIdx[mi] = static_cast<int32_t>(out->blasMeshes.size());
                out->blasMeshes.push_back(std::move(localMesh));
            }
        }
    }

    auto emitPlacement = [&](const cgltf_mesh* mesh, const Mat4f& worldMat, int32_t animIdx,
                             bool hasSkin) {
        const int32_t mi = ArrayIndex(data->meshes, data->meshes_count, mesh);
        if (mi >= 0 && meshToBlasIdx[static_cast<size_t>(mi)] >= 0) {
            const int32_t instIdx = static_cast<int32_t>(out->instances.size());
            out->instances.push_back(HostInstanceDesc{
                static_cast<uint32_t>(meshToBlasIdx[static_cast<size_t>(mi)]), worldMat});
            if (AnimNode* an = GetAnimNode(out, animIdx)) an->instanceIndices.push_back(instIdx);
        } else {
            ConvertGltfMeshes(ctx, mesh, worldMat, nullptr, animIdx, hasSkin);
        }
    };

    auto visitNode = [&](auto& self, const cgltf_node* node) -> void {
        cgltf_float mat16[16]{};
        cgltf_node_transform_world(node, mat16);
        const Mat4f worldMat = Mat4f::FromColMajor(mat16);
        const int32_t animIdx =
            ctx->hasAnimOrDeform ? ArrayIndex(data->nodes, data->nodes_count, node) : -1;

        if (node->mesh != nullptr) {
            if (node->has_mesh_gpu_instancing && node->mesh_gpu_instancing.attributes_count > 0) {
                const cgltf_accessor *tAcc = nullptr, *rAcc = nullptr, *sAcc = nullptr;
                cgltf_size instCount = 0;
                for (cgltf_size ai = 0; ai < node->mesh_gpu_instancing.attributes_count; ++ai) {
                    const cgltf_attribute& a = node->mesh_gpu_instancing.attributes[ai];
                    if (a.data == nullptr) continue;
                    if (instCount == 0) instCount = a.data->count;
                    if (a.name == nullptr) continue;
                    if (std::strcmp(a.name, "TRANSLATION") == 0) tAcc = a.data;
                    if (std::strcmp(a.name, "ROTATION") == 0) rAcc = a.data;
                    if (std::strcmp(a.name, "SCALE") == 0) sAcc = a.data;
                }
                for (cgltf_size i = 0; i < instCount; ++i) {
                    float tv[3]{0.0f, 0.0f, 0.0f}, q[4]{0.0f, 0.0f, 0.0f, 1.0f},
                        sv[3]{1.0f, 1.0f, 1.0f};
                    if (tAcc && i < tAcc->count) cgltf_accessor_read_float(tAcc, i, tv, 3);
                    if (rAcc && i < rAcc->count) cgltf_accessor_read_float(rAcc, i, q, 4);
                    if (sAcc && i < sAcc->count) cgltf_accessor_read_float(sAcc, i, sv, 3);
                    emitPlacement(node->mesh, worldMat * Mat4f::FromTRS(ToVec3(tv), q, ToVec3(sv)),
                                  -1, false);
                }
            } else {
                emitPlacement(node->mesh, worldMat, animIdx, node->skin != nullptr);
            }
        }
        ConvertGltfCamerasAndLights(ctx, node, worldMat, animIdx);
        for (cgltf_size c = 0; c < node->children_count; ++c)
            self(self, node->children[c]);
    };
    for (cgltf_size n = 0; n < scene->nodes_count; ++n)
        visitNode(visitNode, scene->nodes[n]);
}

void FinalizeGltfAnimations(GltfLoadContext* ctx) {
    SceneData* out = ctx->out;
    for (const PendingPointerChannel& ppc : ctx->pendingPointerChannels) {
        if (ppc.clipIdx >= out->animation.clips.size()) continue;
        int32_t resolved = -1;
        if (IsLightPointerTarget(ppc.target)) {
            if (ppc.rawIdx < ctx->gltfLightToPunctualIdx.size())
                resolved = ctx->gltfLightToPunctualIdx[ppc.rawIdx];
        } else if (ppc.target == AnimPropertyTarget::kCameraFovY ||
                   ppc.target == AnimPropertyTarget::kCameraFocalDistance ||
                   ppc.target == AnimPropertyTarget::kCameraApertureRadius ||
                   ppc.target == AnimPropertyTarget::kCameraAspect) {
            if (ppc.rawIdx < ctx->gltfCamToSceneCamIdx.size())
                resolved = ctx->gltfCamToSceneCamIdx[ppc.rawIdx];
        } else if (ppc.target != AnimPropertyTarget::kNone &&
                   ppc.rawIdx < ctx->gltfMatToSceneMatId.size()) {
            resolved = static_cast<int32_t>(ctx->gltfMatToSceneMatId[ppc.rawIdx]);
        }
        if (resolved >= 0)
            out->animation.clips[ppc.clipIdx].propertyChannels.push_back(
                AnimPropertyChannel{ppc.target, static_cast<uint32_t>(resolved), ppc.samplerIdx});
    }
    const bool needRestBindEval = std::any_of(
        out->animation.deformBindings.begin(), out->animation.deformBindings.end(),
        [&](const DeformableMeshBinding& dm) {
            const AnimNode* an = GetAnimNode(out, dm.nodeIdx);
            return an && (an->skinIdx >= 0 ||
                          std::any_of(an->baseMorphWeights.begin(), an->baseMorphWeights.end(),
                                      [](float mw) { return std::fabs(mw) > 1e-6f; }));
        });
    if (needRestBindEval) {
        std::vector<AnimClip> saved = std::move(out->animation.clips);
        out->animation.clips.clear();
        EvaluateSceneAnimation(out, 0.0f);
        out->animation.clips = std::move(saved);
    }
}

} // namespace

bool LoadGltfScene(const std::string& path, SceneData* out, const SceneLoaderOptions& opts) {
    if (out == nullptr) return false;
    cgltf_options options{};
    CgltfDataGuard guard{};
    auto fail = [&](const char* msg, int code) {
        std::fprintf(stderr, "[glTF] Failed to %s %s (code %d)\n", msg, path.c_str(), code);
        return false;
    };
    if (cgltf_result r = cgltf_parse_file(&options, path.c_str(), &guard.data);
        r != cgltf_result_success || guard.data == nullptr)
        return fail("parse", static_cast<int>(r));
    if (cgltf_result r = cgltf_load_buffers(&options, guard.data, path.c_str());
        r != cgltf_result_success)
        return fail("load buffers for", static_cast<int>(r));
    if (!DecodeMeshoptBufferViews(&guard)) return fail("decode meshopt in", -1);

    GltfLoadContext ctx{};
    ctx.data = guard.data;
    ctx.baseDir = std::filesystem::path(path).parent_path();
    ctx.opts = opts;
    ctx.activeVariantIdx = ResolveGltfVariantIndex(ctx.data, opts.gltfVariant);
    ctx.out = out;
    ConvertGltfMaterials(&ctx);
    ConvertGltfAnimations(&ctx);
    ConvertGltfNodesAndInstances(&ctx);
    FinalizeGltfAnimations(&ctx);
    return out->HasRenderableContent();
}

} // namespace pbrt
