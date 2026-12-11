#include "scene/loaders/gltf_loader.hpp"

#include "core/transform.hpp"
#include "lights/ies_loader.hpp"
#include "scene/scene_geometry.hpp"

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <unordered_map>
#include <vector>

namespace pbrt {

namespace {

struct TexCacheKey {
    const cgltf_image* image = nullptr;
    uint8_t wrap = 0;
    bool isSRGB = false;

    bool operator==(const TexCacheKey& rhs) const {
        return image == rhs.image && wrap == rhs.wrap && isSRGB == rhs.isSRGB;
    }
};

struct TexCacheKeyHash {
    size_t operator()(const TexCacheKey& k) const {
        size_t h1 = std::hash<const void*>{}(k.image);
        size_t h2 = static_cast<size_t>(k.wrap) | (static_cast<size_t>(k.isSRGB ? 1u : 0u) << 8u);
        return h1 ^ (h2 * 0x9E3779B97F4A7C15ull);
    }
};

using TexCacheMap = std::unordered_map<TexCacheKey, int32_t, TexCacheKeyHash>;

struct GltfMatMeta {
    uint32_t matId = 0;
    Vec3f emission{0.0f};
    int32_t emissiveTexId = -1;
    bool skipFullyTransparent = false;
    int uvSet = 0;
    bool hasUvTransform = false;
    cgltf_texture_transform uvTransform{};
};

const cgltf_image* ResolveDdsExtensionImage(const cgltf_data* data, const cgltf_texture* tex) {
    if (data == nullptr || tex == nullptr || data->images == nullptr) return nullptr;
    for (cgltf_size ei = 0; ei < tex->extensions_count; ++ei) {
        const cgltf_extension& ext = tex->extensions[ei];
        if (ext.name == nullptr || ext.data == nullptr) continue;
        if (std::strcmp(ext.name, "MSFT_texture_dds") != 0) continue;
        const char* srcKey = std::strstr(ext.data, "\"source\"");
        if (srcKey == nullptr) continue;
        const char* colon = std::strchr(srcKey + 8, ':');
        if (colon == nullptr) continue;
        char* endPtr = nullptr;
        long idx = std::strtol(colon + 1, &endPtr, 10);
        if (endPtr != colon + 1 && idx >= 0 && static_cast<cgltf_size>(idx) < data->images_count) {
            return &data->images[idx];
        }
    }
    return nullptr;
}

bool LoadImageResource(const std::filesystem::path& baseDir, const cgltf_image* img, bool isSRGB,
                       HostTexture* out) {
    if (img == nullptr || out == nullptr) return false;
    if (img->buffer_view != nullptr && img->buffer_view->buffer != nullptr &&
        img->buffer_view->buffer->data != nullptr) {
        const auto* bytes =
            static_cast<const uint8_t*>(img->buffer_view->buffer->data) + img->buffer_view->offset;
        return LoadTextureFromMemory(bytes, img->buffer_view->size, isSRGB, out);
    }
    if (img->uri != nullptr) {
        std::string decodedUri(img->uri);
        cgltf_decode_uri(decodedUri.data());
        decodedUri.resize(std::strlen(decodedUri.c_str()));
        std::filesystem::path decodedPath = baseDir / decodedUri;
        if (LoadTextureFromFile(decodedPath.string(), isSRGB, out)) {
            return true;
        }
        if (decodedUri != img->uri) {
            std::filesystem::path rawPath = baseDir / img->uri;
            return LoadTextureFromFile(rawPath.string(), isSRGB, out);
        }
    }
    return false;
}

int32_t LoadGltfTexture(const std::filesystem::path& baseDir, const cgltf_data* data,
                        const cgltf_texture* tex, bool isSRGB, TexCacheMap& cache, SceneData* out) {
    if (tex == nullptr) return -1;
    const cgltf_image* ddsImg = ResolveDdsExtensionImage(data, tex);
    const cgltf_image* fallbackImg = tex->image;
    if (ddsImg == nullptr && fallbackImg == nullptr) return -1;

    TextureWrap wrap = TextureWrap::kRepeat;
    if (tex->sampler != nullptr && tex->sampler->wrap_s == cgltf_wrap_mode_clamp_to_edge) {
        wrap = TextureWrap::kClamp;
    }

    auto tryLoadOrCache = [&](const cgltf_image* img) -> int32_t {
        if (img == nullptr) return -1;
        TexCacheKey key{img, static_cast<uint8_t>(wrap), isSRGB};
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;

        HostTexture hostTex;
        if (!LoadImageResource(baseDir, img, isSRGB, &hostTex)) {
            cache[key] = -1;
            return -1;
        }
        hostTex.wrap = wrap;
        int32_t id = static_cast<int32_t>(out->textures.size());
        out->textures.push_back(std::move(hostTex));
        cache[key] = id;
        return id;
    };

    if (ddsImg != nullptr) {
        int32_t ddsId = tryLoadOrCache(ddsImg);
        if (ddsId >= 0) return ddsId;
    }
    return tryLoadOrCache(fallbackImg);
}

float SampleWrappedTexLum(const HostTexture& tex, const Vec2f& uv) {
    if (!tex.Valid()) return 1.0f;
    float u = uv.x;
    float v = uv.y;
    if (tex.wrap == TextureWrap::kClamp) {
        u = Clamp(u, 0.0f, 0.999999f);
        v = Clamp(v, 0.0f, 0.999999f);
    } else {
        u = u - std::floor(u);
        v = v - std::floor(v);
    }
    uint32_t ix =
        std::min(tex.width - 1u, static_cast<uint32_t>(u * static_cast<float>(tex.width)));
    uint32_t iy =
        std::min(tex.height - 1u, static_cast<uint32_t>(v * static_cast<float>(tex.height)));
    Vec4f c = tex.FetchLinearTexel(ix, iy);
    return Luminance(Vec3f(c.x, c.y, c.z));
}

std::string ExtractExtrasJson(const cgltf_data* data, const cgltf_extras& ex) {
    if (data != nullptr && data->json != nullptr && ex.start_offset < ex.end_offset) {
        return std::string(data->json + ex.start_offset, ex.end_offset - ex.start_offset);
    }
    if (ex.data != nullptr) {
        return std::string(ex.data);
    }
    return "";
}

bool TryFindJsonKeyColon(const std::string& json, const char* key, size_t* outValPos) {
    std::string quoted = std::string("\"") + key + "\"";
    size_t pos = json.find(quoted);
    while (pos != std::string::npos) {
        size_t cur = pos + quoted.size();
        while (cur < json.size() && std::isspace(static_cast<unsigned char>(json[cur])) != 0) {
            ++cur;
        }
        if (cur < json.size() && json[cur] == ':') {
            ++cur;
            while (cur < json.size() && std::isspace(static_cast<unsigned char>(json[cur])) != 0) {
                ++cur;
            }
            *outValPos = cur;
            return true;
        }
        pos = json.find(quoted, pos + quoted.size());
    }
    return false;
}

bool TryExtractJsonString(const std::string& json, const char* key, std::string* outStr) {
    size_t cur = 0;
    if (!TryFindJsonKeyColon(json, key, &cur)) return false;
    if (cur >= json.size() || json[cur] != '"') return false;
    ++cur;
    std::string res;
    while (cur < json.size() && json[cur] != '"') {
        if (json[cur] == '\\' && cur + 1 < json.size()) {
            ++cur;
        }
        res.push_back(json[cur++]);
    }
    if (cur >= json.size() || json[cur] != '"') return false;
    *outStr = std::move(res);
    return !outStr->empty();
}

bool TryExtractJsonFloat(const std::string& json, const char* key, float* outVal) {
    size_t cur = 0;
    if (!TryFindJsonKeyColon(json, key, &cur)) return false;
    const char* start = json.c_str() + cur;
    char* endPtr = nullptr;
    float v = std::strtof(start, &endPtr);
    if (endPtr == start) return false;
    *outVal = v;
    return true;
}

bool ParseKhrAnimationPointer(const std::string& ptr, AnimPropertyTarget* outTarget,
                              uint32_t* outRawIdx) {
    if (outTarget == nullptr || outRawIdx == nullptr || ptr.empty()) return false;
    auto parseIdxAndSuffix = [&](const std::string& prefix, uint32_t* idxOut,
                                 std::string* suffixOut) -> bool {
        if (ptr.compare(0, prefix.size(), prefix) != 0) return false;
        size_t start = prefix.size();
        size_t slash = ptr.find('/', start);
        if (slash == std::string::npos || slash == start) return false;
        const char* numStart = ptr.c_str() + start;
        char* endPtr = nullptr;
        unsigned long parsed = std::strtoul(numStart, &endPtr, 10);
        if (endPtr != ptr.c_str() + slash) return false;
        *idxOut = static_cast<uint32_t>(parsed);
        *suffixOut = ptr.substr(slash + 1u);
        return true;
    };

    uint32_t rawIdx = 0u;
    std::string suffix;
    if (parseIdxAndSuffix("/lights/", &rawIdx, &suffix) ||
        parseIdxAndSuffix("/extensions/KHR_lights_punctual/lights/", &rawIdx, &suffix)) {
        if (suffix == "intensity") {
            *outTarget = AnimPropertyTarget::kLightIntensity;
        } else if (suffix == "color") {
            *outTarget = AnimPropertyTarget::kLightColor;
        } else if (suffix == "range") {
            *outTarget = AnimPropertyTarget::kLightRange;
        } else if (suffix == "spot/innerConeAngle") {
            *outTarget = AnimPropertyTarget::kLightSpotInnerCone;
        } else if (suffix == "spot/outerConeAngle") {
            *outTarget = AnimPropertyTarget::kLightSpotOuterCone;
        } else {
            return false;
        }
        *outRawIdx = rawIdx;
        return true;
    }
    if (parseIdxAndSuffix("/cameras/", &rawIdx, &suffix)) {
        if (suffix == "perspective/yfov") {
            *outTarget = AnimPropertyTarget::kCameraFovY;
        } else if (suffix == "perspective/aspectRatio") {
            *outTarget = AnimPropertyTarget::kCameraAspect;
        } else if (suffix == "focalDistance") {
            *outTarget = AnimPropertyTarget::kCameraFocalDistance;
        } else if (suffix == "apertureRadius") {
            *outTarget = AnimPropertyTarget::kCameraApertureRadius;
        } else {
            return false;
        }
        *outRawIdx = rawIdx;
        return true;
    }
    if (parseIdxAndSuffix("/materials/", &rawIdx, &suffix)) {
        if (suffix == "pbrMetallicRoughness/baseColorFactor") {
            *outTarget = AnimPropertyTarget::kMaterialBaseColor;
        } else if (suffix == "pbrMetallicRoughness/roughnessFactor") {
            *outTarget = AnimPropertyTarget::kMaterialRoughness;
        } else if (suffix == "pbrMetallicRoughness/metallicFactor") {
            *outTarget = AnimPropertyTarget::kMaterialMetallic;
        } else if (suffix == "emissiveFactor") {
            *outTarget = AnimPropertyTarget::kMaterialEmissive;
        } else if (suffix == "opacity") {
            *outTarget = AnimPropertyTarget::kMaterialOpacity;
        } else if (suffix == "extensions/KHR_materials_ior/ior") {
            *outTarget = AnimPropertyTarget::kMaterialIor;
        } else {
            return false;
        }
        *outRawIdx = rawIdx;
        return true;
    }
    return false;
}

} // namespace

bool LoadGltfScene(const std::string& path, SceneData* out) {
    if (out == nullptr) return false;
    cgltf_options options{};
    cgltf_data* data = nullptr;
    cgltf_result res = cgltf_parse_file(&options, path.c_str(), &data);
    if (res != cgltf_result_success || data == nullptr) {
        std::fprintf(stderr, "[glTF] Failed to parse %s (code %d)\n", path.c_str(),
                     static_cast<int>(res));
        return false;
    }

    res = cgltf_load_buffers(&options, data, path.c_str());
    if (res != cgltf_result_success) {
        std::fprintf(stderr, "[glTF] Failed to load buffers for %s (code %d)\n", path.c_str(),
                     static_cast<int>(res));
        cgltf_free(data);
        return false;
    }

    std::filesystem::path baseDir = std::filesystem::path(path).parent_path();
    TexCacheMap imgCache;
    std::unordered_map<const cgltf_material*, GltfMatMeta> matMetaMap;
    std::vector<uint32_t> gltfMatIndexToSceneMatId(data->materials_count, 0u);

    uint32_t defaultMatId = static_cast<uint32_t>(out->materials.size());
    out->materials.push_back(MakePrincipledMaterial(Vec3f(0.8f, 0.8f, 0.8f), 0.0f, 0.5f));

    for (cgltf_size i = 0; i < data->materials_count; ++i) {
        const cgltf_material& m = data->materials[i];
        Vec3f baseColor(0.8f, 0.8f, 0.8f);
        float alphaFactor = 1.0f;
        float metallic = 0.0f;
        float roughness = 0.5f;
        int32_t baseTexId = -1;
        int32_t rmTexId = -1;
        Vec3f specColor(0.04f, 0.04f, 0.04f);
        int32_t sgTexId = -1;
        bool useSpecGloss = false;

        if (m.has_pbr_metallic_roughness) {
            const auto& pbr = m.pbr_metallic_roughness;
            baseColor =
                Vec3f(pbr.base_color_factor[0], pbr.base_color_factor[1], pbr.base_color_factor[2]);
            alphaFactor = pbr.base_color_factor[3];
            metallic = pbr.metallic_factor;
            roughness = pbr.roughness_factor;
            baseTexId =
                LoadGltfTexture(baseDir, data, pbr.base_color_texture.texture, true, imgCache, out);
            rmTexId = LoadGltfTexture(baseDir, data, pbr.metallic_roughness_texture.texture, false,
                                      imgCache, out);
        } else if (m.has_pbr_specular_glossiness) {
            useSpecGloss = true;
            const auto& sg = m.pbr_specular_glossiness;
            baseColor = Vec3f(sg.diffuse_factor[0], sg.diffuse_factor[1], sg.diffuse_factor[2]);
            alphaFactor = sg.diffuse_factor[3];
            roughness = Clamp(1.0f - sg.glossiness_factor, 0.02f, 1.0f);
            specColor = Vec3f(sg.specular_factor[0], sg.specular_factor[1], sg.specular_factor[2]);
            baseTexId =
                LoadGltfTexture(baseDir, data, sg.diffuse_texture.texture, true, imgCache, out);
            sgTexId = LoadGltfTexture(baseDir, data, sg.specular_glossiness_texture.texture, true,
                                      imgCache, out);
        }

        int32_t normalTexId =
            LoadGltfTexture(baseDir, data, m.normal_texture.texture, false, imgCache, out);
        int32_t emissiveTexId =
            LoadGltfTexture(baseDir, data, m.emissive_texture.texture, true, imgCache, out);

        float ior = m.has_ior ? m.ior.ior : 1.5f;
        bool isTransmissive =
            m.has_transmission && (m.transmission.transmission_factor > 0.1f ||
                                   m.transmission.transmission_texture.texture != nullptr);
        GpuMaterial gm;
        if (isTransmissive) {
            float gRough = (roughness > 0.01f) ? Clamp(roughness, 0.0f, 1.0f) : 0.0f;
            float trFactor = (m.transmission.transmission_factor > 0.0f)
                                 ? Clamp(m.transmission.transmission_factor, 0.0f, 1.0f)
                                 : 1.0f;
            gm = MakeGlassMaterial(baseColor * trFactor, ior, gRough);
            bool hasVolume = m.has_volume && m.volume.thickness_factor > 0.0f;
            if (!hasVolume) {
                gm.flags |= kMatFlagThinWalled;
            } else {
                float dist = m.volume.attenuation_distance;
                if (std::isfinite(dist) && dist > 1e-6f) {
                    Vec3f attCol(Clamp(m.volume.attenuation_color[0], 1e-4f, 1.0f),
                                 Clamp(m.volume.attenuation_color[1], 1e-4f, 1.0f),
                                 Clamp(m.volume.attenuation_color[2], 1e-4f, 1.0f));
                    gm.attenuationSigma =
                        Vec3f(-std::log(attCol.x) / dist, -std::log(attCol.y) / dist,
                              -std::log(attCol.z) / dist);
                }
            }
            if (m.transmission.transmission_texture.texture != nullptr) {
                int32_t trTexId =
                    LoadGltfTexture(baseDir, data, m.transmission.transmission_texture.texture,
                                    false, imgCache, out);
                if (trTexId >= 0) {
                    gm.extraTexId = trTexId;
                    gm.flags |= kMatFlagTransmissionTex;
                }
            }
        } else if (useSpecGloss) {
            float rBase = Clamp(roughness, 0.02f, 1.0f);
            gm = MakeSubstrateMaterial(baseColor, specColor, rBase, rBase);
            if (sgTexId >= 0) {
                gm.specularTexId = sgTexId;
            }
        } else {
            float rBase = Clamp(roughness, 0.02f, 1.0f);
            float rU = rBase;
            float rV = rBase;
            if (m.has_anisotropy && m.anisotropy.anisotropy_strength > 0.0f) {
                float s = Clamp(m.anisotropy.anisotropy_strength, 0.0f, 1.0f);
                rU = Clamp(std::sqrt(Lerp(s * s, rBase * rBase, 1.0f)), 0.02f, 1.0f);
            }
            gm = MakePrincipledMaterial(baseColor, Clamp(metallic, 0.0f, 1.0f), rU, ior, rV);
            if (m.has_specular) {
                gm.specularFactor = Clamp(m.specular.specular_factor, 0.0f, 1.0f);
                gm.specular =
                    Vec3f(m.specular.specular_color_factor[0], m.specular.specular_color_factor[1],
                          m.specular.specular_color_factor[2]);
                int32_t specTexId = LoadGltfTexture(
                    baseDir, data, m.specular.specular_color_texture.texture, true, imgCache, out);
                if (specTexId >= 0) {
                    gm.specularTexId = specTexId;
                }
            }
            if (m.has_clearcoat && m.clearcoat.clearcoat_factor > 0.0f) {
                gm.clearcoat = Clamp(m.clearcoat.clearcoat_factor, 0.0f, 1.0f);
                gm.clearcoatRoughness = Clamp(m.clearcoat.clearcoat_roughness_factor, 0.02f, 1.0f);
                int32_t ccTexId = LoadGltfTexture(
                    baseDir, data, m.clearcoat.clearcoat_texture.texture, false, imgCache, out);
                if (ccTexId >= 0) {
                    gm.extraTexId = ccTexId;
                    gm.flags |= kMatFlagClearcoatTex;
                }
            }
            if (m.has_sheen) {
                gm.sheenColor = Vec3f(m.sheen.sheen_color_factor[0], m.sheen.sheen_color_factor[1],
                                      m.sheen.sheen_color_factor[2]);
                gm.sheenRoughness = Clamp(m.sheen.sheen_roughness_factor, 0.02f, 1.0f);
            }
            if (m.has_iridescence && m.iridescence.iridescence_factor > 0.0f) {
                gm.iridescence = Clamp(m.iridescence.iridescence_factor, 0.0f, 1.0f);
                gm.iridescenceIor = std::max(1.01f, m.iridescence.iridescence_ior);
                gm.iridescenceThicknessNm = std::max(1.0f, m.iridescence.iridescence_thickness_max);
            }
        }
        if (m.has_dispersion && m.dispersion.dispersion > 0.0f) {
            // Convert glTF KHR_materials_dispersion (20 / Vd) back to Abbe number Vd
            gm.dispersionAbbe = Clamp(20.0f / m.dispersion.dispersion, 10.0f, 100.0f);
        }
        gm.albedoTexId = baseTexId;
        gm.roughMetalTexId = rmTexId;
        gm.normalTexId = normalTexId;
        gm.normalScale = (normalTexId >= 0) ? m.normal_texture.scale : 1.0f;
        if (normalTexId >= 0 && static_cast<size_t>(normalTexId) < out->textures.size() &&
            out->textures[normalTexId].bcFormat == CompressedTexFormat::kBC5) {
            gm.flags |= kMatFlagNormalTwoChannel;
        }
        gm.emissiveTexId = emissiveTexId;

        bool skipTransparent = false;
        if (m.alpha_mode == cgltf_alpha_mode_mask) {
            gm.flags |= kMatFlagAlphaMask;
            gm.alphaCutoff =
                (alphaFactor > 1e-6f) ? Clamp(m.alpha_cutoff / alphaFactor, 0.0f, 1.001f) : 2.0f;
            if (baseTexId < 0 && alphaFactor < m.alpha_cutoff) {
                skipTransparent = true;
            }
        } else if (m.alpha_mode == cgltf_alpha_mode_blend) {
            gm.flags |= kMatFlagAlphaBlend;
            gm.opacity = Clamp(alphaFactor, 0.0f, 1.0f);
            if (baseTexId < 0 && alphaFactor <= 1e-4f) {
                skipTransparent = true;
            }
        }
        if (m.double_sided) {
            gm.flags |= kMatFlagDoubleSided;
        }

        Vec3f emit(m.emissive_factor[0], m.emissive_factor[1], m.emissive_factor[2]);
        if (m.has_emissive_strength) {
            emit *= m.emissive_strength.emissive_strength;
        }

        GltfMatMeta meta;
        meta.matId = static_cast<uint32_t>(out->materials.size());
        meta.emission = emit;
        meta.emissiveTexId = emissiveTexId;
        meta.skipFullyTransparent = skipTransparent;

        const cgltf_texture_view* views[6] = {
            m.has_pbr_metallic_roughness ? &m.pbr_metallic_roughness.base_color_texture : nullptr,
            m.has_pbr_specular_glossiness ? &m.pbr_specular_glossiness.diffuse_texture : nullptr,
            &m.normal_texture,
            m.has_pbr_metallic_roughness ? &m.pbr_metallic_roughness.metallic_roughness_texture
                                         : nullptr,
            m.has_pbr_specular_glossiness ? &m.pbr_specular_glossiness.specular_glossiness_texture
                                          : nullptr,
            &m.emissive_texture,
        };
        const cgltf_texture_view* primaryView = nullptr;
        for (const cgltf_texture_view* v : views) {
            if (v != nullptr && v->texture != nullptr) {
                if (primaryView == nullptr) primaryView = v;
                if (v->has_transform) {
                    primaryView = v;
                    break;
                }
            }
        }
        if (primaryView != nullptr) {
            meta.uvSet = (primaryView->has_transform && primaryView->transform.has_texcoord)
                             ? primaryView->transform.texcoord
                             : primaryView->texcoord;
            if (primaryView->has_transform) {
                meta.hasUvTransform = true;
                meta.uvTransform = primaryView->transform;
            }
        }

        out->materials.push_back(gm);
        if (Luminance(emit) > 0.0f) {
            GpuMaterialExt defExt{};
            InitDefaultMaterialExt(&defExt);
            if (out->materialExt.size() < out->materials.size()) {
                out->materialExt.resize(out->materials.size(), defExt);
            }
            out->materialExt[meta.matId].emissionColor = emit;
            out->materialExt[meta.matId].emissionScale = 1.0f;
            out->materials[meta.matId].flags |= kMatFlagHasExt;
        }
        matMetaMap[&m] = meta;
        gltfMatIndexToSceneMatId[i] = meta.matId;
    }

    // Populate static animation node & skin tables when glTF contains animations, skins, or morphs
    std::unordered_map<const cgltf_node*, int32_t> nodeToAnimIdx;
    struct PendingPointerChannel {
        size_t clipIdx = 0u;
        AnimPropertyTarget target = AnimPropertyTarget::kNone;
        uint32_t rawIdx = 0u;
        uint32_t samplerIdx = 0u;
    };
    std::vector<PendingPointerChannel> pendingPointerChannels;
    std::vector<uint8_t> animatedGltfLights(data->lights_count, 0u);

    bool hasAnimOrDeform = (data->animations_count > 0 || data->skins_count > 0);
    for (cgltf_size mi = 0; !hasAnimOrDeform && mi < data->meshes_count; ++mi) {
        for (cgltf_size pi = 0; pi < data->meshes[mi].primitives_count; ++pi) {
            if (data->meshes[mi].primitives[pi].targets_count > 0) hasAnimOrDeform = true;
        }
    }

    if (hasAnimOrDeform && data->nodes_count > 0) {
        out->animation.nodes.resize(data->nodes_count);
        for (cgltf_size ni = 0; ni < data->nodes_count; ++ni) {
            nodeToAnimIdx[&data->nodes[ni]] = static_cast<int32_t>(ni);
        }
        std::unordered_map<const cgltf_skin*, int32_t> skinToIdx;
        out->animation.skins.resize(data->skins_count);
        for (cgltf_size si = 0; si < data->skins_count; ++si) {
            const cgltf_skin& gs = data->skins[si];
            skinToIdx[&gs] = static_cast<int32_t>(si);
            AnimSkin& sk = out->animation.skins[si];
            sk.jointNodes.resize(gs.joints_count, -1);
            for (cgltf_size ji = 0; ji < gs.joints_count; ++ji) {
                auto jit = nodeToAnimIdx.find(gs.joints[ji]);
                if (jit != nodeToAnimIdx.end()) sk.jointNodes[ji] = jit->second;
            }
            sk.inverseBindMatrices.resize(gs.joints_count, Mat4f::Identity());
            if (gs.inverse_bind_matrices != nullptr) {
                for (cgltf_size ji = 0; ji < gs.joints_count; ++ji) {
                    cgltf_float m16[16]{};
                    cgltf_accessor_read_float(gs.inverse_bind_matrices, ji, m16, 16);
                    sk.inverseBindMatrices[ji] = Mat4f::FromColMajor(m16);
                }
            }
        }
        for (cgltf_size ni = 0; ni < data->nodes_count; ++ni) {
            const cgltf_node& gn = data->nodes[ni];
            AnimNode& an = out->animation.nodes[ni];
            if (gn.parent != nullptr) {
                auto pit = nodeToAnimIdx.find(gn.parent);
                if (pit != nodeToAnimIdx.end()) an.parentIdx = pit->second;
            }
            if (gn.has_matrix) {
                Mat4f lm = Mat4f::FromColMajor(gn.matrix);
                GpuDecomposedTransform d = DecomposeAffine3x4ToSRT(lm.m.data(), 0.0f);
                an.baseT = Vec3f(d.tx, d.ty, d.tz);
                an.baseR[0] = d.qx;
                an.baseR[1] = d.qy;
                an.baseR[2] = d.qz;
                an.baseR[3] = d.qw;
                an.baseS = Vec3f(d.sx, d.sy, d.sz);
            } else {
                if (gn.has_translation) {
                    an.baseT = Vec3f(gn.translation[0], gn.translation[1], gn.translation[2]);
                }
                if (gn.has_rotation) {
                    std::memcpy(an.baseR, gn.rotation, sizeof(an.baseR));
                }
                if (gn.has_scale) {
                    an.baseS = Vec3f(gn.scale[0], gn.scale[1], gn.scale[2]);
                }
            }
            if (gn.skin != nullptr) {
                auto sit = skinToIdx.find(gn.skin);
                if (sit != skinToIdx.end()) an.skinIdx = sit->second;
            }
            if (gn.weights_count > 0 && gn.weights != nullptr) {
                an.baseMorphWeights.assign(gn.weights, gn.weights + gn.weights_count);
            } else if (gn.mesh != nullptr && gn.mesh->weights_count > 0 &&
                       gn.mesh->weights != nullptr) {
                an.baseMorphWeights.assign(gn.mesh->weights,
                                           gn.mesh->weights + gn.mesh->weights_count);
            }
        }
        for (cgltf_size ai = 0; ai < data->animations_count; ++ai) {
            const cgltf_animation& ga = data->animations[ai];
            AnimClip clip;
            if (ga.name != nullptr && ga.name[0] != '\0') {
                clip.name = ga.name;
            }
            std::unordered_map<const cgltf_animation_sampler*, uint32_t> sampToIdx;
            clip.samplers.resize(ga.samplers_count);
            for (cgltf_size si = 0; si < ga.samplers_count; ++si) {
                const cgltf_animation_sampler& gs = ga.samplers[si];
                sampToIdx[&gs] = static_cast<uint32_t>(si);
                AnimSampler& dst = clip.samplers[si];
                if (gs.interpolation == cgltf_interpolation_type_step) {
                    dst.interp = AnimInterpType::kStep;
                } else if (gs.interpolation == cgltf_interpolation_type_cubic_spline) {
                    dst.interp = AnimInterpType::kCubicSpline;
                } else {
                    dst.interp = AnimInterpType::kLinear;
                }
                if (gs.input != nullptr) {
                    dst.times.resize(gs.input->count);
                    for (cgltf_size k = 0; k < gs.input->count; ++k) {
                        cgltf_accessor_read_float(gs.input, k, &dst.times[k], 1);
                        clip.duration = std::max(clip.duration, dst.times[k]);
                    }
                }
                if (gs.output != nullptr) {
                    cgltf_size comp = cgltf_num_components(gs.output->type);
                    dst.components = static_cast<uint32_t>(std::max<cgltf_size>(1, comp));
                    dst.values.resize(gs.output->count * dst.components);
                    for (cgltf_size k = 0; k < gs.output->count; ++k) {
                        cgltf_accessor_read_float(gs.output, k, &dst.values[k * dst.components],
                                                  dst.components);
                    }
                }
            }
            const size_t pendingStart = pendingPointerChannels.size();
            const size_t clipOutIdx = out->animation.clips.size();
            for (cgltf_size ci = 0; ci < ga.channels_count; ++ci) {
                const cgltf_animation_channel& gc = ga.channels[ci];
                auto sit = sampToIdx.find(gc.sampler);
                if (sit == sampToIdx.end()) continue;

                bool handledPointer = false;
                for (cgltf_size ei = 0; ei < gc.extensions_count; ++ei) {
                    const cgltf_extension& ext = gc.extensions[ei];
                    if (ext.name == nullptr || ext.data == nullptr) continue;
                    if (std::strcmp(ext.name, "KHR_animation_pointer") != 0) continue;
                    std::string ptrStr;
                    if (TryExtractJsonString(std::string(ext.data), "pointer", &ptrStr)) {
                        AnimPropertyTarget tgt = AnimPropertyTarget::kNone;
                        uint32_t rawIdx = 0u;
                        if (ParseKhrAnimationPointer(ptrStr, &tgt, &rawIdx)) {
                            pendingPointerChannels.push_back(
                                PendingPointerChannel{clipOutIdx, tgt, rawIdx, sit->second});
                            if ((tgt == AnimPropertyTarget::kLightIntensity ||
                                 tgt == AnimPropertyTarget::kLightColor ||
                                 tgt == AnimPropertyTarget::kLightRange ||
                                 tgt == AnimPropertyTarget::kLightSpotInnerCone ||
                                 tgt == AnimPropertyTarget::kLightSpotOuterCone) &&
                                rawIdx < animatedGltfLights.size()) {
                                animatedGltfLights[rawIdx] = 1u;
                            }
                            handledPointer = true;
                        }
                    }
                }
                if (handledPointer) continue;

                auto nit = nodeToAnimIdx.find(gc.target_node);
                if (nit == nodeToAnimIdx.end()) continue;
                AnimChannel ch{};
                ch.nodeIdx = nit->second;
                ch.samplerIdx = sit->second;
                if (gc.target_path == cgltf_animation_path_type_translation) {
                    ch.path = AnimPathType::kTranslation;
                } else if (gc.target_path == cgltf_animation_path_type_rotation) {
                    ch.path = AnimPathType::kRotation;
                } else if (gc.target_path == cgltf_animation_path_type_scale) {
                    ch.path = AnimPathType::kScale;
                } else if (gc.target_path == cgltf_animation_path_type_weights) {
                    ch.path = AnimPathType::kWeights;
                } else {
                    continue;
                }
                clip.channels.push_back(ch);
            }
            if (!clip.channels.empty() || pendingPointerChannels.size() > pendingStart) {
                out->animation.clips.push_back(std::move(clip));
            }
        }
    }

    int32_t nextBlasLightId = 0;
    auto extractMesh = [&](const cgltf_mesh* mesh, const Mat4f& worldMat, HostTriangleMesh* dstMesh,
                           int32_t animNodeIdx = -1) {
        if (dstMesh != nullptr) nextBlasLightId = 0;
        Mat4f invMat = worldMat.Inverse();
        bool flipWinding = (worldMat.Determinant3x3() < 0.0f);
        for (cgltf_size pi = 0; pi < mesh->primitives_count; ++pi) {
            const cgltf_primitive& prim = mesh->primitives[pi];
            if (prim.type != cgltf_primitive_type_triangles) continue;

            GltfMatMeta meta;
            meta.matId = defaultMatId;
            if (prim.material != nullptr) {
                auto mit = matMetaMap.find(prim.material);
                if (mit != matMetaMap.end()) {
                    meta = mit->second;
                }
            }
            if (meta.skipFullyTransparent) continue;

            const cgltf_accessor* posAcc = nullptr;
            const cgltf_accessor* normAcc = nullptr;
            const cgltf_accessor* tanAcc = nullptr;
            const cgltf_accessor* uv0Acc = nullptr;
            const cgltf_accessor* uv1Acc = nullptr;
            const cgltf_accessor* jointsAcc = nullptr;
            const cgltf_accessor* weightsAcc = nullptr;
            const cgltf_accessor* joints1Acc = nullptr;
            const cgltf_accessor* weights1Acc = nullptr;
            for (cgltf_size ai = 0; ai < prim.attributes_count; ++ai) {
                const cgltf_attribute& attr = prim.attributes[ai];
                if (attr.type == cgltf_attribute_type_position) posAcc = attr.data;
                if (attr.type == cgltf_attribute_type_normal) normAcc = attr.data;
                if (attr.type == cgltf_attribute_type_tangent) tanAcc = attr.data;
                if (attr.type == cgltf_attribute_type_texcoord && attr.index == 0) {
                    uv0Acc = attr.data;
                }
                if (attr.type == cgltf_attribute_type_texcoord && attr.index == 1) {
                    uv1Acc = attr.data;
                }
                if (attr.type == cgltf_attribute_type_joints && attr.index == 0) {
                    jointsAcc = attr.data;
                }
                if (attr.type == cgltf_attribute_type_weights && attr.index == 0) {
                    weightsAcc = attr.data;
                }
                if (attr.type == cgltf_attribute_type_joints && attr.index == 1) {
                    joints1Acc = attr.data;
                }
                if (attr.type == cgltf_attribute_type_weights && attr.index == 1) {
                    weights1Acc = attr.data;
                }
            }
            if (posAcc == nullptr) continue;
            const cgltf_accessor* chosenUvAcc =
                (meta.uvSet == 1 && uv1Acc != nullptr) ? uv1Acc : uv0Acc;

            cgltf_size vertCount = posAcc->count;
            std::vector<Point3f> rawPositions(vertCount);
            std::vector<Point3f> positions(vertCount);
            std::vector<Normal3f> rawNormals(vertCount);
            std::vector<Normal3f> normals(vertCount);
            std::vector<Vec4f> rawTangents(vertCount, Vec4f(1.0f, 0.0f, 0.0f, 1.0f));
            std::vector<Vec4f> tangents(vertCount, Vec4f(1.0f, 0.0f, 0.0f, 1.0f));
            std::vector<Vec2f> uvs(vertCount, Vec2f(0.0f));

            float rotCos = meta.hasUvTransform ? cosf(meta.uvTransform.rotation) : 1.0f;
            float rotSin = meta.hasUvTransform ? sinf(meta.uvTransform.rotation) : 0.0f;

            for (cgltf_size v = 0; v < vertCount; ++v) {
                float p[3]{};
                cgltf_accessor_read_float(posAcc, v, p, 3);
                rawPositions[v] = Point3f(p[0], p[1], p[2]);
                positions[v] = worldMat.TransformPoint(rawPositions[v]);
                if (normAcc != nullptr) {
                    float n[3]{};
                    cgltf_accessor_read_float(normAcc, v, n, 3);
                    Normal3f nRaw(n[0], n[1], n[2]);
                    if (LengthSquared(nRaw) > 1e-12f) {
                        rawNormals[v] = Normalize(nRaw);
                        normals[v] = worldMat.TransformNormal(nRaw, invMat);
                    }
                }
                if (tanAcc != nullptr) {
                    float tv[4]{1.0f, 0.0f, 0.0f, 1.0f};
                    cgltf_accessor_read_float(tanAcc, v, tv, 4);
                    Vec3f tRaw(tv[0], tv[1], tv[2]);
                    float tSign = (tv[3] < 0.0f) ? -1.0f : 1.0f;
                    if (LengthSquared(tRaw) > 1e-12f) {
                        Vec3f tUnit = Normalize(tRaw);
                        rawTangents[v] = Vec4f(tUnit.x, tUnit.y, tUnit.z, tSign);
                        Vec3f tWorld = worldMat.TransformVector(tUnit);
                        if (LengthSquared(tWorld) > 1e-12f) {
                            tWorld = Normalize(tWorld);
                            tangents[v] =
                                Vec4f(tWorld.x, tWorld.y, tWorld.z, flipWinding ? -tSign : tSign);
                        }
                    }
                }
                if (chosenUvAcc != nullptr) {
                    float t[2]{};
                    cgltf_accessor_read_float(chosenUvAcc, v, t, 2);
                    Vec2f uv(t[0], t[1]);
                    if (meta.hasUvTransform) {
                        float su = uv.x * meta.uvTransform.scale[0];
                        float sv = uv.y * meta.uvTransform.scale[1];
                        uv = Vec2f(su * rotCos + sv * rotSin + meta.uvTransform.offset[0],
                                   -su * rotSin + sv * rotCos + meta.uvTransform.offset[1]);
                    }
                    uvs[v] = uv;
                }
            }

            bool morphHasTangents = false;
            bool recordDeform = (dstMesh == nullptr && hasAnimOrDeform && animNodeIdx >= 0 &&
                                 (jointsAcc != nullptr || joints1Acc != nullptr ||
                                  prim.targets_count > 0 || !out->animation.clips.empty()));
            DeformableMeshBinding dm;
            if (recordDeform) {
                dm.nodeIdx = animNodeIdx;
                dm.triStart = static_cast<uint32_t>(out->mesh.geom.size());
                dm.restVerts.resize(vertCount);
                for (cgltf_size v = 0; v < vertCount; ++v) {
                    dm.restVerts[v].basePos = rawPositions[v];
                    dm.restVerts[v].baseNormal = (LengthSquared(rawNormals[v]) > 1e-12f)
                                                     ? rawNormals[v]
                                                     : Normal3f(0.0f, 1.0f, 0.0f);
                    dm.restVerts[v].baseTangent = rawTangents[v];
                    if (jointsAcc != nullptr) {
                        cgltf_uint jv[4]{};
                        cgltf_accessor_read_uint(jointsAcc, v, jv, 4);
                        for (int k = 0; k < 4; ++k) {
                            dm.restVerts[v].joints[k] = static_cast<uint16_t>(jv[k]);
                        }
                    }
                    if (weightsAcc != nullptr) {
                        cgltf_accessor_read_float(weightsAcc, v, dm.restVerts[v].weights, 4);
                    }
                    if (joints1Acc != nullptr) {
                        cgltf_uint jv1[4]{};
                        cgltf_accessor_read_uint(joints1Acc, v, jv1, 4);
                        for (int k = 0; k < 4; ++k) {
                            dm.restVerts[v].joints[4 + k] = static_cast<uint16_t>(jv1[k]);
                        }
                    }
                    if (weights1Acc != nullptr) {
                        cgltf_accessor_read_float(weights1Acc, v, &dm.restVerts[v].weights[4], 4);
                    }
                    float wSum = 0.0f;
                    for (float& w : dm.restVerts[v].weights) {
                        if (w < 0.0f) w = 0.0f;
                        wSum += w;
                    }
                    if (wSum > 1e-6f) {
                        float invW = 1.0f / wSum;
                        for (float& w : dm.restVerts[v].weights) {
                            w *= invW;
                        }
                    }
                }
                for (cgltf_size ti = 0; ti < prim.targets_count; ++ti) {
                    const cgltf_morph_target& tgt = prim.targets[ti];
                    MorphTargetData mt;
                    for (cgltf_size ai = 0; ai < tgt.attributes_count; ++ai) {
                        if (tgt.attributes[ai].data == nullptr) continue;
                        cgltf_size cnt = std::min(vertCount, tgt.attributes[ai].data->count);
                        if (tgt.attributes[ai].type == cgltf_attribute_type_position) {
                            mt.posDeltas.resize(vertCount, Vec3f(0.0f));
                            for (cgltf_size v = 0; v < cnt; ++v) {
                                float dp[3]{};
                                cgltf_accessor_read_float(tgt.attributes[ai].data, v, dp, 3);
                                mt.posDeltas[v] = Vec3f(dp[0], dp[1], dp[2]);
                            }
                        } else if (tgt.attributes[ai].type == cgltf_attribute_type_normal) {
                            mt.normalDeltas.resize(vertCount, Vec3f(0.0f));
                            for (cgltf_size v = 0; v < cnt; ++v) {
                                float dn[3]{};
                                cgltf_accessor_read_float(tgt.attributes[ai].data, v, dn, 3);
                                mt.normalDeltas[v] = Vec3f(dn[0], dn[1], dn[2]);
                            }
                        } else if (tgt.attributes[ai].type == cgltf_attribute_type_tangent) {
                            mt.tangentDeltas.resize(vertCount, Vec3f(0.0f));
                            for (cgltf_size v = 0; v < cnt; ++v) {
                                float dt[3]{};
                                cgltf_accessor_read_float(tgt.attributes[ai].data, v, dt, 3);
                                mt.tangentDeltas[v] = Vec3f(dt[0], dt[1], dt[2]);
                            }
                            morphHasTangents = true;
                        }
                    }
                    dm.morphTargets.push_back(std::move(mt));
                }
            }
            const bool writeTangents = (tanAcc != nullptr || morphHasTangents);

            const GpuMaterial* matPtr =
                (meta.matId < out->materials.size()) ? &out->materials[meta.matId] : nullptr;
            bool hasEmit = (Luminance(meta.emission) > 0.0f);
            auto emitTri = [&](cgltf_size i0, cgltf_size i1, cgltf_size i2) {
                if (i0 >= vertCount || i1 >= vertCount || i2 >= vertCount) return;
                if (flipWinding) {
                    std::swap(i1, i2);
                }
                const Point3f& p0 = positions[i0];
                const Point3f& p1 = positions[i1];
                const Point3f& p2 = positions[i2];
                Normal3f flatN;
                if (!ComputeTriangleGeomNormal(p0, p1, p2, &flatN)) return;
                Normal3f n0 = (normAcc != nullptr && LengthSquared(normals[i0]) > 1e-12f)
                                  ? normals[i0]
                                  : flatN;
                Normal3f n1 = (normAcc != nullptr && LengthSquared(normals[i1]) > 1e-12f)
                                  ? normals[i1]
                                  : flatN;
                Normal3f n2 = (normAcc != nullptr && LengthSquared(normals[i2]) > 1e-12f)
                                  ? normals[i2]
                                  : flatN;

                Vec3f triEmission = meta.emission;
                float fluxScale = 1.0f;
                if (hasEmit && meta.emissiveTexId >= 0 &&
                    static_cast<size_t>(meta.emissiveTexId) < out->textures.size()) {
                    const HostTexture& emTex = out->textures[meta.emissiveTexId];
                    const Vec2f& u0 = uvs[i0];
                    const Vec2f& u1 = uvs[i1];
                    const Vec2f& u2 = uvs[i2];
                    Vec2f uCent = (u0 + u1 + u2) * (1.0f / 3.0f);
                    float sumLum = SampleWrappedTexLum(emTex, u0) + SampleWrappedTexLum(emTex, u1) +
                                   SampleWrappedTexLum(emTex, u2) +
                                   SampleWrappedTexLum(emTex, uCent) +
                                   SampleWrappedTexLum(emTex, 0.5f * (u0 + u1)) +
                                   SampleWrappedTexLum(emTex, 0.5f * (u1 + u2)) +
                                   SampleWrappedTexLum(emTex, 0.5f * (u2 + u0));
                    float avgLum = sumLum / 7.0f;
                    if (avgLum <= 1e-6f) {
                        triEmission = Vec3f(0.0f);
                    } else {
                        fluxScale = avgLum;
                    }
                }

                if (dstMesh != nullptr) {
                    TriGeom tg{};
                    tg.v0 = p0;
                    tg.origTriIdx = static_cast<uint32_t>(dstMesh->geom.size());
                    tg.v1 = p1;
                    tg.flags = (matPtr != nullptr &&
                                (matPtr->flags & (kMatFlagAlphaMask | kMatFlagAlphaBlend)) != 0u)
                                   ? kTriFlagAlphaMask
                                   : kTriFlagNone;
                    tg.v2 = p2;
                    dstMesh->geom.push_back(tg);

                    TriShading ts{};
                    ts.n0 = Normalize(n0);
                    ts.n1 = Normalize(n1);
                    ts.n2 = Normalize(n2);
                    ts.matId = meta.matId;
                    ts.lightId =
                        (hasEmit && Luminance(triEmission) > 0.0f) ? nextBlasLightId++ : -1;
                    ts.geomNormal = flatN;
                    ts.uv0 = uvs[i0];
                    ts.uv1 = uvs[i1];
                    ts.uv2 = uvs[i2];
                    dstMesh->shading.push_back(ts);
                    if (writeTangents || !dstMesh->vertexExtra.empty()) {
                        TriVertexExtra defVe{};
                        defVe.vcol0 = 0xFFFFFFFFu;
                        defVe.vcol1 = 0xFFFFFFFFu;
                        defVe.vcol2 = 0xFFFFFFFFu;
                        if (dstMesh->vertexExtra.size() + 1u < dstMesh->geom.size()) {
                            dstMesh->vertexExtra.resize(dstMesh->geom.size() - 1u, defVe);
                        }
                        TriVertexExtra ve = defVe;
                        if (writeTangents) {
                            ve.tangent0 = tangents[i0];
                            ve.tangent1 = tangents[i1];
                            ve.tangent2 = tangents[i2];
                            ve.extraFlags |= kTriExtraTangents;
                        }
                        dstMesh->vertexExtra.push_back(ve);
                    }
                    return;
                }

                AddTriangle(*out, p0, p1, p2, n0, n1, n2, uvs[i0], uvs[i1], uvs[i2], meta.matId,
                            triEmission, fluxScale);
                if (writeTangents || !out->mesh.vertexExtra.empty()) {
                    TriVertexExtra defVe{};
                    defVe.vcol0 = 0xFFFFFFFFu;
                    defVe.vcol1 = 0xFFFFFFFFu;
                    defVe.vcol2 = 0xFFFFFFFFu;
                    if (out->mesh.vertexExtra.size() + 1u < out->mesh.geom.size()) {
                        out->mesh.vertexExtra.resize(out->mesh.geom.size() - 1u, defVe);
                    }
                    TriVertexExtra ve = defVe;
                    if (writeTangents) {
                        ve.tangent0 = tangents[i0];
                        ve.tangent1 = tangents[i1];
                        ve.tangent2 = tangents[i2];
                        ve.extraFlags |= kTriExtraTangents;
                    }
                    out->mesh.vertexExtra.push_back(ve);
                }
                if (recordDeform) {
                    dm.triVertIndices.push_back(static_cast<uint32_t>(i0));
                    dm.triVertIndices.push_back(static_cast<uint32_t>(i1));
                    dm.triVertIndices.push_back(static_cast<uint32_t>(i2));
                    ++dm.triCount;
                }
            };

            if (prim.indices != nullptr) {
                for (cgltf_size idx = 0; idx + 2 < prim.indices->count; idx += 3) {
                    emitTri(cgltf_accessor_read_index(prim.indices, idx + 0),
                            cgltf_accessor_read_index(prim.indices, idx + 1),
                            cgltf_accessor_read_index(prim.indices, idx + 2));
                }
            } else {
                for (cgltf_size idx = 0; idx + 2 < vertCount; idx += 3) {
                    emitTri(idx + 0, idx + 1, idx + 2);
                }
            }
            if (recordDeform && dm.triCount > 0u) {
                out->animation.deformBindings.push_back(std::move(dm));
            }
        }
    };

    const cgltf_scene* scene = (data->scene != nullptr)
                                   ? data->scene
                                   : ((data->scenes_count > 0) ? &data->scenes[0] : nullptr);

    std::unordered_map<const cgltf_mesh*, uint32_t> meshUseCount;
    if (scene != nullptr) {
        auto countUses = [&](auto& self, const cgltf_node* node) -> void {
            if (node->mesh != nullptr) {
                uint32_t add = 1u;
                if (node->has_mesh_gpu_instancing &&
                    node->mesh_gpu_instancing.attributes_count > 0 &&
                    node->mesh_gpu_instancing.attributes[0].data != nullptr) {
                    add =
                        static_cast<uint32_t>(node->mesh_gpu_instancing.attributes[0].data->count);
                }
                meshUseCount[node->mesh] += add;
            }
            for (cgltf_size c = 0; c < node->children_count; ++c) {
                self(self, node->children[c]);
            }
        };
        for (cgltf_size n = 0; n < scene->nodes_count; ++n) {
            countUses(countUses, scene->nodes[n]);
        }
    }

    std::unordered_map<const cgltf_mesh*, uint32_t> meshToBlasIdx;
    for (cgltf_size mi = 0; mi < data->meshes_count; ++mi) {
        const cgltf_mesh* mesh = &data->meshes[mi];
        auto useIt = meshUseCount.find(mesh);
        if (useIt == meshUseCount.end() || useIt->second < 2u) continue;
        uint32_t usageCount = useIt->second;
        cgltf_size triCount = 0;
        for (cgltf_size pi = 0; pi < mesh->primitives_count; ++pi) {
            const cgltf_primitive& prim = mesh->primitives[pi];
            if (prim.type != cgltf_primitive_type_triangles) continue;
            if (prim.indices != nullptr) {
                triCount += prim.indices->count / 3;
            } else {
                for (cgltf_size ai = 0; ai < prim.attributes_count; ++ai) {
                    if (prim.attributes[ai].type == cgltf_attribute_type_position &&
                        prim.attributes[ai].data != nullptr) {
                        triCount += prim.attributes[ai].data->count / 3;
                        break;
                    }
                }
            }
        }
        if (triCount * usageCount >= 64u || usageCount >= 8u) {
            HostTriangleMesh localMesh;
            extractMesh(mesh, Mat4f::Identity(), &localMesh);
            if (!localMesh.geom.empty()) {
                uint32_t blasIdx = static_cast<uint32_t>(out->blasMeshes.size());
                out->blasMeshes.push_back(std::move(localMesh));
                meshToBlasIdx[mesh] = blasIdx;
            }
        }
    }

    auto emitPlacement = [&](const cgltf_mesh* mesh, const Mat4f& worldMat, int32_t animNodeIdx) {
        auto it = meshToBlasIdx.find(mesh);
        if (it != meshToBlasIdx.end()) {
            int32_t instIdx = static_cast<int32_t>(out->instances.size());
            out->instances.push_back(HostInstanceDesc{it->second, worldMat});
            if (animNodeIdx >= 0 &&
                static_cast<size_t>(animNodeIdx) < out->animation.nodes.size()) {
                out->animation.nodes[animNodeIdx].instanceIndices.push_back(instIdx);
            }
        } else {
            extractMesh(mesh, worldMat, nullptr, animNodeIdx);
        }
    };

    std::unordered_map<const cgltf_light*, uint32_t> gltfLightToPunctualIdx;
    std::unordered_map<const cgltf_camera*, uint32_t> gltfCamToSceneCamIdx;

    auto visitNode = [&](auto& self, const cgltf_node* node) -> void {
        cgltf_float mat16[16]{};
        cgltf_node_transform_world(node, mat16);
        Mat4f worldMat = Mat4f::FromColMajor(mat16);
        int32_t animNodeIdx = -1;
        auto nit = nodeToAnimIdx.find(node);
        if (nit != nodeToAnimIdx.end()) animNodeIdx = nit->second;

        if (node->mesh != nullptr) {
            if (node->has_mesh_gpu_instancing && node->mesh_gpu_instancing.attributes_count > 0) {
                const cgltf_accessor* transAcc = nullptr;
                const cgltf_accessor* rotAcc = nullptr;
                const cgltf_accessor* scaleAcc = nullptr;
                for (cgltf_size ai = 0; ai < node->mesh_gpu_instancing.attributes_count; ++ai) {
                    const cgltf_attribute& attr = node->mesh_gpu_instancing.attributes[ai];
                    if (attr.name == nullptr) continue;
                    if (std::strcmp(attr.name, "TRANSLATION") == 0) {
                        transAcc = attr.data;
                    } else if (std::strcmp(attr.name, "ROTATION") == 0) {
                        rotAcc = attr.data;
                    } else if (std::strcmp(attr.name, "SCALE") == 0) {
                        scaleAcc = attr.data;
                    }
                }
                cgltf_size instCount = node->mesh_gpu_instancing.attributes[0].data->count;
                for (cgltf_size inst = 0; inst < instCount; ++inst) {
                    Vec3f t(0.0f);
                    float q[4] = {0.0f, 0.0f, 0.0f, 1.0f};
                    Vec3f s(1.0f);
                    if (transAcc != nullptr) {
                        float tv[3]{};
                        cgltf_accessor_read_float(transAcc, inst, tv, 3);
                        t = Vec3f(tv[0], tv[1], tv[2]);
                    }
                    if (rotAcc != nullptr) {
                        cgltf_accessor_read_float(rotAcc, inst, q, 4);
                    }
                    if (scaleAcc != nullptr) {
                        float sv[3]{};
                        cgltf_accessor_read_float(scaleAcc, inst, sv, 3);
                        s = Vec3f(sv[0], sv[1], sv[2]);
                    }
                    Mat4f instWorld = worldMat * Mat4f::FromTRS(t, q, s);
                    emitPlacement(node->mesh, instWorld, -1);
                }
            } else {
                emitPlacement(node->mesh, worldMat, animNodeIdx);
            }
        }
        if (node->light != nullptr) {
            const cgltf_light* l = node->light;
            const cgltf_size rawLightIdx =
                (data->lights != nullptr) ? static_cast<cgltf_size>(l - data->lights) : 0u;
            const bool isAnimLight =
                (rawLightIdx < animatedGltfLights.size() && animatedGltfLights[rawLightIdx] != 0u);
            Vec3f colorInt = Vec3f(l->color[0], l->color[1], l->color[2]) * l->intensity;
            if (((l->intensity > 0.0f && Luminance(colorInt) > 0.0f) || isAnimLight) &&
                (l->type == cgltf_light_type_directional || l->type == cgltf_light_type_point ||
                 l->type == cgltf_light_type_spot)) {
                GpuPunctualLight pl{};
                pl.position = worldMat.TransformPoint(Point3f(0.0f, 0.0f, 0.0f));
                Vec3f dir = worldMat.TransformVector(Vec3f(0.0f, 0.0f, -1.0f));
                pl.direction =
                    (LengthSquared(dir) > 1e-12f) ? Normalize(dir) : Vec3f(0.0f, -1.0f, 0.0f);
                Vec3f eu = worldMat.TransformVector(Vec3f(1.0f, 0.0f, 0.0f));
                pl.edgeU = (LengthSquared(eu) > 1e-12f) ? Normalize(eu) : Vec3f(1.0f, 0.0f, 0.0f);
                pl.colorIntensity = colorInt;
                pl.range = (l->range > 0.0f) ? l->range : 0.0f;
                if (l->type == cgltf_light_type_directional) {
                    pl.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
                } else if (l->type == cgltf_light_type_point) {
                    pl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
                } else {
                    pl.type = static_cast<uint32_t>(PunctualLightType::kSpot);
                    float cosOut = cosf(l->spot_outer_cone_angle);
                    float cosIn = cosf(l->spot_inner_cone_angle);
                    if (cosIn < cosOut + 1e-4f) cosIn = cosOut + 1e-4f;
                    pl.cosOuter = cosOut;
                    pl.cosInner = cosIn;
                }

                std::string extrasJson = ExtractExtrasJson(data, l->extras);
                if (extrasJson.empty()) {
                    extrasJson = ExtractExtrasJson(data, node->extras);
                }
                if (!extrasJson.empty()) {
                    std::string iesPathRel;
                    std::string goboPathRel;
                    if (TryExtractJsonString(extrasJson, "ies", &iesPathRel) ||
                        TryExtractJsonString(extrasJson, "iesProfile", &iesPathRel)) {
                        std::filesystem::path p(iesPathRel);
                        std::string fullPath =
                            p.is_relative() ? (baseDir / p).string() : p.string();
                        HostTexture iesTex;
                        IESProfileInfo info{};
                        if (LoadIESProfileFromFile(fullPath, &iesTex, nullptr, &info, 0.0f,
                                                   baseDir.string())) {
                            int32_t texId = static_cast<int32_t>(out->textures.size());
                            out->textures.push_back(std::move(iesTex));
                            pl.SetProfileTexId(texId);
                            pl.flags |= kPunctualFlagScalarProfile;
                            pl.colorIntensity *= info.tiltMultiplier;
                        }
                    } else if (TryExtractJsonString(extrasJson, "gobo", &goboPathRel) ||
                               TryExtractJsonString(extrasJson, "goboTexture", &goboPathRel)) {
                        std::filesystem::path p(goboPathRel);
                        std::string fullPath =
                            p.is_relative() ? (baseDir / p).string() : p.string();
                        HostTexture goboTex;
                        if (LoadTextureFromFile(fullPath, true, &goboTex)) {
                            goboTex.wrap = TextureWrap::kBlack;
                            goboTex.wrapV = TextureWrap::kBlack;
                            if (goboTex.height > 0u) {
                                pl.goboAspect = static_cast<float>(goboTex.width) /
                                                static_cast<float>(goboTex.height);
                            }
                            int32_t texId = static_cast<int32_t>(out->textures.size());
                            out->textures.push_back(std::move(goboTex));
                            pl.SetProfileTexId(texId);
                            pl.flags |= kPunctualFlagGobo;
                        }
                    }
                    float aspectVal = 0.0f;
                    if (TryExtractJsonFloat(extrasJson, "goboAspect", &aspectVal)) {
                        pl.goboAspect = std::max(1e-4f, aspectVal);
                    }
                    float rollDeg = 0.0f;
                    if (TryExtractJsonFloat(extrasJson, "goboRoll", &rollDeg)) {
                        pl.goboRollRad = Radians(rollDeg);
                    }
                }
                const uint32_t plIdx = static_cast<uint32_t>(out->punctualLights.size());
                out->punctualLights.push_back(pl);
                gltfLightToPunctualIdx[l] = plIdx;
                if (out->animation.lightBases.size() <= plIdx) {
                    out->animation.lightBases.resize(static_cast<size_t>(plIdx) + 1u);
                }
                out->animation.lightBases[plIdx] =
                    AnimLightBase{Vec3f(l->color[0], l->color[1], l->color[2]), l->intensity, true};
                if (animNodeIdx >= 0 &&
                    static_cast<size_t>(animNodeIdx) < out->animation.nodes.size()) {
                    out->animation.nodes[static_cast<size_t>(animNodeIdx)]
                        .punctualLightIndices.push_back(static_cast<int32_t>(plIdx));
                }
            }
        }
        if (node->camera != nullptr && (node->camera->type == cgltf_camera_type_perspective ||
                                        node->camera->type == cgltf_camera_type_orthographic)) {
            Point3f pos = worldMat.TransformPoint(Point3f(0.0f, 0.0f, 0.0f));
            Vec3f fwd = Normalize(worldMat.TransformVector(Vec3f(0.0f, 0.0f, -1.0f)));
            Vec3f up = Normalize(worldMat.TransformVector(Vec3f(0.0f, 1.0f, 0.0f)));
            CameraParams cp{};
            cp.position = pos;
            cp.lookAt = pos + fwd;
            cp.up = up;
            if (node->camera->type == cgltf_camera_type_perspective) {
                cp.type = CameraType::kPerspective;
                float deg = node->camera->data.perspective.yfov * (180.0f / kPi);
                cp.vfovDeg = (deg > 0.5f && deg < 179.0f) ? deg : 42.0f;
            } else {
                cp.type = CameraType::kOrthographic;
                float xm = node->camera->data.orthographic.xmag;
                float ym = node->camera->data.orthographic.ymag;
                cp.screenWindow[0] = -xm;
                cp.screenWindow[1] = xm;
                cp.screenWindow[2] = -ym;
                cp.screenWindow[3] = ym;
                cp.hasScreenWindow = true;
            }
            std::string camName;
            if (node->camera->name != nullptr && node->camera->name[0] != '\0') {
                camName = node->camera->name;
            } else if (node->name != nullptr && node->name[0] != '\0') {
                camName = node->name;
            } else {
                camName = "Camera " + std::to_string(out->cameras.size());
            }
            const uint32_t camIdx = static_cast<uint32_t>(out->cameras.size());
            out->cameras.push_back(NamedCamera{camName, cp});
            gltfCamToSceneCamIdx[node->camera] = camIdx;
            if (animNodeIdx >= 0 &&
                static_cast<size_t>(animNodeIdx) < out->animation.nodes.size()) {
                out->animation.nodes[static_cast<size_t>(animNodeIdx)].cameraIndices.push_back(
                    static_cast<int32_t>(camIdx));
            }
            if (!out->hasCamera) {
                out->defaultCamera = cp;
                out->hasCamera = true;
            }
        }
        for (cgltf_size c = 0; c < node->children_count; ++c) {
            self(self, node->children[c]);
        }
    };

    if (scene != nullptr) {
        for (cgltf_size n = 0; n < scene->nodes_count; ++n) {
            visitNode(visitNode, scene->nodes[n]);
        }
    }

    for (const PendingPointerChannel& ppc : pendingPointerChannels) {
        if (ppc.clipIdx >= out->animation.clips.size()) continue;
        uint32_t resolvedIdx = 0u;
        bool valid = false;
        switch (ppc.target) {
        case AnimPropertyTarget::kLightIntensity:
        case AnimPropertyTarget::kLightColor:
        case AnimPropertyTarget::kLightRange:
        case AnimPropertyTarget::kLightSpotInnerCone:
        case AnimPropertyTarget::kLightSpotOuterCone:
            if (data->lights != nullptr && ppc.rawIdx < data->lights_count) {
                auto it = gltfLightToPunctualIdx.find(&data->lights[ppc.rawIdx]);
                if (it != gltfLightToPunctualIdx.end()) {
                    resolvedIdx = it->second;
                    valid = true;
                }
            }
            break;
        case AnimPropertyTarget::kCameraFovY:
        case AnimPropertyTarget::kCameraFocalDistance:
        case AnimPropertyTarget::kCameraApertureRadius:
        case AnimPropertyTarget::kCameraAspect:
            if (data->cameras != nullptr && ppc.rawIdx < data->cameras_count) {
                auto it = gltfCamToSceneCamIdx.find(&data->cameras[ppc.rawIdx]);
                if (it != gltfCamToSceneCamIdx.end()) {
                    resolvedIdx = it->second;
                    valid = true;
                }
            }
            break;
        case AnimPropertyTarget::kMaterialBaseColor:
        case AnimPropertyTarget::kMaterialRoughness:
        case AnimPropertyTarget::kMaterialMetallic:
        case AnimPropertyTarget::kMaterialEmissive:
        case AnimPropertyTarget::kMaterialOpacity:
        case AnimPropertyTarget::kMaterialIor:
            if (ppc.rawIdx < gltfMatIndexToSceneMatId.size()) {
                resolvedIdx = gltfMatIndexToSceneMatId[ppc.rawIdx];
                valid = true;
            }
            break;
        case AnimPropertyTarget::kNone:
        default:
            break;
        }
        if (valid) {
            out->animation.clips[ppc.clipIdx].propertyChannels.push_back(
                AnimPropertyChannel{ppc.target, resolvedIdx, ppc.samplerIdx});
        }
    }

    cgltf_free(data);
    return !out->mesh.geom.empty() || !out->instances.empty();
}

} // namespace pbrt
