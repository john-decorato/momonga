#include "scene/loaders/obj_loader.hpp"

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
#include <cstdio>
#include <filesystem>
#include <unordered_map>
#include <vector>

namespace pbrt {

namespace {

int32_t LoadCachedTexture(const std::filesystem::path& baseDir, const std::string& texName,
                          bool isSRGB, std::unordered_map<std::string, int32_t>& cache,
                          SceneData* out) {
    if (texName.empty()) return -1;
    std::filesystem::path fullPath = baseDir / texName;
    std::string key = fullPath.lexically_normal().string() + (isSRGB ? "#srgb" : "#lin");
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;

    HostTexture tex;
    if (!LoadTextureFromFile(fullPath.string(), isSRGB, &tex)) {
        cache[key] = -1;
        return -1;
    }
    int32_t id = static_cast<int32_t>(out->textures.size());
    out->textures.push_back(std::move(tex));
    cache[key] = id;
    return id;
}

} // namespace

bool LoadObjScene(const std::string& path, SceneData* out) {
    if (out == nullptr) return false;
    std::filesystem::path fsPath(path);
    std::filesystem::path baseDir = fsPath.parent_path();

    tinyobj::ObjReaderConfig config;
    config.mtl_search_path = baseDir.string();
    config.triangulate = true;

    tinyobj::ObjReader reader;
    if (!reader.ParseFromFile(path, config)) {
        std::fprintf(stderr, "[OBJ] Failed to load %s: %s\n", path.c_str(), reader.Error().c_str());
        return false;
    }

    if (!reader.Warning().empty()) {
        std::fprintf(stderr, "[OBJ] Warning (%s): %s\n", path.c_str(), reader.Warning().c_str());
    }

    const tinyobj::attrib_t& attrib = reader.GetAttrib();
    const std::vector<tinyobj::shape_t>& shapes = reader.GetShapes();
    const std::vector<tinyobj::material_t>& objMats = reader.GetMaterials();

    std::unordered_map<std::string, int32_t> texCache;
    std::vector<Vec3f> matEmissions(objMats.size(), Vec3f(0.0f));
    std::vector<uint32_t> objToGpuMat(objMats.size(), 0u);

    uint32_t defaultMatId = static_cast<uint32_t>(out->materials.size());
    out->materials.push_back(MakeMatteMaterial(Vec3f(0.73f, 0.73f, 0.73f)));

    for (size_t i = 0; i < objMats.size(); ++i) {
        const tinyobj::material_t& m = objMats[i];
        Vec3f kd(m.diffuse[0], m.diffuse[1], m.diffuse[2]);
        Vec3f ks(m.specular[0], m.specular[1], m.specular[2]);
        Vec3f ke(m.emission[0], m.emission[1], m.emission[2]);
        Vec3f tf(m.transmittance[0], m.transmittance[1], m.transmittance[2]);

        int32_t albedoTex = LoadCachedTexture(baseDir, m.diffuse_texname, true, texCache, out);
        if (albedoTex >= 0 && Luminance(kd) < 1e-4f) {
            kd = Vec3f(1.0f);
        }

        float rough = (m.roughness > 0.0f)
                          ? Clamp(m.roughness, 0.02f, 1.0f)
                          : Clamp(sqrtf(2.0f / (std::max(1.0f, m.shininess) + 2.0f)), 0.02f, 1.0f);
        float ior = (m.ior > 1.0f) ? m.ior : 1.5f;

        GpuMaterial gm;
        if (m.illum == 7 || m.dissolve < 0.99f) {
            Vec3f tint = (Luminance(tf) > 0.01f) ? tf : Vec3f(0.96f, 0.99f, 0.99f);
            float gRough = (m.roughness > 0.005f) ? Clamp(m.roughness, 0.0f, 1.0f) : 0.0f;
            gm = MakeGlassMaterial(tint, ior, gRough);
        } else if (m.metallic > 0.05f) {
            gm = MakePrincipledMaterial(kd, Clamp(m.metallic, 0.0f, 1.0f), rough, ior);
        } else if (Luminance(ks) > 0.04f && m.shininess > 2.0f) {
            gm = MakePlasticMaterial(kd, ks, rough, ior);
        } else {
            gm = MakeMatteMaterial(kd, 0.0f);
        }
        gm.albedoTexId = albedoTex;

        objToGpuMat[i] = static_cast<uint32_t>(out->materials.size());
        out->materials.push_back(gm);
        matEmissions[i] = ke;
    }

    for (const auto& shape : shapes) {
        size_t indexOffset = 0;
        for (size_t f = 0; f < shape.mesh.num_face_vertices.size(); ++f) {
            size_t fv = static_cast<size_t>(shape.mesh.num_face_vertices[f]);
            if (fv != 3) {
                indexOffset += fv;
                continue;
            }

            int matIdx = (f < shape.mesh.material_ids.size()) ? shape.mesh.material_ids[f] : -1;
            uint32_t gpuMatId = (matIdx >= 0 && static_cast<size_t>(matIdx) < objToGpuMat.size())
                                    ? objToGpuMat[static_cast<size_t>(matIdx)]
                                    : defaultMatId;
            Vec3f emission = (matIdx >= 0 && static_cast<size_t>(matIdx) < matEmissions.size())
                                 ? matEmissions[static_cast<size_t>(matIdx)]
                                 : Vec3f(0.0f);

            Point3f v[3];
            Normal3f n[3];
            Vec2f uv[3];
            bool hasAllNormals = true;

            for (size_t c = 0; c < 3; ++c) {
                tinyobj::index_t idx = shape.mesh.indices[indexOffset + c];
                int vi = idx.vertex_index;
                v[c] = Point3f(attrib.vertices[3 * vi + 0], attrib.vertices[3 * vi + 1],
                               attrib.vertices[3 * vi + 2]);
                if (idx.normal_index >= 0) {
                    int ni = idx.normal_index;
                    n[c] = Normal3f(attrib.normals[3 * ni + 0], attrib.normals[3 * ni + 1],
                                    attrib.normals[3 * ni + 2]);
                } else {
                    hasAllNormals = false;
                }
                if (idx.texcoord_index >= 0) {
                    int ti = idx.texcoord_index;
                    uv[c] =
                        Vec2f(attrib.texcoords[2 * ti + 0], 1.0f - attrib.texcoords[2 * ti + 1]);
                } else {
                    uv[c] = Vec2f(0.0f);
                }
            }

            if (!hasAllNormals) {
                Vec3f gn = Cross(v[1] - v[0], v[2] - v[0]);
                if (LengthSquared(gn) < 1e-16f) {
                    indexOffset += fv;
                    continue;
                }
                Normal3f flatN = Normalize(gn);
                n[0] = flatN;
                n[1] = flatN;
                n[2] = flatN;
            }

            AddTriangle(*out, v[0], v[1], v[2], n[0], n[1], n[2], uv[0], uv[1], uv[2], gpuMatId,
                        emission);
            indexOffset += fv;
        }
    }

    return !out->mesh.geom.empty();
}

} // namespace pbrt
