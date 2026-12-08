#include "scene/loaders/ply_loader.hpp"

#include <miniply.h>

#include <cstdio>
#include <vector>

namespace pbrt {

bool LoadPlyMesh(const std::string& path, const Mat4f& xform, uint32_t matId, const Vec3f& emission,
                 SceneData* out, bool flipWinding, bool reverseNormals) {
    if (out == nullptr) return false;
    miniply::PLYReader reader(path.c_str());
    if (!reader.valid()) {
        std::fprintf(stderr, "[PLY] Failed to open %s\n", path.c_str());
        return false;
    }

    std::vector<float> pos;
    std::vector<float> norm;
    std::vector<float> uv;
    std::vector<uint32_t> indices;
    bool hasNormals = false;
    bool hasUVs = false;
    uint32_t numVerts = 0;

    uint32_t posIdxs[3]{};
    uint32_t normIdxs[3]{};
    uint32_t uvIdxs[2]{};

    while (reader.has_element()) {
        if (reader.element_is(miniply::kPLYVertexElement) && reader.load_element()) {
            numVerts = reader.num_rows();
            if (!reader.find_pos(posIdxs)) {
                std::fprintf(stderr, "[PLY] No vertex positions in %s\n", path.c_str());
                return false;
            }
            pos.resize(static_cast<size_t>(numVerts) * 3);
            reader.extract_properties(posIdxs, 3, miniply::PLYPropertyType::Float, pos.data());

            if (reader.find_normal(normIdxs)) {
                hasNormals = true;
                norm.resize(static_cast<size_t>(numVerts) * 3);
                reader.extract_properties(normIdxs, 3, miniply::PLYPropertyType::Float,
                                          norm.data());
            }
            if (reader.find_texcoord(uvIdxs)) {
                hasUVs = true;
                uv.resize(static_cast<size_t>(numVerts) * 2);
                reader.extract_properties(uvIdxs, 2, miniply::PLYPropertyType::Float, uv.data());
            }
        } else if (reader.element_is(miniply::kPLYFaceElement) && reader.load_element()) {
            uint32_t faceIdxProp[1]{};
            if (reader.find_indices(faceIdxProp)) {
                bool polys = reader.requires_triangulation(faceIdxProp[0]);
                if (polys && pos.empty()) {
                    std::fprintf(stderr, "[PLY] Face element precedes vertex element in %s\n",
                                 path.c_str());
                    return false;
                }
                if (polys) {
                    indices.resize(static_cast<size_t>(reader.num_triangles(faceIdxProp[0])) * 3);
                    reader.extract_triangles(faceIdxProp[0], pos.data(), numVerts,
                                             miniply::PLYPropertyType::Int, indices.data());
                } else {
                    indices.resize(static_cast<size_t>(reader.num_rows()) * 3);
                    reader.extract_list_property(faceIdxProp[0], miniply::PLYPropertyType::Int,
                                                 indices.data());
                }
            }
        }
        reader.next_element();
    }

    if (pos.empty() || indices.empty()) {
        std::fprintf(stderr, "[PLY] Empty mesh in %s\n", path.c_str());
        return false;
    }

    Mat4f invXform = xform.Inverse();
    std::vector<Point3f> xPos(numVerts);
    std::vector<Normal3f> xNorm(numVerts);
    for (uint32_t i = 0; i < numVerts; ++i) {
        xPos[i] = xform.TransformPoint(Point3f(pos[i * 3 + 0], pos[i * 3 + 1], pos[i * 3 + 2]));
        if (hasNormals) {
            xNorm[i] = xform.TransformNormal(
                Normal3f(norm[i * 3 + 0], norm[i * 3 + 1], norm[i * 3 + 2]), invXform);
        }
    }

    size_t triCount = indices.size() / 3;
    for (size_t t = 0; t < triCount; ++t) {
        uint32_t i0 = indices[t * 3 + 0];
        uint32_t i1 = indices[t * 3 + (flipWinding ? 2 : 1)];
        uint32_t i2 = indices[t * 3 + (flipWinding ? 1 : 2)];
        if (i0 >= numVerts || i1 >= numVerts || i2 >= numVerts) continue;

        const Point3f& v0 = xPos[i0];
        const Point3f& v1 = xPos[i1];
        const Point3f& v2 = xPos[i2];

        Vec3f gn = Cross(v1 - v0, v2 - v0);
        if (LengthSquared(gn) < 1e-16f) continue;
        Normal3f geomN = Normalize(gn);

        Normal3f n0 = hasNormals ? (reverseNormals ? -xNorm[i0] : xNorm[i0]) : geomN;
        Normal3f n1 = hasNormals ? (reverseNormals ? -xNorm[i1] : xNorm[i1]) : geomN;
        Normal3f n2 = hasNormals ? (reverseNormals ? -xNorm[i2] : xNorm[i2]) : geomN;

        Vec2f t0 = hasUVs ? Vec2f(uv[i0 * 2 + 0], uv[i0 * 2 + 1]) : Vec2f(0.0f);
        Vec2f t1 = hasUVs ? Vec2f(uv[i1 * 2 + 0], uv[i1 * 2 + 1]) : Vec2f(0.0f);
        Vec2f t2 = hasUVs ? Vec2f(uv[i2 * 2 + 0], uv[i2 * 2 + 1]) : Vec2f(0.0f);

        AddTriangle(*out, v0, v1, v2, n0, n1, n2, t0, t1, t2, matId, emission);
    }

    return true;
}

} // namespace pbrt
