#include "scene/loaders/ply_loader.hpp"

#include "core/io_utils.hpp"
#include "scene/loaders/loader_utils.hpp"
#include "scene/scene_geometry.hpp"

#include <miniply.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>

namespace pbrt {
namespace {

float NormalizePlyColorValue(float raw, miniply::PLYPropertyType propType) {
    switch (propType) {
    case miniply::PLYPropertyType::UChar:
    case miniply::PLYPropertyType::Char:
        return Clamp(raw * (1.0f / 255.0f), 0.0f, 1.0f);
    case miniply::PLYPropertyType::UShort:
    case miniply::PLYPropertyType::Short:
        return Clamp(raw * (1.0f / 65535.0f), 0.0f, 1.0f);
    case miniply::PLYPropertyType::Int:
    case miniply::PLYPropertyType::UInt:
        return (raw > 1.0f) ? Clamp(raw * (1.0f / 255.0f), 0.0f, 1.0f) : Clamp(raw, 0.0f, 1.0f);
    case miniply::PLYPropertyType::Float:
    case miniply::PLYPropertyType::Double:
    default:
        return Clamp(raw, 0.0f, 1.0f);
    }
}

uint32_t FindPlyScalarProperty(const miniply::PLYReader& reader, const char* const* names,
                               size_t count) {
    const miniply::PLYElement* elem = reader.element();
    if (elem == nullptr) return miniply::kInvalidIndex;
    for (size_t i = 0u; i < count; ++i) {
        const uint32_t idx = reader.find_property(names[i]);
        if (idx != miniply::kInvalidIndex &&
            elem->properties[idx].countType == miniply::PLYPropertyType::None) {
            return idx;
        }
    }
    for (uint32_t pi = 0u; pi < static_cast<uint32_t>(elem->properties.size()); ++pi) {
        if (elem->properties[pi].countType != miniply::PLYPropertyType::None) continue;
        const std::string low = ToLowerAscii(elem->properties[pi].name);
        for (size_t i = 0u; i < count; ++i) {
            if (low == names[i]) return pi;
        }
    }
    return miniply::kInvalidIndex;
}

uint32_t FindPlyListProperty(const miniply::PLYReader& reader, const char* const* names,
                             size_t count) {
    const miniply::PLYElement* elem = reader.element();
    if (elem == nullptr) return miniply::kInvalidIndex;
    for (size_t i = 0u; i < count; ++i) {
        const uint32_t idx = reader.find_property(names[i]);
        if (idx != miniply::kInvalidIndex &&
            elem->properties[idx].countType != miniply::PLYPropertyType::None) {
            return idx;
        }
    }
    for (uint32_t pi = 0u; pi < static_cast<uint32_t>(elem->properties.size()); ++pi) {
        if (elem->properties[pi].countType == miniply::PLYPropertyType::None) continue;
        const std::string low = ToLowerAscii(elem->properties[pi].name);
        for (size_t i = 0u; i < count; ++i) {
            if (low == names[i]) return pi;
        }
    }
    return miniply::kInvalidIndex;
}

struct PlyTriEmit {
    uint32_t idx[3]{};
    Vec2f uv[3]{};
    uint32_t matId = 0u;
};

} // namespace

bool LoadPlyMesh(const std::string& path, const Mat4f& xform, uint32_t matId, const Vec3f& emission,
                 SceneData* out, bool flipWinding, bool reverseNormals, bool smoothNormals,
                 float pointRadius) {
    if (out == nullptr) return false;
    miniply::PLYReader reader(path.c_str());
    if (!reader.valid()) {
        std::fprintf(stderr, "[PLY] Failed to open %s\n", path.c_str());
        return false;
    }

    std::vector<float> pos;
    std::vector<float> norm;
    std::vector<float> uv;
    std::vector<float> vertCol;
    std::vector<float> vertAlpha;
    bool hasNormals = false;
    bool hasVertUVs = false;
    bool hasVertColors = false;
    bool hasVertAlpha = false;
    uint32_t numVerts = 0u;

    std::vector<uint32_t> faceVertCounts;
    std::vector<int32_t> faceRawIndices;
    std::vector<uint32_t> faceUvCounts;
    std::vector<float> faceTexcoords;
    std::vector<int32_t> faceMatIds;
    bool hasFaceIndices = false;
    bool hasFaceUVs = false;
    bool hasFaceMatIds = false;

    while (reader.has_element()) {
        if (reader.element_is(miniply::kPLYVertexElement) && reader.load_element()) {
            numVerts = reader.num_rows();
            uint32_t posIdxs[3]{};
            if (!reader.find_pos(posIdxs)) {
                std::fprintf(stderr, "[PLY] No vertex positions in %s\n", path.c_str());
                return false;
            }
            pos.resize(static_cast<size_t>(numVerts) * 3u);
            reader.extract_properties(posIdxs, 3u, miniply::PLYPropertyType::Float, pos.data());

            uint32_t normIdxs[3]{};
            if (reader.find_normal(normIdxs)) {
                hasNormals = true;
                norm.resize(static_cast<size_t>(numVerts) * 3u);
                reader.extract_properties(normIdxs, 3u, miniply::PLYPropertyType::Float,
                                          norm.data());
            }

            uint32_t uvIdxs[2]{};
            if (reader.find_texcoord(uvIdxs)) {
                hasVertUVs = true;
                uv.resize(static_cast<size_t>(numVerts) * 2u);
                reader.extract_properties(uvIdxs, 2u, miniply::PLYPropertyType::Float, uv.data());
            }

            uint32_t colIdxs[3]{};
            if (reader.find_color(colIdxs)) {
                hasVertColors = true;
                vertCol.resize(static_cast<size_t>(numVerts) * 3u);
                reader.extract_properties(colIdxs, 3u, miniply::PLYPropertyType::Float,
                                          vertCol.data());
                const miniply::PLYElement* vElem = reader.element();
                if (vElem != nullptr) {
                    const miniply::PLYPropertyType t0 = vElem->properties[colIdxs[0]].type;
                    const miniply::PLYPropertyType t1 = vElem->properties[colIdxs[1]].type;
                    const miniply::PLYPropertyType t2 = vElem->properties[colIdxs[2]].type;
                    for (uint32_t i = 0u; i < numVerts; ++i) {
                        vertCol[static_cast<size_t>(i) * 3u + 0u] =
                            NormalizePlyColorValue(vertCol[static_cast<size_t>(i) * 3u + 0u], t0);
                        vertCol[static_cast<size_t>(i) * 3u + 1u] =
                            NormalizePlyColorValue(vertCol[static_cast<size_t>(i) * 3u + 1u], t1);
                        vertCol[static_cast<size_t>(i) * 3u + 2u] =
                            NormalizePlyColorValue(vertCol[static_cast<size_t>(i) * 3u + 2u], t2);
                    }
                }
                static const char* const kAlphaNames[] = {"alpha", "a"};
                const uint32_t alphaProp = FindPlyScalarProperty(reader, kAlphaNames, 2u);
                if (alphaProp != miniply::kInvalidIndex) {
                    hasVertAlpha = true;
                    vertAlpha.resize(numVerts);
                    reader.extract_properties(&alphaProp, 1u, miniply::PLYPropertyType::Float,
                                              vertAlpha.data());
                    if (vElem != nullptr) {
                        const miniply::PLYPropertyType ta = vElem->properties[alphaProp].type;
                        for (uint32_t i = 0u; i < numVerts; ++i) {
                            vertAlpha[i] = NormalizePlyColorValue(vertAlpha[i], ta);
                        }
                    }
                }
            }
        } else if (reader.element_is(miniply::kPLYFaceElement) && reader.load_element()) {
            uint32_t faceIdxProp[1]{};
            if (reader.find_indices(faceIdxProp)) {
                const uint32_t faceRows = reader.num_rows();
                const uint32_t* counts = reader.get_list_counts(faceIdxProp[0]);
                const uint32_t totalIdx = reader.sum_of_list_counts(faceIdxProp[0]);
                if (faceRows > 0u && counts != nullptr && totalIdx > 0u) {
                    hasFaceIndices = true;
                    faceVertCounts.assign(counts, counts + faceRows);
                    faceRawIndices.resize(totalIdx);
                    reader.extract_list_property(faceIdxProp[0], miniply::PLYPropertyType::Int,
                                                 faceRawIndices.data());

                    static const char* const kUvListNames[] = {"texcoord", "texcoords"};
                    const uint32_t uvProp = FindPlyListProperty(reader, kUvListNames, 2u);
                    if (uvProp != miniply::kInvalidIndex) {
                        const uint32_t* uvCounts = reader.get_list_counts(uvProp);
                        const uint32_t totalUvs = reader.sum_of_list_counts(uvProp);
                        if (uvCounts != nullptr && totalUvs > 0u) {
                            hasFaceUVs = true;
                            faceUvCounts.assign(uvCounts, uvCounts + faceRows);
                            faceTexcoords.resize(totalUvs);
                            reader.extract_list_property(uvProp, miniply::PLYPropertyType::Float,
                                                         faceTexcoords.data());
                        }
                    }

                    static const char* const kMatNames[] = {"material_index", "matid",
                                                            "material_id"};
                    const uint32_t matProp = FindPlyScalarProperty(reader, kMatNames, 3u);
                    if (matProp != miniply::kInvalidIndex) {
                        hasFaceMatIds = true;
                        faceMatIds.resize(faceRows);
                        reader.extract_properties(&matProp, 1u, miniply::PLYPropertyType::Int,
                                                  faceMatIds.data());
                    }
                }
            }
        }
        reader.next_element();
    }

    if (pos.empty() || numVerts == 0u) {
        std::fprintf(stderr, "[PLY] Empty vertex buffer in %s\n", path.c_str());
        return false;
    }

    const float det = xform.Determinant3x3();
    const bool detNeg = (det < 0.0f);
    const bool singularXform = (std::fabs(det) < 1e-12f);
    const Mat4f invXform = singularXform ? Mat4f::Identity() : xform.Inverse();
    const bool effFlipWinding = (detNeg ^ flipWinding);

    std::vector<Point3f> xPos(numVerts);
    std::vector<Normal3f> xNorm(numVerts, Normal3f(0.0f, 1.0f, 0.0f));
    std::vector<uint8_t> normValid(numVerts, 0u);
    for (uint32_t i = 0u; i < numVerts; ++i) {
        xPos[i] = xform.TransformPoint(Point3f(pos[static_cast<size_t>(i) * 3u + 0u],
                                               pos[static_cast<size_t>(i) * 3u + 1u],
                                               pos[static_cast<size_t>(i) * 3u + 2u]));
        if (hasNormals) {
            const Vec3f rawN(norm[static_cast<size_t>(i) * 3u + 0u],
                             norm[static_cast<size_t>(i) * 3u + 1u],
                             norm[static_cast<size_t>(i) * 3u + 2u]);
            if (LengthSquared(rawN) > 1e-12f) {
                const Normal3f tn(
                    invXform(0, 0) * rawN.x + invXform(1, 0) * rawN.y + invXform(2, 0) * rawN.z,
                    invXform(0, 1) * rawN.x + invXform(1, 1) * rawN.y + invXform(2, 1) * rawN.z,
                    invXform(0, 2) * rawN.x + invXform(1, 2) * rawN.y + invXform(2, 2) * rawN.z);
                if (LengthSquared(tn) > 1e-12f) {
                    xNorm[i] = Normalize(tn);
                    normValid[i] = 1u;
                }
            }
        }
    }

    if (!hasFaceIndices || faceVertCounts.empty() || faceRawIndices.empty()) {
        std::unordered_map<uint32_t, uint32_t> colorBuckets;
        const float safeRadius = std::max(1e-6f, pointRadius);
        const bool quantizeCoarse = hasVertColors && (numVerts > 16384u);

        out->analyticPrims.reserve(out->analyticPrims.size() + numVerts);
        for (uint32_t i = 0u; i < numVerts; ++i) {
            uint32_t ptMatId = matId;
            if (hasVertColors) {
                float r = vertCol[static_cast<size_t>(i) * 3u + 0u];
                float g = vertCol[static_cast<size_t>(i) * 3u + 1u];
                float b = vertCol[static_cast<size_t>(i) * 3u + 2u];
                uint32_t key = PackVertexColorRGBA8(r, g, b, 1.0f);
                if (quantizeCoarse && colorBuckets.size() >= 4096u) {
                    const uint32_t qr = static_cast<uint32_t>(std::lround(r * 31.0f)) & 31u;
                    const uint32_t qg = static_cast<uint32_t>(std::lround(g * 63.0f)) & 63u;
                    const uint32_t qb = static_cast<uint32_t>(std::lround(b * 31.0f)) & 31u;
                    r = static_cast<float>(qr) / 31.0f;
                    g = static_cast<float>(qg) / 63.0f;
                    b = static_cast<float>(qb) / 31.0f;
                    key = (qr) | (qg << 5u) | (qb << 11u) | (1u << 31u);
                }
                auto bit = colorBuckets.find(key);
                if (bit != colorBuckets.end()) {
                    ptMatId = bit->second;
                } else {
                    const uint32_t newMatId = out->AddMaterial(MakeMatteMaterial(Vec3f(r, g, b)));
                    colorBuckets.emplace(key, newMatId);
                    ptMatId = newMatId;
                }
            }

            GpuAnalyticPrim ap{};
            ap.type = static_cast<uint32_t>(AnalyticPrimType::kPoint);
            ap.matId = ptMatId;
            ap.p0 = xPos[i].x;
            ap.p1 = xPos[i].y;
            ap.p2 = xPos[i].z;
            ap.p3 = safeRadius;
            if (hasNormals && normValid[i] != 0u) {
                const Normal3f pn = reverseNormals ? -xNorm[i] : xNorm[i];
                ap.q0 = pn.x;
                ap.q1 = pn.y;
                ap.q2 = pn.z;
            }
            ap.transformIdx = kInvalidExtraIndex;
            ap.motionIdx = kInvalidExtraIndex;
            out->analyticPrims.push_back(ap);
        }
        return true;
    }

    auto resolveFaceMatId = [&](size_t faceIdx) -> uint32_t {
        if (!hasFaceMatIds || faceIdx >= faceMatIds.size()) return matId;
        const int32_t rawId = faceMatIds[faceIdx];
        if (rawId < 0 || rawId > 4096) return matId;
        const uint32_t targetId = static_cast<uint32_t>(rawId);
        while (out->materials.size() <= targetId) {
            if (matId < out->materials.size()) {
                (void)out->CloneMaterial(matId);
            } else {
                (void)out->AddMaterial(MakeMatteMaterial(Vec3f(0.75f)));
            }
        }
        return targetId;
    };

    std::vector<PlyTriEmit> tris;
    tris.reserve(faceVertCounts.size());

    std::vector<float> polyLocalPos;
    std::vector<int> polyCornerIds;
    std::vector<int> polyTriCornerIds;

    size_t idxOffset = 0u;
    size_t uvOffset = 0u;
    for (size_t f = 0u; f < faceVertCounts.size(); ++f) {
        const uint32_t fv = faceVertCounts[f];
        const uint32_t uvCountF = (hasFaceUVs && f < faceUvCounts.size()) ? faceUvCounts[f] : 0u;
        if (idxOffset + fv > faceRawIndices.size()) break;

        const bool faceHasUv =
            hasFaceUVs && (uvCountF >= 2u * fv) && (uvOffset + uvCountF <= faceTexcoords.size());
        const uint32_t fMatId = resolveFaceMatId(f);

        auto cornerUv = [&](uint32_t localC, uint32_t vertIdx) -> Vec2f {
            if (faceHasUv) {
                return Vec2f(faceTexcoords[uvOffset + static_cast<size_t>(localC) * 2u + 0u],
                             faceTexcoords[uvOffset + static_cast<size_t>(localC) * 2u + 1u]);
            }
            if (hasVertUVs && vertIdx < numVerts) {
                return Vec2f(uv[static_cast<size_t>(vertIdx) * 2u + 0u],
                             uv[static_cast<size_t>(vertIdx) * 2u + 1u]);
            }
            return Vec2f(0.0f);
        };

        if (fv >= 3u) {
            bool allVertsValid = true;
            for (uint32_t c = 0u; c < fv; ++c) {
                const int32_t vi = faceRawIndices[idxOffset + c];
                if (vi < 0 || static_cast<uint32_t>(vi) >= numVerts) {
                    allVertsValid = false;
                    break;
                }
            }
            if (allVertsValid) {
                if (fv == 3u) {
                    const uint32_t c0 = 0u;
                    const uint32_t c1 = effFlipWinding ? 2u : 1u;
                    const uint32_t c2 = effFlipWinding ? 1u : 2u;
                    const uint32_t i0 = static_cast<uint32_t>(faceRawIndices[idxOffset + c0]);
                    const uint32_t i1 = static_cast<uint32_t>(faceRawIndices[idxOffset + c1]);
                    const uint32_t i2 = static_cast<uint32_t>(faceRawIndices[idxOffset + c2]);
                    PlyTriEmit tri{};
                    tri.idx[0] = i0;
                    tri.idx[1] = i1;
                    tri.idx[2] = i2;
                    tri.uv[0] = cornerUv(c0, i0);
                    tri.uv[1] = cornerUv(c1, i1);
                    tri.uv[2] = cornerUv(c2, i2);
                    tri.matId = fMatId;
                    tris.push_back(tri);
                } else {
                    polyLocalPos.resize(static_cast<size_t>(fv) * 3u);
                    polyCornerIds.resize(fv);
                    for (uint32_t c = 0u; c < fv; ++c) {
                        const uint32_t vi = static_cast<uint32_t>(faceRawIndices[idxOffset + c]);
                        polyLocalPos[static_cast<size_t>(c) * 3u + 0u] =
                            pos[static_cast<size_t>(vi) * 3u + 0u];
                        polyLocalPos[static_cast<size_t>(c) * 3u + 1u] =
                            pos[static_cast<size_t>(vi) * 3u + 1u];
                        polyLocalPos[static_cast<size_t>(c) * 3u + 2u] =
                            pos[static_cast<size_t>(vi) * 3u + 2u];
                        polyCornerIds[c] = static_cast<int>(c);
                    }
                    polyTriCornerIds.resize(static_cast<size_t>(fv - 2u) * 3u);
                    const uint32_t numTri = miniply::triangulate_polygon(
                        fv, polyLocalPos.data(), fv, polyCornerIds.data(), polyTriCornerIds.data());
                    for (uint32_t t = 0u; t < numTri; ++t) {
                        const uint32_t c0 = static_cast<uint32_t>(
                            polyTriCornerIds[static_cast<size_t>(t) * 3u + 0u]);
                        const uint32_t c1 =
                            static_cast<uint32_t>(polyTriCornerIds[static_cast<size_t>(t) * 3u +
                                                                   (effFlipWinding ? 2u : 1u)]);
                        const uint32_t c2 =
                            static_cast<uint32_t>(polyTriCornerIds[static_cast<size_t>(t) * 3u +
                                                                   (effFlipWinding ? 1u : 2u)]);
                        if (c0 >= fv || c1 >= fv || c2 >= fv) continue;
                        const uint32_t i0 = static_cast<uint32_t>(faceRawIndices[idxOffset + c0]);
                        const uint32_t i1 = static_cast<uint32_t>(faceRawIndices[idxOffset + c1]);
                        const uint32_t i2 = static_cast<uint32_t>(faceRawIndices[idxOffset + c2]);
                        PlyTriEmit tri{};
                        tri.idx[0] = i0;
                        tri.idx[1] = i1;
                        tri.idx[2] = i2;
                        tri.uv[0] = cornerUv(c0, i0);
                        tri.uv[1] = cornerUv(c1, i1);
                        tri.uv[2] = cornerUv(c2, i2);
                        tri.matId = fMatId;
                        tris.push_back(tri);
                    }
                }
            }
        }
        idxOffset += fv;
        uvOffset += uvCountF;
    }

    if (tris.empty()) {
        std::fprintf(stderr, "[PLY] No valid triangles in %s\n", path.c_str());
        return false;
    }

    std::vector<Normal3f> smoothNorm;
    std::vector<uint8_t> smoothValid;
    if (!hasNormals && smoothNormals) {
        std::vector<Vec3f> smoothAcc(numVerts, Vec3f(0.0f));
        for (const PlyTriEmit& tri : tris) {
            const Point3f& v0 = xPos[tri.idx[0]];
            const Point3f& v1 = xPos[tri.idx[1]];
            const Point3f& v2 = xPos[tri.idx[2]];
            if (!ComputeTriangleGeomNormal(v0, v1, v2, nullptr)) continue;
            const Vec3f areaN = Cross(v1 - v0, v2 - v0);
            smoothAcc[tri.idx[0]] += areaN;
            smoothAcc[tri.idx[1]] += areaN;
            smoothAcc[tri.idx[2]] += areaN;
        }
        smoothNorm.assign(numVerts, Normal3f(0.0f, 1.0f, 0.0f));
        smoothValid.assign(numVerts, 0u);
        for (uint32_t i = 0u; i < numVerts; ++i) {
            if (LengthSquared(smoothAcc[i]) > 1e-16f) {
                smoothNorm[i] = Normal3f(Normalize(smoothAcc[i]));
                smoothValid[i] = 1u;
            }
        }
    }

    for (const PlyTriEmit& tri : tris) {
        const uint32_t i0 = tri.idx[0];
        const uint32_t i1 = tri.idx[1];
        const uint32_t i2 = tri.idx[2];
        const Point3f& v0 = xPos[i0];
        const Point3f& v1 = xPos[i1];
        const Point3f& v2 = xPos[i2];

        Normal3f geomN;
        if (!ComputeTriangleGeomNormal(v0, v1, v2, &geomN)) continue;

        auto pickNormal = [&](uint32_t vi) -> Normal3f {
            if (hasNormals) {
                if (normValid[vi] != 0u) return reverseNormals ? -xNorm[vi] : xNorm[vi];
                return geomN;
            }
            if (smoothNormals && vi < smoothValid.size() && smoothValid[vi] != 0u) {
                return smoothNorm[vi];
            }
            return geomN;
        };

        const Normal3f n0 = pickNormal(i0);
        const Normal3f n1 = pickNormal(i1);
        const Normal3f n2 = pickNormal(i2);

        const size_t prevTriCount = out->mesh.geom.size();
        AddTriangle(*out, v0, v1, v2, n0, n1, n2, tri.uv[0], tri.uv[1], tri.uv[2], tri.matId,
                    emission);
        if (out->mesh.geom.size() > prevTriCount) {
            auto packVert = [&](uint32_t vi) -> uint32_t {
                const float r = vertCol[static_cast<size_t>(vi) * 3u + 0u];
                const float g = vertCol[static_cast<size_t>(vi) * 3u + 1u];
                const float b = vertCol[static_cast<size_t>(vi) * 3u + 2u];
                const float a = hasVertAlpha ? vertAlpha[vi] : 1.0f;
                return PackVertexColorRGBA8(r, g, b, a);
            };
            AppendTriangleVertexExtra(&out->mesh, false, Vec4f(), Vec4f(), Vec4f(), false, Vec2f(),
                                      Vec2f(), Vec2f(), hasVertColors,
                                      hasVertColors ? packVert(i0) : 0xFFFFFFFFu,
                                      hasVertColors ? packVert(i1) : 0xFFFFFFFFu,
                                      hasVertColors ? packVert(i2) : 0xFFFFFFFFu);
        }
    }

    return !out->mesh.geom.empty();
}

} // namespace pbrt
