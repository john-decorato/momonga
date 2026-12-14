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

uint32_t FindPlyProperty(const miniply::PLYReader& reader, const char* const* names, size_t count,
                         bool expectList) {
    const miniply::PLYElement* elem = reader.element();
    if (elem == nullptr) return miniply::kInvalidIndex;
    auto matchesKind = [&](uint32_t pi) {
        const bool isList = elem->properties[pi].countType != miniply::PLYPropertyType::None;
        return isList == expectList;
    };
    for (size_t i = 0u; i < count; ++i) {
        const uint32_t idx = reader.find_property(names[i]);
        if (idx != miniply::kInvalidIndex && matchesKind(idx)) return idx;
    }
    for (uint32_t pi = 0u; pi < static_cast<uint32_t>(elem->properties.size()); ++pi) {
        if (!matchesKind(pi)) continue;
        const std::string low = ToLowerAscii(elem->properties[pi].name);
        for (size_t i = 0u; i < count; ++i) {
            if (low == names[i]) return pi;
        }
    }
    return miniply::kInvalidIndex;
}

struct PlyRawData {
    std::vector<float> pos, norm, uv, vertCol, vertAlpha;
    bool hasNormals = false, hasVertUVs = false, hasVertColors = false, hasVertAlpha = false;
    uint32_t numVerts = 0u;

    std::vector<uint32_t> faceVertCounts, faceUvCounts;
    std::vector<int32_t> faceRawIndices, faceMatIds;
    std::vector<float> faceTexcoords;
    bool hasFaceIndices = false, hasFaceUVs = false, hasFaceMatIds = false;
};

struct PlyTriEmit {
    uint32_t idx[3]{};
    Vec2f uv[3]{};
    uint32_t matId = 0u;
};

bool ReadPlyRawData(const std::string& path, PlyRawData* d) {
    miniply::PLYReader reader(path.c_str());
    if (!reader.valid()) {
        std::fprintf(stderr, "[PLY] Failed to open %s\n", path.c_str());
        return false;
    }
    while (reader.has_element()) {
        if (reader.element_is(miniply::kPLYVertexElement) && reader.load_element()) {
            d->numVerts = reader.num_rows();
            uint32_t posIdxs[3]{};
            if (!reader.find_pos(posIdxs)) {
                std::fprintf(stderr, "[PLY] No vertex positions in %s\n", path.c_str());
                return false;
            }
            d->pos.resize(static_cast<size_t>(d->numVerts) * 3u);
            reader.extract_properties(posIdxs, 3u, miniply::PLYPropertyType::Float, d->pos.data());

            uint32_t normIdxs[3]{};
            if (reader.find_normal(normIdxs)) {
                d->hasNormals = true;
                d->norm.resize(static_cast<size_t>(d->numVerts) * 3u);
                reader.extract_properties(normIdxs, 3u, miniply::PLYPropertyType::Float,
                                          d->norm.data());
            }
            uint32_t uvIdxs[2]{};
            if (reader.find_texcoord(uvIdxs)) {
                d->hasVertUVs = true;
                d->uv.resize(static_cast<size_t>(d->numVerts) * 2u);
                reader.extract_properties(uvIdxs, 2u, miniply::PLYPropertyType::Float,
                                          d->uv.data());
            }
            uint32_t colIdxs[3]{};
            if (reader.find_color(colIdxs)) {
                d->hasVertColors = true;
                d->vertCol.resize(static_cast<size_t>(d->numVerts) * 3u);
                reader.extract_properties(colIdxs, 3u, miniply::PLYPropertyType::Float,
                                          d->vertCol.data());
                const miniply::PLYElement* vElem = reader.element();
                if (vElem != nullptr) {
                    const miniply::PLYPropertyType types[3] = {vElem->properties[colIdxs[0]].type,
                                                               vElem->properties[colIdxs[1]].type,
                                                               vElem->properties[colIdxs[2]].type};
                    for (uint32_t i = 0u; i < d->numVerts; ++i) {
                        for (size_t c = 0u; c < 3u; ++c) {
                            float& vc = d->vertCol[static_cast<size_t>(i) * 3u + c];
                            vc = NormalizePlyColorValue(vc, types[c]);
                        }
                    }
                }
                static const char* const kAlphaNames[] = {"alpha", "a"};
                if (const uint32_t alphaProp = FindPlyProperty(reader, kAlphaNames, 2u, false);
                    alphaProp != miniply::kInvalidIndex) {
                    d->hasVertAlpha = true;
                    d->vertAlpha.resize(d->numVerts);
                    reader.extract_properties(&alphaProp, 1u, miniply::PLYPropertyType::Float,
                                              d->vertAlpha.data());
                    if (vElem != nullptr) {
                        const miniply::PLYPropertyType ta = vElem->properties[alphaProp].type;
                        for (float& a : d->vertAlpha)
                            a = NormalizePlyColorValue(a, ta);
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
                    d->hasFaceIndices = true;
                    d->faceVertCounts.assign(counts, counts + faceRows);
                    d->faceRawIndices.resize(totalIdx);
                    reader.extract_list_property(faceIdxProp[0], miniply::PLYPropertyType::Int,
                                                 d->faceRawIndices.data());

                    static const char* const kUvListNames[] = {"texcoord", "texcoords"};
                    if (const uint32_t uvProp = FindPlyProperty(reader, kUvListNames, 2u, true);
                        uvProp != miniply::kInvalidIndex) {
                        const uint32_t* uvCounts = reader.get_list_counts(uvProp);
                        const uint32_t totalUvs = reader.sum_of_list_counts(uvProp);
                        if (uvCounts != nullptr && totalUvs > 0u) {
                            d->hasFaceUVs = true;
                            d->faceUvCounts.assign(uvCounts, uvCounts + faceRows);
                            d->faceTexcoords.resize(totalUvs);
                            reader.extract_list_property(uvProp, miniply::PLYPropertyType::Float,
                                                         d->faceTexcoords.data());
                        }
                    }
                    static const char* const kMatNames[] = {"material_index", "matid",
                                                            "material_id"};
                    if (const uint32_t matProp = FindPlyProperty(reader, kMatNames, 3u, false);
                        matProp != miniply::kInvalidIndex) {
                        d->hasFaceMatIds = true;
                        d->faceMatIds.resize(faceRows);
                        reader.extract_properties(&matProp, 1u, miniply::PLYPropertyType::Int,
                                                  d->faceMatIds.data());
                    }
                }
            }
        }
        reader.next_element();
    }
    if (d->pos.empty() || d->numVerts == 0u) {
        std::fprintf(stderr, "[PLY] Empty vertex buffer in %s\n", path.c_str());
        return false;
    }
    return true;
}

void EmitPlyPointCloud(const PlyRawData& d, const std::vector<Point3f>& xPos,
                       const std::vector<Normal3f>& xNorm, const std::vector<uint8_t>& normValid,
                       uint32_t matId, bool reverseNormals, float pointRadius, SceneData* out) {
    std::unordered_map<uint32_t, uint32_t> colorBuckets;
    const float safeRadius = std::max(1e-6f, pointRadius);
    const bool quantizeCoarse = d.hasVertColors && (d.numVerts > 16384u);
    out->analyticPrims.reserve(out->analyticPrims.size() + d.numVerts);

    for (uint32_t i = 0u; i < d.numVerts; ++i) {
        uint32_t ptMatId = matId;
        if (d.hasVertColors) {
            float r = d.vertCol[static_cast<size_t>(i) * 3u + 0u];
            float g = d.vertCol[static_cast<size_t>(i) * 3u + 1u];
            float b = d.vertCol[static_cast<size_t>(i) * 3u + 2u];
            uint32_t key = PackVertexColorRGBA8(r, g, b, 1.0f);
            if (quantizeCoarse && colorBuckets.size() >= 4096u) {
                const uint32_t qr = static_cast<uint32_t>(std::lround(r * 31.0f)) & 31u;
                const uint32_t qg = static_cast<uint32_t>(std::lround(g * 63.0f)) & 63u;
                const uint32_t qb = static_cast<uint32_t>(std::lround(b * 31.0f)) & 31u;
                r = static_cast<float>(qr) / 31.0f;
                g = static_cast<float>(qg) / 63.0f;
                b = static_cast<float>(qb) / 31.0f;
                key = qr | (qg << 5u) | (qb << 11u) | (1u << 31u);
            }
            auto [it, inserted] = colorBuckets.try_emplace(key, 0u);
            if (inserted) it->second = out->AddMaterial(MakeMatteMaterial(Vec3f(r, g, b)));
            ptMatId = it->second;
        }
        GpuAnalyticPrim ap{};
        ap.type = static_cast<uint32_t>(AnalyticPrimType::kPoint);
        ap.matId = ptMatId;
        ap.p0 = xPos[i].x;
        ap.p1 = xPos[i].y;
        ap.p2 = xPos[i].z;
        ap.p3 = safeRadius;
        if (d.hasNormals && normValid[i] != 0u) {
            const Normal3f pn = reverseNormals ? -xNorm[i] : xNorm[i];
            ap.q0 = pn.x;
            ap.q1 = pn.y;
            ap.q2 = pn.z;
        }
        ap.transformIdx = kInvalidExtraIndex;
        ap.motionIdx = kInvalidExtraIndex;
        out->analyticPrims.push_back(ap);
    }
}

std::vector<PlyTriEmit> TriangulatePlyFaces(const PlyRawData& d, uint32_t matId,
                                            bool effFlipWinding, SceneData* out) {
    auto resolveFaceMatId = [&](size_t faceIdx) -> uint32_t {
        if (!d.hasFaceMatIds || faceIdx >= d.faceMatIds.size()) return matId;
        const int32_t rawId = d.faceMatIds[faceIdx];
        if (rawId < 0 || rawId > 4096) return matId;
        const uint32_t targetId = static_cast<uint32_t>(rawId);
        while (out->materials.size() <= targetId) {
            (void)(matId < out->materials.size()
                       ? out->CloneMaterial(matId)
                       : out->AddMaterial(MakeMatteMaterial(Vec3f(0.75f))));
        }
        return targetId;
    };

    std::vector<PlyTriEmit> tris;
    tris.reserve(d.faceVertCounts.size());
    std::vector<float> polyLocalPos;
    std::vector<int> polyCornerIds, polyTriCornerIds;

    size_t idxOffset = 0u, uvOffset = 0u;
    for (size_t f = 0u; f < d.faceVertCounts.size(); ++f) {
        const uint32_t fv = d.faceVertCounts[f];
        const uint32_t uvCountF =
            (d.hasFaceUVs && f < d.faceUvCounts.size()) ? d.faceUvCounts[f] : 0u;
        if (idxOffset + fv > d.faceRawIndices.size()) break;

        const bool faceHasUv = d.hasFaceUVs && (uvCountF >= 2u * fv) &&
                               (uvOffset + uvCountF <= d.faceTexcoords.size());
        const uint32_t fMatId = resolveFaceMatId(f);
        auto cornerUv = [&](uint32_t localC, uint32_t vertIdx) -> Vec2f {
            if (faceHasUv) {
                return Vec2f(d.faceTexcoords[uvOffset + static_cast<size_t>(localC) * 2u],
                             d.faceTexcoords[uvOffset + static_cast<size_t>(localC) * 2u + 1u]);
            }
            if (d.hasVertUVs && vertIdx < d.numVerts) {
                return Vec2f(d.uv[static_cast<size_t>(vertIdx) * 2u],
                             d.uv[static_cast<size_t>(vertIdx) * 2u + 1u]);
            }
            return Vec2f(0.0f);
        };
        auto pushCornerTri = [&](uint32_t c0, uint32_t c1, uint32_t c2) {
            const uint32_t i0 = static_cast<uint32_t>(d.faceRawIndices[idxOffset + c0]);
            const uint32_t i1 = static_cast<uint32_t>(d.faceRawIndices[idxOffset + c1]);
            const uint32_t i2 = static_cast<uint32_t>(d.faceRawIndices[idxOffset + c2]);
            tris.push_back(PlyTriEmit{
                {i0, i1, i2}, {cornerUv(c0, i0), cornerUv(c1, i1), cornerUv(c2, i2)}, fMatId});
        };

        if (fv >= 3u) {
            bool allValid = true;
            for (uint32_t c = 0u; c < fv; ++c) {
                const int32_t vi = d.faceRawIndices[idxOffset + c];
                if (vi < 0 || static_cast<uint32_t>(vi) >= d.numVerts) {
                    allValid = false;
                    break;
                }
            }
            if (allValid) {
                if (fv == 3u) {
                    pushCornerTri(0u, effFlipWinding ? 2u : 1u, effFlipWinding ? 1u : 2u);
                } else {
                    polyLocalPos.resize(static_cast<size_t>(fv) * 3u);
                    polyCornerIds.resize(fv);
                    for (uint32_t c = 0u; c < fv; ++c) {
                        const uint32_t vi = static_cast<uint32_t>(d.faceRawIndices[idxOffset + c]);
                        polyLocalPos[static_cast<size_t>(c) * 3u + 0u] =
                            d.pos[static_cast<size_t>(vi) * 3u + 0u];
                        polyLocalPos[static_cast<size_t>(c) * 3u + 1u] =
                            d.pos[static_cast<size_t>(vi) * 3u + 1u];
                        polyLocalPos[static_cast<size_t>(c) * 3u + 2u] =
                            d.pos[static_cast<size_t>(vi) * 3u + 2u];
                        polyCornerIds[c] = static_cast<int>(c);
                    }
                    polyTriCornerIds.resize(static_cast<size_t>(fv - 2u) * 3u);
                    const uint32_t numTri = miniply::triangulate_polygon(
                        fv, polyLocalPos.data(), fv, polyCornerIds.data(), polyTriCornerIds.data());
                    for (uint32_t t = 0u; t < numTri; ++t) {
                        const uint32_t c0 =
                            static_cast<uint32_t>(polyTriCornerIds[static_cast<size_t>(t) * 3u]);
                        const uint32_t c1 =
                            static_cast<uint32_t>(polyTriCornerIds[static_cast<size_t>(t) * 3u +
                                                                   (effFlipWinding ? 2u : 1u)]);
                        const uint32_t c2 =
                            static_cast<uint32_t>(polyTriCornerIds[static_cast<size_t>(t) * 3u +
                                                                   (effFlipWinding ? 1u : 2u)]);
                        if (c0 < fv && c1 < fv && c2 < fv) pushCornerTri(c0, c1, c2);
                    }
                }
            }
        }
        idxOffset += fv;
        uvOffset += uvCountF;
    }
    return tris;
}

void EmitPlyTriangles(const PlyRawData& d, const std::vector<Point3f>& xPos,
                      const std::vector<Normal3f>& xNorm, const std::vector<uint8_t>& normValid,
                      const std::vector<PlyTriEmit>& tris, const Vec3f& emission,
                      bool reverseNormals, bool smoothNormals, SceneData* out) {
    std::vector<Normal3f> smoothNorm;
    std::vector<uint8_t> smoothValid;
    if (!d.hasNormals && smoothNormals) {
        AccumulateSmoothVertexNormals(
            d.numVerts, xPos,
            [&](auto&& fn) {
                for (const PlyTriEmit& tri : tris)
                    fn(tri.idx[0], tri.idx[1], tri.idx[2]);
            },
            &smoothNorm, &smoothValid);
    }

    auto packVert = [&](uint32_t vi) -> uint32_t {
        if (!d.hasVertColors) return 0xFFFFFFFFu;
        const size_t base = static_cast<size_t>(vi) * 3u;
        return PackVertexColorRGBA8(d.vertCol[base], d.vertCol[base + 1u], d.vertCol[base + 2u],
                                    d.hasVertAlpha ? d.vertAlpha[vi] : 1.0f);
    };

    for (const PlyTriEmit& tri : tris) {
        const uint32_t i0 = tri.idx[0], i1 = tri.idx[1], i2 = tri.idx[2];
        const Point3f &v0 = xPos[i0], &v1 = xPos[i1], &v2 = xPos[i2];
        Normal3f geomN;
        if (!ComputeTriangleGeomNormal(v0, v1, v2, &geomN)) continue;

        auto pickNormal = [&](uint32_t vi) -> Normal3f {
            if (d.hasNormals)
                return (normValid[vi] != 0u) ? (reverseNormals ? -xNorm[vi] : xNorm[vi]) : geomN;
            if (smoothNormals && vi < smoothValid.size() && smoothValid[vi] != 0u)
                return smoothNorm[vi];
            return geomN;
        };
        const size_t prevTriCount = out->mesh.geom.size();
        AddTriangle(*out, v0, v1, v2, pickNormal(i0), pickNormal(i1), pickNormal(i2), tri.uv[0],
                    tri.uv[1], tri.uv[2], tri.matId, emission);
        if (out->mesh.geom.size() > prevTriCount) {
            AppendTriangleVertexColors(&out->mesh, d.hasVertColors, packVert(i0), packVert(i1),
                                       packVert(i2));
        }
    }
}

} // namespace

bool LoadPlyMesh(const std::string& path, const Mat4f& xform, uint32_t matId, const Vec3f& emission,
                 SceneData* out, bool flipWinding, bool reverseNormals, bool smoothNormals,
                 float pointRadius) {
    if (out == nullptr) return false;
    PlyRawData d;
    if (!ReadPlyRawData(path, &d)) return false;

    const float det = xform.Determinant3x3();
    const Mat4f invXform = (std::fabs(det) < 1e-12f) ? Mat4f::Identity() : xform.Inverse();
    std::vector<Point3f> xPos(d.numVerts);
    std::vector<Normal3f> xNorm(d.numVerts, Normal3f(0.0f, 1.0f, 0.0f));
    std::vector<uint8_t> normValid(d.numVerts, 0u);
    for (uint32_t i = 0u; i < d.numVerts; ++i) {
        const size_t base = static_cast<size_t>(i) * 3u;
        xPos[i] = xform.TransformPoint(Point3f(d.pos[base], d.pos[base + 1u], d.pos[base + 2u]));
        if (d.hasNormals) {
            const Vec3f rawN(d.norm[base], d.norm[base + 1u], d.norm[base + 2u]);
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

    if (!d.hasFaceIndices || d.faceVertCounts.empty() || d.faceRawIndices.empty()) {
        EmitPlyPointCloud(d, xPos, xNorm, normValid, matId, reverseNormals, pointRadius, out);
        return true;
    }

    const std::vector<PlyTriEmit> tris =
        TriangulatePlyFaces(d, matId, (det < 0.0f) ^ flipWinding, out);
    if (tris.empty()) {
        std::fprintf(stderr, "[PLY] No valid triangles in %s\n", path.c_str());
        return false;
    }
    EmitPlyTriangles(d, xPos, xNorm, normValid, tris, emission, reverseNormals, smoothNormals, out);
    return !out->mesh.geom.empty();
}

} // namespace pbrt
