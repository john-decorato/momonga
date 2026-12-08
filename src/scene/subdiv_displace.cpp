#include "scene/subdiv_displace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace pbrt {

namespace {

struct QuantVertKey {
    int64_t x = 0;
    int64_t y = 0;
    int64_t z = 0;
    uint32_t matId = 0;

    bool operator==(const QuantVertKey& rhs) const {
        return x == rhs.x && y == rhs.y && z == rhs.z && matId == rhs.matId;
    }
};

struct QuantVertHash {
    size_t operator()(const QuantVertKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.x) * 73856093ull ^
                     static_cast<uint64_t>(k.y) * 19349663ull ^
                     static_cast<uint64_t>(k.z) * 83492791ull ^
                     (static_cast<uint64_t>(k.matId) * 0x9E3779B97F4A7C15ull);
        return static_cast<size_t>(h);
    }
};

struct EdgeKey {
    uint32_t a = 0;
    uint32_t b = 0;
    bool operator==(const EdgeKey& rhs) const { return a == rhs.a && b == rhs.b; }
};

struct EdgeKeyHash {
    size_t operator()(const EdgeKey& e) const {
        return static_cast<size_t>((static_cast<uint64_t>(e.a) << 32u) | e.b);
    }
};

struct WeldVertex {
    Point3f pos{0.0f, 0.0f, 0.0f};
    Normal3f normal{0.0f, 1.0f, 0.0f};
    Vec2f uv{0.0f, 0.0f};
};

struct IndexedTri {
    uint32_t v[3]{};
    uint32_t matId = 0;
    int32_t lightId = -1;
};

void RecomputeSmoothNormals(const std::vector<IndexedTri>& tris, std::vector<WeldVertex>& verts,
                            std::vector<Normal3f>* outFaceNormals) {
    std::vector<Vec3f> nAccum(verts.size(), Vec3f(0.0f));
    if (outFaceNormals != nullptr) outFaceNormals->resize(tris.size());
    for (size_t ti = 0; ti < tris.size(); ++ti) {
        const Point3f& p0 = verts[tris[ti].v[0]].pos;
        const Point3f& p1 = verts[tris[ti].v[1]].pos;
        const Point3f& p2 = verts[tris[ti].v[2]].pos;
        Vec3f gn = Cross(p1 - p0, p2 - p0);
        float len = Length(gn);
        Normal3f fn = (len > 1e-10f) ? (gn / len) : Normal3f(0.0f, 1.0f, 0.0f);
        if (outFaceNormals != nullptr) (*outFaceNormals)[ti] = fn;
        nAccum[tris[ti].v[0]] += gn;
        nAccum[tris[ti].v[1]] += gn;
        nAccum[tris[ti].v[2]] += gn;
    }
    for (size_t vi = 0; vi < verts.size(); ++vi) {
        float l2 = LengthSquared(nAccum[vi]);
        if (l2 > 1e-12f) verts[vi].normal = nAccum[vi] / std::sqrt(l2);
    }
}

float SampleHostHeightBilinear(const HostTexture& tex, const Vec2f& uv) {
    if (tex.width == 0u || tex.height == 0u || tex.rgba8.empty()) return 0.5f;
    float u = uv.x - std::floor(uv.x);
    float v = uv.y - std::floor(uv.y);
    float fx = u * static_cast<float>(tex.width) - 0.5f;
    float fy = v * static_cast<float>(tex.height) - 0.5f;
    int x0 = static_cast<int>(std::floor(fx));
    int y0 = static_cast<int>(std::floor(fy));
    float tx = fx - static_cast<float>(x0);
    float ty = fy - static_cast<float>(y0);
    auto wrapX = [&](int x) {
        int m = x % static_cast<int>(tex.width);
        return (m < 0) ? (m + static_cast<int>(tex.width)) : m;
    };
    auto wrapY = [&](int y) {
        int m = y % static_cast<int>(tex.height);
        return (m < 0) ? (m + static_cast<int>(tex.height)) : m;
    };
    auto fetch = [&](int x, int y) {
        size_t idx =
            (static_cast<size_t>(wrapY(y)) * tex.width + static_cast<size_t>(wrapX(x))) * 4u;
        return static_cast<float>(tex.rgba8[idx]) / 255.0f;
    };
    float c00 = fetch(x0, y0);
    float c10 = fetch(x0 + 1, y0);
    float c01 = fetch(x0, y0 + 1);
    float c11 = fetch(x0 + 1, y0 + 1);
    return (c00 * (1.0f - tx) + c10 * tx) * (1.0f - ty) + (c01 * (1.0f - tx) + c11 * tx) * ty;
}

} // namespace

HostTriangleMesh SubdivideLoopMesh(const HostTriangleMesh& in, uint32_t levels) {
    if (levels == 0u || in.geom.empty()) return in;

    std::vector<WeldVertex> verts;
    std::vector<IndexedTri> tris;
    tris.reserve(in.geom.size());
    std::unordered_map<QuantVertKey, uint32_t, QuantVertHash> vMap;

    auto addVertex = [&](const Point3f& p, const Normal3f& n, const Vec2f& uv, uint32_t matId) {
        QuantVertKey k{static_cast<int64_t>(std::llround(p.x * 100000.0f)),
                       static_cast<int64_t>(std::llround(p.y * 100000.0f)),
                       static_cast<int64_t>(std::llround(p.z * 100000.0f)), matId};
        auto it = vMap.find(k);
        if (it != vMap.end()) return it->second;
        uint32_t idx = static_cast<uint32_t>(verts.size());
        verts.push_back(WeldVertex{p, n, uv});
        vMap.emplace(k, idx);
        return idx;
    };

    for (size_t i = 0; i < in.geom.size(); ++i) {
        const TriGeom& tg = in.geom[i];
        const TriShading& ts = in.shading[i];
        IndexedTri t;
        t.matId = ts.matId;
        t.lightId = ts.lightId;
        t.v[0] = addVertex(tg.v0, ts.n0, ts.uv0, ts.matId);
        t.v[1] = addVertex(tg.v1, ts.n1, ts.uv1, ts.matId);
        t.v[2] = addVertex(tg.v2, ts.n2, ts.uv2, ts.matId);
        tris.push_back(t);
    }

    for (uint32_t lvl = 0u; lvl < levels; ++lvl) {
        struct EdgeInfo {
            uint32_t vOpp[2] = {0u, 0u};
            uint32_t count = 0u;
            uint32_t midVert = 0xFFFFFFFFu;
        };
        std::unordered_map<EdgeKey, EdgeInfo, EdgeKeyHash> edges;
        std::vector<std::vector<uint32_t>> adjVerts(verts.size());

        auto addEdge = [&](uint32_t a, uint32_t b, uint32_t opp) {
            EdgeKey ek{std::min(a, b), std::max(a, b)};
            EdgeInfo& ei = edges[ek];
            if (ei.count < 2u) {
                ei.vOpp[ei.count] = opp;
            }
            ++ei.count;
            adjVerts[a].push_back(b);
            adjVerts[b].push_back(a);
        };

        for (const IndexedTri& t : tris) {
            addEdge(t.v[0], t.v[1], t.v[2]);
            addEdge(t.v[1], t.v[2], t.v[0]);
            addEdge(t.v[2], t.v[0], t.v[1]);
        }

        // 1. Even vertices (Loop smoothing weights)
        std::vector<WeldVertex> newVerts(verts.size());
        for (size_t vi = 0; vi < verts.size(); ++vi) {
            std::vector<uint32_t>& nbrs = adjVerts[vi];
            std::sort(nbrs.begin(), nbrs.end());
            nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
            size_t k = nbrs.size();
            if (k < 2u) {
                newVerts[vi] = verts[vi];
                continue;
            }
            // Check boundary neighbors (edge count == 1)
            std::vector<uint32_t> bndNbrs;
            for (uint32_t nb : nbrs) {
                EdgeKey ek{std::min(static_cast<uint32_t>(vi), nb),
                           std::max(static_cast<uint32_t>(vi), nb)};
                auto it = edges.find(ek);
                if (it != edges.end() && it->second.count == 1u) {
                    bndNbrs.push_back(nb);
                }
            }
            if (bndNbrs.size() >= 2u) {
                newVerts[vi].pos = 0.75f * verts[vi].pos +
                                   0.125f * (verts[bndNbrs[0]].pos + verts[bndNbrs[1]].pos);
                newVerts[vi].uv = verts[vi].uv;
                newVerts[vi].normal = verts[vi].normal;
            } else {
                float beta = (k == 3u) ? (3.0f / 16.0f) : (3.0f / (8.0f * static_cast<float>(k)));
                Vec3f sumP(0.0f);
                for (uint32_t nb : nbrs)
                    sumP += verts[nb].pos;
                newVerts[vi].pos =
                    (1.0f - static_cast<float>(k) * beta) * verts[vi].pos + beta * sumP;
                newVerts[vi].uv = verts[vi].uv;
                newVerts[vi].normal = verts[vi].normal;
            }
        }

        // 2. Odd edge midpoint vertices
        auto getMidVert = [&](uint32_t a, uint32_t b) {
            EdgeKey ek{std::min(a, b), std::max(a, b)};
            EdgeInfo& ei = edges[ek];
            if (ei.midVert != 0xFFFFFFFFu) return ei.midVert;
            WeldVertex mv{};
            if (ei.count == 2u) {
                mv.pos = 0.375f * (verts[a].pos + verts[b].pos) +
                         0.125f * (verts[ei.vOpp[0]].pos + verts[ei.vOpp[1]].pos);
            } else {
                mv.pos = 0.5f * (verts[a].pos + verts[b].pos);
            }
            mv.uv = 0.5f * (verts[a].uv + verts[b].uv);
            mv.normal = Normalize(verts[a].normal + verts[b].normal);
            ei.midVert = static_cast<uint32_t>(newVerts.size());
            newVerts.push_back(mv);
            return ei.midVert;
        };

        // 3. Split each triangle into 4
        std::vector<IndexedTri> newTris;
        newTris.reserve(tris.size() * 4u);
        for (const IndexedTri& t : tris) {
            uint32_t m01 = getMidVert(t.v[0], t.v[1]);
            uint32_t m12 = getMidVert(t.v[1], t.v[2]);
            uint32_t m20 = getMidVert(t.v[2], t.v[0]);
            newTris.push_back({{t.v[0], m01, m20}, t.matId, t.lightId});
            newTris.push_back({{m01, t.v[1], m12}, t.matId, t.lightId});
            newTris.push_back({{m20, m12, t.v[2]}, t.matId, t.lightId});
            newTris.push_back({{m01, m12, m20}, t.matId, t.lightId});
        }

        verts = std::move(newVerts);
        tris = std::move(newTris);
    }

    std::vector<Normal3f> faceNormals;
    RecomputeSmoothNormals(tris, verts, &faceNormals);

    HostTriangleMesh out;
    out.geom.resize(tris.size());
    out.shading.resize(tris.size());
    for (size_t i = 0; i < tris.size(); ++i) {
        const IndexedTri& t = tris[i];
        out.geom[i].v0 = verts[t.v[0]].pos;
        out.geom[i].v1 = verts[t.v[1]].pos;
        out.geom[i].v2 = verts[t.v[2]].pos;
        out.geom[i].origTriIdx = static_cast<uint32_t>(i);
        out.shading[i].n0 = verts[t.v[0]].normal;
        out.shading[i].n1 = verts[t.v[1]].normal;
        out.shading[i].n2 = verts[t.v[2]].normal;
        out.shading[i].geomNormal = faceNormals[i];
        out.shading[i].uv0 = verts[t.v[0]].uv;
        out.shading[i].uv1 = verts[t.v[1]].uv;
        out.shading[i].uv2 = verts[t.v[2]].uv;
        out.shading[i].matId = t.matId;
        out.shading[i].lightId = t.lightId;
    }
    return out;
}

void DisplaceMeshHeight(HostTriangleMesh* mesh, const HostTexture& heightMap, float scale,
                        float midlevel) {
    if (mesh == nullptr || mesh->geom.empty() || heightMap.rgba8.empty()) return;

    std::vector<WeldVertex> verts;
    std::vector<IndexedTri> tris(mesh->geom.size());
    std::unordered_map<QuantVertKey, uint32_t, QuantVertHash> vMap;

    auto addVertex = [&](const Point3f& p, const Normal3f& n, const Vec2f& uv, uint32_t matId) {
        QuantVertKey k{static_cast<int64_t>(std::llround(p.x * 100000.0f)),
                       static_cast<int64_t>(std::llround(p.y * 100000.0f)),
                       static_cast<int64_t>(std::llround(p.z * 100000.0f)), matId};
        auto it = vMap.find(k);
        if (it != vMap.end()) return it->second;
        uint32_t idx = static_cast<uint32_t>(verts.size());
        verts.push_back(WeldVertex{p, n, uv});
        vMap.emplace(k, idx);
        return idx;
    };

    for (size_t i = 0; i < mesh->geom.size(); ++i) {
        const TriGeom& tg = mesh->geom[i];
        const TriShading& ts = mesh->shading[i];
        tris[i].matId = ts.matId;
        tris[i].lightId = ts.lightId;
        tris[i].v[0] = addVertex(tg.v0, ts.n0, ts.uv0, ts.matId);
        tris[i].v[1] = addVertex(tg.v1, ts.n1, ts.uv1, ts.matId);
        tris[i].v[2] = addVertex(tg.v2, ts.n2, ts.uv2, ts.matId);
    }

    for (WeldVertex& v : verts) {
        float h = SampleHostHeightBilinear(heightMap, v.uv);
        v.pos += v.normal * ((h - midlevel) * scale);
    }

    std::vector<Normal3f> faceNormals;
    RecomputeSmoothNormals(tris, verts, &faceNormals);

    for (size_t i = 0; i < tris.size(); ++i) {
        const IndexedTri& t = tris[i];
        mesh->geom[i].v0 = verts[t.v[0]].pos;
        mesh->geom[i].v1 = verts[t.v[1]].pos;
        mesh->geom[i].v2 = verts[t.v[2]].pos;
        mesh->shading[i].n0 = verts[t.v[0]].normal;
        mesh->shading[i].n1 = verts[t.v[1]].normal;
        mesh->shading[i].n2 = verts[t.v[2]].normal;
        mesh->shading[i].geomNormal = faceNormals[i];
    }
}

} // namespace pbrt
