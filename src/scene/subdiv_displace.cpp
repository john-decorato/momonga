#include "scene/subdiv_displace.hpp"

#include "scene/procedural_graph.hpp"
#include "scene/scene.hpp"
#include "scene/scene_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace pbrt {

namespace {

struct PosVertKey {
    int64_t x = 0;
    int64_t y = 0;
    int64_t z = 0;

    bool operator==(const PosVertKey& rhs) const { return x == rhs.x && y == rhs.y && z == rhs.z; }
};

struct PosVertHash {
    size_t operator()(const PosVertKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.x) * 73856093ull ^
                     static_cast<uint64_t>(k.y) * 19349663ull ^
                     static_cast<uint64_t>(k.z) * 83492791ull;
        return static_cast<size_t>(h);
    }
};

PosVertKey MakePosKey(const Point3f& p) {
    return PosVertKey{static_cast<int64_t>(std::llround(static_cast<double>(p.x) * 100000.0)),
                      static_cast<int64_t>(std::llround(static_cast<double>(p.y) * 100000.0)),
                      static_cast<int64_t>(std::llround(static_cast<double>(p.z) * 100000.0))};
}

struct EdgeKey {
    uint32_t a = 0u;
    uint32_t b = 0u;

    bool operator==(const EdgeKey& rhs) const { return a == rhs.a && b == rhs.b; }
};

struct EdgeKeyHash {
    size_t operator()(const EdgeKey& e) const {
        return static_cast<size_t>((static_cast<uint64_t>(e.a) << 32u) | e.b);
    }
};

EdgeKey MakeEdgeKey(uint32_t u, uint32_t v) {
    return (u < v) ? EdgeKey{u, v} : EdgeKey{v, u};
}

Vec3f SafeNormalize(const Vec3f& v, const Vec3f& fallback = Vec3f(0.0f, 1.0f, 0.0f)) {
    float l2 = LengthSquared(v);
    if (l2 > 1e-16f && std::isfinite(l2)) {
        return v / std::sqrt(l2);
    }
    return fallback;
}

Normal3f SafeNormalize(const Normal3f& n, const Normal3f& fallback = Normal3f(0.0f, 1.0f, 0.0f)) {
    float l2 = LengthSquared(n);
    if (l2 > 1e-16f && std::isfinite(l2)) {
        return n / std::sqrt(l2);
    }
    return fallback;
}

Vec4f InterpTangent(const Vec4f& a, const Vec4f& b) {
    Vec3f t(a.x + b.x, a.y + b.y, a.z + b.z);
    Vec3f nt = SafeNormalize(t, Vec3f(1.0f, 0.0f, 0.0f));
    float sign = (a.w < 0.0f) ? -1.0f : 1.0f;
    return {nt.x, nt.y, nt.z, sign};
}

Vec4f AverageTangents(const std::vector<Vec4f>& stream, size_t off, uint32_t count) {
    Vec3f sum(0.0f);
    for (uint32_t k = 0u; k < count; ++k) {
        const Vec4f& t = stream[off + k];
        sum += Vec3f(t.x, t.y, t.z);
    }
    Vec3f nt = SafeNormalize(sum, Vec3f(1.0f, 0.0f, 0.0f));
    float sign = (count > 0u && stream[off].w < 0.0f) ? -1.0f : 1.0f;
    return {nt.x, nt.y, nt.z, sign};
}

uint32_t InterpVcol2(uint32_t a, uint32_t b) {
    uint32_t r = (((a >> 0u) & 0xFFu) + ((b >> 0u) & 0xFFu) + 1u) >> 1u;
    uint32_t g = (((a >> 8u) & 0xFFu) + ((b >> 8u) & 0xFFu) + 1u) >> 1u;
    uint32_t bl = (((a >> 16u) & 0xFFu) + ((b >> 16u) & 0xFFu) + 1u) >> 1u;
    uint32_t al = (((a >> 24u) & 0xFFu) + ((b >> 24u) & 0xFFu) + 1u) >> 1u;
    return (r << 0u) | (g << 8u) | (bl << 16u) | (al << 24u);
}

uint32_t AverageVcolN(const std::vector<uint32_t>& stream, size_t off, uint32_t count) {
    if (count == 0u) return 0xFFFFFFFFu;
    uint32_t sr = 0u;
    uint32_t sg = 0u;
    uint32_t sb = 0u;
    uint32_t sa = 0u;
    for (uint32_t k = 0u; k < count; ++k) {
        uint32_t c = stream[off + k];
        sr += (c >> 0u) & 0xFFu;
        sg += (c >> 8u) & 0xFFu;
        sb += (c >> 16u) & 0xFFu;
        sa += (c >> 24u) & 0xFFu;
    }
    uint32_t half = count >> 1u;
    uint32_t r = std::min(255u, (sr + half) / count);
    uint32_t g = std::min(255u, (sg + half) / count);
    uint32_t b = std::min(255u, (sb + half) / count);
    uint32_t a = std::min(255u, (sa + half) / count);
    return (r << 0u) | (g << 8u) | (b << 16u) | (a << 24u);
}

struct CornerAttr {
    Vec2f uv{0.0f, 0.0f};
    Vec2f uv1{0.0f, 0.0f};
    Normal3f normal{0.0f, 1.0f, 0.0f};
    Vec4f tangent{1.0f, 0.0f, 0.0f, 1.0f};
    uint32_t vcol = 0xFFFFFFFFu;
};

struct StreamFlags {
    bool hasUv = false;
    bool hasUv1 = false;
    bool hasNormal = false;
    bool hasTangent = false;
    bool hasVcol = false;
    bool hasMat = false;
    bool hasFlags = false;
    bool hasObjId = false;
    bool hasLightId = false;
};

StreamFlags DetectStreamFlags(const HostPolyMesh& m) {
    const size_t nCorners = m.faceVertexIndices.size();
    const size_t nFaces = m.faceVertexCounts.size();
    StreamFlags sf{};
    sf.hasUv = (nCorners > 0u && m.fvUvs.size() == nCorners);
    sf.hasUv1 = (nCorners > 0u && m.fvUv1s.size() == nCorners);
    sf.hasNormal = (nCorners > 0u && m.fvNormals.size() == nCorners);
    sf.hasTangent = (nCorners > 0u && m.fvTangents.size() == nCorners);
    sf.hasVcol = (nCorners > 0u && m.fvVcolPacked.size() == nCorners);
    sf.hasMat = (nFaces > 0u && m.faceMatIds.size() == nFaces);
    sf.hasFlags = (nFaces > 0u && m.faceFlags.size() == nFaces);
    sf.hasObjId = (nFaces > 0u && m.faceObjectIds.size() == nFaces);
    sf.hasLightId = (nFaces > 0u && m.faceLightIds.size() == nFaces);
    return sf;
}

CornerAttr ReadCornerAttr(const HostPolyMesh& m, const StreamFlags& sf, size_t cornerIdx) {
    CornerAttr ca{};
    if (sf.hasUv) ca.uv = m.fvUvs[cornerIdx];
    if (sf.hasUv1) ca.uv1 = m.fvUv1s[cornerIdx];
    if (sf.hasNormal) ca.normal = m.fvNormals[cornerIdx];
    if (sf.hasTangent) ca.tangent = m.fvTangents[cornerIdx];
    if (sf.hasVcol) ca.vcol = m.fvVcolPacked[cornerIdx];
    return ca;
}

CornerAttr LerpCornerAttr(const CornerAttr& a, const CornerAttr& b) {
    CornerAttr out{};
    out.uv = 0.5f * (a.uv + b.uv);
    out.uv1 = 0.5f * (a.uv1 + b.uv1);
    out.normal = SafeNormalize(a.normal + b.normal, a.normal);
    out.tangent = InterpTangent(a.tangent, b.tangent);
    out.vcol = InterpVcol2(a.vcol, b.vcol);
    return out;
}

void PushCornerAttr(HostPolyMesh* dst, const StreamFlags& sf, const CornerAttr& ca) {
    if (sf.hasUv) dst->fvUvs.push_back(ca.uv);
    if (sf.hasUv1) dst->fvUv1s.push_back(ca.uv1);
    if (sf.hasNormal) dst->fvNormals.push_back(ca.normal);
    if (sf.hasTangent) dst->fvTangents.push_back(ca.tangent);
    if (sf.hasVcol) dst->fvVcolPacked.push_back(ca.vcol);
}

void PushFaceMeta(HostPolyMesh* dst, const HostPolyMesh& src, const StreamFlags& sf,
                  size_t srcFaceIdx) {
    if (sf.hasMat) dst->faceMatIds.push_back(src.faceMatIds[srcFaceIdx]);
    if (sf.hasFlags) dst->faceFlags.push_back(src.faceFlags[srcFaceIdx]);
    if (sf.hasObjId) dst->faceObjectIds.push_back(src.faceObjectIds[srcFaceIdx]);
    if (sf.hasLightId) dst->faceLightIds.push_back(src.faceLightIds[srcFaceIdx]);
}

HostPolyMesh ConvertPolyMeshToTriangles(const HostPolyMesh& in) {
    bool alreadyTris = true;
    for (uint32_t c : in.faceVertexCounts) {
        if (c != 3u) {
            alreadyTris = false;
            break;
        }
    }
    if (alreadyTris) return in;

    const StreamFlags sf = DetectStreamFlags(in);
    HostPolyMesh out;
    out.positions = in.positions;
    out.creases = in.creases;
    out.corners = in.corners;

    size_t cursor = 0u;
    for (size_t f = 0u; f < in.faceVertexCounts.size(); ++f) {
        uint32_t fc = in.faceVertexCounts[f];
        if (fc < 3u || cursor + fc > in.faceVertexIndices.size()) {
            cursor += fc;
            continue;
        }
        uint32_t v0 = in.faceVertexIndices[cursor];
        CornerAttr c0 = ReadCornerAttr(in, sf, cursor);
        for (uint32_t t = 1u; t + 1u < fc; ++t) {
            uint32_t v1 = in.faceVertexIndices[cursor + t];
            uint32_t v2 = in.faceVertexIndices[cursor + t + 1u];
            out.faceVertexCounts.push_back(3u);
            out.faceVertexIndices.push_back(v0);
            out.faceVertexIndices.push_back(v1);
            out.faceVertexIndices.push_back(v2);
            PushCornerAttr(&out, sf, c0);
            PushCornerAttr(&out, sf, ReadCornerAttr(in, sf, cursor + t));
            PushCornerAttr(&out, sf, ReadCornerAttr(in, sf, cursor + t + 1u));
            PushFaceMeta(&out, in, sf, f);
        }
        cursor += fc;
    }
    return out;
}

float ComputeEdgeScreenPixels(const Point3f& p0, const Point3f& p1,
                              const AdaptiveSubdivParams& params) {
    Point3f mid = 0.5f * (p0 + p1);
    float edgeLen = Length(p1 - p0);
    if (edgeLen <= 1e-8f) return 0.0f;
    float dist = std::max(1e-4f, Length(mid - params.cameraPos));
    float fovRad = Radians(std::clamp(params.fovYDeg, 1.0f, 175.0f));
    float denom = 2.0f * dist * std::tan(0.5f * fovRad);
    if (denom <= 1e-8f) return 0.0f;
    return edgeLen * static_cast<float>(std::max(1u, params.viewportHeight)) / denom;
}

size_t BuildFaceOffsets(const HostPolyMesh& m, std::vector<size_t>& faceOff) {
    const size_t nF = m.faceVertexCounts.size();
    faceOff.assign(nF, 0u);
    size_t totalCorners = 0u;
    for (size_t f = 0u; f < nF; ++f) {
        faceOff[f] = totalCorners;
        totalCorners += m.faceVertexCounts[f];
    }
    return totalCorners;
}

std::vector<float> BuildCornerSharpness(const HostPolyMesh& m, size_t nV) {
    std::vector<float> cornerSharpness(nV, 0.0f);
    for (const SubdivCornerVertex& cv : m.corners) {
        if (cv.vertexIdx < nV && cv.sharpness > 0.0f) {
            cornerSharpness[cv.vertexIdx] = std::max(cornerSharpness[cv.vertexIdx], cv.sharpness);
        }
    }
    return cornerSharpness;
}

Point3f BlendEdgePosition(const Point3f& pa, const Point3f& pb, const Point3f& eSmooth,
                          bool hasSmooth, float sharpness) {
    const Point3f eSharp = 0.5f * (pa + pb);
    if (!hasSmooth || sharpness >= 1.0f) return eSharp;
    if (sharpness <= 0.0f) return eSmooth;
    return Lerp(sharpness, eSmooth, eSharp);
}

Point3f ApplyVertexBoundaryCreaseCornerRules(const std::vector<Point3f>& positions, uint32_t vi,
                                             const Point3f& vSmooth, const Point3f& vBndNone,
                                             size_t nEdges, const std::vector<uint32_t>& bndNbrs,
                                             const std::vector<uint32_t>& sharpNbrs, float sharpSum,
                                             float cSharp, SubdivBoundaryRule boundaryRule) {
    const Point3f pv = positions[vi];
    Point3f vOut = pv;
    if (!bndNbrs.empty()) {
        if (boundaryRule == SubdivBoundaryRule::kNone) {
            vOut = vBndNone;
        } else {
            bool sharpBndCorner = false;
            if (boundaryRule == SubdivBoundaryRule::kEdgeAndCorner && bndNbrs.size() == 2u) {
                Vec3f d0 = SafeNormalize(positions[bndNbrs[0]] - pv, Vec3f(1.0f, 0.0f, 0.0f));
                Vec3f d1 = SafeNormalize(positions[bndNbrs[1]] - pv, Vec3f(-1.0f, 0.0f, 0.0f));
                sharpBndCorner = (Dot(d0, d1) > -0.5f);
            }
            const bool isCornerTopo =
                (boundaryRule == SubdivBoundaryRule::kEdgeAndCorner) &&
                (nEdges <= 2u || bndNbrs.size() != 2u || !sharpNbrs.empty() || sharpBndCorner);
            if (!isCornerTopo && bndNbrs.size() == 2u) {
                vOut = 0.75f * pv + 0.125f * (positions[bndNbrs[0]] + positions[bndNbrs[1]]);
            } else {
                vOut = pv;
            }
        }
    } else {
        if (sharpNbrs.size() <= 1u) {
            vOut = vSmooth;
        } else if (sharpNbrs.size() == 2u) {
            Point3f vCrease =
                0.75f * pv + 0.125f * (positions[sharpNbrs[0]] + positions[sharpNbrs[1]]);
            float avgS = 0.5f * sharpSum;
            vOut = (avgS >= 1.0f) ? vCrease : Lerp(avgS, vSmooth, vCrease);
        } else {
            float avgS = sharpSum / static_cast<float>(sharpNbrs.size());
            vOut = (avgS >= 1.0f) ? pv : Lerp(avgS, vSmooth, pv);
        }
    }

    if (cSharp >= 1.0f) {
        vOut = pv;
    } else if (cSharp > 0.0f) {
        vOut = Lerp(cSharp, vOut, pv);
    }
    return vOut;
}

CornerAttr ComputeFaceCenterAttr(const HostPolyMesh& m, const StreamFlags& sf, size_t off,
                                 uint32_t fc) {
    CornerAttr fAttr{};
    if (fc == 0u) return fAttr;
    const float invFc = 1.0f / static_cast<float>(fc);
    if (sf.hasUv) {
        Vec2f s(0.0f);
        for (uint32_t k = 0u; k < fc; ++k)
            s = s + m.fvUvs[off + k];
        fAttr.uv = s * invFc;
    }
    if (sf.hasUv1) {
        Vec2f s(0.0f);
        for (uint32_t k = 0u; k < fc; ++k)
            s = s + m.fvUv1s[off + k];
        fAttr.uv1 = s * invFc;
    }
    if (sf.hasNormal) {
        Normal3f s(0.0f);
        for (uint32_t k = 0u; k < fc; ++k)
            s += m.fvNormals[off + k];
        fAttr.normal = SafeNormalize(s, m.fvNormals[off]);
    }
    if (sf.hasTangent) {
        fAttr.tangent = AverageTangents(m.fvTangents, off, fc);
    }
    if (sf.hasVcol) {
        fAttr.vcol = AverageVcolN(m.fvVcolPacked, off, fc);
    }
    return fAttr;
}

template <typename EdgeMapT>
void ComputeSmoothedContinuousUvs(const HostPolyMesh& cur, const std::vector<size_t>& faceOff,
                                  const std::vector<std::vector<uint32_t>>& vertNbrs,
                                  const EdgeMapT& edgeMap, const std::vector<uint8_t>* eligibleVert,
                                  std::vector<Vec2f>& smoothedContinuousUv,
                                  std::vector<uint8_t>& isContinuousInteriorUv) {
    const size_t nV = cur.positions.size();
    const size_t nF = cur.faceVertexCounts.size();
    isContinuousInteriorUv.assign(nV, 1u);
    if (eligibleVert != nullptr && eligibleVert->size() == nV) {
        for (size_t vi = 0u; vi < nV; ++vi) {
            if ((*eligibleVert)[vi] == 0u) isContinuousInteriorUv[vi] = 0u;
        }
    }
    std::vector<Vec2f> firstUv(nV, Vec2f(0.0f));
    std::vector<uint8_t> seenUv(nV, 0u);
    for (size_t f = 0u; f < nF; ++f) {
        uint32_t fc = cur.faceVertexCounts[f];
        if (fc < 3u || faceOff[f] + fc > cur.faceVertexIndices.size()) continue;
        for (uint32_t k = 0u; k < fc; ++k) {
            uint32_t vi = cur.faceVertexIndices[faceOff[f] + k];
            Vec2f uv = cur.fvUvs[faceOff[f] + k];
            if (seenUv[vi] == 0u) {
                firstUv[vi] = uv;
                seenUv[vi] = 1u;
            } else if (std::fabs(uv.x - firstUv[vi].x) > 1e-5f ||
                       std::fabs(uv.y - firstUv[vi].y) > 1e-5f) {
                isContinuousInteriorUv[vi] = 0u;
            }
        }
    }
    for (const auto& kv : edgeMap) {
        if (kv.second.faces.size() != 2u) {
            isContinuousInteriorUv[kv.first.a] = 0u;
            isContinuousInteriorUv[kv.first.b] = 0u;
        }
    }
    smoothedContinuousUv = firstUv;
    for (size_t vi = 0u; vi < nV; ++vi) {
        if (isContinuousInteriorUv[vi] == 0u || vertNbrs[vi].size() < 3u) continue;
        Vec2f sumNb(0.0f);
        bool allCont = true;
        for (uint32_t nb : vertNbrs[vi]) {
            if (seenUv[nb] == 0u) {
                allCont = false;
                break;
            }
            sumNb = sumNb + firstUv[nb];
        }
        if (allCont) {
            float fn = static_cast<float>(vertNbrs[vi].size());
            smoothedContinuousUv[vi] = 0.75f * firstUv[vi] + (0.25f / fn) * sumNb;
        }
    }
}

Vec4f OrthonormalizeTangent(const Vec4f& rawT, const Normal3f& n) {
    Vec3f t(rawT.x, rawT.y, rawT.z);
    t = t - Dot(t, n) * Vec3f(n);
    Vec3f nt = SafeNormalize(t, Frame::FromZ(n).x);
    float w = (rawT.w < 0.0f) ? -1.0f : 1.0f;
    return {nt.x, nt.y, nt.z, w};
}

} // namespace

Vec4f SampleHostTextureBilinear(const HostTexture& tex, const Vec2f& uv) {
    return tex.SampleBilinear(uv, {0.5f, 0.5f, 0.5f, 1.0f});
}

HostPolyMesh BuildPolyMeshFromTriangles(const HostTriangleMesh& in) {
    HostPolyMesh out;
    const size_t nTris = std::min(in.geom.size(), in.shading.size());
    if (nTris == 0u) return out;

    const bool hasExtra = (in.vertexExtra.size() == nTris);
    bool anyTangents = false;
    bool anyUv1 = false;
    bool anyVcol = false;
    if (hasExtra) {
        for (const TriVertexExtra& ve : in.vertexExtra) {
            if ((ve.extraFlags & kTriExtraTangents) != 0u) anyTangents = true;
            if ((ve.extraFlags & kTriExtraUv1) != 0u) anyUv1 = true;
            if ((ve.extraFlags & kTriExtraVcol) != 0u) anyVcol = true;
        }
    }

    std::unordered_map<PosVertKey, uint32_t, PosVertHash> posMap;
    posMap.reserve(nTris);

    auto addPos = [&](const Point3f& p) -> uint32_t {
        PosVertKey k = MakePosKey(p);
        auto it = posMap.find(k);
        if (it != posMap.end()) return it->second;
        uint32_t idx = static_cast<uint32_t>(out.positions.size());
        out.positions.push_back(p);
        posMap.emplace(k, idx);
        return idx;
    };

    out.faceVertexCounts.reserve(nTris);
    out.faceVertexIndices.reserve(nTris * 3u);
    out.fvUvs.reserve(nTris * 3u);
    out.fvNormals.reserve(nTris * 3u);
    if (anyTangents) out.fvTangents.reserve(nTris * 3u);
    if (anyUv1) out.fvUv1s.reserve(nTris * 3u);
    if (anyVcol) out.fvVcolPacked.reserve(nTris * 3u);
    out.faceMatIds.reserve(nTris);
    out.faceFlags.reserve(nTris);
    out.faceObjectIds.reserve(nTris);
    out.faceLightIds.reserve(nTris);

    for (size_t i = 0u; i < nTris; ++i) {
        const TriGeom& tg = in.geom[i];
        const TriShading& ts = in.shading[i];
        out.faceVertexCounts.push_back(3u);
        out.faceVertexIndices.push_back(addPos(tg.v0));
        out.faceVertexIndices.push_back(addPos(tg.v1));
        out.faceVertexIndices.push_back(addPos(tg.v2));

        out.fvUvs.push_back(ts.uv0);
        out.fvUvs.push_back(ts.uv1);
        out.fvUvs.push_back(ts.uv2);
        out.fvNormals.push_back(ts.n0);
        out.fvNormals.push_back(ts.n1);
        out.fvNormals.push_back(ts.n2);

        if (anyTangents) {
            const TriVertexExtra& ve = in.vertexExtra[i];
            if ((ve.extraFlags & kTriExtraTangents) != 0u) {
                out.fvTangents.push_back(ve.tangent0);
                out.fvTangents.push_back(ve.tangent1);
                out.fvTangents.push_back(ve.tangent2);
            } else {
                out.fvTangents.emplace_back(1.0f, 0.0f, 0.0f, 1.0f);
                out.fvTangents.emplace_back(1.0f, 0.0f, 0.0f, 1.0f);
                out.fvTangents.emplace_back(1.0f, 0.0f, 0.0f, 1.0f);
            }
        }
        if (anyUv1) {
            const TriVertexExtra& ve = in.vertexExtra[i];
            if ((ve.extraFlags & kTriExtraUv1) != 0u) {
                out.fvUv1s.push_back(ve.uv1_0);
                out.fvUv1s.push_back(ve.uv1_1);
                out.fvUv1s.push_back(ve.uv1_2);
            } else {
                out.fvUv1s.emplace_back(0.0f, 0.0f);
                out.fvUv1s.emplace_back(0.0f, 0.0f);
                out.fvUv1s.emplace_back(0.0f, 0.0f);
            }
        }
        if (anyVcol) {
            const TriVertexExtra& ve = in.vertexExtra[i];
            if ((ve.extraFlags & kTriExtraVcol) != 0u) {
                out.fvVcolPacked.push_back(ve.vcol0);
                out.fvVcolPacked.push_back(ve.vcol1);
                out.fvVcolPacked.push_back(ve.vcol2);
            } else {
                out.fvVcolPacked.push_back(0xFFFFFFFFu);
                out.fvVcolPacked.push_back(0xFFFFFFFFu);
                out.fvVcolPacked.push_back(0xFFFFFFFFu);
            }
        }

        out.faceMatIds.push_back(ts.matId);
        out.faceFlags.push_back(tg.flags);
        out.faceObjectIds.push_back(ts.objectId);
        out.faceLightIds.push_back(ts.lightId);
    }
    return out;
}

HostPolyMesh SubdivideCatmullClarkPolyMesh(const HostPolyMesh& in, const SubdivOptions& opts) {
    if (opts.levels == 0u || in.positions.empty() || in.faceVertexCounts.empty()) {
        return in;
    }

    HostPolyMesh cur = in;
    for (uint32_t lvl = 0u; lvl < opts.levels; ++lvl) {
        const size_t nV = cur.positions.size();
        const size_t nF = cur.faceVertexCounts.size();
        const StreamFlags sf = DetectStreamFlags(cur);

        std::vector<size_t> faceOff;
        const size_t totalCorners = BuildFaceOffsets(cur, faceOff);

        struct CcEdge {
            std::vector<uint32_t> faces;
            float sharpness = 0.0f;
            uint32_t edgePtIdx = 0xFFFFFFFFu;
        };
        std::unordered_map<EdgeKey, CcEdge, EdgeKeyHash> edgeMap;
        edgeMap.reserve(totalCorners);

        std::vector<std::vector<uint32_t>> vertFaces(nV);
        std::vector<std::vector<uint32_t>> vertNbrs(nV);

        for (size_t f = 0u; f < nF; ++f) {
            uint32_t fc = cur.faceVertexCounts[f];
            if (fc < 3u || faceOff[f] + fc > cur.faceVertexIndices.size()) continue;
            for (uint32_t k = 0u; k < fc; ++k) {
                uint32_t va = cur.faceVertexIndices[faceOff[f] + k];
                uint32_t vb = cur.faceVertexIndices[faceOff[f] + ((k + 1u) % fc)];
                if (va >= nV || vb >= nV) continue;
                vertFaces[va].push_back(static_cast<uint32_t>(f));
                vertNbrs[va].push_back(vb);
                vertNbrs[vb].push_back(va);
                EdgeKey ek = MakeEdgeKey(va, vb);
                edgeMap[ek].faces.push_back(static_cast<uint32_t>(f));
            }
        }

        for (const SubdivCreaseEdge& ce : cur.creases) {
            if (ce.v0 >= nV || ce.v1 >= nV || ce.v0 == ce.v1 || ce.sharpness <= 0.0f) continue;
            auto it = edgeMap.find(MakeEdgeKey(ce.v0, ce.v1));
            if (it != edgeMap.end()) {
                it->second.sharpness = std::max(it->second.sharpness, ce.sharpness);
            }
        }

        const std::vector<float> cornerSharpness = BuildCornerSharpness(cur, nV);

        HostPolyMesh next;
        next.positions.resize(nV + nF);

        for (size_t f = 0u; f < nF; ++f) {
            uint32_t fc = cur.faceVertexCounts[f];
            if (fc == 0u || faceOff[f] + fc > cur.faceVertexIndices.size()) continue;
            Point3f sum(0.0f);
            for (uint32_t k = 0u; k < fc; ++k) {
                sum += cur.positions[cur.faceVertexIndices[faceOff[f] + k]];
            }
            next.positions[nV + f] = sum / static_cast<float>(fc);
        }

        next.positions.reserve(nV + nF + edgeMap.size());
        for (auto& kv : edgeMap) {
            const EdgeKey& ek = kv.first;
            CcEdge& ed = kv.second;
            const Point3f pa = cur.positions[ek.a];
            const Point3f pb = cur.positions[ek.b];
            const bool hasSmooth = (ed.faces.size() == 2u);
            const Point3f eSmooth = hasSmooth
                                        ? 0.25f * (pa + pb + next.positions[nV + ed.faces[0]] +
                                                   next.positions[nV + ed.faces[1]])
                                        : Point3f(0.0f);
            const Point3f ePos = BlendEdgePosition(pa, pb, eSmooth, hasSmooth, ed.sharpness);

            ed.edgePtIdx = static_cast<uint32_t>(next.positions.size());
            next.positions.push_back(ePos);

            if (ed.sharpness > 1.0f) {
                float childSharp = ed.sharpness - 1.0f;
                next.creases.push_back({ek.a, ed.edgePtIdx, childSharp});
                next.creases.push_back({ed.edgePtIdx, ek.b, childSharp});
            }
        }

        for (size_t vi = 0u; vi < nV; ++vi) {
            std::vector<uint32_t>& nbrs = vertNbrs[vi];
            std::sort(nbrs.begin(), nbrs.end());
            nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());

            const Point3f pv = cur.positions[vi];
            const size_t nEdges = nbrs.size();
            const size_t nIncFaces = vertFaces[vi].size();
            if (nEdges == 0u || nIncFaces == 0u) {
                next.positions[vi] = pv;
                continue;
            }

            std::vector<uint32_t> bndNbrs;
            std::vector<uint32_t> sharpNbrs;
            float sharpSum = 0.0f;
            for (uint32_t nb : nbrs) {
                const CcEdge& ed = edgeMap[MakeEdgeKey(static_cast<uint32_t>(vi), nb)];
                if (ed.faces.size() == 1u) {
                    bndNbrs.push_back(nb);
                } else if (ed.sharpness > 0.0f) {
                    sharpNbrs.push_back(nb);
                    sharpSum += ed.sharpness;
                }
            }

            const float cSharp = cornerSharpness[vi];
            if (cSharp > 1.0f) {
                next.corners.push_back({static_cast<uint32_t>(vi), cSharp - 1.0f});
            }

            Point3f vSmooth = pv;
            Point3f nbAvg(0.0f);
            for (uint32_t nb : nbrs) {
                nbAvg += cur.positions[nb];
            }
            nbAvg = nbAvg / static_cast<float>(nEdges);
            const Point3f vBndNone = 0.5f * pv + 0.5f * nbAvg;

            if (nIncFaces >= 2u && nEdges >= 2u) {
                Point3f fAvg(0.0f);
                for (uint32_t fi : vertFaces[vi]) {
                    fAvg += next.positions[nV + fi];
                }
                fAvg = fAvg / static_cast<float>(nIncFaces);

                const Point3f rAvg = 0.5f * (pv + nbAvg);
                float fn = static_cast<float>(nEdges);
                if (nEdges >= 3u) {
                    vSmooth = (fAvg + 2.0f * rAvg + (fn - 3.0f) * pv) / fn;
                } else {
                    vSmooth = 0.5f * (pv + rAvg);
                }
            }

            next.positions[vi] = ApplyVertexBoundaryCreaseCornerRules(
                cur.positions, static_cast<uint32_t>(vi), vSmooth, vBndNone, nEdges, bndNbrs,
                sharpNbrs, sharpSum, cSharp, opts.boundaryRule);
        }

        std::vector<Vec2f> smoothedContinuousUv;
        std::vector<uint8_t> isContinuousInteriorUv;
        if (sf.hasUv && opts.fvRule == FaceVaryingRule::kNone) {
            ComputeSmoothedContinuousUvs(cur, faceOff, vertNbrs, edgeMap, nullptr,
                                         smoothedContinuousUv, isContinuousInteriorUv);
        }

        next.faceVertexCounts.reserve(totalCorners);
        next.faceVertexIndices.reserve(totalCorners * 4u);
        if (sf.hasUv) next.fvUvs.reserve(totalCorners * 4u);
        if (sf.hasUv1) next.fvUv1s.reserve(totalCorners * 4u);
        if (sf.hasNormal) next.fvNormals.reserve(totalCorners * 4u);
        if (sf.hasTangent) next.fvTangents.reserve(totalCorners * 4u);
        if (sf.hasVcol) next.fvVcolPacked.reserve(totalCorners * 4u);

        for (size_t f = 0u; f < nF; ++f) {
            uint32_t fc = cur.faceVertexCounts[f];
            if (fc < 3u || faceOff[f] + fc > cur.faceVertexIndices.size()) continue;
            const size_t off = faceOff[f];
            const uint32_t fPt = static_cast<uint32_t>(nV + f);
            const CornerAttr fAttr = ComputeFaceCenterAttr(cur, sf, off, fc);

            for (uint32_t k = 0u; k < fc; ++k) {
                uint32_t kPrev = (k + fc - 1u) % fc;
                uint32_t kNext = (k + 1u) % fc;
                uint32_t vCur = cur.faceVertexIndices[off + k];
                uint32_t vPrev = cur.faceVertexIndices[off + kPrev];
                uint32_t vNext = cur.faceVertexIndices[off + kNext];
                uint32_t eNext = edgeMap[MakeEdgeKey(vCur, vNext)].edgePtIdx;
                uint32_t ePrev = edgeMap[MakeEdgeKey(vPrev, vCur)].edgePtIdx;

                next.faceVertexCounts.push_back(4u);
                next.faceVertexIndices.push_back(vCur);
                next.faceVertexIndices.push_back(eNext);
                next.faceVertexIndices.push_back(fPt);
                next.faceVertexIndices.push_back(ePrev);

                CornerAttr aCur = ReadCornerAttr(cur, sf, off + k);
                CornerAttr aNext = ReadCornerAttr(cur, sf, off + kNext);
                CornerAttr aPrev = ReadCornerAttr(cur, sf, off + kPrev);
                if (!isContinuousInteriorUv.empty() && isContinuousInteriorUv[vCur] != 0u) {
                    aCur.uv = smoothedContinuousUv[vCur];
                }
                CornerAttr aENext = LerpCornerAttr(aCur, aNext);
                CornerAttr aEPrev = LerpCornerAttr(aPrev, aCur);

                PushCornerAttr(&next, sf, aCur);
                PushCornerAttr(&next, sf, aENext);
                PushCornerAttr(&next, sf, fAttr);
                PushCornerAttr(&next, sf, aEPrev);
                PushFaceMeta(&next, cur, sf, f);
            }
        }

        cur = std::move(next);
    }

    if (opts.scheme != SubdivScheme::kNone) {
        cur.fvNormals.clear();
    }
    return cur;
}

HostPolyMesh SubdivideLoopPolyMesh(const HostPolyMesh& in, const SubdivOptions& opts) {
    if (in.positions.empty() || in.faceVertexCounts.empty()) return in;
    HostPolyMesh cur = ConvertPolyMeshToTriangles(in);
    if (opts.levels == 0u || opts.scheme == SubdivScheme::kNone) return cur;

    for (uint32_t lvl = 0u; lvl < opts.levels; ++lvl) {
        const size_t nV = cur.positions.size();
        const size_t nF = cur.faceVertexCounts.size();
        const StreamFlags sf = DetectStreamFlags(cur);

        struct LoopEdge {
            uint32_t vOpp[2] = {0u, 0u};
            uint32_t count = 0u;
            float sharpness = 0.0f;
            uint32_t midVert = 0xFFFFFFFFu;
        };
        std::unordered_map<EdgeKey, LoopEdge, EdgeKeyHash> edgeMap;
        edgeMap.reserve(nF * 3u);
        std::vector<std::vector<uint32_t>> adjVerts(nV);

        auto addEdge = [&](uint32_t a, uint32_t b, uint32_t opp) {
            EdgeKey ek = MakeEdgeKey(a, b);
            LoopEdge& le = edgeMap[ek];
            if (le.count < 2u) le.vOpp[le.count] = opp;
            ++le.count;
            adjVerts[a].push_back(b);
            adjVerts[b].push_back(a);
        };

        for (size_t f = 0u; f < nF; ++f) {
            size_t off = f * 3u;
            if (off + 3u > cur.faceVertexIndices.size()) break;
            uint32_t v0 = cur.faceVertexIndices[off + 0u];
            uint32_t v1 = cur.faceVertexIndices[off + 1u];
            uint32_t v2 = cur.faceVertexIndices[off + 2u];
            addEdge(v0, v1, v2);
            addEdge(v1, v2, v0);
            addEdge(v2, v0, v1);
        }

        for (const SubdivCreaseEdge& ce : cur.creases) {
            if (ce.v0 >= nV || ce.v1 >= nV || ce.v0 == ce.v1 || ce.sharpness <= 0.0f) continue;
            auto it = edgeMap.find(MakeEdgeKey(ce.v0, ce.v1));
            if (it != edgeMap.end()) {
                it->second.sharpness = std::max(it->second.sharpness, ce.sharpness);
            }
        }

        const std::vector<float> cornerSharpness = BuildCornerSharpness(cur, nV);

        HostPolyMesh next;
        next.positions.resize(nV);

        for (size_t vi = 0u; vi < nV; ++vi) {
            std::vector<uint32_t>& nbrs = adjVerts[vi];
            std::sort(nbrs.begin(), nbrs.end());
            nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());

            const Point3f pv = cur.positions[vi];
            const size_t k = nbrs.size();
            if (k < 2u) {
                next.positions[vi] = pv;
                continue;
            }

            std::vector<uint32_t> bndNbrs;
            std::vector<uint32_t> sharpNbrs;
            float sharpSum = 0.0f;
            for (uint32_t nb : nbrs) {
                const LoopEdge& le = edgeMap[MakeEdgeKey(static_cast<uint32_t>(vi), nb)];
                if (le.count == 1u) {
                    bndNbrs.push_back(nb);
                } else if (le.sharpness > 0.0f) {
                    sharpNbrs.push_back(nb);
                    sharpSum += le.sharpness;
                }
            }

            const float cSharp = cornerSharpness[vi];
            if (cSharp > 1.0f) {
                next.corners.push_back({static_cast<uint32_t>(vi), cSharp - 1.0f});
            }

            float beta = (k == 3u) ? (3.0f / 16.0f) : (3.0f / (8.0f * static_cast<float>(k)));
            Point3f sumP(0.0f);
            for (uint32_t nb : nbrs)
                sumP += cur.positions[nb];
            Point3f vSmooth = (1.0f - static_cast<float>(k) * beta) * pv + beta * sumP;

            next.positions[vi] = ApplyVertexBoundaryCreaseCornerRules(
                cur.positions, static_cast<uint32_t>(vi), vSmooth, vSmooth, k, bndNbrs, sharpNbrs,
                sharpSum, cSharp, opts.boundaryRule);
        }

        next.positions.reserve(nV + edgeMap.size());
        for (auto& kv : edgeMap) {
            const EdgeKey& ek = kv.first;
            LoopEdge& le = kv.second;
            const Point3f pa = cur.positions[ek.a];
            const Point3f pb = cur.positions[ek.b];
            const bool hasSmooth = (le.count == 2u);
            const Point3f eSmooth =
                hasSmooth ? (0.375f * (pa + pb) +
                             0.125f * (cur.positions[le.vOpp[0]] + cur.positions[le.vOpp[1]]))
                          : Point3f(0.0f);
            const Point3f ePos = BlendEdgePosition(pa, pb, eSmooth, hasSmooth, le.sharpness);
            le.midVert = static_cast<uint32_t>(next.positions.size());
            next.positions.push_back(ePos);

            if (le.sharpness > 1.0f) {
                float childSharp = le.sharpness - 1.0f;
                next.creases.push_back({ek.a, le.midVert, childSharp});
                next.creases.push_back({le.midVert, ek.b, childSharp});
            }
        }

        next.faceVertexCounts.reserve(nF * 4u);
        next.faceVertexIndices.reserve(nF * 12u);
        if (sf.hasUv) next.fvUvs.reserve(nF * 12u);
        if (sf.hasUv1) next.fvUv1s.reserve(nF * 12u);
        if (sf.hasNormal) next.fvNormals.reserve(nF * 12u);
        if (sf.hasTangent) next.fvTangents.reserve(nF * 12u);
        if (sf.hasVcol) next.fvVcolPacked.reserve(nF * 12u);

        auto emitTri = [&](uint32_t i0, uint32_t i1, uint32_t i2, const CornerAttr& a0,
                           const CornerAttr& a1, const CornerAttr& a2, size_t srcFace) {
            next.faceVertexCounts.push_back(3u);
            next.faceVertexIndices.push_back(i0);
            next.faceVertexIndices.push_back(i1);
            next.faceVertexIndices.push_back(i2);
            PushCornerAttr(&next, sf, a0);
            PushCornerAttr(&next, sf, a1);
            PushCornerAttr(&next, sf, a2);
            PushFaceMeta(&next, cur, sf, srcFace);
        };

        for (size_t f = 0u; f < nF; ++f) {
            size_t off = f * 3u;
            if (off + 3u > cur.faceVertexIndices.size()) break;
            uint32_t v0 = cur.faceVertexIndices[off + 0u];
            uint32_t v1 = cur.faceVertexIndices[off + 1u];
            uint32_t v2 = cur.faceVertexIndices[off + 2u];
            uint32_t m01 = edgeMap[MakeEdgeKey(v0, v1)].midVert;
            uint32_t m12 = edgeMap[MakeEdgeKey(v1, v2)].midVert;
            uint32_t m20 = edgeMap[MakeEdgeKey(v2, v0)].midVert;

            CornerAttr c0 = ReadCornerAttr(cur, sf, off + 0u);
            CornerAttr c1 = ReadCornerAttr(cur, sf, off + 1u);
            CornerAttr c2 = ReadCornerAttr(cur, sf, off + 2u);
            CornerAttr c01 = LerpCornerAttr(c0, c1);
            CornerAttr c12 = LerpCornerAttr(c1, c2);
            CornerAttr c20 = LerpCornerAttr(c2, c0);

            emitTri(v0, m01, m20, c0, c01, c20, f);
            emitTri(m01, v1, m12, c01, c1, c12, f);
            emitTri(m20, m12, v2, c20, c12, c2, f);
            emitTri(m01, m12, m20, c01, c12, c20, f);
        }

        cur = std::move(next);
    }

    if (opts.scheme != SubdivScheme::kNone) {
        cur.fvNormals.clear();
    }
    return cur;
}

HostTriangleMesh TriangulatePolyMesh(const HostPolyMesh& poly, bool preserveHardEdges) {
    HostTriangleMesh out;
    if (poly.positions.empty() || poly.faceVertexCounts.empty()) return out;

    const size_t nV = poly.positions.size();
    const size_t nF = poly.faceVertexCounts.size();
    const StreamFlags sf = DetectStreamFlags(poly);

    std::vector<size_t> faceOff(nF, 0u);
    size_t totalCorners = 0u;
    size_t estTris = 0u;
    for (size_t f = 0u; f < nF; ++f) {
        faceOff[f] = totalCorners;
        uint32_t fc = poly.faceVertexCounts[f];
        totalCorners += fc;
        if (fc >= 3u) estTris += static_cast<size_t>(fc - 2u);
    }

    struct VertexCornerRef {
        uint32_t faceIdx;
        size_t cornerIdx;
    };
    std::vector<Normal3f> faceNormal(nF, Normal3f(0.0f, 1.0f, 0.0f));
    std::vector<float> faceArea(nF, 0.0f);
    std::vector<std::vector<VertexCornerRef>> vertCorners(nV);

    struct FaceEdgeAdj {
        std::vector<uint32_t> faces;
        bool isHard = false;
    };
    std::unordered_map<EdgeKey, FaceEdgeAdj, EdgeKeyHash> edgeAdj;
    edgeAdj.reserve(totalCorners);

    for (size_t f = 0u; f < nF; ++f) {
        uint32_t fc = poly.faceVertexCounts[f];
        if (fc < 3u || faceOff[f] + fc > poly.faceVertexIndices.size()) continue;
        Normal3f nSum(0.0f);
        float aSum = 0.0f;
        const Point3f& p0 = poly.positions[poly.faceVertexIndices[faceOff[f]]];
        for (uint32_t t = 1u; t + 1u < fc; ++t) {
            const Point3f& p1 = poly.positions[poly.faceVertexIndices[faceOff[f] + t]];
            const Point3f& p2 = poly.positions[poly.faceVertexIndices[faceOff[f] + t + 1u]];
            Normal3f fn;
            float a2 = 0.0f;
            if (ComputeTriangleGeomNormal(p0, p1, p2, &fn, &a2)) {
                nSum += fn * a2;
                aSum += 0.5f * a2;
            }
        }
        faceNormal[f] = SafeNormalize(nSum, Normal3f(0.0f, 1.0f, 0.0f));
        faceArea[f] = aSum;

        for (uint32_t k = 0u; k < fc; ++k) {
            size_t ci = faceOff[f] + k;
            uint32_t va = poly.faceVertexIndices[ci];
            uint32_t vb = poly.faceVertexIndices[faceOff[f] + ((k + 1u) % fc)];
            if (va < nV) {
                vertCorners[va].push_back(VertexCornerRef{static_cast<uint32_t>(f), ci});
            }
            if (va < nV && vb < nV) {
                edgeAdj[MakeEdgeKey(va, vb)].faces.push_back(static_cast<uint32_t>(f));
            }
        }
    }

    for (const SubdivCreaseEdge& ce : poly.creases) {
        if (ce.sharpness > 0.0f && ce.v0 < nV && ce.v1 < nV) {
            auto it = edgeAdj.find(MakeEdgeKey(ce.v0, ce.v1));
            if (it != edgeAdj.end()) it->second.isHard = true;
        }
    }
    if (preserveHardEdges && sf.hasNormal) {
        for (auto& kv : edgeAdj) {
            if (kv.second.isHard || kv.second.faces.size() < 2u) continue;
            uint32_t f0 = kv.second.faces[0];
            uint32_t f1 = kv.second.faces[1];
            auto findCornerNormal = [&](uint32_t fi, uint32_t vi, Normal3f* outN) -> bool {
                uint32_t fc = poly.faceVertexCounts[fi];
                for (uint32_t k = 0u; k < fc; ++k) {
                    if (poly.faceVertexIndices[faceOff[fi] + k] == vi) {
                        *outN = poly.fvNormals[faceOff[fi] + k];
                        return true;
                    }
                }
                return false;
            };
            Normal3f na0, nb0, na1, nb1;
            const bool splitA = findCornerNormal(f0, kv.first.a, &na0) &&
                                findCornerNormal(f1, kv.first.a, &na1) && Dot(na0, na1) < 0.95f;
            const bool splitB = findCornerNormal(f0, kv.first.b, &nb0) &&
                                findCornerNormal(f1, kv.first.b, &nb1) && Dot(nb0, nb1) < 0.95f;
            if (splitA || splitB) {
                kv.second.isHard = true;
            }
        }
    }

    std::vector<uint8_t> vertHasHard(nV, 0u);
    for (const auto& kv : edgeAdj) {
        if (kv.second.isHard) {
            vertHasHard[kv.first.a] = 1u;
            vertHasHard[kv.first.b] = 1u;
        }
    }
    for (const SubdivCornerVertex& cv : poly.corners) {
        if (cv.sharpness > 0.0f && cv.vertexIdx < nV) {
            vertHasHard[cv.vertexIdx] = 1u;
        }
    }

    std::vector<Normal3f> smoothNorm(nV, Normal3f(0.0f, 1.0f, 0.0f));
    for (size_t vi = 0u; vi < nV; ++vi) {
        Normal3f acc(0.0f);
        for (const VertexCornerRef& ref : vertCorners[vi]) {
            acc += faceNormal[ref.faceIdx] * std::max(faceArea[ref.faceIdx], 1e-10f);
        }
        smoothNorm[vi] = SafeNormalize(acc, Normal3f(0.0f, 1.0f, 0.0f));
    }

    std::vector<Normal3f> cornerNormals(totalCorners, Normal3f(0.0f, 1.0f, 0.0f));
    for (size_t f = 0u; f < nF; ++f) {
        uint32_t fc = poly.faceVertexCounts[f];
        if (fc < 3u || faceOff[f] + fc > poly.faceVertexIndices.size()) continue;
        for (uint32_t k = 0u; k < fc; ++k) {
            size_t ci = faceOff[f] + k;
            uint32_t vi = poly.faceVertexIndices[ci];
            if (vi >= nV) continue;
            if (sf.hasNormal && LengthSquared(Vec3f(poly.fvNormals[ci])) > 1e-10f) {
                cornerNormals[ci] = Normalize(poly.fvNormals[ci]);
            } else if (vertHasHard[vi] == 0u) {
                cornerNormals[ci] = smoothNorm[vi];
            } else {
                Normal3f acc(0.0f);
                const Normal3f refN = sf.hasNormal ? poly.fvNormals[ci] : faceNormal[f];
                for (const VertexCornerRef& other : vertCorners[vi]) {
                    uint32_t of = other.faceIdx;
                    bool sameGroup = (of == f);
                    if (!sameGroup) {
                        if (sf.hasNormal && preserveHardEdges) {
                            sameGroup = (Dot(poly.fvNormals[other.cornerIdx], refN) >= 0.95f) &&
                                        (Dot(faceNormal[of], faceNormal[f]) >= 0.5f);
                        } else {
                            sameGroup = (Dot(faceNormal[of], faceNormal[f]) >= 0.85f);
                        }
                    }
                    if (sameGroup) {
                        acc += faceNormal[of] * std::max(faceArea[of], 1e-10f);
                    }
                }
                cornerNormals[ci] = SafeNormalize(acc, faceNormal[f]);
            }
        }
    }

    const bool emitExtra = sf.hasTangent || sf.hasUv1 || sf.hasVcol;
    uint32_t extraFlags = kTriExtraNone;
    if (sf.hasTangent) extraFlags |= kTriExtraTangents;
    if (sf.hasUv1) extraFlags |= kTriExtraUv1;
    if (sf.hasVcol) extraFlags |= kTriExtraVcol;

    out.geom.reserve(estTris);
    out.shading.reserve(estTris);
    if (emitExtra) out.vertexExtra.reserve(estTris);

    for (size_t f = 0u; f < nF; ++f) {
        uint32_t fc = poly.faceVertexCounts[f];
        if (fc < 3u || faceOff[f] + fc > poly.faceVertexIndices.size()) continue;
        const size_t off = faceOff[f];
        const uint32_t matId = sf.hasMat ? poly.faceMatIds[f] : 0u;
        const uint32_t flags = sf.hasFlags ? poly.faceFlags[f] : kTriFlagNone;
        const uint32_t objId = sf.hasObjId ? poly.faceObjectIds[f] : 0u;

        uint32_t i0 = poly.faceVertexIndices[off];
        for (uint32_t t = 1u; t + 1u < fc; ++t) {
            size_t c1Idx = off + t;
            size_t c2Idx = off + t + 1u;
            uint32_t i1 = poly.faceVertexIndices[c1Idx];
            uint32_t i2 = poly.faceVertexIndices[c2Idx];
            if (i0 >= nV || i1 >= nV || i2 >= nV) continue;

            const Point3f& p0 = poly.positions[i0];
            const Point3f& p1 = poly.positions[i1];
            const Point3f& p2 = poly.positions[i2];
            Normal3f gn;
            if (!ComputeTriangleGeomNormal(p0, p1, p2, &gn)) continue;

            TriGeom tg{};
            tg.v0 = p0;
            tg.v1 = p1;
            tg.v2 = p2;
            tg.origTriIdx = static_cast<uint32_t>(out.geom.size());
            tg.flags = flags;
            out.geom.push_back(tg);

            TriShading ts{};
            ts.n0 = cornerNormals[off];
            ts.n1 = cornerNormals[c1Idx];
            ts.n2 = cornerNormals[c2Idx];
            ts.geomNormal = gn;
            ts.uv0 = sf.hasUv ? poly.fvUvs[off] : Vec2f(0.0f);
            ts.uv1 = sf.hasUv ? poly.fvUvs[c1Idx] : Vec2f(0.0f);
            ts.uv2 = sf.hasUv ? poly.fvUvs[c2Idx] : Vec2f(0.0f);
            ts.matId = matId;
            ts.objectId = objId;
            ts.lightId = -1;
            out.shading.push_back(ts);

            if (emitExtra) {
                TriVertexExtra ve{};
                ve.extraFlags = extraFlags;
                ve.tangent0 = sf.hasTangent ? OrthonormalizeTangent(poly.fvTangents[off], ts.n0)
                                            : Vec4f{1.0f, 0.0f, 0.0f, 1.0f};
                ve.tangent1 = sf.hasTangent ? OrthonormalizeTangent(poly.fvTangents[c1Idx], ts.n1)
                                            : Vec4f{1.0f, 0.0f, 0.0f, 1.0f};
                ve.tangent2 = sf.hasTangent ? OrthonormalizeTangent(poly.fvTangents[c2Idx], ts.n2)
                                            : Vec4f{1.0f, 0.0f, 0.0f, 1.0f};
                ve.uv1_0 = sf.hasUv1 ? poly.fvUv1s[off] : Vec2f(0.0f);
                ve.uv1_1 = sf.hasUv1 ? poly.fvUv1s[c1Idx] : Vec2f(0.0f);
                ve.uv1_2 = sf.hasUv1 ? poly.fvUv1s[c2Idx] : Vec2f(0.0f);
                ve.vcol0 = sf.hasVcol ? poly.fvVcolPacked[off] : 0xFFFFFFFFu;
                ve.vcol1 = sf.hasVcol ? poly.fvVcolPacked[c1Idx] : 0xFFFFFFFFu;
                ve.vcol2 = sf.hasVcol ? poly.fvVcolPacked[c2Idx] : 0xFFFFFFFFu;
                out.vertexExtra.push_back(ve);
            }
        }
    }
    return out;
}

namespace {

HostTriangleMesh SubdivideCatmullClarkAdaptive(const HostPolyMesh& in, const SubdivOptions& opts) {
    HostPolyMesh cur = in;
    const uint32_t maxLevels = opts.adaptive.maxLevels;
    const float targetPx = std::max(0.25f, opts.adaptive.targetEdgePixels);
    bool didSubdivide = false;

    for (uint32_t pass = 0u; pass < maxLevels; ++pass) {
        const size_t nV = cur.positions.size();
        const size_t nF = cur.faceVertexCounts.size();
        const StreamFlags sf = DetectStreamFlags(cur);

        std::vector<size_t> faceOff;
        const size_t totalCorners = BuildFaceOffsets(cur, faceOff);

        struct CcAdaptEdge {
            std::vector<uint32_t> faces;
            float sharpness = 0.0f;
            bool split = false;
            uint32_t edgePtIdx = 0xFFFFFFFFu;
        };
        std::unordered_map<EdgeKey, CcAdaptEdge, EdgeKeyHash> edgeMap;
        edgeMap.reserve(totalCorners);
        std::vector<std::vector<uint32_t>> vertFaces(nV);
        std::vector<std::vector<uint32_t>> vertNbrs(nV);

        for (size_t f = 0u; f < nF; ++f) {
            uint32_t fc = cur.faceVertexCounts[f];
            if (fc < 3u || faceOff[f] + fc > cur.faceVertexIndices.size()) continue;
            for (uint32_t k = 0u; k < fc; ++k) {
                uint32_t va = cur.faceVertexIndices[faceOff[f] + k];
                uint32_t vb = cur.faceVertexIndices[faceOff[f] + ((k + 1u) % fc)];
                if (va >= nV || vb >= nV) continue;
                vertFaces[va].push_back(static_cast<uint32_t>(f));
                vertNbrs[va].push_back(vb);
                vertNbrs[vb].push_back(va);
                edgeMap[MakeEdgeKey(va, vb)].faces.push_back(static_cast<uint32_t>(f));
            }
        }

        for (const SubdivCreaseEdge& ce : cur.creases) {
            if (ce.v0 >= nV || ce.v1 >= nV || ce.v0 == ce.v1 || ce.sharpness <= 0.0f) continue;
            auto it = edgeMap.find(MakeEdgeKey(ce.v0, ce.v1));
            if (it != edgeMap.end()) {
                it->second.sharpness = std::max(it->second.sharpness, ce.sharpness);
            }
        }

        size_t splitCount = 0u;
        for (auto& kv : edgeMap) {
            float px = ComputeEdgeScreenPixels(cur.positions[kv.first.a], cur.positions[kv.first.b],
                                               opts.adaptive);
            if (px > targetPx) {
                kv.second.split = true;
                ++splitCount;
            }
        }
        if (splitCount == 0u) break;

        std::vector<Point3f> faceCenters(nF, Point3f(0.0f));
        std::vector<uint8_t> faceHasSplit(nF, 0u);
        size_t splitFaceCount = 0u;
        for (size_t f = 0u; f < nF; ++f) {
            uint32_t fc = cur.faceVertexCounts[f];
            if (fc < 3u || faceOff[f] + fc > cur.faceVertexIndices.size()) continue;
            Point3f sum(0.0f);
            bool anyEdgeSplit = false;
            for (uint32_t k = 0u; k < fc; ++k) {
                uint32_t va = cur.faceVertexIndices[faceOff[f] + k];
                uint32_t vb = cur.faceVertexIndices[faceOff[f] + ((k + 1u) % fc)];
                sum += cur.positions[va];
                if (edgeMap[MakeEdgeKey(va, vb)].split) {
                    anyEdgeSplit = true;
                }
            }
            faceCenters[f] = sum / static_cast<float>(fc);
            if (anyEdgeSplit) {
                faceHasSplit[f] = 1u;
                ++splitFaceCount;
            }
        }

        const std::vector<float> cornerSharpness = BuildCornerSharpness(cur, nV);

        HostPolyMesh next;
        next.positions = cur.positions;
        next.positions.reserve(nV + splitFaceCount + splitCount);

        std::vector<uint8_t> vertAllSplit(nV, 0u);
        for (size_t vi = 0u; vi < nV; ++vi) {
            std::vector<uint32_t>& nbrs = vertNbrs[vi];
            std::sort(nbrs.begin(), nbrs.end());
            nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());

            const size_t nEdges = nbrs.size();
            const size_t nIncFaces = vertFaces[vi].size();
            const float cSharp = cornerSharpness[vi];
            if (nEdges == 0u || nIncFaces == 0u) {
                if (cSharp > 0.0f) next.corners.push_back({static_cast<uint32_t>(vi), cSharp});
                continue;
            }

            bool allSplit = true;
            std::vector<uint32_t> bndNbrs;
            std::vector<uint32_t> sharpNbrs;
            float sharpSum = 0.0f;
            for (uint32_t nb : nbrs) {
                const CcAdaptEdge& ed = edgeMap[MakeEdgeKey(static_cast<uint32_t>(vi), nb)];
                if (!ed.split) allSplit = false;
                if (ed.faces.size() == 1u) {
                    bndNbrs.push_back(nb);
                } else if (ed.sharpness > 0.0f) {
                    sharpNbrs.push_back(nb);
                    sharpSum += ed.sharpness;
                }
            }

            if (cSharp > 0.0f) {
                if (allSplit) {
                    if (cSharp > 1.0f) {
                        next.corners.push_back({static_cast<uint32_t>(vi), cSharp - 1.0f});
                    }
                } else {
                    next.corners.push_back({static_cast<uint32_t>(vi), cSharp});
                }
            }

            if (!allSplit) continue;
            vertAllSplit[vi] = 1u;

            const Point3f pv = cur.positions[vi];
            Point3f nbAvg(0.0f);
            for (uint32_t nb : nbrs)
                nbAvg += cur.positions[nb];
            nbAvg = nbAvg / static_cast<float>(nEdges);
            const Point3f vBndNone = 0.5f * pv + 0.5f * nbAvg;

            Point3f vSmooth = pv;
            if (nIncFaces >= 2u && nEdges >= 2u) {
                Point3f fAvg(0.0f);
                for (uint32_t fi : vertFaces[vi]) {
                    fAvg += faceCenters[fi];
                }
                fAvg = fAvg / static_cast<float>(nIncFaces);
                const Point3f rAvg = 0.5f * (pv + nbAvg);
                float fn = static_cast<float>(nEdges);
                if (nEdges >= 3u) {
                    vSmooth = (fAvg + 2.0f * rAvg + (fn - 3.0f) * pv) / fn;
                } else {
                    vSmooth = 0.5f * (pv + rAvg);
                }
            }

            next.positions[vi] = ApplyVertexBoundaryCreaseCornerRules(
                cur.positions, static_cast<uint32_t>(vi), vSmooth, vBndNone, nEdges, bndNbrs,
                sharpNbrs, sharpSum, cSharp, opts.boundaryRule);
        }

        std::vector<uint32_t> facePtIdx(nF, 0xFFFFFFFFu);
        for (size_t f = 0u; f < nF; ++f) {
            if (faceHasSplit[f] != 0u) {
                facePtIdx[f] = static_cast<uint32_t>(next.positions.size());
                next.positions.push_back(faceCenters[f]);
            }
        }

        for (auto& kv : edgeMap) {
            const EdgeKey& ek = kv.first;
            CcAdaptEdge& ed = kv.second;
            if (!ed.split) {
                if (ed.sharpness > 0.0f) {
                    next.creases.push_back({ek.a, ek.b, ed.sharpness});
                }
                continue;
            }
            const Point3f pa = cur.positions[ek.a];
            const Point3f pb = cur.positions[ek.b];
            const bool hasSmooth = (ed.faces.size() == 2u);
            const Point3f eSmooth =
                hasSmooth ? 0.25f * (pa + pb + faceCenters[ed.faces[0]] + faceCenters[ed.faces[1]])
                          : Point3f(0.0f);
            const Point3f ePos = BlendEdgePosition(pa, pb, eSmooth, hasSmooth, ed.sharpness);
            ed.edgePtIdx = static_cast<uint32_t>(next.positions.size());
            next.positions.push_back(ePos);

            if (ed.sharpness > 1.0f) {
                float cs = ed.sharpness - 1.0f;
                next.creases.push_back({ek.a, ed.edgePtIdx, cs});
                next.creases.push_back({ed.edgePtIdx, ek.b, cs});
            }
        }

        std::vector<Vec2f> smoothedContinuousUv;
        std::vector<uint8_t> isContinuousInteriorUv;
        if (sf.hasUv && opts.fvRule == FaceVaryingRule::kNone) {
            ComputeSmoothedContinuousUvs(cur, faceOff, vertNbrs, edgeMap, &vertAllSplit,
                                         smoothedContinuousUv, isContinuousInteriorUv);
        }

        auto emitTri = [&](uint32_t i0, uint32_t i1, uint32_t i2, const CornerAttr& a0,
                           const CornerAttr& a1, const CornerAttr& a2, size_t srcFace) {
            next.faceVertexCounts.push_back(3u);
            next.faceVertexIndices.push_back(i0);
            next.faceVertexIndices.push_back(i1);
            next.faceVertexIndices.push_back(i2);
            PushCornerAttr(&next, sf, a0);
            PushCornerAttr(&next, sf, a1);
            PushCornerAttr(&next, sf, a2);
            PushFaceMeta(&next, cur, sf, srcFace);
        };
        auto emitQuad = [&](uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3,
                            const CornerAttr& a0, const CornerAttr& a1, const CornerAttr& a2,
                            const CornerAttr& a3, size_t srcFace) {
            next.faceVertexCounts.push_back(4u);
            next.faceVertexIndices.push_back(i0);
            next.faceVertexIndices.push_back(i1);
            next.faceVertexIndices.push_back(i2);
            next.faceVertexIndices.push_back(i3);
            PushCornerAttr(&next, sf, a0);
            PushCornerAttr(&next, sf, a1);
            PushCornerAttr(&next, sf, a2);
            PushCornerAttr(&next, sf, a3);
            PushFaceMeta(&next, cur, sf, srcFace);
        };

        std::vector<uint32_t> fVerts;
        std::vector<uint32_t> fEdgePts;
        std::vector<CornerAttr> fCornerAttrs;
        std::vector<CornerAttr> fEdgeAttrs;
        for (size_t f = 0u; f < nF; ++f) {
            uint32_t fc = cur.faceVertexCounts[f];
            if (fc < 3u || faceOff[f] + fc > cur.faceVertexIndices.size()) continue;
            const size_t off = faceOff[f];
            if (faceHasSplit[f] == 0u) {
                next.faceVertexCounts.push_back(fc);
                for (uint32_t k = 0u; k < fc; ++k) {
                    next.faceVertexIndices.push_back(cur.faceVertexIndices[off + k]);
                    PushCornerAttr(&next, sf, ReadCornerAttr(cur, sf, off + k));
                }
                PushFaceMeta(&next, cur, sf, f);
                continue;
            }

            fVerts.resize(fc);
            fEdgePts.resize(fc);
            fCornerAttrs.resize(fc);
            fEdgeAttrs.resize(fc);
            for (uint32_t k = 0u; k < fc; ++k) {
                uint32_t vi = cur.faceVertexIndices[off + k];
                fVerts[k] = vi;
                CornerAttr ca = ReadCornerAttr(cur, sf, off + k);
                if (!isContinuousInteriorUv.empty() && isContinuousInteriorUv[vi] != 0u) {
                    ca.uv = smoothedContinuousUv[vi];
                }
                fCornerAttrs[k] = ca;
            }
            for (uint32_t k = 0u; k < fc; ++k) {
                uint32_t kNext = (k + 1u) % fc;
                fEdgePts[k] = edgeMap[MakeEdgeKey(fVerts[k], fVerts[kNext])].edgePtIdx;
                fEdgeAttrs[k] = LerpCornerAttr(fCornerAttrs[k], fCornerAttrs[kNext]);
            }

            const uint32_t fPt = facePtIdx[f];
            const CornerAttr fAttr = ComputeFaceCenterAttr(cur, sf, off, fc);
            for (uint32_t k = 0u; k < fc; ++k) {
                uint32_t kPrev = (k + fc - 1u) % fc;
                uint32_t kNext = (k + 1u) % fc;
                const bool prevSplit = (fEdgePts[kPrev] != 0xFFFFFFFFu);
                const bool curSplit = (fEdgePts[k] != 0xFFFFFFFFu);
                const bool nextSplit = (fEdgePts[kNext] != 0xFFFFFFFFu);

                if (prevSplit && curSplit) {
                    emitQuad(fVerts[k], fEdgePts[k], fPt, fEdgePts[kPrev], fCornerAttrs[k],
                             fEdgeAttrs[k], fAttr, fEdgeAttrs[kPrev], f);
                }
                if (!curSplit) {
                    emitTri(fVerts[k], fVerts[kNext], fPt, fCornerAttrs[k], fCornerAttrs[kNext],
                            fAttr, f);
                } else {
                    if (!prevSplit) {
                        emitTri(fVerts[k], fEdgePts[k], fPt, fCornerAttrs[k], fEdgeAttrs[k], fAttr,
                                f);
                    }
                    if (!nextSplit) {
                        emitTri(fEdgePts[k], fVerts[kNext], fPt, fEdgeAttrs[k], fCornerAttrs[kNext],
                                fAttr, f);
                    }
                }
            }
        }

        cur = std::move(next);
        didSubdivide = true;
    }

    if (didSubdivide && opts.scheme != SubdivScheme::kNone) {
        cur.fvNormals.clear();
    }
    return TriangulatePolyMesh(cur, opts.preserveHardEdges);
}

HostTriangleMesh SubdivideLoopAdaptive(const HostPolyMesh& in, const SubdivOptions& opts) {
    HostPolyMesh cur = ConvertPolyMeshToTriangles(in);
    const uint32_t maxLevels = opts.adaptive.maxLevels;
    const float targetPx = std::max(0.25f, opts.adaptive.targetEdgePixels);
    bool didSubdivide = false;

    for (uint32_t pass = 0u; pass < maxLevels; ++pass) {
        const size_t nV = cur.positions.size();
        const size_t nF = cur.faceVertexCounts.size();
        const StreamFlags sf = DetectStreamFlags(cur);

        struct AdaptEdge {
            uint32_t vOpp[2] = {0u, 0u};
            uint32_t count = 0u;
            float sharpness = 0.0f;
            bool split = false;
            uint32_t midVert = 0xFFFFFFFFu;
        };
        std::unordered_map<EdgeKey, AdaptEdge, EdgeKeyHash> edgeMap;
        edgeMap.reserve(nF * 3u);
        std::vector<std::vector<uint32_t>> adjVerts(nV);

        for (size_t f = 0u; f < nF; ++f) {
            size_t off = f * 3u;
            if (off + 3u > cur.faceVertexIndices.size()) break;
            uint32_t v0 = cur.faceVertexIndices[off + 0u];
            uint32_t v1 = cur.faceVertexIndices[off + 1u];
            uint32_t v2 = cur.faceVertexIndices[off + 2u];
            auto reg = [&](uint32_t a, uint32_t b, uint32_t opp) {
                AdaptEdge& ae = edgeMap[MakeEdgeKey(a, b)];
                if (ae.count < 2u) ae.vOpp[ae.count] = opp;
                ++ae.count;
                adjVerts[a].push_back(b);
                adjVerts[b].push_back(a);
            };
            reg(v0, v1, v2);
            reg(v1, v2, v0);
            reg(v2, v0, v1);
        }

        for (const SubdivCreaseEdge& ce : cur.creases) {
            if (ce.v0 >= nV || ce.v1 >= nV || ce.v0 == ce.v1 || ce.sharpness <= 0.0f) continue;
            auto it = edgeMap.find(MakeEdgeKey(ce.v0, ce.v1));
            if (it != edgeMap.end()) {
                it->second.sharpness = std::max(it->second.sharpness, ce.sharpness);
            }
        }

        size_t splitCount = 0u;
        for (auto& kv : edgeMap) {
            float px = ComputeEdgeScreenPixels(cur.positions[kv.first.a], cur.positions[kv.first.b],
                                               opts.adaptive);
            if (px > targetPx) {
                kv.second.split = true;
                ++splitCount;
            }
        }
        if (splitCount == 0u) break;

        const std::vector<float> cornerSharpness = BuildCornerSharpness(cur, nV);

        HostPolyMesh next;
        next.positions = cur.positions;

        for (size_t vi = 0u; vi < nV; ++vi) {
            std::vector<uint32_t>& nbrs = adjVerts[vi];
            std::sort(nbrs.begin(), nbrs.end());
            nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());

            const float cSharp = cornerSharpness[vi];
            const size_t k = nbrs.size();
            if (k < 2u) {
                if (cSharp > 0.0f) next.corners.push_back({static_cast<uint32_t>(vi), cSharp});
                continue;
            }

            bool allSplit = true;
            std::vector<uint32_t> bndNbrs;
            std::vector<uint32_t> sharpNbrs;
            float sharpSum = 0.0f;
            for (uint32_t nb : nbrs) {
                const AdaptEdge& ae = edgeMap[MakeEdgeKey(static_cast<uint32_t>(vi), nb)];
                if (!ae.split) allSplit = false;
                if (ae.count == 1u) {
                    bndNbrs.push_back(nb);
                } else if (ae.sharpness > 0.0f) {
                    sharpNbrs.push_back(nb);
                    sharpSum += ae.sharpness;
                }
            }

            if (cSharp > 0.0f) {
                if (allSplit) {
                    if (cSharp > 1.0f) {
                        next.corners.push_back({static_cast<uint32_t>(vi), cSharp - 1.0f});
                    }
                } else {
                    next.corners.push_back({static_cast<uint32_t>(vi), cSharp});
                }
            }

            if (allSplit) {
                const Point3f pv = cur.positions[vi];
                float beta = (k == 3u) ? (3.0f / 16.0f) : (3.0f / (8.0f * static_cast<float>(k)));
                Point3f sumP(0.0f);
                for (uint32_t nb : nbrs)
                    sumP += cur.positions[nb];
                Point3f vSmooth = (1.0f - static_cast<float>(k) * beta) * pv + beta * sumP;
                next.positions[vi] = ApplyVertexBoundaryCreaseCornerRules(
                    cur.positions, static_cast<uint32_t>(vi), vSmooth, vSmooth, k, bndNbrs,
                    sharpNbrs, sharpSum, cSharp, opts.boundaryRule);
            }
        }

        next.positions.reserve(nV + splitCount);
        for (auto& kv : edgeMap) {
            const EdgeKey& ek = kv.first;
            AdaptEdge& ae = kv.second;
            if (!ae.split) {
                if (ae.sharpness > 0.0f) {
                    next.creases.push_back({ek.a, ek.b, ae.sharpness});
                }
                continue;
            }
            const Point3f pa = cur.positions[ek.a];
            const Point3f pb = cur.positions[ek.b];
            const bool hasSmooth = (ae.count == 2u);
            const Point3f eSmooth =
                hasSmooth ? (0.375f * (pa + pb) +
                             0.125f * (cur.positions[ae.vOpp[0]] + cur.positions[ae.vOpp[1]]))
                          : Point3f(0.0f);
            const Point3f ePos = BlendEdgePosition(pa, pb, eSmooth, hasSmooth, ae.sharpness);
            ae.midVert = static_cast<uint32_t>(next.positions.size());
            next.positions.push_back(ePos);
            if (ae.sharpness > 1.0f) {
                float cs = ae.sharpness - 1.0f;
                next.creases.push_back({ek.a, ae.midVert, cs});
                next.creases.push_back({ae.midVert, ek.b, cs});
            }
        }

        auto emitTri = [&](uint32_t i0, uint32_t i1, uint32_t i2, const CornerAttr& a0,
                           const CornerAttr& a1, const CornerAttr& a2, size_t srcFace) {
            next.faceVertexCounts.push_back(3u);
            next.faceVertexIndices.push_back(i0);
            next.faceVertexIndices.push_back(i1);
            next.faceVertexIndices.push_back(i2);
            PushCornerAttr(&next, sf, a0);
            PushCornerAttr(&next, sf, a1);
            PushCornerAttr(&next, sf, a2);
            PushFaceMeta(&next, cur, sf, srcFace);
        };

        for (size_t f = 0u; f < nF; ++f) {
            size_t off = f * 3u;
            if (off + 3u > cur.faceVertexIndices.size()) break;
            uint32_t v[3] = {cur.faceVertexIndices[off + 0u], cur.faceVertexIndices[off + 1u],
                             cur.faceVertexIndices[off + 2u]};
            CornerAttr c[3] = {ReadCornerAttr(cur, sf, off + 0u), ReadCornerAttr(cur, sf, off + 1u),
                               ReadCornerAttr(cur, sf, off + 2u)};
            uint32_t m[3] = {edgeMap[MakeEdgeKey(v[0], v[1])].midVert,
                             edgeMap[MakeEdgeKey(v[1], v[2])].midVert,
                             edgeMap[MakeEdgeKey(v[2], v[0])].midVert};
            bool s[3] = {m[0] != 0xFFFFFFFFu, m[1] != 0xFFFFFFFFu, m[2] != 0xFFFFFFFFu};
            uint32_t mask = (s[0] ? 1u : 0u) | (s[1] ? 2u : 0u) | (s[2] ? 4u : 0u);

            if (mask == 0u) {
                emitTri(v[0], v[1], v[2], c[0], c[1], c[2], f);
            } else if (mask == 7u) {
                CornerAttr cm0 = LerpCornerAttr(c[0], c[1]);
                CornerAttr cm1 = LerpCornerAttr(c[1], c[2]);
                CornerAttr cm2 = LerpCornerAttr(c[2], c[0]);
                emitTri(v[0], m[0], m[2], c[0], cm0, cm2, f);
                emitTri(m[0], v[1], m[1], cm0, c[1], cm1, f);
                emitTri(m[2], m[1], v[2], cm2, cm1, c[2], f);
                emitTri(m[0], m[1], m[2], cm0, cm1, cm2, f);
            } else if (mask == 1u || mask == 2u || mask == 4u) {
                uint32_t e = (mask == 1u) ? 0u : ((mask == 2u) ? 1u : 2u);
                uint32_t i0 = e;
                uint32_t i1 = (e + 1u) % 3u;
                uint32_t i2 = (e + 2u) % 3u;
                CornerAttr cm = LerpCornerAttr(c[i0], c[i1]);
                emitTri(v[i0], m[e], v[i2], c[i0], cm, c[i2], f);
                emitTri(m[e], v[i1], v[i2], cm, c[i1], c[i2], f);
            } else {
                uint32_t unsplit = !s[0] ? 0u : (!s[1] ? 1u : 2u);
                uint32_t i0 = unsplit;
                uint32_t i1 = (unsplit + 1u) % 3u;
                uint32_t i2 = (unsplit + 2u) % 3u;
                uint32_t e1 = i1;
                uint32_t e2 = i2;
                CornerAttr cm1 = LerpCornerAttr(c[i1], c[i2]);
                CornerAttr cm2 = LerpCornerAttr(c[i2], c[i0]);
                emitTri(m[e1], v[i2], m[e2], cm1, c[i2], cm2, f);
                float d0 = LengthSquared(next.positions[v[i0]] - next.positions[m[e1]]);
                float d1 = LengthSquared(next.positions[v[i1]] - next.positions[m[e2]]);
                if (d0 <= d1) {
                    emitTri(v[i0], v[i1], m[e1], c[i0], c[i1], cm1, f);
                    emitTri(v[i0], m[e1], m[e2], c[i0], cm1, cm2, f);
                } else {
                    emitTri(v[i0], v[i1], m[e2], c[i0], c[i1], cm2, f);
                    emitTri(v[i1], m[e1], m[e2], c[i1], cm1, cm2, f);
                }
            }
        }

        cur = std::move(next);
        didSubdivide = true;
    }

    if (didSubdivide && opts.scheme != SubdivScheme::kNone) {
        cur.fvNormals.clear();
    }
    return TriangulatePolyMesh(cur, opts.preserveHardEdges);
}

} // namespace

HostTriangleMesh SubdivideMeshAdaptive(const HostPolyMesh& in, const SubdivOptions& opts) {
    if (in.positions.empty() || in.faceVertexCounts.empty()) return HostTriangleMesh{};
    if (opts.scheme == SubdivScheme::kNone || opts.adaptive.maxLevels == 0u) {
        return TriangulatePolyMesh(in, opts.preserveHardEdges);
    }
    if (opts.scheme == SubdivScheme::kCatmullClark) {
        return SubdivideCatmullClarkAdaptive(in, opts);
    }
    return SubdivideLoopAdaptive(in, opts);
}

HostTriangleMesh SubdivideMeshAdaptive(const HostTriangleMesh& in, const SubdivOptions& opts) {
    if (in.geom.empty()) return in;
    HostPolyMesh poly = BuildPolyMeshFromTriangles(in);
    return SubdivideMeshAdaptive(poly, opts);
}

HostTriangleMesh SubdivideMesh(const HostTriangleMesh& in, const SubdivOptions& opts) {
    if (in.geom.empty() || opts.scheme == SubdivScheme::kNone) return in;
    if (opts.adaptive.enabled) {
        return SubdivideMeshAdaptive(in, opts);
    }
    if (opts.levels == 0u) return in;
    HostPolyMesh poly = BuildPolyMeshFromTriangles(in);
    HostPolyMesh sub = (opts.scheme == SubdivScheme::kLoop)
                           ? SubdivideLoopPolyMesh(poly, opts)
                           : SubdivideCatmullClarkPolyMesh(poly, opts);
    return TriangulatePolyMesh(sub, opts.preserveHardEdges);
}

template <typename CornerSamplerFn>
void DisplaceMeshImpl(HostTriangleMesh* mesh, const DisplacementOptions& opts,
                      CornerSamplerFn&& sampleCorner) {
    if (mesh == nullptr || mesh->geom.empty()) return;
    const size_t nTris = std::min(mesh->geom.size(), mesh->shading.size());
    if (nTris == 0u) return;

    const bool hasExtra = (mesh->vertexExtra.size() == nTris);

    std::vector<Point3f> weldedPos;
    std::vector<std::array<uint32_t, 3>> triVerts(nTris);
    std::unordered_map<PosVertKey, uint32_t, PosVertHash> posMap;
    posMap.reserve(nTris);

    auto addPos = [&](const Point3f& p) -> uint32_t {
        PosVertKey k = MakePosKey(p);
        auto it = posMap.find(k);
        if (it != posMap.end()) return it->second;
        uint32_t idx = static_cast<uint32_t>(weldedPos.size());
        weldedPos.push_back(p);
        posMap.emplace(k, idx);
        return idx;
    };

    for (size_t i = 0u; i < nTris; ++i) {
        triVerts[i][0] = addPos(mesh->geom[i].v0);
        triVerts[i][1] = addPos(mesh->geom[i].v1);
        triVerts[i][2] = addPos(mesh->geom[i].v2);
    }

    const size_t nV = weldedPos.size();
    std::vector<Normal3f> nAccum(nV, Normal3f(0.0f));
    std::vector<Vec3f> tAccum(nV, Vec3f(0.0f));
    std::vector<Vec3f> bAccum(nV, Vec3f(0.0f));

    std::vector<std::array<Normal3f, 3>> origNormals(nTris);
    std::vector<uint8_t> vertHadHardEdge(nV, 0u);
    std::vector<Normal3f> vertFirstN(nV, Normal3f(0.0f));
    std::vector<uint8_t> vertSeenN(nV, 0u);

    for (size_t i = 0u; i < nTris; ++i) {
        const TriGeom& tg = mesh->geom[i];
        const TriShading& ts = mesh->shading[i];
        Normal3f gn = ts.geomNormal;
        float area2 = 1.0f;
        ComputeTriangleGeomNormal(tg.v0, tg.v1, tg.v2, &gn, &area2);

        const Normal3f cn[3] = {SafeNormalize(ts.n0, gn), SafeNormalize(ts.n1, gn),
                                SafeNormalize(ts.n2, gn)};
        origNormals[i] = {cn[0], cn[1], cn[2]};

        Vec3f triT = Frame::FromZ(gn).x;
        float triSign = 1.0f;
        if (opts.isVector && !opts.vectorObjectSpace) {
            Vec3f e1 = tg.v1 - tg.v0;
            Vec3f e2 = tg.v2 - tg.v0;
            Vec2f duv1 = ts.uv1 - ts.uv0;
            Vec2f duv2 = ts.uv2 - ts.uv0;
            float det = duv1.x * duv2.y - duv2.x * duv1.y;
            if (std::fabs(det) > 1e-10f) {
                float invDet = 1.0f / det;
                Vec3f rawT = (e1 * duv2.y - e2 * duv1.y) * invDet;
                Vec3f rawB = (e2 * duv1.x - e1 * duv2.x) * invDet;
                triT = SafeNormalize(rawT - Dot(rawT, gn) * Vec3f(gn), triT);
                triSign = (Dot(Cross(gn, triT), rawB) < 0.0f) ? -1.0f : 1.0f;
            }
        }

        const bool triHasTangents =
            hasExtra && ((mesh->vertexExtra[i].extraFlags & kTriExtraTangents) != 0u);

        for (uint32_t c = 0u; c < 3u; ++c) {
            uint32_t vi = triVerts[i][c];
            nAccum[vi] += cn[c];
            if (vertSeenN[vi] == 0u) {
                vertFirstN[vi] = cn[c];
                vertSeenN[vi] = 1u;
            } else if (Dot(vertFirstN[vi], cn[c]) < 0.95f) {
                vertHadHardEdge[vi] = 1u;
            }
            if (opts.isVector && !opts.vectorObjectSpace) {
                Vec3f tDir = triT;
                float tSign = triSign;
                if (triHasTangents) {
                    const Vec4f& vt = (c == 0u) ? mesh->vertexExtra[i].tangent0
                                                : ((c == 1u) ? mesh->vertexExtra[i].tangent1
                                                             : mesh->vertexExtra[i].tangent2);
                    tDir = SafeNormalize(Vec3f(vt.x, vt.y, vt.z), triT);
                    tSign = (vt.w < 0.0f) ? -1.0f : 1.0f;
                }
                tDir = SafeNormalize(tDir - Dot(tDir, cn[c]) * Vec3f(cn[c]), Frame::FromZ(cn[c]).x);
                Vec3f bDir = tSign * Cross(cn[c], tDir);
                tAccum[vi] += tDir;
                bAccum[vi] += bDir;
            }
        }
    }

    std::vector<Normal3f> weldN(nV, Normal3f(0.0f, 1.0f, 0.0f));
    std::vector<Vec3f> weldT(nV, Vec3f(1.0f, 0.0f, 0.0f));
    std::vector<Vec3f> weldB(nV, Vec3f(0.0f, 0.0f, 1.0f));
    for (size_t vi = 0u; vi < nV; ++vi) {
        weldN[vi] = SafeNormalize(nAccum[vi], Normal3f(0.0f, 1.0f, 0.0f));
        if (opts.isVector && !opts.vectorObjectSpace) {
            Vec3f tOrtho = tAccum[vi] - Dot(tAccum[vi], weldN[vi]) * Vec3f(weldN[vi]);
            weldT[vi] = SafeNormalize(tOrtho, Frame::FromZ(weldN[vi]).x);
            Vec3f bRef = Cross(weldN[vi], weldT[vi]);
            float sign = (Dot(bRef, bAccum[vi]) < 0.0f) ? -1.0f : 1.0f;
            weldB[vi] = sign * bRef;
        }
    }

    std::vector<Vec3f> dispAccum(nV, Vec3f(0.0f));
    std::vector<uint32_t> dispCount(nV, 0u);

    for (size_t i = 0u; i < nTris; ++i) {
        const TriGeom& tg = mesh->geom[i];
        const TriShading& ts = mesh->shading[i];
        const Point3f verts[3] = {Point3f(tg.v0), Point3f(tg.v1), Point3f(tg.v2)};
        const Normal3f cNorms[3] = {origNormals[i][0], origNormals[i][1], origNormals[i][2]};
        const Vec2f uvs[3] = {ts.uv0, ts.uv1, ts.uv2};
        for (uint32_t c = 0u; c < 3u; ++c) {
            uint32_t vi = triVerts[i][c];
            Vec4f s = sampleCorner(ts.matId, verts[c], ts.geomNormal, cNorms[c], uvs[c]);
            Vec3f d(0.0f);
            if (!opts.isVector) {
                d = Vec3f(weldN[vi]) * ((s.x - opts.midlevel) * opts.scale);
            } else if (opts.vectorObjectSpace) {
                d = Vec3f(s.x - opts.midlevel, s.y - opts.midlevel, s.z - opts.midlevel) *
                    opts.scale;
            } else {
                float rx = (s.x - opts.midlevel) * opts.scale;
                float ry = (s.y - opts.midlevel) * opts.scale;
                float rz = (s.z - opts.midlevel) * opts.scale;
                d = weldT[vi] * rx + weldB[vi] * ry + Vec3f(weldN[vi]) * rz;
            }
            dispAccum[vi] += d;
            ++dispCount[vi];
        }
    }

    for (size_t vi = 0u; vi < nV; ++vi) {
        if (dispCount[vi] > 0u) {
            weldedPos[vi] += dispAccum[vi] / static_cast<float>(dispCount[vi]);
        }
    }

    for (size_t i = 0u; i < nTris; ++i) {
        mesh->geom[i].v0 = weldedPos[triVerts[i][0]];
        mesh->geom[i].v1 = weldedPos[triVerts[i][1]];
        mesh->geom[i].v2 = weldedPos[triVerts[i][2]];
    }

    if (opts.recomputeNormals) {
        std::vector<Normal3f> faceNormals(nTris, Normal3f(0.0f, 1.0f, 0.0f));
        std::vector<float> faceArea2(nTris, 0.0f);
        std::vector<Normal3f> smoothAcc(nV, Normal3f(0.0f));
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> vertInc(nV);

        for (size_t i = 0u; i < nTris; ++i) {
            Normal3f fn = mesh->shading[i].geomNormal;
            float a2 = 0.0f;
            if (ComputeTriangleGeomNormal(mesh->geom[i].v0, mesh->geom[i].v1, mesh->geom[i].v2, &fn,
                                          &a2)) {
                faceNormals[i] = fn;
                faceArea2[i] = a2;
                mesh->shading[i].geomNormal = fn;
                for (uint32_t c = 0u; c < 3u; ++c) {
                    uint32_t vi = triVerts[i][c];
                    smoothAcc[vi] += fn * a2;
                    if (vertHadHardEdge[vi] != 0u) {
                        vertInc[vi].emplace_back(static_cast<uint32_t>(i), c);
                    }
                }
            }
        }

        std::vector<Normal3f> newSmoothN(nV, Normal3f(0.0f, 1.0f, 0.0f));
        for (size_t vi = 0u; vi < nV; ++vi) {
            newSmoothN[vi] = SafeNormalize(smoothAcc[vi], weldN[vi]);
        }

        for (size_t i = 0u; i < nTris; ++i) {
            Normal3f outN[3]{};
            for (uint32_t c = 0u; c < 3u; ++c) {
                uint32_t vi = triVerts[i][c];
                if (vertHadHardEdge[vi] == 0u) {
                    outN[c] = newSmoothN[vi];
                } else {
                    Normal3f acc(0.0f);
                    const Normal3f& refOrig = origNormals[i][c];
                    for (const auto& pair : vertInc[vi]) {
                        if (Dot(origNormals[pair.first][pair.second], refOrig) >= 0.95f) {
                            acc +=
                                faceNormals[pair.first] * std::max(faceArea2[pair.first], 1e-10f);
                        }
                    }
                    outN[c] = SafeNormalize(acc, faceNormals[i]);
                }
            }
            mesh->shading[i].n0 = outN[0];
            mesh->shading[i].n1 = outN[1];
            mesh->shading[i].n2 = outN[2];

            if (hasExtra && ((mesh->vertexExtra[i].extraFlags & kTriExtraTangents) != 0u)) {
                mesh->vertexExtra[i].tangent0 =
                    OrthonormalizeTangent(mesh->vertexExtra[i].tangent0, outN[0]);
                mesh->vertexExtra[i].tangent1 =
                    OrthonormalizeTangent(mesh->vertexExtra[i].tangent1, outN[1]);
                mesh->vertexExtra[i].tangent2 =
                    OrthonormalizeTangent(mesh->vertexExtra[i].tangent2, outN[2]);
            }
        }
    }
}

void DisplaceMesh(HostTriangleMesh* mesh, const HostTexture& map, const DisplacementOptions& opts,
                  const std::vector<HostTexture>* allTextures) {
    if (mesh == nullptr || mesh->geom.empty() || !map.Valid()) return;
    DisplaceMeshImpl(
        mesh, opts,
        [&](uint32_t, const Point3f&, const Normal3f&, const Normal3f&, const Vec2f& uv) -> Vec4f {
            if (allTextures != nullptr && map.udim.Active()) {
                Vec2f tileUv = uv;
                const int32_t tileId = ResolveUdimTile(map.udim, &tileUv);
                const Vec4f midFallback{opts.midlevel, opts.midlevel, opts.midlevel, 1.0f};
                return (tileId >= 0)
                           ? SampleSceneTextureBilinear(*allTextures, tileId, tileUv, midFallback)
                           : midFallback;
            }
            return SampleHostTextureBilinear(map, uv);
        });
}

void DisplaceMeshProcedural(HostTriangleMesh* mesh, const SceneData& scene,
                            const DisplacementParams& params, uint32_t matIdFilter) {
    if (mesh == nullptr || mesh->geom.empty()) return;
    CompiledProceduralGraphs compiled;
    if (!CompileProceduralSceneGraphs(scene, &compiled, nullptr, true) ||
        !compiled.hasAnyProcedural) {
        return;
    }
    const Vec4f noDisp(params.midlevel, params.midlevel, params.midlevel, 1.0f);
    DisplaceMeshImpl(mesh, params,
                     [&](uint32_t matId, const Point3f& p, const Normal3f& ng, const Normal3f& ns,
                         const Vec2f& uv) -> Vec4f {
                         if (matIdFilter != 0xFFFFFFFFu && matId != matIdFilter) return noDisp;
                         ProceduralEvalHostContext ctx;
                         ctx.pref = p;
                         ctx.worldPos = p;
                         ctx.ng = ng;
                         ctx.ns = ns;
                         ctx.wo = Vec3f(ng);
                         ctx.uv = uv;
                         Vec4f val;
                         if (!EvalHostProceduralChannel(compiled, scene.textures, matId,
                                                        ProceduralChannel::kDisplacement, ctx,
                                                        &val)) {
                             return noDisp;
                         }
                         return val;
                     });
}

} // namespace pbrt
