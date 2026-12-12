#include "scene/loaders/stl_loader.hpp"

#include "core/io_utils.hpp"
#include "materials/material.cuh"
#include "scene/scene_geometry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace pbrt {
namespace {

inline uint32_t ReadLeU32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(uint32_t));
    return v;
}

inline Vec3f ReadLeVec3f(const uint8_t* p) {
    float f[3] = {0.0f, 0.0f, 0.0f};
    std::memcpy(f, p, sizeof(f));
    return Vec3f(f[0], f[1], f[2]);
}

inline bool IsFiniteVec3(const Vec3f& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline bool StartsWithAsciiCI(std::string_view sv, std::string_view prefix) {
    if (sv.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        char a = sv[i];
        char b = prefix[i];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
        if (a != b) return false;
    }
    return sv.size() == prefix.size() || sv[prefix.size()] == ' ' || sv[prefix.size()] == '\t';
}

inline std::string_view TrimView(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n'))
        ++b;
    size_t e = sv.size();
    while (e > b &&
           (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n'))
        --e;
    return sv.substr(b, e - b);
}

bool ParseThreeFloats(std::string_view sv, Vec3f* outVec) {
    std::string buf(sv);
    const char* p = buf.c_str();
    char* end = nullptr;
    float vals[3] = {0.0f, 0.0f, 0.0f};
    for (float& val : vals) {
        while (*p == ' ' || *p == '\t')
            ++p;
        if (*p == '\0') return false;
        val = std::strtof(p, &end);
        if (end == p || !std::isfinite(val)) return false;
        p = end;
    }
    *outVec = Vec3f(vals[0], vals[1], vals[2]);
    return true;
}

bool AppendStlTriangle(SceneData& scene, const Point3f& v0, const Point3f& v1, const Point3f& v2,
                       const Vec3f& storedNormal, uint32_t matId) {
    if (!IsFiniteVec3(Vec3f(v0.x, v0.y, v0.z)) || !IsFiniteVec3(Vec3f(v1.x, v1.y, v1.z)) ||
        !IsFiniteVec3(Vec3f(v2.x, v2.y, v2.z))) {
        return false;
    }
    Vec3f geomN(0.0f);
    if (!ComputeTriangleGeomNormal(v0, v1, v2, &geomN)) return false;

    Vec3f n = geomN;
    if (IsFiniteVec3(storedNormal) && LengthSquared(storedNormal) > 1e-8f) {
        n = Normalize(storedNormal);
    }

    AddTriangle(scene, v0, v1, v2, Normal3f(n), Normal3f(n), Normal3f(n), Vec2f(0.0f), Vec2f(0.0f),
                Vec2f(0.0f), matId);
    return true;
}

struct StlTri {
    Point3f v[3];
    Vec3f n = Vec3f(0.0f);
};

} // namespace

bool LoadStlScene(const std::string& path, SceneData* out) {
    if (!out) return false;

    std::vector<uint8_t> bytes;
    if (!ReadBinaryFile(path, &bytes) || bytes.empty()) return false;

    std::vector<StlTri> parsedTris;

    // Distinguish binary STL from ASCII STL using exact file length (84 + 50 * triCount)
    // first, since valid binary STLs commonly contain "solid ..." in their 80-byte header.
    bool isBinary = false;
    uint32_t binaryTriCount = 0;
    if (bytes.size() >= 84) {
        binaryTriCount = ReadLeU32(bytes.data() + 80);
        const uint64_t expectedBytes = 84ull + 50ull * static_cast<uint64_t>(binaryTriCount);
        if (binaryTriCount > 0u && static_cast<uint64_t>(bytes.size()) == expectedBytes) {
            isBinary = true;
        } else if (binaryTriCount == 0u && bytes.size() == 84) {
            return false;
        }
    }

    if (isBinary) {
        parsedTris.reserve(binaryTriCount);
        for (uint32_t i = 0; i < binaryTriCount; ++i) {
            const uint8_t* rec = bytes.data() + 84 + static_cast<size_t>(i) * 50u;
            StlTri tri;
            tri.n = ReadLeVec3f(rec + 0);
            const Vec3f p0 = ReadLeVec3f(rec + 12);
            const Vec3f p1 = ReadLeVec3f(rec + 24);
            const Vec3f p2 = ReadLeVec3f(rec + 36);
            tri.v[0] = Point3f(p0.x, p0.y, p0.z);
            tri.v[1] = Point3f(p1.x, p1.y, p1.z);
            tri.v[2] = Point3f(p2.x, p2.y, p2.z);
            parsedTris.push_back(tri);
        }
    } else {
        std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        Vec3f curNormal(0.0f);
        std::vector<Point3f> facetVerts;
        facetVerts.reserve(4);

        auto flushFacet = [&]() {
            if (facetVerts.size() >= 3) {
                for (size_t k = 1; k + 1 < facetVerts.size(); ++k) {
                    StlTri tri;
                    tri.v[0] = facetVerts[0];
                    tri.v[1] = facetVerts[k];
                    tri.v[2] = facetVerts[k + 1];
                    tri.n = curNormal;
                    parsedTris.push_back(tri);
                }
            }
            facetVerts.clear();
            curNormal = Vec3f(0.0f);
        };

        size_t pos = 0;
        while (pos < text.size()) {
            size_t eol = text.find('\n', pos);
            if (eol == std::string_view::npos) eol = text.size();
            std::string_view line = TrimView(text.substr(pos, eol - pos));
            pos = (eol < text.size()) ? (eol + 1) : text.size();

            if (line.empty()) continue;
            if (StartsWithAsciiCI(line, "vertex")) {
                Vec3f v(0.0f);
                if (ParseThreeFloats(TrimView(line.substr(6)), &v)) {
                    facetVerts.emplace_back(v.x, v.y, v.z);
                }
            } else if (StartsWithAsciiCI(line, "facet")) {
                flushFacet();
                std::string_view rest = TrimView(line.substr(5));
                if (StartsWithAsciiCI(rest, "normal")) {
                    Vec3f n(0.0f);
                    if (ParseThreeFloats(TrimView(rest.substr(6)), &n)) {
                        curNormal = n;
                    }
                }
            } else if (StartsWithAsciiCI(line, "endfacet") || StartsWithAsciiCI(line, "endsolid")) {
                flushFacet();
            }
        }
        flushFacet();
    }

    if (parsedTris.empty()) return false;

    const uint32_t matId = static_cast<uint32_t>(out->materials.size());
    size_t added = 0;
    for (const StlTri& tri : parsedTris) {
        if (AppendStlTriangle(*out, tri.v[0], tri.v[1], tri.v[2], tri.n, matId)) {
            ++added;
        }
    }
    if (added == 0) return false;

    out->AddMaterial(MakePrincipledMaterial(Vec3f(0.75f, 0.72f, 0.68f), 0.1f, 0.35f));
    return true;
}

} // namespace pbrt
