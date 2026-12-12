#pragma once

#include "accel/embree_bvh_builder.hpp"
#include "scene/texture.hpp"

#include <cstdint>
#include <vector>

namespace pbrt {

struct SceneData;

enum class SubdivScheme : uint8_t {
    kNone = 0,
    kLoop = 1,
    kCatmullClark = 2,
};

enum class SubdivBoundaryRule : uint8_t {
    kNone = 0,
    kEdgeOnly = 1,
    kEdgeAndCorner = 2,
};

enum class FaceVaryingRule : uint8_t {
    kAll = 0,
    kCornersOnly = 1,
    kCornersPlus1 = 2,
    kBoundaries = 3,
    kNone = 4,
};

struct SubdivCreaseEdge {
    uint32_t v0 = 0u;
    uint32_t v1 = 0u;
    float sharpness = 0.0f;
};

struct SubdivCornerVertex {
    uint32_t vertexIdx = 0u;
    float sharpness = 0.0f;
};

struct AdaptiveSubdivParams {
    bool enabled = false;
    Point3f cameraPos{0.0f, 0.0f, 0.0f};
    float fovYDeg = 45.0f;
    uint32_t viewportHeight = 600u;
    float targetEdgePixels = 4.0f;
    uint32_t maxLevels = 4u;
};

struct SubdivOptions {
    SubdivScheme scheme = SubdivScheme::kCatmullClark;
    uint32_t levels = 1u;
    SubdivBoundaryRule boundaryRule = SubdivBoundaryRule::kEdgeAndCorner;
    FaceVaryingRule fvRule = FaceVaryingRule::kCornersPlus1;
    AdaptiveSubdivParams adaptive{};
    bool preserveHardEdges = true;
};

struct HostPolyMesh {
    std::vector<Point3f> positions;
    std::vector<uint32_t> faceVertexCounts;
    std::vector<uint32_t> faceVertexIndices;

    std::vector<Vec2f> fvUvs;
    std::vector<Vec2f> fvUv1s;
    std::vector<Normal3f> fvNormals;
    std::vector<Vec4f> fvTangents;
    std::vector<uint32_t> fvVcolPacked;

    std::vector<uint32_t> faceMatIds;
    std::vector<uint32_t> faceFlags;
    std::vector<uint32_t> faceObjectIds;
    std::vector<int32_t> faceLightIds;

    std::vector<SubdivCreaseEdge> creases;
    std::vector<SubdivCornerVertex> corners;
};

struct DisplacementOptions {
    float scale = 1.0f;
    float midlevel = 0.5f;
    bool isVector = false;
    bool vectorObjectSpace = false;
    bool recomputeNormals = true;
};

using DisplacementParams = DisplacementOptions;

HostPolyMesh BuildPolyMeshFromTriangles(const HostTriangleMesh& in);

HostPolyMesh SubdivideCatmullClarkPolyMesh(const HostPolyMesh& in, const SubdivOptions& opts);

HostPolyMesh SubdivideLoopPolyMesh(const HostPolyMesh& in, const SubdivOptions& opts);

HostTriangleMesh TriangulatePolyMesh(const HostPolyMesh& poly, bool preserveHardEdges = true);

HostTriangleMesh SubdivideMeshAdaptive(const HostPolyMesh& in, const SubdivOptions& opts);
HostTriangleMesh SubdivideMeshAdaptive(const HostTriangleMesh& in, const SubdivOptions& opts);

HostTriangleMesh SubdivideMesh(const HostTriangleMesh& in, const SubdivOptions& opts);

Vec4f SampleHostTextureBilinear(const HostTexture& tex, const Vec2f& uv);

void DisplaceMesh(HostTriangleMesh* mesh, const HostTexture& map, const DisplacementOptions& opts,
                  const std::vector<HostTexture>* allTextures = nullptr);

void DisplaceMeshProcedural(HostTriangleMesh* mesh, const SceneData& scene,
                            const DisplacementParams& params, uint32_t matIdFilter = 0xFFFFFFFFu);

inline void DisplaceMeshProcedural(HostTriangleMesh& mesh, const SceneData& scene, uint32_t matId,
                                   const DisplacementParams& params) {
    DisplaceMeshProcedural(&mesh, scene, params, matId);
}

} // namespace pbrt
