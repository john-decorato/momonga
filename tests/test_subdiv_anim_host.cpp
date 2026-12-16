#include "test_harness.hpp"

#include "core/math.cuh"
#include "core/quaternion.cuh"
#include "display/image_io.hpp"
#include "materials/material.cuh"
#include "scene/animation.hpp"
#include "scene/builtin_scenes.hpp"
#include "scene/dds_loader.hpp"
#include "scene/loaders/gltf_loader.hpp"
#include "scene/loaders/mtlx_loader.hpp"
#include "scene/loaders/obj_loader.hpp"
#include "scene/loaders/pbrt_loader.hpp"
#include "scene/loaders/ply_loader.hpp"
#include "scene/loaders/usd_loader.hpp"
#include "scene/scene_geometry.hpp"
#include "scene/scene_loader.hpp"
#include "scene/subdiv_displace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace pbrt_tests {

using namespace pbrt;

bool TestP31SubdivDisplaceAndLoadersOracle() {
    auto makeUnitCubePoly = [](float creaseSharpness) -> HostPolyMesh {
        HostPolyMesh cube;
        cube.positions = {
            {-1.0f, -1.0f, -1.0f}, {1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, -1.0f}, {-1.0f, 1.0f, -1.0f},
            {-1.0f, -1.0f, 1.0f},  {1.0f, -1.0f, 1.0f},  {1.0f, 1.0f, 1.0f},  {-1.0f, 1.0f, 1.0f},
        };
        cube.faceVertexCounts = {4u, 4u, 4u, 4u, 4u, 4u};
        cube.faceVertexIndices = {
            4u, 5u, 6u, 7u, 1u, 0u, 3u, 2u, 5u, 1u, 2u, 6u,
            0u, 4u, 7u, 3u, 7u, 6u, 2u, 3u, 0u, 1u, 5u, 4u,
        };
        cube.faceMatIds = {0u, 0u, 0u, 0u, 0u, 0u};
        if (creaseSharpness > 0.0f) {
            const uint32_t edges[12][2] = {
                {0u, 1u}, {1u, 2u}, {2u, 3u}, {3u, 0u}, {4u, 5u}, {5u, 6u},
                {6u, 7u}, {7u, 4u}, {0u, 4u}, {1u, 5u}, {2u, 6u}, {3u, 7u},
            };
            for (const auto& e : edges) {
                cube.creases.push_back({e[0], e[1], creaseSharpness});
            }
        }
        return cube;
    };

    auto maxCornerRadius = [](const HostPolyMesh& pm) -> float {
        float r = 0.0f;
        for (size_t i = 0u; i < std::min<size_t>(8u, pm.positions.size()); ++i) {
            r = std::max(r, Distance(pm.positions[i], Point3f(0.0f)));
        }
        return r;
    };

    SubdivOptions ccOpts;
    ccOpts.scheme = SubdivScheme::kCatmullClark;
    ccOpts.levels = 2u;
    ccOpts.preserveHardEdges = true;

    HostPolyMesh ccSmooth = SubdivideCatmullClarkPolyMesh(makeUnitCubePoly(0.0f), ccOpts);
    HostPolyMesh ccSemi = SubdivideCatmullClarkPolyMesh(makeUnitCubePoly(1.5f), ccOpts);
    HostPolyMesh ccSharp = SubdivideCatmullClarkPolyMesh(makeUnitCubePoly(10.0f), ccOpts);

    const float rSmooth = maxCornerRadius(ccSmooth);
    const float rSemi = maxCornerRadius(ccSemi);
    const float rSharp = maxCornerRadius(ccSharp);
    const float kCubeCornerR = std::sqrt(3.0f);
    TEST_ASSERT(ccSmooth.faceVertexCounts.size() == 96u,
                "Expected 6 * 4^2 = 96 quads after 2 levels of Catmull-Clark on cube");
    TEST_ASSERT(rSmooth < 1.35f, "Smooth Catmull-Clark cube corners did not shrink inward");
    TEST_ASSERT(std::fabs(rSharp - kCubeCornerR) < 1e-4f,
                "Sharp Catmull-Clark cube (sharpness=10) did not preserve exact corners");
    TEST_ASSERT(rSemi > rSmooth + 0.05f && rSemi < rSharp - 0.05f,
                "Semi-sharp Catmull-Clark cube (sharpness=1.5) not strictly between smooth and "
                "sharp");

    HostTriangleMesh ccSharpTri = TriangulatePolyMesh(ccSharp, true);
    TEST_ASSERT(ccSharpTri.geom.size() == 192u, "Expected 192 triangles for sharp CC cube");
    for (const TriShading& ts : ccSharpTri.shading) {
        TEST_ASSERT(Dot(ts.n0, ts.geomNormal) > 0.999f && Dot(ts.n1, ts.geomNormal) > 0.999f &&
                        Dot(ts.n2, ts.geomNormal) > 0.999f,
                    "Sharp Catmull-Clark cube lost crisp 90-degree face normals");
    }

    HostPolyMesh bndQuad;
    bndQuad.positions = {
        {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}};
    bndQuad.faceVertexCounts = {4u};
    bndQuad.faceVertexIndices = {0u, 1u, 2u, 3u};
    SubdivOptions bndPinOpts = ccOpts;
    bndPinOpts.levels = 1u;
    bndPinOpts.boundaryRule = SubdivBoundaryRule::kEdgeAndCorner;
    HostPolyMesh pinnedQuad = SubdivideCatmullClarkPolyMesh(bndQuad, bndPinOpts);
    SubdivOptions bndSmoothOpts = bndPinOpts;
    bndSmoothOpts.boundaryRule = SubdivBoundaryRule::kEdgeOnly;
    HostPolyMesh roundedQuad = SubdivideCatmullClarkPolyMesh(bndQuad, bndSmoothOpts);
    TEST_ASSERT(Length(pinnedQuad.positions[0] - Point3f(0.0f, 0.0f, 0.0f)) < 1e-5f,
                "kEdgeAndCorner did not pin quad corner");
    TEST_ASSERT(Length(roundedQuad.positions[0] - Point3f(0.0f, 0.0f, 0.0f)) > 0.1f,
                "kEdgeOnly did not round quad corner");

    SceneData attrScene;
    GpuMaterial emMat = MakeMatteMaterial(Vec3f(0.2f));
    emMat.flags |= kMatFlagHasExt | kMatFlagAlphaMask;
    attrScene.materials.push_back(emMat);
    GpuMaterialExt emExt{};
    InitDefaultMaterialExt(&emExt);
    emExt.emissionColor = Vec3f(10.0f, 8.0f, 6.0f);
    emExt.emissionScale = 1.0f;
    attrScene.materialExt.push_back(emExt);

    auto pushAttrTri = [&](const Point3f& a, const Point3f& b, const Point3f& c, const Vec2f& ua,
                           const Vec2f& ub, const Vec2f& uc, uint32_t vcol) {
        TriGeom tg{};
        tg.v0 = a;
        tg.v1 = b;
        tg.v2 = c;
        tg.origTriIdx = static_cast<uint32_t>(attrScene.mesh.geom.size());
        tg.flags = kTriFlagAlphaMask;
        attrScene.mesh.geom.push_back(tg);

        TriShading ts{};
        ts.n0 = Normal3f(0.0f, 1.0f, 0.0f);
        ts.n1 = Normal3f(0.0f, 1.0f, 0.0f);
        ts.n2 = Normal3f(0.0f, 1.0f, 0.0f);
        ts.geomNormal = Normal3f(0.0f, 1.0f, 0.0f);
        ts.uv0 = ua;
        ts.uv1 = ub;
        ts.uv2 = uc;
        ts.matId = 0u;
        ts.objectId = 42u;
        ts.lightId = -1;
        attrScene.mesh.shading.push_back(ts);

        TriVertexExtra ve{};
        ve.tangent0 = {1.0f, 0.0f, 0.0f, -1.0f};
        ve.tangent1 = {1.0f, 0.0f, 0.0f, -1.0f};
        ve.tangent2 = {1.0f, 0.0f, 0.0f, -1.0f};
        ve.uv1_0 = {0.25f, 0.75f};
        ve.uv1_1 = {0.25f, 0.75f};
        ve.uv1_2 = {0.25f, 0.75f};
        ve.vcol0 = vcol;
        ve.vcol1 = vcol;
        ve.vcol2 = vcol;
        ve.extraFlags = kTriExtraTangents | kTriExtraUv1 | kTriExtraVcol;
        attrScene.mesh.vertexExtra.push_back(ve);
    };
    pushAttrTri({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 1.0f}, {0.0f, 0.0f},
                {0.2f, 0.0f}, {0.2f, 0.2f}, 0xFF204080u);
    pushAttrTri({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.8f, 0.8f},
                {1.0f, 0.8f}, {1.0f, 1.0f}, 0xFF804020u);

    for (SubdivScheme sc : {SubdivScheme::kLoop, SubdivScheme::kCatmullClark}) {
        SubdivOptions aOpts;
        aOpts.scheme = sc;
        aOpts.levels = (sc == SubdivScheme::kLoop) ? 2u : 1u;
        aOpts.boundaryRule = SubdivBoundaryRule::kEdgeAndCorner;
        SceneData testSc = attrScene;
        testSc.mesh = SubdivideMesh(attrScene.mesh, aOpts);
        TEST_ASSERT(testSc.mesh.geom.size() >= 12u, "Subdivision produced too few child tris");
        TEST_ASSERT(testSc.mesh.vertexExtra.size() == testSc.mesh.geom.size(),
                    "TriVertexExtra was not preserved through subdivision");

        uint32_t lowIslandCount = 0u;
        uint32_t highIslandCount = 0u;
        for (size_t i = 0u; i < testSc.mesh.geom.size(); ++i) {
            TEST_ASSERT((testSc.mesh.geom[i].flags & kTriFlagAlphaMask) != 0u,
                        "kTriFlagAlphaMask lost during subdivision");
            TEST_ASSERT(testSc.mesh.shading[i].objectId == 42u,
                        "TriShading::objectId lost during subdivision");
            TEST_ASSERT(testSc.mesh.shading[i].lightId == -1,
                        "TriangulatePolyMesh must reset lightId to -1");
            const TriVertexExtra& ve = testSc.mesh.vertexExtra[i];
            TEST_ASSERT(ve.extraFlags == (kTriExtraTangents | kTriExtraUv1 | kTriExtraVcol),
                        "TriVertexExtra::extraFlags lost during subdivision");
            TEST_ASSERT(ve.tangent0.w < 0.0f && ve.tangent1.w < 0.0f && ve.tangent2.w < 0.0f,
                        "Tangent handedness lost during subdivision");
            TEST_ASSERT(std::fabs(ve.uv1_0.x - 0.25f) < 1e-4f &&
                            std::fabs(ve.uv1_0.y - 0.75f) < 1e-4f,
                        "UV1 stream corrupted during subdivision");
            TEST_ASSERT(ve.vcol0 != 0xFFFFFFFFu, "Vertex color lost during subdivision");

            const TriShading& ts = testSc.mesh.shading[i];
            float uMin = std::min({ts.uv0.x, ts.uv1.x, ts.uv2.x});
            float uMax = std::max({ts.uv0.x, ts.uv1.x, ts.uv2.x});
            if (uMax <= 0.25f) {
                ++lowIslandCount;
            } else if (uMin >= 0.75f) {
                ++highIslandCount;
            } else {
                TEST_ASSERT(false, "Split UV seam collapsed across shared edge during subdivision");
            }
        }
        TEST_ASSERT(lowIslandCount > 0u && highIslandCount > 0u,
                    "Both split UV islands must be present after subdivision");

        RefreshSceneAreaLights(&testSc);
        TEST_ASSERT(testSc.areaLights.size() == testSc.mesh.geom.size(),
                    "RefreshSceneAreaLights did not emit 1-to-1 area lights for emissive mesh");
        float totalArea = 0.0f;
        for (size_t i = 0u; i < testSc.mesh.geom.size(); ++i) {
            TEST_ASSERT(testSc.mesh.shading[i].lightId == static_cast<int32_t>(i),
                        "Refreshed area lightId not unique 1-to-1");
            totalArea += testSc.areaLights[i].area;
        }
        TEST_ASSERT(std::fabs(totalArea - 1.0f) < 1e-3f,
                    "Refreshed emissive subdivided quad area did not match original 1.0 area");
    }

    const std::string tmpExrPath =
        (std::filesystem::temp_directory_path() / "test_p31_hdr_disp.exr").string();
    TempFileGuard exrGuard(tmpExrPath);
    {
        std::vector<float> exrRgb(4u * 4u * 3u, 0.0f);
        for (uint32_t y = 0u; y < 4u; ++y) {
            for (uint32_t x = 0u; x < 4u; ++x) {
                float v = (x < 2u) ? -0.75f : 2.25f;
                size_t idx = (static_cast<size_t>(y) * 4u + x) * 3u;
                exrRgb[idx + 0u] = v;
                exrRgb[idx + 1u] = v;
                exrRgb[idx + 2u] = v;
            }
        }
        TEST_ASSERT(SaveEXR(tmpExrPath, 4u, 4u, exrRgb.data()), "SaveEXR failed for HDR disp test");
    }

    HostTexture exrTex;
    TEST_ASSERT(LoadTextureFromFile(tmpExrPath, false, &exrTex),
                "LoadTextureFromFile failed to load HDR EXR");
    TEST_ASSERT(exrTex.isHDR && exrTex.HasRgbaLinear() && exrTex.width == 4u && exrTex.height == 4u,
                "Loaded EXR metadata invalid");
    TEST_ASSERT(std::fabs(exrTex.FetchLinearTexel(0u, 0u).x - (-0.75f)) < 1e-3f,
                "HDR EXR negative value not preserved");
    TEST_ASSERT(std::fabs(exrTex.FetchLinearTexel(3u, 3u).x - 2.25f) < 1e-3f,
                "HDR EXR >1.0 value not preserved");

    SceneData matBndScene;
    matBndScene.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.2f, 0.2f)));
    matBndScene.materials.push_back(MakeMatteMaterial(Vec3f(0.2f, 0.2f, 0.8f)));
    AddTriangle(matBndScene, {-1.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f},
                {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f},
                {0.5f, 1.0f}, {0.5f, 0.0f}, 0u);
    AddTriangle(matBndScene, {-1.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f},
                {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f},
                {0.5f, 0.0f}, {0.0f, 0.0f}, 0u);
    AddTriangle(matBndScene, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f},
                {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.5f, 1.0f},
                {1.0f, 1.0f}, {1.0f, 0.0f}, 1u);
    AddTriangle(matBndScene, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
                {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.5f, 1.0f},
                {1.0f, 0.0f}, {0.5f, 0.0f}, 1u);

    SubdivOptions planeSubOpts;
    planeSubOpts.scheme = SubdivScheme::kLoop;
    planeSubOpts.levels = 2u;
    matBndScene.mesh = SubdivideMesh(matBndScene.mesh, planeSubOpts);

    DisplacementOptions hdrDispOpts;
    hdrDispOpts.scale = 0.5f;
    hdrDispOpts.midlevel = 0.0f;
    hdrDispOpts.isVector = false;
    hdrDispOpts.recomputeNormals = true;
    DisplaceMesh(&matBndScene.mesh, exrTex, hdrDispOpts);

    float minDispY = 1e9f;
    float maxDispY = -1e9f;
    std::vector<Point3f> seamMat0;
    std::vector<Point3f> seamMat1;
    for (size_t i = 0u; i < matBndScene.mesh.geom.size(); ++i) {
        const TriGeom& tg = matBndScene.mesh.geom[i];
        const uint32_t mid = matBndScene.mesh.shading[i].matId;
        for (const Point3f& p : {tg.v0, tg.v1, tg.v2}) {
            minDispY = std::min(minDispY, p.y);
            maxDispY = std::max(maxDispY, p.y);
            if (std::fabs(p.x) < 1e-4f) {
                if (mid == 0u) seamMat0.push_back(p);
                if (mid == 1u) seamMat1.push_back(p);
            }
        }
    }
    TEST_ASSERT(minDispY < -0.25f && maxDispY > 0.9f,
                "HDR EXR displacement did not produce both negative and >1.0 displacements");
    TEST_ASSERT(!seamMat0.empty() && !seamMat1.empty(), "Missing material boundary vertices");
    float maxSeamGap = 0.0f;
    for (const Point3f& p0 : seamMat0) {
        float bestD = 1e9f;
        for (const Point3f& p1 : seamMat1) {
            bestD = std::min(bestD, Length(p0 - p1));
        }
        maxSeamGap = std::max(maxSeamGap, bestD);
    }
    TEST_ASSERT(maxSeamGap < 1e-6f, "Material-boundary displacement cracked along seam");

    auto buildMinimalDdsDx10 = [](uint32_t dxgiFmt, uint32_t w, uint32_t h,
                                  const std::vector<uint8_t>& blockPayload) {
        std::vector<uint8_t> dds(148u + blockPayload.size(), 0u);
        auto writeU32 = [&](size_t off, uint32_t v) { std::memcpy(dds.data() + off, &v, 4u); };
        writeU32(0u, 0x20534444u);
        writeU32(4u, 124u);
        writeU32(8u, 0x00001007u);
        writeU32(12u, h);
        writeU32(16u, w);
        writeU32(76u, 32u);
        writeU32(80u, 0x00000004u);
        writeU32(84u, 0x30315844u);
        writeU32(128u, dxgiFmt);
        writeU32(132u, 3u);
        writeU32(140u, 1u);
        std::memcpy(dds.data() + 148u, blockPayload.data(), blockPayload.size());
        return dds;
    };

    std::vector<uint8_t> bc4Blk(8u, 0u);
    bc4Blk[0] = 204u;
    bc4Blk[1] = 51u;
    bc4Blk[2] = 0x08u;
    std::vector<uint8_t> bc4Dds = buildMinimalDdsDx10(80u, 4u, 4u, bc4Blk);
    HostTexture bc4Tex;
    TEST_ASSERT(LoadDdsFromMemory(bc4Dds.data(), bc4Dds.size(), false, &bc4Tex),
                "Failed to load synthetic BC4 DDS");
    TEST_ASSERT(std::fabs(bc4Tex.FetchLinearTexel(0u, 0u).x - (204.0f / 255.0f)) < 1e-4f &&
                    std::fabs(bc4Tex.FetchLinearTexel(1u, 0u).x - (51.0f / 255.0f)) < 1e-4f,
                "BC4 UNORM CPU decompression mismatch");

    std::vector<uint8_t> bc1Blk = {0x00u, 0xF8u, 0x1Fu, 0x00u, 0x24u, 0x00u, 0x00u, 0x00u};
    std::vector<uint8_t> bc1Dds = buildMinimalDdsDx10(71u, 4u, 4u, bc1Blk);
    HostTexture bc1Tex;
    TEST_ASSERT(LoadDdsFromMemory(bc1Dds.data(), bc1Dds.size(), false, &bc1Tex),
                "Failed to load synthetic BC1 DDS");
    Vec4f bc1P0 = bc1Tex.FetchLinearTexel(0u, 0u);
    Vec4f bc1P1 = bc1Tex.FetchLinearTexel(1u, 0u);
    Vec4f bc1P2 = bc1Tex.FetchLinearTexel(2u, 0u);
    TEST_ASSERT(bc1P0.x > 0.99f && bc1P0.z < 0.01f, "BC1 pixel 0 not red");
    TEST_ASSERT(bc1P1.z > 0.99f && bc1P1.x < 0.01f, "BC1 pixel 1 not blue");
    TEST_ASSERT(std::fabs(bc1P2.x - (2.0f / 3.0f)) < 0.02f &&
                    std::fabs(bc1P2.z - (1.0f / 3.0f)) < 0.02f,
                "BC1 interpolated pixel 2 mismatch");

    uint8_t bc4SnormBlk[8] = {static_cast<uint8_t>(static_cast<int8_t>(127)),
                              static_cast<uint8_t>(static_cast<int8_t>(-127)),
                              0x08u,
                              0u,
                              0u,
                              0u,
                              0u,
                              0u};
    Vec4f snormP0{}, snormP1{};
    TEST_ASSERT(DecodeBCnTexel(81u, bc4SnormBlk, 4u, 4u, 0u, 0u, &snormP0) &&
                    DecodeBCnTexel(81u, bc4SnormBlk, 4u, 4u, 1u, 0u, &snormP1),
                "BC4 SNORM decode failed");
    TEST_ASSERT(std::fabs(snormP0.x - 1.0f) < 1e-4f && std::fabs(snormP1.x + 1.0f) < 1e-4f,
                "BC4 SNORM decoded values mismatch");

    auto writeBits = [](uint8_t* dst, uint32_t& pos, uint32_t val, uint32_t cnt) {
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (((val >> i) & 1u) != 0u) {
                dst[pos >> 3u] |= static_cast<uint8_t>(1u << (pos & 7u));
            }
            ++pos;
        }
    };
    {
        uint8_t bc7Mode3[16]{};
        uint32_t bp = 0u;
        writeBits(bc7Mode3, bp, 8u, 4u);
        writeBits(bc7Mode3, bp, 17u, 6u);
        writeBits(bc7Mode3, bp, 0u, 7u);
        writeBits(bc7Mode3, bp, 0u, 7u);
        writeBits(bc7Mode3, bp, 0u, 7u);
        writeBits(bc7Mode3, bp, 127u, 7u);
        writeBits(bc7Mode3, bp, 0u, 7u);
        writeBits(bc7Mode3, bp, 127u, 7u);
        writeBits(bc7Mode3, bp, 0u, 7u);
        writeBits(bc7Mode3, bp, 0u, 7u);
        for (int i = 0; i < 4; ++i)
            writeBits(bc7Mode3, bp, 0u, 7u);
        writeBits(bc7Mode3, bp, 0u, 1u);
        writeBits(bc7Mode3, bp, 1u, 1u);
        writeBits(bc7Mode3, bp, 0u, 1u);
        writeBits(bc7Mode3, bp, 1u, 1u);
        writeBits(bc7Mode3, bp, 0x3FFFFFFFu, 30u);

        Vec4f p00{}, p10{}, p20{}, p01{};
        TEST_ASSERT(DecodeBCnTexel(98u, bc7Mode3, 4u, 4u, 0u, 0u, &p00) &&
                        DecodeBCnTexel(98u, bc7Mode3, 4u, 4u, 1u, 0u, &p10) &&
                        DecodeBCnTexel(98u, bc7Mode3, 4u, 4u, 2u, 0u, &p20) &&
                        DecodeBCnTexel(98u, bc7Mode3, 4u, 4u, 0u, 1u, &p01),
                    "BC7 Mode 3 multi-subset decode failed");
        TEST_ASSERT(std::fabs(p00.y - (84.0f / 255.0f)) < 0.02f && p00.x < 0.01f && p01.y > 0.99f &&
                        p01.x < 0.01f && p10.x > 0.99f && p10.y < 0.01f &&
                        std::fabs(p20.x - (84.0f / 255.0f)) < 0.02f && p20.y < 0.01f,
                    "BC7 Mode 3 partition 17 / anchor1=2 decoded colors mismatch");

        uint8_t bc7Mode2[16]{};
        bp = 0u;
        writeBits(bc7Mode2, bp, 4u, 3u);
        writeBits(bc7Mode2, bp, 14u, 6u);
        for (int i = 0; i < 6; ++i)
            writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 31u, 5u);
        writeBits(bc7Mode2, bp, 31u, 5u);
        writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 31u, 5u);
        writeBits(bc7Mode2, bp, 31u, 5u);
        writeBits(bc7Mode2, bp, 0u, 29u);
        Vec4f t0{}, t1{}, t2{};
        TEST_ASSERT(DecodeBCnTexel(98u, bc7Mode2, 4u, 4u, 0u, 0u, &t0) &&
                        DecodeBCnTexel(98u, bc7Mode2, 4u, 4u, 3u, 0u, &t1) &&
                        DecodeBCnTexel(98u, bc7Mode2, 4u, 4u, 3u, 3u, &t2),
                    "BC7 Mode 2 3-subset decode failed");
        TEST_ASSERT(t0.y < 0.01f && t0.z < 0.01f && t1.y > 0.99f && t1.z < 0.01f && t2.z > 0.99f &&
                        t2.y < 0.01f,
                    "BC7 Mode 2 3-subset partition 14 mismatch");

        uint8_t bc6hBlk[16]{};
        bp = 0u;
        writeBits(bc6hBlk, bp, 3u, 5u);
        writeBits(bc6hBlk, bp, 600u, 10u);
        writeBits(bc6hBlk, bp, 550u, 10u);
        writeBits(bc6hBlk, bp, 400u, 10u);
        writeBits(bc6hBlk, bp, 600u, 10u);
        writeBits(bc6hBlk, bp, 550u, 10u);
        writeBits(bc6hBlk, bp, 400u, 10u);
        Vec4f hdrPx{};
        TEST_ASSERT(DecodeBCnTexel(95u, bc6hBlk, 4u, 4u, 2u, 1u, &hdrPx),
                    "BC6H_UF16 (DXGI 95) decode failed");
        TEST_ASSERT(std::isfinite(hdrPx.x) && std::isfinite(hdrPx.y) && std::isfinite(hdrPx.z) &&
                        hdrPx.x > 8.0f && hdrPx.y > 2.0f && hdrPx.z > 0.05f && hdrPx.z < 0.5f &&
                        std::fabs(hdrPx.w - 1.0f) < 1e-5f,
                    "BC6H_UF16 HDR decoded values out of expected range");
    }

    HostTexture wrapTex;
    wrapTex.width = 2u;
    wrapTex.height = 1u;
    wrapTex.rLinear = {0.2f, 0.8f};
    wrapTex.wrap = TextureWrap::kRepeat;
    float sRepeat = SampleHostTextureBilinear(wrapTex, {1.25f, 0.5f}).x;
    wrapTex.wrap = TextureWrap::kClamp;
    float sClamp = SampleHostTextureBilinear(wrapTex, {1.25f, 0.5f}).x;
    wrapTex.wrap = TextureWrap::kBlack;
    float sBlack = SampleHostTextureBilinear(wrapTex, {1.75f, 0.5f}).x;
    TEST_ASSERT(std::fabs(sRepeat - 0.2f) < 1e-4f, "Wrap kRepeat sampling mismatch");
    TEST_ASSERT(std::fabs(sClamp - 0.8f) < 1e-4f, "Wrap kClamp sampling mismatch");
    TEST_ASSERT(std::fabs(sBlack - 0.0f) < 1e-4f, "Wrap kBlack border sampling mismatch");

    HostTexture vecTex;
    vecTex.width = 2u;
    vecTex.height = 2u;
    vecTex.rgbaLinear = {
        0.8f, 0.2f, 0.6f, 1.0f, 0.8f, 0.2f, 0.6f, 1.0f,
        0.8f, 0.2f, 0.6f, 1.0f, 0.8f, 0.2f, 0.6f, 1.0f,
    };
    auto makeVecTestQuad = []() {
        HostTriangleMesh m;
        TriGeom tg{};
        tg.v0 = {0.0f, 0.0f, 0.0f};
        tg.v1 = {1.0f, 0.0f, 0.0f};
        tg.v2 = {1.0f, 0.0f, 1.0f};
        m.geom.push_back(tg);
        TriShading ts{};
        ts.n0 = ts.n1 = ts.n2 = ts.geomNormal = {0.0f, 1.0f, 0.0f};
        ts.uv0 = {0.0f, 0.0f};
        ts.uv1 = {1.0f, 0.0f};
        ts.uv2 = {1.0f, 1.0f};
        m.shading.push_back(ts);
        TriVertexExtra ve{};
        ve.tangent0 = ve.tangent1 = ve.tangent2 = {1.0f, 0.0f, 0.0f, 1.0f};
        ve.extraFlags = kTriExtraTangents;
        m.vertexExtra.push_back(ve);
        return m;
    };
    HostTriangleMesh objVecMesh = makeVecTestQuad();
    DisplacementOptions objVecOpts{1.0f, 0.5f, true, true, false};
    DisplaceMesh(&objVecMesh, vecTex, objVecOpts);
    TEST_ASSERT(std::fabs(objVecMesh.geom[0].v0.x - 0.3f) < 1e-4f &&
                    std::fabs(objVecMesh.geom[0].v0.y - (-0.3f)) < 1e-4f &&
                    std::fabs(objVecMesh.geom[0].v0.z - 0.1f) < 1e-4f,
                "Object-space vector displacement offset mismatch");

    HostTriangleMesh tanVecMesh = makeVecTestQuad();
    DisplacementOptions tanVecOpts{1.0f, 0.5f, true, false, false};
    DisplaceMesh(&tanVecMesh, vecTex, tanVecOpts);
    TEST_ASSERT(std::fabs(tanVecMesh.geom[0].v0.x - 0.3f) < 1e-4f &&
                    std::fabs(tanVecMesh.geom[0].v0.y - 0.1f) < 1e-4f &&
                    std::fabs(tanVecMesh.geom[0].v0.z - 0.3f) < 1e-4f,
                "Tangent-space vector displacement offset mismatch");

    HostPolyMesh strip;
    strip.positions = {
        {-1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, -1.0f},   {-1.0f, 0.0f, -2.5f},
        {1.0f, 0.0f, -2.5f},  {-1.0f, 0.0f, -20.0f}, {1.0f, 0.0f, -20.0f},
    };
    strip.faceVertexCounts = {4u, 4u};
    strip.faceVertexIndices = {0u, 1u, 3u, 2u, 2u, 3u, 5u, 4u};
    strip.faceMatIds = {0u, 1u};

    SubdivOptions adaptOpts;
    adaptOpts.scheme = SubdivScheme::kLoop;
    adaptOpts.adaptive.enabled = true;
    adaptOpts.adaptive.cameraPos = Point3f(0.0f, 0.5f, 0.0f);
    adaptOpts.adaptive.fovYDeg = 45.0f;
    adaptOpts.adaptive.viewportHeight = 600u;
    adaptOpts.adaptive.targetEdgePixels = 80.0f;
    adaptOpts.adaptive.maxLevels = 4u;

    auto countTJunctions = [](const HostTriangleMesh& m) -> uint32_t {
        std::vector<Point3f> uniqueVerts;
        for (const TriGeom& tg : m.geom) {
            for (const Point3f& p : {tg.v0, tg.v1, tg.v2}) {
                bool found = false;
                for (const Point3f& u : uniqueVerts) {
                    if (Length(p - u) < 1e-5f) {
                        found = true;
                        break;
                    }
                }
                if (!found) uniqueVerts.push_back(p);
            }
        }
        uint32_t tJunctionCount = 0u;
        for (const TriGeom& tg : m.geom) {
            const Point3f edges[3][2] = {{tg.v0, tg.v1}, {tg.v1, tg.v2}, {tg.v2, tg.v0}};
            for (const auto& e : edges) {
                Vec3f ab = e[1] - e[0];
                float ab2 = LengthSquared(ab);
                if (ab2 < 1e-10f) continue;
                for (const Point3f& p : uniqueVerts) {
                    if (Length(p - e[0]) < 1e-4f || Length(p - e[1]) < 1e-4f) continue;
                    float t = Dot(p - e[0], ab) / ab2;
                    if (t > 0.01f && t < 0.99f) {
                        Point3f proj = e[0] + ab * t;
                        if (Length(p - proj) < 1e-4f) {
                            ++tJunctionCount;
                        }
                    }
                }
            }
        }
        return tJunctionCount;
    };

    HostTriangleMesh adaptMesh = SubdivideMeshAdaptive(strip, adaptOpts);
    uint32_t nearTris = 0u;
    uint32_t farTris = 0u;
    for (size_t i = 0u; i < adaptMesh.geom.size(); ++i) {
        if (adaptMesh.shading[i].matId == 0u) {
            ++nearTris;
        } else {
            ++farTris;
        }
    }
    TEST_ASSERT(nearTris > farTris,
                "Adaptive tessellation did not refine near quad more finely than far quad");

    uint32_t tJunctionCount = countTJunctions(adaptMesh);
    TEST_ASSERT(tJunctionCount == 0u,
                "Adaptive screen-space tessellation produced T-junction cracks");

    {
        SubdivOptions ccAdaptOpts = adaptOpts;
        ccAdaptOpts.scheme = SubdivScheme::kCatmullClark;
        HostTriangleMesh ccAdaptMesh = SubdivideMeshAdaptive(strip, ccAdaptOpts);
        uint32_t ccNearTris = 0u;
        uint32_t ccFarTris = 0u;
        for (size_t i = 0u; i < ccAdaptMesh.geom.size(); ++i) {
            if (ccAdaptMesh.shading[i].matId == 0u) {
                ++ccNearTris;
            } else {
                ++ccFarTris;
            }
        }
        TEST_ASSERT(ccNearTris > ccFarTris && ccNearTris >= 16u,
                    "Adaptive Catmull-Clark did not refine near quad more finely than far quad");
        TEST_ASSERT(countTJunctions(ccAdaptMesh) == 0u,
                    "Adaptive Catmull-Clark produced T-junction cracks on near/far strip");

        SubdivOptions noneAdaptOpts = adaptOpts;
        noneAdaptOpts.scheme = SubdivScheme::kNone;
        HostTriangleMesh noneAdaptMesh = SubdivideMeshAdaptive(strip, noneAdaptOpts);
        TEST_ASSERT(noneAdaptMesh.geom.size() == 4u,
                    "Adaptive SubdivScheme::kNone must not subdivide strip");
    }

    {
        HostPolyMesh peak;
        peak.positions = {
            {-1.0f, 0.0f, -1.0f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f, -1.0f},
            {-1.0f, 0.0f, 0.0f},  {0.0f, 1.0f, 0.0f},  {1.0f, 0.0f, 0.0f},
            {-1.0f, 0.0f, 1.0f},  {0.0f, 0.0f, 1.0f},  {1.0f, 0.0f, 1.0f},
        };
        peak.faceVertexCounts = {4u, 4u, 4u, 4u};
        peak.faceVertexIndices = {0, 1, 4, 3, 1, 2, 5, 4, 3, 4, 7, 6, 4, 5, 8, 7};
        SubdivOptions cornerOpts = adaptOpts;
        cornerOpts.adaptive.cameraPos = Point3f(0.0f, 2.0f, 0.0f);
        cornerOpts.adaptive.targetEdgePixels = 40.0f;
        cornerOpts.adaptive.maxLevels = 2u;
        auto maxY = [](const HostTriangleMesh& m) {
            float my = -1e9f;
            for (const TriGeom& tg : m.geom) {
                my = std::max({my, tg.v0.y, tg.v1.y, tg.v2.y});
            }
            return my;
        };

        SubdivOptions loopOneOpts = cornerOpts;
        loopOneOpts.scheme = SubdivScheme::kLoop;
        loopOneOpts.adaptive.maxLevels = 1u;
        SubdivOptions ccOneOpts = loopOneOpts;
        ccOneOpts.scheme = SubdivScheme::kCatmullClark;
        HostTriangleMesh loopOnePeak = SubdivideMeshAdaptive(peak, loopOneOpts);
        HostTriangleMesh ccOnePeak = SubdivideMeshAdaptive(peak, ccOneOpts);
        TEST_ASSERT(std::fabs(maxY(ccOnePeak) - 0.5625f) < 1e-4f,
                    "Adaptive Catmull-Clark peak height did not match exact Catmull-Clark stencil");
        TEST_ASSERT(std::fabs(maxY(ccOnePeak) - maxY(loopOnePeak)) > 0.05f,
                    "Adaptive Catmull-Clark must produce geometry distinct from adaptive Loop");
        TEST_ASSERT(ccOnePeak.geom.size() == 32u && countTJunctions(ccOnePeak) == 0u,
                    "Adaptive Catmull-Clark level-1 4-quad peak should emit 16 quads = 32 tris "
                    "with zero T-junctions");

        HostTriangleMesh smoothPeak = SubdivideMeshAdaptive(peak, cornerOpts);
        SubdivOptions ccCornerOpts = cornerOpts;
        ccCornerOpts.scheme = SubdivScheme::kCatmullClark;
        HostTriangleMesh ccSmoothPeak = SubdivideMeshAdaptive(peak, ccCornerOpts);
        peak.corners.push_back({4u, 10.0f});
        HostTriangleMesh sharpPeak = SubdivideMeshAdaptive(peak, cornerOpts);
        HostTriangleMesh ccSharpPeak = SubdivideMeshAdaptive(peak, ccCornerOpts);
        TEST_ASSERT(maxY(smoothPeak) < 0.85f && std::fabs(maxY(sharpPeak) - 1.0f) < 1e-4f,
                    "SubdivideMeshAdaptive (Loop) did not pin sharp corner vertex");
        TEST_ASSERT(maxY(ccSmoothPeak) < 0.60f && std::fabs(maxY(ccSharpPeak) - 1.0f) < 1e-4f &&
                        countTJunctions(ccSharpPeak) == 0u,
                    "SubdivideMeshAdaptive (Catmull-Clark) did not pin sharp corner vertex");

        SubdivOptions cubeAdaptOpts = ccCornerOpts;
        cubeAdaptOpts.adaptive.cameraPos = Point3f(0.0f, 0.0f, 3.0f);
        cubeAdaptOpts.adaptive.targetEdgePixels = 160.0f;
        cubeAdaptOpts.adaptive.maxLevels = 2u;
        HostTriangleMesh ccAdaptCubeSmooth =
            SubdivideMeshAdaptive(makeUnitCubePoly(0.0f), cubeAdaptOpts);
        HostTriangleMesh ccAdaptCubeSharp =
            SubdivideMeshAdaptive(makeUnitCubePoly(10.0f), cubeAdaptOpts);
        auto maxTriRadius = [](const HostTriangleMesh& m) {
            float r = 0.0f;
            for (const TriGeom& tg : m.geom) {
                r = std::max({r, Distance(tg.v0, Point3f(0.0f)), Distance(tg.v1, Point3f(0.0f)),
                              Distance(tg.v2, Point3f(0.0f))});
            }
            return r;
        };
        TEST_ASSERT(maxTriRadius(ccAdaptCubeSmooth) < kCubeCornerR - 0.1f &&
                        std::fabs(maxTriRadius(ccAdaptCubeSharp) - kCubeCornerR) < 1e-4f,
                    "Adaptive Catmull-Clark did not honor crease sharpness on cube");
        TEST_ASSERT(countTJunctions(ccAdaptCubeSmooth) == 0u &&
                        countTJunctions(ccAdaptCubeSharp) == 0u,
                    "Adaptive Catmull-Clark produced T-junction cracks on partially refined cube");
    }

    const std::string tmpPbrtPath =
        (std::filesystem::temp_directory_path() / "test_p31_loopsubdiv.pbrt").string();
    TempFileGuard pbrtGuard(tmpPbrtPath);
    {
        std::ofstream ofs(tmpPbrtPath);
        std::string exrEsc = tmpExrPath;
        std::replace(exrEsc.begin(), exrEsc.end(), '\\', '/');
        ofs << "WorldBegin\n"
            << "Material \"matte\" \"rgb Kd\" [ 0.7 0.7 0.7 ]\n"
            << "Shape \"loopsubdiv\"\n"
            << "  \"integer levels\" [ 2 ]\n"
            << "  \"point P\" [ 0 0 0  1 0 0  1 0 1  0 0 1 ]\n"
            << "  \"integer indices\" [ 0 1 2  0 2 3 ]\n"
            << "  \"float uv\" [ 0 0  1 0  1 1  0 1 ]\n"
            << "  \"string displacement\" [ \"" << exrEsc << "\" ]\n"
            << "  \"float displacementscale\" [ 0.25 ]\n"
            << "  \"float displacementmidlevel\" [ 0.0 ]\n"
            << "WorldEnd\n";
    }
    SceneData pbrtScene;
    TEST_ASSERT(LoadSceneFromFile(tmpPbrtPath, &pbrtScene),
                "Failed to load PBRT Shape loopsubdiv scene");
    TEST_ASSERT(pbrtScene.mesh.geom.size() == 32u,
                "PBRT loopsubdiv levels=2 on 2 tris should produce 2 * 4^2 = 32 tris");
    float pbrtMaxAbsY = 0.0f;
    for (const TriGeom& tg : pbrtScene.mesh.geom) {
        pbrtMaxAbsY =
            std::max({pbrtMaxAbsY, std::fabs(tg.v0.y), std::fabs(tg.v1.y), std::fabs(tg.v2.y)});
    }
    TEST_ASSERT(pbrtMaxAbsY > 0.2f, "PBRT Shape displacement was not applied");

    const std::string usdHeader = R"USDA(#usda 1.0
def Mesh "Cube" {
    uniform token subdivisionScheme = "catmullClark"
    int subdivLevels = 2
    point3f[] points = [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]
    int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
    int[] faceVertexIndices = [4,5,6,7, 1,0,3,2, 5,1,2,6, 0,4,7,3, 7,6,2,3, 0,1,5,4]
)USDA";
    const std::string usdSmoothStr = usdHeader + "}\n";
    const std::string usdSharpStr =
        usdHeader + "    int[] creaseIndices = [0,1,2,3,0, 4,5,6,7,4, 0,4, 1,5, 2,6, 3,7]\n"
                    "    int[] creaseLengths = [5, 5, 2, 2, 2, 2]\n"
                    "    float[] creaseSharpnesses = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0]\n"
                    "}\n";
    SceneData usdSmoothScene;
    SceneData usdSharpScene;
    TEST_ASSERT(LoadUsdFromString(usdSmoothStr, "", &usdSmoothScene),
                "Failed to load smooth USD Catmull-Clark cube");
    TEST_ASSERT(LoadUsdFromString(usdSharpStr, "", &usdSharpScene),
                "Failed to load creased USD Catmull-Clark cube");
    TEST_ASSERT(usdSmoothScene.mesh.geom.size() == 192u && usdSharpScene.mesh.geom.size() == 192u,
                "USD Catmull-Clark levels=2 cube should have 192 triangles");
    auto meshMaxR = [](const HostTriangleMesh& m) {
        float mr = 0.0f;
        for (const TriGeom& tg : m.geom) {
            mr = std::max({mr, Distance(tg.v0, Point3f(0.0f)), Distance(tg.v1, Point3f(0.0f)),
                           Distance(tg.v2, Point3f(0.0f))});
        }
        return mr;
    };
    TEST_ASSERT(meshMaxR(usdSmoothScene.mesh) < 1.35f &&
                    std::fabs(meshMaxR(usdSharpScene.mesh) - kCubeCornerR) < 1e-4f,
                "USD creaseSharpnesses did not differentiate smooth vs sharp Catmull-Clark cube");

    const std::string mtlxDispXml = R"XML(
<materialx version="1.38">
  <image name="disp_img" type="float">
    <input name="file" type="filename" value="heights/rock.exr" />
  </image>
  <standard_surface name="sr_rock" type="surfaceshader">
    <input name="base_color" type="color3" value="0.5, 0.5, 0.5" />
    <input name="specular_roughness" type="float" value="0.4" />
  </standard_surface>
  <displacement name="dp_rock" type="displacementshader">
    <input name="displacement" type="float" nodename="disp_img" />
    <input name="scale" type="float" value="0.35" />
    <input name="midlevel" type="float" value="0.5" />
  </displacement>
  <surfacematerial name="mat_rock" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="sr_rock" />
    <input name="displacementshader" type="displacementshader" nodename="dp_rock" />
  </surfacematerial>
</materialx>
)XML";
    MaterialXResult mtlxRes;
    TEST_ASSERT(LoadMaterialXString(mtlxDispXml, &mtlxRes),
                "Failed to parse MaterialX with <displacement>");
    TEST_ASSERT(mtlxRes.displacement.valid && mtlxRes.displacement.mapPath == "heights/rock.exr" &&
                    std::fabs(mtlxRes.displacement.scale - 0.35f) < 1e-5f &&
                    std::fabs(mtlxRes.displacement.midlevel - 0.5f) < 1e-5f &&
                    !mtlxRes.displacement.isVector,
                "MaterialX <displacement> metadata mismatch");

    const std::string mtlxVecXml = R"XML(
<materialx version="1.38">
  <image name="vdisp_img" type="vector3">
    <input name="file" type="filename" value="vec.exr" />
  </image>
  <vector_displacement name="vdp" type="displacementshader">
    <input name="vector" type="vector3" nodename="vdisp_img" />
    <input name="scale" type="float" value="0.2" />
    <input name="space" type="string" value="object" />
  </vector_displacement>
</materialx>
)XML";
    MaterialXResult mtlxVecRes;
    TEST_ASSERT(LoadMaterialXString(mtlxVecXml, &mtlxVecRes),
                "Failed to parse MaterialX <vector_displacement>");
    TEST_ASSERT(mtlxVecRes.displacement.valid && mtlxVecRes.displacement.isVector &&
                    mtlxVecRes.displacement.vectorObjectSpace &&
                    mtlxVecRes.displacement.mapPath == "vec.exr",
                "MaterialX <vector_displacement> metadata mismatch");

    {
        const std::string tmpMtlxPath =
            (std::filesystem::temp_directory_path() / "test_p31_usd_layered.mtlx").string();
        TempFileGuard mtlxGuard(tmpMtlxPath);
        {
            std::ofstream mfs(tmpMtlxPath);
            mfs << R"XML(<materialx version="1.38">
  <standard_surface name="sr_coat" type="surfaceshader">
    <input name="base_color" type="color3" value="0.8, 0.2, 0.1" />
    <input name="specular_roughness" type="float" value="0.35" />
    <input name="coat" type="float" value="1.0" />
    <input name="coat_roughness" type="float" value="0.05" />
  </standard_surface>
</materialx>)XML";
        }
        std::string mtlxEsc = tmpMtlxPath;
        std::replace(mtlxEsc.begin(), mtlxEsc.end(), '\\', '/');
        std::string usdMtlx = "#usda 1.0\ndef Material \"MtlxCoat\" {\n"
                              "  asset mtlx:sourceAsset = @" +
                              mtlxEsc +
                              "@\n}\ndef Mesh \"Quad\" {\n"
                              "  rel material:binding = </MtlxCoat>\n"
                              "  point3f[] points = [(0,0,0),(1,0,0),(1,1,0),(0,1,0)]\n"
                              "  int[] faceVertexCounts = [4]\n"
                              "  int[] faceVertexIndices = [0,1,2,3]\n}\n";
        SceneData usdMtlxScene;
        TEST_ASSERT(LoadUsdFromString(usdMtlx, "", &usdMtlxScene),
                    "Failed to load USD scene with .mtlx layered coat material");
        TEST_ASSERT(usdMtlxScene.materials.size() >= 3u &&
                        usdMtlxScene.materialExt.size() == usdMtlxScene.materials.size(),
                    "USD .mtlx loader did not append extraMaterials or sync materialExt");
        const uint32_t coatMatId = usdMtlxScene.mesh.shading[0].matId;
        const uint32_t botMatId = usdMtlxScene.materials[coatMatId].layerBottomMatId;
        TEST_ASSERT(botMatId != 0xFFFFFFFFu && botMatId < usdMtlxScene.materials.size() &&
                        botMatId != coatMatId,
                    "USD .mtlx loader did not remap layerBottomMatId into appended extraMaterials");
    }

    SceneData cliScene = CreateBuiltinScene(BuiltinSceneId::kCornell);
    cliScene.triMotion.resize(cliScene.mesh.geom.size());
    cliScene.animation.deformBindings.push_back(DeformableMeshBinding{});
    const size_t baseCornellTris = cliScene.mesh.geom.size();
    const size_t baseCornellLights = cliScene.areaLights.size();
    SceneGeometryCliOverrides geoOv;
    geoOv.subdivLevels = 1u;
    geoOv.subdivScheme = SubdivScheme::kCatmullClark;
    geoOv.displacementMap = tmpExrPath;
    geoOv.displacementScale = 0.01f;
    geoOv.displacementMidlevel = 0.0f;
    TEST_ASSERT(ApplySceneGeometryOverrides(&cliScene, geoOv, 600u),
                "ApplySceneGeometryOverrides failed on Cornell scene");
    TEST_ASSERT(cliScene.mesh.geom.size() > baseCornellTris * 2u,
                "ApplySceneGeometryOverrides did not subdivide Cornell mesh");
    TEST_ASSERT(cliScene.areaLights.size() > baseCornellLights,
                "ApplySceneGeometryOverrides did not re-expand Cornell emissive area lights");
    TEST_ASSERT(cliScene.triMotion.empty() && cliScene.animation.deformBindings.empty(),
                "ApplySceneGeometryOverrides did not clear stale motion/deformBindings on subdiv");

    // Verify SceneData parallel material sidecars, textured-emissive power, DDS EnsureRgbaLinear
    // clearing, and multi-shader USD parsing (dangling curMatOwner regression guard)
    {
        SceneData sd;
        GpuMaterial m0 = MakeMatteMaterial(Vec3f(0.4f));
        GpuMaterial m1 = MakeMatteMaterial(Vec3f(0.0f));
        m1.emissiveTexId = 0;
        const uint32_t id0 = sd.AddMaterial(m0);
        GpuMaterialSpectral sp1{};
        sp1.albedoSpdId = 3;
        const uint32_t id1 = sd.AddMaterial(m1, nullptr, &sp1);
        GpuMaterialExt& ext1 = sd.EnsureMaterialExt(id1);
        ext1.emissionColor = Vec3f(0.0f);
        ext1.emissionScale = 1.0f;
        const uint32_t id2 = sd.CloneMaterial(id1);
        TEST_ASSERT(id0 == 0u && id1 == 1u && id2 == 2u && sd.materials.size() == 3u &&
                        sd.materialExt.size() == 3u && sd.materialSpectral.size() == 3u &&
                        sd.materialSpectral[id2].albedoSpdId == 3,
                    "SceneData::AddMaterial/EnsureMaterialExt/CloneMaterial misaligned sidecars");

        Vec3f emRad(0.0f);
        int32_t emTex = -1;
        bool ds = false;
        TEST_ASSERT(ResolveMaterialEmission(sd, id1, &emRad, &emTex, &ds) && emTex == 0 &&
                        Luminance(emRad) > 0.5f,
                    "ResolveMaterialEmission failed on textured emissive material");
        GpuAreaLight al = MakeTriangleAreaLight(
            Point3f(0.0f, 0.0f, 0.0f), Point3f(1.0f, 0.0f, 0.0f), Point3f(0.0f, 1.0f, 0.0f),
            Normal3f(0.0f, 0.0f, 1.0f), 0.5f, Vec2f(0.0f), Vec2f(1.0f, 0.0f), Vec2f(0.0f, 1.0f),
            Vec3f(0.0f), 0, false);
        TEST_ASSERT(al.power > 1.0f,
                    "MakeTriangleAreaLight produced zero power for textured emissive triangle");

        HostTexture compTex;
        compTex.width = 4u;
        compTex.height = 4u;
        compTex.bcFormat = CompressedTexFormat::kBC1;
        compTex.bcData.assign(8u, 0xFFu);
        compTex.bcMips.push_back(CompressedMipSlice{4u, 4u, 0u, 8u});
        TEST_ASSERT(compTex.HasCompressed(), "Expected valid compressed test texture");
        compTex.EnsureRgbaLinear();
        TEST_ASSERT(compTex.HasRgbaLinear() && !compTex.HasCompressed(),
                    "HostTexture::EnsureRgbaLinear must clear compressed bcData/bcFormat");

        {
            HostTexture rgbaMipTex;
            rgbaMipTex.width = 8u;
            rgbaMipTex.height = 8u;
            rgbaMipTex.isSRGB = false;
            rgbaMipTex.rgba8.assign(8u * 8u * 4u, 128u);

            HostTexture bcMipTex;
            bcMipTex.width = 16u;
            bcMipTex.height = 16u;
            bcMipTex.bcFormat = CompressedTexFormat::kBC1;
            bcMipTex.bcData.assign((16u + 4u + 1u) * 8u, 0xAAu);
            bcMipTex.bcMips.push_back(CompressedMipSlice{16u, 16u, 0u, 128u});
            bcMipTex.bcMips.push_back(CompressedMipSlice{8u, 8u, 128u, 32u});
            bcMipTex.bcMips.push_back(CompressedMipSlice{4u, 4u, 160u, 8u});

            GpuTextureSet gpuTexSet;
            gpuTexSet.BuildAndUpload({rgbaMipTex, bcMipTex});
            const size_t expectedRgbaBytes = (64u + 16u + 4u + 1u) * sizeof(uchar4);
            const size_t expectedBcBytes = (16u + 4u + 1u) * 8u;
            TEST_ASSERT(gpuTexSet.TotalVramBytes() == expectedRgbaBytes + expectedBcBytes,
                        "GpuTextureSet::TotalVramBytes must account for all mipmap levels");
        }
    }

    std::printf("[PASS] TestP31SubdivDisplaceAndLoadersOracle "
                "(ccRadius[smooth=%.3f semi=%.3f sharp=%.3f] seamGap=%.2e "
                "adapt[near=%u far=%u tJunc=%u] cornellLights[%zu->%zu])\n",
                rSmooth, rSemi, rSharp, maxSeamGap, nearTris, farTris, tJunctionCount,
                baseCornellLights, cliScene.areaLights.size());
    return true;
}

bool TestP31AnimSkinningAndPointersHostOracle() {
    float invTransOrthoErr = 1.0f;
    {
        SceneData sd;
        sd.materials.push_back(MakeMatteMaterial(Vec3f(0.8f)));
        const Normal3f n0 = Normalize(Normal3f(-1.0f, 1.0f, 0.0f));
        const Vec3f t0 = Normalize(Vec3f(1.0f, 1.0f, 0.0f));
        AddTriangle(sd, Point3f(0.0f, 0.0f, 0.0f), Point3f(1.0f, 1.0f, 0.0f),
                    Point3f(0.0f, 0.0f, 1.0f), n0, n0, n0, 0u);
        TriVertexExtra ve{};
        ve.tangent0 = Vec4f(t0.x, t0.y, t0.z, 1.0f);
        ve.tangent1 = ve.tangent0;
        ve.tangent2 = ve.tangent0;
        ve.vcol0 = ve.vcol1 = ve.vcol2 = 0xFFFFFFFFu;
        ve.extraFlags = kTriExtraTangents;
        sd.mesh.vertexExtra.push_back(ve);

        AnimNode meshNode{};
        meshNode.skinIdx = 0;
        AnimNode jointNode{};
        jointNode.baseS = Vec3f(2.0f, 0.5f, 1.0f);
        sd.animation.nodes = {meshNode, jointNode};
        sd.animation.skins.push_back(AnimSkin{{1}, {Mat4f::Identity()}});

        DeformableMeshBinding dm{};
        dm.nodeIdx = 0;
        dm.triStart = 0u;
        dm.triCount = 1u;
        const Point3f pts[3] = {Point3f(0.0f, 0.0f, 0.0f), Point3f(1.0f, 1.0f, 0.0f),
                                Point3f(0.0f, 0.0f, 1.0f)};
        for (int vi = 0; vi < 3; ++vi) {
            DeformableVertex dv{};
            dv.basePos = pts[vi];
            dv.baseNormal = n0;
            dv.baseTangent = Vec4f(t0.x, t0.y, t0.z, -1.0f);
            dv.joints[0] = 0u;
            dv.weights[0] = 1.0f;
            dm.restVerts.push_back(dv);
            dm.triVertIndices.push_back(static_cast<uint32_t>(vi));
        }
        sd.animation.deformBindings.push_back(dm);

        AnimEvalDirtyFlags flags = EvaluateSceneAnimation(&sd, 0.0f);
        TEST_ASSERT(flags.deformDirty, "EvaluateSceneAnimation did not mark deformDirty");
        const Vec3f edgeT = Normalize(sd.mesh.geom[0].v1 - sd.mesh.geom[0].v0);
        const Normal3f skinnedN = sd.mesh.shading[0].n0;
        invTransOrthoErr = std::fabs(Dot(skinnedN, edgeT));
        TEST_ASSERT(invTransOrthoErr < 1e-5f,
                    "Inverse-transpose normal skinning failed under non-uniform scale (2,0.5,1)");
        const Vec4f skinnedTan = sd.mesh.vertexExtra[0].tangent0;
        TEST_ASSERT(std::fabs(Dot(skinnedN, Vec3f(skinnedTan.x, skinnedTan.y, skinnedTan.z))) <
                            1e-5f &&
                        skinnedTan.w == -1.0f,
                    "Skinned tangent not orthogonalized or handedness sign lost");
    }

    {
        SceneData sd;
        sd.materials.push_back(MakeMatteMaterial(Vec3f(0.7f)));
        AddTriangle(sd, Point3f(1.0f, 0.0f, 0.0f), Point3f(2.0f, 0.0f, 0.0f),
                    Point3f(1.0f, 1.0f, 0.0f), Normal3f(1.0f, 0.0f, 0.0f),
                    Normal3f(1.0f, 0.0f, 0.0f), Normal3f(1.0f, 0.0f, 0.0f), 0u);

        AnimNode meshNode{};
        meshNode.baseT = Vec3f(0.0f, 3.0f, 0.0f);
        meshNode.baseR[0] = 0.0f;
        meshNode.baseR[1] = 0.0f;
        meshNode.baseR[2] = std::sin(0.25f * kPi);
        meshNode.baseR[3] = std::cos(0.25f * kPi);
        meshNode.skinIdx = 0;
        AnimNode jointNode{};
        sd.animation.nodes = {meshNode, jointNode};
        sd.animation.skins.push_back(AnimSkin{{1}, {Mat4f::Identity()}});

        DeformableMeshBinding dm{};
        dm.nodeIdx = 0;
        dm.triStart = 0u;
        dm.triCount = 1u;
        const Point3f pts[3] = {Point3f(1.0f, 0.0f, 0.0f), Point3f(2.0f, 0.0f, 0.0f),
                                Point3f(1.0f, 1.0f, 0.0f)};
        for (int vi = 0; vi < 3; ++vi) {
            DeformableVertex dv{};
            dv.basePos = pts[vi];
            dv.baseNormal = Normal3f(1.0f, 0.0f, 0.0f);
            dm.restVerts.push_back(dv);
            dm.triVertIndices.push_back(static_cast<uint32_t>(vi));
        }
        sd.animation.deformBindings.push_back(dm);

        EvaluateSceneAnimation(&sd, 0.0f);
        TEST_ASSERT(std::fabs(sd.mesh.geom[0].v0.x - 0.0f) < 1e-4f &&
                        std::fabs(sd.mesh.geom[0].v0.y - 4.0f) < 1e-4f,
                    "Zero-weight fallback failed to transform position by nodeWorld");
        TEST_ASSERT(std::fabs(sd.mesh.shading[0].n0.x - 0.0f) < 1e-4f &&
                        std::fabs(sd.mesh.shading[0].n0.y - 1.0f) < 1e-4f,
                    "Zero-weight fallback failed to transform normal by nodeWorld");
    }

    float rLbs = 0.0f;
    float rDqs = 0.0f;
    constexpr float rRest = 1.0f;
    {
        auto buildTwistScene = [&](SkinningMode mode) -> SceneData {
            SceneData sd;
            sd.materials.push_back(MakeMatteMaterial(Vec3f(0.8f)));
            sd.animation.skinningMode = mode;
            const Point3f p0(rRest, 0.5f, 0.0f);
            const Point3f p1(0.0f, 0.5f, rRest);
            const Point3f p2(rRest, 1.0f, 0.0f);
            AddTriangle(sd, p0, p1, p2, Normal3f(1.0f, 0.0f, 0.0f), Normal3f(0.0f, 0.0f, 1.0f),
                        Normal3f(1.0f, 0.0f, 0.0f), 0u);

            AnimNode meshNode{};
            meshNode.skinIdx = 0;
            AnimNode j0{};
            AnimNode j1{};
            j1.baseR[0] = 0.0f;
            j1.baseR[1] = 1.0f;
            j1.baseR[2] = 0.0f;
            j1.baseR[3] = 0.0f;
            sd.animation.nodes = {meshNode, j0, j1};
            sd.animation.skins.push_back(AnimSkin{{1, 2}, {Mat4f::Identity(), Mat4f::Identity()}});

            DeformableMeshBinding dm{};
            dm.nodeIdx = 0;
            dm.triStart = 0u;
            dm.triCount = 1u;
            const Point3f pts[3] = {p0, p1, p2};
            const Normal3f nrms[3] = {Normal3f(1.0f, 0.0f, 0.0f), Normal3f(0.0f, 0.0f, 1.0f),
                                      Normal3f(1.0f, 0.0f, 0.0f)};
            for (int vi = 0; vi < 3; ++vi) {
                DeformableVertex dv{};
                dv.basePos = pts[vi];
                dv.baseNormal = nrms[vi];
                dv.joints[0] = 0u;
                dv.joints[1] = 1u;
                dv.weights[0] = (vi < 2) ? 0.5f : 0.0f;
                dv.weights[1] = (vi < 2) ? 0.5f : 1.0f;
                dm.restVerts.push_back(dv);
                dm.triVertIndices.push_back(static_cast<uint32_t>(vi));
            }
            sd.animation.deformBindings.push_back(dm);
            return sd;
        };

        SceneData lbsSd = buildTwistScene(SkinningMode::kLinearBlend);
        EvaluateSceneAnimation(&lbsSd, 0.0f);
        rLbs = std::hypot(lbsSd.mesh.geom[0].v0.x, lbsSd.mesh.geom[0].v0.z);

        SceneData dqsSd = buildTwistScene(SkinningMode::kDualQuaternion);
        EvaluateSceneAnimation(&dqsSd, 0.0f);
        rDqs = std::hypot(dqsSd.mesh.geom[0].v0.x, dqsSd.mesh.geom[0].v0.z);

        TEST_ASSERT(rLbs < 0.25f * rRest, "LBS did not exhibit expected candy-wrapper collapse");
        TEST_ASSERT(rDqs > 0.95f * rRest,
                    "DQS failed to preserve cylinder midpoint radius under 180-deg twist");
    }

    {
        SceneData sd;
        sd.materials.push_back(MakeMatteMaterial(Vec3f(0.5f)));
        AddTriangle(sd, Point3f(0.0f, 0.0f, 0.0f), Point3f(1.0f, 0.0f, 0.0f),
                    Point3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 0.0f, 1.0f),
                    Normal3f(0.0f, 0.0f, 1.0f), Normal3f(0.0f, 0.0f, 1.0f), 0u);
        sd.blasMeshes.push_back(sd.mesh);
        sd.instances.push_back(HostInstanceDesc{0u, Mat4f::Identity()});

        AnimNode n0{};
        n0.parentIdx = 1;
        n0.instanceIndices.push_back(0);
        AnimNode n1{};
        n1.parentIdx = 0;
        n1.baseT = Vec3f(2.0f, 0.0f, 0.0f);
        sd.animation.nodes = {n0, n1};

        AnimClip clip;
        clip.duration = 2.0f;
        AnimSampler truncSmp{
            {0.0f, 1.0f, 2.0f}, {0.0f, 0.0f, 0.0f, 10.0f, 0.0f, 0.0f}, 3u, AnimInterpType::kLinear};
        AnimSampler truncRot{{0.0f, 2.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, 4u, AnimInterpType::kLinear};
        clip.samplers = {truncSmp, truncRot};
        clip.channels = {AnimChannel{0, AnimPathType::kTranslation, 0u},
                         AnimChannel{0, AnimPathType::kRotation, 1u}};
        sd.animation.clips.push_back(clip);

        sd.animation.wrapMode = AnimWrapMode::kLoop;
        EvaluateSceneAnimation(&sd, -1.0f);
        TEST_ASSERT(std::isfinite(sd.instances[0].objToWorld.m[3]) &&
                        std::fabs(sd.instances[0].objToWorld.m[3] - 12.0f) < 1e-3f,
                    "Cycle protection or negative-time kLoop wrap failed");

        sd.animation.wrapMode = AnimWrapMode::kClamp;
        EvaluateSceneAnimation(&sd, -1.0f);
        TEST_ASSERT(std::isfinite(sd.instances[0].objToWorld.m[3]) &&
                        std::fabs(sd.instances[0].objToWorld.m[3] - 2.0f) < 1e-3f,
                    "Negative-time kClamp failed");
    }

    {
        SceneData sd;
        sd.materials.push_back(MakeMatteMaterial(Vec3f(0.5f)));
        AddTriangle(sd, Point3f(0.0f, 0.0f, 0.0f), Point3f(1.0f, 0.0f, 0.0f),
                    Point3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 0.0f, 1.0f),
                    Normal3f(0.0f, 0.0f, 1.0f), Normal3f(0.0f, 0.0f, 1.0f), 0u);
        sd.blasMeshes.push_back(sd.mesh);
        sd.instances.push_back(HostInstanceDesc{0u, Mat4f::Identity()});

        AnimNode n0{};
        n0.instanceIndices.push_back(0);
        sd.animation.nodes = {n0};

        AnimClip c0;
        c0.name = "Idle";
        c0.duration = 1.0f;
        c0.samplers.push_back(AnimSampler{{0.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f}, 3u});
        c0.channels.push_back(AnimChannel{0, AnimPathType::kTranslation, 0u});

        AnimClip c1;
        c1.name = "Run";
        c1.duration = 1.0f;
        c1.samplers.push_back(AnimSampler{{0.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 10.0f, 0.0f, 0.0f}, 3u});
        c1.channels.push_back(AnimChannel{0, AnimPathType::kTranslation, 0u});

        AnimClip cAdd;
        cAdd.name = "Bob";
        cAdd.duration = 1.0f;
        cAdd.samplers.push_back(
            AnimSampler{{0.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 0.0f, 4.0f, 0.0f}, 3u});
        cAdd.channels.push_back(AnimChannel{0, AnimPathType::kTranslation, 0u});

        sd.animation.clips = {c0, c1, cAdd};

        sd.animation.activeClipIdx = 1u;
        EvaluateSceneAnimation(&sd, 0.5f);
        TEST_ASSERT(std::fabs(sd.instances[0].objToWorld.m[3] - 5.0f) < 1e-4f,
                    "Multi-clip activeClipIdx selection failed");

        sd.animation.blendLayers = {
            AnimClipBlendLayer{0u, 0.5f, 0.0f, 1.0f, false},
            AnimClipBlendLayer{1u, 0.5f, 0.0f, 1.0f, false},
            AnimClipBlendLayer{2u, 0.5f, 0.0f, 1.0f, true},
        };
        EvaluateSceneAnimation(&sd, 0.5f);
        TEST_ASSERT(std::fabs(sd.instances[0].objToWorld.m[3] - 3.0f) < 1e-4f &&
                        std::fabs(sd.instances[0].objToWorld.m[7] - 1.0f) < 1e-4f,
                    "Multi-clip 50/50 + additive blending failed");
    }

    {
        const std::string binName = "p31_anim_oracle_tmp.bin";
        const std::string gltfName = "p31_anim_oracle_tmp.gltf";
        TempFileGuard binGuard(binName);
        TempFileGuard gltfGuard(gltfName);

        std::vector<uint8_t> bin;
        auto appendBytes = [&](const void* ptr, size_t bytes) -> size_t {
            while ((bin.size() & 3u) != 0u)
                bin.push_back(0u);
            size_t off = bin.size();
            const auto* p = static_cast<const uint8_t*>(ptr);
            bin.insert(bin.end(), p, p + bytes);
            return off;
        };

        const float pos[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
        const float nrm[9] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
        const float tan[12] = {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f,
                               0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f};
        const uint16_t j0[12] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
        const float w0[12] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                              0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const uint16_t j1[12] = {4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7};
        const float w1[12] = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f,
                              0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
        const float mPos[9] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
        const float mNrm[9] = {0.0f, 1.0f, -1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 1.0f, -1.0f};
        const float mTan[9] = {-1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 1.0f};

        const float times[2] = {0.0f, 1.0f};
        const float morphVals[2] = {0.0f, 1.0f};
        const float lightIntVals[2] = {2.0f, 12.0f};
        const float baseColVals[8] = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f};
        const float yfovVals[2] = {Radians(40.0f), Radians(80.0f)};

        const size_t oPos = appendBytes(pos, sizeof(pos));
        const size_t oNrm = appendBytes(nrm, sizeof(nrm));
        const size_t oTan = appendBytes(tan, sizeof(tan));
        const size_t oJ0 = appendBytes(j0, sizeof(j0));
        const size_t oW0 = appendBytes(w0, sizeof(w0));
        const size_t oJ1 = appendBytes(j1, sizeof(j1));
        const size_t oW1 = appendBytes(w1, sizeof(w1));
        const size_t oMPos = appendBytes(mPos, sizeof(mPos));
        const size_t oMNrm = appendBytes(mNrm, sizeof(mNrm));
        const size_t oMTan = appendBytes(mTan, sizeof(mTan));
        const size_t oTimes = appendBytes(times, sizeof(times));
        const size_t oMW = appendBytes(morphVals, sizeof(morphVals));
        const size_t oLInt = appendBytes(lightIntVals, sizeof(lightIntVals));
        const size_t oBCol = appendBytes(baseColVals, sizeof(baseColVals));
        const size_t oFov = appendBytes(yfovVals, sizeof(yfovVals));

        {
            std::ofstream bf(binName, std::ios::binary);
            TEST_ASSERT(bf.good(), "Failed to write temporary glTF bin file");
            bf.write(reinterpret_cast<const char*>(bin.data()),
                     static_cast<std::streamsize>(bin.size()));
        }

        std::ofstream gf(gltfName);
        TEST_ASSERT(gf.good(), "Failed to write temporary glTF json file");
        gf << "{\n"
           << "  \"asset\": { \"version\": \"2.0\" },\n"
           << "  \"extensionsUsed\": [\"KHR_lights_punctual\", \"KHR_animation_pointer\"],\n"
           << "  \"extensions\": {\n"
           << "    \"KHR_lights_punctual\": {\n"
           << "      \"lights\": [{ \"type\": \"point\", \"color\": [1.0, 0.5, 0.25], "
              "\"intensity\": 2.0 }]\n"
           << "    }\n"
           << "  },\n"
           << "  \"cameras\": [{ \"type\": \"perspective\", \"perspective\": { \"yfov\": "
           << Radians(40.0f) << ", \"znear\": 0.1 } }],\n"
           << "  \"materials\": [{ \"pbrMetallicRoughness\": { \"baseColorFactor\": [1, 0, 0, 1], "
              "\"metallicFactor\": 0, \"roughnessFactor\": 0.5 } }],\n"
           << "  \"buffers\": [{ \"uri\": \"" << binName << "\", \"byteLength\": " << bin.size()
           << " }],\n"
           << "  \"bufferViews\": [\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oPos << ", \"byteLength\": 36 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oNrm << ", \"byteLength\": 36 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oTan << ", \"byteLength\": 48 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oJ0 << ", \"byteLength\": 24 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oW0 << ", \"byteLength\": 48 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oJ1 << ", \"byteLength\": 24 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oW1 << ", \"byteLength\": 48 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oMPos << ", \"byteLength\": 36 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oMNrm << ", \"byteLength\": 36 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oMTan << ", \"byteLength\": 36 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oTimes << ", \"byteLength\": 8 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oMW << ", \"byteLength\": 8 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oLInt << ", \"byteLength\": 8 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oBCol << ", \"byteLength\": 32 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oFov << ", \"byteLength\": 8 }\n"
           << "  ],\n"
           << "  \"accessors\": [\n"
           << "    { \"bufferView\": 0, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
              "},\n"
           << "    { \"bufferView\": 1, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
              "},\n"
           << "    { \"bufferView\": 2, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC4\" "
              "},\n"
           << "    { \"bufferView\": 3, \"componentType\": 5123, \"count\": 3, \"type\": \"VEC4\" "
              "},\n"
           << "    { \"bufferView\": 4, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC4\" "
              "},\n"
           << "    { \"bufferView\": 5, \"componentType\": 5123, \"count\": 3, \"type\": \"VEC4\" "
              "},\n"
           << "    { \"bufferView\": 6, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC4\" "
              "},\n"
           << "    { \"bufferView\": 7, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
              "},\n"
           << "    { \"bufferView\": 8, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
              "},\n"
           << "    { \"bufferView\": 9, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
              "},\n"
           << "    { \"bufferView\": 10, \"componentType\": 5126, \"count\": 2, \"type\": "
              "\"SCALAR\" },\n"
           << "    { \"bufferView\": 11, \"componentType\": 5126, \"count\": 2, \"type\": "
              "\"SCALAR\" },\n"
           << "    { \"bufferView\": 12, \"componentType\": 5126, \"count\": 2, \"type\": "
              "\"SCALAR\" },\n"
           << "    { \"bufferView\": 13, \"componentType\": 5126, \"count\": 2, \"type\": \"VEC4\" "
              "},\n"
           << "    { \"bufferView\": 14, \"componentType\": 5126, \"count\": 2, \"type\": "
              "\"SCALAR\" }\n"
           << "  ],\n"
           << "  \"meshes\": [{\n"
           << "    \"weights\": [0.0],\n"
           << "    \"primitives\": [{\n"
           << "      \"material\": 0,\n"
           << "      \"attributes\": { \"POSITION\": 0, \"NORMAL\": 1, \"TANGENT\": 2, "
              "\"JOINTS_0\": 3, \"WEIGHTS_0\": 4, \"JOINTS_1\": 5, \"WEIGHTS_1\": 6 },\n"
           << "      \"targets\": [{ \"POSITION\": 7, \"NORMAL\": 8, \"TANGENT\": 9 }]\n"
           << "    }]\n"
           << "  }],\n"
           << "  \"skins\": [{ \"joints\": [1, 2, 3, 4, 5, 6, 7, 8] }],\n"
           << "  \"nodes\": [\n"
           << "    { \"mesh\": 0, \"skin\": 0 },\n"
           << "    {},\n"
           << "    {},\n"
           << "    {},\n"
           << "    {},\n"
           << "    {},\n"
           << "    { \"matrix\": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,5,0,1] },\n"
           << "    {},\n"
           << "    {},\n"
           << "    { \"extensions\": { \"KHR_lights_punctual\": { \"light\": 0 } }, "
              "\"translation\": [0, 2, 0] },\n"
           << "    { \"camera\": 0, \"translation\": [0, 1, 5] }\n"
           << "  ],\n"
           << "  \"animations\": [{\n"
           << "    \"name\": \"PointerAnd8BoneClip\",\n"
           << "    \"samplers\": [\n"
           << "      { \"input\": 10, \"output\": 11, \"interpolation\": \"LINEAR\" },\n"
           << "      { \"input\": 10, \"output\": 12, \"interpolation\": \"LINEAR\" },\n"
           << "      { \"input\": 10, \"output\": 13, \"interpolation\": \"LINEAR\" },\n"
           << "      { \"input\": 10, \"output\": 14, \"interpolation\": \"LINEAR\" }\n"
           << "    ],\n"
           << "    \"channels\": [\n"
           << "      { \"sampler\": 0, \"target\": { \"node\": 0, \"path\": \"weights\" } },\n"
           << "      { \"sampler\": 1, \"target\": { \"path\": \"pointer\", \"extensions\": { "
              "\"KHR_animation_pointer\": { \"pointer\": \"/lights/0/intensity\" } } } },\n"
           << "      { \"sampler\": 2, \"target\": { \"path\": \"pointer\", \"extensions\": { "
              "\"KHR_animation_pointer\": { \"pointer\": "
              "\"/materials/0/pbrMetallicRoughness/baseColorFactor\" } } } },\n"
           << "      { \"sampler\": 3, \"target\": { \"path\": \"pointer\", \"extensions\": { "
              "\"KHR_animation_pointer\": { \"pointer\": \"/cameras/0/perspective/yfov\" } } } }\n"
           << "    ]\n"
           << "  }],\n"
           << "  \"scenes\": [{ \"nodes\": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10] }],\n"
           << "  \"scene\": 0\n"
           << "}\n";
        gf.close();

        SceneData loaded;
        TEST_ASSERT(LoadSceneFromFile(gltfName, &loaded), "Failed to load P3.1 glTF anim oracle");
        TEST_ASSERT(!loaded.animation.clips.empty() &&
                        loaded.animation.clips[0].name == "PointerAnd8BoneClip",
                    "AnimClip::name not populated from glTF");
        TEST_ASSERT(loaded.animation.clips[0].propertyChannels.size() == 3u,
                    "KHR_animation_pointer did not parse all 3 property channels");
        TEST_ASSERT(loaded.animation.nodes.size() > 6u &&
                        std::fabs(loaded.animation.nodes[6].baseT.y - 5.0f) < 1e-4f,
                    "Matrix-authored glTF AnimNode not decomposed into baseT/R/S");
        TEST_ASSERT(!loaded.animation.deformBindings.empty() &&
                        loaded.animation.deformBindings[0].restVerts[0].joints[5] == 5u &&
                        std::fabs(loaded.animation.deformBindings[0].restVerts[0].weights[5] -
                                  1.0f) < 1e-4f,
                    "glTF JOINTS_1/WEIGHTS_1 not loaded into slots 4..7");

        loaded.animation.wrapMode = AnimWrapMode::kClamp;
        AnimEvalDirtyFlags df = EvaluateSceneAnimation(&loaded, 1.0f);
        TEST_ASSERT(df.deformDirty && df.lightsDirty && df.materialsDirty && df.cameraDirty,
                    "AnimEvalDirtyFlags missing expected dirty bits");
        TEST_ASSERT(std::fabs(loaded.mesh.geom[0].v0.y - 5.0f) < 1e-3f &&
                        std::fabs(loaded.mesh.geom[0].v0.z - 1.0f) < 1e-3f,
                    "8-bone JOINTS_1 skinning + morph posDelta mismatch");
        TEST_ASSERT(std::fabs(loaded.mesh.shading[0].n0.y - 1.0f) < 1e-3f,
                    "Morph normalDelta not applied");
        TEST_ASSERT(!loaded.mesh.vertexExtra.empty() &&
                        std::fabs(loaded.mesh.vertexExtra[0].tangent0.z - 1.0f) < 1e-3f,
                    "Morph tangentDelta not applied to vertexExtra");
        TEST_ASSERT(!loaded.punctualLights.empty() &&
                        std::fabs(loaded.punctualLights[0].colorIntensity.x - 12.0f) < 1e-3f &&
                        std::fabs(loaded.punctualLights[0].colorIntensity.y - 6.0f) < 1e-3f,
                    "KHR_animation_pointer light intensity did not update punctualLights");
        TEST_ASSERT(loaded.materials.size() >= 2u &&
                        std::fabs(loaded.materials[1].albedo.x - 0.0f) < 1e-3f &&
                        std::fabs(loaded.materials[1].albedo.z - 1.0f) < 1e-3f,
                    "KHR_animation_pointer material baseColorFactor mismatch");
        TEST_ASSERT(!loaded.cameras.empty() &&
                        std::fabs(loaded.cameras[0].params.vfovDeg - 80.0f) < 1e-2f &&
                        std::fabs(loaded.ActiveCamera().vfovDeg - 80.0f) < 1e-2f,
                    "KHR_animation_pointer camera yfov mismatch");
    }

    {
        SceneData emSc;
        uint32_t m0 = static_cast<uint32_t>(emSc.materials.size());
        emSc.materials.push_back(MakeMatteMaterial(Vec3f(0.5f, 0.5f, 0.5f)));
        AddQuad(emSc, Point3f(-1.0f, 0.0f, -1.0f), Point3f(1.0f, 0.0f, -1.0f),
                Point3f(1.0f, 0.0f, 1.0f), Point3f(-1.0f, 0.0f, 1.0f), m0);
        TEST_ASSERT(emSc.areaLights.empty() && emSc.mesh.shading[0].lightId == -1,
                    "Initial non-emissive quad should have no area lights");

        AnimClip clip;
        clip.name = "EmissiveTurnOn";
        clip.duration = 1.0f;
        AnimSampler sp;
        sp.times = {0.0f, 1.0f};
        sp.values = {0.0f, 0.0f, 0.0f, 5.0f, 3.0f, 1.0f};
        sp.components = 3u;
        clip.samplers.push_back(sp);
        AnimPropertyChannel pc;
        pc.target = AnimPropertyTarget::kMaterialEmissive;
        pc.targetIndex = m0;
        pc.samplerIdx = 0u;
        clip.propertyChannels.push_back(pc);
        emSc.animation.clips.push_back(clip);
        emSc.animation.wrapMode = AnimWrapMode::kClamp;

        AnimEvalDirtyFlags dfEm = EvaluateSceneAnimation(&emSc, 1.0f);
        TEST_ASSERT(dfEm.lightsDirty && emSc.areaLights.size() == 2u &&
                        emSc.mesh.shading[0].lightId >= 0 && emSc.mesh.shading[1].lightId >= 0,
                    "kMaterialEmissive zero-to-nonzero did not create area lights via "
                    "RefreshSceneAreaLights");
    }

    std::printf("[PASS] TestP31AnimSkinningAndPointersHostOracle "
                "(invTransOrtho=%.2e rLbs=%.3f rDqs=%.3f)\n",
                invTransOrthoErr, rLbs, rDqs);
    return true;
}

} // namespace pbrt_tests
