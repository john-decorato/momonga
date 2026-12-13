#include "accel/bvh_common.cuh"
#include "accel/extra_primitives.cuh"
#include "core/transform.hpp"
#include "lights/light_bvh.cuh"
#include "materials/material.cuh"
#include "scene/loaders/fbx_loader.hpp"
#include "scene/loaders/obj_loader.hpp"
#include "scene/loaders/ply_loader.hpp"
#include "scene/loaders/stl_loader.hpp"
#include "scene/procedural_graph.hpp"
#include "scene/scene.hpp"
#include "scene/texture.hpp"
#include "test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace pbrt_tests {
namespace {

using namespace pbrt;
namespace fs = std::filesystem;

struct TempDirGuard {
    fs::path dir;
    explicit TempDirGuard(fs::path p) : dir(std::move(p)) {
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
};

fs::path GetTempTestRoot(const char* suffix) {
#ifdef PBRT_SOURCE_DIR
    return fs::path(PBRT_SOURCE_DIR) / "build" / (std::string("p33_test_mesh_") + suffix);
#else
    return fs::path("build") / (std::string("p33_test_mesh_") + suffix);
#endif
}

bool WriteTextFile(const fs::path& p, const std::string& content) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    return ofs.good();
}

bool WriteBinaryBytes(const fs::path& p, const std::vector<uint8_t>& bytes) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    return ofs.good();
}

struct Rgba8 {
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
    uint8_t a = 255;
};

bool WriteTgaRgba(const fs::path& p, uint16_t width, uint16_t height,
                  const std::vector<Rgba8>& pixels) {
    if (pixels.size() != static_cast<size_t>(width) * height) return false;
    std::vector<uint8_t> bytes(18u + pixels.size() * 4u, 0u);
    bytes[2] = 2u;
    bytes[12] = static_cast<uint8_t>(width & 0xFFu);
    bytes[13] = static_cast<uint8_t>((width >> 8u) & 0xFFu);
    bytes[14] = static_cast<uint8_t>(height & 0xFFu);
    bytes[15] = static_cast<uint8_t>((height >> 8u) & 0xFFu);
    bytes[16] = 32u;
    bytes[17] = 0x28u;
    for (size_t i = 0; i < pixels.size(); ++i) {
        bytes[18u + i * 4u + 0u] = pixels[i].b;
        bytes[18u + i * 4u + 1u] = pixels[i].g;
        bytes[18u + i * 4u + 2u] = pixels[i].r;
        bytes[18u + i * 4u + 3u] = pixels[i].a;
    }
    return WriteBinaryBytes(p, bytes);
}

bool UvNear(const Vec2f& a, const Vec2f& b, float tol = 1e-4f) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return (dx * dx + dy * dy) <= tol * tol;
}

bool RunObjMtlAllMapsTexOptsAndDisplacement() {
    TempDirGuard tmp(GetTempTestRoot("obj_maps"));
    const fs::path& dir = tmp.dir;

    const std::vector<Rgba8> red2x2(4u, Rgba8{200u, 40u, 30u, 255u});
    const std::vector<Rgba8> spec2x2(4u, Rgba8{120u, 180u, 240u, 255u});
    const std::vector<Rgba8> ns2x2(4u, Rgba8{128u, 128u, 128u, 255u});
    const std::vector<Rgba8> bump2x2(4u, Rgba8{200u, 200u, 200u, 255u});
    const std::vector<Rgba8> norm2x2(4u, Rgba8{128u, 128u, 255u, 255u});
    const std::vector<Rgba8> opacity2x2 = {
        Rgba8{0u, 0u, 0u, 0u},
        Rgba8{255u, 255u, 255u, 255u},
        Rgba8{0u, 0u, 0u, 0u},
        Rgba8{255u, 255u, 255u, 255u},
    };
    const std::vector<Rgba8> rough2x2(4u, Rgba8{153u, 153u, 153u, 255u});
    const std::vector<Rgba8> metal2x2(4u, Rgba8{30u, 80u, 217u, 255u});
    const std::vector<Rgba8> sheen2x2(4u, Rgba8{255u, 190u, 110u, 255u});
    const std::vector<Rgba8> emit2x2(4u, Rgba8{255u, 200u, 100u, 255u});
    const std::vector<Rgba8> disp2x2(4u, Rgba8{255u, 255u, 255u, 255u});

    TEST_ASSERT(WriteTgaRgba(dir / "kd.tga", 2, 2, red2x2), "write kd.tga");
    TEST_ASSERT(WriteTgaRgba(dir / "ks.tga", 2, 2, spec2x2), "write ks.tga");
    TEST_ASSERT(WriteTgaRgba(dir / "ns.tga", 2, 2, ns2x2), "write ns.tga");
    TEST_ASSERT(WriteTgaRgba(dir / "bump.tga", 2, 2, bump2x2), "write bump.tga");
    TEST_ASSERT(WriteTgaRgba(dir / "norm.tga", 2, 2, norm2x2), "write norm.tga");
    TEST_ASSERT(WriteTgaRgba(dir / "alpha.tga", 2, 2, opacity2x2), "write alpha.tga");
    TEST_ASSERT(WriteTgaRgba(dir / "rough.tga", 2, 2, rough2x2), "write rough.tga");
    TEST_ASSERT(WriteTgaRgba(dir / "metal.tga", 2, 2, metal2x2), "write metal.tga");
    TEST_ASSERT(WriteTgaRgba(dir / "sheen.tga", 2, 2, sheen2x2), "write sheen.tga");
    TEST_ASSERT(WriteTgaRgba(dir / "emit.tga", 2, 2, emit2x2), "write emit.tga");
    TEST_ASSERT(WriteTgaRgba(dir / "disp.tga", 2, 2, disp2x2), "write disp.tga");

    const std::string mtlText = "newmtl LegacyAllMaps\n"
                                "illum 2\n"
                                "Kd 0.8 0.8 0.8\n"
                                "Ks 0.5 0.5 0.5\n"
                                "Ns 98.0\n"
                                "map_Kd -clamp on -o 0.1 0.2 0.0 -s 0.5 0.5 1.0 kd.tga\n"
                                "map_Ks -colorspace linear ks.tga\n"
                                "map_Ns ns.tga\n"
                                "map_Bump -bm 2.75 bump.tga\n"
                                "norm norm.tga\n"
                                "map_d -clamp on -o 0.25 0.0 0.0 -s 0.5 1.0 1.0 alpha.tga\n"
                                "\n"
                                "newmtl PbrEmissiveDisp\n"
                                "illum 2\n"
                                "Kd 1.0 1.0 1.0\n"
                                "Ke 0.0 0.0 0.0\n"
                                "map_Pr rough.tga\n"
                                "map_Pm -imfchan b metal.tga\n"
                                "map_Ps sheen.tga\n"
                                "map_Ke emit.tga\n"
                                "disp -mm 0.1 0.25 disp.tga\n";

    const std::string objText = "mtllib test_all.mtl\n"
                                "v 0 0 0\n"
                                "v 1 0 0\n"
                                "v 1 0 1\n"
                                "v 0 0 1\n"
                                "vt 0 0\n"
                                "vt 1 0\n"
                                "vt 1 1\n"
                                "vt 0 1\n"
                                "vn 0 1 0\n"
                                "usemtl LegacyAllMaps\n"
                                "f 1/1/1 2/2/1 3/3/1\n"
                                "v 2 0 0\n"
                                "v 3 0 0\n"
                                "v 3 0 1\n"
                                "v 2 0 1\n"
                                "usemtl PbrEmissiveDisp\n"
                                "f 5/1/1 8/4/1 7/3/1 6/2/1\n";

    TEST_ASSERT(WriteTextFile(dir / "test_all.mtl", mtlText), "write test_all.mtl");
    TEST_ASSERT(WriteTextFile(dir / "test_all.obj", objText), "write test_all.obj");

    SceneData scene;
    TEST_ASSERT(LoadObjScene((dir / "test_all.obj").string(), &scene), "LoadObjScene failed");

    TEST_ASSERT(scene.mesh.geom.size() >= 3u, "expected 1 + 2 triangles in test_all.obj");
    const uint32_t mLegacyIdx = scene.mesh.shading[0].matId;
    const uint32_t mPbrIdx = scene.mesh.shading[1].matId;
    TEST_ASSERT(mLegacyIdx != mPbrIdx && mLegacyIdx < scene.materials.size() &&
                    mPbrIdx < scene.materials.size(),
                "expected distinct valid MTL material IDs");

    const GpuMaterial& mLegacy = scene.materials[mLegacyIdx];
    TEST_ASSERT(mLegacy.type == static_cast<uint32_t>(MaterialType::kPrincipled),
                "LegacyAllMaps should classify as Principled");
    TEST_ASSERT(mLegacy.albedoTexId >= 0, "map_Kd missing");
    TEST_ASSERT(scene.textures[static_cast<size_t>(mLegacy.albedoTexId)].isSRGB,
                "map_Kd default colorspace should be sRGB");
    TEST_ASSERT(scene.textures[static_cast<size_t>(mLegacy.albedoTexId)].wrap ==
                    TextureWrap::kClamp,
                "map_Kd -clamp on must set TextureWrap::kClamp");
    TEST_ASSERT(mLegacy.specularTexId >= 0, "map_Ks missing");
    TEST_ASSERT(!scene.textures[static_cast<size_t>(mLegacy.specularTexId)].isSRGB,
                "map_Ks -colorspace linear must clear isSRGB");
    TEST_ASSERT(mLegacy.bumpTexId >= 0, "map_Bump missing");
    TEST_ASSERT(std::fabs(mLegacy.normalScale - 2.75f) < 1e-3f,
                "map_Bump -bm multiplier not preserved");
    TEST_ASSERT(mLegacy.normalTexId >= 0, "norm map missing");
    TEST_ASSERT(scene.textures[static_cast<size_t>(mLegacy.normalTexId)].mipMode ==
                    TextureMipMode::kNormalToksvig,
                "norm map must use TextureMipMode::kNormalToksvig");

    TEST_ASSERT(static_cast<size_t>(mLegacyIdx) < scene.materialExt.size(),
                "LegacyAllMaps needs GpuMaterialExt");
    const GpuMaterialExt& extLegacy = scene.materialExt[static_cast<size_t>(mLegacyIdx)];
    TEST_ASSERT(extLegacy.roughnessUTexId >= 0 &&
                    extLegacy.roughnessUTexId == extLegacy.roughnessVTexId,
                "map_Ns should populate roughnessUTexId/VTexId");
    const HostTexture& nsTex = scene.textures[static_cast<size_t>(extLegacy.roughnessUTexId)];
    TEST_ASSERT(nsTex.HasRgbaLinear() && !nsTex.isSRGB,
                "map_Ns derived roughness texture must be linear RGBA");
    const float effNs = 98.0f * (128.0f / 255.0f);
    const float expectedR = std::sqrt(2.0f / (effNs + 2.0f));
    TEST_ASSERT(std::fabs(nsTex.rgbaLinear[1] - expectedR) < 0.01f,
                "map_Ns roughness conversion sqrt(2/(Ns+2)) mismatch");

    TEST_ASSERT((mLegacy.flags & kMatFlagAlphaMask) != 0u,
                "binary map_d should enable kMatFlagAlphaMask");
    TEST_ASSERT((mLegacy.flags & kMatFlagProcedural) != 0u,
                "map_d with texopt should bind procedural graph");
    CompiledProceduralGraphs compiled;
    std::string procErr;
    TEST_ASSERT(CompileProceduralSceneGraphs(scene, &compiled, &procErr, false),
                "CompileProceduralSceneGraphs failed for OBJ procedural channels");
    ProceduralEvalHostContext ctx;
    ctx.uv = Vec2f(0.0f, 0.5f);
    Vec4f opLow(0.0f, 0.0f, 0.0f, 0.0f);
    TEST_ASSERT(EvalHostProceduralChannel(compiled, scene.textures, mLegacyIdx,
                                          ProceduralChannel::kOpacity, ctx, &opLow),
                "eval kOpacity at u=0");
    ctx.uv = Vec2f(1.0f, 0.5f);
    Vec4f opHigh(0.0f, 0.0f, 0.0f, 0.0f);
    TEST_ASSERT(EvalHostProceduralChannel(compiled, scene.textures, mLegacyIdx,
                                          ProceduralChannel::kOpacity, ctx, &opHigh),
                "eval kOpacity at u=1.0");
    TEST_ASSERT(opLow.x < 0.05f && opHigh.x > 0.95f,
                "map_d UV transform (-o/-s) or opacity evaluation did not match expected values");

    ctx.uv = Vec2f(0.5f, 0.5f);
    Vec4f baseCol(0.0f, 0.0f, 0.0f, 0.0f);
    TEST_ASSERT(EvalHostProceduralChannel(compiled, scene.textures, mLegacyIdx,
                                          ProceduralChannel::kAlbedo, ctx, &baseCol),
                "eval kAlbedo with UV transform");
    TEST_ASSERT(baseCol.x > baseCol.y && baseCol.x > 0.25f,
                "map_Kd procedural base color channel should evaluate reddish");

    const GpuMaterial& mPbr = scene.materials[static_cast<size_t>(mPbrIdx)];
    TEST_ASSERT(mPbr.type == static_cast<uint32_t>(MaterialType::kPrincipled),
                "PbrEmissiveDisp should be Principled");
    TEST_ASSERT(mPbr.roughMetalTexId >= 0, "map_Pr + map_Pm should pack roughMetalTexId");
    const HostTexture& rmTex = scene.textures[static_cast<size_t>(mPbr.roughMetalTexId)];
    TEST_ASSERT(rmTex.HasRgbaLinear() && !rmTex.isSRGB,
                "packed roughMetalTexId must be linear RGBA");
    TEST_ASSERT(std::fabs(rmTex.rgbaLinear[1] - 0.60f) < 0.02f,
                "packed roughMetalTexId.G must store roughness");
    TEST_ASSERT(std::fabs(rmTex.rgbaLinear[2] - 0.85f) < 0.02f,
                "packed roughMetalTexId.B must store metallic");
    TEST_ASSERT(
        std::fabs(mPbr.roughness - 1.0f) < 1e-4f && std::fabs(mPbr.metallic - 1.0f) < 1e-4f,
        "when Pr/Pm scalars omitted, scalar factors must be 1.0 so map_Pr/Pm aren't zeroed");

    TEST_ASSERT(static_cast<size_t>(mPbrIdx) < scene.materialExt.size(),
                "PbrEmissiveDisp needs GpuMaterialExt");
    const GpuMaterialExt& extPbr = scene.materialExt[static_cast<size_t>(mPbrIdx)];
    TEST_ASSERT(extPbr.sheenColorTexId >= 0, "map_Ps missing");
    TEST_ASSERT(mPbr.sheenColor.x > 0.9f && mPbr.sheenColor.y > 0.9f && mPbr.sheenColor.z > 0.9f,
                "map_Ps without sheen scalar must set sheenColor factor non-zero");

    TEST_ASSERT(mPbr.emissiveTexId >= 0, "map_Ke missing");
    TEST_ASSERT(extPbr.emissionColor.x > 0.9f,
                "map_Ke with Ke 0 0 0 must set emissionColor = (1,1,1)");
    TEST_ASSERT(!scene.areaLights.empty(), "map_Ke mesh should emit area lights");
    bool foundAreaLightOnPbrMat = false;
    for (size_t ti = 0; ti < scene.mesh.shading.size(); ++ti) {
        if (scene.mesh.shading[ti].matId == static_cast<uint32_t>(mPbrIdx) &&
            scene.mesh.shading[ti].lightId >= 0) {
            foundAreaLightOnPbrMat = true;
            break;
        }
    }
    TEST_ASSERT(foundAreaLightOnPbrMat, "triangles with map_Ke must carry valid area lightId");

    float maxYOnLegacy = -1e9f;
    float minYOnPbr = 1e9f;
    for (size_t ti = 0; ti < scene.mesh.geom.size(); ++ti) {
        const TriGeom& g = scene.mesh.geom[ti];
        const TriShading& s = scene.mesh.shading[ti];
        if (s.matId == static_cast<uint32_t>(mLegacyIdx)) {
            maxYOnLegacy = std::max({maxYOnLegacy, g.v0.y, g.v1.y, g.v2.y});
        } else if (s.matId == static_cast<uint32_t>(mPbrIdx)) {
            minYOnPbr = std::min({minYOnPbr, g.v0.y, g.v1.y, g.v2.y});
        }
    }
    TEST_ASSERT(std::fabs(maxYOnLegacy) < 1e-4f, "undisplaced LegacyAllMaps must stay at Y=0");
    TEST_ASSERT(minYOnPbr > 0.30f && minYOnPbr < 0.40f,
                "disp -mm 0.1 0.25 disp.tga must displace PbrEmissiveDisp vertices along +Y");

    return true;
}

bool RunObjDissolveGlassSmoothingGroupsAndVertexColors() {
    TempDirGuard tmp(GetTempTestRoot("obj_mat_sg_vcol"));
    const fs::path& dir = tmp.dir;

    const std::string mtlText = "newmtl AlphaBlendedMatte\n"
                                "illum 2\n"
                                "Kd 0.8 0.2 0.2\n"
                                "d 0.45\n"
                                "\n"
                                "newmtl RefractiveGlass\n"
                                "illum 7\n"
                                "Kd 0.9 0.9 0.9\n"
                                "Tf 0.95 0.95 0.95\n"
                                "Ni 1.52\n"
                                "d 1.0\n";

    const std::string objSgText = "mtllib test_sg.mtl\n"
                                  "v -1 0 0\n"
                                  "v 0 0 0\n"
                                  "v 0 0 1\n"
                                  "v -1 0 1\n"
                                  "v 0 1 0\n"
                                  "v 0 1 1\n"
                                  "usemtl AlphaBlendedMatte\n"
                                  "s 1\n"
                                  "f 1 4 3 2\n"
                                  "f 2 3 6 5\n"
                                  "usemtl RefractiveGlass\n"
                                  "s off\n"
                                  "v -1 0 5\n"
                                  "v 0 0 5\n"
                                  "v 0 0 6\n"
                                  "v -1 0 6\n"
                                  "v 0 1 5\n"
                                  "v 0 1 6\n"
                                  "f 7 10 9 8\n"
                                  "f 8 9 12 11\n";

    TEST_ASSERT(WriteTextFile(dir / "test_sg.mtl", mtlText), "write test_sg.mtl");
    TEST_ASSERT(WriteTextFile(dir / "test_sg.obj", objSgText), "write test_sg.obj");

    SceneData sgScene;
    TEST_ASSERT(LoadObjScene((dir / "test_sg.obj").string(), &sgScene), "LoadObjScene sg failed");
    TEST_ASSERT(sgScene.mesh.vertexExtra.empty(),
                "uncolored OBJ must not allocate vertexExtra overhead");

    TEST_ASSERT(sgScene.mesh.geom.size() == 8u, "expected 8 triangles from 4 quads");
    const uint32_t blendIdx = sgScene.mesh.shading[0].matId;
    const uint32_t glassIdx = sgScene.mesh.shading[4].matId;
    TEST_ASSERT(blendIdx != glassIdx && blendIdx < sgScene.materials.size() &&
                    glassIdx < sgScene.materials.size(),
                "expected distinct blend and glass material IDs");

    const GpuMaterial& blendMat = sgScene.materials[blendIdx];
    const GpuMaterial& glassMat = sgScene.materials[glassIdx];
    TEST_ASSERT(blendMat.type != static_cast<uint32_t>(MaterialType::kGlass),
                "d 0.45 illum 2 must not become kGlass");
    TEST_ASSERT((blendMat.flags & kMatFlagAlphaBlend) != 0u,
                "d 0.45 illum 2 must set kMatFlagAlphaBlend");
    TEST_ASSERT(std::fabs(blendMat.opacity - 0.45f) < 1e-3f, "dissolve opacity mismatch");
    TEST_ASSERT(glassMat.type == static_cast<uint32_t>(MaterialType::kGlass),
                "illum 7 refractive material must become kGlass");
    TEST_ASSERT(std::fabs(glassMat.eta - 1.52f) < 1e-3f, "glass eta mismatch");

    bool checkedSmoothCrease = false;
    bool checkedFlatCrease = false;
    for (size_t i = 0; i < sgScene.mesh.geom.size(); ++i) {
        const TriGeom& g = sgScene.mesh.geom[i];
        const TriShading& s = sgScene.mesh.shading[i];
        const Normal3f* ns[3] = {&s.n0, &s.n1, &s.n2};
        const Point3f* vs[3] = {&g.v0, &g.v1, &g.v2};
        if (s.matId == static_cast<uint32_t>(blendIdx)) {
            for (int k = 0; k < 3; ++k) {
                if (std::fabs(vs[k]->x) < 1e-4f && std::fabs(vs[k]->y) < 1e-4f) {
                    const float dotGeom = Dot(Vec3f(ns[k]->x, ns[k]->y, ns[k]->z), s.geomNormal);
                    TEST_ASSERT(dotGeom < 0.90f && ns[k]->x < -0.3f && ns[k]->y > 0.3f,
                                "s 1 crease vertex should have smoothed normal between -X and +Y");
                    checkedSmoothCrease = true;
                }
            }
        } else if (s.matId == static_cast<uint32_t>(glassIdx)) {
            for (int k = 0; k < 3; ++k) {
                const float dotGeom = Dot(Vec3f(ns[k]->x, ns[k]->y, ns[k]->z), s.geomNormal);
                TEST_ASSERT(dotGeom > 0.999f,
                            "s off faces without vn must keep flat geometric normal");
                checkedFlatCrease = true;
            }
        }
    }
    TEST_ASSERT(checkedSmoothCrease && checkedFlatCrease,
                "expected to check both smooth crease and flat crease normals");

    const std::string objVcolText = "v 0 0 0 1.0 0.0 0.0\n"
                                    "v 1 0 0 0.0 1.0 0.0\n"
                                    "v 0 1 0 0.0 0.0 1.0\n"
                                    "f 1 2 3\n";
    TEST_ASSERT(WriteTextFile(dir / "vcol.obj", objVcolText), "write vcol.obj");
    SceneData vcolScene;
    TEST_ASSERT(LoadObjScene((dir / "vcol.obj").string(), &vcolScene), "LoadObjScene vcol failed");
    TEST_ASSERT(vcolScene.mesh.vertexExtra.size() == 1u, "expected 1 TriVertexExtra");
    const TriVertexExtra& ve = vcolScene.mesh.vertexExtra[0];
    TEST_ASSERT((ve.extraFlags & kTriExtraVcol) != 0u, "expected kTriExtraVcol flag");
    TEST_ASSERT((ve.vcol0 & 0xFFu) == 255u && ((ve.vcol0 >> 8u) & 0xFFu) == 0u,
                "v0 should be red RGBA8");
    TEST_ASSERT(((ve.vcol1 >> 8u) & 0xFFu) == 255u, "v1 should be green RGBA8");
    TEST_ASSERT(((ve.vcol2 >> 16u) & 0xFFu) == 255u, "v2 should be blue RGBA8");

    return true;
}

bool RunPlyParityFormats() {
    TempDirGuard tmp(GetTempTestRoot("ply"));
    const fs::path& dir = tmp.dir;

    const std::string plyFaceFirst = "ply\n"
                                     "format ascii 1.0\n"
                                     "element face 2\n"
                                     "property list uchar int vertex_indices\n"
                                     "property list uchar float texcoord\n"
                                     "property int material_index\n"
                                     "element vertex 5\n"
                                     "property float x\n"
                                     "property float y\n"
                                     "property float z\n"
                                     "property uchar red\n"
                                     "property uchar green\n"
                                     "property uchar blue\n"
                                     "end_header\n"
                                     "4 0 1 2 3 8 0.0 0.0 1.0 0.0 1.0 0.5 0.0 0.5 1\n"
                                     "3 1 4 2 6 0.1 0.2 0.3 0.4 0.5 0.6 2\n"
                                     "0 0 0 255 0 128\n"
                                     "1 0 0 0 255 0\n"
                                     "1 1 0 0 0 255\n"
                                     "0 1 0 255 255 0\n"
                                     "2 0 0 128 128 128\n";
    TEST_ASSERT(WriteTextFile(dir / "face_first.ply", plyFaceFirst), "write face_first.ply");

    SceneData plyScene;
    plyScene.AddMaterial(MakeMatteMaterial(Vec3f(1.0f)));
    plyScene.AddMaterial(MakeMatteMaterial(Vec3f(0.8f, 0.2f, 0.2f)));
    plyScene.AddMaterial(MakeMatteMaterial(Vec3f(0.2f, 0.8f, 0.2f)));
    TEST_ASSERT(LoadPlyMesh((dir / "face_first.ply").string(), Mat4f::Identity(), 0u, Vec3f(0.0f),
                            &plyScene),
                "LoadPlyMesh face_first failed");
    TEST_ASSERT(plyScene.mesh.geom.size() == 3u,
                "quad + tri must produce 3 triangles (face before vertex)");
    TEST_ASSERT(plyScene.mesh.shading[0].matId == 1u && plyScene.mesh.shading[1].matId == 1u &&
                    plyScene.mesh.shading[2].matId == 2u,
                "per-face material_index mismatch across triangulated quad and tri");

    auto expectedUvForCornerPos = [](const Point3f& p, Vec2f* outUv) -> bool {
        if (std::fabs(p.x - 0.0f) < 1e-4f && std::fabs(p.y - 0.0f) < 1e-4f) {
            *outUv = Vec2f(0.0f, 0.0f);
            return true;
        }
        if (std::fabs(p.x - 1.0f) < 1e-4f && std::fabs(p.y - 0.0f) < 1e-4f) {
            *outUv = Vec2f(1.0f, 0.0f);
            return true;
        }
        if (std::fabs(p.x - 1.0f) < 1e-4f && std::fabs(p.y - 1.0f) < 1e-4f) {
            *outUv = Vec2f(1.0f, 0.5f);
            return true;
        }
        if (std::fabs(p.x - 0.0f) < 1e-4f && std::fabs(p.y - 1.0f) < 1e-4f) {
            *outUv = Vec2f(0.0f, 0.5f);
            return true;
        }
        return false;
    };
    for (size_t t = 0; t < 2u; ++t) {
        const TriGeom& g = plyScene.mesh.geom[t];
        const TriShading& s = plyScene.mesh.shading[t];
        Vec2f expUv(0.0f);
        TEST_ASSERT(expectedUvForCornerPos(g.v0, &expUv) && UvNear(s.uv0, expUv),
                    "quad sub-tri v0 UV mismatch");
        TEST_ASSERT(expectedUvForCornerPos(g.v1, &expUv) && UvNear(s.uv1, expUv),
                    "quad sub-tri v1 UV mismatch");
        TEST_ASSERT(expectedUvForCornerPos(g.v2, &expUv) && UvNear(s.uv2, expUv),
                    "quad sub-tri v2 UV mismatch");
    }
    TEST_ASSERT(std::fabs(plyScene.mesh.shading[2].uv0.x - 0.1f) < 1e-4f &&
                    std::fabs(plyScene.mesh.shading[2].uv2.y - 0.6f) < 1e-4f,
                "tri face per-face UVs mismatch");

    TEST_ASSERT(plyScene.mesh.vertexExtra.size() == 3u, "PLY vertex colors must fill vertexExtra");
    const TriVertexExtra& pve0 = plyScene.mesh.vertexExtra[0];
    TEST_ASSERT((pve0.extraFlags & kTriExtraVcol) != 0u, "PLY must set kTriExtraVcol");
    TEST_ASSERT((pve0.vcol0 & 0xFFu) == 255u && ((pve0.vcol0 >> 8u) & 0xFFu) == 0u &&
                    ((pve0.vcol0 >> 16u) & 0xFFu) == 128u,
                "PLY uchar vertex color (255,0,128) mismatch");

    const std::string plyPts = "ply\n"
                               "format ascii 1.0\n"
                               "element vertex 2\n"
                               "property float x\n"
                               "property float y\n"
                               "property float z\n"
                               "property uchar red\n"
                               "property uchar green\n"
                               "property uchar blue\n"
                               "end_header\n"
                               "1 2 3 255 0 0\n"
                               "4 5 6 0 0 255\n";
    TEST_ASSERT(WriteTextFile(dir / "points.ply", plyPts), "write points.ply");
    SceneData ptScene;
    ptScene.AddMaterial(MakeMatteMaterial(Vec3f(1.0f)));
    TEST_ASSERT(LoadPlyMesh((dir / "points.ply").string(),
                            Mat4f::Translate(Vec3f(10.0f, 0.0f, 0.0f)), 0u, Vec3f(0.0f), &ptScene,
                            false, false, false, 0.05f),
                "LoadPlyMesh point cloud failed");
    TEST_ASSERT(ptScene.mesh.geom.empty(), "point cloud PLY must not add triangles");
    TEST_ASSERT(ptScene.analyticPrims.size() == 2u, "point cloud PLY must emit 2 AnalyticPrims");
    TEST_ASSERT(ptScene.analyticPrims[0].type == static_cast<uint32_t>(AnalyticPrimType::kPoint) &&
                    std::fabs(ptScene.analyticPrims[0].p0 - 11.0f) < 1e-4f &&
                    std::fabs(ptScene.analyticPrims[0].p3 - 0.05f) < 1e-4f,
                "point cloud center/radius transform mismatch");
    TEST_ASSERT(ptScene.materials[ptScene.analyticPrims[0].matId].albedo.x > 0.95f &&
                    ptScene.materials[ptScene.analyticPrims[0].matId].albedo.z < 0.05f,
                "point 0 color bucket must be red");
    TEST_ASSERT(ptScene.materials[ptScene.analyticPrims[1].matId].albedo.z > 0.95f &&
                    ptScene.materials[ptScene.analyticPrims[1].matId].albedo.x < 0.05f,
                "point 1 color bucket must be blue");

    const std::string plyWedge = "ply\n"
                                 "format ascii 1.0\n"
                                 "element vertex 4\n"
                                 "property float x\n"
                                 "property float y\n"
                                 "property float z\n"
                                 "element face 2\n"
                                 "property list uchar int vertex_indices\n"
                                 "end_header\n"
                                 "0 0 0\n"
                                 "0 0 1\n"
                                 "1 0 0\n"
                                 "0 1 0\n"
                                 "3 0 1 2\n"
                                 "3 0 3 1\n";
    TEST_ASSERT(WriteTextFile(dir / "wedge.ply", plyWedge), "write wedge.ply");

    SceneData negDetScene;
    negDetScene.AddMaterial(MakeMatteMaterial(Vec3f(1.0f)));
    TEST_ASSERT(LoadPlyMesh((dir / "wedge.ply").string(), Mat4f::Scale(Vec3f(-1.0f, 1.0f, 1.0f)),
                            0u, Vec3f(0.0f), &negDetScene, false, false, false),
                "LoadPlyMesh negDet failed");
    TEST_ASSERT(negDetScene.mesh.shading[0].geomNormal.y > 0.9f,
                "negative-det xform must flip winding to preserve outward +Y geometric normal");

    SceneData dblFlipScene;
    dblFlipScene.AddMaterial(MakeMatteMaterial(Vec3f(1.0f)));
    TEST_ASSERT(LoadPlyMesh((dir / "wedge.ply").string(), Mat4f::Scale(Vec3f(-1.0f, 1.0f, 1.0f)),
                            0u, Vec3f(0.0f), &dblFlipScene, true, false, false),
                "LoadPlyMesh negDet + flipWinding failed");
    TEST_ASSERT(dblFlipScene.mesh.shading[0].geomNormal.y < -0.9f,
                "detNeg ^ flipWinding = false should keep unflipped winding");

    SceneData smoothScene;
    smoothScene.AddMaterial(MakeMatteMaterial(Vec3f(1.0f)));
    TEST_ASSERT(LoadPlyMesh((dir / "wedge.ply").string(), Mat4f::Identity(), 0u, Vec3f(0.0f),
                            &smoothScene, false, false, true),
                "LoadPlyMesh smoothNormals failed");
    const Normal3f& sn0 = smoothScene.mesh.shading[0].n0;
    TEST_ASSERT(sn0.x > 0.4f && sn0.y > 0.4f,
                "smoothNormals=true should average crease vertex normal across shared triangles");

    SceneData flatScene;
    flatScene.AddMaterial(MakeMatteMaterial(Vec3f(1.0f)));
    TEST_ASSERT(LoadPlyMesh((dir / "wedge.ply").string(), Mat4f::Identity(), 0u, Vec3f(0.0f),
                            &flatScene, false, false, false),
                "LoadPlyMesh flatNormals failed");
    TEST_ASSERT(std::fabs(flatScene.mesh.shading[0].n0.x) < 1e-4f &&
                    flatScene.mesh.shading[0].n0.y > 0.99f,
                "smoothNormals=false should emit flat face geometric normal");

    return true;
}

bool RunFbxUfbxSceneParity() {
    TempDirGuard tmp(GetTempTestRoot("fbx"));
    const fs::path& dir = tmp.dir;

    const std::string fbxSingle =
        "; FBX 7.4.0 project file\n"
        "FBXHeaderExtension:  {\n"
        "  FBXHeaderVersion: 1003\n"
        "  FBXVersion: 7400\n"
        "}\n"
        "GlobalSettings:  {\n"
        "  Version: 1000\n"
        "  Properties70:  {\n"
        "    P: \"UpAxis\", \"int\", \"Integer\", \"\",1\n"
        "    P: \"UpAxisSign\", \"int\", \"Integer\", \"\",1\n"
        "    P: \"FrontAxis\", \"int\", \"Integer\", \"\",2\n"
        "    P: \"FrontAxisSign\", \"int\", \"Integer\", \"\",1\n"
        "    P: \"CoordAxis\", \"int\", \"Integer\", \"\",0\n"
        "    P: \"CoordAxisSign\", \"int\", \"Integer\", \"\",1\n"
        "    P: \"UnitScaleFactor\", \"double\", \"Number\", \"\",1\n"
        "  }\n"
        "}\n"
        "Objects:  {\n"
        "  Geometry: 100, \"Geometry::QuadGeo\", \"Mesh\" {\n"
        "    Vertices: *12 {\n"
        "      a: -100,0,-100, 100,0,-100, 100,0,100, -100,0,100\n"
        "    }\n"
        "    PolygonVertexIndex: *4 {\n"
        "      a: 0,3,2,-2\n"
        "    }\n"
        "    LayerElementNormal: 0 {\n"
        "      Version: 101\n"
        "      MappingInformationType: \"ByPolygonVertex\"\n"
        "      ReferenceInformationType: \"Direct\"\n"
        "      Normals: *12 {\n"
        "        a: 0,1,0, 0,1,0, 0,1,0, 0,1,0\n"
        "      }\n"
        "    }\n"
        "    LayerElementUV: 0 {\n"
        "      Version: 101\n"
        "      Name: \"UVMap\"\n"
        "      MappingInformationType: \"ByPolygonVertex\"\n"
        "      ReferenceInformationType: \"Direct\"\n"
        "      UV: *8 {\n"
        "        a: 0,0, 0,1, 1,1, 1,0\n"
        "      }\n"
        "    }\n"
        "    LayerElementMaterial: 0 {\n"
        "      Version: 101\n"
        "      MappingInformationType: \"AllSame\"\n"
        "      ReferenceInformationType: \"IndexToDirect\"\n"
        "      Materials: *1 {\n"
        "        a: 0\n"
        "      }\n"
        "    }\n"
        "    Layer: 0 {\n"
        "      Version: 100\n"
        "      LayerElement: {\n"
        "        Type: \"LayerElementNormal\"\n"
        "        TypedIndex: 0\n"
        "      }\n"
        "      LayerElement: {\n"
        "        Type: \"LayerElementMaterial\"\n"
        "        TypedIndex: 0\n"
        "      }\n"
        "      LayerElement: {\n"
        "        Type: \"LayerElementUV\"\n"
        "        TypedIndex: 0\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "  Model: 200, \"Model::QuadMesh\", \"Mesh\" {\n"
        "    Version: 232\n"
        "  }\n"
        "  Material: 300, \"Material::GreenPhong\", \"\" {\n"
        "    Version: 102\n"
        "    ShadingModel: \"phong\"\n"
        "    Properties70:  {\n"
        "      P: \"DiffuseColor\", \"ColorRGB\", \"Color\", \"\",0.2,0.7,0.3\n"
        "      P: \"SpecularFactor\", \"Number\", \"\", \"A\",0.5\n"
        "      P: \"ShininessExponent\", \"Number\", \"\", \"A\",18.0\n"
        "    }\n"
        "  }\n"
        "  NodeAttribute: 400, \"NodeAttribute::KeySpot\", \"Light\" {\n"
        "    TypeFlags: \"Light\"\n"
        "    Properties70:  {\n"
        "      P: \"LightType\", \"enum\", \"\", \"\",2\n"
        "      P: \"Color\", \"Color\", \"\", \"A\",1.0,0.6,0.2\n"
        "      P: \"Intensity\", \"Number\", \"\", \"A\",250.0\n"
        "      P: \"InnerAngle\", \"Number\", \"\", \"A\",30.0\n"
        "      P: \"OuterAngle\", \"Number\", \"\", \"A\",60.0\n"
        "    }\n"
        "  }\n"
        "  Model: 401, \"Model::SpotNode\", \"Light\" {\n"
        "    Version: 232\n"
        "    Properties70:  {\n"
        "      P: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",0,400,0\n"
        "    }\n"
        "  }\n"
        "  NodeAttribute: 500, \"NodeAttribute::HeroCam\", \"Camera\" {\n"
        "    TypeFlags: \"Camera\"\n"
        "    Properties70:  {\n"
        "      P: \"Position\", \"Vector\", \"\", \"A\",0,200,600\n"
        "      P: \"UpVector\", \"Vector\", \"\", \"A\",0,1,0\n"
        "      P: \"InterestPosition\", \"Vector\", \"\", \"A\",0,0,0\n"
        "      P: \"FieldOfView\", \"FieldOfView\", \"\", \"A\",35.0\n"
        "      P: \"NearPlane\", \"Number\", \"\", \"A\",25.0\n"
        "      P: \"FarPlane\", \"Number\", \"\", \"A\",40000.0\n"
        "    }\n"
        "  }\n"
        "  Model: 501, \"Model::CamNode\", \"Camera\" {\n"
        "    Version: 232\n"
        "    Properties70:  {\n"
        "      P: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",0,200,600\n"
        "    }\n"
        "  }\n"
        "}\n"
        "Connections:  {\n"
        "  C: \"OO\",200,0\n"
        "  C: \"OO\",100,200\n"
        "  C: \"OO\",300,200\n"
        "  C: \"OO\",401,0\n"
        "  C: \"OO\",400,401\n"
        "  C: \"OO\",501,0\n"
        "  C: \"OO\",500,501\n"
        "}\n";

    TEST_ASSERT(WriteTextFile(dir / "scene.fbx", fbxSingle), "write scene.fbx");

    SceneData fbxScene;
    TEST_ASSERT(LoadFbxScene((dir / "scene.fbx").string(), &fbxScene), "LoadFbxScene failed");

    TEST_ASSERT(fbxScene.mesh.geom.size() == 2u, "FBX quad should triangulate into 2 triangles");
    float maxCoord = 0.0f;
    for (const TriGeom& g : fbxScene.mesh.geom) {
        maxCoord = std::max({maxCoord, std::fabs(g.v0.x), std::fabs(g.v1.x), std::fabs(g.v2.x),
                             std::fabs(g.v0.z), std::fabs(g.v1.z), std::fabs(g.v2.z)});
    }
    TEST_ASSERT(std::fabs(maxCoord - 1.0f) < 1e-3f,
                "FBX UnitScaleFactor 1.0 (cm) should scale 100 -> 1.0 meter");

    const uint32_t greenIdx = fbxScene.mesh.shading[0].matId;
    TEST_ASSERT(greenIdx < fbxScene.materials.size(), "FBX GreenPhong material missing");
    const GpuMaterial& greenMat = fbxScene.materials[greenIdx];
    TEST_ASSERT(std::fabs(greenMat.albedo.x - 0.2f) < 1e-3f &&
                    std::fabs(greenMat.albedo.y - 0.7f) < 1e-3f &&
                    std::fabs(greenMat.albedo.z - 0.3f) < 1e-3f,
                "FBX DiffuseColor mismatch");

    TEST_ASSERT(fbxScene.punctualLights.size() == 1u, "FBX spot light missing");
    const GpuPunctualLight& pl = fbxScene.punctualLights[0];
    TEST_ASSERT(pl.type == static_cast<uint32_t>(PunctualLightType::kSpot),
                "FBX LightType 2 must map to kSpot");
    TEST_ASSERT(std::fabs(pl.position.y - 4.0f) < 1e-3f, "FBX spot light position scale mismatch");
    TEST_ASSERT(pl.colorIntensity.x > 2.0f && pl.colorIntensity.y > 1.2f &&
                    pl.colorIntensity.z > 0.4f,
                "FBX spot light radiance mismatch");

    TEST_ASSERT(fbxScene.HasCamera(), "FBX camera missing");
    const CameraParams& cam = fbxScene.ActiveCamera();
    TEST_ASSERT(cam.type == CameraType::kPerspective, "FBX camera type mismatch");
    TEST_ASSERT(std::fabs(cam.position.y - 2.0f) < 1e-3f &&
                    std::fabs(cam.position.z - 6.0f) < 1e-3f,
                "FBX camera position mismatch");
    TEST_ASSERT(std::fabs(cam.vfovDeg - 35.0f) < 0.2f, "FBX camera vfov mismatch");
    TEST_ASSERT(std::fabs(cam.clipNear - 0.25f) < 1e-3f && std::fabs(cam.clipFar - 400.0f) < 1e-2f,
                "FBX camera near/far clip scale mismatch");

    const std::string fbxInst =
        "; FBX 7.4.0 project file\n"
        "FBXHeaderExtension:  {\n"
        "  FBXHeaderVersion: 1003\n"
        "  FBXVersion: 7400\n"
        "}\n"
        "GlobalSettings:  {\n"
        "  Version: 1000\n"
        "  Properties70:  {\n"
        "    P: \"UnitScaleFactor\", \"double\", \"Number\", \"\",100\n"
        "  }\n"
        "}\n"
        "Objects:  {\n"
        "  Geometry: 100, \"Geometry::SharedTri\", \"Mesh\" {\n"
        "    Vertices: *9 {\n"
        "      a: 0,0,0, 100,0,0, 0,100,0\n"
        "    }\n"
        "    PolygonVertexIndex: *3 {\n"
        "      a: 0,1,-3\n"
        "    }\n"
        "  }\n"
        "  Model: 200, \"Model::InstA\", \"Mesh\" {\n"
        "    Version: 232\n"
        "    Properties70:  {\n"
        "      P: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",-200,0,0\n"
        "    }\n"
        "  }\n"
        "  Model: 201, \"Model::InstB\", \"Mesh\" {\n"
        "    Version: 232\n"
        "    Properties70:  {\n"
        "      P: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",200,0,0\n"
        "    }\n"
        "  }\n"
        "  Material: 300, \"Material::Flat\", \"\" {\n"
        "    Version: 102\n"
        "    Properties70:  {\n"
        "      P: \"DiffuseColor\", \"ColorRGB\", \"Color\", \"\",0.8,0.8,0.8\n"
        "    }\n"
        "  }\n"
        "}\n"
        "Connections:  {\n"
        "  C: \"OO\",200,0\n"
        "  C: \"OO\",201,0\n"
        "  C: \"OO\",100,200\n"
        "  C: \"OO\",100,201\n"
        "  C: \"OO\",300,200\n"
        "  C: \"OO\",300,201\n"
        "}\n";
    TEST_ASSERT(WriteTextFile(dir / "inst.fbx", fbxInst), "write inst.fbx");
    SceneData fbxInstScene;
    TEST_ASSERT(LoadFbxScene((dir / "inst.fbx").string(), &fbxInstScene),
                "LoadFbxScene inst failed");
    TEST_ASSERT(fbxInstScene.blasMeshes.size() == 1u && fbxInstScene.instances.size() == 2u,
                "FBX shared geometry must emit 1 BLAS + 2 instances");

    return true;
}

void AppendLeF32(std::vector<uint8_t>* out, float v) {
    uint8_t buf[4]{};
    std::memcpy(buf, &v, 4u);
    out->insert(out->end(), buf, buf + 4u);
}

bool RunStlBinaryWithSolidHeaderAndAscii() {
    TempDirGuard tmp(GetTempTestRoot("stl"));
    const fs::path& dir = tmp.dir;

    std::vector<uint8_t> binBytes(84u, 0u);
    const char* trickyHeader = "solid tricky_binary_stl_header";
    std::memcpy(binBytes.data(), trickyHeader, std::strlen(trickyHeader));
    const uint32_t triCount = 2u;
    std::memcpy(binBytes.data() + 80u, &triCount, 4u);

    auto pushTri = [&](float nx, float ny, float nz, float x0, float y0, float z0, float x1,
                       float y1, float z1, float x2, float y2, float z2) {
        AppendLeF32(&binBytes, nx);
        AppendLeF32(&binBytes, ny);
        AppendLeF32(&binBytes, nz);
        AppendLeF32(&binBytes, x0);
        AppendLeF32(&binBytes, y0);
        AppendLeF32(&binBytes, z0);
        AppendLeF32(&binBytes, x1);
        AppendLeF32(&binBytes, y1);
        AppendLeF32(&binBytes, z1);
        AppendLeF32(&binBytes, x2);
        AppendLeF32(&binBytes, y2);
        AppendLeF32(&binBytes, z2);
        binBytes.push_back(0u);
        binBytes.push_back(0u);
    };

    pushTri(0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f);
    pushTri(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f);
    TEST_ASSERT(binBytes.size() == 84u + 50u * 2u, "binary STL test payload size check");
    TEST_ASSERT(WriteBinaryBytes(dir / "solid_bin.stl", binBytes), "write solid_bin.stl");

    SceneData binScene;
    TEST_ASSERT(LoadStlScene((dir / "solid_bin.stl").string(), &binScene),
                "LoadStlScene binary with 'solid ' header failed");
    TEST_ASSERT(binScene.mesh.geom.size() == 2u, "expected 2 binary STL triangles");
    TEST_ASSERT(binScene.mesh.shading[0].n0.z > 0.99f,
                "binary STL tri 0 should preserve stored normal (0,0,1)");
    TEST_ASSERT(binScene.mesh.shading[1].n0.y > 0.99f,
                "binary STL tri 1 with zero stored normal must fall back to geometric +Y normal");
    TEST_ASSERT(binScene.materials.size() == 1u &&
                    binScene.materials[0].type == static_cast<uint32_t>(MaterialType::kPrincipled),
                "STL default material must be Principled");

    const std::string asciiStl = "solid wedge\n"
                                 "  facet normal 0 0 1\n"
                                 "    outer loop\n"
                                 "      vertex 0 0 0\n"
                                 "      vertex 2 0 0\n"
                                 "      vertex 0 3 0\n"
                                 "    endloop\n"
                                 "  endfacet\n"
                                 "  facet normal 0 0 0\n"
                                 "    outer loop\n"
                                 "      vertex 2 0 0\n"
                                 "      vertex 2 3 0\n"
                                 "      vertex 0 3 0\n"
                                 "    endloop\n"
                                 "  endfacet\n"
                                 "endsolid wedge\n";
    TEST_ASSERT(WriteTextFile(dir / "ascii.stl", asciiStl), "write ascii.stl");

    SceneData asciiScene;
    TEST_ASSERT(LoadStlScene((dir / "ascii.stl").string(), &asciiScene),
                "LoadStlScene ASCII failed");
    TEST_ASSERT(asciiScene.mesh.geom.size() == 2u, "expected 2 ASCII STL triangles");
    TEST_ASSERT(std::fabs(asciiScene.mesh.geom[0].v1.x - 2.0f) < 1e-4f &&
                    std::fabs(asciiScene.mesh.geom[1].v1.y - 3.0f) < 1e-4f,
                "ASCII STL vertex coordinates mismatch");
    TEST_ASSERT(asciiScene.mesh.shading[0].n0.z > 0.99f && asciiScene.mesh.shading[1].n0.z > 0.99f,
                "ASCII STL triangle normals mismatch");

    return true;
}

} // namespace

bool TestP33MeshFormatsParityHost() {
    struct SubTest {
        const char* name;
        bool (*fn)();
    };
    const SubTest suite[] = {
        {"ObjMtlAllMapsTexOptsAndDisplacement", RunObjMtlAllMapsTexOptsAndDisplacement},
        {"ObjDissolveGlassSmoothingGroupsAndVertexColors",
         RunObjDissolveGlassSmoothingGroupsAndVertexColors},
        {"PlyParityFormats", RunPlyParityFormats},
        {"FbxUfbxSceneParity", RunFbxUfbxSceneParity},
        {"StlBinaryWithSolidHeaderAndAscii", RunStlBinaryWithSolidHeaderAndAscii},
    };
    for (const SubTest& t : suite) {
        if (!t.fn()) {
            std::fprintf(stderr, "[FAIL] P3.3 MeshFormats subtest: %s\n", t.name);
            return false;
        }
        std::printf("[PASS] P3.3 MeshFormats: %s\n", t.name);
    }
    return true;
}

} // namespace pbrt_tests
