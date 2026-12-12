#include "test_harness.hpp"

#include "core/math.cuh"
#include "core/transform.hpp"
#include "lights/light_bvh.cuh"
#include "materials/material.cuh"
#include "scene/loaders/usd_loader.hpp"
#include "scene/scene.hpp"

#include <lightusd-next.hh>
#include <writer/usdc-writer.hh>
#include <writer/usdz-writer.hh>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace pbrt_tests {
namespace {

namespace lusd = lightusd::next;
namespace fs = std::filesystem;

struct TempDirGuard {
    fs::path dir;
    explicit TempDirGuard(fs::path d) : dir(std::move(d)) {
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        if (!dir.empty()) {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    }
    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
};

bool WriteTextFile(const fs::path& p, const std::string& content) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    return ofs.good();
}

bool WriteBinaryFile(const fs::path& p, const std::vector<uint8_t>& bytes) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    return ofs.good();
}

std::vector<uint8_t> MakeSolidPpmBytes(uint8_t r, uint8_t g, uint8_t b, int w = 2, int h = 2) {
    std::string hdr = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    std::vector<uint8_t> out(hdr.begin(), hdr.end());
    for (int i = 0; i < w * h; ++i) {
        out.push_back(r);
        out.push_back(g);
        out.push_back(b);
    }
    return out;
}

std::string MakeSimpleIesText() {
    return "IESNA:LM-63-2002\n"
           "[TEST] TestSpot\n"
           "TILT=NONE\n"
           "1 1000 1.0 3 1 1 1 0.1 0.1 0.0\n"
           "1.0 1.0 100\n"
           "0 45 90\n"
           "0\n"
           "1000 400 0\n";
}

bool Near(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

bool NearVec(const pbrt::Vec3f& a, const pbrt::Vec3f& b, float eps = 1e-4f) {
    return Near(a.x, b.x, eps) && Near(a.y, b.y, eps) && Near(a.z, b.z, eps);
}

bool NearPt(const pbrt::Point3f& a, const pbrt::Point3f& b, float eps = 1e-4f) {
    return Near(a.x, b.x, eps) && Near(a.y, b.y, eps) && Near(a.z, b.z, eps);
}

bool VerifyUsdcAndUsdzEmbeddedLoading(const fs::path& rootDir) {
    const fs::path work = rootDir / "usdc_usdz";
    TempDirGuard guard(work);

    const std::string usdcSourceUsda = R"(#usda 1.0
def Material "CrateMat" {
    token outputs:surface.connect = </CrateMat/Surf.outputs:surface>
    def Shader "Surf" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.2, 0.7, 0.3)
        float inputs:metallic = 0.25
        float inputs:roughness = 0.35
    }
}
def Mesh "CrateTri" {
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    texCoord2f[] primvars:st = [(0.1, 0.2), (0.8, 0.2), (0.1, 0.9)] (
        interpolation = "faceVarying"
    )
    rel material:binding = </CrateMat>
}
)";
    lusd::Stage stage;
    std::string warn, err;
    TEST_ASSERT(lusd::LoadUSDFromMemory(reinterpret_cast<const uint8_t*>(usdcSourceUsda.data()),
                                        usdcSourceUsda.size(), &stage, lusd::LoadUSDOptions{},
                                        &warn, &err),
                "Failed to parse USDA stage before writing binary USDC");

    const fs::path usdcPath = work / "crate.usdc";
    auto usdcRes = lusd::WriteUSDCToFile(usdcPath.string(), stage);
    TEST_ASSERT(usdcRes.success, "WriteUSDCToFile failed");

    pbrt::SceneData scUsdc;
    TEST_ASSERT(pbrt::LoadUsdScene(usdcPath.string(), &scUsdc), "LoadUsdScene failed on .usdc");
    TEST_ASSERT(scUsdc.mesh.geom.size() == 1u && scUsdc.materials.size() >= 2u,
                "Expected 1 triangle and material from .usdc");
    const pbrt::TriShading& tsUsdc = scUsdc.mesh.shading[0];
    TEST_ASSERT(Near(tsUsdc.uv0.x, 0.1f) && Near(tsUsdc.uv0.y, 0.2f) && Near(tsUsdc.uv1.x, 0.8f) &&
                    Near(tsUsdc.uv2.y, 0.9f),
                "USDC faceVarying UVs mismatch");
    const pbrt::GpuMaterial& gmUsdc = scUsdc.materials[tsUsdc.matId];
    TEST_ASSERT(NearVec(gmUsdc.albedo, {0.2f, 0.7f, 0.3f}) && Near(gmUsdc.metallic, 0.25f) &&
                    Near(gmUsdc.roughness, 0.35f),
                "USDC material mismatch");

    const std::string usdzRootUsda = R"(#usda 1.0
def Material "PkgTexMat" {
    token outputs:surface.connect = </PkgTexMat/Surf.outputs:surface>
    def Shader "Surf" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor.connect = </PkgTexMat/Tex.outputs:rgb>
        float inputs:roughness = 0.4
    }
    def Shader "Tex" {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @textures/green_tile.ppm@
        float2 inputs:st.connect = </PkgTexMat/PrimUV.outputs:result>
    }
    def Shader "PrimUV" {
        uniform token info:id = "UsdPrimvarReader_float2"
        string inputs:varname = "st"
    }
}
def Material "PkgMtlxMat" {
    asset inputs:mtlx:sourceAsset = @materials/red_coat.mtlx@
}
def Mesh "PkgQuad" {
    point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    int[] faceVertexCounts = [3, 3]
    int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
    texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)] (
        interpolation = "faceVarying"
    )
    def GeomSubset "LeftHalf" {
        uniform token elementType = "face"
        int[] indices = [0]
        rel material:binding = </PkgTexMat>
    }
    def GeomSubset "RightHalf" {
        uniform token elementType = "face"
        int[] indices = [1]
        rel material:binding = </PkgMtlxMat>
    }
}
def DiskLight "PkgIesLight" {
    float inputs:radius = 0.5
    float inputs:intensity = 8.0
    asset inputs:shaping:ies:file = @lights/spot.ies@
}
)";
    lusd::Stage usdzStage;
    TEST_ASSERT(lusd::LoadUSDFromMemory(reinterpret_cast<const uint8_t*>(usdzRootUsda.data()),
                                        usdzRootUsda.size(), &usdzStage, lusd::LoadUSDOptions{},
                                        &warn, &err),
                "Failed to parse USDZ root USDA");
    std::vector<uint8_t> rootUsdcBytes;
    auto memUsdcRes = lusd::WriteUSDCToMemory(rootUsdcBytes, usdzStage);
    TEST_ASSERT(memUsdcRes.success && !rootUsdcBytes.empty(), "WriteUSDCToMemory failed");

    const std::string mtlxXml = R"(<?xml version="1.0"?>
<materialx version="1.38">
  <open_pbr_surface name="RedCoatSurf" type="surfaceshader">
    <input name="base_color" type="color3" value="0.9, 0.1, 0.1" />
    <input name="coat_weight" type="float" value="0.7" />
  </open_pbr_surface>
  <surfacematerial name="RedCoatMat" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="RedCoatSurf" />
  </surfacematerial>
</materialx>
)";
    std::map<std::string, std::vector<uint8_t>> pkgAssets;
    pkgAssets["textures/green_tile.ppm"] = MakeSolidPpmBytes(0u, 255u, 0u);
    const std::string iesTxt = MakeSimpleIesText();
    pkgAssets["lights/spot.ies"] = std::vector<uint8_t>(iesTxt.begin(), iesTxt.end());
    pkgAssets["materials/red_coat.mtlx"] = std::vector<uint8_t>(mtlxXml.begin(), mtlxXml.end());

    std::vector<uint8_t> usdzBytes;
    auto usdzRes = lusd::WriteUSDZFromUSDCAndAssetsToMemory(usdzBytes, rootUsdcBytes.data(),
                                                            rootUsdcBytes.size(), pkgAssets);
    TEST_ASSERT(usdzRes.success && !usdzBytes.empty(), "WriteUSDZFromUSDCAndAssetsToMemory failed");

    const fs::path usdzPath = work / "archive.usdz";
    TEST_ASSERT(WriteBinaryFile(usdzPath, usdzBytes), "Failed writing test .usdz");

    pbrt::SceneData scUsdz;
    TEST_ASSERT(pbrt::LoadUsdScene(usdzPath.string(), &scUsdz), "LoadUsdScene failed on .usdz");
    TEST_ASSERT(scUsdz.mesh.geom.size() == 2u, "Expected 2 triangles from .usdz");
    const uint32_t m0 = scUsdz.mesh.shading[0].matId;
    const uint32_t m1 = scUsdz.mesh.shading[1].matId;
    TEST_ASSERT(m0 != m1, "USDZ GeomSubsets should assign different material IDs");
    TEST_ASSERT(scUsdz.materials[m0].albedoTexId >= 0,
                "USDZ embedded texture did not bind to albedoTexId");
    const pbrt::HostTexture& embTex = scUsdz.textures[scUsdz.materials[m0].albedoTexId];
    TEST_ASSERT(embTex.width == 2u && embTex.height == 2u && !embTex.rgba8.empty() &&
                    embTex.rgba8[1] > 200u && embTex.rgba8[0] < 20u,
                "USDZ embedded green texture pixels mismatch");
    TEST_ASSERT(scUsdz.materials[m1].albedo.x > 0.7f && scUsdz.materials[m1].clearcoat > 0.5f,
                "USDZ embedded MaterialX material properties mismatch");
    TEST_ASSERT(scUsdz.punctualLights.size() == 1u &&
                    static_cast<pbrt::PunctualLightType>(scUsdz.punctualLights[0].type) ==
                        pbrt::PunctualLightType::kDisk &&
                    scUsdz.punctualLights[0].ProfileTexId() >= 0,
                "USDZ embedded IES on DiskLight failed");
    return true;
}

bool VerifyCompositionArcs(const fs::path& rootDir) {
    const fs::path work = rootDir / "composition";
    TempDirGuard guard(work);

    TEST_ASSERT(WriteTextFile(work / "sublayer_floor.usda", R"(#usda 1.0
def Mesh "SubFloor" {
    point3f[] points = [(-1, 0, -1), (1, 0, -1), (0, 0, 1)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
}
)"),
                "Failed writing sublayer_floor.usda");

    TEST_ASSERT(WriteTextFile(work / "ref_variants.usda", R"(#usda 1.0
def Xform "Prop" (
    variants = {
        string geo = "tall"
    }
    prepend variantSets = "geo"
) {
    variantSet "geo" = {
        "short" {
            def Mesh "Bar" {
                point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
                int[] faceVertexCounts = [3]
                int[] faceVertexIndices = [0, 1, 2]
            }
        }
        "tall" {
            def Mesh "Bar" {
                point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 5, 0)]
                int[] faceVertexCounts = [3]
                int[] faceVertexIndices = [0, 1, 2]
            }
        }
    }
}
)"),
                "Failed writing ref_variants.usda");

    TEST_ASSERT(WriteTextFile(work / "payload_item.usda", R"(#usda 1.0
def Mesh "PayMesh" {
    point3f[] points = [(10, 0, 0), (11, 0, 0), (10, 2, 0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
}
)"),
                "Failed writing payload_item.usda");

    const std::string rootUsda = R"(#usda 1.0
(
    subLayers = [
        @sublayer_floor.usda@
    ]
)
class Material "_BaseLook" {
    token outputs:surface.connect = </_BaseLook/Surf.outputs:surface>
    def Shader "Surf" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.1, 0.2, 0.85)
        float inputs:roughness = 0.15
    }
}
def Material "InheritedMat" (
    inherits = </_BaseLook>
) {
    over "Surf" {
        float inputs:metallic = 0.75
    }
}
over "SubFloor" {
    rel material:binding = </InheritedMat>
}
def Xform "RefHost" (
    references = @ref_variants.usda@</Prop>
) {
    double3 xformOp:translate = (2, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
def "PayHost" (
    payload = @payload_item.usda@</PayMesh>
) {
}
)";
    const fs::path rootPath = work / "root.usda";
    TEST_ASSERT(WriteTextFile(rootPath, rootUsda), "Failed writing root.usda");

    pbrt::SceneData scFile;
    TEST_ASSERT(pbrt::LoadUsdScene(rootPath.string(), &scFile),
                "LoadUsdScene failed on composed stage");
    TEST_ASSERT(scFile.mesh.geom.size() == 3u,
                "Expected 3 triangles across subLayer, reference+variant, and payload");

    bool foundFloorMat = false;
    bool foundTallVariant = false;
    bool foundPayload = false;
    for (size_t i = 0u; i < scFile.mesh.geom.size(); ++i) {
        const pbrt::TriGeom& tg = scFile.mesh.geom[i];
        const pbrt::GpuMaterial& gm = scFile.materials[scFile.mesh.shading[i].matId];
        if (Near(tg.v0.y, 0.0f) && Near(tg.v2.z, 1.0f) && Near(gm.albedo.z, 0.85f) &&
            Near(gm.metallic, 0.75f)) {
            foundFloorMat = true;
        }
        if (Near(tg.v0.x, 2.0f) && Near(tg.v2.y, 5.0f)) {
            foundTallVariant = true;
        }
        if (Near(tg.v0.x, 10.0f) && Near(tg.v2.y, 2.0f)) {
            foundPayload = true;
        }
    }
    TEST_ASSERT(foundFloorMat && foundTallVariant && foundPayload,
                "Missing composed sublayer/inherits/over, variantSet, or payload mesh");

    pbrt::SceneData scStr;
    TEST_ASSERT(pbrt::LoadUsdFromString(rootUsda, work.string(), &scStr) &&
                    scStr.mesh.geom.size() == 3u,
                "LoadUsdFromString failed to compose external arcs from baseDir");
    return true;
}

bool VerifyPointInstancerAndMotion() {
    const std::string usd = R"(#usda 1.0
(
    startTimeCode = 0
    endTimeCode = 1
)
def PointInstancer "Scatter" {
    rel prototypes = [</Scatter/Protos/TriProto>, </Scatter/Protos/CubeProto>]
    int[] protoIndices = [0, 1, 0, 1]
    int64[] invisibleIds = [2]
    point3f[] positions.timeSamples = {
        0: [(1, 0, 0), (0, 2, 0), (99, 99, 99), (-2, 0, 0)],
        1: [(3, 0, 0), (0, 4, 0), (99, 99, 99), (-2, 0, 0)],
    }
    quath[] orientations = [
        (0.7071068, 0, 0, 0.7071068),
        (1, 0, 0, 0),
        (1, 0, 0, 0),
        (1, 0, 0, 0),
    ]
    float3[] scales = [(2, 1, 1), (0.5, 0.5, 0.5), (1, 1, 1), (1, 1, 1)]
    def Scope "Protos" {
        def Mesh "TriProto" {
            point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
        }
        def Cube "CubeProto" {
            double size = 2.0
        }
    }
}
)";
    pbrt::SceneData sc;
    TEST_ASSERT(pbrt::LoadUsdFromString(usd, "", &sc), "PointInstancer LoadUsdFromString failed");
    TEST_ASSERT(sc.mesh.geom.empty(),
                "Prototypes nested under PointInstancer must not leak into scene flat mesh");
    TEST_ASSERT(sc.blasMeshes.size() == 2u, "Expected 2 PointInstancer prototype BLASes");
    TEST_ASSERT(sc.instances.size() == 3u,
                "Expected 3 visible instances (invisibleIds=[2] omitted)");
    TEST_ASSERT(sc.instances[0].blasIdx == 0u && sc.instances[1].blasIdx == 1u &&
                    sc.instances[2].blasIdx == 1u,
                "Instance protoIndices mismatch after invisibleIds filter");

    pbrt::Point3f pMoved =
        sc.instances[0].objToWorld.TransformPoint(pbrt::Point3f(1.0f, 0.0f, 0.0f));
    TEST_ASSERT(NearPt(pMoved, {1.0f, 2.0f, 0.0f}, 1e-2f),
                "PointInstancer TRS with quath orientation and scale mismatch");

    TEST_ASSERT(sc.instanceKeyTransforms.size() >= 2u && sc.instanceKeyTransforms[0].size() == 3u &&
                    sc.instanceKeyTransforms.back().size() == 3u,
                "PointInstancer timeSamples did not populate instanceKeyTransforms");
    pbrt::Point3f pEnd =
        sc.instanceKeyTransforms.back()[0].TransformPoint(pbrt::Point3f(0.0f, 0.0f, 0.0f));
    TEST_ASSERT(NearPt(pEnd, {3.0f, 0.0f, 0.0f}, 1e-3f),
                "PointInstancer end keyframe translation mismatch");
    return true;
}

bool VerifyStageMetaXformsAndVisibility() {
    const std::string usd = R"(#usda 1.0
(
    upAxis = "Z"
    metersPerUnit = 0.01
)
def Xform "HiddenRoot" {
    token visibility = "invisible"
    def Mesh "HiddenChild" {
        point3f[] points = [(0, 0, 0), (100, 0, 0), (0, 100, 0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
    }
}
def Xform "ParentX" {
    double3 xformOp:translate = (500, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def Mesh "UnitTestTri" {
        double3 xformOp:translate = (100, 200, 300)
        quatf xformOp:orient = (0.7071068, 0, 0, 0.7071068)
        double3 xformOp:translate:offset = (50, 0, 0)
        uniform token[] xformOpOrder = ["!resetXformStack!", "xformOp:translate", "xformOp:orient", "!invert!xformOp:translate:offset"]
        point3f[] points = [(0, 0, 0), (100, 0, 0), (0, 100, 0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
    }
}
)";
    pbrt::SceneData sc;
    TEST_ASSERT(pbrt::LoadUsdFromString(usd, "", &sc), "Z-up cm scene failed to load");
    TEST_ASSERT(sc.mesh.geom.size() == 1u,
                "Invisible subtree should be omitted leaving 1 triangle");
    TEST_ASSERT(
        NearPt(sc.mesh.geom[0].v0, {1.0f, 3.0f, -1.5f}, 1e-2f),
        "Stage upAxis/metersPerUnit/xformOpOrder(!resetXformStack!, orient, !invert!) mismatch");
    return true;
}

bool VerifyPrimvarsOrientationAndEmissiveMesh() {
    const std::string usd = R"(#usda 1.0
def Material "EmitMat" {
    token outputs:surface.connect = </EmitMat/Surf.outputs:surface>
    def Shader "Surf" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.1, 0.1, 0.1)
        color3f inputs:emissiveColor = (3.0, 1.5, 0.25)
    }
}
def Mesh "AuthorMesh" {
    uniform token orientation = "leftHanded"
    bool doubleSided = true
    point3f[] points = [(0, 0, 0), (2, 0, 0), (0, 2, 0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    normal3f[] primvars:normals = [(0.6, 0.8, 0.0), (0.0, 1.0, 0.0), (0.0, 0.6, 0.8)] (
        interpolation = "faceVarying"
    )
    texCoord2f[] primvars:st = [(0.9, 0.1), (0.2, 0.8), (0.5, 0.5)]
    int[] primvars:st:indices = [2, 0, 1]
    texCoord2f[] primvars:st1 = [(0.1, 0.1), (0.9, 0.1), (0.1, 0.9)] (
        interpolation = "vertex"
    )
    color3f[] primvars:displayColor = [(1.0, 0.0, 0.0)] (
        interpolation = "constant"
    )
    rel material:binding = </EmitMat>
}
)";
    pbrt::SceneData sc;
    TEST_ASSERT(pbrt::LoadUsdFromString(usd, "", &sc), "AuthorMesh failed to load");
    TEST_ASSERT(sc.mesh.geom.size() == 1u && sc.mesh.vertexExtra.size() == 1u,
                "Expected 1 triangle + vertexExtra");

    const pbrt::TriShading& ts = sc.mesh.shading[0];
    TEST_ASSERT(ts.geomNormal.z < -0.99f, "orientation=leftHanded did not reverse winding");
    TEST_ASSERT(NearVec(pbrt::Vec3f(ts.n0), {0.6f, 0.8f, 0.0f}, 1e-3f) &&
                    NearVec(pbrt::Vec3f(ts.n1), {0.0f, 0.6f, 0.8f}, 1e-3f) &&
                    NearVec(pbrt::Vec3f(ts.n2), {0.0f, 1.0f, 0.0f}, 1e-3f),
                "faceVarying normals were overwritten or lost");
    TEST_ASSERT(Near(ts.uv0.x, 0.5f) && Near(ts.uv1.x, 0.2f) && Near(ts.uv2.x, 0.9f),
                "Indexed primvars:st:indices mismatch");

    const pbrt::TriVertexExtra& ve = sc.mesh.vertexExtra[0];
    TEST_ASSERT((ve.extraFlags & pbrt::kTriExtraUv1) != 0u &&
                    (ve.extraFlags & pbrt::kTriExtraVcol) != 0u && Near(ve.uv1_0.x, 0.1f) &&
                    (ve.vcol0 & 0xFFu) == 255u && ((ve.vcol0 >> 8u) & 0xFFu) == 0u,
                "st1 or displayColor vertexExtra failed");

    const pbrt::GpuMaterial& gm = sc.materials[ts.matId];
    TEST_ASSERT((gm.flags & pbrt::kMatFlagDoubleSided) != 0u &&
                    (gm.flags & pbrt::kMatFlagHasExt) != 0u && ts.matId < sc.materialExt.size() &&
                    NearVec(sc.materialExt[ts.matId].emissionColor, {3.0f, 1.5f, 0.25f}),
                "doubleSided flag or matExt.emissionColor mismatch");
    TEST_ASSERT(sc.areaLights.size() == 1u && ts.lightId == 0 &&
                    NearVec(sc.areaLights[0].radiance, {3.0f, 1.5f, 0.25f}),
                "emissiveColor failed to register SceneData::areaLights");
    return true;
}

bool VerifyCameraDeformAndLightsAndMaterials(const fs::path& rootDir) {
    const fs::path work = rootDir / "lights_cam_mat";
    TempDirGuard guard(work);
    TEST_ASSERT(WriteBinaryFile(work / "occ.ppm", MakeSolidPpmBytes(128u, 128u, 128u)),
                "Failed writing occ.ppm");
    TEST_ASSERT(WriteBinaryFile(work / "uv1_col.ppm", MakeSolidPpmBytes(0u, 100u, 255u)),
                "Failed writing uv1_col.ppm");

    const std::string usd = R"(#usda 1.0
(
    startTimeCode = 0
    endTimeCode = 1
)
def Xform "MoveGrp" {
    double3 xformOp:translate.timeSamples = {
        0: (0, 0, 0),
        1: (4, 0, 0),
    }
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def Mesh "DeformTri" {
        point3f[] points.timeSamples = {
            0: [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
            1: [(0, 0, 0), (1, 0, 0), (0, 3, 0)],
        }
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        rel material:binding = </PrevMat>
    }
}
def Mesh "MtlxInlineMesh" {
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    rel material:binding = </MtlxMat>
}
def Material "PrevMat" {
    token outputs:surface.connect = </PrevMat/NG.outputs:surf>
    def NodeGraph "NG" {
        token outputs:surf.connect = </PrevMat/Prev.outputs:surface>
    }
    def Shader "Prev" {
        uniform token info:id = "UsdPreviewSurface"
        int inputs:useSpecularWorkflow = 1
        color3f inputs:specularColor = (0.9, 0.8, 0.7)
        color3f inputs:diffuseColor.connect = </PrevMat/TexUv1.outputs:rgb>
        float inputs:occlusion.connect = </PrevMat/TexOcc.outputs:r>
    }
    def Shader "TexUv1" {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @uv1_col.ppm@
        float2 inputs:st.connect = </PrevMat/Uv1Reader.outputs:result>
    }
    def Shader "Uv1Reader" {
        uniform token info:id = "UsdPrimvarReader_float2"
        string inputs:varname = "st1"
    }
    def Shader "TexOcc" {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @occ.ppm@
        float4 inputs:scale = (0.75, 0.75, 0.75, 1.0)
    }
}
def Material "MtlxMat" {
    token outputs:mtlx:surface.connect = </MtlxMat/MtlxSurf.outputs:out>
    def Shader "MtlxSurf" {
        uniform token info:id = "ND_open_pbr_surface_surfaceshader"
        color3f inputs:base_color.connect = </MtlxMat/NdImg.outputs:out>
        float inputs:coat_weight = 0.6
        float inputs:transmission_weight = 0.2
    }
    def Shader "NdImg" {
        uniform token info:id = "ND_image_color3"
        asset inputs:file = @uv1_col.ppm@
        float2 inputs:texcoord.connect = </MtlxMat/NdTc1.outputs:out>
    }
    def Shader "NdTc1" {
        uniform token info:id = "ND_texcoord_vector2"
        int inputs:index = 1
    }
}
def Camera "OrthoAnimCam" {
    token projection = "orthographic"
    float horizontalAperture = 40.0
    float verticalAperture = 20.0
    float horizontalApertureOffset = 5.0
    float2 clippingRange = (0.5, 500.0)
    double shutter:open = 0.1
    double shutter:close = 0.9
    double3 xformOp:translate.timeSamples = {
        0: (0, 2, 10),
        1: (2, 2, 10),
    }
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
def DistantLight "Sun" {
    float inputs:intensity = 4.0
    float inputs:angle = 2.0
    double3 xformOp:rotateXYZ = (-90, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
}
def DomeLight "WarmDome" {
    float inputs:intensity = 2.0
    bool inputs:enableColorTemperature = true
    float inputs:colorTemperature = 3000.0
}
def DiskLight "ShapedDisk" {
    float inputs:radius = 0.75
    float inputs:intensity = 10.0
    bool inputs:normalize = true
    float inputs:shaping:focus = 2.0
}
)";
    pbrt::SceneData sc;
    TEST_ASSERT(pbrt::LoadUsdFromString(usd, work.string(), &sc),
                "Lights/Camera/Material USD failed to load");

    TEST_ASSERT(sc.triMotion.size() == 2u && sc.triKeyVerts.size() >= 2u,
                "Expected triMotion + triKeyVerts for animated Mesh");
    TEST_ASSERT(NearPt(pbrt::Point3f(sc.triKeyVerts.back()[0]), {4.0f, 0.0f, 0.0f}) &&
                    NearPt(pbrt::Point3f(sc.triKeyVerts.back()[2]), {4.0f, 3.0f, 0.0f}),
                "Animated mesh end vertex positions mismatch");

    TEST_ASSERT(sc.cameras.size() == 1u, "Expected 1 camera");
    const pbrt::CameraParams& cam = sc.cameras[0].params;
    TEST_ASSERT(cam.type == pbrt::CameraType::kOrthographic && cam.hasScreenWindow &&
                    Near(cam.screenWindow[0], -1.5f) && Near(cam.screenWindow[1], 2.5f) &&
                    Near(cam.screenWindow[2], -1.0f) && Near(cam.screenWindow[3], 1.0f),
                "Orthographic screenWindow from apertures/offset mismatch");
    TEST_ASSERT(Near(cam.clipNear, 0.5f) && Near(cam.clipFar, 500.0f) &&
                    Near(cam.shutterOpen, 0.1f) && Near(cam.shutterClose, 0.9f),
                "Camera clippingRange or shutter mismatch");
    TEST_ASSERT(cam.motionKeyframes.size() >= 2u &&
                    cam.motionKeyframes.back().position.x >
                        cam.motionKeyframes.front().position.x + 1.0f,
                "Camera timeSamples failed to populate motionKeyframes");

    TEST_ASSERT(sc.punctualLights.size() == 2u, "Expected DistantLight + DiskLight");
    const pbrt::GpuPunctualLight& sun = sc.punctualLights[0];
    TEST_ASSERT(
        static_cast<pbrt::PunctualLightType>(sun.type) == pbrt::PunctualLightType::kDirectional &&
            sun.direction.y < -0.99f && Near(sun.cosOuter, std::cos(pbrt::Radians(1.0f)), 1e-4f),
        "DistantLight rotated -Z direction or angle mismatch");

    const pbrt::GpuPunctualLight& dsk = sc.punctualLights[1];
    const float expectedNormRad = 10.0f / (pbrt::kPi * 0.75f * 0.75f);
    TEST_ASSERT(static_cast<pbrt::PunctualLightType>(dsk.type) == pbrt::PunctualLightType::kDisk &&
                    Near(dsk.radius, 0.75f) && Near(dsk.colorIntensity.x, expectedNormRad, 1e-2f),
                "DiskLight radius/normalize/ShapingAPI finite disk preservation failed");

    TEST_ASSERT(sc.infiniteLights.size() == 1u &&
                    sc.infiniteLights[0].tint.x > sc.infiniteLights[0].tint.z * 2.0f,
                "DomeLight 3000K Planckian colorTemperature tint mismatch");

    const pbrt::GpuMaterial& gmPrev = sc.materials[sc.mesh.shading[0].matId];
    const pbrt::GpuMaterialExt& extPrev = sc.materialExt[sc.mesh.shading[0].matId];
    TEST_ASSERT(gmPrev.albedoTexId >= 0 && (extPrev.uvSetMask & 1u) != 0u &&
                    extPrev.occlusionTexId >= 0 && Near(extPrev.occlusionStrength, 0.75f) &&
                    NearVec(gmPrev.specular, {0.9f, 0.8f, 0.7f}),
                "UsdPreviewSurface NodeGraph, st1 uvSetMask, specularColor, or occlusion mismatch");
    const pbrt::GpuMaterial& gmMtlx = sc.materials[sc.mesh.shading[1].matId];
    const pbrt::GpuMaterialExt& extMtlx = sc.materialExt[sc.mesh.shading[1].matId];
    TEST_ASSERT(gmMtlx.albedoTexId >= 0 && (extMtlx.uvSetMask & 1u) != 0u &&
                    Near(gmMtlx.clearcoat, 0.6f) && Near(extMtlx.transmissionWeight, 0.2f),
                "Inline ND_open_pbr_surface + ND_image + ND_texcoord(1) mismatch");
    return true;
}

bool VerifyPrimitivesTransform2dAndFallback() {
    const std::string usd = R"(#usda 1.0
def Material "XfMat" {
    token outputs:surface.connect = </XfMat/Surf.outputs:surface>
    def Shader "Surf" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor.connect = </XfMat/MissTex.outputs:rgb>
        float inputs:roughness.connect = </XfMat/TransTex.outputs:r>
    }
    def Shader "MissTex" {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @does_not_exist_p33.png@
        float4 inputs:fallback = (0.25, 0.75, 0.5, 1.0)
        float2 inputs:st.connect = </XfMat/Xf2d.outputs:result>
    }
    def Shader "TransTex" {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @does_not_exist_p33_r.png@
        float4 inputs:fallback = (0.33, 0.33, 0.33, 1.0)
        float2 inputs:st.connect = </XfMat/Xf2d.outputs:result>
    }
    def Shader "Xf2d" {
        uniform token info:id = "UsdTransform2d"
        float2 inputs:scale = (2.0, 3.0)
        float inputs:rotation = 45.0
        float2 inputs:translation = (0.1, 0.2)
    }
}
def Cube "Box" {
    double size = 4.0
    rel material:binding = </XfMat>
}
def Cylinder "Cyl" {
    double radius = 0.5
    double height = 2.0
    uniform token axis = "Y"
}
def Sphere "Sph" {
    double radius = 1.5
}
def Cone "Con" {
    double radius = 1.0
    double height = 2.0
    uniform token axis = "Z"
}
)";
    pbrt::SceneData sc;
    TEST_ASSERT(pbrt::LoadUsdFromString(usd, "", &sc),
                "Primitives/Transform2d/Fallback USD failed to load");
    TEST_ASSERT(sc.mesh.geom.size() > 20u,
                "Expected geometry from Cube, Cylinder, Sphere, and Cone");

    bool foundUvXfNode = false;
    bool foundFallbackConst = false;
    for (const pbrt::GpuProceduralNode& n : sc.proceduralNodes) {
        if (n.type == static_cast<uint32_t>(pbrt::ProceduralNodeType::kUvTransform) &&
            Near(n.colorA.x, 2.0f) && Near(n.colorA.y, 3.0f) && Near(n.offset.x, 0.1f) &&
            Near(n.offset.y, 0.2f)) {
            foundUvXfNode = true;
        }
        if (n.type == static_cast<uint32_t>(pbrt::ProceduralNodeType::kConstant) &&
            NearVec(n.colorA, {0.25f, 0.75f, 0.5f})) {
            foundFallbackConst = true;
        }
    }
    TEST_ASSERT(foundUvXfNode, "UsdTransform2d did not emit kUvTransform procedural node");
    TEST_ASSERT(foundFallbackConst, "UsdUVTexture fallback color not emitted when file missing");

    pbrt::SceneData emptySc;
    TEST_ASSERT(!pbrt::LoadUsdFromString("", "", &emptySc),
                "Empty USD string must fail gracefully");
    TEST_ASSERT(!pbrt::LoadUsdScene("build/does_not_exist_p33_scene.usda", &emptySc),
                "Missing USD path must fail gracefully");
    return true;
}

} // namespace

bool TestP33UsdParityHost() {
    const fs::path baseScratch = fs::path("build") / "p33_test_usd_tmp";
    TempDirGuard rootGuard(baseScratch);

    auto runSub = [](const char* name, bool ok) -> bool {
        if (!ok) {
            std::fprintf(stderr, "[FAIL] TestP33UsdParityHost::%s\n", name);
            return false;
        }
        std::printf("[PASS] TestP33UsdParityHost::%s\n", name);
        return true;
    };

    if (!runSub("UsdcAndUsdzEmbeddedLoading", VerifyUsdcAndUsdzEmbeddedLoading(baseScratch)))
        return false;
    if (!runSub("CompositionArcs", VerifyCompositionArcs(baseScratch))) return false;
    if (!runSub("PointInstancerAndMotion", VerifyPointInstancerAndMotion())) return false;
    if (!runSub("StageMetaXformsAndVisibility", VerifyStageMetaXformsAndVisibility())) return false;
    if (!runSub("PrimvarsOrientationAndEmissiveMesh", VerifyPrimvarsOrientationAndEmissiveMesh()))
        return false;
    if (!runSub("CameraDeformAndLightsAndMaterials",
                VerifyCameraDeformAndLightsAndMaterials(baseScratch)))
        return false;
    if (!runSub("PrimitivesTransform2dAndFallback", VerifyPrimitivesTransform2dAndFallback()))
        return false;
    return true;
}

} // namespace pbrt_tests
