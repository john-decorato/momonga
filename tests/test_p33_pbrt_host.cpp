#include "test_harness.hpp"

#include "scene/loaders/pbrt_loader.hpp"
#include "scene/scene_geometry.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace pbrt_tests {

namespace {

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(std::filesystem::path p) : dir(std::move(p)) {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
};

void WriteTextFile(const std::filesystem::path& p, const std::string& text) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary);
    ofs << text;
}

void WriteTinyPpm(const std::filesystem::path& p, uint8_t r, uint8_t g, uint8_t b) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary);
    ofs << "P6\n4 4\n255\n";
    for (int i = 0; i < 16; ++i) {
        ofs.put(static_cast<char>(r));
        ofs.put(static_cast<char>(g));
        ofs.put(static_cast<char>(b));
    }
}

void WriteTinyPlyTriangle(const std::filesystem::path& p) {
    WriteTextFile(p, "ply\n"
                     "format ascii 1.0\n"
                     "element vertex 3\n"
                     "property float x\n"
                     "property float y\n"
                     "property float z\n"
                     "element face 1\n"
                     "property list uchar int vertex_indices\n"
                     "end_header\n"
                     "0 0 0\n"
                     "1 0 0\n"
                     "0 1 0\n"
                     "3 0 1 2\n");
}

bool VerifyLightsParity(const std::filesystem::path& rootDir) {
    using namespace pbrt;
    const std::filesystem::path goboPath = rootDir / "gobo.ppm";
    const std::filesystem::path iesPath = rootDir / "profile.ies";
    WriteTinyPpm(goboPath, 255, 128, 64);
    WriteTextFile(iesPath, "IESNA:LM-63-2002\n"
                           "TILT=NONE\n"
                           "1 1000 1 3 1 1 2 0 0 0\n"
                           "1 1 1\n"
                           "0 45 90\n"
                           "0\n"
                           "100 80 40\n");

    const std::filesystem::path pbrtPath = rootDir / "lights.pbrt";
    WriteTextFile(
        pbrtPath,
        "WorldBegin\n"
        "AttributeBegin\n"
        "  Translate 1 2 3\n"
        "  LightSource \"point\" \"float power\" [12.5663706]\n"
        "  LightSource \"spot\" \"point from\" [0 0 0] \"point to\" [0 0 1] "
        "\"float coneangle\" [60] \"float conedeltaangle\" [30] \"float power\" [100]\n"
        "  LightSource \"distant\" \"point from\" [0 0 0] \"point to\" [0 -1 0] "
        "\"float illuminance\" [3.5]\n"
        "  LightSource \"projection\" \"string filename\" \"gobo.ppm\" \"float fov\" "
        "[45] \"float roll\" [15] \"rgb I\" [2 2 2]\n"
        "  LightSource \"projection\" \"rgb I\" [1 1 1]\n"
        "  LightSource \"goniometric\" \"string filename\" \"profile.ies\" \"float "
        "power\" [25.1327412]\n"
        "  LightSource \"portal\" \"point P\" [ -1 -1 0  1 -1 0  1 1 0  -1 1 0 ]\n"
        "  LightSource \"infinite\" \"float illuminance\" [6.2831853]\n"
        "AttributeEnd\n"
        "LightSource \"infinite\" \"string filename\" \"nonexistent_env.exr\"\n"
        "Shape \"trianglemesh\" \"point P\" [0 0 0 1 0 0 0 1 0] \"integer indices\" [0 1 2]\n"
        "WorldEnd\n");

    SceneData sc;
    TEST_ASSERT(LoadPbrtScene(pbrtPath.string(), &sc), "Lights PBRT scene failed to load");
    TEST_ASSERT(!sc.enableSky, "Failed infinite map load must not silently enable sky");
    TEST_ASSERT(sc.infiniteLights.size() == 1u, "Expected exactly 1 valid constant infinite light");
    TEST_ASSERT(fabsf(sc.infiniteLights[0].tint.x - 2.0f) < 1e-4f,
                "Infinite illuminance scaling mismatch");

    TEST_ASSERT(sc.portals.size() == 1u, "Standalone LightSource \"portal\" missing");
    TEST_ASSERT(
        fabsf(sc.portals[0].area - 4.0f) < 1e-4f && fabsf(sc.portals[0].p0.x - 0.0f) < 1e-4f &&
            fabsf(sc.portals[0].p0.y - 1.0f) < 1e-4f && fabsf(sc.portals[0].p0.z - 3.0f) < 1e-4f,
        "Portal corner CTM transform or area mismatch");

    TEST_ASSERT(sc.punctualLights.size() == 6u, "Expected 6 punctual lights");
    const GpuPunctualLight& pt = sc.punctualLights[0];
    TEST_ASSERT(pt.type == static_cast<uint32_t>(PunctualLightType::kPoint) &&
                    Length(pt.colorIntensity - Vec3f(1.0f)) < 1e-4f &&
                    Length(pt.position - Point3f(1.0f, 2.0f, 3.0f)) < 1e-4f,
                "Point power light mismatch");

    const GpuPunctualLight& spot = sc.punctualLights[1];
    const float cosTot = std::cos(Radians(60.0f));
    const float cosFall = std::cos(Radians(30.0f));
    const float expSpotI = 100.0f / (2.0f * kPi * (1.0f - 0.5f * (cosTot + cosFall)));
    TEST_ASSERT(spot.type == static_cast<uint32_t>(PunctualLightType::kSpot) &&
                    fabsf(spot.cosOuter - cosTot) < 1e-4f &&
                    fabsf(spot.cosInner - cosFall) < 1e-4f &&
                    fabsf(spot.colorIntensity.x - expSpotI) < 1e-2f,
                "Spot power normalization mismatch");

    const GpuPunctualLight& dist = sc.punctualLights[2];
    TEST_ASSERT(dist.type == static_cast<uint32_t>(PunctualLightType::kDirectional) &&
                    Length(dist.colorIntensity - Vec3f(3.5f)) < 1e-4f,
                "Distant illuminance mismatch");

    const GpuPunctualLight& projTex = sc.punctualLights[3];
    const GpuPunctualLight& projNoTex = sc.punctualLights[4];
    TEST_ASSERT((projTex.flags & kPunctualFlagGobo) != 0u && projTex.ProfileTexId() >= 0 &&
                    (projNoTex.flags & kPunctualFlagGobo) != 0u && projNoTex.ProfileTexId() < 0,
                "Projection light flag or texture mismatch");

    const GpuPunctualLight& gonio = sc.punctualLights[5];
    TEST_ASSERT(gonio.ProfileTexId() >= 0 && Length(gonio.colorIntensity - Vec3f(2.0f)) < 1e-3f,
                "Goniometric IES or power mismatch");

    std::printf("[PASS] TestP33PbrtLightsParity\n");
    return true;
}

bool VerifyObjectInstancingAndMotionParity(const std::filesystem::path& rootDir) {
    using namespace pbrt;
    const std::filesystem::path pbrtPath = rootDir / "instances.pbrt";
    WriteTextFile(pbrtPath,
                  "MakeNamedMedium \"boxMed\" \"string type\" \"homogeneous\" \"rgb sigma_a\" "
                  "[0.1 0.1 0.1] \"rgb sigma_s\" [0.2 0.2 0.2]\n"
                  "WorldBegin\n"
                  "MakeNamedMaterial \"baseMat\" \"string type\" \"diffuse\" \"rgb reflectance\" "
                  "[0.6 0.5 0.4]\n"
                  "MakeNamedMaterial \"otherMat\" \"string type\" \"conductor\"\n"
                  "ObjectBegin \"Lamp\"\n"
                  "  NamedMaterial \"baseMat\"\n"
                  "  Shape \"trianglemesh\" \"point P\" [0 0 0 1 0 0 0 1 0] \"integer indices\" [0 "
                  "1 2]\n"
                  "  AreaLightSource \"diffuse\" \"rgb L\" [8 4 2]\n"
                  "  Shape \"trianglemesh\" \"point P\" [0 0 1 1 0 1 0 1 1] \"integer indices\" [0 "
                  "1 2]\n"
                  "ObjectEnd\n"
                  "ObjectBegin \"SingleMatObj\"\n"
                  "  NamedMaterial \"baseMat\"\n"
                  "  Shape \"trianglemesh\" \"point P\" [0 0 0 1 0 0 0 1 0] \"integer indices\" [0 "
                  "1 2]\n"
                  "ObjectEnd\n"
                  "ObjectBegin \"MultiMatObj\"\n"
                  "  NamedMaterial \"baseMat\"\n"
                  "  Shape \"trianglemesh\" \"point P\" [0 0 0 1 0 0 0 1 0] \"integer indices\" [0 "
                  "1 2]\n"
                  "  NamedMaterial \"otherMat\"\n"
                  "  Shape \"trianglemesh\" \"point P\" [0 0 2 1 0 2 0 1 2] \"integer indices\" [0 "
                  "1 2]\n"
                  "ObjectEnd\n"
                  "AttributeBegin\n"
                  "  Translate 1 0 0\n"
                  "  ObjectInstance \"Lamp\"\n"
                  "AttributeEnd\n"
                  "AttributeBegin\n"
                  "  ActiveTransform StartTime\n"
                  "  Translate 4 0 0\n"
                  "  ActiveTransform EndTime\n"
                  "  Translate 6 2 0\n"
                  "  ActiveTransform All\n"
                  "  ObjectInstance \"Lamp\"\n"
                  "AttributeEnd\n"
                  "AttributeBegin\n"
                  "  MediumInterface \"boxMed\" \"\"\n"
                  "  ObjectInstance \"SingleMatObj\"\n"
                  "  ObjectInstance \"MultiMatObj\"\n"
                  "AttributeEnd\n"
                  "AttributeBegin\n"
                  "  ActiveTransform StartTime\n"
                  "  Translate 0 0 0\n"
                  "  ActiveTransform EndTime\n"
                  "  Translate 0 3 0\n"
                  "  ActiveTransform All\n"
                  "  Shape \"trianglemesh\" \"point P\" [0 0 0 1 0 0 0 1 0] \"integer indices\" [0 "
                  "1 2]\n"
                  "AttributeEnd\n"
                  "WorldEnd\n");

    SceneData sc;
    TEST_ASSERT(LoadPbrtScene(pbrtPath.string(), &sc), "ObjectInstance PBRT scene failed");
    TEST_ASSERT(sc.mesh.geom.size() == 1u,
                "ObjectInstance triangles must not flatten into static mesh");
    TEST_ASSERT(sc.triMotion.size() == 1u &&
                    Length(sc.triMotion[0].dv0 - Vec3f(0.0f, 3.0f, 0.0f)) < 1e-4f,
                "In-world ActiveTransform trianglemesh motion delta mismatch");

    TEST_ASSERT(sc.blasMeshes.size() >= 3u && sc.blasMeshes[0].geom.size() == 2u,
                "Lamp BLAS must contain 2 triangles");
    TEST_ASSERT(sc.blasMeshes[0].shading[0].lightId < 0 && sc.blasMeshes[0].shading[1].lightId == 0,
                "Emissive triangle inside ObjectBegin must receive lightId=0");
    TEST_ASSERT(sc.instances.size() == 4u, "Expected 4 TLAS instances");
    TEST_ASSERT(sc.instanceKeyTransforms.size() == 2u && sc.instanceKeyTransforms[0].size() == 4u &&
                    sc.instanceKeyTransforms[1].size() == 4u,
                "Expected 2 keyframe transforms for instances");
    TEST_ASSERT(fabsf(sc.instanceKeyTransforms[0][1].m[3] - 4.0f) < 1e-4f &&
                    fabsf(sc.instanceKeyTransforms[1][1].m[3] - 6.0f) < 1e-4f &&
                    fabsf(sc.instanceKeyTransforms[1][1].m[7] - 2.0f) < 1e-4f,
                "ObjectInstance ActiveTransform StartTime/EndTime keyframe matrices mismatch");

    const HostInstanceDesc& singleInst = sc.instances[2];
    TEST_ASSERT(singleInst.materialOverride != kNoMaterialOverride &&
                    singleInst.materialOverride < sc.materialExt.size() &&
                    sc.materialExt[singleInst.materialOverride].insideMediumId == 0,
                "Single-material ObjectInstance MediumInterface override missing");

    const HostInstanceDesc& multiInst = sc.instances[3];
    TEST_ASSERT(
        multiInst.blasIdx != 2u && multiInst.blasIdx < sc.blasMeshes.size() &&
            sc.blasMeshes[multiInst.blasIdx].shading.size() == 2u,
        "Multi-material ObjectInstance medium override must preserve distinct materials via "
        "cloned BLAS");
    const uint32_t mA = sc.blasMeshes[multiInst.blasIdx].shading[0].matId;
    const uint32_t mB = sc.blasMeshes[multiInst.blasIdx].shading[1].matId;
    TEST_ASSERT(mA != mB && sc.materialExt[mA].insideMediumId == 0 &&
                    sc.materialExt[mB].insideMediumId == 0,
                "Cloned multi-mat BLAS medium IDs mismatch");

    std::printf("[PASS] TestP33PbrtObjectInstancingAndMotionParity\n");
    return true;
}

bool VerifyCoordSysAndRenderDirectivesParity(const std::filesystem::path& rootDir) {
    using namespace pbrt;
    const std::filesystem::path pbrtPath = rootDir / "directives.pbrt";
    WriteTextFile(pbrtPath,
                  "Film \"rgb\" \"integer xresolution\" [800] \"integer yresolution\" [600] "
                  "\"string filename\" \"hero.exr\" \"float cropwindow\" [0.1 0.9 0.2 0.8] "
                  "\"float scale\" [1.5] \"float iso\" [200]\n"
                  "Sampler \"pmj02bn\" \"integer pixelsamples\" [128]\n"
                  "Integrator \"volpath\" \"integer maxdepth\" [16]\n"
                  "PixelFilter \"mitchell\" \"float xradius\" [2.5] \"float B\" [0.33] \"float C\" "
                  "[0.34]\n"
                  "WorldBegin\n"
                  "Translate 3 4 5\n"
                  "Scale 2 2 2\n"
                  "CoordinateSystem \"SavedFrame\"\n"
                  "Translate 100 0 0\n"
                  "CoordSysTransform \"SavedFrame\"\n"
                  "Shape \"trianglemesh\" \"point P\" [0 0 0 1 0 0 0 1 0] \"integer indices\" [0 "
                  "1 2]\n"
                  "WorldEnd\n");

    SceneData sc;
    TEST_ASSERT(LoadPbrtScene(pbrtPath.string(), &sc), "Directives PBRT scene failed");
    TEST_ASSERT(sc.filmWidth == 800u && sc.filmHeight == 600u && sc.hasFilmResolution,
                "Film resolution mismatch");
    TEST_ASSERT(sc.renderDirectives.filmFilename.has_value() &&
                    *sc.renderDirectives.filmFilename == "hero.exr",
                "Film filename directive missing");
    TEST_ASSERT(sc.renderDirectives.cropWindow.has_value() &&
                    fabsf((*sc.renderDirectives.cropWindow)[0] - 0.1f) < 1e-4f &&
                    fabsf((*sc.renderDirectives.cropWindow)[3] - 0.8f) < 1e-4f,
                "Film cropwindow directive mismatch");
    TEST_ASSERT(sc.renderDirectives.filmScale.has_value() &&
                    fabsf(*sc.renderDirectives.filmScale - 3.0f) < 1e-4f,
                "Film scale/iso directive mismatch");
    TEST_ASSERT(sc.renderDirectives.samplerName.has_value() &&
                    *sc.renderDirectives.samplerName == "pmj02bn" &&
                    sc.renderDirectives.spp.has_value() && *sc.renderDirectives.spp == 128u,
                "Sampler directive mismatch");
    TEST_ASSERT(sc.renderDirectives.integratorName.has_value() &&
                    *sc.renderDirectives.integratorName == "volpath" &&
                    sc.renderDirectives.maxDepth.has_value() && *sc.renderDirectives.maxDepth == 16,
                "Integrator directive mismatch");
    TEST_ASSERT(sc.renderDirectives.pixelFilterName.has_value() &&
                    *sc.renderDirectives.pixelFilterName == "mitchell" &&
                    sc.renderDirectives.filterRadius.has_value() &&
                    fabsf(*sc.renderDirectives.filterRadius - 2.5f) < 1e-4f &&
                    sc.renderDirectives.filterB.has_value() &&
                    fabsf(*sc.renderDirectives.filterB - 0.33f) < 1e-4f,
                "PixelFilter directive mismatch");
    TEST_ASSERT(sc.mesh.geom.size() == 1u &&
                    Length(sc.mesh.geom[0].v0 - Point3f(3.0f, 4.0f, 5.0f)) < 1e-4f &&
                    Length(sc.mesh.geom[0].v1 - Point3f(5.0f, 4.0f, 5.0f)) < 1e-4f &&
                    Length(sc.mesh.geom[0].v2 - Point3f(3.0f, 6.0f, 5.0f)) < 1e-4f,
                "CoordinateSystem / CoordSysTransform transform restore failed");

    std::printf("[PASS] TestP33PbrtCoordSysAndRenderDirectivesParity\n");
    return true;
}

bool VerifyMediaAndInterfaceParity(const std::filesystem::path& rootDir) {
    using namespace pbrt;
    const std::filesystem::path pbrtPath = rootDir / "media.pbrt";
    WriteTextFile(pbrtPath,
                  "MakeNamedMedium \"air\" \"string type\" \"homogeneous\" \"rgb sigma_a\" [0.01 "
                  "0.02 0.03] \"rgb sigma_s\" [0.1 0.1 0.1]\n"
                  "MakeNamedMedium \"box\" \"string type\" \"homogeneous\" \"point p0\" [-1 -1 -1] "
                  "\"point p1\" [1 1 1] \"float sigma_t\" [2.0] \"rgb albedo\" [0.75 0.5 0.25]\n"
                  "MakeNamedMedium \"milk\" \"string type\" \"homogeneous\" \"string preset\" "
                  "\"Skimmilk\" \"string phasetype\" \"hg-draine\" \"float alpha\" [12.0] \"float "
                  "g2\" [-0.4]\n"
                  "MakeNamedMedium \"smokeGrid\" \"string type\" \"heterogeneous\" \"integer nx\" "
                  "2 \"integer ny\" 1 \"integer nz\" 1 \"float density\" [0.5 1.0] \"float "
                  "velocity\" [1 0 0  0 2 0] \"float velocityscale\" [2.5] \"float scale\" [2.0] "
                  "\"spectrum sigma_a\" \"400 0.3 700 0.3\"\n"
                  "Camera \"perspective\" \"string medium\" \"air\"\n"
                  "WorldBegin\n"
                  "Shape \"trianglemesh\" \"point P\" [0 0 0 1 0 0 0 1 0] \"integer indices\" [0 "
                  "1 2]\n"
                  "WorldEnd\n");

    SceneData sc;
    TEST_ASSERT(LoadPbrtScene(pbrtPath.string(), &sc), "Media PBRT scene failed");
    TEST_ASSERT(sc.media.size() == 4u, "Expected 4 named media");
    TEST_ASSERT(sc.cameraMediumId == 0, "Camera \"medium\" parameter failed");
    TEST_ASSERT(sc.media[0].isBounded == 0u && sc.media[0].isMeshBounded == 0u,
                "Unbounded homogeneous medium and camera medium flags mismatch");
    TEST_ASSERT(sc.media[1].isBounded == 1u &&
                    Length(sc.media[1].sigmaS - Vec3f(1.5f, 1.0f, 0.5f)) < 1e-4f &&
                    Length(sc.media[1].sigmaA - Vec3f(0.5f, 1.0f, 1.5f)) < 1e-4f,
                "Bounded sigma_t/albedo parameterization mismatch");
    TEST_ASSERT(sc.media[2].phaseType == static_cast<uint32_t>(PhaseFunctionType::kHgDraine) &&
                    fabsf(sc.media[2].phaseAlpha - 12.0f) < 1e-4f &&
                    fabsf(sc.media[2].phaseG2 + 0.4f) < 1e-4f &&
                    Length(sc.media[2].sigmaS - Vec3f(0.70f, 1.22f, 1.90f)) < 1e-4f,
                "Measured preset + hg-draine phase mismatch");
    TEST_ASSERT(sc.media[3].type == static_cast<uint32_t>(MediumType::kHeterogeneousGrid),
                "Expected heterogeneous grid medium");
    TEST_ASSERT(sc.media[3].velocityScale == 2.5f && sc.volumes.size() == 1u &&
                    sc.volumes[0].velocity.size() == 6u,
                "Heterogeneous grid velocity mismatch");
    TEST_ASSERT(sc.media[3].sigmaASpdId >= 0, "Heterogeneous sigma_a SPD registration failed");
    const uint32_t off = sc.spectralCurves[sc.media[3].sigmaASpdId].offset;
    TEST_ASSERT(fabsf(sc.spdSamples[off].y - 0.3f) < 1e-4f,
                "Heterogeneous sigma_a SPD should remain unscaled when densityScale carries scale");

    std::printf("[PASS] TestP33PbrtMediaAndInterfaceParity\n");
    std::fflush(stdout);
    return true;
}

bool VerifyLoopSubdivAndAnalyticShapesParity(const std::filesystem::path& rootDir) {
    using namespace pbrt;
    const std::filesystem::path pbrtPath = rootDir / "shapes.pbrt";
    WriteTextFile(pbrtPath,
                  "WorldBegin\n"
                  "AttributeBegin\n"
                  "  Scale -1 1 1\n"
                  "  Shape \"loopsubdiv\" \"integer levels\" [1] \"string boundary\" "
                  "\"edgeandcorner\" \"integer creases\" [0 1] \"float creaseweights\" [3.0] "
                  "\"point P\" [0 0 0  1 0 0  0 1 0  0 0 1] \"integer indices\" [0 2 1  0 1 3  0 "
                  "3 2  1 2 3]\n"
                  "AttributeEnd\n"
                  "AttributeBegin\n"
                  "  Translate 1 2 3\n"
                  "  Scale 2 2 2\n"
                  "  Shape \"sphere\" \"float radius\" [1.5]\n"
                  "AttributeEnd\n"
                  "Shape \"sphere\" \"float radius\" [2.0] \"float zmin\" [-0.5] \"float zmax\" "
                  "[1.5] \"float phimax\" [180]\n"
                  "AttributeBegin\n"
                  "  AreaLightSource \"diffuse\" \"rgb L\" [4 4 4]\n"
                  "  Shape \"sphere\" \"float radius\" [1.0] \"float zmin\" [0.0] \"float zmax\" "
                  "[1.0] \"float phimax\" [180]\n"
                  "AttributeEnd\n"
                  "Shape \"disk\" \"float height\" [2.0] \"float radius\" [3.0] \"float "
                  "innerradius\" [1.0] \"float phimax\" [180]\n"
                  "Shape \"cylinder\" \"float radius\" [1.2] \"float zmin\" [-2.0] \"float zmax\" "
                  "[3.0] \"float phimax\" [270]\n"
                  "Shape \"cone\" \"float radius\" [1.5] \"float height\" [4.0] \"float phimax\" "
                  "[180]\n"
                  "Shape \"paraboloid\" \"float radius\" [2.0] \"float zmin\" [0.2] \"float zmax\" "
                  "[2.5] \"float phimax\" [90]\n"
                  "AttributeBegin\n"
                  "  Scale 2 2 2\n"
                  "  Shape \"curve\" \"string basis\" \"bezier\" \"string type\" \"ribbon\" "
                  "\"float width0\" [0.1] \"float width1\" [0.05] \"point P\" [0 0 0 1 0 0 2 0 0 "
                  "3 0 0  4 0 0 5 0 0 6 0 0] \"normal N\" [0 1 0 0 1 0 0 1 0 0 0 1 0 1 0 0 1 0 "
                  "0 1 0]\n"
                  "  Shape \"curve\" \"string basis\" \"bspline\" \"string type\" \"ribbon\" "
                  "\"point P\" [0 0 0 1 0 0 2 0 0 3 0 0 4 0 0] \"normal N\" [1 0 0 0 1 0 0 0 1 "
                  "0 1 0 1 0 0]\n"
                  "AttributeEnd\n"
                  "WorldEnd\n");

    SceneData sc;
    TEST_ASSERT(LoadPbrtScene(pbrtPath.string(), &sc), "Shapes PBRT scene failed");
    TEST_ASSERT(!sc.mesh.geom.empty(), "Expected loopsubdiv and emissive sphere triangles");

    for (size_t i = 0; i < sc.mesh.geom.size(); ++i) {
        const TriGeom& tg = sc.mesh.geom[i];
        const TriShading& ts = sc.mesh.shading[i];
        if (ts.lightId < 0) {
            Normal3f gn;
            TEST_ASSERT(ComputeTriangleGeomNormal(tg.v0, tg.v1, tg.v2, &gn),
                        "Degenerate loopsubdiv triangle");
            TEST_ASSERT(
                Dot(gn, ts.n0 + ts.n1 + ts.n2) > 0.0f,
                "loopsubdiv negative-det winding and shading normal flipped inconsistently");
        } else {
            TEST_ASSERT(tg.v0.z >= -1e-4f && tg.v1.z >= -1e-4f && tg.v2.z >= -1e-4f &&
                            tg.v0.y >= -1e-4f && tg.v1.y >= -1e-4f && tg.v2.y >= -1e-4f,
                        "Emissive partial sphere tessellation ignored zmin/zmax/phimax");
        }
    }

    TEST_ASSERT(sc.spherePrims.size() == 1u && fabsf(sc.spherePrims[0].radius - 3.0f) < 1e-4f &&
                    Length(sc.spherePrims[0].center - Point3f(1.0f, 2.0f, 3.0f)) < 1e-4f,
                "Uniform positive-scale full sphere -> GpuSpherePrim mismatch");

    TEST_ASSERT(sc.analyticPrims.size() == 5u,
                "Expected partial sphere + disk + cylinder + cone + paraboloid");
    TEST_ASSERT(sc.analyticPrims[0].type == static_cast<uint32_t>(AnalyticPrimType::kPartialSphere),
                "Partial sphere AnalyticPrimType mismatch");
    TEST_ASSERT(sc.analyticPrims[1].type == static_cast<uint32_t>(AnalyticPrimType::kDisk) &&
                    fabsf(sc.analyticPrims[1].p0 - 2.0f) < 1e-4f &&
                    fabsf(sc.analyticPrims[1].p1 - 3.0f) < 1e-4f &&
                    fabsf(sc.analyticPrims[1].p2 - 1.0f) < 1e-4f,
                "Disk parameters mismatch");
    TEST_ASSERT(sc.analyticPrims[2].type == static_cast<uint32_t>(AnalyticPrimType::kCylinder) &&
                    sc.analyticPrims[3].type == static_cast<uint32_t>(AnalyticPrimType::kCone) &&
                    sc.analyticPrims[4].type ==
                        static_cast<uint32_t>(AnalyticPrimType::kParaboloid),
                "Quadric AnalyticPrimType mismatch");

    TEST_ASSERT(sc.curves.size() == 4u && sc.curveExts.size() == 4u,
                "Expected 4 curve segments across bezier and bspline");
    TEST_ASSERT((sc.curves[0].flags & kCurveFlagHasTransform) != 0u &&
                    sc.curveExts[0].transformIdx != kInvalidExtraIndex,
                "Curve transformIdx must be populated");
    TEST_ASSERT(Dot(sc.curveExts[0].n0, Normal3f(0.0f, 1.0f, 0.0f)) > 0.99f &&
                    Dot(sc.curveExts[0].n1, Normal3f(0.0f, 0.0f, 1.0f)) > 0.99f,
                "Bezier per-CP ribbon normal indexing (0, 3) mismatch");
    TEST_ASSERT(Dot(sc.curveExts[2].n0, Normal3f(0.0f, 1.0f, 0.0f)) > 0.99f &&
                    Dot(sc.curveExts[2].n1, Normal3f(0.0f, 0.0f, 1.0f)) > 0.99f,
                "BSpline per-CP ribbon normal indexing (1, 2) mismatch");

    std::printf("[PASS] TestP33PbrtLoopSubdivAndAnalyticShapesParity\n");
    return true;
}

bool VerifyNestedIncludesAndCycleRejection(const std::filesystem::path& rootDir) {
    using namespace pbrt;
    const std::filesystem::path incRoot = rootDir / "nested_inc";
    const std::filesystem::path subDir = incRoot / "sub";
    const std::filesystem::path leafDir = subDir / "leaf";

    WriteTinyPpm(leafDir / "leaf.ppm", 200, 100, 50);
    WriteTinyPpm(leafDir / "gobo.ppm", 50, 200, 50);
    WriteTinyPlyTriangle(leafDir / "tri.ply");
    WriteTextFile(leafDir / "leaf.pbrt",
                  "Texture \"leafTex\" \"spectrum\" \"imagemap\" \"string filename\" "
                  "\"leaf.ppm\"\n"
                  "Material \"matte\" \"texture Kd\" \"leafTex\"\n"
                  "LightSource \"projection\" \"string filename\" \"gobo.ppm\"\n"
                  "Shape \"plymesh\" \"string filename\" \"tri.ply\"\n");
    WriteTextFile(subDir / "mid.pbrt", "Include \"leaf/leaf.pbrt\"\n");
    const std::filesystem::path rootPbrt = incRoot / "root.pbrt";
    WriteTextFile(rootPbrt, "WorldBegin\nInclude \"sub/mid.pbrt\"\nWorldEnd\n");

    SceneData sc;
    TEST_ASSERT(LoadPbrtScene(rootPbrt.string(), &sc), "Nested relative Include failed");
    TEST_ASSERT(sc.mesh.geom.size() == 1u && sc.textures.size() >= 2u &&
                    sc.punctualLights.size() == 1u && sc.punctualLights[0].ProfileTexId() >= 0,
                "Relative assets inside nested Include directory failed to resolve");

    const std::filesystem::path cycA = rootDir / "cycle_a.pbrt";
    const std::filesystem::path cycB = rootDir / "cycle_b.pbrt";
    WriteTextFile(cycA, "Include \"cycle_b.pbrt\"\nWorldBegin\nWorldEnd\n");
    WriteTextFile(cycB, "Include \"cycle_a.pbrt\"\n");
    SceneData cycSc;
    TEST_ASSERT(!LoadPbrtScene(cycA.string(), &cycSc),
                "Cyclic Include must fail cleanly without infinite loop");

    std::printf("[PASS] TestP33PbrtNestedIncludesAndCycleRejection\n");
    return true;
}

bool VerifyMaterialsAndNormalMapsParity(const std::filesystem::path& rootDir) {
    using namespace pbrt;
    const std::filesystem::path texAlb = rootDir / "alb.ppm";
    const std::filesystem::path texMask = rootDir / "mask.ppm";
    const std::filesystem::path texKt = rootDir / "kt.ppm";
    const std::filesystem::path texRough = rootDir / "rough.ppm";
    const std::filesystem::path texNorm = rootDir / "norm.ppm";
    const std::filesystem::path texCoatNorm = rootDir / "coat_norm.ppm";
    WriteTinyPpm(texAlb, 200, 120, 80);
    WriteTinyPpm(texMask, 128, 128, 128);
    WriteTinyPpm(texKt, 220, 220, 220);
    WriteTinyPpm(texRough, 100, 100, 100);
    WriteTinyPpm(texNorm, 128, 128, 255);
    WriteTinyPpm(texCoatNorm, 128, 200, 255);

    const std::filesystem::path pbrtPath = rootDir / "materials.pbrt";
    WriteTextFile(
        pbrtPath,
        "WorldBegin\n"
        "Texture \"albImg\" \"spectrum\" \"imagemap\" \"string filename\" \"alb.ppm\"\n"
        "Texture \"maskImg\" \"float\" \"imagemap\" \"string filename\" \"mask.ppm\"\n"
        "Texture \"ktImg\" \"spectrum\" \"imagemap\" \"string filename\" \"kt.ppm\"\n"
        "Texture \"roughImg\" \"float\" \"imagemap\" \"string filename\" \"rough.ppm\"\n"
        "Texture \"normImg\" \"spectrum\" \"imagemap\" \"string filename\" \"norm.ppm\"\n"
        "Texture \"coatNormImg\" \"spectrum\" \"imagemap\" \"string filename\" \"coat_norm.ppm\"\n"
        "Texture \"chkAmt\" \"float\" \"checkerboard\" \"float tex1\" [0.0] \"float tex2\" [1.0]\n"
        "Texture \"procMfp\" \"spectrum\" \"checkerboard\" \"rgb tex1\" [0.1 0.1 0.1] \"rgb tex2\" "
        "[0.5 0.5 0.5]\n"
        "MakeNamedMaterial \"mDiff\" \"string type\" \"diffuse\" \"rgb reflectance\" [0.8 0.2 "
        "0.2]\n"
        "MakeNamedMaterial \"mMetal\" \"string type\" \"conductor\" \"rgb reflectance\" [0.9 0.7 "
        "0.2]\n"
        "MakeNamedMaterial \"mMixScalar\" \"string type\" \"mix\" \"string namedmaterial1\" "
        "\"mDiff\" \"string namedmaterial2\" \"mMetal\" \"float amount\" [0.35]\n"
        "MakeNamedMaterial \"mMixTex\" \"string type\" \"mix\" \"string namedmaterial1\" "
        "\"mDiff\" \"string namedmaterial2\" \"mMetal\" \"texture amount\" \"chkAmt\"\n"
        "MakeNamedMaterial \"mDisney\" \"string type\" \"disney\" \"rgb basecolor\" [0.7 0.5 0.3] "
        "\"float specTrans\" [0.65] \"bool thin\" \"true\" \"float difftrans\" [0.25] \"float "
        "speculartint\" [0.6] \"float subsurface\" [0.3] \"rgb scatterdistance\" [0.2 0.1 0.05] "
        "\"texture roughness\" \"roughImg\" \"float anisotropic\" [0.8] \"float clearcoat\" [0.9] "
        "\"float clearcoatgloss\" [0.5] \"float sheen\" [0.5] \"float sheentint\" [0.5]\n"
        "MakeNamedMaterial \"mUber\" \"string type\" \"uber\" \"texture Kd\" \"albImg\" "
        "\"texture Kt\" \"ktImg\" \"texture opacity\" \"maskImg\"\n"
        "MakeNamedMaterial \"mCoatedDiff\" \"string type\" \"coateddiffuse\" \"texture "
        "diffuse.reflectance\" \"albImg\" \"float diffuse.sigma\" [45] \"bool "
        "interface.remaproughness\" \"false\" \"texture interface.normalmap\" \"coatNormImg\"\n"
        "MakeNamedMaterial \"mCoatedCond\" \"string type\" \"coatedconductor\" \"rgb "
        "conductor.reflectance\" [0.9 0.7 0.2] \"texture interface.normalmap\" \"coatNormImg\"\n"
        "MakeNamedMaterial \"mSss\" \"string type\" \"subsurface\" \"string preset\" \"Apple\" "
        "\"spectrum reflectance\" \"400 0.5 700 0.5\" \"texture mfp\" \"procMfp\"\n"
        "NamedMaterial \"mDiff\"\n"
        "Shape \"trianglemesh\" \"point P\" [0 0 0 1 0 0 0 1 0] \"integer indices\" [0 1 2] "
        "\"texture normalmap\" \"normImg\"\n"
        "WorldEnd\n");

    SceneData sc;
    TEST_ASSERT(LoadPbrtScene(pbrtPath.string(), &sc), "Materials PBRT scene failed");

    auto findMat = [&](auto&& pred) -> int32_t {
        for (size_t i = 0; i < sc.materials.size(); ++i) {
            if (pred(i)) return static_cast<int32_t>(i);
        }
        return -1;
    };

    const int32_t mixScalarIdx = findMat([&](size_t i) {
        return static_cast<MaterialType>(sc.materials[i].type) == MaterialType::kMix &&
               i < sc.materialExt.size() && sc.materialExt[i].mixAmountTexId < 0;
    });
    const int32_t mixTexIdx = findMat([&](size_t i) {
        return static_cast<MaterialType>(sc.materials[i].type) == MaterialType::kMix &&
               i < sc.materialExt.size() && sc.materialExt[i].mixAmountTexId >= 0;
    });
    TEST_ASSERT(mixScalarIdx >= 0 && fabsf(sc.materialExt[mixScalarIdx].mixAmount - 0.35f) < 1e-4f,
                "Scalar mix must emit kMix with exact mixAmount");
    TEST_ASSERT(mixTexIdx >= 0 && sc.materialExt[mixTexIdx].mixAmountTexId >= 0 &&
                    fabsf(sc.materialExt[mixTexIdx].mixAmount - 1.0f) < 1e-4f,
                "Procedural mix amount must bake mixAmountTexId");

    const int32_t disneyIdx = findMat([&](size_t i) {
        return static_cast<MaterialType>(sc.materials[i].type) == MaterialType::kPrincipled &&
               i < sc.materialExt.size() && sc.materialExt[i].diffuseTransmissionWeight > 0.1f;
    });
    TEST_ASSERT(disneyIdx >= 0, "Disney must stay kPrincipled even with specTrans > 0.5");
    const GpuMaterial& dm = sc.materials[disneyIdx];
    const GpuMaterialExt& de = sc.materialExt[disneyIdx];
    TEST_ASSERT(fabsf(de.transmissionWeight - 0.65f) < 1e-4f &&
                    (dm.flags & kMatFlagThinWalled) != 0u &&
                    fabsf(de.diffuseTransmissionWeight - 0.25f) < 1e-4f &&
                    fabsf(de.specularTintFactor - 0.6f) < 1e-4f &&
                    fabsf(de.subsurfaceWeight - 0.3f) < 1e-4f && dm.roughnessV < dm.roughness,
                "Disney material parity fields mismatch");

    const int32_t uberIdx = findMat([&](size_t i) {
        return static_cast<MaterialType>(sc.materials[i].type) == MaterialType::kGlass &&
               i < sc.materialExt.size() && sc.materialExt[i].transmissionTexId >= 0;
    });
    TEST_ASSERT(uberIdx >= 0 && sc.materials[uberIdx].albedoTexId < 0 &&
                    (sc.materials[uberIdx].flags & kMatFlagAlphaMask) != 0u,
                "Uber glass Kt texture or opacity alpha mask or Kd leak check failed");

    const int32_t cdIdx = findMat([&](size_t i) {
        if (static_cast<MaterialType>(sc.materials[i].type) != MaterialType::kLayered) return false;
        const uint32_t bid = sc.materials[i].layerBottomMatId;
        return bid < sc.materials.size() &&
               static_cast<MaterialType>(sc.materials[bid].type) == MaterialType::kMatte;
    });
    const int32_t ccIdx = findMat([&](size_t i) {
        if (static_cast<MaterialType>(sc.materials[i].type) != MaterialType::kLayered) return false;
        const uint32_t bid = sc.materials[i].layerBottomMatId;
        return bid < sc.materials.size() &&
               static_cast<MaterialType>(sc.materials[bid].type) == MaterialType::kMetal;
    });
    TEST_ASSERT(cdIdx >= 0 && sc.materialExt[cdIdx].coatNormalTexId >= 0 &&
                    sc.materials[sc.materials[cdIdx].layerBottomMatId].albedoTexId >= 0 &&
                    fabsf(sc.materials[sc.materials[cdIdx].layerBottomMatId].roughness - 0.5f) <
                        1e-4f,
                "Coateddiffuse must preserve kLayered with diffuse.reflectance/sigma/coatNormal");
    TEST_ASSERT(ccIdx >= 0 && sc.materialExt[ccIdx].coatNormalTexId >= 0,
                "Coatedconductor must preserve kLayered with coatNormalTexId");

    const int32_t sssIdx = findMat([&](size_t i) {
        return static_cast<MaterialType>(sc.materials[i].type) == MaterialType::kSubsurface;
    });
    TEST_ASSERT(sssIdx >= 0 && static_cast<size_t>(sssIdx) < sc.materialSpectral.size() &&
                    sc.materialSpectral[sssIdx].albedoSpdId >= 0,
                "Subsurface albedoSpdId or preset mismatch");
    bool foundSssBinding = false;
    for (const auto& pb : sc.proceduralBindings) {
        if (pb.matId == static_cast<uint32_t>(sssIdx) &&
            pb.channelNode[static_cast<size_t>(ProceduralChannel::kSss)] >= 0) {
            foundSssBinding = true;
        }
    }
    TEST_ASSERT(foundSssBinding, "Subsurface procedural mfp must bind to ProceduralChannel::kSss");

    TEST_ASSERT(sc.mesh.shading.size() == 1u &&
                    sc.materials[sc.mesh.shading[0].matId].normalTexId >= 0,
                "Per-shape normalmap override missing");

    std::printf("[PASS] TestP33PbrtMaterialsAndNormalMapsParity\n");
    return true;
}

bool RunAllP33PbrtTests() {
    const std::filesystem::path rootDir =
        std::filesystem::path(PBRT_SOURCE_DIR) / "build" / "p33_test_pbrt_tmp";
    TempDirGuard dirGuard(rootDir);

    if (!VerifyLightsParity(rootDir / "t1_lights")) return false;
    if (!VerifyObjectInstancingAndMotionParity(rootDir / "t2_inst")) return false;
    if (!VerifyCoordSysAndRenderDirectivesParity(rootDir / "t3_dir")) return false;
    if (!VerifyMediaAndInterfaceParity(rootDir / "t4_med")) return false;
    if (!VerifyLoopSubdivAndAnalyticShapesParity(rootDir / "t5_shapes")) return false;
    if (!VerifyNestedIncludesAndCycleRejection(rootDir / "t6_inc")) return false;
    if (!VerifyMaterialsAndNormalMapsParity(rootDir / "t7_mats")) return false;
    return true;
}

} // namespace

bool TestP33PbrtParityHost() {
    if (!RunAllP33PbrtTests()) {
        return false;
    }
    std::printf("[PASS] TestP33PbrtParityHost\n");
    return true;
}

} // namespace pbrt_tests
