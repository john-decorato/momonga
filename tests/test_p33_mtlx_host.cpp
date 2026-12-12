#include "test_harness.hpp"

#include "core/math.cuh"
#include "display/image_io.hpp"
#include "materials/material.cuh"
#include "scene/loaders/mtlx_loader.hpp"
#include "scene/procedural_graph.hpp"
#include "scene/procedural_shader.cuh"
#include "scene/scene.hpp"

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
    explicit TempDirGuard(std::filesystem::path d) : dir(std::move(d)) {
        std::error_code ec;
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

bool WriteText(const std::filesystem::path& p, const std::string& content) {
    std::error_code ec;
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary);
    if (!ofs) return false;
    ofs << content;
    return ofs.good();
}

bool WriteSolidRgbaPng(const std::filesystem::path& p, uint32_t w, uint32_t h, uint8_t r, uint8_t g,
                       uint8_t b, uint8_t a) {
    std::error_code ec;
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::vector<uint8_t> px(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
    for (size_t i = 0u; i < px.size(); i += 4u) {
        px[i + 0u] = r;
        px[i + 1u] = g;
        px[i + 2u] = b;
        px[i + 3u] = a;
    }
    return pbrt::SavePNG(p.string(), w, h, px.data());
}

uint32_t MatTypeU32(pbrt::MaterialType t) {
    return static_cast<uint32_t>(t);
}

bool Near(float a, float b, float eps = 1e-3f) {
    return std::fabs(a - b) <= eps;
}

bool VecNear(const pbrt::Vec3f& a, const pbrt::Vec3f& b, float eps = 1e-3f) {
    return Near(a.x, b.x, eps) && Near(a.y, b.y, eps) && Near(a.z, b.z, eps);
}

bool CompileSingleResult(const pbrt::MaterialXResult& mres, bool includeDisplacement,
                         pbrt::SceneData* outScene, uint32_t* outRootMatId,
                         pbrt::CompiledProceduralGraphs* outComp) {
    *outRootMatId = pbrt::AppendMaterialXResult(outScene, mres);
    std::string err;
    if (!pbrt::CompileProceduralSceneGraphs(*outScene, outComp, &err, includeDisplacement)) {
        std::fprintf(stderr, "CompileProceduralSceneGraphs failed: %s\n", err.c_str());
        return false;
    }
    return true;
}

bool EvalProcChannel(const pbrt::CompiledProceduralGraphs& comp, const pbrt::SceneData& scene,
                     uint32_t matId, pbrt::ProceduralChannel ch, const pbrt::Vec2f& uv,
                     pbrt::Vec4f* outVal, const pbrt::Vec2f* uv1 = nullptr) {
    pbrt::ProceduralEvalHostContext ctx{};
    ctx.uv = uv;
    ctx.pref = pbrt::Point3f(uv.x, uv.y, 0.0f);
    ctx.worldPos = pbrt::Point3f(uv.x, uv.y, 0.25f);
    ctx.ng = pbrt::Normal3f(0.0f, 0.0f, 1.0f);
    ctx.ns = pbrt::Normal3f(0.0f, 0.0f, 1.0f);
    ctx.wo = pbrt::Vec3f(0.0f, 0.0f, 1.0f);
    if (uv1 != nullptr) ctx.uv1 = *uv1;
    return pbrt::EvalHostProceduralChannel(comp, scene.textures, matId, ch, ctx, outVal);
}

bool CheckXmlIncludesFilePrefixAndLibrary() {
    using namespace pbrt;

    {
        const std::string xml =
            "<?xml version=\"1.0\"?>\n"
            "<!-- Leading document comment -->\n"
            "<mtlx:materialx version=\"1.38\" xmlns:mtlx=\"http://www.materialx.org\">\n"
            "  <description><![CDATA[Test <unsafe & bracketed> text]]></description>\n"
            "  <mtlx:open_pbr_surface name=\"S_Ent\" type=\"surfaceshader\">\n"
            "    <!-- Color = (0.25, 0.5, 0.75) encoded via numeric entities -->\n"
            "    <input name=\"base_color\" type=\"color3\" value=\"&#48;.25, &#x30;.5, 0.75\" />\n"
            "    <input name=\"specular_roughness\" type=\"float\" value=\"0.42\" />\n"
            "  </mtlx:open_pbr_surface>\n"
            "  <mtlx:surfacematerial name=\"M_Ent\" type=\"material\">\n"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"S_Ent\" />\n"
            "  </mtlx:surfacematerial>\n"
            "</mtlx:materialx>\n";
        MaterialXResult res{};
        TEST_ASSERT(LoadMaterialXString(xml, &res), "pugixml entities/namespaces load failed");
        TEST_ASSERT(VecNear(res.material.albedo, Vec3f(0.25f, 0.5f, 0.75f)),
                    "numeric entity color3 parse mismatch");
        TEST_ASSERT(Near(res.material.roughness, 0.42f), "roughness parse mismatch");
    }

    {
        const std::filesystem::path tmpDir = std::filesystem::path("build") / "p33_test_mtlx_xi";
        TempDirGuard guard(tmpDir);

        TEST_ASSERT(WriteSolidRgbaPng(tmpDir / "assets" / "wood" / "oak.png", 4u, 4u, 64u, 192u,
                                      128u, 255u),
                    "failed writing oak.png");
        TEST_ASSERT(WriteSolidRgbaPng(tmpDir / "inc" / "sub" / "inc_rough.png", 4u, 4u, 153u, 153u,
                                      153u, 255u),
                    "failed writing inc_rough.png");

        const std::string incDefsXml =
            "<?xml version=\"1.0\"?>\n"
            "<materialx version=\"1.38\" fileprefix=\"sub/\">\n"
            "  <nodedef name=\"ND_custom_pbr\" node=\"custom_pbr\" type=\"surfaceshader\">\n"
            "    <input name=\"base_color\" type=\"color3\" value=\"0.2, 0.6, 0.9\" />\n"
            "    <input name=\"specular_roughness\" type=\"float\" value=\"0.37\" />\n"
            "    <input name=\"base_metalness\" type=\"float\" value=\"0.8\" />\n"
            "  </nodedef>\n"
            "  <nodegraph name=\"NG_inc\">\n"
            "    <image name=\"rimg\" type=\"float\">\n"
            "      <input name=\"file\" type=\"filename\" value=\"inc_rough.png\" />\n"
            "    </image>\n"
            "    <output name=\"rough_out\" type=\"float\" nodename=\"rimg\" />\n"
            "  </nodegraph>\n"
            "</materialx>\n";
        TEST_ASSERT(WriteText(tmpDir / "inc" / "defs.mtlx", incDefsXml), "write defs.mtlx");

        const std::string cycAXml =
            "<?xml version=\"1.0\"?>\n"
            "<materialx version=\"1.38\" xmlns:xi=\"http://www.w3.org/2001/XInclude\">\n"
            "  <xi:include href=\"cyc_b.mtlx\" />\n"
            "  <standard_surface name=\"S_FromCycle\" type=\"surfaceshader\">\n"
            "    <input name=\"base_color\" type=\"color3\" value=\"0.3, 0.4, 0.5\" />\n"
            "  </standard_surface>\n"
            "</materialx>\n";
        const std::string cycBXml =
            "<?xml version=\"1.0\"?>\n"
            "<materialx version=\"1.38\" xmlns:xi=\"http://www.w3.org/2001/XInclude\">\n"
            "  <xi:include href=\"cyc_a.mtlx\" />\n"
            "</materialx>\n";
        TEST_ASSERT(WriteText(tmpDir / "inc" / "cyc_a.mtlx", cycAXml), "write cyc_a.mtlx");
        TEST_ASSERT(WriteText(tmpDir / "inc" / "cyc_b.mtlx", cycBXml), "write cyc_b.mtlx");

        const std::string mainXml =
            "<?xml version=\"1.0\"?>\n"
            "<materialx version=\"1.38\" xmlns:xi=\"http://www.w3.org/2001/XInclude\" "
            "fileprefix=\"assets/\">\n"
            "  <xi:include href=\"inc/defs.mtlx\" />\n"
            "  <xi:include href=\"inc/cyc_a.mtlx\" />\n"
            "  <nodegraph name=\"NG_outer\" fileprefix=\"wood/\">\n"
            "    <input name=\"mul_tint\" type=\"color3\" value=\"0.5, 0.5, 1.0\" />\n"
            "    <nodegraph name=\"NG_inner\">\n"
            "      <image name=\"oak\" type=\"color3\">\n"
            "        <input name=\"file\" type=\"filename\" value=\"oak.png\" "
            "colorspace=\"lin_rec709\" />\n"
            "      </image>\n"
            "      <output name=\"inner_col\" type=\"color3\" nodename=\"oak\" />\n"
            "    </nodegraph>\n"
            "    <multiply name=\"tinted\" type=\"color3\">\n"
            "      <input name=\"in1\" type=\"color3\" nodegraph=\"NG_inner\" "
            "output=\"inner_col\" />\n"
            "      <input name=\"in2\" type=\"color3\" interfacename=\"mul_tint\" />\n"
            "    </multiply>\n"
            "    <output name=\"col_out\" type=\"color3\" nodename=\"tinted\" />\n"
            "    <output name=\"def_rough\" type=\"float\" value=\"0.33\" />\n"
            "  </nodegraph>\n"
            "  <open_pbr_surface name=\"S_Main\" type=\"surfaceshader\">\n"
            "    <input name=\"base_color\" type=\"color3\" nodegraph=\"NG_outer\" "
            "output=\"col_out\" />\n"
            "    <input name=\"specular_roughness\" type=\"float\" nodegraph=\"NG_outer\" "
            "output=\"def_rough\" />\n"
            "    <input name=\"coat_weight\" type=\"float\" value=\"0.25\" />\n"
            "    <input name=\"coat_roughness\" type=\"float\" nodegraph=\"NG_inc\" "
            "output=\"rough_out\" />\n"
            "  </open_pbr_surface>\n"
            "  <custom_pbr name=\"S_Custom\" nodedef=\"ND_custom_pbr\" type=\"surfaceshader\">\n"
            "    <input name=\"base_color\" type=\"color3\" value=\"0.7, 0.1, 0.2\" />\n"
            "  </custom_pbr>\n"
            "  <surfacematerial name=\"M_Main\" type=\"material\">\n"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"S_Main\" />\n"
            "  </surfacematerial>\n"
            "  <surfacematerial name=\"M_NodeDef\" type=\"material\">\n"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"S_Custom\" />\n"
            "  </surfacematerial>\n"
            "</materialx>\n";
        const std::filesystem::path mainPath = tmpDir / "main.mtlx";
        TEST_ASSERT(WriteText(mainPath, mainXml), "write main.mtlx");

        MaterialXResult resMain{};
        TEST_ASSERT(LoadMaterialXFile(mainPath.string(), &resMain, "M_Main"),
                    "LoadMaterialXFile M_Main with xi:include + fileprefix failed");
        TEST_ASSERT(resMain.textures.size() >= 2u,
                    "expected both oak.png and inc_rough.png textures loaded via fileprefix");
        TEST_ASSERT(
            !resMain.proceduralBindings.empty() &&
                resMain.proceduralBindings[0]
                        .channelNode[static_cast<size_t>(ProceduralChannel::kClearcoatRough)] >= 0,
            "expected coat_roughness procedural channel from xi:include NG_inc");

        SceneData sc{};
        uint32_t rootId = 0u;
        CompiledProceduralGraphs comp{};
        TEST_ASSERT(CompileSingleResult(resMain, false, &sc, &rootId, &comp),
                    "CompileSingleResult for main.mtlx failed");
        Vec4f albVal{};
        Vec4f coatRoughVal{};
        TEST_ASSERT(EvalProcChannel(comp, sc, rootId, ProceduralChannel::kAlbedo, Vec2f(0.5f, 0.5f),
                                    &albVal),
                    "eval kAlbedo for nested nodegraph + fileprefix failed");
        TEST_ASSERT(EvalProcChannel(comp, sc, rootId, ProceduralChannel::kClearcoatRough,
                                    Vec2f(0.5f, 0.5f), &coatRoughVal),
                    "eval kClearcoatRough from xi:include NG_inc failed");
        TEST_ASSERT(Near(coatRoughVal.x, 153.0f / 255.0f, 0.02f),
                    "coat_roughness image value from xi:include NG_inc mismatch");
        TEST_ASSERT(Near(albVal.x, (64.0f / 255.0f) * 0.5f, 0.02f) &&
                        Near(albVal.y, (192.0f / 255.0f) * 0.5f, 0.02f) &&
                        Near(albVal.z, 128.0f / 255.0f, 0.02f),
                    "nested nodegraph + interface input default value mismatch");
        TEST_ASSERT(Near(resMain.material.roughness, 0.33f, 1e-3f),
                    "nodegraph <output value='0.33'> default mismatch");

        MaterialXResult resNd{};
        TEST_ASSERT(LoadMaterialXFile(mainPath.string(), &resNd, "M_NodeDef"),
                    "LoadMaterialXFile M_NodeDef failed");
        TEST_ASSERT(VecNear(resNd.material.albedo, Vec3f(0.7f, 0.1f, 0.2f)),
                    "M_NodeDef override base_color mismatch");
        TEST_ASSERT(Near(resNd.material.metallic, 0.8f) && Near(resNd.material.roughness, 0.37f),
                    "M_NodeDef should inherit default base_metalness/specular_roughness");
    }

    {
        const std::filesystem::path tmpDir = std::filesystem::path("build") / "p33_test_mtlx_lib";
        TempDirGuard guard(tmpDir);
        const std::filesystem::path libPath = tmpDir / "lib.mtlx";
        const std::string libXml =
            "<?xml version=\"1.0\"?>\n"
            "<materialx version=\"1.38\">\n"
            "  <nodedef name=\"ND_scale_add\" node=\"scale_add\" type=\"float\">\n"
            "    <input name=\"x\" type=\"float\" value=\"0.25\" />\n"
            "    <input name=\"k\" type=\"float\" value=\"2.0\" />\n"
            "    <input name=\"b\" type=\"float\" value=\"0.1\" />\n"
            "  </nodedef>\n"
            "  <nodegraph name=\"NG_scale_add\" nodedef=\"ND_scale_add\">\n"
            "    <multiply name=\"m\" type=\"float\">\n"
            "      <input name=\"in1\" type=\"float\" interfacename=\"x\" />\n"
            "      <input name=\"in2\" type=\"float\" interfacename=\"k\" />\n"
            "    </multiply>\n"
            "    <add name=\"a\" type=\"float\">\n"
            "      <input name=\"in1\" type=\"float\" nodename=\"m\" />\n"
            "      <input name=\"in2\" type=\"float\" interfacename=\"b\" />\n"
            "    </add>\n"
            "    <output name=\"out\" type=\"float\" nodename=\"a\" />\n"
            "  </nodegraph>\n"
            "  <nodegraph name=\"NG_caller\">\n"
            "    <scale_add name=\"sa\" type=\"float\">\n"
            "      <input name=\"x\" type=\"float\" value=\"0.2\" />\n"
            "    </scale_add>\n"
            "    <output name=\"out\" type=\"float\" nodename=\"sa\" />\n"
            "  </nodegraph>\n"
            "  <oren_nayar_diffuse_bsdf name=\"B_Matte\" type=\"BSDF\">\n"
            "    <input name=\"color\" type=\"color3\" value=\"0.9, 0.2, 0.1\" />\n"
            "    <input name=\"roughness\" type=\"float\" nodegraph=\"NG_caller\" output=\"out\" "
            "/>\n"
            "  </oren_nayar_diffuse_bsdf>\n"
            "  <conductor_bsdf name=\"B_Metal\" type=\"BSDF\">\n"
            "    <input name=\"ior\" type=\"color3\" value=\"0.2, 1.0, 1.5\" />\n"
            "    <input name=\"extinction\" type=\"color3\" value=\"3.5, 2.6, 1.9\" />\n"
            "    <input name=\"roughness\" type=\"float\" value=\"0.15\" />\n"
            "  </conductor_bsdf>\n"
            "  <dielectric_bsdf name=\"B_Glass\" type=\"BSDF\">\n"
            "    <input name=\"ior\" type=\"float\" value=\"1.52\" />\n"
            "    <input name=\"scatter_mode\" type=\"string\" value=\"RT\" />\n"
            "    <input name=\"roughness\" type=\"float\" value=\"0.02\" />\n"
            "  </dielectric_bsdf>\n"
            "  <surfacematerial name=\"M_Matte\" type=\"material\">\n"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"S_Matte\" />\n"
            "  </surfacematerial>\n"
            "  <surface name=\"S_Matte\" type=\"surfaceshader\">\n"
            "    <input name=\"bsdf\" type=\"BSDF\" nodename=\"B_Matte\" />\n"
            "  </surface>\n"
            "  <surfacematerial name=\"M_Metal\" type=\"material\">\n"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"B_Metal\" />\n"
            "  </surfacematerial>\n"
            "  <surfacematerial name=\"M_Glass\" type=\"material\">\n"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"B_Glass\" />\n"
            "  </surfacematerial>\n"
            "</materialx>\n";
        TEST_ASSERT(WriteText(libPath, libXml), "write lib.mtlx");

        MaterialXResult firstRes{};
        TEST_ASSERT(LoadMaterialXFile(libPath.string(), &firstRes),
                    "default LoadMaterialXFile failed");
        TEST_ASSERT(firstRes.material.type == MatTypeU32(MaterialType::kMatte),
                    "default material should be M_Matte");
        {
            SceneData sc{};
            uint32_t rid = 0u;
            CompiledProceduralGraphs comp{};
            TEST_ASSERT(CompileSingleResult(firstRes, false, &sc, &rid, &comp),
                        "compile functional nodegraph failed");
            Vec4f rVal{};
            TEST_ASSERT(EvalProcChannel(comp, sc, rid, ProceduralChannel::kRoughness,
                                        Vec2f(0.5f, 0.5f), &rVal),
                        "eval functional nodegraph kRoughness failed");
            TEST_ASSERT(Near(rVal.x, 0.5f, 1e-3f),
                        "functional nodegraph nodedef result expected 0.5");
        }

        MaterialXResult metalRes{};
        TEST_ASSERT(LoadMaterialXFile(libPath.string(), &metalRes, "M_Metal"),
                    "targetMaterial=M_Metal failed");
        TEST_ASSERT(metalRes.material.type == MatTypeU32(MaterialType::kMetal),
                    "M_Metal should resolve to kMetal");

        MaterialXResult badRes{};
        TEST_ASSERT(!LoadMaterialXFile(libPath.string(), &badRes, "M_Missing"),
                    "unknown targetMaterial should return false");

        std::vector<MaterialXLibraryEntry> libEntries;
        TEST_ASSERT(LoadMaterialXLibrary(libPath.string(), &libEntries) && libEntries.size() == 3u,
                    "LoadMaterialXLibrary should return 3 materials");
        TEST_ASSERT(libEntries[0].name == "M_Matte" &&
                        libEntries[0].result.material.type == MatTypeU32(MaterialType::kMatte) &&
                        libEntries[1].name == "M_Metal" &&
                        libEntries[1].result.material.type == MatTypeU32(MaterialType::kMetal) &&
                        libEntries[2].name == "M_Glass" &&
                        libEntries[2].result.material.type == MatTypeU32(MaterialType::kGlass),
                    "LoadMaterialXLibrary entry names/types mismatch");

        std::vector<MaterialXLibraryEntry> strEntries;
        TEST_ASSERT(LoadMaterialXLibraryFromString(libXml, &strEntries) && strEntries.size() == 3u,
                    "LoadMaterialXLibraryFromString should return 3 entries");
    }

    {
        MaterialXResult bad{};
        TEST_ASSERT(!LoadMaterialXString("", &bad), "empty XML should return false");
        TEST_ASSERT(!LoadMaterialXString("<materialx><broken", &bad),
                    "malformed XML should return false");
        TEST_ASSERT(!LoadMaterialXFile("build/p33_nonexistent_materialx_file.mtlx", &bad),
                    "missing file should return false");
    }

    return true;
}

bool CheckBsdfEdfAndSurfaceParity() {
    using namespace pbrt;

    {
        const std::string xml =
            "<?xml version=\"1.0\"?>\n"
            "<materialx version=\"1.38\">\n"
            "  <nodegraph name=\"NG_coat\">\n"
            "    <checkerboard name=\"chk\" type=\"float\">\n"
            "      <input name=\"color1\" type=\"float\" value=\"0.05\" />\n"
            "      <input name=\"color2\" type=\"float\" value=\"0.25\" />\n"
            "      <input name=\"uvtiling\" type=\"vector2\" value=\"4, 4\" />\n"
            "    </checkerboard>\n"
            "    <output name=\"r\" type=\"float\" nodename=\"chk\" />\n"
            "  </nodegraph>\n"
            "  <dielectric_bsdf name=\"coat\" type=\"BSDF\">\n"
            "    <input name=\"ior\" type=\"float\" value=\"1.55\" />\n"
            "    <input name=\"roughness\" type=\"float\" nodegraph=\"NG_coat\" output=\"r\" />\n"
            "  </dielectric_bsdf>\n"
            "  <conductor_bsdf name=\"base\" type=\"BSDF\">\n"
            "    <input name=\"ior\" type=\"color3\" value=\"0.22, 0.95, 1.38\" />\n"
            "    <input name=\"extinction\" type=\"color3\" value=\"3.2, 2.4, 1.9\" />\n"
            "    <input name=\"roughness\" type=\"vector2\" value=\"0.12, 0.28\" />\n"
            "  </conductor_bsdf>\n"
            "  <layer name=\"car\" type=\"BSDF\">\n"
            "    <input name=\"top\" type=\"BSDF\" nodename=\"coat\" />\n"
            "    <input name=\"base\" type=\"BSDF\" nodename=\"base\" />\n"
            "  </layer>\n"
            "  <surfacematerial name=\"M_LayerMetal\" type=\"material\">\n"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"car\" />\n"
            "  </surfacematerial>\n"
            "</materialx>\n";
        MaterialXResult res{};
        TEST_ASSERT(LoadMaterialXString(xml, &res), "<layer> over conductor failed");
        TEST_ASSERT(res.material.type == MatTypeU32(MaterialType::kLayered),
                    "<layer> should remain kLayered even with procedural top roughness");
        TEST_ASSERT(Near(res.material.eta, 1.55f), "<layer> top dielectric ior mismatch");
        TEST_ASSERT(res.extraMaterials.size() == 1u &&
                        res.extraMaterialExts.size() == res.extraMaterials.size(),
                    "<layer> extraMaterials/extraMaterialExts out of sync");
        TEST_ASSERT(res.material.layerBottomMatId == 0u,
                    "<layer> local layerBottomMatId should be 0");
        TEST_ASSERT(res.extraMaterials[0].type == MatTypeU32(MaterialType::kMetal) &&
                        VecNear(res.extraMaterials[0].specular, Vec3f(0.22f, 0.95f, 1.38f)) &&
                        VecNear(res.extraMaterials[0].k, Vec3f(3.2f, 2.4f, 1.9f)) &&
                        Near(res.extraMaterials[0].roughness, 0.12f) &&
                        Near(res.extraMaterials[0].roughnessV, 0.28f),
                    "<layer> bottom conductor properties mismatch");

        SceneData sc{};
        sc.materials.push_back(GpuMaterial{});
        uint32_t rootId = 0u;
        CompiledProceduralGraphs comp{};
        TEST_ASSERT(CompileSingleResult(res, false, &sc, &rootId, &comp),
                    "CompileSingleResult failed for <layer>");
        TEST_ASSERT(sc.materials[rootId].layerBottomMatId == rootId + 1u,
                    "AppendMaterialXResult layerBottomMatId remap mismatch");
        Vec4f topRough{};
        TEST_ASSERT(EvalProcChannel(comp, sc, rootId, ProceduralChannel::kRoughness,
                                    Vec2f(0.05f, 0.05f), &topRough),
                    "procedural top coat roughness on <layer> failed");
        TEST_ASSERT(topRough.x >= 0.04f && topRough.x <= 0.26f,
                    "procedural <layer> roughness out of range");
    }

    {
        const std::string xml =
            "<?xml version=\"1.0\"?>\n"
            "<materialx version=\"1.38\">\n"
            "  <dielectric_bsdf name=\"coat\" type=\"BSDF\">\n"
            "    <input name=\"ior\" type=\"float\" value=\"1.48\" />\n"
            "    <input name=\"roughness\" type=\"float\" value=\"0.08\" />\n"
            "  </dielectric_bsdf>\n"
            "  <oren_nayar_diffuse_bsdf name=\"clay\" type=\"BSDF\">\n"
            "    <input name=\"color\" type=\"color3\" value=\"0.8, 0.2, 0.1\" />\n"
            "    <input name=\"roughness\" type=\"float\" value=\"0.6\" />\n"
            "  </oren_nayar_diffuse_bsdf>\n"
            "  <layer name=\"glazed\" type=\"BSDF\">\n"
            "    <input name=\"top\" type=\"BSDF\" nodename=\"coat\" />\n"
            "    <input name=\"base\" type=\"BSDF\" nodename=\"clay\" />\n"
            "  </layer>\n"
            "</materialx>\n";
        MaterialXResult res{};
        TEST_ASSERT(LoadMaterialXString(xml, &res), "<layer> over oren_nayar failed");
        TEST_ASSERT(res.material.type == MatTypeU32(MaterialType::kLayered) &&
                        res.extraMaterials.size() == 1u &&
                        res.extraMaterials[0].type == MatTypeU32(MaterialType::kMatte) &&
                        VecNear(res.extraMaterials[0].albedo, Vec3f(0.8f, 0.2f, 0.1f)) &&
                        Near(res.extraMaterials[0].roughness, 0.6f),
                    "<layer> over oren_nayar properties mismatch");
    }

    {
        const std::string xmlR =
            "<materialx version=\"1.38\">"
            "  <dielectric_bsdf name=\"d\" type=\"BSDF\">"
            "    <input name=\"tint\" type=\"color3\" value=\"0.9, 0.95, 1.0\" />"
            "    <input name=\"ior\" type=\"float\" value=\"1.6\" />"
            "    <input name=\"roughness\" type=\"vector2\" value=\"0.1, 0.3\" />"
            "    <input name=\"scatter_mode\" type=\"string\" value=\"R\" />"
            "    <input name=\"weight\" type=\"float\" value=\"0.8\" />"
            "  </dielectric_bsdf>"
            "</materialx>";
        MaterialXResult rRes{};
        TEST_ASSERT(LoadMaterialXString(xmlR, &rRes), "dielectric R failed");
        TEST_ASSERT(rRes.material.type == MatTypeU32(MaterialType::kPlastic) &&
                        Near(rRes.material.eta, 1.6f) && Near(rRes.material.roughness, 0.1f) &&
                        Near(rRes.material.roughnessV, 0.3f),
                    "dielectric scatter_mode=R should compile to glossy dielectric (kPlastic)");

        const std::string xmlT =
            "<materialx version=\"1.38\">"
            "  <dielectric_bsdf name=\"d\" type=\"BSDF\">"
            "    <input name=\"tint\" type=\"color3\" value=\"0.85, 0.95, 0.9\" />"
            "    <input name=\"ior\" type=\"float\" value=\"1.52\" />"
            "    <input name=\"roughness\" type=\"float\" value=\"0.05\" />"
            "    <input name=\"scatter_mode\" type=\"string\" value=\"T\" />"
            "  </dielectric_bsdf>"
            "</materialx>";
        MaterialXResult tRes{};
        TEST_ASSERT(LoadMaterialXString(xmlT, &tRes), "dielectric T failed");
        TEST_ASSERT(tRes.material.type == MatTypeU32(MaterialType::kGlass) &&
                        Near(tRes.material.eta, 1.52f) && Near(tRes.material.roughness, 0.05f),
                    "dielectric scatter_mode=T should compile to refractive kGlass");

        const std::string xmlArt =
            "<materialx version=\"1.38\">"
            "  <conductor_bsdf name=\"c\" type=\"BSDF\">"
            "    <input name=\"reflectivity\" type=\"color3\" value=\"0.92, 0.72, 0.25\" />"
            "    <input name=\"edge_color\" type=\"color3\" value=\"0.98, 0.9, 0.65\" />"
            "    <input name=\"roughness\" type=\"float\" value=\"0.18\" />"
            "  </conductor_bsdf>"
            "</materialx>";
        MaterialXResult artRes{};
        TEST_ASSERT(LoadMaterialXString(xmlArt, &artRes), "conductor artistic failed");
        TEST_ASSERT(artRes.material.type == MatTypeU32(MaterialType::kMetal) &&
                        artRes.material.specular.x > 0.0f && artRes.material.k.x > 0.0f &&
                        Near(artRes.material.roughness, 0.18f),
                    "conductor artistic reflectivity/edge_color -> eta/k mismatch");
    }

    {
        const std::string xmlBurley =
            "<materialx version=\"1.38\"><burley_diffuse_bsdf name=\"b\" type=\"BSDF\">"
            "<input name=\"color\" type=\"color3\" value=\"0.4, 0.6, 0.2\" />"
            "<input name=\"roughness\" type=\"float\" value=\"0.35\" />"
            "<input name=\"weight\" type=\"float\" value=\"0.5\" />"
            "</burley_diffuse_bsdf></materialx>";
        MaterialXResult bRes{};
        TEST_ASSERT(LoadMaterialXString(xmlBurley, &bRes) &&
                        bRes.material.type == MatTypeU32(MaterialType::kMatte) &&
                        VecNear(bRes.material.albedo, Vec3f(0.2f, 0.3f, 0.1f)) &&
                        Near(bRes.material.roughness, 0.35f),
                    "burley_diffuse_bsdf mismatch");

        const std::string xmlTrans =
            "<materialx version=\"1.38\"><translucent_bsdf name=\"t\" type=\"BSDF\">"
            "<input name=\"color\" type=\"color3\" value=\"0.8, 0.4, 0.2\" />"
            "<input name=\"weight\" type=\"float\" value=\"0.5\" />"
            "</translucent_bsdf></materialx>";
        MaterialXResult trRes{};
        TEST_ASSERT(LoadMaterialXString(xmlTrans, &trRes) &&
                        trRes.material.type == MatTypeU32(MaterialType::kTranslucent) &&
                        VecNear(trRes.material.k, Vec3f(0.4f, 0.2f, 0.1f)),
                    "translucent_bsdf mismatch");

        const std::string xmlSheen =
            "<materialx version=\"1.38\"><sheen_bsdf name=\"s\" type=\"BSDF\">"
            "<input name=\"color\" type=\"color3\" value=\"0.7, 0.3, 0.9\" />"
            "<input name=\"roughness\" type=\"float\" value=\"0.4\" />"
            "<input name=\"weight\" type=\"float\" value=\"0.9\" />"
            "</sheen_bsdf></materialx>";
        MaterialXResult shRes{};
        TEST_ASSERT(LoadMaterialXString(xmlSheen, &shRes) &&
                        shRes.material.type == MatTypeU32(MaterialType::kPrincipled) &&
                        Near(shRes.material.sheenRoughness, 0.4f) &&
                        VecNear(shRes.material.sheenColor, Vec3f(0.63f, 0.27f, 0.81f)),
                    "sheen_bsdf mismatch");

        const std::string xmlTf = "<materialx version=\"1.38\">"
                                  "  <dielectric_bsdf name=\"inner\" type=\"BSDF\">"
                                  "    <input name=\"ior\" type=\"float\" value=\"1.5\" />"
                                  "    <input name=\"scatter_mode\" type=\"string\" value=\"RT\" />"
                                  "  </dielectric_bsdf>"
                                  "  <thin_film_bsdf name=\"tf\" type=\"BSDF\">"
                                  "    <input name=\"bsdf\" type=\"BSDF\" nodename=\"inner\" />"
                                  "    <input name=\"thickness\" type=\"float\" value=\"550.0\" />"
                                  "    <input name=\"ior\" type=\"float\" value=\"1.38\" />"
                                  "  </thin_film_bsdf>"
                                  "</materialx>";
        MaterialXResult tfRes{};
        TEST_ASSERT(LoadMaterialXString(xmlTf, &tfRes) &&
                        tfRes.material.type == MatTypeU32(MaterialType::kGlass) &&
                        Near(tfRes.material.iridescenceThicknessNm, 550.0f) &&
                        Near(tfRes.material.iridescenceIor, 1.38f),
                    "thin_film_bsdf wrapping mismatch");

        const std::string xmlSchlick =
            "<materialx version=\"1.38\"><generalized_schlick_bsdf name=\"gs\" type=\"BSDF\">"
            "<input name=\"color0\" type=\"color3\" value=\"0.2, 0.4, 0.8\" />"
            "<input name=\"color90\" type=\"color3\" value=\"0.9, 0.95, 1.0\" />"
            "<input name=\"roughness\" type=\"float\" value=\"0.22\" />"
            "<input name=\"exponent\" type=\"float\" value=\"5.0\" />"
            "<input name=\"scatter_mode\" type=\"string\" value=\"R\" />"
            "</generalized_schlick_bsdf></materialx>";
        MaterialXResult gsRes{};
        TEST_ASSERT(LoadMaterialXString(xmlSchlick, &gsRes) &&
                        gsRes.material.type == MatTypeU32(MaterialType::kPrincipled) &&
                        VecNear(gsRes.material.albedo, Vec3f(0.2f, 0.4f, 0.8f)) &&
                        Near(gsRes.material.metallic, 1.0f) && gsRes.material.specular.x > 0.5f &&
                        Near(gsRes.material.roughness, 0.22f),
                    "generalized_schlick_bsdf mismatch");

        const std::string xmlSss =
            "<materialx version=\"1.38\"><subsurface_bsdf name=\"ss\" type=\"BSDF\">"
            "<input name=\"color\" type=\"color3\" value=\"0.9, 0.4, 0.3\" />"
            "<input name=\"radius\" type=\"color3\" value=\"0.3, 0.15, 0.08\" />"
            "<input name=\"anisotropy\" type=\"float\" value=\"0.25\" />"
            "<input name=\"weight\" type=\"float\" value=\"1.0\" />"
            "</subsurface_bsdf></materialx>";
        MaterialXResult sssRes{};
        TEST_ASSERT(LoadMaterialXString(xmlSss, &sssRes) &&
                        sssRes.material.type == MatTypeU32(MaterialType::kSubsurface) &&
                        VecNear(sssRes.material.sssMeanFreePath, Vec3f(0.3f, 0.15f, 0.08f)) &&
                        Near(sssRes.material.sssAnisotropy, 0.25f),
                    "subsurface_bsdf mismatch");
    }

    {
        const std::string xml =
            "<?xml version=\"1.0\"?>\n"
            "<materialx version=\"1.38\">\n"
            "  <conductor_bsdf name=\"gold\" type=\"BSDF\">\n"
            "    <input name=\"ior\" type=\"color3\" value=\"0.2, 0.5, 1.4\" />\n"
            "    <input name=\"extinction\" type=\"color3\" value=\"3.5, 2.5, 1.8\" />\n"
            "    <input name=\"roughness\" type=\"float\" value=\"0.1\" />\n"
            "  </conductor_bsdf>\n"
            "  <oren_nayar_diffuse_bsdf name=\"clay\" type=\"BSDF\">\n"
            "    <input name=\"color\" type=\"color3\" value=\"0.8, 0.1, 0.1\" />\n"
            "    <input name=\"roughness\" type=\"float\" value=\"0.5\" />\n"
            "  </oren_nayar_diffuse_bsdf>\n"
            "  <mix name=\"bsdf_mix\" type=\"BSDF\">\n"
            "    <input name=\"fg\" type=\"BSDF\" nodename=\"gold\" />\n"
            "    <input name=\"bg\" type=\"BSDF\" nodename=\"clay\" />\n"
            "    <input name=\"mix\" type=\"float\" value=\"0.35\" />\n"
            "  </mix>\n"
            "</materialx>\n";
        MaterialXResult res{};
        TEST_ASSERT(LoadMaterialXString(xml, &res), "BSDF <mix> failed");
        TEST_ASSERT(res.material.type == MatTypeU32(MaterialType::kMix) &&
                        (res.material.flags & kMatFlagHasExt) != 0u,
                    "BSDF <mix> should produce kMix with kMatFlagHasExt");
        TEST_ASSERT(Near(res.materialExt.mixAmount, 0.35f), "BSDF <mix> mixAmount mismatch");
        TEST_ASSERT(res.extraMaterials.size() == 2u && res.extraMaterialExts.size() == 2u,
                    "BSDF <mix> should populate 2 synced extraMaterials + extraMaterialExts");

        SceneData sc{};
        sc.materials.push_back(GpuMaterial{});
        sc.materials.push_back(GpuMaterial{});
        uint32_t rootId = 0u;
        CompiledProceduralGraphs comp{};
        TEST_ASSERT(CompileSingleResult(res, false, &sc, &rootId, &comp),
                    "AppendMaterialXResult for BSDF <mix> failed");
        const uint32_t m0 = sc.materialExt[rootId].mixMatId0;
        const uint32_t m1 = sc.materialExt[rootId].mixMatId1;
        TEST_ASSERT(m0 > rootId && m1 > rootId && m0 != m1 && m0 < sc.materials.size() &&
                        m1 < sc.materials.size(),
                    "BSDF <mix> mixMatId0/mixMatId1 remapped out of bounds");
        TEST_ASSERT(sc.materials[m0].type == MatTypeU32(MaterialType::kMatte) &&
                        sc.materials[m1].type == MatTypeU32(MaterialType::kMetal),
                    "BSDF <mix> bg (m0) should be kMatte and fg (m1) should be kMetal");
    }

    {
        const std::string xmlSurf =
            "<?xml version=\"1.0\"?>\n"
            "<materialx version=\"1.38\">\n"
            "  <oren_nayar_diffuse_bsdf name=\"diff\" type=\"BSDF\">\n"
            "    <input name=\"color\" type=\"color3\" value=\"0.2, 0.4, 0.6\" />\n"
            "  </oren_nayar_diffuse_bsdf>\n"
            "  <uniform_edf name=\"emit\" type=\"EDF\">\n"
            "    <input name=\"color\" type=\"color3\" value=\"1.0, 0.4, 0.1\" />\n"
            "    <input name=\"intensity\" type=\"float\" value=\"5.0\" />\n"
            "  </uniform_edf>\n"
            "  <surface name=\"surf\" type=\"surfaceshader\">\n"
            "    <input name=\"bsdf\" type=\"BSDF\" nodename=\"diff\" />\n"
            "    <input name=\"edf\" type=\"EDF\" nodename=\"emit\" />\n"
            "    <input name=\"opacity\" type=\"float\" value=\"0.75\" />\n"
            "  </surface>\n"
            "</materialx>\n";
        MaterialXResult sRes{};
        TEST_ASSERT(LoadMaterialXString(xmlSurf, &sRes), "<surface> + <uniform_edf> failed");
        const Vec3f sEmit = sRes.materialExt.emissionColor * sRes.materialExt.emissionScale;
        TEST_ASSERT(VecNear(sRes.material.albedo, Vec3f(0.2f, 0.4f, 0.6f)) &&
                        VecNear(sEmit, Vec3f(5.0f, 2.0f, 0.5f)) &&
                        Near(sRes.material.opacity, 0.75f),
                    "<surface> bsdf+edf+opacity mismatch");

        const std::string xmlConical =
            "<materialx version=\"1.38\">"
            "  <conical_edf name=\"cedf\" type=\"EDF\">"
            "    <input name=\"color\" type=\"color3\" value=\"0.2, 0.5, 1.0\" />"
            "    <input name=\"intensity\" type=\"float\" value=\"10.0\" />"
            "  </conical_edf>"
            "  <surface name=\"s\" type=\"surfaceshader\">"
            "    <input name=\"edf\" type=\"EDF\" nodename=\"cedf\" />"
            "  </surface>"
            "</materialx>";
        MaterialXResult cRes{};
        TEST_ASSERT(LoadMaterialXString(xmlConical, &cRes) &&
                        VecNear(cRes.materialExt.emissionColor * cRes.materialExt.emissionScale,
                                Vec3f(2.0f, 5.0f, 10.0f)),
                    "<conical_edf> mismatch");

        const std::string xmlGltf =
            "<materialx version=\"1.38\"><gltf_pbr name=\"gp\" type=\"surfaceshader\">"
            "<input name=\"base_color\" type=\"color3\" value=\"0.8, 0.3, 0.1\" />"
            "<input name=\"metallic\" type=\"float\" value=\"0.2\" />"
            "<input name=\"roughness\" type=\"float\" value=\"0.4\" />"
            "<input name=\"ior\" type=\"float\" value=\"1.6\" />"
            "<input name=\"specular\" type=\"float\" value=\"0.7\" />"
            "<input name=\"clearcoat\" type=\"float\" value=\"0.5\" />"
            "<input name=\"clearcoat_roughness\" type=\"float\" value=\"0.12\" />"
            "<input name=\"sheen_color\" type=\"color3\" value=\"0.9, 0.8, 0.7\" />"
            "<input name=\"transmission\" type=\"float\" value=\"0.35\" />"
            "<input name=\"emissive\" type=\"color3\" value=\"2.0, 1.0, 0.5\" />"
            "</gltf_pbr></materialx>";
        MaterialXResult gRes{};
        TEST_ASSERT(LoadMaterialXString(xmlGltf, &gRes) &&
                        gRes.material.type == MatTypeU32(MaterialType::kPrincipled) &&
                        Near(gRes.material.metallic, 0.2f) && Near(gRes.material.clearcoat, 0.5f) &&
                        Near(gRes.materialExt.transmissionWeight, 0.35f) &&
                        Near(gRes.material.specularFactor, 0.7f) &&
                        VecNear(gRes.materialExt.emissionColor * gRes.materialExt.emissionScale,
                                Vec3f(2.0f, 1.0f, 0.5f)),
                    "<gltf_pbr> inputs mismatch");

        const std::string xmlUsd =
            "<materialx version=\"1.38\"><usd_preview_surface name=\"up\" type=\"surfaceshader\">"
            "<input name=\"diffuseColor\" type=\"color3\" value=\"0.1, 0.6, 0.9\" />"
            "<input name=\"useSpecularWorkflow\" type=\"integer\" value=\"1\" />"
            "<input name=\"specularColor\" type=\"color3\" value=\"0.9, 0.8, 0.4\" />"
            "<input name=\"roughness\" type=\"float\" value=\"0.3\" />"
            "<input name=\"clearcoat\" type=\"float\" value=\"0.4\" />"
            "<input name=\"ior\" type=\"float\" value=\"1.55\" />"
            "<input name=\"opacity\" type=\"float\" value=\"0.85\" />"
            "<input name=\"emissiveColor\" type=\"color3\" value=\"0.5, 0.2, 0.0\" />"
            "</usd_preview_surface></materialx>";
        MaterialXResult uRes{};
        TEST_ASSERT(LoadMaterialXString(xmlUsd, &uRes) &&
                        uRes.material.type == MatTypeU32(MaterialType::kSubstrate) &&
                        VecNear(uRes.material.albedo, Vec3f(0.1f, 0.6f, 0.9f)) &&
                        VecNear(uRes.material.specular, Vec3f(0.9f, 0.8f, 0.4f)) &&
                        Near(uRes.material.clearcoat, 0.4f) && Near(uRes.material.opacity, 0.85f) &&
                        VecNear(uRes.materialExt.emissionColor * uRes.materialExt.emissionScale,
                                Vec3f(0.5f, 0.2f, 0.0f)),
                    "<usd_preview_surface> specular workflow mismatch");

        const std::string xmlUsdMetal =
            "<materialx version=\"1.38\"><usd_preview_surface name=\"upm\" type=\"surfaceshader\">"
            "<input name=\"diffuseColor\" type=\"color3\" value=\"0.9, 0.7, 0.3\" />"
            "<input name=\"useSpecularWorkflow\" type=\"integer\" value=\"0\" />"
            "<input name=\"metallic\" type=\"float\" value=\"0.75\" />"
            "<input name=\"roughness\" type=\"float\" value=\"0.25\" />"
            "<input name=\"clearcoat\" type=\"float\" value=\"0.35\" />"
            "</usd_preview_surface></materialx>";
        MaterialXResult umRes{};
        TEST_ASSERT(LoadMaterialXString(xmlUsdMetal, &umRes) &&
                        umRes.material.type == MatTypeU32(MaterialType::kPrincipled) &&
                        Near(umRes.material.metallic, 0.75f) &&
                        Near(umRes.material.clearcoat, 0.35f) &&
                        Near(umRes.material.roughness, 0.25f),
                    "<usd_preview_surface> metallic workflow mismatch");
    }

    return true;
}

bool CheckOpenPbrAndStandardSurfaceParity() {
    using namespace pbrt;

    {
        const std::filesystem::path tmpDir =
            std::filesystem::path("build") / "p33_test_mtlx_openpbr";
        TempDirGuard guard(tmpDir);
        TEST_ASSERT(WriteSolidRgbaPng(tmpDir / "nrm.png", 4u, 4u, 192u, 128u, 224u, 255u),
                    "write nrm.png");
        TEST_ASSERT(WriteSolidRgbaPng(tmpDir / "coat_nrm.png", 4u, 4u, 128u, 192u, 224u, 255u),
                    "write coat_nrm.png");

        const std::string xmlOpenPbr =
            "<?xml version=\"1.0\"?>\n"
            "<materialx version=\"1.38\">\n"
            "  <nodegraph name=\"NG_norms\">\n"
            "    <image name=\"gn_img\" type=\"vector3\">\n"
            "      <input name=\"file\" type=\"filename\" value=\"nrm.png\" />\n"
            "    </image>\n"
            "    <normalmap name=\"gn\" type=\"vector3\">\n"
            "      <input name=\"in\" type=\"vector3\" nodename=\"gn_img\" />\n"
            "    </normalmap>\n"
            "    <image name=\"cn_img\" type=\"vector3\">\n"
            "      <input name=\"file\" type=\"filename\" value=\"coat_nrm.png\" />\n"
            "    </image>\n"
            "    <normalmap name=\"cn\" type=\"vector3\">\n"
            "      <input name=\"in\" type=\"vector3\" nodename=\"cn_img\" />\n"
            "    </normalmap>\n"
            "    <output name=\"gn_out\" type=\"vector3\" nodename=\"gn\" />\n"
            "    <output name=\"cn_out\" type=\"vector3\" nodename=\"cn\" />\n"
            "  </nodegraph>\n"
            "  <open_pbr_surface name=\"S_OPBR\" type=\"surfaceshader\">\n"
            "    <input name=\"base_color\" type=\"color3\" value=\"0.6, 0.3, 0.2\" />\n"
            "    <input name=\"specular_weight\" type=\"float\" value=\"0.65\" />\n"
            "    <input name=\"specular_color\" type=\"color3\" value=\"0.8, 0.9, 1.0\" />\n"
            "    <input name=\"specular_roughness\" type=\"float\" value=\"0.4\" />\n"
            "    <input name=\"specular_roughness_anisotropy\" type=\"float\" value=\"0.5\" />\n"
            "    <input name=\"specular_roughness_anisotropy_rotation\" type=\"float\" "
            "value=\"0.25\" />\n"
            "    <input name=\"transmission_weight\" type=\"float\" value=\"0.55\" />\n"
            "    <input name=\"transmission_color\" type=\"color3\" value=\"0.5, 0.8, 0.9\" />\n"
            "    <input name=\"transmission_depth\" type=\"float\" value=\"2.0\" />\n"
            "    <input name=\"transmission_dispersion_abbe_number\" type=\"float\" value=\"42.0\" "
            "/>\n"
            "    <input name=\"coat_weight\" type=\"float\" value=\"0.4\" />\n"
            "    <input name=\"coat_color\" type=\"color3\" value=\"0.9, 0.5, 0.2\" />\n"
            "    <input name=\"coat_ior\" type=\"float\" value=\"1.65\" />\n"
            "    <input name=\"coat_roughness_anisotropy\" type=\"float\" value=\"0.4\" />\n"
            "    <input name=\"coat_darkening\" type=\"float\" value=\"0.75\" />\n"
            "    <input name=\"geometry_coat_normal\" type=\"vector3\" nodegraph=\"NG_norms\" "
            "output=\"cn_out\" />\n"
            "    <input name=\"thin_film_weight\" type=\"float\" value=\"1.0\" />\n"
            "    <input name=\"thin_film_thickness\" type=\"float\" value=\"0.5\" />\n"
            "    <input name=\"thin_film_ior\" type=\"float\" value=\"1.4\" />\n"
            "    <input name=\"fuzz_weight\" type=\"float\" value=\"0.0\" />\n"
            "    <input name=\"fuzz_color\" type=\"color3\" value=\"1.0, 0.2, 0.8\" />\n"
            "    <input name=\"emission_luminance\" type=\"float\" value=\"3.5\" />\n"
            "    <input name=\"geometry_thin_walled\" type=\"boolean\" value=\"true\" />\n"
            "    <input name=\"geometry_normal\" type=\"vector3\" nodegraph=\"NG_norms\" "
            "output=\"gn_out\" />\n"
            "  </open_pbr_surface>\n"
            "</materialx>\n";
        const std::filesystem::path pOpbr = tmpDir / "opbr.mtlx";
        TEST_ASSERT(WriteText(pOpbr, xmlOpenPbr), "write opbr.mtlx");

        MaterialXResult r{};
        TEST_ASSERT(LoadMaterialXFile(pOpbr.string(), &r), "load opbr.mtlx failed");
        TEST_ASSERT(r.material.type == MatTypeU32(MaterialType::kPrincipled),
                    "mixed transmission+coat OpenPBR should stay continuous kPrincipled");
        TEST_ASSERT(Near(r.materialExt.transmissionWeight, 0.55f),
                    "continuous transmissionWeight mismatch");
        TEST_ASSERT(Near(r.material.iridescenceThicknessNm, 500.0f) &&
                        Near(r.material.iridescenceIor, 1.4f),
                    "OpenPBR thin_film_thickness=0.5 um should convert to 500 nm");
        TEST_ASSERT(Near(r.material.specularFactor, 0.65f) &&
                        VecNear(r.material.specular, Vec3f(0.8f, 0.9f, 1.0f)) &&
                        r.material.roughness > r.material.roughnessV + 0.05f &&
                        Near(r.materialExt.anisotropyRotation, 0.25f * 2.0f * kPi),
                    "OpenPBR specular weight/color/anisotropy/rotation mismatch");
        const Vec3f expectedSigma(-std::log(0.5f) * 0.5f, -std::log(0.8f) * 0.5f,
                                  -std::log(0.9f) * 0.5f);
        TEST_ASSERT(VecNear(r.material.attenuationSigma, expectedSigma, 1e-3f) &&
                        Near(r.material.dispersionAbbe, 42.0f),
                    "OpenPBR Beer-Lambert attenuationSigma / dispersionAbbe mismatch");
        TEST_ASSERT(
            VecNear(r.materialExt.coatColor, Vec3f(0.9f, 0.5f, 0.2f)) &&
                Near(r.materialExt.coatIor, 1.65f) && Near(r.materialExt.coatAnisotropy, 0.4f) &&
                Near(r.materialExt.coatDarkening, 0.75f) && r.materialExt.coatNormalTexId >= 0,
            "OpenPBR coat_color/ior/anisotropy/darkening/geometry_coat_normal mismatch");
        TEST_ASSERT(VecNear(r.material.sheenColor, Vec3f(0.0f)),
                    "fuzz_weight=0 must suppress fuzz_color");
        TEST_ASSERT(VecNear(r.materialExt.emissionColor * r.materialExt.emissionScale,
                            Vec3f(3.5f, 3.5f, 3.5f)),
                    "emission_luminance without emission_color should emit white * luminance");
        TEST_ASSERT((r.material.flags & kMatFlagThinWalled) != 0u,
                    "geometry_thin_walled should set kMatFlagThinWalled");
        TEST_ASSERT(r.material.normalTexId >= 0, "geometry_normal normalTexId should be bound");
    }

    {
        const std::string xmlDefaultEmit =
            "<materialx version=\"1.38\"><open_pbr_surface name=\"d\" type=\"surfaceshader\">"
            "<input name=\"base_color\" type=\"color3\" value=\"0.5, 0.5, 0.5\" />"
            "<input name=\"base_diffuse_roughness\" type=\"float\" value=\"0.55\" />"
            "<input name=\"specular_weight\" type=\"float\" value=\"0.0\" />"
            "</open_pbr_surface></materialx>";
        MaterialXResult deRes{};
        TEST_ASSERT(LoadMaterialXString(xmlDefaultEmit, &deRes) &&
                        VecNear(deRes.materialExt.emissionColor * deRes.materialExt.emissionScale,
                                Vec3f(0.0f)) &&
                        Near(deRes.material.roughness, 0.55f),
                    "omitted emission must default to 0, base_diffuse_roughness must apply");

        const std::string xmlPureGlass =
            "<materialx version=\"1.38\"><open_pbr_surface name=\"g\" type=\"surfaceshader\">"
            "<input name=\"transmission_weight\" type=\"float\" value=\"1.0\" />"
            "<input name=\"transmission_color\" type=\"color3\" value=\"0.9, 0.95, 1.0\" />"
            "<input name=\"specular_ior\" type=\"float\" value=\"1.52\" />"
            "<input name=\"specular_roughness\" type=\"float\" value=\"0.05\" />"
            "</open_pbr_surface></materialx>";
        MaterialXResult pgRes{};
        TEST_ASSERT(LoadMaterialXString(xmlPureGlass, &pgRes) &&
                        pgRes.material.type == MatTypeU32(MaterialType::kGlass) &&
                        Near(pgRes.material.eta, 1.52f),
                    "pure transmission=1 without metal/coat/sheen should specialize kGlass");

        const std::string xmlContSss =
            "<materialx version=\"1.38\"><open_pbr_surface name=\"s\" type=\"surfaceshader\">"
            "<input name=\"base_color\" type=\"color3\" value=\"0.8, 0.5, 0.4\" />"
            "<input name=\"base_metalness\" type=\"float\" value=\"0.3\" />"
            "<input name=\"subsurface_weight\" type=\"float\" value=\"0.4\" />"
            "<input name=\"subsurface_color\" type=\"color3\" value=\"0.9, 0.2, 0.1\" />"
            "<input name=\"subsurface_radius\" type=\"float\" value=\"2.0\" />"
            "<input name=\"subsurface_radius_scale\" type=\"color3\" value=\"0.5, 0.25, 0.1\" />"
            "<input name=\"subsurface_scatter_anisotropy\" type=\"float\" value=\"0.3\" />"
            "</open_pbr_surface></materialx>";
        MaterialXResult csRes{};
        TEST_ASSERT(LoadMaterialXString(xmlContSss, &csRes) &&
                        csRes.material.type == MatTypeU32(MaterialType::kPrincipled) &&
                        Near(csRes.materialExt.subsurfaceWeight, 0.4f) &&
                        Near(csRes.material.metallic, 0.3f) &&
                        Near(csRes.materialExt.sssScale, 2.0f) &&
                        VecNear(csRes.material.sssMeanFreePath, Vec3f(0.2f, 0.1f, 0.04f)) &&
                        Near(csRes.material.sssAnisotropy, 0.3f),
                    "subsurface + metallic should remain kPrincipled with continuous sssWeight");

        const std::string xmlStdSurf =
            "<materialx version=\"1.38\"><standard_surface name=\"ss\" type=\"surfaceshader\">"
            "<input name=\"base_color\" type=\"color3\" value=\"0.5, 0.5, 0.5\" />"
            "<input name=\"thin_film_thickness\" type=\"float\" value=\"420.0\" />"
            "<input name=\"thin_film_IOR\" type=\"float\" value=\"1.45\" />"
            "<input name=\"emission\" type=\"float\" value=\"2.5\" />"
            "<input name=\"sheen\" type=\"float\" value=\"0.0\" />"
            "<input name=\"sheen_color\" type=\"color3\" value=\"0.9, 0.2, 0.1\" />"
            "</standard_surface></materialx>";
        MaterialXResult ssRes{};
        TEST_ASSERT(LoadMaterialXString(xmlStdSurf, &ssRes) &&
                        Near(ssRes.material.iridescenceThicknessNm, 420.0f) &&
                        VecNear(ssRes.materialExt.emissionColor * ssRes.materialExt.emissionScale,
                                Vec3f(2.5f, 2.5f, 2.5f)) &&
                        VecNear(ssRes.material.sheenColor, Vec3f(0.0f)),
                    "standard_surface nm thin_film / emission / sheen=0 guard mismatch");
    }

    return true;
}

bool CheckNodeGraphAndProceduralParity() {
    using namespace pbrt;

    const std::filesystem::path tmpDir = std::filesystem::path("build") / "p33_test_mtlx_ng";
    TempDirGuard guard(tmpDir);

    {
        const std::filesystem::path chanPath = tmpDir / "chan.png";
        TEST_ASSERT(WriteSolidRgbaPng(chanPath, 4u, 4u, 20u, 128u, 220u, 90u), "write chan.png");

        {
            const std::vector<uint8_t> quad = {
                240u, 20u, 20u, 255u, 20u, 20u, 240u, 255u,
                240u, 20u, 20u, 255u, 20u, 20u, 240u, 255u,
            };
            TEST_ASSERT(SavePNG((tmpDir / "split.png").string(), 2u, 2u, quad.data()),
                        "write split.png");
        }

        const std::string xml =
            "<?xml version=\"1.0\"?>\n"
            "<materialx version=\"1.38\">\n"
            "  <nodegraph name=\"NG_all\">\n"
            "    <texcoord name=\"uv1\" type=\"vector2\">\n"
            "      <input name=\"index\" type=\"integer\" value=\"1\" />\n"
            "    </texcoord>\n"
            "    <place2d name=\"p2d\" type=\"vector2\">\n"
            "      <input name=\"texcoord\" type=\"vector2\" nodename=\"uv1\" />\n"
            "      <input name=\"scale\" type=\"vector2\" value=\"0.5, 1.0\" />\n"
            "      <input name=\"offset\" type=\"vector2\" value=\"0.5, 0.0\" />\n"
            "    </place2d>\n"
            "    <tiledimage name=\"timg\" type=\"color3\">\n"
            "      <input name=\"file\" type=\"filename\" value=\"split.png\" />\n"
            "      <input name=\"texcoord\" type=\"vector2\" nodename=\"p2d\" />\n"
            "      <input name=\"filtertype\" type=\"string\" value=\"closest\" />\n"
            "      <input name=\"realworldimagesize\" type=\"vector2\" value=\"2, 2\" />\n"
            "      <input name=\"realworldtilesize\" type=\"vector2\" value=\"4, 2\" />\n"
            "      <input name=\"colorspace\" type=\"string\" value=\"lin_rec709\" />\n"
            "    </tiledimage>\n"
            "    <image name=\"chan_img\" type=\"color4\">\n"
            "      <input name=\"file\" type=\"filename\" value=\"chan.png\" />\n"
            "      <input name=\"colorspace\" type=\"string\" value=\"lin_rec709\" />\n"
            "    </image>\n"
            "    <mix name=\"nmix\" type=\"vector3\">\n"
            "      <input name=\"fg\" type=\"vector3\" value=\"0.8, 0.5, 0.5\" />\n"
            "      <input name=\"bg\" type=\"vector3\" value=\"0.5, 0.5, 1.0\" />\n"
            "      <input name=\"mix\" type=\"float\" value=\"0.5\" />\n"
            "    </mix>\n"
            "    <normalmap name=\"nmap\" type=\"vector3\">\n"
            "      <input name=\"in\" type=\"vector3\" nodename=\"nmix\" />\n"
            "      <input name=\"scale\" type=\"vector2\" value=\"0.5, 1.0\" />\n"
            "      <input name=\"space\" type=\"string\" value=\"world\" />\n"
            "    </normalmap>\n"
            "    <checkerboard name=\"disp_chk\" type=\"float\">\n"
            "      <input name=\"color1\" type=\"float\" value=\"0.2\" />\n"
            "      <input name=\"color2\" type=\"float\" value=\"0.8\" />\n"
            "      <input name=\"uvtiling\" type=\"vector2\" value=\"2, 2\" />\n"
            "    </checkerboard>\n"
            "    <output name=\"col_out\" type=\"color3\" nodename=\"timg\" />\n"
            "    <output name=\"rough_out\" type=\"float\" nodename=\"chan_img\" output=\"outb\" "
            "/>\n"
            "    <output name=\"norm_out\" type=\"vector3\" nodename=\"nmap\" />\n"
            "    <output name=\"disp_out\" type=\"float\" nodename=\"disp_chk\" />\n"
            "  </nodegraph>\n"
            "  <open_pbr_surface name=\"S\" type=\"surfaceshader\">\n"
            "    <input name=\"base_color\" type=\"color3\" nodegraph=\"NG_all\" "
            "output=\"col_out\" "
            "/>\n"
            "    <input name=\"specular_roughness\" type=\"float\" nodegraph=\"NG_all\" "
            "output=\"rough_out\" />\n"
            "    <input name=\"geometry_normal\" type=\"vector3\" nodegraph=\"NG_all\" "
            "output=\"norm_out\" />\n"
            "  </open_pbr_surface>\n"
            "  <displacement name=\"D\" type=\"displacementshader\">\n"
            "    <input name=\"displacement\" type=\"float\" nodegraph=\"NG_all\" "
            "output=\"disp_out\" />\n"
            "    <input name=\"scale\" type=\"float\" value=\"0.05\" />\n"
            "  </displacement>\n"
            "  <surfacematerial name=\"M\" type=\"material\">\n"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"S\" />\n"
            "    <input name=\"displacementshader\" type=\"displacementshader\" nodename=\"D\" />\n"
            "  </surfacematerial>\n"
            "</materialx>\n";
        const std::filesystem::path mtlxPath = tmpDir / "ng_all.mtlx";
        TEST_ASSERT(WriteText(mtlxPath, xml), "write ng_all.mtlx");

        MaterialXResult mres{};
        TEST_ASSERT(LoadMaterialXFile(mtlxPath.string(), &mres), "load ng_all.mtlx failed");
        TEST_ASSERT(mres.displacement.valid && Near(mres.displacement.scale, 0.05f),
                    "displacement metadata mismatch");
        TEST_ASSERT(
            mres.proceduralBindings.size() == 1u && mres.proceduralBindings[0].normalIsWorldSpace &&
                mres.proceduralBindings[0]
                        .channelNode[static_cast<size_t>(ProceduralChannel::kDisplacement)] >= 0,
            "world normalmap / procedural displacement binding missing");

        SceneData sc{};
        uint32_t rootId = 0u;
        CompiledProceduralGraphs comp{};
        TEST_ASSERT(CompileSingleResult(mres, true, &sc, &rootId, &comp),
                    "compile ng_all procedural graphs failed");
        const int32_t gIdx = comp.matToGraph[rootId];
        TEST_ASSERT(gIdx >= 0 && (comp.graphs[static_cast<size_t>(gIdx)].flags &
                                  kProcGraphFlagNormalWorldSpace) != 0u,
                    "kProcGraphFlagNormalWorldSpace not set on compiled graph");

        Vec4f rough{};
        TEST_ASSERT(EvalProcChannel(comp, sc, rootId, ProceduralChannel::kRoughness,
                                    Vec2f(0.5f, 0.5f), &rough),
                    "eval channel extraction outb failed");
        TEST_ASSERT(Near(rough.x, 220.0f / 255.0f, 0.02f),
                    "image single-channel outb extraction dropped/mismatched");

        const Vec2f uv1Left(0.05f, 0.2f);
        const Vec2f uv1Right(0.60f, 0.2f);
        Vec4f albL{};
        Vec4f albR{};
        TEST_ASSERT(EvalProcChannel(comp, sc, rootId, ProceduralChannel::kAlbedo, Vec2f(0.9f, 0.2f),
                                    &albL, &uv1Left) &&
                        EvalProcChannel(comp, sc, rootId, ProceduralChannel::kAlbedo,
                                        Vec2f(0.1f, 0.2f), &albR, &uv1Right),
                    "eval kUv1 + place2d + tiledimage failed");
        TEST_ASSERT(albL.x > 0.7f && albL.z < 0.2f && albR.z > 0.7f && albR.x < 0.2f,
                    "kUv1/place2d/tiledimage realworld scaling failed");

        Vec4f nrmOut{};
        TEST_ASSERT(EvalProcChannel(comp, sc, rootId, ProceduralChannel::kNormal, Vec2f(0.5f, 0.5f),
                                    &nrmOut),
                    "eval normalmap over mix failed");
        const Vec3f expectedN = Normalize(Vec3f(0.15f, 0.0f, 0.5f));
        TEST_ASSERT(VecNear(Vec3f(nrmOut.x, nrmOut.y, nrmOut.z), expectedN, 0.02f),
                    "normalmap non-image mix [0,1]->[-1,1] + vec2 scale mismatch");

        Vec4f dispA{};
        Vec4f dispB{};
        TEST_ASSERT(EvalProcChannel(comp, sc, rootId, ProceduralChannel::kDisplacement,
                                    Vec2f(0.1f, 0.1f), &dispA) &&
                        EvalProcChannel(comp, sc, rootId, ProceduralChannel::kDisplacement,
                                        Vec2f(0.6f, 0.1f), &dispB),
                    "eval procedural displacement failed");
        TEST_ASSERT(std::fabs(dispA.x - dispB.x) > 0.4f,
                    "procedural displacement checkerboard failed to alternate");
    }

    {
        const std::string xmlOps =
            "<?xml version=\"1.0\"?>\n"
            "<materialx version=\"1.38\">\n"
            "  <nodegraph name=\"NG_ops\">\n"
            "    <contrast name=\"c_op\" type=\"float\">\n"
            "      <input name=\"in\" type=\"float\" value=\"0.75\" />\n"
            "      <input name=\"amount\" type=\"float\" value=\"2.0\" />\n"
            "      <input name=\"pivot\" type=\"float\" value=\"0.5\" />\n"
            "    </contrast>\n"
            "    <range name=\"r_op\" type=\"float\">\n"
            "      <input name=\"in\" type=\"float\" value=\"0.5\" />\n"
            "      <input name=\"inlow\" type=\"float\" value=\"0.0\" />\n"
            "      <input name=\"inhigh\" type=\"float\" value=\"1.0\" />\n"
            "      <input name=\"outlow\" type=\"float\" value=\"0.2\" />\n"
            "      <input name=\"outhigh\" type=\"float\" value=\"0.8\" />\n"
            "    </range>\n"
            "    <saturate name=\"sat_op\" type=\"color3\">\n"
            "      <input name=\"in\" type=\"color3\" value=\"1.0, 0.0, 0.0\" />\n"
            "      <input name=\"amount\" type=\"float\" value=\"0.0\" />\n"
            "    </saturate>\n"
            "    <rgbtohsv name=\"to_hsv\" type=\"color3\">\n"
            "      <input name=\"in\" type=\"color3\" value=\"0.8, 0.4, 0.2\" />\n"
            "    </rgbtohsv>\n"
            "    <hsvtorgb name=\"back_rgb\" type=\"color3\">\n"
            "      <input name=\"in\" type=\"color3\" nodename=\"to_hsv\" />\n"
            "    </hsvtorgb>\n"
            "    <combine4 name=\"c4\" type=\"color4\">\n"
            "      <input name=\"in1\" type=\"float\" value=\"0.8\" />\n"
            "      <input name=\"in2\" type=\"float\" value=\"0.4\" />\n"
            "      <input name=\"in3\" type=\"float\" value=\"0.2\" />\n"
            "      <input name=\"in4\" type=\"float\" value=\"0.5\" />\n"
            "    </combine4>\n"
            "    <premult name=\"pm\" type=\"color4\">\n"
            "      <input name=\"in\" type=\"color4\" nodename=\"c4\" />\n"
            "    </premult>\n"
            "    <unpremult name=\"upm\" type=\"color4\">\n"
            "      <input name=\"in\" type=\"color4\" nodename=\"pm\" />\n"
            "    </unpremult>\n"
            "    <separate2 name=\"s2\" type=\"multioutput\">\n"
            "      <input name=\"in\" type=\"vector2\" value=\"0.25, 0.75\" />\n"
            "    </separate2>\n"
            "    <combine2 name=\"c2\" type=\"vector2\">\n"
            "      <input name=\"in1\" type=\"float\" nodename=\"s2\" output=\"outx\" />\n"
            "      <input name=\"in2\" type=\"float\" nodename=\"s2\" output=\"outy\" />\n"
            "    </combine2>\n"
            "    <ifequal name=\"ifeq\" type=\"float\">\n"
            "      <input name=\"value1\" type=\"float\" value=\"3.0\" />\n"
            "      <input name=\"value2\" type=\"float\" value=\"3.0\" />\n"
            "      <input name=\"in1\" type=\"float\" value=\"0.9\" />\n"
            "      <input name=\"in2\" type=\"float\" value=\"0.1\" />\n"
            "    </ifequal>\n"
            "    <ifgreater name=\"ifgt\" type=\"float\">\n"
            "      <input name=\"value1\" type=\"float\" value=\"1.0\" />\n"
            "      <input name=\"value2\" type=\"float\" value=\"5.0\" />\n"
            "      <input name=\"in1\" type=\"float\" value=\"0.9\" />\n"
            "      <input name=\"in2\" type=\"float\" value=\"0.2\" />\n"
            "    </ifgreater>\n"
            "    <switch name=\"sw\" type=\"float\">\n"
            "      <input name=\"in1\" type=\"float\" value=\"0.11\" />\n"
            "      <input name=\"in2\" type=\"float\" value=\"0.77\" />\n"
            "      <input name=\"which\" type=\"float\" value=\"1.0\" />\n"
            "    </switch>\n"
            "    <round name=\"rnd\" type=\"float\">\n"
            "      <input name=\"in\" type=\"float\" value=\"1.6\" />\n"
            "    </round>\n"
            "    <sin name=\"sn\" type=\"float\">\n"
            "      <input name=\"in\" type=\"float\" value=\"0.0\" />\n"
            "    </sin>\n"
            "    <cos name=\"cs\" type=\"float\">\n"
            "      <input name=\"in\" type=\"float\" value=\"0.0\" />\n"
            "    </cos>\n"
            "    <atan2 name=\"at2\" type=\"float\">\n"
            "      <input name=\"in1\" type=\"float\" value=\"1.0\" />\n"
            "      <input name=\"in2\" type=\"float\" value=\"1.0\" />\n"
            "    </atan2>\n"
            "    <ambientocclusion name=\"ao\" type=\"float\" />\n"
            "    <geompropvalue name=\"gp_uv1\" type=\"vector2\" geomprop=\"UV1\" />\n"
            "    <tangent name=\"tang\" type=\"vector3\" />\n"
            "    <bitangent name=\"btang\" type=\"vector3\" />\n"
            "    <noise2d name=\"n2\" type=\"float\">\n"
            "      <input name=\"texcoord\" type=\"vector2\" nodename=\"gp_uv1\" />\n"
            "    </noise2d>\n"
            "    <fractal2d name=\"f2\" type=\"float\">\n"
            "      <input name=\"texcoord\" type=\"vector2\" nodename=\"c2\" />\n"
            "    </fractal2d>\n"
            "    <worleynoise2d name=\"w2\" type=\"float\" />\n"
            "    <cellnoise2d name=\"cn2\" type=\"float\" />\n"
            "    <add name=\"mix_sum\" type=\"float\">\n"
            "      <input name=\"in1\" type=\"float\" nodename=\"n2\" />\n"
            "      <input name=\"in2\" type=\"float\" nodename=\"f2\" />\n"
            "    </add>\n"
            "    <add name=\"mix_sum2\" type=\"float\">\n"
            "      <input name=\"in1\" type=\"float\" nodename=\"w2\" />\n"
            "      <input name=\"in2\" type=\"float\" nodename=\"cn2\" />\n"
            "    </add>\n"
            "    <dotproduct name=\"ortho_chk\" type=\"float\">\n"
            "      <input name=\"in1\" type=\"vector3\" nodename=\"tang\" />\n"
            "      <input name=\"in2\" type=\"vector3\" nodename=\"btang\" />\n"
            "    </dotproduct>\n"
            "    <combine3 name=\"vec_res\" type=\"color3\">\n"
            "      <input name=\"in1\" type=\"float\" nodename=\"c_op\" />\n"
            "      <input name=\"in2\" type=\"float\" nodename=\"r_op\" />\n"
            "      <input name=\"in3\" type=\"float\" nodename=\"ifeq\" />\n"
            "    </combine3>\n"
            "    <combine3 name=\"vec_cond\" type=\"color3\">\n"
            "      <input name=\"in1\" type=\"float\" nodename=\"ifgt\" />\n"
            "      <input name=\"in2\" type=\"float\" nodename=\"sw\" />\n"
            "      <input name=\"in3\" type=\"float\" nodename=\"rnd\" />\n"
            "    </combine3>\n"
            "    <multiply name=\"trig_and_noise\" type=\"float\">\n"
            "      <input name=\"in1\" type=\"float\" nodename=\"cs\" />\n"
            "      <input name=\"in2\" type=\"float\" nodename=\"at2\" />\n"
            "    </multiply>\n"
            "    <add name=\"trig_noise_plus\" type=\"float\">\n"
            "      <input name=\"in1\" type=\"float\" nodename=\"trig_and_noise\" />\n"
            "      <input name=\"in2\" type=\"float\" nodename=\"sn\" />\n"
            "    </add>\n"
            "    <output name=\"out_albedo\" type=\"color3\" nodename=\"vec_res\" />\n"
            "    <output name=\"out_hsv\" type=\"color3\" nodename=\"back_rgb\" />\n"
            "    <output name=\"out_cond\" type=\"color3\" nodename=\"vec_cond\" />\n"
            "    <output name=\"out_sat\" type=\"color3\" nodename=\"sat_op\" />\n"
            "    <output name=\"out_upm\" type=\"color4\" nodename=\"upm\" />\n"
            "    <output name=\"out_trig\" type=\"float\" nodename=\"trig_noise_plus\" />\n"
            "    <output name=\"out_ao\" type=\"float\" nodename=\"ao\" />\n"
            "    <output name=\"out_noises1\" type=\"float\" nodename=\"mix_sum\" />\n"
            "    <output name=\"out_noises2\" type=\"float\" nodename=\"mix_sum2\" />\n"
            "    <output name=\"out_ortho\" type=\"float\" nodename=\"ortho_chk\" />\n"
            "  </nodegraph>\n"
            "  <open_pbr_surface name=\"S1\" type=\"surfaceshader\">\n"
            "    <input name=\"base_color\" type=\"color3\" nodegraph=\"NG_ops\" "
            "output=\"out_albedo\" />\n"
            "    <input name=\"specular_roughness\" type=\"float\" nodegraph=\"NG_ops\" "
            "output=\"out_trig\" />\n"
            "    <input name=\"coat_weight\" type=\"float\" nodegraph=\"NG_ops\" output=\"out_ao\" "
            "/>\n"
            "    <input name=\"coat_roughness\" type=\"float\" nodegraph=\"NG_ops\" "
            "output=\"out_noises1\" />\n"
            "    <input name=\"base_metalness\" type=\"float\" nodegraph=\"NG_ops\" "
            "output=\"out_noises2\" />\n"
            "    <input name=\"emission_luminance\" type=\"float\" value=\"1.0\" />\n"
            "    <input name=\"emission_color\" type=\"color3\" nodegraph=\"NG_ops\" "
            "output=\"out_hsv\" />\n"
            "    <input name=\"fuzz_weight\" type=\"float\" value=\"1.0\" />\n"
            "    <input name=\"fuzz_color\" type=\"color3\" nodegraph=\"NG_ops\" "
            "output=\"out_sat\" />\n"
            "  </open_pbr_surface>\n"
            "  <open_pbr_surface name=\"S2\" type=\"surfaceshader\">\n"
            "    <input name=\"base_color\" type=\"color3\" nodegraph=\"NG_ops\" "
            "output=\"out_cond\" />\n"
            "    <input name=\"emission_luminance\" type=\"float\" value=\"1.0\" />\n"
            "    <input name=\"emission_color\" type=\"color3\" nodegraph=\"NG_ops\" "
            "output=\"out_upm\" />\n"
            "    <input name=\"thin_film_weight\" type=\"float\" value=\"1.0\" />\n"
            "    <input name=\"thin_film_thickness\" type=\"float\" nodegraph=\"NG_ops\" "
            "output=\"out_ortho\" />\n"
            "  </open_pbr_surface>\n"
            "  <surfacematerial name=\"M1\" type=\"material\">\n"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"S1\" />\n"
            "  </surfacematerial>\n"
            "  <surfacematerial name=\"M2\" type=\"material\">\n"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"S2\" />\n"
            "  </surfacematerial>\n"
            "</materialx>\n";
        MaterialXResult resOps{};
        TEST_ASSERT(LoadMaterialXString(xmlOps, &resOps, "", "M1"), "NG_ops M1 compile failed");

        SceneData sc{};
        uint32_t rootId = 0u;
        CompiledProceduralGraphs comp{};
        TEST_ASSERT(CompileSingleResult(resOps, false, &sc, &rootId, &comp),
                    "CompileSingleResult NG_ops failed");
        TEST_ASSERT(comp.hasAo, "ambientocclusion node should mark comp.hasAo");

        Vec4f vAlb{};
        Vec4f vRough{};
        Vec4f vEmit{};
        Vec4f vCoat{};
        Vec4f vSheen{};
        Vec4f vMetal{};
        Vec4f vCoatRough{};
        TEST_ASSERT(
            EvalProcChannel(comp, sc, rootId, ProceduralChannel::kAlbedo, Vec2f(0.3f, 0.3f), &vAlb),
            "eval M1 kAlbedo failed");
        TEST_ASSERT(EvalProcChannel(comp, sc, rootId, ProceduralChannel::kRoughness,
                                    Vec2f(0.3f, 0.3f), &vRough),
                    "eval M1 kRoughness failed");
        TEST_ASSERT(EvalProcChannel(comp, sc, rootId, ProceduralChannel::kEmission,
                                    Vec2f(0.3f, 0.3f), &vEmit),
                    "eval M1 kEmission failed");
        TEST_ASSERT(EvalProcChannel(comp, sc, rootId, ProceduralChannel::kClearcoat,
                                    Vec2f(0.3f, 0.3f), &vCoat),
                    "eval M1 kClearcoat (AO) failed");
        TEST_ASSERT(EvalProcChannel(comp, sc, rootId, ProceduralChannel::kSheen, Vec2f(0.3f, 0.3f),
                                    &vSheen),
                    "eval M1 kSheen (saturate) failed");
        TEST_ASSERT(EvalProcChannel(comp, sc, rootId, ProceduralChannel::kMetallic,
                                    Vec2f(0.3f, 0.3f), &vMetal),
                    "eval M1 kMetallic (worley/cellnoise2d) failed");
        TEST_ASSERT(EvalProcChannel(comp, sc, rootId, ProceduralChannel::kClearcoatRough,
                                    Vec2f(0.3f, 0.3f), &vCoatRough),
                    "eval M1 kClearcoatRough (noise2d/fractal2d) failed");
        TEST_ASSERT(Near(vAlb.x, 1.0f, 1e-3f) && Near(vAlb.y, 0.5f, 1e-3f) &&
                        Near(vAlb.z, 0.9f, 1e-3f),
                    "contrast/range/ifequal evaluation mismatch");
        TEST_ASSERT(Near(vRough.x, 0.785398f, 1e-2f), "cos/sin/atan2 evaluation mismatch");
        TEST_ASSERT(VecNear(Vec3f(vEmit.x, vEmit.y, vEmit.z), Vec3f(0.8f, 0.4f, 0.2f), 2e-2f),
                    "rgbtohsv/hsvtorgb round-trip mismatch");
        TEST_ASSERT(
            VecNear(Vec3f(vSheen.x, vSheen.y, vSheen.z), Vec3f(0.2126f, 0.2126f, 0.2126f), 1e-3f),
            "saturate(amt=0) luminance mismatch");
        TEST_ASSERT(std::isfinite(vCoat.x) && std::isfinite(vMetal.x) &&
                        std::isfinite(vCoatRough.x),
                    "ao/noise2d/fractal2d/worleynoise2d/cellnoise2d produced non-finite");

        MaterialXResult resOps2{};
        TEST_ASSERT(LoadMaterialXString(xmlOps, &resOps2, "", "M2"), "NG_ops M2 compile failed");
        SceneData sc2{};
        uint32_t rootId2 = 0u;
        CompiledProceduralGraphs comp2{};
        TEST_ASSERT(CompileSingleResult(resOps2, false, &sc2, &rootId2, &comp2),
                    "CompileSingleResult NG_ops M2 failed");
        Vec4f vCond{};
        Vec4f vUpm{};
        Vec4f vOrtho{};
        TEST_ASSERT(EvalProcChannel(comp2, sc2, rootId2, ProceduralChannel::kAlbedo,
                                    Vec2f(0.3f, 0.3f), &vCond),
                    "eval M2 kAlbedo failed");
        TEST_ASSERT(EvalProcChannel(comp2, sc2, rootId2, ProceduralChannel::kEmission,
                                    Vec2f(0.3f, 0.3f), &vUpm),
                    "eval M2 kEmission (unpremult) failed");
        TEST_ASSERT(EvalProcChannel(comp2, sc2, rootId2, ProceduralChannel::kIridescenceThick,
                                    Vec2f(0.3f, 0.3f), &vOrtho),
                    "eval M2 kIridescenceThick (tangent/bitangent) failed");
        TEST_ASSERT(Near(vCond.x, 0.2f, 1e-3f) && Near(vCond.y, 0.77f, 1e-3f) &&
                        Near(vCond.z, 2.0f, 1e-3f),
                    "ifgreater/switch/round evaluation mismatch");
        TEST_ASSERT(VecNear(Vec3f(vUpm.x, vUpm.y, vUpm.z), Vec3f(0.8f, 0.4f, 0.2f), 1e-3f),
                    "combine4/premult/unpremult round-trip mismatch");
        TEST_ASSERT(Near(vOrtho.x, 0.0f, 1e-3f), "tangent and bitangent should be orthogonal");
    }

    {
        const std::string xmlDisp =
            "<materialx version=\"1.38\">"
            "  <nodegraph name=\"NG_d\">"
            "    <image name=\"h\" type=\"float\">"
            "      <input name=\"file\" type=\"filename\" value=\"heights/rock.exr\" />"
            "    </image>"
            "    <output name=\"out\" type=\"float\" nodename=\"h\" />"
            "  </nodegraph>"
            "  <displacement name=\"disp\" type=\"displacementshader\">"
            "    <input name=\"displacement\" type=\"float\" nodegraph=\"NG_d\" output=\"out\" />"
            "    <input name=\"scale\" type=\"float\" value=\"0.125\" />"
            "  </displacement>"
            "  <open_pbr_surface name=\"s\" type=\"surfaceshader\" />"
            "  <surfacematerial name=\"m\" type=\"material\">"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"s\" />"
            "    <input name=\"displacementshader\" type=\"displacementshader\" nodename=\"disp\" "
            "/>"
            "  </surfacematerial>"
            "</materialx>";
        MaterialXResult dRes{};
        TEST_ASSERT(LoadMaterialXString(xmlDisp, &dRes) && dRes.displacement.valid &&
                        Near(dRes.displacement.scale, 0.125f) &&
                        dRes.displacement.mapPath == "heights/rock.exr",
                    "file displacement metadata mismatch");
    }

    return true;
}

} // namespace

bool TestP33MtlxParityHost() {
    if (!CheckXmlIncludesFilePrefixAndLibrary()) return false;
    if (!CheckBsdfEdfAndSurfaceParity()) return false;
    if (!CheckOpenPbrAndStandardSurfaceParity()) return false;
    if (!CheckNodeGraphAndProceduralParity()) return false;
    std::printf("[PASS] TestP33MtlxParityHost\n");
    return true;
}

} // namespace pbrt_tests
