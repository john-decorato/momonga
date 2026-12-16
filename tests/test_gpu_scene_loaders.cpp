#include "test_gpu_helpers.hpp"
#include "test_harness.hpp"

#include "core/math.cuh"
#include "display/image_io.hpp"
#include "gpu/wavefront_integrator.hpp"
#include "scene/loaders/gltf_loader.hpp"
#include "scene/loaders/mtlx_loader.hpp"
#include "scene/loaders/usd_loader.hpp"
#include "scene/procedural_shader.cuh"
#include "scene/scene_loader.hpp"

#include <lightusd-next.hh>
#include <writer/usdc-writer.hh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace pbrt_tests {

using namespace pbrt;

bool TestP32LoaderProceduralRenderGpuOracle() {
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "P3.2 loader procedural GPU oracle requires PBRT_HAS_OPTIX");
    return false;
#else
    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
    const std::string udim1001 = (tmpDir / "p32_gpu_l4_udim.1001.png").string();
    const std::string udim1002 = (tmpDir / "p32_gpu_l4_udim.1002.png").string();
    const std::string normPng = (tmpDir / "p32_gpu_l4_norm.png").string();
    TempFileGuard gU1(udim1001);
    TempFileGuard gU2(udim1002);
    TempFileGuard gNorm(normPng);

    TEST_ASSERT(WriteSolidRgbaPng(udim1001, 4u, 4u, 235u, 65u, 15u, 255u) &&
                    WriteSolidRgbaPng(udim1002, 4u, 4u, 15u, 70u, 235u, 255u) &&
                    WriteSolidRgbaPng(normPng, 4u, 4u, 215u, 145u, 210u, 255u),
                "SavePNG failed for P32 GPU loader test textures");

    CameraParams cam{};
    cam.position = Point3f(0.0f, 0.0f, 2.2f);
    cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 55.0f;

    constexpr uint32_t kW = 48u;
    constexpr uint32_t kH = 24u;
    constexpr uint32_t kSpp = 4u;

    const std::string pbrtPath = (tmpDir / "p32_gpu_l4_pbrt.pbrt").string();
    TempFileGuard gPbrt(pbrtPath);
    {
        std::ofstream pf(pbrtPath);
        pf << "WorldBegin\n"
           << "Texture \"udim_tex\" \"spectrum\" \"imagemap\" \"string filename\" [ "
              "\"p32_gpu_l4_udim.<UDIM>.png\" ] \"string wrap\" [ \"mirror\" ] "
              "\"string filter\" [ \"point\" ]\n"
           << "Texture \"fbm_tex\" \"spectrum\" \"fbm\" \"integer octaves\" [ 3 ] "
              "\"float roughness\" [ 0.5 ]\n"
           << "Texture \"mix_alb\" \"spectrum\" \"mix\" \"texture tex1\" \"udim_tex\" "
              "\"texture tex2\" \"fbm_tex\" \"float amount\" [ 0.15 ]\n"
           << "Texture \"dots_r\" \"float\" \"dots\" \"float inside\" [ 0.1 ] "
              "\"float outside\" [ 0.85 ] \"float uscale\" [ 4.0 ] \"float vscale\" [ 2.0 ]\n"
           << "Texture \"norm_t\" \"spectrum\" \"imagemap\" \"string filename\" [ "
              "\"p32_gpu_l4_norm.png\" ]\n"
           << "Texture \"alpha_c\" \"float\" \"checkerboard\" \"integer dimension\" [ 2 ] "
              "\"float tex1\" [ 0.0 ] \"float tex2\" [ 1.0 ] \"float uscale\" [ 2.0 ] "
              "\"float vscale\" [ 1.0 ]\n"
           << "Material \"disney\" \"texture color\" \"mix_alb\" \"texture roughness\" \"dots_r\" "
              "\"float metallic\" [ 0.1 ] \"texture normalmap\" \"norm_t\" "
              "\"texture alpha\" \"alpha_c\"\n"
           << "Shape \"trianglemesh\" \"point P\" [ -1.5 -0.75 0  1.5 -0.75 0  1.5 0.75 0  -1.5 "
              "0.75 0 ] \"float st\" [ 0 0  2 0  2 1  0 1 ] \"integer indices\" [ 0 1 2  0 2 3 ]\n"
           << "Material \"matte\" \"rgb Kd\" [ 0.1 0.85 0.15 ]\n"
           << "Shape \"trianglemesh\" \"point P\" [ -3 -2 -1  3 -2 -1  3 2 -1  -3 2 -1 ] "
              "\"float st\" [ 0 0  1 0  1 1  0 1 ] \"integer indices\" [ 0 1 2  0 2 3 ]\n"
           << "AttributeBegin\n"
           << "AreaLightSource \"diffuse\" \"rgb L\" [ 18 18 18 ]\n"
           << "Material \"matte\" \"rgb Kd\" [ 0 0 0 ]\n"
           << "Shape \"trianglemesh\" \"point P\" [ -1 -1 2.6  1 -1 2.6  1 1 2.6  -1 1 2.6 ] "
              "\"integer indices\" [ 0 1 2  0 2 3 ]\n"
           << "AttributeEnd\n"
           << "WorldEnd\n";
    }

    {
        SceneData pbrtSc;
        TEST_ASSERT(LoadSceneFromFile(pbrtPath, &pbrtSc),
                    "Failed to load P32 GPU PBRT procedural scene");
        GpuAovRenderResult cw, ox;
        RenderSceneAovs(pbrtSc, cam, RayTraceBackend::kCWBVH8, kW, kH, kSpp, &cw);
        RenderSceneAovs(pbrtSc, cam, RayTraceBackend::kOptiX, kW, kH, kSpp, &ox);

        const float rmse = ComputeImageRmse(cw.color, ox.color);
        const float ssim = ComputeImageSsim(cw.color, ox.color);
        const float albRmse = ComputeImageRmse(cw.albedo, ox.albedo);
        TEST_ASSERT(AllFiniteBuffer(cw.color) && AllFiniteBuffer(cw.albedo) &&
                        AllFiniteBuffer(cw.normal) && rmse < 0.005f && ssim > 0.998f &&
                        albRmse < 0.005f,
                    "PBRT procedural/UDIM/cutout CWBVH8 vs OptiX parity failed");

        const Vec3f leftAlb = PixelRgb(cw.albedo, kW, 14u, 12u);
        const Vec3f holeAlb = PixelRgb(cw.albedo, kW, 20u, 12u);
        const Vec3f rightAlb = PixelRgb(cw.albedo, kW, 27u, 12u);
        const Vec3f solidNorm = PixelRgb(cw.normal, kW, 14u, 12u);
        TEST_ASSERT(holeAlb.y > 0.55f && holeAlb.x < 0.25f,
                    "PBRT alpha cutout hole did not reveal green backdrop");
        TEST_ASSERT(leftAlb.x > rightAlb.x + 0.25f && rightAlb.z > leftAlb.z + 0.25f,
                    "PBRT UDIM 1001 vs 1002 albedo contrast missing");
        TEST_ASSERT(std::fabs(solidNorm.x) > 0.1f,
                    "PBRT Toksvig normalmap did not perturb primary AOV normal");
    }

    const std::string mtlxPath = (tmpDir / "p32_gpu_l4_mat.mtlx").string();
    TempFileGuard gMtlx(mtlxPath);
    {
        std::ofstream mf(mtlxPath);
        mf << "<?xml version=\"1.0\"?>\n"
           << "<materialx version=\"1.38\">\n"
           << "  <nodegraph name=\"NG\">\n"
           << "    <position name=\"pos\" type=\"vector3\" />\n"
           << "    <texcoord name=\"uv\" type=\"vector2\" />\n"
           << "    <fractal3d name=\"f3d\" type=\"float\">\n"
           << "      <input name=\"position\" type=\"vector3\" nodename=\"pos\" />\n"
           << "      <input name=\"octaves\" type=\"integer\" value=\"3\" />\n"
           << "    </fractal3d>\n"
           << "    <ramplr name=\"ramp\" type=\"color3\">\n"
           << "      <input name=\"texcoord\" type=\"vector2\" nodename=\"uv\" />\n"
           << "      <input name=\"valuel\" type=\"color3\" value=\"0.15, 0.2, 0.9\" />\n"
           << "      <input name=\"valuer\" type=\"color3\" value=\"0.9, 0.2, 0.15\" />\n"
           << "    </ramplr>\n"
           << "    <image name=\"udimImg\" type=\"color3\">\n"
           << "      <input name=\"file\" type=\"filename\" "
              "value=\"p32_gpu_l4_udim.&lt;UDIM&gt;.png\" />\n"
           << "      <input name=\"uaddressmode\" type=\"string\" value=\"mirror\" />\n"
           << "      <input name=\"vaddressmode\" type=\"string\" value=\"clamp\" />\n"
           << "      <input name=\"filtertype\" type=\"string\" value=\"closest\" />\n"
           << "    </image>\n"
           << "    <mix name=\"albMix\" type=\"color3\">\n"
           << "      <input name=\"fg\" type=\"color3\" nodename=\"udimImg\" />\n"
           << "      <input name=\"bg\" type=\"color3\" nodename=\"ramp\" />\n"
           << "      <input name=\"mix\" type=\"float\" value=\"0.75\" />\n"
           << "    </mix>\n"
           << "    <normalmap name=\"nrm\">\n"
           << "      <input name=\"in\" type=\"vector3\" nodename=\"nrmImg\" />\n"
           << "    </normalmap>\n"
           << "    <image name=\"nrmImg\" type=\"vector3\">\n"
           << "      <input name=\"file\" type=\"filename\" value=\"p32_gpu_l4_norm.png\" />\n"
           << "    </image>\n"
           << "    <output name=\"outAlb\" type=\"color3\" nodename=\"albMix\" />\n"
           << "    <output name=\"outRough\" type=\"float\" nodename=\"f3d\" />\n"
           << "    <output name=\"outNrm\" type=\"vector3\" nodename=\"nrm\" />\n"
           << "  </nodegraph>\n"
           << "  <open_pbr_surface name=\"Surf\" type=\"surfaceshader\">\n"
           << "    <input name=\"base_color\" type=\"color3\" nodegraph=\"NG\" output=\"outAlb\" "
              "/>\n"
           << "    <input name=\"specular_roughness\" type=\"float\" nodegraph=\"NG\" "
              "output=\"outRough\" />\n"
           << "    <input name=\"normal\" type=\"vector3\" nodegraph=\"NG\" output=\"outNrm\" />\n"
           << "  </open_pbr_surface>\n"
           << "  <displacement name=\"Disp\" type=\"displacementshader\">\n"
           << "    <input name=\"displacement\" type=\"float\" nodegraph=\"NG\" "
              "output=\"outRough\" />\n"
           << "    <input name=\"scale\" type=\"float\" value=\"0.12\" />\n"
           << "  </displacement>\n"
           << "  <surfacematerial name=\"Mat\" type=\"material\">\n"
           << "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"Surf\" />\n"
           << "    <input name=\"displacementshader\" type=\"displacementshader\" "
              "nodename=\"Disp\" />\n"
           << "  </surfacematerial>\n"
           << "</materialx>\n";
    }

    {
        SceneData mtlxSc;
        MaterialXResult mres;
        TEST_ASSERT(LoadMaterialXFile(mtlxPath, &mres), "LoadMaterialXFile failed for GPU oracle");
        const uint32_t mId = AppendMaterialXResult(&mtlxSc, mres);
        const uint32_t lightId =
            mtlxSc.AddMaterial(MakePrincipledMaterial(Vec3f(0.0f), 0.0f, 0.5f));
        AddUvQuadZ(mtlxSc, -1.5f, -0.75f, 1.5f, 0.75f, 0.0f, 0.0f, 0.0f, 2.0f, 1.0f, mId);
        DisplacementOptions dispOpts;
        dispOpts.scale = mres.displacement.scale;
        dispOpts.midlevel = mres.displacement.midlevel;
        dispOpts.recomputeNormals = true;
        DisplaceMeshProcedural(&mtlxSc.mesh, mtlxSc, dispOpts, mId);
        AddUvQuadZ(mtlxSc, -1.0f, -1.0f, 1.0f, 1.0f, 2.6f, 0.0f, 0.0f, 1.0f, 1.0f, lightId,
                   Vec3f(18.0f));
        RefreshSceneAreaLights(&mtlxSc);

        GpuAovRenderResult cw, ox;
        RenderSceneAovs(mtlxSc, cam, RayTraceBackend::kCWBVH8, kW, kH, kSpp, &cw);
        RenderSceneAovs(mtlxSc, cam, RayTraceBackend::kOptiX, kW, kH, kSpp, &ox);

        const float rmse = ComputeImageRmse(cw.color, ox.color);
        const float ssim = ComputeImageSsim(cw.color, ox.color);
        TEST_ASSERT(AllFiniteBuffer(cw.color) && rmse < 0.005f && ssim > 0.998f,
                    "MaterialX procedural/UDIM/displacement CWBVH8 vs OptiX parity failed");
        const Vec3f leftAlb = PixelRgb(cw.albedo, kW, 14u, 12u);
        const Vec3f rightAlb = PixelRgb(cw.albedo, kW, 34u, 12u);
        TEST_ASSERT(leftAlb.x > rightAlb.x + 0.15f && rightAlb.z > leftAlb.z + 0.15f,
                    "MaterialX GPU UDIM/ramp albedo contrast missing");
    }

    const std::string usdPath = (tmpDir / "p32_gpu_l4_scene.usda").string();
    TempFileGuard gUsd(usdPath);
    {
        std::ofstream uf(usdPath);
        uf << "#usda 1.0\n"
           << "def Material \"UsdMat\" {\n"
           << "    token outputs:surface.connect = </UsdMat/Surf.outputs:surface>\n"
           << "    def Shader \"Surf\" {\n"
           << "        uniform token info:id = \"UsdPreviewSurface\"\n"
           << "        color3f inputs:diffuseColor.connect = </UsdMat/MixAlb.outputs:out>\n"
           << "        float inputs:roughness.connect = </UsdMat/Fbm.outputs:out>\n"
           << "        float inputs:metallic = 0.0\n"
           << "        normal3f inputs:normal.connect = </UsdMat/NormTex.outputs:rgb>\n"
           << "        float inputs:opacity.connect = </UsdMat/CutRamp.outputs:out>\n"
           << "        float inputs:opacityThreshold = 0.5\n"
           << "    }\n"
           << "    def Shader \"PrimUV\" {\n"
           << "        uniform token info:id = \"UsdPrimvarReader_float2\"\n"
           << "    }\n"
           << "    def Shader \"XformUV\" {\n"
           << "        uniform token info:id = \"UsdTransform2d\"\n"
           << "        float2 inputs:in.connect = </UsdMat/PrimUV.outputs:result>\n"
           << "        float2 inputs:scale = (1.0, 1.0)\n"
           << "        float inputs:rotation = 0.0\n"
           << "        float2 inputs:translation = (0.0, 0.0)\n"
           << "    }\n"
           << "    def Shader \"UdimTex\" {\n"
           << "        uniform token info:id = \"UsdUVTexture\"\n"
           << "        asset inputs:file = @p32_gpu_l4_udim.<UDIM>.png@\n"
           << "        token inputs:wrapS = \"mirror\"\n"
           << "        token inputs:wrapT = \"clamp\"\n"
           << "        token inputs:filtertype = \"closest\"\n"
           << "        float2 inputs:st.connect = </UsdMat/XformUV.outputs:result>\n"
           << "    }\n"
           << "    def Shader \"NormTex\" {\n"
           << "        uniform token info:id = \"UsdUVTexture\"\n"
           << "        asset inputs:file = @p32_gpu_l4_norm.png@\n"
           << "        token inputs:sourceColorSpace = \"raw\"\n"
           << "        float4 inputs:scale = (2, 2, 2, 1)\n"
           << "        float4 inputs:bias = (-1, -1, -1, 0)\n"
           << "    }\n"
           << "    def Shader \"Fbm\" {\n"
           << "        uniform token info:id = \"ND_fractal3d_float\"\n"
           << "        int inputs:octaves = 3\n"
           << "    }\n"
           << "    def Shader \"CutRamp\" {\n"
           << "        uniform token info:id = \"ND_ramplr_float\"\n"
           << "        float inputs:valuel = 0.0\n"
           << "        float inputs:valuer = 1.0\n"
           << "    }\n"
           << "    def Shader \"MixAlb\" {\n"
           << "        uniform token info:id = \"ND_mix_color3\"\n"
           << "        color3f inputs:fg.connect = </UsdMat/UdimTex.outputs:rgb>\n"
           << "        color3f inputs:bg = (0.1, 0.1, 0.1)\n"
           << "        float inputs:mix = 0.9\n"
           << "    }\n"
           << "}\n"
           << "def Material \"BackMat\" {\n"
           << "    token outputs:surface.connect = </BackMat/S.outputs:surface>\n"
           << "    def Shader \"S\" {\n"
           << "        uniform token info:id = \"UsdPreviewSurface\"\n"
           << "        color3f inputs:diffuseColor = (0.1, 0.85, 0.15)\n"
           << "        float inputs:roughness = 0.8\n"
           << "    }\n"
           << "}\n"
           << "def Material \"MtlxMat\" {\n"
           << "    asset mtlx:sourceAsset = @p32_gpu_l4_mat.mtlx@\n"
           << "}\n"
           << "def Mesh \"FrontQuad\" {\n"
           << "    rel material:binding = </UsdMat>\n"
           << "    point3f[] points = [(-1.5, -0.75, 0), (0.6, -0.75, 0), (0.6, 0.75, 0), (-1.5, "
              "0.75, 0)]\n"
           << "    int[] faceVertexCounts = [4]\n"
           << "    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           << "    float2[] primvars:st = [(0, 0), (2, 0), (2, 1), (0, 1)]\n"
           << "}\n"
           << "def Mesh \"RightMtlxQuad\" {\n"
           << "    rel material:binding = </MtlxMat>\n"
           << "    point3f[] points = [(0.7, -0.75, 0), (1.6, -0.75, 0), (1.6, 0.75, 0), (0.7, "
              "0.75, 0)]\n"
           << "    int[] faceVertexCounts = [4]\n"
           << "    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           << "    float2[] primvars:st = [(0, 0), (2, 0), (2, 1), (0, 1)]\n"
           << "}\n"
           << "def Mesh \"BackdropQuad\" {\n"
           << "    rel material:binding = </BackMat>\n"
           << "    point3f[] points = [(-3, -2, -1), (3, -2, -1), (3, 2, -1), (-3, 2, -1)]\n"
           << "    int[] faceVertexCounts = [4]\n"
           << "    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           << "}\n"
           << "def RectLight \"KeyLight\" {\n"
           << "    float inputs:intensity = 18.0\n"
           << "    float inputs:width = 2.0\n"
           << "    float inputs:height = 2.0\n"
           << "    double3 xformOp:translate = (0, 0, 2.6)\n"
           << "    uniform token[] xformOpOrder = [\"xformOp:translate\"]\n"
           << "}\n";
    }

    {
        SceneData usdSc;
        TEST_ASSERT(LoadSceneFromFile(usdPath, &usdSc), "Failed to load P32 GPU USDA scene");
        GpuAovRenderResult cw, ox;
        RenderSceneAovs(usdSc, cam, RayTraceBackend::kCWBVH8, kW, kH, kSpp, &cw);
        RenderSceneAovs(usdSc, cam, RayTraceBackend::kOptiX, kW, kH, kSpp, &ox);

        const float rmse = ComputeImageRmse(cw.color, ox.color);
        const float ssim = ComputeImageSsim(cw.color, ox.color);
        TEST_ASSERT(AllFiniteBuffer(cw.color) && AllFiniteBuffer(cw.albedo) &&
                        AllFiniteBuffer(cw.normal) && rmse < 0.005f && ssim > 0.998f,
                    "USD procedural/UDIM/mtlx-ref CWBVH8 vs OptiX parity failed");

        const Vec3f holeAlb = PixelRgb(cw.albedo, kW, 12u, 12u);
        const Vec3f u1001Alb = PixelRgb(cw.albedo, kW, 18u, 12u);
        const Vec3f u1002Alb = PixelRgb(cw.albedo, kW, 26u, 12u);
        const Vec3f mtlxAlb = PixelRgb(cw.albedo, kW, 37u, 12u);
        const Vec3f usdNorm = PixelRgb(cw.normal, kW, 20u, 12u);
        TEST_ASSERT(holeAlb.y > 0.55f && holeAlb.x < 0.25f,
                    "USD ND_ramplr opacity cutout did not reveal green backdrop");
        TEST_ASSERT(u1001Alb.x > u1002Alb.x + 0.2f && u1002Alb.z > u1001Alb.z + 0.2f,
                    "USD UDIM 1001 vs 1002 contrast missing");
        TEST_ASSERT(Luminance(mtlxAlb) > 0.05f && std::fabs(usdNorm.x) > 0.1f,
                    "USD .mtlx quad or Toksvig normal output invalid");
    }

    std::printf("[PASS] TestP32LoaderProceduralRenderGpuOracle\n");
    return true;
#endif
}

bool TestP33SceneLoadersRenderGpuOracle() {
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "P3.3 scene loaders GPU render oracle requires PBRT_HAS_OPTIX");
    return false;
#else
    TEST_ASSERT(OptixBackend::IsAvailable(),
                "OptiX runtime must be available for TestP33SceneLoadersRenderGpuOracle");

    const TempDirGuard tmp(std::filesystem::temp_directory_path() / "momonga_p33_gpu_oracle");
    const TempFileGuard rootGuardMarker((tmp.dir / "marker.tmp").string());
    const std::filesystem::path& workDir = tmp.dir;

    auto writeTga = [](const std::filesystem::path& p, uint16_t w, uint16_t h,
                       const std::vector<uint8_t>& rgba) -> bool {
        uint8_t hdr[18]{};
        hdr[2] = 2u;
        hdr[12] = static_cast<uint8_t>(w & 0xFFu);
        hdr[13] = static_cast<uint8_t>((w >> 8u) & 0xFFu);
        hdr[14] = static_cast<uint8_t>(h & 0xFFu);
        hdr[15] = static_cast<uint8_t>((h >> 8u) & 0xFFu);
        hdr[16] = 32u;
        hdr[17] = 0x28u;
        std::ofstream ofs(p, std::ios::binary);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        for (size_t i = 0u; i + 3u < rgba.size(); i += 4u) {
            const uint8_t bgra[4] = {rgba[i + 2u], rgba[i + 1u], rgba[i], rgba[i + 3u]};
            ofs.write(reinterpret_cast<const char*>(bgra), 4);
        }
        return static_cast<bool>(ofs);
    };

    constexpr uint32_t kW = 48u;
    constexpr uint32_t kH = 24u;
    WavefrontIntegrator integ;
    integ.Initialize(kW, kH);

    auto renderParityPair = [&](const SceneData& sd, const CameraParams& cam, uint32_t spp,
                                int maxDepth, const char* label, GpuAovRenderResult* outCw,
                                GpuAovRenderResult* outOx, float* outRmse, float* outSsim,
                                float* outLum) -> bool {
        RenderSceneAovsWithIntegrator(integ, sd, cam, RayTraceBackend::kCWBVH8, spp, outCw, false,
                                      maxDepth);
        RenderSceneAovsWithIntegrator(integ, sd, cam, RayTraceBackend::kOptiX, spp, outOx, false,
                                      maxDepth);
        TEST_ASSERT(AllFiniteBuffer(outCw->color) && AllFiniteBuffer(outCw->albedo) &&
                        AllFiniteBuffer(outCw->normal) && AllFiniteBuffer(outOx->color),
                    "Non-finite pixel in P3.3 GPU render oracle");
        *outRmse = ComputeImageRmse(outCw->color, outOx->color);
        *outSsim = ComputeImageSsim(outCw->color, outOx->color);
        *outLum = MeanImageLuminance(outCw->color);
        if (*outRmse >= 0.015f || *outSsim <= 0.995f) {
            std::fprintf(stderr, "FAIL [%s] CWBVH8 vs OptiX parity rmse=%.5f ssim=%.5f\n", label,
                         *outRmse, *outSsim);
            return false;
        }
        return true;
    };

    CameraParams camFront{};
    camFront.position = Point3f(0.0f, 0.0f, 3.0f);
    camFront.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    camFront.up = Vec3f(0.0f, 1.0f, 0.0f);
    camFront.vfovDeg = 50.0f;

    float gltfUnlitRmse = 0.0f, gltfVarARmse = 0.0f, gltfDtRmse = 0.0f;
    float gltfVarASsim = 0.0f, gltfVariantSsim = 0.0f, gltfDtRatio = 0.0f;
    {
        const std::filesystem::path quadTexPath = workDir / "gltf_quad.png";
        const std::filesystem::path occTexPath = workDir / "gltf_occ.png";
        const std::filesystem::path binPath = workDir / "gltf_geom.bin";
        const std::filesystem::path gltfPath = workDir / "p33_features.gltf";
        const TempFileGuard gQ(quadTexPath.string()), gO(occTexPath.string()), gB(binPath.string()),
            gG(gltfPath.string());

        TEST_ASSERT(WriteRgbaPng(quadTexPath, 2u, 2u,
                                 {
                                     255u,
                                     0u,
                                     0u,
                                     255u,
                                     0u,
                                     255u,
                                     0u,
                                     255u,
                                     0u,
                                     0u,
                                     255u,
                                     255u,
                                     255u,
                                     255u,
                                     0u,
                                     255u,
                                 }),
                    "write gltf_quad.png");
        TEST_ASSERT(WriteRgbaPng(occTexPath, 2u, 2u,
                                 {
                                     51u,
                                     51u,
                                     51u,
                                     255u,
                                     51u,
                                     51u,
                                     51u,
                                     255u,
                                     51u,
                                     51u,
                                     51u,
                                     255u,
                                     51u,
                                     51u,
                                     51u,
                                     255u,
                                 }),
                    "write gltf_occ.png");

        struct GltfVert {
            float p[3];
            float uv0[2];
            float uv1[2];
            float col[4];
        };
        std::vector<GltfVert> verts;
        std::vector<uint16_t> idx;
        auto pushQuad = [&](float x0, float y0, float x1, float y1, const float uv0[2],
                            const float uv1[2], const float col[4]) {
            const uint16_t base = static_cast<uint16_t>(verts.size());
            const float xs[4] = {x0, x1, x1, x0};
            const float ys[4] = {y0, y0, y1, y1};
            for (int k = 0; k < 4; ++k) {
                GltfVert v{};
                v.p[0] = xs[k];
                v.p[1] = ys[k];
                v.p[2] = 0.0f;
                v.uv0[0] = uv0[0];
                v.uv0[1] = uv0[1];
                v.uv1[0] = uv1[0];
                v.uv1[1] = uv1[1];
                std::memcpy(v.col, col, sizeof(v.col));
                verts.push_back(v);
            }
            const uint16_t qidx[6] = {
                base, static_cast<uint16_t>(base + 1u), static_cast<uint16_t>(base + 2u),
                base, static_cast<uint16_t>(base + 2u), static_cast<uint16_t>(base + 3u)};
            idx.insert(idx.end(), qidx, qidx + 6);
        };
        const float uvZero[2] = {0.1f, 0.1f};
        const float uvOne[2] = {0.1f, 0.8f};
        const float colWhite[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        const float colGreen[4] = {0.15f, 0.95f, 0.2f, 1.0f};

        pushQuad(-2.2f, -1.0f, -0.2f, 1.0f, uvZero, uvZero, colWhite);
        pushQuad(0.2f, -1.0f, 2.2f, 1.0f, uvZero, uvZero, colWhite);
        pushQuad(-2.5f, -1.1f, -0.1f, 1.1f, uvZero, uvZero, colWhite);
        pushQuad(0.05f, -1.0f, 0.75f, 1.0f, uvZero, uvZero, colGreen);
        pushQuad(0.90f, -1.0f, 1.60f, 1.0f, uvZero, uvZero, colWhite);
        pushQuad(1.75f, -1.0f, 2.45f, 1.0f, uvZero, uvOne, colWhite);

        const size_t vertsBytes = verts.size() * sizeof(GltfVert);
        const size_t idxBytes = idx.size() * sizeof(uint16_t);
        std::vector<uint8_t> binBuf(vertsBytes + idxBytes);
        std::memcpy(binBuf.data(), verts.data(), vertsBytes);
        std::memcpy(binBuf.data() + vertsBytes, idx.data(), idxBytes);
        TEST_ASSERT(WriteBinaryFile(binPath, binBuf.data(), binBuf.size()), "write gltf_geom.bin");

        auto makeAcc = [&](int count, const char* type, int compType, size_t byteOff,
                           size_t bv) -> std::string {
            std::ostringstream oss;
            oss << "{ \"bufferView\": " << bv << ", \"byteOffset\": " << byteOff
                << ", \"componentType\": " << compType << ", \"count\": " << count
                << ", \"type\": \"" << type << "\" }";
            return oss.str();
        };
        const int vCount = static_cast<int>(verts.size());
        std::ostringstream json;
        json << "{\n"
             << "  \"asset\": { \"version\": \"2.0\" },\n"
             << "  \"extensionsUsed\": [\n"
             << "    \"KHR_materials_unlit\", \"KHR_materials_diffuse_transmission\",\n"
             << "    \"KHR_materials_variants\", \"KHR_texture_transform\", "
                "\"KHR_lights_punctual\"\n"
             << "  ],\n"
             << "  \"extensions\": {\n"
             << "    \"KHR_materials_variants\": { \"variants\": [ { \"name\": \"VariantA\" }, { "
                "\"name\": \"VariantB\" } ] },\n"
             << "    \"KHR_lights_punctual\": { \"lights\": [\n"
             << "      { \"type\": \"directional\", \"color\": [1, 1, 1], \"intensity\": 5.0 },\n"
             << "      { \"type\": \"directional\", \"color\": [1, 1, 1], \"intensity\": 8.0 }\n"
             << "    ] }\n"
             << "  },\n"
             << "  \"buffers\": [{ \"uri\": \"gltf_geom.bin\", \"byteLength\": " << binBuf.size()
             << " }],\n"
             << "  \"bufferViews\": [\n"
             << "    { \"buffer\": 0, \"byteOffset\": 0, \"byteLength\": " << vertsBytes
             << ", \"byteStride\": " << sizeof(GltfVert) << " },\n"
             << "    { \"buffer\": 0, \"byteOffset\": " << vertsBytes
             << ", \"byteLength\": " << idxBytes << " }\n"
             << "  ],\n"
             << "  \"accessors\": [\n"
             << "    " << makeAcc(vCount, "VEC3", 5126, 0u, 0u) << ",\n"
             << "    " << makeAcc(vCount, "VEC2", 5126, 12u, 0u) << ",\n"
             << "    " << makeAcc(vCount, "VEC2", 5126, 20u, 0u) << ",\n"
             << "    " << makeAcc(vCount, "VEC4", 5126, 28u, 0u) << ",\n"
             << "    { \"bufferView\": 1, \"byteOffset\": 0, \"componentType\": 5123, \"count\": "
             << 6 << ", \"type\": \"SCALAR\" },\n"
             << "    { \"bufferView\": 1, \"byteOffset\": " << (1 * 12)
             << ", \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" },\n"
             << "    { \"bufferView\": 1, \"byteOffset\": " << (2 * 12)
             << ", \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" },\n"
             << "    { \"bufferView\": 1, \"byteOffset\": " << (3 * 12)
             << ", \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" },\n"
             << "    { \"bufferView\": 1, \"byteOffset\": " << (4 * 12)
             << ", \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" },\n"
             << "    { \"bufferView\": 1, \"byteOffset\": " << (5 * 12)
             << ", \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" }\n"
             << "  ],\n"
             << "  \"samplers\": [{ \"magFilter\": 9728, \"minFilter\": 9728, \"wrapS\": 33071, "
                "\"wrapT\": 33071 }],\n"
             << "  \"images\": [ { \"uri\": \"gltf_quad.png\" }, { \"uri\": \"gltf_occ.png\" } "
                "],\n"
             << "  \"textures\": [ { \"sampler\": 0, \"source\": 0 }, { \"sampler\": 0, "
                "\"source\": 1 } ],\n"
             << "  \"materials\": [\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.9, 0.2, 0.1, 1] }, "
                "\"extensions\": { \"KHR_materials_unlit\": {} } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.9, 0.2, 0.1, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.8 } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.35, 0.03, 0.03, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.85 } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.1, 0.95, 0.9, 1] }, "
                "\"extensions\": { \"KHR_materials_unlit\": {} } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [1, 1, 1, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.85 } },\n"
             << "    { \"occlusionTexture\": { \"index\": 1, \"strength\": 1.0 }, "
                "\"pbrMetallicRoughness\": { \"baseColorFactor\": [1, 1, 1, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.85 } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [1, 1, 1, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.85, \"baseColorTexture\": { "
                "\"index\": 0, \"texCoord\": "
                "1, \"extensions\": { \"KHR_texture_transform\": { \"offset\": [0.6, 0.0], "
                "\"scale\": [1.0, 1.0] } } } } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.05, 0.05, 0.05, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.8 }, \"extensions\": { "
                "\"KHR_materials_diffuse_transmission\": { \"diffuseTransmissionFactor\": 0.85, "
                "\"diffuseTransmissionColorFactor\": [0.2, 0.95, 0.3] } } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.05, 0.05, 0.05, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.8 } }\n"
             << "  ],\n"
             << "  \"meshes\": [\n"
             << "    { \"primitives\": [\n"
             << "      { \"attributes\": { \"POSITION\": 0 }, \"indices\": 4, \"material\": 0 },\n"
             << "      { \"attributes\": { \"POSITION\": 0 }, \"indices\": 5, \"material\": 1 }\n"
             << "    ] },\n"
             << "    { \"primitives\": [\n"
             << "      { \"attributes\": { \"POSITION\": 0 }, \"indices\": 6, \"material\": 2, "
                "\"extensions\": { \"KHR_materials_variants\": { \"mappings\": [ { "
                "\"variants\": [0], \"material\": 2 }, { \"variants\": [1], \"material\": 3 } ] "
                "} } },\n"
             << "      { \"attributes\": { \"POSITION\": 0, \"COLOR_0\": 3 }, \"indices\": 7, "
                "\"material\": 4 },\n"
             << "      { \"attributes\": { \"POSITION\": 0, \"TEXCOORD_0\": 1 }, \"indices\": 8, "
                "\"material\": 5 },\n"
             << "      { \"attributes\": { \"POSITION\": 0, \"TEXCOORD_0\": 1, \"TEXCOORD_1\": "
                "2 }, \"indices\": 9, \"material\": 6 }\n"
             << "    ] },\n"
             << "    { \"primitives\": [\n"
             << "      { \"attributes\": { \"POSITION\": 0 }, \"indices\": 4, \"material\": 7 },\n"
             << "      { \"attributes\": { \"POSITION\": 0 }, \"indices\": 5, \"material\": 8 }\n"
             << "    ] }\n"
             << "  ],\n"
             << "  \"nodes\": [\n"
             << "    { \"mesh\": 0 },\n"
             << "    { \"mesh\": 1 },\n"
             << "    { \"extensions\": { \"KHR_lights_punctual\": { \"light\": 0 } } },\n"
             << "    { \"mesh\": 2 },\n"
             << "    { \"rotation\": [0, 1, 0, 0], \"extensions\": { \"KHR_lights_punctual\": { "
                "\"light\": 1 } } }\n"
             << "  ],\n"
             << "  \"scenes\": [\n"
             << "    { \"nodes\": [0] },\n"
             << "    { \"nodes\": [1, 2] },\n"
             << "    { \"nodes\": [3, 4] }\n"
             << "  ],\n"
             << "  \"scene\": 0\n"
             << "}\n";
        TEST_ASSERT(WriteTextFile(gltfPath, json.str()), "write p33_features.gltf");

        {
            SceneData scDark;
            SceneLoaderOptions opts0{};
            opts0.gltfSceneIndex = 0;
            TEST_ASSERT(LoadSceneFromFile(gltfPath.string(), &scDark, opts0),
                        "LoadSceneFromFile glTF scene 0 failed");
            scDark.enableSky = false;
            GpuAovRenderResult cw, ox;
            float ssim = 0.0f, lum = 0.0f;
            if (!renderParityPair(scDark, camFront, 2u, 2, "glTF_unlit", &cw, &ox, &gltfUnlitRmse,
                                  &ssim, &lum)) {
                return false;
            }
            const Vec3f unlitPx = PixelRgb(cw.color, kW, 14u, 12u);
            const Vec3f mattePx = PixelRgb(cw.color, kW, 34u, 12u);
            TEST_ASSERT(std::fabs(unlitPx.x - 0.9f) < 0.01f &&
                            std::fabs(unlitPx.y - 0.2f) < 0.01f &&
                            std::fabs(unlitPx.z - 0.1f) < 0.01f,
                        "glTF KHR_materials_unlit failed exact emissive albedo in dark scene");
            TEST_ASSERT(Luminance(mattePx) < 1e-4f,
                        "glTF dark matte control panel must be dark without lights");
        }

        {
            SceneData scVarA, scVarB;
            SceneLoaderOptions optsA{}, optsB{};
            optsA.gltfSceneIndex = 1;
            optsA.gltfVariant = "VariantA";
            optsB.gltfSceneIndex = 1;
            optsB.gltfVariant = "VariantB";
            TEST_ASSERT(LoadSceneFromFile(gltfPath.string(), &scVarA, optsA) &&
                            LoadSceneFromFile(gltfPath.string(), &scVarB, optsB),
                        "LoadSceneFromFile glTF scene 1 variants failed");
            GpuAovRenderResult cwA, oxA, cwB;
            float lumA = 0.0f;
            if (!renderParityPair(scVarA, camFront, 4u, 2, "glTF_varA", &cwA, &oxA, &gltfVarARmse,
                                  &gltfVarASsim, &lumA)) {
                return false;
            }
            RenderSceneAovsWithIntegrator(integ, scVarB, camFront, RayTraceBackend::kCWBVH8, 4u,
                                          &cwB, false, 2);
            TEST_ASSERT(AllFiniteBuffer(cwB.color), "Non-finite pixel in glTF VariantB render");
            gltfVariantSsim = ComputeImageSsim(cwA.color, cwB.color);
            const Vec3f varACol = PixelRgb(cwA.color, kW, 13u, 12u);
            const Vec3f varBCol = PixelRgb(cwB.color, kW, 13u, 12u);
            TEST_ASSERT(gltfVariantSsim < 0.90f && varACol.x > varACol.y * 2.0f &&
                            varBCol.y > varBCol.x * 2.0f,
                        "glTF KHR_materials_variants A vs B visual shift failed");

            const Vec3f vcolAlb = PixelRgb(cwA.albedo, kW, 27u, 12u);
            const Vec3f occAlb = PixelRgb(cwA.albedo, kW, 34u, 12u);
            const Vec3f uv1Alb = PixelRgb(cwA.albedo, kW, 42u, 12u);
            TEST_ASSERT(vcolAlb.y > 0.75f && vcolAlb.x < 0.25f,
                        "glTF COLOR_0 vertex color did not modulate green panel albedo");
            TEST_ASSERT(occAlb.x > 0.10f && occAlb.x < 0.30f,
                        "glTF occlusionTexture did not darken panel albedo");
            TEST_ASSERT(uv1Alb.x > 0.75f && uv1Alb.y > 0.75f && uv1Alb.z < 0.15f,
                        "glTF TEXCOORD_1 + KHR_texture_transform sampled wrong texel");
        }

        {
            SceneData scDt;
            SceneLoaderOptions opts2{};
            opts2.gltfSceneIndex = 2;
            TEST_ASSERT(LoadSceneFromFile(gltfPath.string(), &scDt, opts2),
                        "LoadSceneFromFile glTF scene 2 failed");
            GpuAovRenderResult cw, ox;
            float ssim = 0.0f, lum = 0.0f;
            if (!renderParityPair(scDt, camFront, 4u, 2, "glTF_diffTrans", &cw, &ox, &gltfDtRmse,
                                  &ssim, &lum)) {
                return false;
            }
            const Vec3f dtCol = PixelRgb(cw.color, kW, 14u, 12u);
            const Vec3f refCol = PixelRgb(cw.color, kW, 34u, 12u);
            const float dtLum = Luminance(dtCol);
            const float refLum = std::max(1e-4f, Luminance(refCol));
            gltfDtRatio = dtLum / refLum;
            TEST_ASSERT(gltfDtRatio > 5.0f && dtCol.y > dtCol.x * 2.0f,
                        "glTF KHR_materials_diffuse_transmission back-lit ratio/tint failed");
        }
    }

    float pbrtRmse = 0.0f, pbrtSsim = 0.0f, pbrtLum = 0.0f;
    {
        const std::filesystem::path pbrtPath = workDir / "p33_scene.pbrt";
        const TempFileGuard gPbrt(pbrtPath.string());
        const std::string pbrtTxt =
            "LookAt 0 0 4.2  0 0 0  0 1 0\n"
            "Camera \"perspective\" \"float fov\" [50] \"float shutteropen\" [0.0] "
            "\"float shutterclose\" [1.0]\n"
            "WorldBegin\n"
            "  MakeNamedMaterial \"matteBlue\" \"string type\" \"diffuse\" \"rgb reflectance\" "
            "[0.15 0.35 0.90]\n"
            "  MakeNamedMaterial \"goldMirror\" \"string type\" \"conductor\" "
            "\"rgb eta\" [0.20 0.50 1.40] \"rgb k\" [3.50 2.50 1.80] \"float roughness\" [0.04]\n"
            "  MakeNamedMaterial \"mixMat\" \"string type\" \"mix\" "
            "\"string namedmaterial1\" \"matteBlue\" \"string namedmaterial2\" \"goldMirror\" "
            "\"float amount\" [0.5]\n"
            "  MakeNamedMaterial \"greenWall\" \"string type\" \"diffuse\" \"rgb reflectance\" "
            "[0.15 0.85 0.25]\n"
            "  MakeNamedMaterial \"warmBack\" \"string type\" \"diffuse\" \"rgb reflectance\" "
            "[0.70 0.50 0.35]\n"
            "  ObjectBegin \"MixCard\"\n"
            "    NamedMaterial \"mixMat\"\n"
            "    Shape \"trianglemesh\" \"point P\" [-0.65 -0.8 0  0.65 -0.8 0  0.65 0.8 0  "
            "-0.65 0.8 0] \"integer indices\" [0 1 2  0 2 3]\n"
            "  ObjectEnd\n"
            "  AttributeBegin\n"
            "    ActiveTransform StartTime\n"
            "    Translate -1.75 -0.1 0\n"
            "    ActiveTransform EndTime\n"
            "    Translate -1.15 0.1 0\n"
            "    ActiveTransform All\n"
            "    ObjectInstance \"MixCard\"\n"
            "  AttributeEnd\n"
            "  AttributeBegin\n"
            "    Translate 0.0 0.0 0.0\n"
            "    CoordinateSystem \"CenterSlot\"\n"
            "    Translate 40.0 -25.0 0.0\n"
            "    CoordSysTransform \"CenterFrameMissingFallback\"\n"
            "    CoordSysTransform \"CenterSlot\"\n"
            "    ObjectInstance \"MixCard\"\n"
            "  AttributeEnd\n"
            "  AttributeBegin\n"
            "    CoordSysTransform \"CenterSlot\"\n"
            "    Translate 1.65 0.0 0.0\n"
            "    NamedMaterial \"greenWall\"\n"
            "    Shape \"trianglemesh\" \"point P\" [-0.65 -0.8 0  0.65 -0.8 0  0.65 0.8 0  "
            "-0.65 0.8 0] \"integer indices\" [0 1 2  0 2 3]\n"
            "  AttributeEnd\n"
            "  AttributeBegin\n"
            "    NamedMaterial \"warmBack\"\n"
            "    Shape \"trianglemesh\" \"point P\" [-5 -3 -1.2  5 -3 -1.2  5 3 -1.2  -5 3 -1.2] "
            "\"integer indices\" [0 1 2  0 2 3]\n"
            "  AttributeEnd\n"
            "  AttributeBegin\n"
            "    AreaLightSource \"diffuse\" \"rgb L\" [20 19 17]\n"
            "    Material \"matte\" \"rgb Kd\" [0 0 0]\n"
            "    Shape \"trianglemesh\" \"point P\" [-2.5 1.0 3.2  2.5 1.0 3.2  2.5 3.0 3.2  "
            "-2.5 3.0 3.2] \"integer indices\" [0 2 1  0 3 2]\n"
            "  AttributeEnd\n"
            "WorldEnd\n";
        TEST_ASSERT(WriteTextFile(pbrtPath, pbrtTxt), "write p33_scene.pbrt");

        SceneData pbrtSc;
        TEST_ASSERT(LoadSceneFromFile(pbrtPath.string(), &pbrtSc),
                    "LoadSceneFromFile p33_scene.pbrt failed");
        TEST_ASSERT(pbrtSc.instances.size() == 2u && !pbrtSc.instanceKeyTransforms.empty(),
                    "PBRT ObjectInstance + ActiveTransform did not emit motion TLAS instances");
        bool hasMixMat = false;
        for (const GpuMaterial& gm : pbrtSc.materials) {
            if (static_cast<MaterialType>(gm.type) == MaterialType::kMix) hasMixMat = true;
        }
        TEST_ASSERT(hasMixMat, "PBRT Material \"mix\" did not compile to MaterialType::kMix");

        GpuAovRenderResult cw, ox;
        if (!renderParityPair(pbrtSc, pbrtSc.ActiveCamera(), 8u, 4, "PBRT_v4", &cw, &ox, &pbrtRmse,
                              &pbrtSsim, &pbrtLum)) {
            return false;
        }
        const Vec3f leftInstPx = PixelRgb(cw.color, kW, 15u, 12u);
        const Vec3f centerMixPx = PixelRgb(cw.color, kW, 24u, 12u);
        const Vec3f rightGreenPx = PixelRgb(cw.color, kW, 34u, 12u);
        TEST_ASSERT(Luminance(leftInstPx) > 0.05f && Luminance(centerMixPx) > 0.05f &&
                        rightGreenPx.y > rightGreenPx.x * 2.0f,
                    "PBRT v4 rendered instances/mix/CoordSysTransform output invalid");
    }

    float usdRmse = 0.0f, usdSsim = 0.0f, usdRecvLum = 0.0f;
    {
        const std::string usdaTxt = R"(#usda 1.0
(
    upAxis = "Z"
)
def Material "RedMat" {
    token outputs:surface.connect = </RedMat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.90, 0.15, 0.10)
        float inputs:roughness = 0.85
    }
}
def Material "BlueMat" {
    token outputs:surface.connect = </BlueMat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.10, 0.25, 0.90)
        float inputs:roughness = 0.85
    }
}
def Material "RecvMat" {
    token outputs:surface.connect = </RecvMat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.85, 0.85, 0.85)
        float inputs:roughness = 0.90
    }
}
def Material "GreenMat" {
    token outputs:surface.connect = </GreenMat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.15, 0.85, 0.25)
        float inputs:roughness = 0.85
    }
}
def Material "EmitMat" {
    token outputs:surface.connect = </EmitMat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.0, 0.0, 0.0)
        color3f inputs:emissiveColor = (24.0, 22.0, 20.0)
    }
}
def Mesh "SplitQuad" {
    point3f[] points = [(-1.8, 0, -0.7), (-1.0, 0, -0.7), (-1.0, 0, 0.7), (-1.8, 0, 0.7), (-0.2, 0, -0.7), (-0.2, 0, 0.7)]
    int[] faceVertexCounts = [4, 4]
    int[] faceVertexIndices = [0, 1, 2, 3, 1, 4, 5, 2]
    def GeomSubset "LeftSub" {
        uniform token elementType = "face"
        int[] indices = [0]
        rel material:binding = </RedMat>
    }
    def GeomSubset "RightSub" {
        uniform token elementType = "face"
        int[] indices = [1]
        rel material:binding = </BlueMat>
    }
}
def Mesh "ReceiverQuad" {
    point3f[] points = [(-0.05, 0.2, -0.7), (0.95, 0.2, -0.7), (0.95, 0.2, 0.7), (-0.05, 0.2, 0.7)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    rel material:binding = </RecvMat>
}
def PointInstancer "InstScatter" {
    rel prototypes = [</InstScatter/Protos/CubeProto>]
    int[] protoIndices = [0, 0]
    point3f[] positions = [(1.45, 0.0, -0.35), (1.45, 0.0, 0.35)]
    def Scope "Protos" {
        def Cube "CubeProto" {
            double size = 0.5
            rel material:binding = </GreenMat>
        }
    }
}
def Mesh "AreaEmitter" {
    bool doubleSided = true
    point3f[] points = [(-2.5, -2.5, 1.2), (-2.5, -1.5, 2.2), (2.5, -1.5, 2.2), (2.5, -2.5, 1.2)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    rel material:binding = </EmitMat>
}
def Camera "OrthoCam" {
    token projection = "orthographic"
    float horizontalAperture = 40.0
    float verticalAperture = 20.0
    float2 clippingRange = (0.1, 100.0)
    double3 xformOp:translate = (0, -5, 0)
    float xformOp:rotateX = 90
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
}
)";
        namespace lusd = lightusd::next;
        lusd::Stage stage;
        std::string warn, err;
        TEST_ASSERT(lusd::LoadUSDFromMemory(reinterpret_cast<const uint8_t*>(usdaTxt.data()),
                                            usdaTxt.size(), &stage, lusd::LoadUSDOptions{}, &warn,
                                            &err),
                    "LoadUSDFromMemory failed before WriteUSDCToFile");
        const std::filesystem::path usdcPath = workDir / "p33_scene.usdc";
        const TempFileGuard gUsdc(usdcPath.string());
        auto usdcRes = lusd::WriteUSDCToFile(usdcPath.string(), stage);
        TEST_ASSERT(usdcRes.success, "WriteUSDCToFile failed for P3.3 GPU test");

        SceneData usdSc;
        TEST_ASSERT(LoadSceneFromFile(usdcPath.string(), &usdSc),
                    "LoadSceneFromFile p33_scene.usdc failed");
        TEST_ASSERT(usdSc.ActiveCamera().type == CameraType::kOrthographic &&
                        usdSc.instances.size() == 2u && !usdSc.areaLights.empty(),
                    "USD .usdc missing ortho camera, PointInstancer instances, or emissiveColor "
                    "areaLight");

        GpuAovRenderResult cw, ox;
        float lum = 0.0f;
        if (!renderParityPair(usdSc, usdSc.ActiveCamera(), 8u, 3, "USD_usdc", &cw, &ox, &usdRmse,
                              &usdSsim, &lum)) {
            return false;
        }
        const Vec3f leftSubCol = PixelRgb(cw.color, kW, 7u, 12u);
        const Vec3f rightSubCol = PixelRgb(cw.color, kW, 17u, 12u);
        const Vec3f recvCol = PixelRgb(cw.color, kW, 29u, 12u);
        const Vec3f instCol = PixelRgb(cw.color, kW, 41u, 16u);
        usdRecvLum = Luminance(recvCol);
        TEST_ASSERT(usdRecvLum > 0.05f,
                    "USD emissiveColor area light failed to illuminate matte receiver");
        TEST_ASSERT(leftSubCol.x > leftSubCol.z + 0.15f && rightSubCol.z > rightSubCol.x + 0.15f,
                    "USD GeomSubset left/right distinct colors missing");
        TEST_ASSERT(instCol.y > instCol.x * 1.5f,
                    "USD PointInstancer prototype cube not visible in ortho render");
    }

    float mtlxRmse = 0.0f, mtlxSsim = 0.0f, mtlxSpecRelDiff = 0.0f, mtlxSpecSsim = 0.0f;
    {
        const std::filesystem::path mtlxPath = workDir / "p33_multi.mtlx";
        const TempFileGuard gMtlx(mtlxPath.string());
        const std::string mtlxXml =
            "<?xml version=\"1.0\"?>\n"
            "<materialx version=\"1.38\">\n"
            "  <open_pbr_surface name=\"OpbrSurf\" type=\"surfaceshader\">\n"
            "    <input name=\"base_color\" type=\"color3\" value=\"0.25, 0.55, 0.85\" />\n"
            "    <input name=\"base_metalness\" type=\"float\" value=\"0.2\" />\n"
            "    <input name=\"specular_roughness\" type=\"float\" value=\"0.16\" />\n"
            "    <input name=\"thin_film_weight\" type=\"float\" value=\"1.0\" />\n"
            "    <input name=\"thin_film_thickness\" type=\"float\" value=\"0.45\" />\n"
            "    <input name=\"thin_film_ior\" type=\"float\" value=\"1.42\" />\n"
            "  </open_pbr_surface>\n"
            "  <surfacematerial name=\"Mat_OpbrThinFilm\" type=\"material\">\n"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"OpbrSurf\" />\n"
            "  </surfacematerial>\n"
            "  <conductor_bsdf name=\"CondBase\" type=\"BSDF\">\n"
            "    <input name=\"ior\" type=\"color3\" value=\"0.25, 0.65, 1.35\" />\n"
            "    <input name=\"extinction\" type=\"color3\" value=\"3.2, 2.4, 1.8\" />\n"
            "    <input name=\"roughness\" type=\"float\" value=\"0.12\" />\n"
            "  </conductor_bsdf>\n"
            "  <dielectric_bsdf name=\"CoatTop\" type=\"BSDF\">\n"
            "    <input name=\"ior\" type=\"float\" value=\"1.52\" />\n"
            "    <input name=\"roughness\" type=\"float\" value=\"0.06\" />\n"
            "  </dielectric_bsdf>\n"
            "  <layer name=\"LayerCoat\" type=\"BSDF\">\n"
            "    <input name=\"top\" type=\"BSDF\" nodename=\"CoatTop\" />\n"
            "    <input name=\"base\" type=\"BSDF\" nodename=\"CondBase\" />\n"
            "  </layer>\n"
            "  <surfacematerial name=\"Mat_LayerCond\" type=\"material\">\n"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"LayerCoat\" />\n"
            "  </surfacematerial>\n"
            "</materialx>\n";
        TEST_ASSERT(WriteTextFile(mtlxPath, mtlxXml), "write p33_multi.mtlx");

        SceneData mtlxSc;
        TEST_ASSERT(LoadSceneFromFile(mtlxPath.string(), &mtlxSc),
                    "LoadSceneFromFile p33_multi.mtlx failed");
        bool hasThinFilm450 = false;
        bool hasLayeredMetal = false;
        for (const GpuMaterial& gm : mtlxSc.materials) {
            if (gm.iridescence > 0.5f && std::fabs(gm.iridescenceThicknessNm - 450.0f) < 1.0f) {
                hasThinFilm450 = true;
            }
            if (static_cast<MaterialType>(gm.type) == MaterialType::kLayered &&
                gm.layerBottomMatId < mtlxSc.materials.size() &&
                static_cast<MaterialType>(mtlxSc.materials[gm.layerBottomMatId].type) ==
                    MaterialType::kMetal) {
                hasLayeredMetal = true;
            }
        }
        TEST_ASSERT(hasThinFilm450 && hasLayeredMetal,
                    "Standalone multi-material .mtlx missing OpenPBR 450nm thin_film or "
                    "layered conductor");

        GpuAovRenderResult cw, ox, spec;
        float rgbLum = 0.0f;
        if (!renderParityPair(mtlxSc, mtlxSc.ActiveCamera(), 8u, 4, "MTLX_multi", &cw, &ox,
                              &mtlxRmse, &mtlxSsim, &rgbLum)) {
            return false;
        }
        RenderSceneAovsWithIntegrator(integ, mtlxSc, mtlxSc.ActiveCamera(),
                                      RayTraceBackend::kCWBVH8, 8u, &spec, true, 4);
        TEST_ASSERT(AllFiniteBuffer(spec.color), "Non-finite pixel in MaterialX spectral render");
        const float specLum = MeanImageLuminance(spec.color);
        mtlxSpecRelDiff = std::fabs(rgbLum - specLum) / std::max(1e-4f, rgbLum);
        mtlxSpecSsim = ComputeImageSsim(cw.color, spec.color);
        const Vec3f leftSpherePx = PixelRgb(cw.color, kW, 18u, 11u);
        const Vec3f rightSpherePx = PixelRgb(cw.color, kW, 30u, 11u);
        TEST_ASSERT(rgbLum > 0.05f && Luminance(leftSpherePx) > 0.05f &&
                        Luminance(rightSpherePx) > 0.05f,
                    "MaterialX multi-material spheres rendered black");
        TEST_ASSERT(mtlxSpecRelDiff < 0.10f && mtlxSpecSsim > 0.95f,
                    "MaterialX RGB vs --spectral parity exceeded tolerance");
    }

    float objRmse = 0.0f, plyRmse = 0.0f, fbxRmse = 0.0f, stlRmse = 0.0f;
    {
        const std::filesystem::path cutTgaPath = workDir / "obj_cut.tga";
        const std::filesystem::path mtlPath = workDir / "p33_obj.mtl";
        const std::filesystem::path objPath = workDir / "p33_obj.obj";
        const TempFileGuard gTga(cutTgaPath.string()), gMtl(mtlPath.string()),
            gObj(objPath.string());
        TEST_ASSERT(writeTga(cutTgaPath, 2u, 2u,
                             {
                                 255u,
                                 255u,
                                 255u,
                                 0u,
                                 255u,
                                 255u,
                                 255u,
                                 255u,
                                 255u,
                                 255u,
                                 255u,
                                 0u,
                                 255u,
                                 255u,
                                 255u,
                                 255u,
                             }),
                    "write obj_cut.tga");
        const std::string mtlTxt = "newmtl CutoutMat\n"
                                   "Kd 0.90 0.15 0.10\n"
                                   "map_d obj_cut.tga\n"
                                   "\n"
                                   "newmtl BlendMat\n"
                                   "Kd 0.10 0.25 0.95\n"
                                   "d 0.5\n"
                                   "\n"
                                   "newmtl VcolBack\n"
                                   "Kd 1.0 1.0 1.0\n";
        const std::string objTxt = "mtllib p33_obj.mtl\n"
                                   "v -2.4 -1.2 -0.5 0.10 0.90 0.20\n"
                                   "v  2.4 -1.2 -0.5 0.10 0.90 0.20\n"
                                   "v  2.4  1.2 -0.5 0.10 0.90 0.20\n"
                                   "v -2.4  1.2 -0.5 0.10 0.90 0.20\n"
                                   "v -2.0 -0.9  0.0 1.0 1.0 1.0\n"
                                   "v -0.2 -0.9  0.0 1.0 1.0 1.0\n"
                                   "v -0.2  0.9  0.0 1.0 1.0 1.0\n"
                                   "v -2.0  0.9  0.0 1.0 1.0 1.0\n"
                                   "v  0.2 -0.9  0.0 1.0 1.0 1.0\n"
                                   "v  2.0 -0.9  0.0 1.0 1.0 1.0\n"
                                   "v  2.0  0.9  0.0 1.0 1.0 1.0\n"
                                   "v  0.2  0.9  0.0 1.0 1.0 1.0\n"
                                   "vt 0.0 0.0\n"
                                   "vt 1.0 0.0\n"
                                   "vt 1.0 1.0\n"
                                   "vt 0.0 1.0\n"
                                   "vn 0.0 0.0 1.0\n"
                                   "usemtl VcolBack\n"
                                   "f 1/1/1 2/2/1 3/3/1\n"
                                   "f 1/1/1 3/3/1 4/4/1\n"
                                   "usemtl CutoutMat\n"
                                   "f 5/1/1 6/2/1 7/3/1\n"
                                   "f 5/1/1 7/3/1 8/4/1\n"
                                   "usemtl BlendMat\n"
                                   "f 9/1/1 10/2/1 11/3/1\n"
                                   "f 9/1/1 11/3/1 12/4/1\n";
        TEST_ASSERT(WriteTextFile(mtlPath, mtlTxt) && WriteTextFile(objPath, objTxt),
                    "write p33_obj.mtl/obj");

        SceneData objSc;
        TEST_ASSERT(LoadSceneFromFile(objPath.string(), &objSc),
                    "LoadSceneFromFile p33_obj.obj failed");
        GpuAovRenderResult cwObj, oxObj;
        float objSsim = 0.0f, objLum = 0.0f;
        if (!renderParityPair(objSc, camFront, 4u, 3, "OBJ", &cwObj, &oxObj, &objRmse, &objSsim,
                              &objLum)) {
            return false;
        }
        const Vec3f holePx = PixelRgb(cwObj.color, kW, 11u, 12u);
        const Vec3f cutSolidPx = PixelRgb(cwObj.color, kW, 19u, 12u);
        const Vec3f blendPx = PixelRgb(cwObj.color, kW, 33u, 12u);
        TEST_ASSERT(objLum > 0.05f && holePx.y > holePx.x + 0.15f &&
                        cutSolidPx.x > cutSolidPx.y + 0.15f && blendPx.y > 0.10f &&
                        blendPx.z > 0.10f,
                    "OBJ cutout/alpha-blend/vertex-color render mismatch");

        const std::filesystem::path plyPath = workDir / "p33_pts.ply";
        const TempFileGuard gPly(plyPath.string());
        const std::string plyTxt = "ply\n"
                                   "format ascii 1.0\n"
                                   "element vertex 2\n"
                                   "property float x\n"
                                   "property float y\n"
                                   "property float z\n"
                                   "property uchar red\n"
                                   "property uchar green\n"
                                   "property uchar blue\n"
                                   "end_header\n"
                                   "-0.9 0.0 0.0 245 35 20\n"
                                   "0.9 0.0 0.0 20 55 245\n";
        TEST_ASSERT(WriteTextFile(plyPath, plyTxt), "write p33_pts.ply");
        SceneData plySc;
        SceneLoaderOptions plyOpts{};
        plyOpts.pointRadius = 0.55f;
        TEST_ASSERT(LoadSceneFromFile(plyPath.string(), &plySc, plyOpts),
                    "LoadSceneFromFile p33_pts.ply failed");
        TEST_ASSERT(plySc.analyticPrims.size() == 2u &&
                        plySc.analyticPrims[0].type ==
                            static_cast<uint32_t>(AnalyticPrimType::kPoint),
                    "PLY point cloud must emit AnalyticPrimType::kPoint");
        GpuAovRenderResult cwPly, oxPly;
        float plySsim = 0.0f, plyLum = 0.0f;
        if (!renderParityPair(plySc, camFront, 4u, 2, "PLY_pts", &cwPly, &oxPly, &plyRmse, &plySsim,
                              &plyLum)) {
            return false;
        }
        const Vec3f leftPtAlb = PixelRgb(cwPly.albedo, kW, 16u, 12u);
        const Vec3f rightPtAlb = PixelRgb(cwPly.albedo, kW, 31u, 12u);
        TEST_ASSERT(plyLum > 0.05f && leftPtAlb.x > leftPtAlb.z + 0.4f &&
                        rightPtAlb.z > rightPtAlb.x + 0.4f,
                    "PLY point cloud left/right colors did not render");

        const std::filesystem::path fbxPath = workDir / "p33_scene.fbx";
        const TempFileGuard gFbx(fbxPath.string());
        const std::string fbxTxt =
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
            "      a: -220,-150,0, 220,-150,0, 220,150,0, -220,150,0\n"
            "    }\n"
            "    PolygonVertexIndex: *4 {\n"
            "      a: 0,1,2,-4\n"
            "    }\n"
            "    LayerElementNormal: 0 {\n"
            "      Version: 101\n"
            "      MappingInformationType: \"ByPolygonVertex\"\n"
            "      ReferenceInformationType: \"Direct\"\n"
            "      Normals: *12 {\n"
            "        a: 0,0,1, 0,0,1, 0,0,1, 0,0,1\n"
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
            "    }\n"
            "  }\n"
            "  Model: 200, \"Model::QuadMesh\", \"Mesh\" {\n"
            "    Version: 232\n"
            "  }\n"
            "  Material: 300, \"Material::GreenPhong\", \"\" {\n"
            "    Version: 102\n"
            "    ShadingModel: \"phong\"\n"
            "    Properties70:  {\n"
            "      P: \"DiffuseColor\", \"ColorRGB\", \"Color\", \"\",0.2,0.8,0.25\n"
            "    }\n"
            "  }\n"
            "  NodeAttribute: 400, \"NodeAttribute::KeyLight\", \"Light\" {\n"
            "    TypeFlags: \"Light\"\n"
            "    Properties70:  {\n"
            "      P: \"LightType\", \"enum\", \"\", \"\",0\n"
            "      P: \"Color\", \"Color\", \"\", \"A\",1.0,0.95,0.9\n"
            "      P: \"Intensity\", \"Number\", \"\", \"A\",2400.0\n"
            "    }\n"
            "  }\n"
            "  Model: 401, \"Model::LightNode\", \"Light\" {\n"
            "    Version: 232\n"
            "    Properties70:  {\n"
            "      P: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",0,120,300\n"
            "    }\n"
            "  }\n"
            "  NodeAttribute: 500, \"NodeAttribute::HeroCam\", \"Camera\" {\n"
            "    TypeFlags: \"Camera\"\n"
            "    Properties70:  {\n"
            "      P: \"FieldOfView\", \"FieldOfView\", \"\", \"A\",45.0\n"
            "    }\n"
            "  }\n"
            "  Model: 501, \"Model::CamNode\", \"Camera\" {\n"
            "    Version: 232\n"
            "    Properties70:  {\n"
            "      P: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",0,0,400\n"
            "      P: \"Lcl Rotation\", \"Lcl Rotation\", \"\", \"A\",0,90,0\n"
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
        TEST_ASSERT(WriteTextFile(fbxPath, fbxTxt), "write p33_scene.fbx");
        SceneData fbxSc;
        TEST_ASSERT(LoadSceneFromFile(fbxPath.string(), &fbxSc),
                    "LoadSceneFromFile p33_scene.fbx failed");
        GpuAovRenderResult cwFbx, oxFbx;
        float fbxSsim = 0.0f, fbxLum = 0.0f;
        if (!renderParityPair(fbxSc, fbxSc.ActiveCamera(), 4u, 2, "FBX", &cwFbx, &oxFbx, &fbxRmse,
                              &fbxSsim, &fbxLum)) {
            return false;
        }
        const Vec3f fbxCenterPx = PixelRgb(cwFbx.color, kW, 24u, 12u);
        TEST_ASSERT(fbxLum > 0.05f && fbxCenterPx.y > fbxCenterPx.x * 1.5f,
                    "FBX ASCII scene did not render green lit quad");

        const std::filesystem::path stlPath = workDir / "p33_bin.stl";
        const TempFileGuard gStl(stlPath.string());
        std::vector<uint8_t> stlBytes(84u, 0u);
        const char* hdrTxt = "solid p33_binary_stl_oracle";
        std::memcpy(stlBytes.data(), hdrTxt, std::strlen(hdrTxt));
        const uint32_t stlTriCount = 2u;
        std::memcpy(stlBytes.data() + 80u, &stlTriCount, 4u);
        auto appendF32 = [&](float v) {
            uint8_t b[4]{};
            std::memcpy(b, &v, 4u);
            stlBytes.insert(stlBytes.end(), b, b + 4u);
        };
        auto appendTri = [&](float x0, float y0, float z0, float x1, float y1, float z1, float x2,
                             float y2, float z2) {
            appendF32(0.0f);
            appendF32(0.0f);
            appendF32(1.0f);
            appendF32(x0);
            appendF32(y0);
            appendF32(z0);
            appendF32(x1);
            appendF32(y1);
            appendF32(z1);
            appendF32(x2);
            appendF32(y2);
            appendF32(z2);
            stlBytes.push_back(0u);
            stlBytes.push_back(0u);
        };
        appendTri(-1.5f, -1.0f, 0.0f, 1.5f, -1.0f, 0.0f, 1.5f, 1.0f, 0.0f);
        appendTri(-1.5f, -1.0f, 0.0f, 1.5f, 1.0f, 0.0f, -1.5f, 1.0f, 0.0f);
        TEST_ASSERT(WriteBinaryFile(stlPath, stlBytes.data(), stlBytes.size()),
                    "write p33_bin.stl");
        SceneData stlSc;
        TEST_ASSERT(LoadSceneFromFile(stlPath.string(), &stlSc),
                    "LoadSceneFromFile p33_bin.stl failed");
        GpuAovRenderResult cwStl, oxStl;
        float stlSsim = 0.0f, stlLum = 0.0f;
        if (!renderParityPair(stlSc, stlSc.ActiveCamera(), 4u, 2, "STL", &cwStl, &oxStl, &stlRmse,
                              &stlSsim, &stlLum)) {
            return false;
        }
        TEST_ASSERT(stlLum > 0.05f, "Binary STL rendered black");
    }

    std::printf("[PASS] TestP33SceneLoadersRenderGpuOracle "
                "(glTF_unlit_rmse=%.5f glTF_varA_rmse=%.5f varAB_ssim=%.4f glTF_dt_ratio=%.2fx "
                "pbrt_rmse=%.5f pbrt_ssim=%.5f usd_rmse=%.5f usd_recvLum=%.3f "
                "mtlx_rmse=%.5f mtlx_specDiff=%.3f mtlx_specSsim=%.4f "
                "obj_rmse=%.5f ply_rmse=%.5f fbx_rmse=%.5f stl_rmse=%.5f)\n",
                gltfUnlitRmse, gltfVarARmse, gltfVariantSsim, gltfDtRatio, pbrtRmse, pbrtSsim,
                usdRmse, usdRecvLum, mtlxRmse, mtlxSpecRelDiff, mtlxSpecSsim, objRmse, plyRmse,
                fbxRmse, stlRmse);
    return true;
#endif
}

} // namespace pbrt_tests
