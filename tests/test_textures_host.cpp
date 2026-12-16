#include "test_harness.hpp"

#include "display/image_io.hpp"
#include "scene/dds_loader.hpp"
#include "scene/image_formats.hpp"
#include "scene/scene_loader.hpp"

#include <miniz.h>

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

bool TestImageDecodeAndSceneTextureCacheHost() {
    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();

    {
        const std::string exrPath = (tmpDir / "test_r6_decode.exr").string();
        TempFileGuard exrGuard(exrPath);
        const std::vector<float> exrRgb = {-0.5f, 0.25f, 3.5f, 1.0f,  2.0f, 0.5f,
                                           0.0f,  -1.0f, 4.0f, 0.75f, 0.5f, 0.25f};
        TEST_ASSERT(SaveEXR(exrPath, 2u, 2u, exrRgb.data()), "SaveEXR failed for R6 test");

        HostTexture tex;
        TEST_ASSERT(LoadTextureFromFile(exrPath, false, &tex), "LoadTextureFromFile EXR failed");
        TEST_ASSERT(tex.isHDR && !tex.isSRGB && tex.width == 2u && tex.height == 2u,
                    "EXR HostTexture metadata mismatch");
        Vec4f t00 = tex.FetchLinearTexel(0u, 0u);
        TEST_ASSERT(std::fabs(t00.x - (-0.5f)) < 1e-4f && std::fabs(t00.y - 0.25f) < 1e-4f &&
                        std::fabs(t00.z - 3.5f) < 1e-4f,
                    "EXR HostTexture did not preserve signed HDR values");

        HostEnvMap env;
        TEST_ASSERT(LoadEnvMapFromFile(exrPath, &env), "LoadEnvMapFromFile EXR failed");
        TEST_ASSERT(env.width == 2u && env.height == 2u && env.rgbaFloat.size() == 16u,
                    "EXR HostEnvMap dimensions mismatch");
        TEST_ASSERT(env.rgbaFloat[0] == 0.0f && std::fabs(env.rgbaFloat[1] - 0.25f) < 1e-4f &&
                        std::fabs(env.rgbaFloat[2] - 3.5f) < 1e-4f,
                    "EXR HostEnvMap did not clamp negative radiance");
    }

    {
        const std::string pfmLePath = (tmpDir / "test_r6_le.pfm").string();
        TempFileGuard pfmLeGuard(pfmLePath);
        {
            std::ofstream os(pfmLePath, std::ios::binary);
            os << "PF\n2 2\n-2.0\n";
            const float words[12] = {0.25f,  0.5f, 1.0f, 0.1f, 0.2f, 0.3f,
                                     -0.25f, 1.5f, 0.0f, 2.0f, 0.0f, 0.5f};
            os.write(reinterpret_cast<const char*>(words), sizeof(words));
        }

        HostTexture pfmTex;
        TEST_ASSERT(LoadTextureFromFile(pfmLePath, false, &pfmTex),
                    "LoadTextureFromFile PFM failed");
        TEST_ASSERT(pfmTex.isHDR && pfmTex.width == 2u && pfmTex.height == 2u,
                    "PFM HostTexture metadata mismatch");
        Vec4f topLeft = pfmTex.FetchLinearTexel(0u, 0u);
        Vec4f botLeft = pfmTex.FetchLinearTexel(0u, 1u);
        TEST_ASSERT(std::fabs(topLeft.x - (-0.5f)) < 1e-4f && std::fabs(topLeft.y - 3.0f) < 1e-4f &&
                        std::fabs(botLeft.x - 0.5f) < 1e-4f && std::fabs(botLeft.z - 2.0f) < 1e-4f,
                    "PFM HostTexture vertical flip / scale / signed decode mismatch");

        HostEnvMap pfmEnv;
        TEST_ASSERT(LoadEnvMapFromFile(pfmLePath, &pfmEnv), "LoadEnvMapFromFile PFM failed");
        TEST_ASSERT(pfmEnv.width == 2u && pfmEnv.height == 2u && pfmEnv.rgbaFloat[0] == 0.0f &&
                        std::fabs(pfmEnv.rgbaFloat[1] - 3.0f) < 1e-4f &&
                        std::fabs(pfmEnv.rgbaFloat[8] - 0.5f) < 1e-4f,
                    "PFM HostEnvMap decode or negative clamp mismatch");

        const std::string pfmBePath = (tmpDir / "test_r6_be.pfm").string();
        TempFileGuard pfmBeGuard(pfmBePath);
        {
            std::ofstream os(pfmBePath, std::ios::binary);
            os << "Pf\n2 1\n1.0\n";
            auto writeBeFloat = [&](float v) {
                uint32_t w = 0u;
                std::memcpy(&w, &v, sizeof(float));
                uint32_t be = ((w & 0xFF000000u) >> 24u) | ((w & 0x00FF0000u) >> 8u) |
                              ((w & 0x0000FF00u) << 8u) | ((w & 0x000000FFu) << 24u);
                os.write(reinterpret_cast<const char*>(&be), sizeof(uint32_t));
            };
            writeBeFloat(1.25f);
            writeBeFloat(2.5f);
        }
        uint32_t beW = 0u;
        uint32_t beH = 0u;
        std::vector<float> beRgba;
        TEST_ASSERT(LoadFloatImageFromFile(pfmBePath, &beW, &beH, &beRgba, false),
                    "LoadFloatImageFromFile big-endian Pf failed");
        TEST_ASSERT(beW == 2u && beH == 1u && std::fabs(beRgba[0] - 1.25f) < 1e-4f &&
                        std::fabs(beRgba[1] - 1.25f) < 1e-4f &&
                        std::fabs(beRgba[2] - 1.25f) < 1e-4f &&
                        std::fabs(beRgba[3] - 1.0f) < 1e-4f && std::fabs(beRgba[4] - 2.5f) < 1e-4f,
                    "Big-endian grayscale PFM decode mismatch");
    }

    {
        const std::string hdrPath = TestSourceDir() + "/assets/samples/studio.hdr";
        HostTexture hdrTex;
        HostEnvMap hdrEnv;
        TEST_ASSERT(LoadTextureFromFile(hdrPath, false, &hdrTex), "LoadTextureFromFile HDR failed");
        TEST_ASSERT(LoadEnvMapFromFile(hdrPath, &hdrEnv), "LoadEnvMapFromFile HDR failed");
        TEST_ASSERT(hdrTex.isHDR && hdrTex.width == hdrEnv.width &&
                        hdrTex.height == hdrEnv.height &&
                        hdrTex.rgbaLinear.size() == hdrEnv.rgbaFloat.size(),
                    "HDR texture vs env map dimensions mismatch");
        Vec4f tex0 = hdrTex.FetchLinearTexel(0u, 0u);
        TEST_ASSERT(std::fabs(tex0.x - hdrEnv.rgbaFloat[0]) < 1e-5f &&
                        std::fabs(tex0.y - hdrEnv.rgbaFloat[1]) < 1e-5f &&
                        std::fabs(tex0.z - hdrEnv.rgbaFloat[2]) < 1e-5f,
                    "HDR texture vs env map pixel mismatch");
    }

    {
        const std::string pngA = (tmpDir / "test_r6_cache_a.png").string();
        const std::string pngB = (tmpDir / "test_r6_cache_b.png").string();
        TempFileGuard guardA(pngA);
        TempFileGuard guardB(pngB);
        const uint8_t pxA[16] = {200, 50, 25, 255, 200, 50, 25, 255,
                                 200, 50, 25, 255, 200, 50, 25, 255};
        const uint8_t pxB[16] = {10, 180, 90, 255, 10, 180, 90, 255,
                                 10, 180, 90, 255, 10, 180, 90, 255};
        TEST_ASSERT(SavePNG(pngA, 2u, 2u, pxA), "SavePNG failed for pngA");
        TEST_ASSERT(SavePNG(pngB, 2u, 2u, pxB), "SavePNG failed for pngB");

        const std::string pbrtPath = (tmpDir / "test_r6_dedup.pbrt").string();
        TempFileGuard pbrtGuard(pbrtPath);
        {
            std::ofstream pf(pbrtPath);
            pf << "WorldBegin\n"
               << "Texture \"t1\" \"spectrum\" \"imagemap\" \"string filename\" [ "
                  "\"test_r6_cache_a.png\" ]\n"
               << "Texture \"t2\" \"spectrum\" \"imagemap\" \"string filename\" [ "
                  "\"./test_r6_cache_a.png\" ]\n"
               << "Texture \"t3\" \"spectrum\" \"imagemap\" \"string filename\" [ "
                  "\"test_r6_cache_a.png\" ] \"string wrap\" [ \"clamp\" ]\n"
               << "Texture \"t4\" \"float\" \"imagemap\" \"string filename\" [ "
                  "\"test_r6_cache_a.png\" ]\n"
               << "Material \"matte\" \"texture Kd\" \"t1\" \"texture bumpmap\" \"t4\"\n"
               << "Shape \"trianglemesh\" \"point P\" [ 0 0 0  1 0 0  0 1 0 ] \"integer indices\" "
                  "[ 0 1 2 ]\n"
               << "Material \"matte\" \"texture Kd\" \"t2\"\n"
               << "Shape \"trianglemesh\" \"point P\" [ 1 0 0  2 0 0  1 1 0 ] \"integer indices\" "
                  "[ 0 1 2 ]\n"
               << "Material \"matte\" \"texture Kd\" \"t3\"\n"
               << "Shape \"trianglemesh\" \"point P\" [ 2 0 0  3 0 0  2 1 0 ] \"integer indices\" "
                  "[ 0 1 2 ]\n"
               << "WorldEnd\n";
        }
        SceneData pbrtScene;
        TEST_ASSERT(LoadSceneFromFile(pbrtPath, &pbrtScene), "Failed to load R6 PBRT dedup scene");
        TEST_ASSERT(pbrtScene.mesh.shading.size() == 3u, "Expected 3 PBRT test triangles");
        const GpuMaterial& pm0 = pbrtScene.materials[pbrtScene.mesh.shading[0].matId];
        const GpuMaterial& pm1 = pbrtScene.materials[pbrtScene.mesh.shading[1].matId];
        const GpuMaterial& pm2 = pbrtScene.materials[pbrtScene.mesh.shading[2].matId];
        TEST_ASSERT(pbrtScene.textures.size() == 3u && pm0.albedoTexId >= 0 &&
                        pm0.albedoTexId == pm1.albedoTexId && pm0.albedoTexId != pm2.albedoTexId &&
                        pm0.bumpTexId >= 0 && pm0.albedoTexId != pm0.bumpTexId &&
                        pbrtScene.textures[pm0.albedoTexId].isSRGB &&
                        !pbrtScene.textures[pm0.bumpTexId].isSRGB &&
                        pbrtScene.textures[pm2.albedoTexId].wrap == TextureWrap::kClamp,
                    "PBRT loader failed end-to-end texture dedup across path/wrap/sRGB");

        const std::string objPath = (tmpDir / "test_r6_dedup.obj").string();
        const std::string mtlPath = (tmpDir / "test_r6_dedup.mtl").string();
        TempFileGuard objGuard(objPath);
        TempFileGuard mtlGuard(mtlPath);
        {
            std::ofstream mf(mtlPath);
            mf << "newmtl matA\nKd 1 1 1\nmap_Kd test_r6_cache_a.png\n"
               << "newmtl matB\nKd 1 1 1\nmap_Kd ./test_r6_cache_a.png\n";
            std::ofstream of(objPath);
            of << "mtllib test_r6_dedup.mtl\n"
               << "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n"
               << "vt 0 0\nvt 1 0\nvt 0 1\nvt 1 1\n"
               << "usemtl matA\nf 1/1 2/2 3/3\n"
               << "usemtl matB\nf 2/2 4/4 3/3\n";
        }
        SceneData objScene;
        TEST_ASSERT(LoadSceneFromFile(objPath, &objScene), "Failed to load R6 OBJ dedup scene");
        TEST_ASSERT(objScene.mesh.shading.size() == 2u, "Expected 2 OBJ test triangles");
        const GpuMaterial& om0 = objScene.materials[objScene.mesh.shading[0].matId];
        const GpuMaterial& om1 = objScene.materials[objScene.mesh.shading[1].matId];
        TEST_ASSERT(objScene.textures.size() == 1u && om0.albedoTexId == 0 && om1.albedoTexId == 0,
                    "OBJ loader failed end-to-end canonical texture dedup");

        auto readBytes = [](const std::string& p) {
            std::ifstream ifs(p, std::ios::binary);
            return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)),
                                        std::istreambuf_iterator<char>());
        };
        const std::vector<uint8_t> bytesA = readBytes(pngA);
        const std::vector<uint8_t> bytesB = readBytes(pngB);
        const std::string binPath = (tmpDir / "test_r6_dedup.bin").string();
        const std::string gltfPath = (tmpDir / "test_r6_dedup.gltf").string();
        TempFileGuard binGuard(binPath);
        TempFileGuard gltfGuard(gltfPath);
        const float triPos[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
        const float triUv[6] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
        const size_t posBytes = sizeof(triPos);
        const size_t uvBytes = sizeof(triUv);
        const size_t img0Off = posBytes + uvBytes;
        const size_t img1Off = img0Off + bytesA.size();
        const size_t img2Off = img1Off + bytesA.size();
        const size_t totalBinBytes = img2Off + bytesB.size();
        {
            std::ofstream bf(binPath, std::ios::binary);
            bf.write(reinterpret_cast<const char*>(triPos), posBytes);
            bf.write(reinterpret_cast<const char*>(triUv), uvBytes);
            bf.write(reinterpret_cast<const char*>(bytesA.data()),
                     static_cast<std::streamsize>(bytesA.size()));
            bf.write(reinterpret_cast<const char*>(bytesA.data()),
                     static_cast<std::streamsize>(bytesA.size()));
            bf.write(reinterpret_cast<const char*>(bytesB.data()),
                     static_cast<std::streamsize>(bytesB.size()));
        }
        {
            std::ofstream gf(gltfPath);
            gf << "{\n"
               << "  \"asset\": {\"version\": \"2.0\"},\n"
               << "  \"buffers\": [{\"uri\": \"test_r6_dedup.bin\", \"byteLength\": "
               << totalBinBytes << "}],\n"
               << "  \"bufferViews\": [\n"
               << "    {\"buffer\": 0, \"byteOffset\": 0, \"byteLength\": " << posBytes << "},\n"
               << "    {\"buffer\": 0, \"byteOffset\": " << posBytes
               << ", \"byteLength\": " << uvBytes << "},\n"
               << "    {\"buffer\": 0, \"byteOffset\": " << img0Off
               << ", \"byteLength\": " << bytesA.size() << "},\n"
               << "    {\"buffer\": 0, \"byteOffset\": " << img1Off
               << ", \"byteLength\": " << bytesA.size() << "},\n"
               << "    {\"buffer\": 0, \"byteOffset\": " << img2Off
               << ", \"byteLength\": " << bytesB.size() << "}\n"
               << "  ],\n"
               << "  \"accessors\": [\n"
               << "    {\"bufferView\": 0, \"componentType\": 5126, \"count\": 3, \"type\": "
                  "\"VEC3\", \"min\": [0,0,0], \"max\": [1,1,0]},\n"
               << "    {\"bufferView\": 1, \"componentType\": 5126, \"count\": 3, \"type\": "
                  "\"VEC2\"}\n"
               << "  ],\n"
               << "  \"images\": [\n"
               << "    {\"bufferView\": 2, \"mimeType\": \"image/png\"},\n"
               << "    {\"bufferView\": 3, \"mimeType\": \"image/png\"},\n"
               << "    {\"bufferView\": 4, \"mimeType\": \"image/png\"}\n"
               << "  ],\n"
               << "  \"textures\": [{\"source\": 0}, {\"source\": 1}, {\"source\": 2}],\n"
               << "  \"materials\": [\n"
               << "    {\"pbrMetallicRoughness\": {\"baseColorTexture\": {\"index\": 0}, "
                  "\"metallicRoughnessTexture\": {\"index\": 1}}},\n"
               << "    {\"pbrMetallicRoughness\": {\"baseColorTexture\": {\"index\": 1}}},\n"
               << "    {\"pbrMetallicRoughness\": {\"baseColorTexture\": {\"index\": 2}}}\n"
               << "  ],\n"
               << "  \"meshes\": [{\"primitives\": [\n"
               << "    {\"attributes\": {\"POSITION\": 0, \"TEXCOORD_0\": 1}, \"material\": 0},\n"
               << "    {\"attributes\": {\"POSITION\": 0, \"TEXCOORD_0\": 1}, \"material\": 1},\n"
               << "    {\"attributes\": {\"POSITION\": 0, \"TEXCOORD_0\": 1}, \"material\": 2}\n"
               << "  ]}],\n"
               << "  \"nodes\": [{\"mesh\": 0}],\n"
               << "  \"scenes\": [{\"nodes\": [0]}], \"scene\": 0\n"
               << "}\n";
        }
        SceneData gltfScene;
        TEST_ASSERT(LoadSceneFromFile(gltfPath, &gltfScene),
                    "Failed to load R6 glTF embedded-image dedup scene");
        const HostTriangleMesh& gMesh =
            gltfScene.mesh.shading.empty() ? gltfScene.blasMeshes[0] : gltfScene.mesh;
        TEST_ASSERT(gMesh.shading.size() == 3u, "Expected 3 glTF test triangles");
        const GpuMaterial& gm0 = gltfScene.materials[gMesh.shading[0].matId];
        const GpuMaterial& gm1 = gltfScene.materials[gMesh.shading[1].matId];
        const GpuMaterial& gm2 = gltfScene.materials[gMesh.shading[2].matId];
        TEST_ASSERT(gltfScene.textures.size() == 3u && gm0.albedoTexId >= 0 &&
                        gm0.albedoTexId == gm1.albedoTexId && gm0.roughMetalTexId >= 0 &&
                        gm0.albedoTexId != gm0.roughMetalTexId &&
                        gm0.albedoTexId != gm2.albedoTexId &&
                        gltfScene.textures[gm0.albedoTexId].isSRGB &&
                        !gltfScene.textures[gm0.roughMetalTexId].isSRGB,
                    "glTF loader failed end-to-end embedded PNG content-hash dedup / sRGB split");
    }

    std::printf("[PASS] TestImageDecodeAndSceneTextureCacheHost\n");
    return true;
}

bool TestP32TextureFormatsAndDdsHost() {
    using namespace pbrt;
    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();

    auto writeU16Le = [](std::vector<uint8_t>& buf, uint16_t v) {
        buf.push_back(static_cast<uint8_t>(v & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    };
    auto writeU32Le = [](std::vector<uint8_t>& buf, uint32_t v) {
        buf.push_back(static_cast<uint8_t>(v & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
    };
    auto writeU64Le = [&](std::vector<uint8_t>& buf, uint64_t v) {
        writeU32Le(buf, static_cast<uint32_t>(v & 0xFFFFFFFFull));
        writeU32Le(buf, static_cast<uint32_t>((v >> 32u) & 0xFFFFFFFFull));
    };
    auto writeU16Be = [](std::vector<uint8_t>& buf, uint16_t v) {
        buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
        buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    };
    auto writeU32Be = [](std::vector<uint8_t>& buf, uint32_t v) {
        buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
        buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    };
    auto writeF32Le = [&](std::vector<uint8_t>& buf, float f) {
        uint32_t u = 0u;
        std::memcpy(&u, &f, 4u);
        writeU32Le(buf, u);
    };
    auto zlibCompress = [](const std::vector<uint8_t>& src) -> std::vector<uint8_t> {
        mz_ulong dstLen = mz_compressBound(static_cast<mz_ulong>(src.size()));
        std::vector<uint8_t> dst(dstLen);
        int rc = mz_compress(dst.data(), &dstLen, src.data(), static_cast<mz_ulong>(src.size()));
        if (rc != MZ_OK) return {};
        dst.resize(dstLen);
        return dst;
    };

    {
        const uint16_t px16[8] = {32768u, 10000u, 50000u, 65535u, 32800u, 10032u, 50032u, 65535u};
        const std::string png16Path = (tmpDir / "test_p32_16bit.png").string();
        TempFileGuard png16Guard(png16Path);
        TEST_ASSERT(SavePNG16(png16Path, 2u, 1u, px16), "SavePNG16 failed for 16-bit PNG");

        std::ifstream ifs(png16Path, std::ios::binary);
        const std::vector<uint8_t> png16((std::istreambuf_iterator<char>(ifs)),
                                         std::istreambuf_iterator<char>());
        TEST_ASSERT(!png16.empty(), "Failed to read back 16-bit PNG bytes");

        HostTexture pngMemTex;
        TEST_ASSERT(LoadTextureFromMemory(png16.data(), png16.size(), false, &pngMemTex),
                    "LoadTextureFromMemory failed for 16-bit PNG");
        TEST_ASSERT(pngMemTex.HasRgbaLinear() && !pngMemTex.HasRgba8() && pngMemTex.width == 2u &&
                        pngMemTex.height == 1u,
                    "16-bit PNG must decode into rgbaLinear");
        const float v0 = pngMemTex.FetchLinearTexel(0u, 0u).x;
        const float v1 = pngMemTex.FetchLinearTexel(1u, 0u).x;
        TEST_ASSERT(std::fabs(v0 - (32768.0f / 65535.0f)) < 2e-5f &&
                        std::fabs(v1 - (32800.0f / 65535.0f)) < 2e-5f && (v1 - v0) > 4e-4f,
                    "16-bit PNG lost >8-bit adjacent value precision");

        HostTexture pngFileTex;
        TEST_ASSERT(LoadTextureFromFile(png16Path, true, &pngFileTex),
                    "LoadTextureFromFile failed for sRGB 16-bit PNG");
        TEST_ASSERT(std::fabs(pngFileTex.FetchLinearTexel(0u, 0u).x -
                              SRGBToLinear(32768.0f / 65535.0f)) < 2e-5f,
                    "16-bit sRGB PNG did not linearize");
    }

    {
        const std::string hdrHdr = "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n";
        std::vector<uint8_t> hdrMem(hdrHdr.begin(), hdrHdr.end());
        hdrMem.push_back(128u);
        hdrMem.push_back(16u);
        hdrMem.push_back(64u);
        hdrMem.push_back(131u);
        hdrMem.push_back(4u);
        hdrMem.push_back(128u);
        hdrMem.push_back(16u);
        hdrMem.push_back(132u);

        HostTexture hdrMemTex;
        TEST_ASSERT(LoadTextureFromMemory(hdrMem.data(), hdrMem.size(), false, &hdrMemTex),
                    "LoadTextureFromMemory failed for embedded .hdr");
        const Vec4f hp0 = hdrMemTex.FetchLinearTexel(0u, 0u);
        const Vec4f hp1 = hdrMemTex.FetchLinearTexel(1u, 0u);
        TEST_ASSERT(hdrMemTex.isHDR && hdrMemTex.HasRgbaLinear() &&
                        std::fabs(hp0.x - 4.0f) < 0.05f && std::fabs(hp0.y - 0.5f) < 0.05f &&
                        std::fabs(hp1.y - 8.0f) < 0.1f,
                    "Embedded HDR RGBE values mismatch");

        const std::string tmpExr = (tmpDir / "test_p32_mem.exr").string();
        TempFileGuard exrGuard(tmpExr);
        const float exrRgb[12] = {-0.75f, 0.25f, 3.5f, 1.5f, 0.0f, 0.5f,
                                  2.0f,   4.0f,  0.1f, 0.0f, 1.0f, 2.0f};
        TEST_ASSERT(SaveEXR(tmpExr, 2u, 2u, exrRgb), "SaveEXR failed for memory EXR test");
        std::vector<uint8_t> exrBytes;
        {
            std::ifstream ifs(tmpExr, std::ios::binary);
            exrBytes.assign((std::istreambuf_iterator<char>(ifs)),
                            std::istreambuf_iterator<char>());
        }
        HostTexture exrMemTex;
        TEST_ASSERT(LoadTextureFromMemory(exrBytes.data(), exrBytes.size(), false, &exrMemTex),
                    "LoadTextureFromMemory failed for embedded .exr");
        const Vec4f ep0 = exrMemTex.FetchLinearTexel(0u, 0u);
        TEST_ASSERT(exrMemTex.isHDR && std::fabs(ep0.x - (-0.75f)) < 1e-4f &&
                        std::fabs(ep0.z - 3.5f) < 1e-4f,
                    "Embedded EXR HDR values mismatch");
    }

    {
        auto buildDdsDx10 = [&](uint32_t dxgiFmt, uint32_t w, uint32_t h, uint32_t mips,
                                uint32_t miscFlag, uint32_t arraySize,
                                const std::vector<uint8_t>& payload) {
            std::vector<uint8_t> dds(148u + payload.size(), 0u);
            auto wu32 = [&](size_t off, uint32_t v) { std::memcpy(dds.data() + off, &v, 4u); };
            wu32(0u, 0x20534444u);
            wu32(4u, 124u);
            wu32(8u, 0x00021007u);
            wu32(12u, h);
            wu32(16u, w);
            wu32(28u, mips);
            wu32(76u, 32u);
            wu32(80u, 0x00000004u);
            wu32(84u, 0x30315844u);
            wu32(128u, dxgiFmt);
            wu32(132u, 3u);
            wu32(136u, miscFlag);
            wu32(140u, arraySize);
            std::memcpy(dds.data() + 148u, payload.data(), payload.size());
            return dds;
        };

        std::vector<uint8_t> bc4sBlk = {
            static_cast<uint8_t>(static_cast<int8_t>(127)),
            static_cast<uint8_t>(static_cast<int8_t>(-127)),
            0x88u,
            0x00u,
            0x00u,
            0x00u,
            0x00u,
            0x00u,
        };
        bc4sBlk[2] = 0x10u;
        std::vector<uint8_t> bc4sDds = buildDdsDx10(81u, 4u, 4u, 1u, 0u, 1u, bc4sBlk);
        HostTexture bc4sTex;
        TEST_ASSERT(LoadDdsFromMemory(bc4sDds.data(), bc4sDds.size(), false, &bc4sTex) &&
                        bc4sTex.bcFormat == CompressedTexFormat::kBC4S,
                    "Failed to load BC4S DDS");
        TEST_ASSERT(std::fabs(bc4sTex.FetchLinearTexel(0u, 0u).x - 1.0f) < 1e-4f &&
                        std::fabs(bc4sTex.FetchLinearTexel(1u, 0u).x - (5.0f / 7.0f)) < 1e-4f,
                    "BC4S decoded values mismatch");

        std::vector<uint8_t> bc5sBlk(16u, 0u);
        std::memcpy(bc5sBlk.data(), bc4sBlk.data(), 8u);
        bc5sBlk[8] = static_cast<uint8_t>(static_cast<int8_t>(-64));
        bc5sBlk[9] = static_cast<uint8_t>(static_cast<int8_t>(64));
        bc5sBlk[10] = 0x08u;
        std::vector<uint8_t> bc5sDds = buildDdsDx10(84u, 4u, 4u, 1u, 0u, 1u, bc5sBlk);
        HostTexture bc5sTex;
        TEST_ASSERT(LoadDdsFromMemory(bc5sDds.data(), bc5sDds.size(), false, &bc5sTex) &&
                        bc5sTex.bcFormat == CompressedTexFormat::kBC5S,
                    "Failed to load BC5S DDS");
        const Vec4f bc5p0 = bc5sTex.FetchLinearTexel(0u, 0u);
        const Vec4f bc5p1 = bc5sTex.FetchLinearTexel(1u, 0u);
        TEST_ASSERT(std::fabs(bc5p0.x - 1.0f) < 1e-4f &&
                        std::fabs(bc5p0.y - (-64.0f / 127.0f)) < 1e-3f &&
                        std::fabs(bc5p1.y - (64.0f / 127.0f)) < 1e-3f,
                    "BC5S signed channel decode mismatch");

        auto writeBits = [](uint8_t* dst, uint32_t& pos, uint32_t val, uint32_t cnt) {
            for (uint32_t i = 0u; i < cnt; ++i) {
                if (((val >> i) & 1u) != 0u) {
                    dst[pos >> 3u] |= static_cast<uint8_t>(1u << (pos & 7u));
                }
                ++pos;
            }
        };
        std::vector<uint8_t> bc6sBlk(16u, 0u);
        uint32_t bp = 0u;
        writeBits(bc6sBlk.data(), bp, 3u, 5u);
        writeBits(bc6sBlk.data(), bp, (-248) & 0x3FFu, 10u);
        writeBits(bc6sBlk.data(), bp, (-120) & 0x3FFu, 10u);
        writeBits(bc6sBlk.data(), bp, 248u, 10u);
        writeBits(bc6sBlk.data(), bp, (-248) & 0x3FFu, 10u);
        writeBits(bc6sBlk.data(), bp, (-120) & 0x3FFu, 10u);
        writeBits(bc6sBlk.data(), bp, 248u, 10u);
        std::vector<uint8_t> bc6sDds = buildDdsDx10(96u, 4u, 4u, 1u, 0u, 1u, bc6sBlk);
        HostTexture bc6sTex;
        TEST_ASSERT(LoadDdsFromMemory(bc6sDds.data(), bc6sDds.size(), false, &bc6sTex) &&
                        bc6sTex.bcFormat == CompressedTexFormat::kBC6H_SF16 && bc6sTex.isHDR,
                    "Failed to load BC6H_SF16 DDS");
        const Vec4f bc6px = bc6sTex.FetchLinearTexel(1u, 2u);
        TEST_ASSERT(bc6px.x < -0.5f && bc6px.y < 0.0f && bc6px.z > 0.5f &&
                        std::fabs(bc6px.x + bc6px.z) < 1e-4f,
                    "BC6H_SF16 signed symmetric decode mismatch");
        bc6sTex.EnsureRgbaLinear();
        TEST_ASSERT(bc6sTex.HasRgbaLinear() && bc6sTex.FetchLinearTexel(0u, 0u).x < -0.5f,
                    "BC6H_SF16 EnsureRgbaLinear lost negative value");

        {
            std::vector<uint8_t> r16Data;
            writeU16Le(r16Data, 32768u);
            writeU16Le(r16Data, 32780u);
            auto ddsR16 = buildDdsDx10(56u, 2u, 1u, 1u, 0u, 1u, r16Data);
            HostTexture tR16;
            TEST_ASSERT(
                LoadDdsFromMemory(ddsR16.data(), ddsR16.size(), false, &tR16) &&
                    std::fabs(tR16.FetchLinearTexel(0u, 0u).x - (32768.0f / 65535.0f)) < 1e-5f &&
                    (tR16.FetchLinearTexel(1u, 0u).x - tR16.FetchLinearTexel(0u, 0u).x) > 1e-4f,
                "DXGI R16Unorm (56) precision mismatch");

            const uint32_t r11g11b10 = 0x3E0u | (0x340u << 11u) | (0x220u << 22u);
            std::vector<uint8_t> r11Data;
            writeU32Le(r11Data, r11g11b10);
            auto ddsR11 = buildDdsDx10(26u, 1u, 1u, 1u, 0u, 1u, r11Data);
            HostTexture tR11;
            TEST_ASSERT(LoadDdsFromMemory(ddsR11.data(), ddsR11.size(), false, &tR11) && tR11.isHDR,
                        "DXGI R11G11B10Float (26) load failed");
            const Vec4f p11 = tR11.FetchLinearTexel(0u, 0u);
            TEST_ASSERT(std::fabs(p11.x - 1.5f) < 1e-4f && std::fabs(p11.y - 0.25f) < 1e-4f &&
                            std::fabs(p11.z - 4.0f) < 1e-4f,
                        "DXGI R11G11B10Float decoded values mismatch");

            const uint32_t rgb9e5 = 256u | (128u << 9u) | (511u << 18u) | (16u << 27u);
            std::vector<uint8_t> r9Data;
            writeU32Le(r9Data, rgb9e5);
            auto ddsR9 = buildDdsDx10(67u, 1u, 1u, 1u, 0u, 1u, r9Data);
            HostTexture tR9;
            TEST_ASSERT(LoadDdsFromMemory(ddsR9.data(), ddsR9.size(), false, &tR9) && tR9.isHDR,
                        "DXGI R9G9B9E5SharedExp (67) load failed");
            const Vec4f p9 = tR9.FetchLinearTexel(0u, 0u);
            TEST_ASSERT(std::fabs(p9.x - 1.0f) < 1e-4f && std::fabs(p9.y - 0.5f) < 1e-4f &&
                            std::fabs(p9.z - (511.0f / 256.0f)) < 1e-4f,
                        "DXGI R9G9B9E5SharedExp decoded values mismatch");

            std::vector<uint8_t> r32Data;
            writeF32Le(r32Data, -2.5f);
            auto ddsR32 = buildDdsDx10(41u, 1u, 1u, 1u, 0u, 1u, r32Data);
            HostTexture tR32;
            TEST_ASSERT(LoadDdsFromMemory(ddsR32.data(), ddsR32.size(), false, &tR32) &&
                            std::fabs(tR32.FetchLinearTexel(0u, 0u).x - (-2.5f)) < 1e-5f,
                        "DXGI R32Float (41) mismatch");

            std::vector<uint8_t> rg8Data = {102u, 204u};
            auto ddsRg8 = buildDdsDx10(49u, 1u, 1u, 1u, 0u, 1u, rg8Data);
            HostTexture tRg8;
            TEST_ASSERT(LoadDdsFromMemory(ddsRg8.data(), ddsRg8.size(), false, &tRg8) &&
                            std::fabs(tRg8.FetchLinearTexel(0u, 0u).x - (102.0f / 255.0f)) <
                                1e-4f &&
                            std::fabs(tRg8.FetchLinearTexel(0u, 0u).y - (204.0f / 255.0f)) < 1e-4f,
                        "DXGI R8G8Unorm (49) mismatch");
        }

        {
            const Vec3f faceColors[6] = {
                {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                {1.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 1.0f},
            };
            std::vector<uint8_t> cubePayload;
            for (const Vec3f& faceColor : faceColors) {
                for (int px = 0; px < 4; ++px) {
                    writeF32Le(cubePayload, faceColor.x);
                    writeF32Le(cubePayload, faceColor.y);
                    writeF32Le(cubePayload, faceColor.z);
                    writeF32Le(cubePayload, 1.0f);
                }
            }
            std::vector<uint8_t> cubeDds = buildDdsDx10(2u, 2u, 2u, 1u, 0x4u, 1u, cubePayload);
            HostTexture cubeTex;
            TEST_ASSERT(LoadDdsFromMemory(cubeDds.data(), cubeDds.size(), false, &cubeTex) &&
                            cubeTex.isCubemap && cubeTex.arrayLayers == 6u,
                        "Failed to load 6-face DDS cubemap");
            const Vec4f sPx = cubeTex.SampleCubemap({1.0f, 0.0f, 0.0f});
            const Vec4f sNy = cubeTex.SampleCubemap({0.0f, -1.0f, 0.0f});
            const Vec4f sNz = cubeTex.SampleCubemap({0.0f, 0.0f, -1.0f});
            TEST_ASSERT(std::fabs(sPx.x - 1.0f) < 1e-4f && sPx.y < 1e-4f &&
                            std::fabs(sNy.x - 1.0f) < 1e-4f && std::fabs(sNy.y - 1.0f) < 1e-4f &&
                            std::fabs(sNz.x - 1.0f) < 1e-4f && std::fabs(sNz.z - 1.0f) < 1e-4f,
                        "DDS SampleCubemap face directions mismatch");

            const std::string ddsCubePath = (tmpDir / "test_p32_cube.dds").string();
            TempFileGuard ddsCubeGuard(ddsCubePath);
            {
                std::ofstream ofs(ddsCubePath, std::ios::binary);
                ofs.write(reinterpret_cast<const char*>(cubeDds.data()),
                          static_cast<std::streamsize>(cubeDds.size()));
            }
            HostEnvMap envCube;
            TEST_ASSERT(LoadEnvMapFromFile(ddsCubePath, &envCube) && envCube.width == 8u &&
                            envCube.height == 4u,
                        "LoadEnvMapFromFile failed for DDS cubemap");
            const size_t idxPz = (1u * envCube.width + 2u) * 4u;
            TEST_ASSERT(envCube.rgbaFloat[idxPz + 1u] > 0.8f &&
                            envCube.rgbaFloat[idxPz + 2u] > 0.8f &&
                            envCube.rgbaFloat[idxPz + 0u] < 0.2f,
                        "DDS cubemap equirectangular +Z region mismatch");
        }

        {
            std::vector<uint8_t> arrPayload;
            const uint8_t redBlk[8] = {0x00u, 0xF8u, 0x00u, 0xF8u, 0u, 0u, 0u, 0u};
            const uint8_t blueBlk[8] = {0x1Fu, 0x00u, 0x1Fu, 0x00u, 0u, 0u, 0u, 0u};
            for (int b = 0; b < 5; ++b) {
                arrPayload.insert(arrPayload.end(), redBlk, redBlk + 8);
            }
            for (int b = 0; b < 5; ++b) {
                arrPayload.insert(arrPayload.end(), blueBlk, blueBlk + 8);
            }
            std::vector<uint8_t> arrDds = buildDdsDx10(71u, 8u, 8u, 2u, 0u, 2u, arrPayload);
            HostTexture arrTex;
            TEST_ASSERT(LoadDdsFromMemory(arrDds.data(), arrDds.size(), false, &arrTex) &&
                            !arrTex.isCubemap && arrTex.arrayLayers == 2u &&
                            arrTex.bcMips.size() == 4u,
                        "Failed to load 2-layer BC1 DDS array with mips");
            const Vec4f l0 = arrTex.FetchLayerTexel(0u, 3u, 3u);
            const Vec4f l1 = arrTex.FetchLayerTexel(1u, 3u, 3u);
            TEST_ASSERT(l0.x > 0.99f && l0.z < 0.01f && l1.z > 0.99f && l1.x < 0.01f,
                        "DDS 2-layer array FetchLayerTexel colors mismatch");
        }
    }

    {
        auto buildKtx2 = [&](uint32_t vkFormat, uint32_t w, uint32_t h, uint32_t layers,
                             uint32_t faces, uint32_t supercomp, uint8_t dfdColorModel,
                             const std::vector<std::vector<uint8_t>>& levelPayloads,
                             const std::vector<std::vector<uint8_t>>& precompressedLevels = {}) {
            std::vector<uint8_t> ktx(80u + levelPayloads.size() * 24u, 0u);
            static constexpr uint8_t kMagic[12] = {0xABu, 0x4Bu, 0x54u, 0x58u, 0x20u, 0x32u,
                                                   0x30u, 0xBBu, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
            std::memcpy(ktx.data(), kMagic, 12u);
            auto su32 = [&](size_t off, uint32_t v) { std::memcpy(ktx.data() + off, &v, 4u); };
            auto su64 = [&](size_t off, uint64_t v) { std::memcpy(ktx.data() + off, &v, 8u); };
            su32(12u, vkFormat);
            su32(16u, 1u);
            su32(20u, w);
            su32(24u, h);
            su32(28u, 0u);
            su32(32u, layers);
            su32(36u, faces);
            su32(40u, static_cast<uint32_t>(levelPayloads.size()));
            su32(44u, supercomp);

            const uint32_t dfdOff = static_cast<uint32_t>(ktx.size());
            const uint32_t dfdLen = 44u;
            ktx.resize(dfdOff + dfdLen, 0u);
            su32(48u, dfdOff);
            su32(52u, dfdLen);
            su32(dfdOff, dfdLen);
            ktx[dfdOff + 4u + 2u] = 2u;
            ktx[dfdOff + 4u + 4u] = 40u;
            ktx[dfdOff + 4u + 8u] = dfdColorModel;
            ktx[dfdOff + 4u + 9u] = 1u;
            ktx[dfdOff + 4u + 10u] = 1u;
            ktx[dfdOff + 4u + 12u] = 3u;
            ktx[dfdOff + 4u + 13u] = 3u;
            if (dfdColorModel == 166u) {
                ktx[dfdOff + 4u + 16u] = 16u;
                ktx[dfdOff + 4u + 27u] = 3u;
                ktx[dfdOff + 4u + 34u] = 127u;
                ktx[dfdOff + 4u + 36u] = 255u;
            }

            for (size_t m = 0u; m < levelPayloads.size(); ++m) {
                const std::vector<uint8_t>& raw = levelPayloads[m];
                const std::vector<uint8_t> comp =
                    (m < precompressedLevels.size() && !precompressedLevels[m].empty())
                        ? precompressedLevels[m]
                        : ((supercomp == 3u) ? zlibCompress(raw) : raw);
                const uint64_t off = ktx.size();
                ktx.insert(ktx.end(), comp.begin(), comp.end());
                const size_t li = 80u + m * 24u;
                su64(li + 0u, off);
                su64(li + 8u, comp.size());
                su64(li + 16u, (supercomp == 1u) ? 0ull : raw.size());
            }
            return ktx;
        };

        {
            auto wb = [](uint8_t* dst, uint32_t& pos, uint32_t val, uint32_t cnt) {
                for (uint32_t i = 0u; i < cnt; ++i) {
                    if (((val >> i) & 1u) != 0u)
                        dst[pos >> 3u] |= static_cast<uint8_t>(1u << (pos & 7u));
                    ++pos;
                }
            };
            std::vector<uint8_t> bc7Blk(16u, 0u);
            uint32_t bp = 0u;
            wb(bc7Blk.data(), bp, 8u, 4u);
            wb(bc7Blk.data(), bp, 0u, 6u);
            wb(bc7Blk.data(), bp, 127u, 7u);
            wb(bc7Blk.data(), bp, 127u, 7u);
            wb(bc7Blk.data(), bp, 0u, 7u);
            wb(bc7Blk.data(), bp, 0u, 7u);
            for (int k = 0; k < 8; ++k)
                wb(bc7Blk.data(), bp, 0u, 7u);
            for (int k = 0; k < 4; ++k)
                wb(bc7Blk.data(), bp, 1u, 1u);

            std::vector<uint8_t> mip0;
            for (int i = 0; i < 4; ++i)
                mip0.insert(mip0.end(), bc7Blk.begin(), bc7Blk.end());
            std::vector<uint8_t> mip1 = bc7Blk;
            auto ktxBc7 = buildKtx2(145u, 8u, 8u, 0u, 1u, 3u, 0u, {mip0, mip1});
            HostTexture tBc7;
            TEST_ASSERT(LoadKtx2FromMemory(ktxBc7.data(), ktxBc7.size(), false, &tBc7) &&
                            tBc7.bcFormat == CompressedTexFormat::kBC7 && tBc7.bcMips.size() == 2u,
                        "KTX2 BC7 ZLIB load failed");
            TEST_ASSERT(tBc7.FetchLinearTexel(0u, 0u).x > 0.99f &&
                            tBc7.FetchLinearTexel(0u, 0u).y < 0.01f,
                        "KTX2 BC7 decoded pixel mismatch");

            const std::vector<uint8_t> kZstdBc7Mip0 = {
                0x28u, 0xB5u, 0x2Fu, 0xFDu, 0x20u, 0x40u, 0x8Du, 0x00u, 0x00u,
                0x48u, 0x08u, 0xFCu, 0xFFu, 0x00u, 0xC0u, 0x03u, 0x00u, 0x00u,
                0x00u, 0x02u, 0x00u, 0xCDu, 0x8Cu, 0x3Au, 0x03u, 0x44u,
            };
            const std::vector<uint8_t> kZstdBc7Mip1 = {
                0x28u, 0xB5u, 0x2Fu, 0xFDu, 0x20u, 0x10u, 0x81u, 0x00u, 0x00u,
                0x08u, 0xFCu, 0xFFu, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0xC0u, 0x03u, 0x00u, 0x00u, 0x00u,
            };
            auto ktxBc7Zstd =
                buildKtx2(145u, 8u, 8u, 0u, 1u, 2u, 0u, {mip0, mip1}, {kZstdBc7Mip0, kZstdBc7Mip1});
            HostTexture tBc7Zstd;
            TEST_ASSERT(
                LoadKtx2FromMemory(ktxBc7Zstd.data(), ktxBc7Zstd.size(), false, &tBc7Zstd) &&
                    tBc7Zstd.bcFormat == CompressedTexFormat::kBC7 && tBc7Zstd.bcMips.size() == 2u,
                "KTX2 BC7 Zstd load failed");
            TEST_ASSERT(tBc7Zstd.FetchLinearTexel(0u, 0u).x > 0.99f &&
                            tBc7Zstd.FetchLinearTexel(0u, 0u).y < 0.01f,
                        "KTX2 BC7 Zstd decoded pixel mismatch");
        }

        {
            std::vector<uint8_t> px = {20u, 80u, 240u, 200u, 250u, 10u, 30u, 255u};
            auto ktxRgba = buildKtx2(37u, 2u, 1u, 0u, 1u, 3u, 0u, {px});
            HostTexture tRgba;
            TEST_ASSERT(LoadKtx2FromMemory(ktxRgba.data(), ktxRgba.size(), false, &tRgba) &&
                            std::fabs(tRgba.FetchLinearTexel(0u, 0u).z - (240.0f / 255.0f)) <
                                1e-4f &&
                            std::fabs(tRgba.FetchLinearTexel(1u, 0u).x - (250.0f / 255.0f)) < 1e-4f,
                        "KTX2 RGBA8 ZLIB mismatch");

            const std::vector<uint8_t> kZstdRgba8 = {
                0x28u, 0xB5u, 0x2Fu, 0xFDu, 0x20u, 0x08u, 0x41u, 0x00u, 0x00u,
                0x14u, 0x50u, 0xF0u, 0xC8u, 0xFAu, 0x0Au, 0x1Eu, 0xFFu,
            };
            auto ktxRgbaZstd = buildKtx2(37u, 2u, 1u, 0u, 1u, 2u, 0u, {px}, {kZstdRgba8});
            HostTexture tRgbaZstd;
            TEST_ASSERT(
                LoadKtx2FromMemory(ktxRgbaZstd.data(), ktxRgbaZstd.size(), false, &tRgbaZstd) &&
                    std::fabs(tRgbaZstd.FetchLinearTexel(0u, 0u).z - (240.0f / 255.0f)) < 1e-4f &&
                    std::fabs(tRgbaZstd.FetchLinearTexel(1u, 0u).x - (250.0f / 255.0f)) < 1e-4f,
                "KTX2 RGBA8 Zstd mismatch");
        }

        {
            std::vector<uint8_t> etcBlk = {0xF0u, 0x0Fu, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u};
            auto ktxEtc = buildKtx2(147u, 4u, 4u, 0u, 1u, 0u, 0u, {etcBlk});
            HostTexture tEtc;
            TEST_ASSERT(LoadKtx2FromMemory(ktxEtc.data(), ktxEtc.size(), false, &tEtc),
                        "KTX2 ETC2 load failed");
            const Vec4f eLeft = tEtc.FetchLinearTexel(0u, 0u);
            const Vec4f eRight = tEtc.FetchLinearTexel(2u, 0u);
            TEST_ASSERT(eLeft.x > 0.99f && eLeft.y < 0.02f && eRight.y > 0.99f && eRight.x < 0.02f,
                        "KTX2 ETC2 Individual block decode mismatch");
        }

        {
            std::vector<uint8_t> uBlk(16u, 0u);
            uint64_t v =
                0x17ull | (100ull << 5u) | (150ull << 13u) | (200ull << 21u) | (250ull << 29u);
            std::memcpy(uBlk.data(), &v, 8u);
            auto ktxUastc = buildKtx2(0u, 4u, 4u, 0u, 1u, 0u, 166u, {uBlk});
            HostTexture tUastc;
            TEST_ASSERT(LoadKtx2FromMemory(ktxUastc.data(), ktxUastc.size(), false, &tUastc) &&
                            tUastc.bcFormat == CompressedTexFormat::kBC7 &&
                            tUastc.bcMips.size() == 1u,
                        "KTX2 UASTC Mode 8 load failed");
            const Vec4f uPx = tUastc.FetchLinearTexel(3u, 3u);
            TEST_ASSERT(std::fabs(uPx.x - (100.0f / 255.0f)) < 0.02f &&
                            std::fabs(uPx.y - (150.0f / 255.0f)) < 0.02f &&
                            std::fabs(uPx.z - (200.0f / 255.0f)) < 0.02f &&
                            std::fabs(uPx.w - (250.0f / 255.0f)) < 0.02f,
                        "KTX2 UASTC Mode 8 BC7 color mismatch");

            // Non-mode-8 UASTC LDR 8x4 gradient + alpha + Zstd + sRGB + 4 mip levels
            const std::vector<uint8_t> kUastcLdrZstd = {
                0xABu, 0x4Bu, 0x54u, 0x58u, 0x20u, 0x32u, 0x30u, 0xBBu, 0x0Du, 0x0Au, 0x1Au, 0x0Au,
                0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x08u, 0x00u, 0x00u, 0x00u,
                0x04u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x01u, 0x00u, 0x00u, 0x00u, 0x04u, 0x00u, 0x00u, 0x00u, 0x02u, 0x00u, 0x00u, 0x00u,
                0xB0u, 0x00u, 0x00u, 0x00u, 0x2Cu, 0x00u, 0x00u, 0x00u, 0xDCu, 0x00u, 0x00u, 0x00u,
                0x24u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x4Bu, 0x01u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x29u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x20u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x32u, 0x01u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x19u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x10u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x19u, 0x01u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x19u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x10u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x19u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x10u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x2Cu, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x02u, 0x00u, 0x28u, 0x00u, 0xA6u, 0x01u, 0x02u, 0x00u,
                0x03u, 0x03u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x7Fu, 0x03u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0xFFu, 0xFFu, 0xFFu, 0xFFu, 0x1Fu, 0x00u, 0x00u, 0x00u, 0x4Bu, 0x54u, 0x58u, 0x77u,
                0x72u, 0x69u, 0x74u, 0x65u, 0x72u, 0x00u, 0x42u, 0x61u, 0x73u, 0x69u, 0x73u, 0x20u,
                0x55u, 0x6Eu, 0x69u, 0x76u, 0x65u, 0x72u, 0x73u, 0x61u, 0x6Cu, 0x20u, 0x32u, 0x2Eu,
                0x30u, 0x30u, 0x00u, 0x00u, 0x28u, 0xB5u, 0x2Fu, 0xFDu, 0x20u, 0x10u, 0x81u, 0x00u,
                0x00u, 0x17u, 0x32u, 0x32u, 0x10u, 0xB8u, 0x76u, 0x8Eu, 0x01u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x28u, 0xB5u, 0x2Fu, 0xFDu, 0x20u, 0x10u, 0x81u,
                0x00u, 0x00u, 0x7Fu, 0x86u, 0x8Du, 0x07u, 0x10u, 0x2Fu, 0xAEu, 0x54u, 0x60u, 0xA0u,
                0x7Du, 0xE2u, 0xCFu, 0xCFu, 0xCFu, 0x0Fu, 0x28u, 0xB5u, 0x2Fu, 0xFDu, 0x20u, 0x10u,
                0x81u, 0x00u, 0x00u, 0x00u, 0xD2u, 0x53u, 0x47u, 0x51u, 0x9Du, 0x61u, 0x85u, 0x13u,
                0x32u, 0x98u, 0xBAu, 0x98u, 0xBAu, 0x98u, 0xBAu, 0x28u, 0xB5u, 0x2Fu, 0xFDu, 0x20u,
                0x20u, 0x01u, 0x01u, 0x00u, 0x9Bu, 0x92u, 0x66u, 0xB2u, 0x43u, 0x74u, 0xDAu, 0x2Au,
                0x12u, 0x32u, 0x54u, 0x76u, 0x98u, 0xBAu, 0xDCu, 0xFEu, 0x28u, 0xE9u, 0xD0u, 0x12u,
                0xFFu, 0x38u, 0x51u, 0xFEu, 0x13u, 0x32u, 0x54u, 0x76u, 0x98u, 0xBAu, 0xDCu, 0xFEu,
            };
            HostTexture tUastcZstd;
            TEST_ASSERT(LoadKtx2FromMemory(kUastcLdrZstd.data(), kUastcLdrZstd.size(), false,
                                           &tUastcZstd) &&
                            tUastcZstd.width == 8u && tUastcZstd.height == 4u &&
                            tUastcZstd.isSRGB &&
                            tUastcZstd.bcFormat == CompressedTexFormat::kBC7SRGB &&
                            tUastcZstd.bcMips.size() == 4u,
                        "KTX2 non-mode-8 UASTC+Zstd load failed");
            const Vec4f uZ0 = tUastcZstd.FetchLinearTexel(0u, 0u);
            const Vec4f uZ7 = tUastcZstd.FetchLinearTexel(7u, 3u);
            TEST_ASSERT(std::fabs(uZ0.x - SRGBToLinear(20.0f / 255.0f)) < 0.04f &&
                            std::fabs(uZ0.y - SRGBToLinear(220.0f / 255.0f)) < 0.04f &&
                            std::fabs(uZ0.w - 1.0f) < 0.03f &&
                            std::fabs(uZ7.x - SRGBToLinear(230.0f / 255.0f)) < 0.04f &&
                            std::fabs(uZ7.z - SRGBToLinear(190.0f / 255.0f)) < 0.04f &&
                            std::fabs(uZ7.w - (128.0f / 255.0f)) < 0.04f,
                        "KTX2 non-mode-8 UASTC+Zstd BC7SRGB pixel mismatch");

            // Non-4x4-multiple UASTC LDR 3x2 -> rgba8 fallback
            const std::vector<uint8_t> kUastcLdr3x2 = {
                0xABu, 0x4Bu, 0x54u, 0x58u, 0x20u, 0x32u, 0x30u, 0xBBu, 0x0Du, 0x0Au, 0x1Au, 0x0Au,
                0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x03u, 0x00u, 0x00u, 0x00u,
                0x02u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x01u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x68u, 0x00u, 0x00u, 0x00u, 0x2Cu, 0x00u, 0x00u, 0x00u, 0x94u, 0x00u, 0x00u, 0x00u,
                0x2Cu, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0xC0u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x10u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x2Cu, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x02u, 0x00u, 0x28u, 0x00u, 0xA6u, 0x01u, 0x01u, 0x00u,
                0x03u, 0x03u, 0x00u, 0x00u, 0x10u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x7Fu, 0x03u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0xFFu, 0xFFu, 0xFFu, 0xFFu, 0x1Fu, 0x00u, 0x00u, 0x00u, 0x4Bu, 0x54u, 0x58u, 0x77u,
                0x72u, 0x69u, 0x74u, 0x65u, 0x72u, 0x00u, 0x42u, 0x61u, 0x73u, 0x69u, 0x73u, 0x20u,
                0x55u, 0x6Eu, 0x69u, 0x76u, 0x65u, 0x72u, 0x73u, 0x61u, 0x6Cu, 0x20u, 0x32u, 0x2Eu,
                0x30u, 0x30u, 0x00u, 0x00u, 0x04u, 0x00u, 0x00u, 0x00u, 0x7Fu, 0x7Fu, 0x00u, 0x00u,
                0x0Fu, 0x8Au, 0xDFu, 0x06u, 0x3Cu, 0xC2u, 0x45u, 0x9Eu, 0xA1u, 0x26u, 0x9Eu, 0x1Bu,
                0x3Cu, 0x2Eu, 0x2Eu, 0x2Eu,
            };
            HostTexture tUastc3x2;
            TEST_ASSERT(
                LoadKtx2FromMemory(kUastcLdr3x2.data(), kUastcLdr3x2.size(), false, &tUastc3x2) &&
                    tUastc3x2.HasRgba8() && tUastc3x2.bcFormat == CompressedTexFormat::kNone &&
                    tUastc3x2.width == 3u && tUastc3x2.height == 2u,
                "KTX2 non-4x4-multiple UASTC load failed");
            const Vec4f u30 = tUastc3x2.FetchLinearTexel(0u, 0u);
            const Vec4f u32 = tUastc3x2.FetchLinearTexel(2u, 1u);
            TEST_ASSERT(u30.x > 0.85f && u30.y < 0.15f && u32.z > 0.85f &&
                            std::fabs(u32.w - (150.0f / 255.0f)) < 0.05f,
                        "KTX2 non-4x4-multiple UASTC rgba8 pixel mismatch");

            // BasisLZ (ETC1S) 8x4 two-tone RGBA -> BC7
            const std::vector<uint8_t> kEtc1sKtx2 = {
                0xABu, 0x4Bu, 0x54u, 0x58u, 0x20u, 0x32u, 0x30u, 0xBBu, 0x0Du, 0x0Au, 0x1Au, 0x0Au,
                0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x08u, 0x00u, 0x00u, 0x00u,
                0x04u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x01u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u,
                0x68u, 0x00u, 0x00u, 0x00u, 0x3Cu, 0x00u, 0x00u, 0x00u, 0xA4u, 0x00u, 0x00u, 0x00u,
                0x24u, 0x00u, 0x00u, 0x00u, 0xC8u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x90u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x58u, 0x01u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x02u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x3Cu, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x02u, 0x00u, 0x38u, 0x00u, 0xA3u, 0x01u, 0x01u, 0x00u,
                0x03u, 0x03u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x3Fu, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0xFFu, 0xFFu, 0xFFu, 0xFFu, 0x40u, 0x00u, 0x3Fu, 0x0Fu, 0x00u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0x1Fu, 0x00u, 0x00u, 0x00u,
                0x4Bu, 0x54u, 0x58u, 0x77u, 0x72u, 0x69u, 0x74u, 0x65u, 0x72u, 0x00u, 0x42u, 0x61u,
                0x73u, 0x69u, 0x73u, 0x20u, 0x55u, 0x6Eu, 0x69u, 0x76u, 0x65u, 0x72u, 0x73u, 0x61u,
                0x6Cu, 0x20u, 0x32u, 0x2Eu, 0x30u, 0x30u, 0x00u, 0x00u, 0x04u, 0x00u, 0x02u, 0x00u,
                0x32u, 0x00u, 0x00u, 0x00u, 0x09u, 0x00u, 0x00u, 0x00u, 0x2Du, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x01u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u,
                0x19u, 0xC0u, 0x44u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0xB2u, 0x01u, 0x04u,
                0x98u, 0x12u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x82u, 0x2Eu, 0x98u, 0x2Du, 0x78u,
                0x00u, 0x51u, 0x03u, 0x06u, 0x00u, 0x00u, 0x00u, 0x20u, 0x49u, 0x30u, 0x37u, 0x40u,
                0x00u, 0xA6u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x40u, 0xA0u, 0x2Cu, 0xC2u, 0x15u,
                0x9Au, 0x05u, 0xACu, 0xAAu, 0xAAu, 0xAAu, 0x52u, 0x55u, 0x55u, 0x55u, 0x05u, 0x00u,
                0xC1u, 0x44u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0xF2u, 0x5Fu, 0x8Du, 0x00u,
                0x98u, 0x00u, 0x10u, 0x00u, 0x00u, 0x00u, 0x00u, 0x40u, 0x74u, 0x04u, 0x98u, 0x10u,
                0x20u, 0x00u, 0x00u, 0x00u, 0x00u, 0x82u, 0xC8u, 0x29u, 0x05u, 0x00u, 0x13u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x08u, 0x20u, 0x00u, 0x0Au, 0x74u,
            };
            HostTexture tEtc1s;
            TEST_ASSERT(LoadKtx2FromMemory(kEtc1sKtx2.data(), kEtc1sKtx2.size(), false, &tEtc1s) &&
                            tEtc1s.bcFormat == CompressedTexFormat::kBC7 && tEtc1s.width == 8u &&
                            tEtc1s.height == 4u,
                        "KTX2 BasisLZ ETC1S load failed");
            const Vec4f eL = tEtc1s.FetchLinearTexel(1u, 1u);
            const Vec4f eR = tEtc1s.FetchLinearTexel(6u, 2u);
            TEST_ASSERT(std::fabs(eL.x - (230.0f / 255.0f)) < 0.05f && eL.z < 0.25f &&
                            std::fabs(eL.w - 1.0f) < 0.03f &&
                            std::fabs(eR.z - (230.0f / 255.0f)) < 0.05f && eR.x < 0.25f &&
                            std::fabs(eR.w - (128.0f / 255.0f)) < 0.05f,
                        "KTX2 BasisLZ ETC1S BC7 pixel mismatch");

            // UASTC HDR 4x4 (4x4 -> BC6H_UF16, and 3x3 -> rgbaLinear)
            const std::vector<uint8_t> kUastcHdr4x4 = {
                0xABu, 0x4Bu, 0x54u, 0x58u, 0x20u, 0x32u, 0x30u, 0xBBu, 0x0Du, 0x0Au, 0x1Au, 0x0Au,
                0xD0u, 0xCBu, 0x9Bu, 0x3Bu, 0x01u, 0x00u, 0x00u, 0x00u, 0x04u, 0x00u, 0x00u, 0x00u,
                0x04u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x01u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x02u, 0x00u, 0x00u, 0x00u,
                0x68u, 0x00u, 0x00u, 0x00u, 0x2Cu, 0x00u, 0x00u, 0x00u, 0x94u, 0x00u, 0x00u, 0x00u,
                0x48u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0xDCu, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x19u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x10u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x2Cu, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x02u, 0x00u, 0x28u, 0x00u, 0xA7u, 0x01u, 0x01u, 0x00u,
                0x03u, 0x03u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x7Fu, 0x80u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x80u, 0x3Fu, 0x1Fu, 0x00u, 0x00u, 0x00u, 0x4Bu, 0x54u, 0x58u, 0x77u,
                0x72u, 0x69u, 0x74u, 0x65u, 0x72u, 0x00u, 0x42u, 0x61u, 0x73u, 0x69u, 0x73u, 0x20u,
                0x55u, 0x6Eu, 0x69u, 0x76u, 0x65u, 0x72u, 0x73u, 0x61u, 0x6Cu, 0x20u, 0x32u, 0x2Eu,
                0x30u, 0x30u, 0x00u, 0x00u, 0x1Eu, 0x00u, 0x00u, 0x00u, 0x4Cu, 0x44u, 0x52u, 0x55u,
                0x70u, 0x63u, 0x6Fu, 0x6Eu, 0x76u, 0x65u, 0x72u, 0x73u, 0x69u, 0x6Fu, 0x6Eu, 0x53u,
                0x52u, 0x47u, 0x42u, 0x54u, 0x6Fu, 0x4Cu, 0x69u, 0x6Eu, 0x65u, 0x61u, 0x72u, 0x00u,
                0x31u, 0x00u, 0x00u, 0x00u, 0x28u, 0xB5u, 0x2Fu, 0xFDu, 0x20u, 0x10u, 0x81u, 0x00u,
                0x00u, 0xFCu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0x00u, 0x41u, 0x00u,
                0x38u, 0x00u, 0x44u, 0x00u, 0x3Cu,
            };
            HostTexture tUastcHdr;
            TEST_ASSERT(
                LoadKtx2FromMemory(kUastcHdr4x4.data(), kUastcHdr4x4.size(), false, &tUastcHdr) &&
                    tUastcHdr.isHDR && !tUastcHdr.isSRGB &&
                    tUastcHdr.bcFormat == CompressedTexFormat::kBC6H_UF16,
                "KTX2 UASTC HDR 4x4 BC6H load failed");
            const Vec4f h4 = tUastcHdr.FetchLinearTexel(1u, 2u);
            TEST_ASSERT(std::fabs(h4.x - 2.5f) < 0.1f && std::fabs(h4.y - 0.5f) < 0.05f &&
                            std::fabs(h4.z - 4.0f) < 0.15f,
                        "KTX2 UASTC HDR 4x4 BC6H value mismatch");

            const std::vector<uint8_t> kUastcHdr3x3 = {
                0xABu, 0x4Bu, 0x54u, 0x58u, 0x20u, 0x32u, 0x30u, 0xBBu, 0x0Du, 0x0Au, 0x1Au, 0x0Au,
                0xD0u, 0xCBu, 0x9Bu, 0x3Bu, 0x01u, 0x00u, 0x00u, 0x00u, 0x03u, 0x00u, 0x00u, 0x00u,
                0x03u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x01u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x68u, 0x00u, 0x00u, 0x00u, 0x2Cu, 0x00u, 0x00u, 0x00u, 0x94u, 0x00u, 0x00u, 0x00u,
                0x5Cu, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0xF0u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x10u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x2Cu, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u, 0x02u, 0x00u, 0x28u, 0x00u, 0xA7u, 0x01u, 0x01u, 0x00u,
                0x03u, 0x03u, 0x00u, 0x00u, 0x10u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x7Fu, 0x80u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x80u, 0x3Fu, 0x1Fu, 0x00u, 0x00u, 0x00u, 0x4Bu, 0x54u, 0x58u, 0x77u,
                0x72u, 0x69u, 0x74u, 0x65u, 0x72u, 0x00u, 0x42u, 0x61u, 0x73u, 0x69u, 0x73u, 0x20u,
                0x55u, 0x6Eu, 0x69u, 0x76u, 0x65u, 0x72u, 0x73u, 0x61u, 0x6Cu, 0x20u, 0x32u, 0x2Eu,
                0x30u, 0x30u, 0x00u, 0x00u, 0x1Eu, 0x00u, 0x00u, 0x00u, 0x4Cu, 0x44u, 0x52u, 0x55u,
                0x70u, 0x63u, 0x6Fu, 0x6Eu, 0x76u, 0x65u, 0x72u, 0x73u, 0x69u, 0x6Fu, 0x6Eu, 0x53u,
                0x52u, 0x47u, 0x42u, 0x54u, 0x6Fu, 0x4Cu, 0x69u, 0x6Eu, 0x65u, 0x61u, 0x72u, 0x00u,
                0x31u, 0x00u, 0x00u, 0x00u, 0x10u, 0x00u, 0x00u, 0x00u, 0x7Fu, 0x7Fu, 0x7Fu, 0x7Fu,
                0x7Fu, 0x7Fu, 0x7Fu, 0x7Fu, 0x7Fu, 0x7Fu, 0x7Fu, 0x7Fu, 0x7Fu, 0x7Fu, 0x00u, 0x00u,
                0xFCu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0x00u, 0x41u, 0x00u, 0x38u,
                0x00u, 0x44u, 0x00u, 0x3Cu,
            };
            HostTexture tUastcHdr3x3;
            TEST_ASSERT(LoadKtx2FromMemory(kUastcHdr3x3.data(), kUastcHdr3x3.size(), false,
                                           &tUastcHdr3x3) &&
                            tUastcHdr3x3.isHDR && tUastcHdr3x3.HasRgbaLinear() &&
                            tUastcHdr3x3.bcFormat == CompressedTexFormat::kNone,
                        "KTX2 UASTC HDR 3x3 rgbaLinear load failed");
            const Vec4f h3 = tUastcHdr3x3.FetchLinearTexel(1u, 1u);
            TEST_ASSERT(std::fabs(h3.x - 2.5f) < 0.1f && std::fabs(h3.y - 0.5f) < 0.05f &&
                            std::fabs(h3.z - 4.0f) < 0.15f,
                        "KTX2 UASTC HDR 3x3 rgbaLinear value mismatch");
        }

        {
            std::vector<uint8_t> cubeData;
            for (int f = 0; f < 6; ++f) {
                for (int px = 0; px < 4; ++px) {
                    writeF32Le(cubeData, (f == 0) ? 3.0f : 0.0f);
                    writeF32Le(cubeData, (f == 2) ? 2.0f : 0.0f);
                    writeF32Le(cubeData, (f == 4) ? 5.0f : 0.0f);
                    writeF32Le(cubeData, 1.0f);
                }
            }
            auto ktxCube = buildKtx2(109u, 2u, 2u, 0u, 6u, 3u, 0u, {cubeData});
            const std::string ktxCubePath = (tmpDir / "test_p32_cube.ktx2").string();
            TempFileGuard ktxCubeGuard(ktxCubePath);
            {
                std::ofstream ofs(ktxCubePath, std::ios::binary);
                ofs.write(reinterpret_cast<const char*>(ktxCube.data()),
                          static_cast<std::streamsize>(ktxCube.size()));
            }
            HostTexture tCube;
            TEST_ASSERT(LoadKtx2FromFile(ktxCubePath, false, &tCube) && tCube.isCubemap &&
                            tCube.arrayLayers == 6u &&
                            std::fabs(tCube.SampleCubemap({1.0f, 0.0f, 0.0f}).x - 3.0f) < 1e-4f &&
                            std::fabs(tCube.SampleCubemap({0.0f, 0.0f, 1.0f}).z - 5.0f) < 1e-4f,
                        "KTX2 cubemap sampling mismatch");
            HostEnvMap envKtx;
            TEST_ASSERT(LoadEnvMapFromFile(ktxCubePath, &envKtx) && envKtx.width == 8u &&
                            envKtx.height == 4u &&
                            envKtx.rgbaFloat[(1u * 8u + 2u) * 4u + 2u] > 4.0f,
                        "LoadEnvMapFromFile failed for KTX2 cubemap");
        }

        {
            std::vector<uint8_t> badComp(16u, 0xFFu);
            auto ktxBadSuper = buildKtx2(37u, 2u, 2u, 0u, 1u, 9u, 0u, {badComp});
            auto ktxBadZstd = buildKtx2(37u, 2u, 2u, 0u, 1u, 2u, 0u, {badComp});
            std::vector<uint8_t> badUastcZstd(120u, 0u);
            std::memcpy(badUastcZstd.data(), ktxBadZstd.data(), 80u);
            badUastcZstd[12u] = 0u;
            badUastcZstd[44u] = 2u;
            HostTexture tNeg;
            TEST_ASSERT(
                !LoadKtx2FromMemory(ktxBadSuper.data(), ktxBadSuper.size(), false, &tNeg) &&
                    !LoadKtx2FromMemory(ktxBadZstd.data(), ktxBadZstd.size(), false, &tNeg) &&
                    !LoadKtx2FromMemory(badUastcZstd.data(), badUastcZstd.size(), false, &tNeg),
                "Corrupt KTX2 Zstd / unknown supercompression must return false cleanly");
        }
    }

    {
        struct TiffEntrySpec {
            uint16_t tag = 0u;
            uint16_t type = 0u;
            std::vector<uint64_t> vals;
        };
        auto buildTiff = [&](bool bigEndian, bool bigTiff, std::vector<TiffEntrySpec> entries,
                             const std::vector<std::vector<uint8_t>>& blocks, uint16_t offTag,
                             uint16_t cntTag) -> std::vector<uint8_t> {
            auto w16 = [&](std::vector<uint8_t>& b, uint16_t v) {
                if (bigEndian)
                    writeU16Be(b, v);
                else
                    writeU16Le(b, v);
            };
            auto w32 = [&](std::vector<uint8_t>& b, uint32_t v) {
                if (bigEndian)
                    writeU32Be(b, v);
                else
                    writeU32Le(b, v);
            };
            auto w64 = [&](std::vector<uint8_t>& b, uint64_t v) {
                if (bigEndian) {
                    writeU32Be(b, static_cast<uint32_t>(v >> 32u));
                    writeU32Be(b, static_cast<uint32_t>(v & 0xFFFFFFFFull));
                } else {
                    writeU64Le(b, v);
                }
            };

            std::vector<uint8_t> tiff;
            if (bigEndian) {
                tiff.push_back('M');
                tiff.push_back('M');
            } else {
                tiff.push_back('I');
                tiff.push_back('I');
            }
            w16(tiff, bigTiff ? 43u : 42u);
            if (bigTiff) {
                w16(tiff, 8u);
                w16(tiff, 0u);
                w64(tiff, 16u);
            } else {
                w32(tiff, 8u);
            }

            std::vector<uint64_t> blkOffsets;
            std::vector<uint64_t> blkCounts;
            const size_t ifdStart = tiff.size();
            const size_t entrySz = bigTiff ? 20u : 12u;
            const size_t totalEntries = entries.size() + 2u;
            const size_t ifdSize =
                (bigTiff ? 8u : 2u) + totalEntries * entrySz + (bigTiff ? 8u : 4u);
            tiff.resize(ifdStart + ifdSize, 0u);

            for (const auto& blk : blocks) {
                blkOffsets.push_back(tiff.size());
                blkCounts.push_back(blk.size());
                tiff.insert(tiff.end(), blk.begin(), blk.end());
            }
            entries.push_back({offTag, bigTiff ? uint16_t(16u) : uint16_t(4u), blkOffsets});
            entries.push_back({cntTag, bigTiff ? uint16_t(16u) : uint16_t(4u), blkCounts});
            std::sort(entries.begin(), entries.end(),
                      [](const TiffEntrySpec& a, const TiffEntrySpec& b) { return a.tag < b.tag; });

            std::vector<uint8_t> ifdBuf;
            if (bigTiff)
                w64(ifdBuf, entries.size());
            else
                w16(ifdBuf, static_cast<uint16_t>(entries.size()));

            const size_t inlineCap = bigTiff ? 8u : 4u;
            for (const auto& e : entries) {
                w16(ifdBuf, e.tag);
                w16(ifdBuf, e.type);
                if (bigTiff)
                    w64(ifdBuf, e.vals.size());
                else
                    w32(ifdBuf, static_cast<uint32_t>(e.vals.size()));

                const size_t elemSz = (e.type == 3u) ? 2u : (e.type == 4u) ? 4u : 8u;
                std::vector<uint8_t> valBytes;
                for (uint64_t v : e.vals) {
                    if (elemSz == 2u)
                        w16(valBytes, static_cast<uint16_t>(v));
                    else if (elemSz == 4u)
                        w32(valBytes, static_cast<uint32_t>(v));
                    else
                        w64(valBytes, v);
                }
                if (valBytes.size() <= inlineCap) {
                    valBytes.resize(inlineCap, 0u);
                    ifdBuf.insert(ifdBuf.end(), valBytes.begin(), valBytes.end());
                } else {
                    const uint64_t extOff = tiff.size();
                    tiff.insert(tiff.end(), valBytes.begin(), valBytes.end());
                    if (bigTiff)
                        w64(ifdBuf, extOff);
                    else
                        w32(ifdBuf, static_cast<uint32_t>(extOff));
                }
            }
            if (bigTiff)
                w64(ifdBuf, 0u);
            else
                w32(ifdBuf, 0u);
            std::memcpy(tiff.data() + ifdStart, ifdBuf.data(), ifdBuf.size());
            return tiff;
        };

        {
            std::vector<uint8_t> pb = {3u, 10u, 20u, 30u, 255u, static_cast<uint8_t>(-7), 170u};
            auto tiffPb = buildTiff(false, false,
                                    {{256u, 4u, {3u}},
                                     {257u, 4u, {1u}},
                                     {258u, 3u, {8u, 8u, 8u, 8u}},
                                     {259u, 3u, {32773u}},
                                     {262u, 3u, {2u}},
                                     {277u, 3u, {4u}},
                                     {278u, 4u, {1u}}},
                                    {pb}, 273u, 279u);
            HostTexture tPb;
            TEST_ASSERT(LoadTiffFromMemory(tiffPb.data(), tiffPb.size(), false, &tPb) &&
                            std::fabs(tPb.FetchLinearTexel(0u, 0u).x - (10.0f / 255.0f)) < 1e-4f &&
                            std::fabs(tPb.FetchLinearTexel(2u, 0u).y - (170.0f / 255.0f)) < 1e-4f,
                        "TIFF PackBits decode mismatch");
        }

        {
            const uint32_t w = 16u;
            const uint32_t h = 16u;
            std::vector<uint8_t> raw(w * h * 4u);
            std::vector<uint8_t> diff(w * h * 4u);
            for (uint32_t y = 0u; y < h; ++y) {
                for (uint32_t x = 0u; x < w; ++x) {
                    const size_t i = (static_cast<size_t>(y) * w + x) * 4u;
                    raw[i + 0u] = static_cast<uint8_t>((x * 13u + y * 7u) & 0xFFu);
                    raw[i + 1u] = static_cast<uint8_t>((x * 5u + y * 19u) & 0xFFu);
                    raw[i + 2u] = static_cast<uint8_t>((255u - x * 9u) & 0xFFu);
                    raw[i + 3u] = 255u;
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        diff[i + c] = (x == 0u)
                                          ? raw[i + c]
                                          : static_cast<uint8_t>(raw[i + c] - raw[i - 4u + c]);
                    }
                }
            }
            std::vector<uint8_t> lzw;
            uint32_t acc = 0u;
            int bits = 0;
            auto putCode = [&](uint32_t code, int widthBits) {
                acc = (acc << static_cast<uint32_t>(widthBits)) | code;
                bits += widthBits;
                while (bits >= 8) {
                    bits -= 8;
                    lzw.push_back(
                        static_cast<uint8_t>((acc >> static_cast<uint32_t>(bits)) & 0xFFu));
                }
            };
            putCode(256u, 9);
            int cb = 9;
            uint32_t nxt = 258u;
            for (size_t i = 0u; i < diff.size(); ++i) {
                putCode(diff[i], cb);
                if (i > 0u) {
                    ++nxt;
                    if (nxt == 511u || nxt == 1023u || nxt == 2047u) ++cb;
                    if (nxt >= 4094u) {
                        putCode(256u, cb);
                        cb = 9;
                        nxt = 258u;
                    }
                }
            }
            putCode(257u, cb);
            if (bits > 0) lzw.push_back(static_cast<uint8_t>((acc << (8 - bits)) & 0xFFu));

            auto tiffLzw = buildTiff(false, false,
                                     {{256u, 4u, {w}},
                                      {257u, 4u, {h}},
                                      {258u, 3u, {8u, 8u, 8u, 8u}},
                                      {259u, 3u, {5u}},
                                      {262u, 3u, {2u}},
                                      {277u, 3u, {4u}},
                                      {278u, 4u, {h}},
                                      {317u, 3u, {2u}}},
                                     {lzw}, 273u, 279u);
            HostTexture tLzw;
            TEST_ASSERT(LoadTiffFromMemory(tiffLzw.data(), tiffLzw.size(), false, &tLzw) &&
                            tLzw.rgba8 == raw,
                        "TIFF LZW + Predictor 2 mismatch");
        }

        {
            const uint16_t raw16[4] = {1000u, 2000u, 1500u, 65000u};
            const uint16_t diff16[4] = {raw16[0], raw16[1],
                                        static_cast<uint16_t>(raw16[2] - raw16[0]),
                                        static_cast<uint16_t>(raw16[3] - raw16[1])};
            std::vector<uint8_t> beDiff;
            for (uint16_t v : diff16)
                writeU16Be(beDiff, v);
            auto tiff16 = buildTiff(true, false,
                                    {{256u, 4u, {2u}},
                                     {257u, 4u, {1u}},
                                     {258u, 3u, {16u, 16u}},
                                     {259u, 3u, {8u}},
                                     {262u, 3u, {1u}},
                                     {277u, 3u, {2u}},
                                     {278u, 4u, {1u}},
                                     {317u, 3u, {2u}},
                                     {339u, 3u, {1u, 1u}}},
                                    {zlibCompress(beDiff)}, 273u, 279u);
            HostTexture t16;
            TEST_ASSERT(
                LoadTiffFromMemory(tiff16.data(), tiff16.size(), false, &t16) &&
                    std::fabs(t16.FetchLinearTexel(1u, 0u).x - (1500.0f / 65535.0f)) < 1e-5f &&
                    std::fabs(t16.FetchLinearTexel(1u, 0u).w - (65000.0f / 65535.0f)) < 1e-5f,
                "Big-Endian 16-bit Deflate Predictor 2 TIFF mismatch");
        }

        {
            const float vals[2] = {-1.25f, 3.75f};
            uint8_t beBytes[8]{};
            for (int i = 0; i < 2; ++i) {
                uint32_t u = 0u;
                std::memcpy(&u, &vals[i], 4u);
                beBytes[i * 4 + 0] = static_cast<uint8_t>((u >> 24u) & 0xFFu);
                beBytes[i * 4 + 1] = static_cast<uint8_t>((u >> 16u) & 0xFFu);
                beBytes[i * 4 + 2] = static_cast<uint8_t>((u >> 8u) & 0xFFu);
                beBytes[i * 4 + 3] = static_cast<uint8_t>(u & 0xFFu);
            }
            std::vector<uint8_t> shuf(8u);
            for (int b = 0; b < 4; ++b) {
                shuf[b * 2 + 0] = beBytes[0 * 4 + b];
                shuf[b * 2 + 1] = beBytes[1 * 4 + b];
            }
            std::vector<uint8_t> pred3 = shuf;
            for (size_t i = 1u; i < 8u; ++i) {
                pred3[i] = static_cast<uint8_t>(shuf[i] - shuf[i - 1u]);
            }
            auto bigTiff = buildTiff(false, true,
                                     {{256u, 4u, {2u}},
                                      {257u, 4u, {1u}},
                                      {258u, 3u, {32u}},
                                      {259u, 3u, {8u}},
                                      {262u, 3u, {1u}},
                                      {277u, 3u, {1u}},
                                      {278u, 4u, {1u}},
                                      {317u, 3u, {3u}},
                                      {339u, 3u, {3u}}},
                                     {zlibCompress(pred3)}, 273u, 279u);
            HostTexture tBig;
            TEST_ASSERT(LoadTiffFromMemory(bigTiff.data(), bigTiff.size(), false, &tBig) &&
                            tBig.isHDR &&
                            std::fabs(tBig.FetchLinearTexel(0u, 0u).x - (-1.25f)) < 1e-5f &&
                            std::fabs(tBig.FetchLinearTexel(1u, 0u).x - 3.75f) < 1e-5f,
                        "BigTIFF float32 Deflate Predictor 3 mismatch");
        }

        {
            auto makeTile = [&](uint16_t fp16Val) {
                std::vector<uint8_t> tile;
                for (int i = 0; i < 16; ++i)
                    writeU16Le(tile, fp16Val);
                return zlibCompress(tile);
            };
            std::vector<std::vector<uint8_t>> tiles = {
                makeTile(FloatToHalf(1.0f)),
                makeTile(FloatToHalf(2.0f)),
                makeTile(FloatToHalf(3.0f)),
                makeTile(FloatToHalf(4.0f)),
            };
            auto tiledTiff = buildTiff(false, false,
                                       {{256u, 4u, {5u}},
                                        {257u, 4u, {5u}},
                                        {258u, 3u, {16u}},
                                        {259u, 3u, {8u}},
                                        {262u, 3u, {1u}},
                                        {277u, 3u, {1u}},
                                        {322u, 4u, {4u}},
                                        {323u, 4u, {4u}},
                                        {339u, 3u, {3u}}},
                                       tiles, 324u, 325u);
            HostTexture tTiled;
            TEST_ASSERT(LoadTiffFromMemory(tiledTiff.data(), tiledTiff.size(), false, &tTiled) &&
                            tTiled.isHDR &&
                            std::fabs(tTiled.FetchLinearTexel(0u, 0u).x - 1.0f) < 1e-4f &&
                            std::fabs(tTiled.FetchLinearTexel(4u, 0u).x - 2.0f) < 1e-4f &&
                            std::fabs(tTiled.FetchLinearTexel(0u, 4u).x - 3.0f) < 1e-4f &&
                            std::fabs(tTiled.FetchLinearTexel(4u, 4u).x - 4.0f) < 1e-4f,
                        "Tiled FP16 Deflate TIFF decode mismatch");

            auto badTileWrap = buildTiff(false, false,
                                         {{256u, 4u, {4u}},
                                          {257u, 4u, {4u}},
                                          {258u, 3u, {8u, 8u, 8u, 8u}},
                                          {259u, 3u, {1u}},
                                          {262u, 3u, {2u}},
                                          {277u, 3u, {4u}},
                                          {322u, 4u, {0x10000001u}},
                                          {323u, 4u, {16u}}},
                                         {std::vector<uint8_t>(64u, 0u)}, 324u, 325u);
            auto badTileHuge = buildTiff(false, false,
                                         {{256u, 4u, {4u}},
                                          {257u, 4u, {4u}},
                                          {258u, 3u, {8u}},
                                          {259u, 3u, {1u}},
                                          {262u, 3u, {1u}},
                                          {277u, 3u, {1u}},
                                          {322u, 4u, {65536u}},
                                          {323u, 4u, {65536u}}},
                                         {std::vector<uint8_t>(64u, 0u)}, 324u, 325u);
            HostTexture badTiledOut;
            TEST_ASSERT(
                !LoadTiffFromMemory(badTileWrap.data(), badTileWrap.size(), false, &badTiledOut) &&
                    !LoadTiffFromMemory(badTileHuge.data(), badTileHuge.size(), false,
                                        &badTiledOut),
                "Overflow/oversized tiled TIFF must return false cleanly");
        }
    }

    {
        {
            const std::vector<uint8_t> losslessVp8lRgba = {
                0x52u, 0x49u, 0x46u, 0x46u, 0x44u, 0x00u, 0x00u, 0x00u, 0x57u, 0x45u, 0x42u,
                0x50u, 0x56u, 0x50u, 0x38u, 0x4Cu, 0x38u, 0x00u, 0x00u, 0x00u, 0x2Fu, 0x07u,
                0x40u, 0x00u, 0x10u, 0x5Fu, 0x20u, 0x16u, 0x4Cu, 0x71u, 0xF7u, 0x48u, 0x1Au,
                0x19u, 0x81u, 0x40u, 0x8Au, 0x87u, 0x08u, 0x67u, 0x02u, 0x49u, 0x1Bu, 0x5Bu,
                0x3Du, 0xDEu, 0x79u, 0xBBu, 0xC7u, 0x8Au, 0x7Fu, 0x10u, 0x50u, 0xD2u, 0x20u,
                0x55u, 0xD2u, 0x20u, 0x15u, 0x04u, 0x01u, 0x24u, 0x0Au, 0xB1u, 0xE4u, 0xB4u,
                0xC1u, 0x52u, 0x1Bu, 0x8Cu, 0x1Au, 0xD1u, 0xFFu, 0xC0u, 0x1Eu, 0x33u,
            };
            HostTexture tVp8l;
            TEST_ASSERT(LoadWebpFromMemory(losslessVp8lRgba.data(), losslessVp8lRgba.size(), false,
                                           &tVp8l) &&
                            tVp8l.width == 8u && tVp8l.height == 2u && !tVp8l.isSRGB &&
                            !tVp8l.isHDR && tVp8l.HasRgba8(),
                        "WebP lossless VP8L RGBA load failed");
            TEST_ASSERT(
                tVp8l.rgba8[0] == 50u && tVp8l.rgba8[1] == 40u && tVp8l.rgba8[2] == 60u &&
                    tVp8l.rgba8[3] == 200u && tVp8l.rgba8[12] == 100u && tVp8l.rgba8[13] == 70u &&
                    tVp8l.rgba8[14] == 120u && tVp8l.rgba8[15] == 200u && tVp8l.rgba8[60] == 200u &&
                    tVp8l.rgba8[61] == 110u && tVp8l.rgba8[62] == 200u && tVp8l.rgba8[63] == 128u,
                "WebP lossless VP8L RGBA pixel/alpha mismatch");
        }

        {
            const std::vector<uint8_t> lossyVp8 = {
                0x52u, 0x49u, 0x46u, 0x46u, 0x5Cu, 0x00u, 0x00u, 0x00u, 0x57u, 0x45u, 0x42u, 0x50u,
                0x56u, 0x50u, 0x38u, 0x20u, 0x50u, 0x00u, 0x00u, 0x00u, 0x70u, 0x03u, 0x00u, 0x9Du,
                0x01u, 0x2Au, 0x08u, 0x00u, 0x08u, 0x00u, 0x00u, 0x80u, 0x08u, 0x25u, 0xA8u, 0x02u,
                0x74u, 0xBAu, 0x01u, 0xF8u, 0x01u, 0xFAu, 0x81u, 0x4Au, 0x03u, 0xF0u, 0x02u, 0xBBu,
                0xFFu, 0x70u, 0x00u, 0x11u, 0x81u, 0xDCu, 0xACu, 0xC0u, 0x00u, 0xFEu, 0xFEu, 0x88u,
                0xCFu, 0xFEu, 0x68u, 0x35u, 0x7Fu, 0xF8u, 0x1Fu, 0x55u, 0xBEu, 0x07u, 0x4Cu, 0xFBu,
                0xC5u, 0xE7u, 0x11u, 0x70u, 0xD1u, 0xFFu, 0xFEu, 0xECu, 0x0Bu, 0xFFu, 0xC9u, 0xFCu,
                0xEAu, 0xE0u, 0x00u, 0x73u, 0x7Fu, 0x01u, 0x90u, 0x90u, 0x7Du, 0xE4u, 0x7Au, 0xFFu,
                0xC2u, 0x60u, 0x00u, 0x00u,
            };
            HostTexture tLossy;
            TEST_ASSERT(LoadWebpFromMemory(lossyVp8.data(), lossyVp8.size(), true, &tLossy) &&
                            tLossy.width == 8u && tLossy.height == 8u && tLossy.isSRGB &&
                            !tLossy.isHDR && tLossy.HasRgba8(),
                        "Lossy VP8 WebP load failed");
            const Vec4f vp8L = tLossy.FetchLinearTexel(1u, 1u);
            const Vec4f vp8R = tLossy.FetchLinearTexel(6u, 6u);
            TEST_ASSERT(std::fabs(vp8L.x - SRGBToLinear(220.0f / 255.0f)) < 0.05f &&
                            std::fabs(vp8L.y - SRGBToLinear(30.0f / 255.0f)) < 0.05f &&
                            std::fabs(vp8R.z - SRGBToLinear(220.0f / 255.0f)) < 0.05f &&
                            std::fabs(vp8R.w - 1.0f) < 1e-4f,
                        "Lossy VP8 WebP pixel mismatch");

            const std::vector<uint8_t> lossyVp8xAlph = {
                0x52u, 0x49u, 0x46u, 0x46u, 0x82u, 0x00u, 0x00u, 0x00u, 0x57u, 0x45u, 0x42u, 0x50u,
                0x56u, 0x50u, 0x38u, 0x58u, 0x0Au, 0x00u, 0x00u, 0x00u, 0x10u, 0x00u, 0x00u, 0x00u,
                0x07u, 0x00u, 0x00u, 0x07u, 0x00u, 0x00u, 0x41u, 0x4Cu, 0x50u, 0x48u, 0x0Cu, 0x00u,
                0x00u, 0x00u, 0x01u, 0x0Fu, 0x70u, 0x32u, 0xBCu, 0x88u, 0x08u, 0x51u, 0xF8u, 0x88u,
                0xFEu, 0x07u, 0x56u, 0x50u, 0x38u, 0x20u, 0x50u, 0x00u, 0x00u, 0x00u, 0x30u, 0x03u,
                0x00u, 0x9Du, 0x01u, 0x2Au, 0x08u, 0x00u, 0x08u, 0x00u, 0x00u, 0x80u, 0x08u, 0x25u,
                0xA8u, 0x02u, 0x74u, 0xBAu, 0x01u, 0xF8u, 0x01u, 0xF8u, 0x01u, 0x4Au, 0x02u, 0xAFu,
                0xFFu, 0x70u, 0x00u, 0x11u, 0x81u, 0xDCu, 0xACu, 0xC0u, 0x00u, 0xFEu, 0xAFu, 0x9Fu,
                0xFFu, 0x41u, 0x20u, 0xC9u, 0xFFu, 0xF3u, 0xC4u, 0xFDu, 0xBCu, 0xA5u, 0x23u, 0xFBu,
                0xDAu, 0x3Fu, 0xE7u, 0x89u, 0xFBu, 0x79u, 0x4Au, 0x47u, 0xFFu, 0x7Bu, 0x47u, 0xFFu,
                0xDEu, 0x07u, 0xFBu, 0x37u, 0x12u, 0x1Fu, 0x65u, 0x49u, 0xAFu, 0xFBu, 0x37u, 0x12u,
                0x1Fu, 0x7Fu, 0xC7u, 0xC0u, 0x00u, 0x00u,
            };
            HostTexture tLossyAlpha;
            TEST_ASSERT(LoadWebpFromMemory(lossyVp8xAlph.data(), lossyVp8xAlph.size(), false,
                                           &tLossyAlpha) &&
                            tLossyAlpha.width == 8u && tLossyAlpha.height == 8u &&
                            !tLossyAlpha.isSRGB && !tLossyAlpha.isHDR && tLossyAlpha.HasRgba8(),
                        "Lossy VP8X+ALPH+VP8 WebP load failed");
            const Vec4f vaL = tLossyAlpha.FetchLinearTexel(1u, 1u);
            const Vec4f vaR = tLossyAlpha.FetchLinearTexel(6u, 6u);
            TEST_ASSERT(std::fabs(vaL.y - (210.0f / 255.0f)) < 0.05f &&
                            std::fabs(vaL.w - (100.0f / 255.0f)) < 0.02f &&
                            std::fabs(vaR.x - (220.0f / 255.0f)) < 0.05f &&
                            std::fabs(vaR.y - (200.0f / 255.0f)) < 0.05f &&
                            std::fabs(vaR.w - (220.0f / 255.0f)) < 0.02f,
                        "Lossy VP8X+ALPH+VP8 WebP pixel/alpha mismatch");
        }
    }

    {
        HostTexture t;
        t.width = 2u;
        t.height = 1u;
        t.rLinear = {0.2f, 0.8f};
        t.wrap = TextureWrap::kMirror;
        t.filter = TextureFilter::kLinear;
        const float sMirPos = t.SampleBilinear({1.25f, 0.5f}).x;
        const float sMirNeg = t.SampleBilinear({-0.25f, 0.5f}).x;
        TEST_ASSERT(std::fabs(sMirPos - 0.8f) < 1e-4f && std::fabs(sMirNeg - 0.2f) < 1e-4f,
                    "TextureWrap::kMirror sampling mismatch");

        t.wrap = TextureWrap::kClamp;
        t.filter = TextureFilter::kPoint;
        const float sPt = t.SampleBilinear({0.45f, 0.5f}).x;
        t.filter = TextureFilter::kLinear;
        const float sLin = t.SampleBilinear({0.45f, 0.5f}).x;
        TEST_ASSERT(std::fabs(sPt - 0.2f) < 1e-4f && std::fabs(sLin - 0.44f) < 1e-4f,
                    "TextureFilter::kPoint vs kLinear sampling mismatch");

        const std::string cachePath = (tmpDir / "test_p32_cache_filt.png").string();
        TempFileGuard cacheGuard(cachePath);
        const uint8_t px[4] = {100u, 150u, 200u, 255u};
        TEST_ASSERT(SavePNG(cachePath, 1u, 1u, px), "SavePNG failed for filter cache test");
        SceneTextureCache cache;
        std::vector<HostTexture> textures;
        const int32_t idLin = cache.LoadFromFile(cachePath, true, &textures, TextureWrap::kMirror,
                                                 TextureWrap::kSameAsU, TextureFilter::kLinear);
        const int32_t idPt = cache.LoadFromFile(cachePath, true, &textures, TextureWrap::kMirror,
                                                TextureWrap::kSameAsU, TextureFilter::kPoint);
        const int32_t idPtDup = cache.LoadFromFile(cachePath, true, &textures, TextureWrap::kMirror,
                                                   TextureWrap::kSameAsU, TextureFilter::kPoint);
        TEST_ASSERT(idLin >= 0 && idPt >= 0 && idLin != idPt && idPt == idPtDup &&
                        textures[idPt].filter == TextureFilter::kPoint &&
                        textures[idPt].wrap == TextureWrap::kMirror,
                    "SceneTextureCache failed filter/wrap deduplication");
    }

    {
        HostTexture badTex;
        const uint8_t truncDds[130] = {'D', 'D', 'S', ' '};
        const uint8_t truncKtx[70] = {0xABu, 0x4Bu, 0x54u, 0x58u, 0x20u, 0x32u,
                                      0x30u, 0xBBu, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
        const uint8_t badTiff[12] = {'I', 'I', 42u, 0u, 0xFFu, 0xFFu, 0xFFu, 0x7Fu};
        const uint8_t badWebp[16] = {'R', 'I', 'F', 'F', 8u,  0u,  0u,  0u,
                                     'W', 'E', 'B', 'P', 'X', 'Y', 'Z', ' '};
        const uint8_t truncVp8Webp[18] = {'R', 'I', 'F', 'F', 10u, 0u,  0u,  0u,    'W',
                                          'E', 'B', 'P', 'V', 'P', '8', ' ', 0x06u, 0x00u};
        TEST_ASSERT(!LoadTextureFromMemory(nullptr, 0u, false, &badTex) &&
                        !LoadDdsFromMemory(truncDds, sizeof(truncDds), false, &badTex) &&
                        !LoadKtx2FromMemory(truncKtx, sizeof(truncKtx), false, &badTex) &&
                        !LoadTiffFromMemory(badTiff, sizeof(badTiff), false, &badTex) &&
                        !LoadWebpFromMemory(badWebp, sizeof(badWebp), false, &badTex) &&
                        !LoadWebpFromMemory(truncVp8Webp, sizeof(truncVp8Webp), false, &badTex),
                    "Malformed/truncated texture headers must return false cleanly");
    }

    std::printf("[PASS] TestP32TextureFormatsAndDdsHost\n");
    return true;
}

} // namespace pbrt_tests
