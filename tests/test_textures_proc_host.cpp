#include "test_harness.hpp"

#include "accel/bvh_cache.hpp"
#include "accel/bvh_common.cuh"
#include "accel/cwbvh_traversal.cuh"
#include "camera/lens_system.hpp"
#include "camera/realistic_camera.cuh"
#include "color/color_spaces.cuh"
#include "core/arena.hpp"
#include "core/interval.cuh"
#include "core/math.cuh"
#include "core/quaternion.cuh"
#include "core/ray_differential.cuh"
#include "display/image_io.hpp"
#include "gpu/caustics_sms.cuh"
#include "gpu/lpe.hpp"
#include "gpu/path_guiding.cuh"
#include "gpu/sppm.cuh"
#include "gpu/wavefront_queues.cuh"
#include "lights/env_map.hpp"
#include "lights/ies_loader.hpp"
#include "lights/light_bvh.cuh"
#include "lights/light_eval.cuh"
#include "lights/physical_sky.hpp"
#include "materials/bsdf_eval.cuh"
#include "materials/material.cuh"
#include "materials/medium_stack.cuh"
#include "materials/thin_film.cuh"
#include "media/equiangular.cuh"
#include "media/phase.cuh"
#include "media/volume_grid.hpp"
#include "sampling/pixel_filter.cuh"
#include "sampling/sampler.cuh"
#include "scene/animation.hpp"
#include "scene/builtin_scenes.hpp"
#include "scene/dds_loader.hpp"
#include "scene/image_formats.hpp"
#include "scene/loaders/gltf_loader.hpp"
#include "scene/loaders/mtlx_loader.hpp"
#include "scene/loaders/obj_loader.hpp"
#include "scene/loaders/pbrt_loader.hpp"
#include "scene/loaders/ply_loader.hpp"
#include "scene/loaders/usd_loader.hpp"
#include "scene/procedural_graph.hpp"
#include "scene/procedural_shader.cuh"
#include "scene/scene_geometry.hpp"
#include "scene/scene_loader.hpp"
#include "scene/subdiv_displace.hpp"
#include "spectral/rgb2spec_lut.cuh"
#include "spectral/spectral_bsdf.cuh"
#include "spectral/spectrum.cuh"

#include <blosc.h>
#include <miniz.h>
#include <nanovdb/NanoVDB.h>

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
    using namespace pbrt;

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
        const std::string hdrPath = PBRT_SOURCE_DIR "/assets/samples/studio.hdr";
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

bool TestP32ProceduralGraphHost() {
    std::printf("[TEST] TestP32ProceduralGraphHost\n");

    auto pushMatBinding = [](SceneData* sd, uint32_t matId, ProceduralChannel ch, int32_t nodeId) {
        HostProceduralMaterialBinding b;
        b.matId = matId;
        b.albedoReplace = true;
        b.channelNode[static_cast<size_t>(ch)] = nodeId;
        sd->proceduralBindings.push_back(b);
    };

    {
        SceneData sd;
        sd.materials.push_back(MakeMatteMaterial(Vec3f(1.0f)));
        sd.materials.back().flags |= kMatFlagProcedural;

        GpuProceduralNode c0{};
        c0.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        c0.colorA = Vec3f(0.2f, 0.3f, 0.4f);
        c0.param0 = 1.0f;
        int32_t prev = static_cast<int32_t>(sd.proceduralNodes.size());
        sd.proceduralNodes.push_back(c0);

        Vec3f expected(0.2f, 0.3f, 0.4f);
        for (int i = 0; i < 14; ++i) {
            GpuProceduralNode m{};
            m.type = static_cast<uint32_t>(ProceduralNodeType::kMath);
            m.inputA = prev;
            if ((i & 1) == 0) {
                m.mode = 0u;
                m.colorB = Vec3f(0.05f, 0.02f, 0.01f);
                expected = expected + m.colorB;
            } else {
                m.mode = 1u;
                m.colorB = Vec3f(1.05f, 1.02f, 1.03f);
                expected = expected * m.colorB;
            }
            prev = static_cast<int32_t>(sd.proceduralNodes.size());
            sd.proceduralNodes.push_back(m);
        }
        pushMatBinding(&sd, 0u, ProceduralChannel::kAlbedo, prev);

        CompiledProceduralGraphs compiled;
        std::string err;
        TEST_ASSERT(CompileProceduralSceneGraphs(sd, &compiled, &err),
                    "15-node chain compilation failed");
        TEST_ASSERT(compiled.graphs.size() == 1u && compiled.graphs[0].opCount == 15u &&
                        compiled.graphs[0].liveRegCount <= 4u,
                    "15-node linear chain failed register reuse bound (liveRegCount <= 4)");

        ProceduralEvalHostContext ctx{};
        Vec4f outV;
        TEST_ASSERT(EvalHostProceduralChannel(compiled, sd.textures, 0u, ProceduralChannel::kAlbedo,
                                              ctx, &outV),
                    "EvalHostProceduralChannel failed on 15-node chain");
        TEST_ASSERT(std::fabs(outV.x - expected.x) < 1e-4f &&
                        std::fabs(outV.y - expected.y) < 1e-4f &&
                        std::fabs(outV.z - expected.z) < 1e-4f,
                    "15-node chain output mismatch vs reference");
    }

    {
        SceneData sd;
        sd.materials.push_back(MakeMatteMaterial(Vec3f(1.0f)));
        sd.materials.back().flags |= kMatFlagProcedural;

        GpuProceduralNode coord{};
        coord.type = static_cast<uint32_t>(ProceduralNodeType::kCoord);
        coord.mode = 0u;
        sd.proceduralNodes.push_back(coord);

        GpuProceduralNode nA{};
        nA.type = static_cast<uint32_t>(ProceduralNodeType::kPerlin3D);
        nA.inputA = 0;
        nA.scale = 2.0f;
        nA.colorA = Vec3f(0.1f, 0.2f, 0.8f);
        nA.colorB = Vec3f(0.9f, 0.7f, 0.1f);
        sd.proceduralNodes.push_back(nA);

        GpuProceduralNode nB{};
        nB.type = static_cast<uint32_t>(ProceduralNodeType::kSimplex3D);
        nB.inputA = 0;
        nB.scale = 3.0f;
        nB.colorA = Vec3f(0.2f, 0.8f, 0.3f);
        nB.colorB = Vec3f(0.8f, 0.2f, 0.7f);
        sd.proceduralNodes.push_back(nB);

        int32_t left = 1;
        int32_t right = 2;
        for (int lvl = 0; lvl < 11; ++lvl) {
            GpuProceduralNode mixL{};
            mixL.type = static_cast<uint32_t>(ProceduralNodeType::kMix);
            mixL.inputA = left;
            mixL.inputB = right;
            mixL.param0 = 0.25f;
            mixL.mode = 0u;
            int32_t nextL = static_cast<int32_t>(sd.proceduralNodes.size());
            sd.proceduralNodes.push_back(mixL);

            GpuProceduralNode mixR{};
            mixR.type = static_cast<uint32_t>(ProceduralNodeType::kMath);
            mixR.inputA = right;
            mixR.inputB = left;
            mixR.mode = 0u;
            int32_t nextR = static_cast<int32_t>(sd.proceduralNodes.size());
            sd.proceduralNodes.push_back(mixR);

            left = nextL;
            right = nextR;
        }
        GpuProceduralNode root{};
        root.type = static_cast<uint32_t>(ProceduralNodeType::kMix);
        root.inputA = left;
        root.inputB = right;
        root.inputC = 1;
        int32_t rootId = static_cast<int32_t>(sd.proceduralNodes.size());
        sd.proceduralNodes.push_back(root);
        pushMatBinding(&sd, 0u, ProceduralChannel::kAlbedo, rootId);

        CompiledProceduralGraphs compiled;
        std::string err;
        TEST_ASSERT(CompileProceduralSceneGraphs(sd, &compiled, &err),
                    "Depth-13 diamond DAG compilation failed");
        ProceduralEvalHostContext ctx{};
        ctx.pref = Point3f(0.35f, -0.7f, 1.25f);
        Vec4f outV;
        TEST_ASSERT(EvalHostProceduralChannel(compiled, sd.textures, 0u, ProceduralChannel::kAlbedo,
                                              ctx, &outV) &&
                        IsFinite(Vec3f(outV.x, outV.y, outV.z)),
                    "Depth-13 diamond DAG produced non-finite output");

        SceneData wideSd;
        wideSd.materials.push_back(MakeMatteMaterial(Vec3f(1.0f)));
        wideSd.materials.back().flags |= kMatFlagProcedural;
        std::vector<int32_t> chain(10);
        GpuProceduralNode s0{};
        s0.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        s0.colorA = Vec3f(0.05f);
        chain[0] = static_cast<int32_t>(wideSd.proceduralNodes.size());
        wideSd.proceduralNodes.push_back(s0);
        for (size_t k = 1u; k < 10u; ++k) {
            GpuProceduralNode sk{};
            sk.type = static_cast<uint32_t>(ProceduralNodeType::kMath);
            sk.inputA = chain[k - 1u];
            sk.colorB = Vec3f(0.05f);
            sk.mode = 0u;
            chain[k] = static_cast<int32_t>(wideSd.proceduralNodes.size());
            wideSd.proceduralNodes.push_back(sk);
        }
        int32_t cur = chain[9];
        float wideExpected = 0.50f;
        for (size_t k = 0u; k < 10u; ++k) {
            GpuProceduralNode rk{};
            rk.type = static_cast<uint32_t>(ProceduralNodeType::kMath);
            rk.inputA = cur;
            rk.inputB = chain[k];
            rk.mode = 0u;
            cur = static_cast<int32_t>(wideSd.proceduralNodes.size());
            wideSd.proceduralNodes.push_back(rk);
            wideExpected += 0.05f * static_cast<float>(k + 1u);
        }
        pushMatBinding(&wideSd, 0u, ProceduralChannel::kAlbedo, cur);
        CompiledProceduralGraphs wideComp;
        TEST_ASSERT(CompileProceduralSceneGraphs(wideSd, &wideComp, &err) &&
                        wideComp.maxLiveRegs > 8u,
                    "Wide DAG did not trigger >8 live register allocation");
        Vec4f wideOut;
        TEST_ASSERT(EvalHostProceduralChannel(wideComp, wideSd.textures, 0u,
                                              ProceduralChannel::kAlbedo, ctx, &wideOut) &&
                        std::fabs(wideOut.x - wideExpected) < 1e-4f,
                    "Wide DAG (>8 live registers) host evaluation mismatch");

        SceneData cyc;
        cyc.materials.push_back(MakeMatteMaterial(Vec3f(1.0f)));
        cyc.materials.back().flags |= kMatFlagProcedural;
        GpuProceduralNode cA{};
        cA.type = static_cast<uint32_t>(ProceduralNodeType::kMath);
        cA.inputA = 1;
        GpuProceduralNode cB{};
        cB.type = static_cast<uint32_t>(ProceduralNodeType::kMath);
        cB.inputA = 0;
        cyc.proceduralNodes = {cA, cB};
        pushMatBinding(&cyc, 0u, ProceduralChannel::kAlbedo, 0);
        CompiledProceduralGraphs cycComp;
        std::string cycErr;
        TEST_ASSERT(!CompileProceduralSceneGraphs(cyc, &cycComp, &cycErr) && !cycErr.empty(),
                    "Cycle detection failed to reject cyclic shader graph");
    }

    {
        SceneData sd;
        HostTexture img;
        img.width = 4u;
        img.height = 4u;
        img.isSRGB = false;
        img.wrap = TextureWrap::kRepeat;
        img.wrapV = TextureWrap::kRepeat;
        img.filter = TextureFilter::kLinear;
        img.rgbaLinear.resize(4u * 4u * 4u);
        for (uint32_t y = 0u; y < 4u; ++y) {
            for (uint32_t x = 0u; x < 4u; ++x) {
                size_t idx = (static_cast<size_t>(y) * 4u + x) * 4u;
                img.rgbaLinear[idx + 0u] = static_cast<float>(x) / 3.0f;
                img.rgbaLinear[idx + 1u] = static_cast<float>(y) / 3.0f;
                img.rgbaLinear[idx + 2u] = 0.75f;
                img.rgbaLinear[idx + 3u] = 0.4f + 0.1f * static_cast<float>(x);
            }
        }
        HostTexture nimg;
        nimg.width = 2u;
        nimg.height = 2u;
        nimg.isSRGB = false;
        nimg.rgbaLinear = {
            0.8f, 0.7f, 0.95f, 1.0f, 0.8f, 0.7f, 0.95f, 1.0f,
            0.8f, 0.7f, 0.95f, 1.0f, 0.8f, 0.7f, 0.95f, 1.0f,
        };
        sd.textures = {img, nimg};

        sd.proceduralRampStops = {
            GpuColorRampStop{0.0f, 0.0f, 0.0f, 1.0f},
            GpuColorRampStop{0.3f, 0.0f, 1.0f, 0.0f},
            GpuColorRampStop{0.7f, 1.0f, 0.5f, 0.0f},
            GpuColorRampStop{1.0f, 1.0f, 0.0f, 0.0f},
        };

        auto evalSingle = [&](const GpuProceduralNode& node, const ProceduralEvalHostContext& c,
                              uint32_t extraStopCount = 0u) -> Vec4f {
            SceneData one;
            one.textures = sd.textures;
            one.proceduralRampStops = sd.proceduralRampStops;
            one.materials.push_back(MakeMatteMaterial(Vec3f(1.0f)));
            one.materials.back().flags |= kMatFlagProcedural;
            one.proceduralNodes.push_back(node);
            if (extraStopCount > 0u) {
                one.proceduralNodes.back().rampCount = extraStopCount;
            }
            pushMatBinding(&one, 0u, ProceduralChannel::kAlbedo, 0);
            CompiledProceduralGraphs comp;
            Vec4f v;
            if (!CompileProceduralSceneGraphs(one, &comp) ||
                !EvalHostProceduralChannel(comp, one.textures, 0u, ProceduralChannel::kAlbedo, c,
                                           &v)) {
                return Vec4f(NAN, NAN, NAN, NAN);
            }
            return v;
        };

        ProceduralEvalHostContext ctx{};
        ctx.pref = Point3f(0.37f, 0.61f, 0.23f);
        ctx.worldPos = Point3f(2.37f, -1.61f, 4.23f);
        ctx.ng = Normal3f(0.25f, 0.90f, 0.35f);
        ctx.ns = Normalize(ctx.ng);
        ctx.wo = Normalize(Vec3f(0.1f, 0.95f, 0.29f));
        ctx.uv = Vec2f(0.5f, 0.5f);
        ctx.curvature = 0.6f;
        ctx.ao = 0.36f;

        GpuProceduralNode chk3{};
        chk3.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
        chk3.colorA = Vec3f(0.1f, 0.2f, 0.3f);
        chk3.colorB = Vec3f(0.9f, 0.8f, 0.7f);
        chk3.scale = 1.0f;
        Vec4f vChk = evalSingle(chk3, ctx);
        TEST_ASSERT(std::fabs(vChk.w - 0.0f) < 1e-4f || std::fabs(vChk.w - 1.0f) < 1e-4f,
                    "kChecker3D 0-footprint mismatch");

        chk3.mode = 1u;
        ctx.uv = Vec2f(0.25f, 0.25f);
        Vec4f vChk2a = evalSingle(chk3, ctx);
        ctx.uv = Vec2f(1.25f, 0.25f);
        Vec4f vChk2b = evalSingle(chk3, ctx);
        TEST_ASSERT(std::fabs(vChk2a.w - vChk2b.w) > 0.5f, "kChecker3D 2D UV failed to alternate");

        auto measureVariance = [&](const GpuProceduralNode& node, float fp) -> float {
            double sum = 0.0;
            double sum2 = 0.0;
            constexpr int N = 25;
            for (int i = 0; i < N; ++i) {
                ProceduralEvalHostContext sc = ctx;
                sc.pref = Point3f(0.037f * static_cast<float>(i),
                                  0.061f * static_cast<float>((i * 3) % N),
                                  0.043f * static_cast<float>((i * 7) % N));
                sc.worldFootprint = fp;
                float val = evalSingle(node, sc).x;
                sum += val;
                sum2 += static_cast<double>(val) * val;
            }
            double mean = sum / N;
            return static_cast<float>(sum2 / N - mean * mean);
        };
        GpuProceduralNode hiChk{};
        hiChk.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
        hiChk.scale = 30.0f;
        hiChk.colorA = Vec3f(0.0f);
        hiChk.colorB = Vec3f(1.0f);
        float chkVarSmall = measureVariance(hiChk, 1e-4f);
        float chkVarLarge = measureVariance(hiChk, 0.5f);
        TEST_ASSERT(chkVarSmall > 0.1f && chkVarLarge < 0.05f * chkVarSmall,
                    "Ray-cone AA failed to suppress high-frequency Checker3D variance");

        GpuProceduralNode hiFbm{};
        hiFbm.type = static_cast<uint32_t>(ProceduralNodeType::kFbm3D);
        hiFbm.scale = 25.0f;
        hiFbm.octaves = 8u;
        hiFbm.colorA = Vec3f(0.0f);
        hiFbm.colorB = Vec3f(1.0f);
        float fbmVarSmall = measureVariance(hiFbm, 1e-4f);
        float fbmVarLarge = measureVariance(hiFbm, 0.5f);
        TEST_ASSERT(fbmVarSmall > 1e-3f && fbmVarLarge < 0.15f * fbmVarSmall,
                    "Ray-cone AA failed to suppress high-frequency fBm3D variance");

        GpuProceduralNode perlin{};
        perlin.type = static_cast<uint32_t>(ProceduralNodeType::kPerlin3D);
        perlin.scale = 2.0f;
        Vec4f vPerlin = evalSingle(perlin, ctx);
        TEST_ASSERT(vPerlin.w >= 0.0f && vPerlin.w <= 1.0f, "kPerlin3D out of range");

        float fbmModes[4] = {};
        for (uint32_t m = 0u; m < 4u; ++m) {
            GpuProceduralNode fn = hiFbm;
            fn.scale = 2.5f;
            fn.mode = m;
            fbmModes[m] = evalSingle(fn, ctx).w;
            TEST_ASSERT(fbmModes[m] >= 0.0f && fbmModes[m] <= 1.0f, "kFbm3D out of range");
        }
        TEST_ASSERT(std::fabs(fbmModes[0] - fbmModes[1]) > 1e-3f &&
                        std::fabs(fbmModes[2] - fbmModes[3]) > 1e-3f,
                    "kFbm3D modes collapsed");

        GpuProceduralNode smp = perlin;
        smp.type = static_cast<uint32_t>(ProceduralNodeType::kSimplex3D);
        Vec4f vSimplex = evalSingle(smp, ctx);
        GpuProceduralNode val = perlin;
        val.type = static_cast<uint32_t>(ProceduralNodeType::kValue3D);
        Vec4f vValue = evalSingle(val, ctx);
        TEST_ASSERT(vSimplex.w >= 0.0f && vSimplex.w <= 1.0f && vValue.w >= 0.0f &&
                        vValue.w <= 1.0f && std::fabs(vSimplex.w - vValue.w) > 1e-4f,
                    "kSimplex3D / kValue3D evaluation mismatch");

        GpuProceduralNode gabor{};
        gabor.type = static_cast<uint32_t>(ProceduralNodeType::kGabor3D);
        gabor.scale = 2.0f;
        gabor.offset = Vec3f(1.0f, 0.0f, 0.0f);
        gabor.param0 = 3.0f;
        gabor.param1 = 2.5f;
        Vec4f gX1 = evalSingle(gabor, ctx);
        ProceduralEvalHostContext ctxShiftX = ctx;
        ctxShiftX.pref.x += 0.16f;
        Vec4f gX2 = evalSingle(gabor, ctxShiftX);
        TEST_ASSERT(gX1.w >= 0.0f && gX1.w <= 1.0f && std::fabs(gX1.w - gX2.w) > 1e-3f,
                    "kGabor3D directional evaluation failed");

        float vorVals[5] = {};
        for (uint32_t m = 0u; m < 5u; ++m) {
            GpuProceduralNode vn{};
            vn.type = static_cast<uint32_t>(ProceduralNodeType::kVoronoi3D);
            vn.mode = m;
            vn.scale = 2.0f;
            vn.param0 = 0.2f;
            vn.param1 = 1.0f;
            vorVals[m] = evalSingle(vn, ctx).w;
            TEST_ASSERT(std::isfinite(vorVals[m]), "kVoronoi3D produced non-finite output");
        }
        GpuProceduralNode vNoJit{};
        vNoJit.type = static_cast<uint32_t>(ProceduralNodeType::kVoronoi3D);
        vNoJit.param1 = 0.0f;
        ProceduralEvalHostContext cGrid = ctx;
        cGrid.pref = Point3f(0.5f, 0.5f, 0.5f);
        TEST_ASSERT(evalSingle(vNoJit, cGrid).w < 1e-4f,
                    "kVoronoi3D jitter=0 center distance must be 0");
        vNoJit.param1 = 1.0f;
        TEST_ASSERT(evalSingle(vNoJit, cGrid).w > 0.05f,
                    "kVoronoi3D jitter=1 failed to offset cell point");

        GpuProceduralNode dw{};
        dw.type = static_cast<uint32_t>(ProceduralNodeType::kDomainWarp);
        dw.scale = 1.5f;
        dw.param0 = 0.5f;
        Vec4f vDw0 = evalSingle(dw, ctx);
        TEST_ASSERT(std::fabs(vDw0.x - ctx.pref.x) > 1e-3f ||
                        std::fabs(vDw0.y - ctx.pref.y) > 1e-3f,
                    "kDomainWarp failed to warp coordinate");
        dw.mode = 1u;
        Vec4f vDw1 = evalSingle(dw, ctx);
        TEST_ASSERT(vDw1.w >= 0.0f && vDw1.w <= 1.0f, "kDomainWarp mode=1 fBm out of range");

        GpuProceduralNode trip{};
        trip.type = static_cast<uint32_t>(ProceduralNodeType::kTriplanar);
        trip.texId = 0;
        trip.scale = 1.0f;
        trip.param0 = 4.0f;
        Vec4f tCol = evalSingle(trip, ctx);
        trip.texId = 1;
        trip.mode = 1u;
        Vec4f tUdn = evalSingle(trip, ctx);
        trip.mode = 2u;
        Vec4f tRnm = evalSingle(trip, ctx);
        TEST_ASSERT(tCol.z > 0.5f &&
                        std::fabs(Length(Vec3f(tUdn.x, tUdn.y, tUdn.z)) - 1.0f) < 1e-3f &&
                        std::fabs(Length(Vec3f(tRnm.x, tRnm.y, tRnm.z)) - 1.0f) < 1e-3f,
                    "kTriplanar Color/UDN/RNM normal mismatch");

        GpuProceduralNode cr{};
        cr.type = static_cast<uint32_t>(ProceduralNodeType::kColorRamp);
        cr.rampStart = 0u;
        cr.rampCount = 4u;
        cr.param0 = 0.0f;
        cr.param1 = 1.0f;
        auto evalRampAt = [&](uint32_t rMode, float tVal) -> Vec4f {
            SceneData rsd;
            rsd.proceduralRampStops = sd.proceduralRampStops;
            rsd.materials.push_back(MakeMatteMaterial(Vec3f(1.0f)));
            rsd.materials.back().flags |= kMatFlagProcedural;
            GpuProceduralNode kin{};
            kin.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
            kin.colorA = Vec3f(tVal);
            GpuProceduralNode r = cr;
            r.inputA = 0;
            r.mode = rMode;
            rsd.proceduralNodes = {kin, r};
            pushMatBinding(&rsd, 0u, ProceduralChannel::kAlbedo, 1);
            CompiledProceduralGraphs comp;
            Vec4f v;
            if (!CompileProceduralSceneGraphs(rsd, &comp) ||
                !EvalHostProceduralChannel(comp, rsd.textures, 0u, ProceduralChannel::kAlbedo, ctx,
                                           &v)) {
                return Vec4f(NAN, NAN, NAN, NAN);
            }
            return v;
        };
        Vec4f rLin = evalRampAt(0u, 0.5f);
        Vec4f rConst = evalRampAt(1u, 0.5f);
        Vec4f rCat = evalRampAt(2u, 0.5f);
        Vec4f rSmo = evalRampAt(3u, 0.4f);
        TEST_ASSERT(std::fabs(rLin.x - 0.5f) < 1e-4f && std::fabs(rLin.y - 0.75f) < 1e-4f &&
                        std::fabs(rConst.x - 0.0f) < 1e-4f && std::fabs(rConst.y - 1.0f) < 1e-4f &&
                        std::fabs(rCat.y - rLin.y) > 1e-3f && std::fabs(rSmo.x - 0.25f) > 1e-3f,
                    "kColorRamp 4-stop interpolation modes mismatch");
        cr.rampCount = 0u;
        cr.colorA = Vec3f(0.1f, 0.2f, 0.3f);
        cr.colorB = Vec3f(0.9f, 0.8f, 0.7f);
        TEST_ASSERT(IsFinite(Vec3f(evalSingle(cr, ctx).x)), "kColorRamp fallback failed");

        for (uint32_t mm = 0u; mm <= 8u; ++mm) {
            GpuProceduralNode mx{};
            mx.type = static_cast<uint32_t>(ProceduralNodeType::kMix);
            mx.colorA = Vec3f(0.6f, 0.4f, 0.2f);
            mx.colorB = Vec3f(0.2f, 0.8f, 0.4f);
            mx.param0 = 0.5f;
            mx.mode = mm;
            Vec4f mv = evalSingle(mx, ctx);
            TEST_ASSERT(std::isfinite(mv.x) && std::isfinite(mv.y), "kMix blend failed");
        }

        auto evalMath2 = [&](uint32_t mMode, Vec3f a, Vec3f b, float p0 = 0.0f,
                             float p1 = 1.0f) -> Vec4f {
            GpuProceduralNode mn{};
            mn.type = static_cast<uint32_t>(ProceduralNodeType::kMath);
            mn.colorA = a;
            mn.colorB = b;
            mn.param0 = p0;
            mn.param1 = p1;
            mn.mode = mMode;
            return evalSingle(mn, ctx);
        };
        TEST_ASSERT(std::fabs(evalMath2(13u, Vec3f(1, 2, 3), Vec3f(4, 5, 6)).x - 32.0f) < 1e-4f &&
                        std::fabs(evalMath2(14u, Vec3f(1, 0, 0), Vec3f(0, 1, 0)).z - 1.0f) <
                            1e-4f &&
                        std::fabs(evalMath2(16u, Vec3f(3, 4, 0), Vec3f(0)).x - 5.0f) < 1e-4f &&
                        std::fabs(evalMath2(21u, Vec3f(9.0f), Vec3f(0)).x - 3.0f) < 1e-4f,
                    "kMath Dot/Cross/Length/Sqrt analytical identity failed");

        GpuProceduralNode im{};
        im.type = static_cast<uint32_t>(ProceduralNodeType::kImage);
        im.texId = 0;
        im.mode = 0u;
        Vec4f imRgba = evalSingle(im, ctx);
        im.mode = 4u;
        Vec4f imA = evalSingle(im, ctx);
        im.texId = 1;
        im.mode = 5u;
        Vec4f imN = evalSingle(im, ctx);
        TEST_ASSERT(std::fabs(imRgba.z - 0.75f) < 1e-3f && std::fabs(imRgba.w - imA.x) < 1e-4f &&
                        std::fabs(Length(Vec3f(imN.x, imN.y, imN.z)) - 1.0f) < 1e-3f,
                    "kImage RGBA/Alpha/Normal decode mismatch");

        GpuProceduralNode uvt{};
        uvt.type = static_cast<uint32_t>(ProceduralNodeType::kUvTransform);
        uvt.colorA = Vec3f(1.0f, 1.0f, 0.0f);
        uvt.colorB = Vec3f(0.0f);
        uvt.param0 = 0.5f * kPi;
        ctx.uv = Vec2f(1.0f, 0.0f);
        Vec4f uvRot = evalSingle(uvt, ctx);
        TEST_ASSERT(std::fabs(uvRot.x) < 1e-4f && std::fabs(uvRot.y - 1.0f) < 1e-4f,
                    "kUvTransform 90deg rotation failed");

        GpuProceduralNode hsv{};
        hsv.type = static_cast<uint32_t>(ProceduralNodeType::kHsv);
        hsv.colorA = Vec3f(1.0f, 0.0f, 0.0f);
        hsv.offset = Vec3f(1.0f / 3.0f, 1.0f, 1.0f);
        hsv.param0 = 1.0f;
        Vec4f vHsv = evalSingle(hsv, ctx);
        TEST_ASSERT(vHsv.y > 0.95f && vHsv.x < 0.05f, "kHsv 1/3 hue shift Red->Green failed");

        GpuProceduralNode fr{};
        fr.type = static_cast<uint32_t>(ProceduralNodeType::kFresnel);
        fr.param0 = 1.5f;
        ProceduralEvalHostContext cNorm = ctx;
        cNorm.ns = Normal3f(0, 1, 0);
        cNorm.wo = Vec3f(0, 1, 0);
        ProceduralEvalHostContext cGraz = ctx;
        cGraz.ns = Normal3f(0, 1, 0);
        cGraz.wo = Normalize(Vec3f(0.99f, 0.05f, 0.0f));
        TEST_ASSERT(evalSingle(fr, cGraz).x > evalSingle(fr, cNorm).x + 0.3f,
                    "kFresnel grazing reflectance failed to exceed normal incidence");

        GpuProceduralNode cv{};
        cv.type = static_cast<uint32_t>(ProceduralNodeType::kCurvature);
        cv.scale = 0.5f;
        cv.mode = 1u;
        TEST_ASSERT(evalSingle(cv, ctx).x > 0.25f, "kCurvature convex evaluation mismatch");

        for (uint32_t cm = 0u; cm <= 5u; ++cm) {
            GpuProceduralNode cd{};
            cd.type = static_cast<uint32_t>(ProceduralNodeType::kCoord);
            cd.mode = cm;
            Vec4f co = evalSingle(cd, ctx);
            TEST_ASSERT(std::isfinite(co.x) && std::isfinite(co.y) && std::isfinite(co.z),
                        "kCoord mode produced non-finite value");
        }
    }

    {
        SceneData aoSd;
        GpuMaterial mAo = MakeMatteMaterial(Vec3f(1.0f));
        mAo.flags |= kMatFlagProcedural;
        GpuProceduralNode aoNode{};
        aoNode.type = static_cast<uint32_t>(ProceduralNodeType::kAmbientOcclusion);
        aoNode.param0 = 2.0f;
        aoNode.param1 = 1.0f;
        aoNode.colorA = Vec3f(0.0f);
        aoNode.colorB = Vec3f(1.0f);
        aoSd.proceduralNodes.push_back(aoNode);
        aoSd.materials.push_back(mAo);
        pushMatBinding(&aoSd, 0u, ProceduralChannel::kAlbedo, 0);

        AddQuad(aoSd, Point3f(-0.5f, 0.0f, 0.02f), Point3f(-0.5f, 0.0f, 0.35f),
                Point3f(0.5f, 0.0f, 0.35f), Point3f(0.5f, 0.0f, 0.02f), 0u);
        AddQuad(aoSd, Point3f(-6.0f, 0.0f, 0.0f), Point3f(6.0f, 0.0f, 0.0f),
                Point3f(6.0f, 5.0f, 0.0f), Point3f(-6.0f, 5.0f, 0.0f), 0u);
        AddQuad(aoSd, Point3f(-0.5f, 0.0f, 8.0f), Point3f(-0.5f, 0.0f, 9.0f),
                Point3f(0.5f, 0.0f, 9.0f), Point3f(0.5f, 0.0f, 8.0f), 0u);

        std::vector<uint32_t> triAo;
        TEST_ASSERT(BakeSceneTriangleAoEmbree(aoSd, 3.0f, &triAo) && triAo.size() == 6u,
                    "BakeSceneTriangleAoEmbree failed on concave L-corner mesh");
        auto unpackMid = [](uint32_t packed) {
            float a0 = static_cast<float>(packed & 0x3FFu) / 1023.0f;
            float a1 = static_cast<float>((packed >> 10u) & 0x3FFu) / 1023.0f;
            float a2 = static_cast<float>((packed >> 20u) & 0x3FFu) / 1023.0f;
            return (a0 + a1 + a2) / 3.0f;
        };
        float cornerAo = unpackMid(triAo[0]);
        float openAo = unpackMid(triAo[4]);
        TEST_ASSERT(cornerAo < 0.70f && openAo > cornerAo + 0.15f,
                    "Embree AO failed to darken concave corner relative to open floor");

        ProceduralEvalHostContext aoCtx{};
        aoCtx.ao = cornerAo;
        CompiledProceduralGraphs comp;
        TEST_ASSERT(CompileProceduralSceneGraphs(aoSd, &comp), "AO graph compile failed");
        Vec4f cCorner;
        TEST_ASSERT(EvalHostProceduralChannel(comp, aoSd.textures, 0u, ProceduralChannel::kAlbedo,
                                              aoCtx, &cCorner),
                    "kAmbientOcclusion host eval failed");
        aoCtx.ao = openAo;
        Vec4f cOpen;
        TEST_ASSERT(EvalHostProceduralChannel(comp, aoSd.textures, 0u, ProceduralChannel::kAlbedo,
                                              aoCtx, &cOpen),
                    "kAmbientOcclusion open eval failed");
        TEST_ASSERT(cOpen.x > cCorner.x + 0.15f,
                    "kAmbientOcclusion color ramp mismatch between corner and open face");

        SceneData mirAoSd;
        mirAoSd.proceduralNodes.push_back(aoNode);
        mirAoSd.materials.push_back(mAo);
        pushMatBinding(&mirAoSd, 0u, ProceduralChannel::kAlbedo, 0);
        SceneData cubeTmp;
        cubeTmp.materials = mirAoSd.materials;
        AddQuad(cubeTmp, Point3f(-1.0f, -1.0f, 1.0f), Point3f(1.0f, -1.0f, 1.0f),
                Point3f(1.0f, 1.0f, 1.0f), Point3f(-1.0f, 1.0f, 1.0f), 0u);
        AddQuad(cubeTmp, Point3f(1.0f, -1.0f, -1.0f), Point3f(-1.0f, -1.0f, -1.0f),
                Point3f(-1.0f, 1.0f, -1.0f), Point3f(1.0f, 1.0f, -1.0f), 0u);
        AddQuad(cubeTmp, Point3f(1.0f, -1.0f, 1.0f), Point3f(1.0f, -1.0f, -1.0f),
                Point3f(1.0f, 1.0f, -1.0f), Point3f(1.0f, 1.0f, 1.0f), 0u);
        AddQuad(cubeTmp, Point3f(-1.0f, -1.0f, -1.0f), Point3f(-1.0f, -1.0f, 1.0f),
                Point3f(-1.0f, 1.0f, 1.0f), Point3f(-1.0f, 1.0f, -1.0f), 0u);
        AddQuad(cubeTmp, Point3f(-1.0f, 1.0f, 1.0f), Point3f(1.0f, 1.0f, 1.0f),
                Point3f(1.0f, 1.0f, -1.0f), Point3f(-1.0f, 1.0f, -1.0f), 0u);
        AddQuad(cubeTmp, Point3f(-1.0f, -1.0f, -1.0f), Point3f(1.0f, -1.0f, -1.0f),
                Point3f(1.0f, -1.0f, 1.0f), Point3f(-1.0f, -1.0f, 1.0f), 0u);
        mirAoSd.blasMeshes.push_back(std::move(cubeTmp.mesh));
        mirAoSd.instances.push_back(HostInstanceDesc{0u, Mat4f::Scale(Vec3f(-1.0f, 1.0f, 1.0f))});
        std::vector<uint32_t> mirTriAo;
        std::vector<uint32_t> mirInstOff;
        TEST_ASSERT(BakeSceneTriangleAoEmbree(mirAoSd, 2.0f, &mirTriAo, &mirInstOff) &&
                        mirTriAo.size() == 12u,
                    "BakeSceneTriangleAoEmbree failed on mirrored instance cube");
        for (uint32_t packedAo : mirTriAo) {
            TEST_ASSERT(unpackMid(packedAo) > 0.5f,
                        "Mirrored negative-det instance Embree AO flipped inward");
        }
    }

    {
        SceneData dSd;
        GpuMaterial mDisp = MakeMatteMaterial(Vec3f(0.8f));
        mDisp.flags |= kMatFlagProcedural;
        dSd.materials.push_back(mDisp);

        GpuProceduralNode hNode{};
        hNode.type = static_cast<uint32_t>(ProceduralNodeType::kMath);
        hNode.mode = 0u;
        hNode.inputA = 1;
        hNode.colorB = Vec3f(0.5f, 0.25f, 0.0f);
        GpuProceduralNode cNode{};
        cNode.type = static_cast<uint32_t>(ProceduralNodeType::kCoord);
        cNode.mode = 2u;
        dSd.proceduralNodes = {hNode, cNode};
        pushMatBinding(&dSd, 0u, ProceduralChannel::kDisplacement, 0);

        auto makeGrid = [&]() {
            SceneData g = dSd;
            const Normal3f ny(0.0f, 1.0f, 0.0f);
            auto addCell = [&](float x0, float x1) {
                AddTriangle(g, Point3f(x0, 0.0f, 0.0f), Point3f(x0, 0.0f, 1.0f),
                            Point3f(x1, 0.0f, 1.0f), ny, ny, ny, Vec2f(x0, 0.0f), Vec2f(x0, 1.0f),
                            Vec2f(x1, 1.0f), 0u);
                AddTriangle(g, Point3f(x0, 0.0f, 0.0f), Point3f(x1, 0.0f, 1.0f),
                            Point3f(x1, 0.0f, 0.0f), ny, ny, ny, Vec2f(x0, 0.0f), Vec2f(x1, 1.0f),
                            Vec2f(x1, 0.0f), 0u);
            };
            addCell(0.0f, 0.5f);
            addCell(0.5f, 1.0f);
            return g.mesh;
        };
        HostTriangleMesh meshScalar = makeGrid();
        DisplacementParams sp{};
        sp.scale = 0.5f;
        sp.midlevel = 0.0f;
        sp.isVector = false;
        sp.recomputeNormals = true;
        DisplaceMeshProcedural(meshScalar, dSd, 0u, sp);
        float maxY = 0.0f;
        float tiltedNx = 0.0f;
        for (size_t ti = 0u; ti < meshScalar.geom.size(); ++ti) {
            maxY = std::max(maxY,
                            std::max(meshScalar.geom[ti].v0.y,
                                     std::max(meshScalar.geom[ti].v1.y, meshScalar.geom[ti].v2.y)));
            tiltedNx = std::max(tiltedNx, std::fabs(meshScalar.shading[ti].n0.x));
        }
        TEST_ASSERT(maxY > 0.6f && tiltedNx > 0.2f,
                    "DisplaceMeshProcedural scalar height + normal recomputation failed");

        HostTriangleMesh meshVec = makeGrid();
        DisplacementParams vp{};
        vp.scale = 0.25f;
        vp.midlevel = 0.0f;
        vp.isVector = true;
        vp.vectorObjectSpace = true;
        vp.recomputeNormals = false;
        DisplaceMeshProcedural(meshVec, dSd, 0u, vp);
        TEST_ASSERT(std::fabs(meshVec.geom[0].v0.x - 0.125f) < 1e-4f &&
                        std::fabs(meshVec.geom[0].v0.y - 0.0625f) < 1e-4f,
                    "DisplaceMeshProcedural vector object-space displacement mismatch");
    }

    {
        const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
        const std::string pbrtPath = (tmpDir / "p32_proc_append_test.pbrt").string();
        TempFileGuard gPbrt(pbrtPath);
        {
            std::string pbrtTxt;
            pbrtTxt += "WorldBegin\n";
            pbrtTxt += "Texture \"mr\" \"spectrum\" \"marble\" \"float scale\" [2.0]\n";
            pbrtTxt += "Texture \"rf\" \"float\" \"fbm\" \"integer octaves\" [4]\n";
            pbrtTxt +=
                "Material \"disney\" \"texture color\" \"mr\" \"texture roughness\" \"rf\"\n";
            pbrtTxt += "Shape \"trianglemesh\" \"integer indices\" [0 1 2] ";
            pbrtTxt += "\"point P\" [0 0 0 1 0 0 0 1 0]\n";
            std::ofstream pf(pbrtPath, std::ios::binary);
            pf.write(pbrtTxt.data(), static_cast<std::streamsize>(pbrtTxt.size()));
        }

        SceneData base;
        base.materials.push_back(MakeMatteMaterial(Vec3f(0.4f)));
        base.materials.push_back(MakeMatteMaterial(Vec3f(0.7f)));
        base.materials[1].flags |= kMatFlagProcedural;
        GpuProceduralNode bn0{};
        bn0.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        GpuProceduralNode bn1{};
        bn1.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        base.proceduralNodes = {bn0, bn1};
        base.proceduralRampStops = {GpuColorRampStop{0.0f, 0.1f, 0.1f, 0.1f},
                                    GpuColorRampStop{1.0f, 0.9f, 0.9f, 0.9f}};
        pushMatBinding(&base, 1u, ProceduralChannel::kAlbedo, 1);

        TEST_ASSERT(AppendSceneFromFile(pbrtPath, &base),
                    "AppendSceneFromFile failed on procedural PBRT file");
        TEST_ASSERT(base.proceduralNodes.size() >= 5u && base.proceduralRampStops.size() >= 5u &&
                        base.proceduralBindings.size() >= 2u,
                    "AppendSceneFromFile did not append procedural nodes/ramps/bindings");
        const HostProceduralMaterialBinding& appBind = base.proceduralBindings.back();
        TEST_ASSERT(appBind.matId >= 2u &&
                        appBind.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] >= 2 &&
                        appBind.channelNode[static_cast<size_t>(ProceduralChannel::kRoughness)] >=
                            2,
                    "AppendSceneFromFile did not remap proceduralBindings matId/channelNode");
        const int32_t rampNodeIdx =
            appBind.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)];
        TEST_ASSERT(base.proceduralNodes[rampNodeIdx].inputA >= 2 &&
                        base.proceduralNodes[rampNodeIdx].rampStart >= 2u,
                    "AppendSceneFromFile did not remap proceduralNodes inputA/rampStart");

        CompiledProceduralGraphs mergedComp;
        TEST_ASSERT(CompileProceduralSceneGraphs(base, &mergedComp),
                    "CompiledProceduralGraphs failed after AppendSceneFromFile");
        ProceduralEvalHostContext ctx{};
        ctx.pref = Point3f(0.25f, 0.5f, 0.75f);
        Vec4f appAlb;
        TEST_ASSERT(EvalHostProceduralChannel(mergedComp, base.textures, appBind.matId,
                                              ProceduralChannel::kAlbedo, ctx, &appAlb) &&
                        IsFinite(Vec3f(appAlb.x, appAlb.y, appAlb.z)),
                    "Merged PBRT procedural marble evaluation failed");
    }

    {
        TEST_ASSERT(sizeof(GpuProceduralOp) == 96u && alignof(GpuProceduralOp) == 16u,
                    "GpuProceduralOp layout size/align mismatch");

        const Vec3f nUnsigned =
            DecodeTangentNormalTexel(make_float4(0.5f, 0.5f, 1.0f, 1.0f), false, false, 1.0f);
        const Vec3f nTwoChan =
            DecodeTangentNormalTexel(make_float4(0.8f, 0.5f, 0.0f, 1.0f), true, false, 1.0f);
        const Vec3f nSigned =
            DecodeTangentNormalTexel(make_float4(0.6f, 0.0f, 0.0f, 1.0f), false, true, 1.0f);
        const Vec3f nScaled =
            DecodeTangentNormalTexel(make_float4(0.6f, 0.0f, 0.0f, 1.0f), false, true, 0.5f);
        TEST_ASSERT(std::fabs(nUnsigned.z - 1.0f) < 1e-4f && std::fabs(nTwoChan.x - 0.6f) < 1e-4f &&
                        std::fabs(nTwoChan.z - 0.8f) < 1e-4f &&
                        std::fabs(nSigned.x - 0.6f) < 1e-4f &&
                        std::fabs(nSigned.z - 0.8f) < 1e-4f && nScaled.x < nSigned.x &&
                        std::fabs(Length(nScaled) - 1.0f) < 1e-4f,
                    "DecodeTangentNormalTexel unsigned/two-channel/BC5S/scale check failed");
    }

    std::printf("[PASS] TestP32ProceduralGraphHost\n");
    return true;
}

bool TestP32LoaderProceduralAndTextureWiringHost() {
    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
    auto writeSolidPng = [](const std::string& path, uint32_t w, uint32_t h, uint8_t r, uint8_t g,
                            uint8_t b, uint8_t a) {
        std::vector<uint8_t> px(static_cast<size_t>(w) * h * 4u);
        for (size_t i = 0u; i < static_cast<size_t>(w) * h; ++i) {
            px[i * 4u + 0u] = r;
            px[i * 4u + 1u] = g;
            px[i * 4u + 2u] = b;
            px[i * 4u + 3u] = a;
        }
        return SavePNG(path, w, h, px.data());
    };

    const std::string udim1001 = (tmpDir / "p32_l4_udim.1001.png").string();
    const std::string udim1002 = (tmpDir / "p32_l4_udim.1002.png").string();
    const std::string normPng = (tmpDir / "p32_l4_norm.png").string();
    const std::string leafPng = (tmpDir / "p32_l4_leaf.png").string();
    TempFileGuard gU1(udim1001);
    TempFileGuard gU2(udim1002);
    TempFileGuard gNorm(normPng);
    TempFileGuard gLeaf(leafPng);

    TEST_ASSERT(writeSolidPng(udim1001, 4u, 4u, 235u, 70u, 20u, 255u),
                "SavePNG failed for p32_l4_udim.1001.png");
    TEST_ASSERT(writeSolidPng(udim1002, 4u, 4u, 20u, 75u, 235u, 255u),
                "SavePNG failed for p32_l4_udim.1002.png");
    TEST_ASSERT(writeSolidPng(normPng, 4u, 4u, 190u, 128u, 225u, 255u),
                "SavePNG failed for p32_l4_norm.png");
    {
        std::vector<uint8_t> leafPx(4u * 4u * 4u, 0u);
        for (uint32_t y = 0u; y < 4u; ++y) {
            for (uint32_t x = 0u; x < 2u; ++x) {
                const size_t idx = (static_cast<size_t>(y) * 4u + x) * 4u;
                leafPx[idx + 0u] = 210u;
                leafPx[idx + 1u] = 45u;
                leafPx[idx + 2u] = 35u;
                leafPx[idx + 3u] = 255u;
            }
        }
        TEST_ASSERT(SavePNG(leafPng, 4u, 4u, leafPx.data()), "SavePNG failed for p32_l4_leaf.png");
    }

    const std::string pbrtPath = (tmpDir / "p32_l4_pbrt_proc.pbrt").string();
    TempFileGuard gPbrt(pbrtPath);
    {
        std::ofstream pf(pbrtPath);
        pf << "WorldBegin\n"
           << "Texture \"udim_tex\" \"spectrum\" \"imagemap\" \"string filename\" [ "
              "\"p32_l4_udim.<UDIM>.png\" ] \"string wrap\" [ \"mirror\" ] "
              "\"string filter\" [ \"point\" ]\n"
           << "Texture \"chk_mask\" \"float\" \"checkerboard\" \"integer dimension\" [ 2 ] "
              "\"float tex1\" [ 0.2 ] \"float tex2\" [ 1.0 ] \"float uscale\" [ 2.0 ] "
              "\"float vscale\" [ 2.0 ]\n"
           << "Texture \"fbm_tex\" \"spectrum\" \"fbm\" \"integer octaves\" [ 4 ] "
              "\"float roughness\" [ 0.5 ]\n"
           << "Texture \"scaled_udim\" \"spectrum\" \"scale\" \"texture tex1\" \"udim_tex\" "
              "\"texture tex2\" \"chk_mask\"\n"
           << "Texture \"mix_alb\" \"spectrum\" \"mix\" \"texture tex1\" \"scaled_udim\" "
              "\"texture tex2\" \"fbm_tex\" \"float amount\" [ 0.3 ]\n"
           << "Texture \"dots_r\" \"float\" \"dots\" \"float inside\" [ 0.15 ] "
              "\"float outside\" [ 0.85 ] \"float uscale\" [ 4.0 ] \"float vscale\" [ 4.0 ]\n"
           << "Texture \"bump_w\" \"float\" \"wrinkled\" \"integer octaves\" [ 3 ] "
              "\"float roughness\" [ 0.5 ]\n"
           << "Texture \"norm_t\" \"spectrum\" \"imagemap\" \"string filename\" [ "
              "\"p32_l4_norm.png\" ]\n"
           << "Texture \"alpha_c\" \"float\" \"checkerboard\" \"integer dimension\" [ 2 ] "
              "\"float tex1\" [ 0.0 ] \"float tex2\" [ 1.0 ] \"float uscale\" [ 2.0 ] "
              "\"float vscale\" [ 2.0 ]\n"
           << "Texture \"disp_m\" \"float\" \"marble\" \"integer octaves\" [ 3 ]\n"
           << "Texture \"uv_c\" \"spectrum\" \"uv\"\n"
           << "Texture \"emit_f\" \"spectrum\" \"windy\"\n"
           << "Texture \"leaf_rgba\" \"spectrum\" \"imagemap\" \"string filename\" [ "
              "\"p32_l4_leaf.png\" ] \"string wrap\" [ \"clamp\" ]\n"
           << "Material \"disney\" \"texture color\" \"mix_alb\" \"texture roughness\" \"dots_r\" "
              "\"float metallic\" [ 0.25 ] \"float clearcoat\" [ 0.6 ] "
              "\"texture bumpmap\" \"bump_w\" \"texture normalmap\" \"norm_t\" "
              "\"texture alpha\" \"alpha_c\" \"texture emission\" \"emit_f\" "
              "\"texture displacement\" \"disp_m\" \"float displacementScale\" [ 0.4 ]\n"
           << "Shape \"trianglemesh\" \"point P\" [ 0 0 0  2 0 0  2 1 0  0 1 0 ] "
              "\"float st\" [ 0 0  2 0  2 1  0 1 ] \"integer indices\" [ 0 1 2  0 2 3 ]\n"
           << "Material \"matte\" \"texture Kd\" \"udim_tex\"\n"
           << "Shape \"trianglemesh\" \"point P\" [ 3 0 0  4 0 0  4 1 0 ] "
              "\"float st\" [ 0 0  1 0  1 1 ] \"integer indices\" [ 0 1 2 ]\n"
           << "Material \"matte\" \"texture Kd\" \"leaf_rgba\" \"texture alpha\" \"leaf_rgba\"\n"
           << "Shape \"trianglemesh\" \"point P\" [ 5 0 0  6 0 0  6 1 0 ] "
              "\"float st\" [ 0 0  1 0  1 1 ] \"integer indices\" [ 0 1 2 ]\n"
           << "WorldEnd\n";
    }

    SceneData pbrtScene;
    TEST_ASSERT(LoadSceneFromFile(pbrtPath, &pbrtScene), "Failed to load P32 PBRT proc scene");
    TEST_ASSERT(pbrtScene.mesh.geom.size() >= 4u, "Expected >= 4 PBRT triangles");
    const uint32_t pMat0 = pbrtScene.mesh.shading[0].matId;
    const uint32_t pMat1 = pbrtScene.mesh.shading[2].matId;
    const uint32_t pMat2 = pbrtScene.mesh.shading[3].matId;
    const GpuMaterial& pm0 = pbrtScene.materials[pMat0];
    const GpuMaterial& pm1 = pbrtScene.materials[pMat1];
    const GpuMaterial& pm2 = pbrtScene.materials[pMat2];

    TEST_ASSERT((pm0.flags & kMatFlagProcedural) != 0u && (pm0.flags & kMatFlagAlphaMask) != 0u,
                "PBRT procedural material missing kMatFlagProcedural / kMatFlagAlphaMask");
    TEST_ASSERT(pm0.normalTexId >= 0 &&
                    pbrtScene.textures[static_cast<size_t>(pm0.normalTexId)].mipMode ==
                        TextureMipMode::kNormalToksvig,
                "PBRT normalmap missing kNormalToksvig mipMode");
    TEST_ASSERT(pm1.albedoTexId >= 0 &&
                    pbrtScene.textures[static_cast<size_t>(pm1.albedoTexId)].udim.Active() &&
                    pbrtScene.textures[static_cast<size_t>(pm1.albedoTexId)].wrap ==
                        TextureWrap::kMirror &&
                    pbrtScene.textures[static_cast<size_t>(pm1.albedoTexId)].filter ==
                        TextureFilter::kPoint,
                "PBRT imagemap UDIM/mirror/point metadata mismatch");
    TEST_ASSERT(pm2.albedoTexId >= 0 && (pm2.flags & kMatFlagAlphaMask) != 0u &&
                    pbrtScene.textures[static_cast<size_t>(pm2.albedoTexId)].mipMode ==
                        TextureMipMode::kPremultipliedAlpha,
                "PBRT RGBA cutout material missing kPremultipliedAlpha");

    const float displacedMaxZ =
        std::max({std::fabs(pbrtScene.mesh.geom[0].v0.z), std::fabs(pbrtScene.mesh.geom[0].v1.z),
                  std::fabs(pbrtScene.mesh.geom[0].v2.z), std::fabs(pbrtScene.mesh.geom[1].v2.z)});
    TEST_ASSERT(displacedMaxZ > 0.01f, "PBRT procedural displacement failed to displace Z");

    CompiledProceduralGraphs pbrtComp;
    TEST_ASSERT(CompileProceduralSceneGraphs(pbrtScene, &pbrtComp),
                "CompileProceduralSceneGraphs failed on PBRT scene");
    {
        ProceduralEvalHostContext c1001{}, c1002{}, cOpHole{}, cOpSolid{};
        c1001.uv = Vec2f(0.15f, 0.15f);
        c1001.pref = Point3f(0.15f, 0.15f, 0.0f);
        c1002.uv = Vec2f(1.15f, 0.15f);
        c1002.pref = Point3f(1.15f, 0.15f, 0.0f);
        Vec4f alb1, alb2, op0, op1, r1;
        TEST_ASSERT(EvalHostProceduralChannel(pbrtComp, pbrtScene.textures, pMat0,
                                              ProceduralChannel::kAlbedo, c1001, &alb1) &&
                        EvalHostProceduralChannel(pbrtComp, pbrtScene.textures, pMat0,
                                                  ProceduralChannel::kAlbedo, c1002, &alb2),
                    "PBRT procedural kAlbedo eval failed");
        TEST_ASSERT(alb1.x > alb2.x + 0.1f && alb2.z > alb1.z + 0.1f,
                    "PBRT mix(scale(UDIM, checker), fbm) failed across UDIM 1001/1002");

        cOpHole.uv = Vec2f(0.125f, 0.125f);
        cOpSolid.uv = Vec2f(0.625f, 0.125f);
        TEST_ASSERT(EvalHostProceduralChannel(pbrtComp, pbrtScene.textures, pMat0,
                                              ProceduralChannel::kOpacity, cOpHole, &op0) &&
                        EvalHostProceduralChannel(pbrtComp, pbrtScene.textures, pMat0,
                                                  ProceduralChannel::kOpacity, cOpSolid, &op1) &&
                        std::fabs(op0.x - op1.x) > 0.7f,
                    "PBRT checkerboard procedural kOpacity contrast failed");
        TEST_ASSERT(EvalHostProceduralChannel(pbrtComp, pbrtScene.textures, pMat0,
                                              ProceduralChannel::kRoughness, c1001, &r1) &&
                        r1.x >= 0.1f && r1.x <= 0.9f,
                    "PBRT dots kRoughness out of range");
    }

    const std::string mtlxPath = (tmpDir / "p32_l4_mat.mtlx").string();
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
           << "      <input name=\"octaves\" type=\"integer\" value=\"4\" />\n"
           << "      <input name=\"lacunarity\" type=\"float\" value=\"2.1\" />\n"
           << "      <input name=\"diminish\" type=\"float\" value=\"0.5\" />\n"
           << "    </fractal3d>\n"
           << "    <worleynoise3d name=\"vor\" type=\"float\">\n"
           << "      <input name=\"position\" type=\"vector3\" nodename=\"pos\" />\n"
           << "    </worleynoise3d>\n"
           << "    <ramplr name=\"ramp\" type=\"color3\">\n"
           << "      <input name=\"texcoord\" type=\"vector2\" nodename=\"uv\" />\n"
           << "      <input name=\"valuel\" type=\"color3\" value=\"0.1, 0.2, 0.9\" />\n"
           << "      <input name=\"valuer\" type=\"color3\" value=\"0.9, 0.2, 0.1\" />\n"
           << "    </ramplr>\n"
           << "    <hsvadjust name=\"hsv\" type=\"color3\">\n"
           << "      <input name=\"in\" type=\"color3\" nodename=\"ramp\" />\n"
           << "      <input name=\"amount\" type=\"vector3\" value=\"0.12, 1.0, 1.0\" />\n"
           << "    </hsvadjust>\n"
           << "    <image name=\"udimImg\" type=\"color3\">\n"
           << "      <input name=\"file\" type=\"filename\" value=\"p32_l4_udim.&lt;UDIM&gt;.png\" "
              "/>\n"
           << "      <input name=\"uaddressmode\" type=\"string\" value=\"mirror\" />\n"
           << "      <input name=\"vaddressmode\" type=\"string\" value=\"clamp\" />\n"
           << "      <input name=\"filtertype\" type=\"string\" value=\"closest\" />\n"
           << "    </image>\n"
           << "    <mix name=\"albMix\" type=\"color3\">\n"
           << "      <input name=\"fg\" type=\"color3\" nodename=\"udimImg\" />\n"
           << "      <input name=\"bg\" type=\"color3\" nodename=\"hsv\" />\n"
           << "      <input name=\"mix\" type=\"float\" value=\"0.65\" />\n"
           << "    </mix>\n"
           << "    <bump name=\"bmp\" type=\"vector3\">\n"
           << "      <input name=\"height\" type=\"float\" nodename=\"vor\" />\n"
           << "      <input name=\"scale\" type=\"float\" value=\"0.3\" />\n"
           << "    </bump>\n"
           << "    <output name=\"outAlb\" type=\"color3\" nodename=\"albMix\" />\n"
           << "    <output name=\"outRough\" type=\"float\" nodename=\"f3d\" />\n"
           << "    <output name=\"outMetal\" type=\"float\" nodename=\"vor\" />\n"
           << "    <output name=\"outBump\" type=\"vector3\" nodename=\"bmp\" />\n"
           << "    <output name=\"outEmit\" type=\"color3\" nodename=\"ramp\" />\n"
           << "    <output name=\"outDisp\" type=\"float\" nodename=\"f3d\" />\n"
           << "  </nodegraph>\n"
           << "  <open_pbr_surface name=\"Surf\" type=\"surfaceshader\">\n"
           << "    <input name=\"base_color\" type=\"color3\" nodegraph=\"NG\" output=\"outAlb\" "
              "/>\n"
           << "    <input name=\"specular_roughness\" type=\"float\" nodegraph=\"NG\" "
              "output=\"outRough\" />\n"
           << "    <input name=\"metalness\" type=\"float\" nodegraph=\"NG\" output=\"outMetal\" "
              "/>\n"
           << "    <input name=\"normal\" type=\"vector3\" nodegraph=\"NG\" output=\"outBump\" />\n"
           << "    <input name=\"emission_color\" type=\"color3\" nodegraph=\"NG\" "
              "output=\"outEmit\" />\n"
           << "    <input name=\"emission_luminance\" type=\"float\" value=\"2.0\" />\n"
           << "  </open_pbr_surface>\n"
           << "  <displacement name=\"Disp\" type=\"displacementshader\">\n"
           << "    <input name=\"displacement\" type=\"float\" nodegraph=\"NG\" output=\"outDisp\" "
              "/>\n"
           << "    <input name=\"scale\" type=\"float\" value=\"0.5\" />\n"
           << "  </displacement>\n"
           << "  <surfacematerial name=\"MtlxMat\" type=\"material\">\n"
           << "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"Surf\" />\n"
           << "    <input name=\"displacementshader\" type=\"displacementshader\" "
              "nodename=\"Disp\" />\n"
           << "  </surfacematerial>\n"
           << "</materialx>\n";
    }

    MaterialXResult mres;
    TEST_ASSERT(LoadMaterialXFile(mtlxPath, &mres), "LoadMaterialXFile failed for P32 nodegraph");
    TEST_ASSERT(!mres.proceduralNodes.empty() && !mres.proceduralRampStops.empty() &&
                    !mres.proceduralBindings.empty(),
                "MaterialX nodegraph did not compile procedural DAG");
    TEST_ASSERT(mres.displacement.valid && mres.displacement.mapPath.empty() &&
                    std::fabs(mres.displacement.scale - 0.5f) < 1e-4f,
                "MaterialX procedural displacement metadata mismatch");
    const HostProceduralMaterialBinding& mb0 = mres.proceduralBindings[0];
    TEST_ASSERT(mb0.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] >= 0 &&
                    mb0.channelNode[static_cast<size_t>(ProceduralChannel::kRoughness)] >= 0 &&
                    mb0.channelNode[static_cast<size_t>(ProceduralChannel::kMetallic)] >= 0 &&
                    mb0.channelNode[static_cast<size_t>(ProceduralChannel::kBump)] >= 0 &&
                    mb0.channelNode[static_cast<size_t>(ProceduralChannel::kEmission)] >= 0 &&
                    mb0.channelNode[static_cast<size_t>(ProceduralChannel::kDisplacement)] >= 0,
                "MaterialX OpenPBR channels missing expected procedural bindings");

    SceneData mergeBase;
    for (int t = 0; t < 2; ++t) {
        HostTexture dummy{};
        dummy.width = 1u;
        dummy.height = 1u;
        dummy.rgba8 = {128u, 128u, 128u, 255u};
        mergeBase.textures.push_back(dummy);
        mergeBase.AddMaterial(MakePrincipledMaterial(Vec3f(0.5f), 0.0f, 0.5f));
        GpuProceduralNode dn{};
        dn.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        mergeBase.proceduralNodes.push_back(dn);
        mergeBase.proceduralRampStops.push_back(GpuColorRampStop{0.0f, 0.0f, 0.0f, 0.0f});
    }
    HostProceduralMaterialBinding db{};
    db.matId = 0u;
    db.channelNode[0] = 0;
    mergeBase.proceduralBindings.push_back(db);

    const uint32_t mergedMatId = AppendMaterialXResult(&mergeBase, mres);
    TEST_ASSERT(mergedMatId == 2u && mergeBase.proceduralBindings.size() == 2u,
                "AppendMaterialXResult did not preserve base offsets");
    const HostProceduralMaterialBinding& remappedBind = mergeBase.proceduralBindings.back();
    const int32_t remappedAlb =
        remappedBind.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)];
    TEST_ASSERT(remappedBind.matId == mergedMatId && remappedAlb >= 2,
                "AppendMaterialXResult did not remap binding matId / channelNode");
    const GpuProceduralNode& mixNode = mergeBase.proceduralNodes[static_cast<size_t>(remappedAlb)];
    TEST_ASSERT(mixNode.inputA >= 2 && mixNode.inputB >= 2,
                "AppendMaterialXResult did not remap node inputA/inputB");

    CompiledProceduralGraphs mtlxComp;
    TEST_ASSERT(CompileProceduralSceneGraphs(mergeBase, &mtlxComp),
                "CompileProceduralSceneGraphs failed after AppendMaterialXResult");
    {
        ProceduralEvalHostContext cL{}, cR{};
        cL.uv = Vec2f(0.15f, 0.5f);
        cL.pref = Point3f(0.2f, 0.5f, 0.0f);
        cR.uv = Vec2f(1.15f, 0.5f);
        cR.pref = Point3f(1.2f, 0.5f, 0.0f);
        Vec4f aL, aR, eL, eR;
        TEST_ASSERT(EvalHostProceduralChannel(mtlxComp, mergeBase.textures, mergedMatId,
                                              ProceduralChannel::kAlbedo, cL, &aL) &&
                        EvalHostProceduralChannel(mtlxComp, mergeBase.textures, mergedMatId,
                                                  ProceduralChannel::kAlbedo, cR, &aR) &&
                        EvalHostProceduralChannel(mtlxComp, mergeBase.textures, mergedMatId,
                                                  ProceduralChannel::kEmission, cL, &eL) &&
                        EvalHostProceduralChannel(mtlxComp, mergeBase.textures, mergedMatId,
                                                  ProceduralChannel::kEmission, cR, &eR),
                    "Merged MaterialX channel evaluation failed");
        TEST_ASSERT(aL.x > aR.x + 0.15f && eR.x > eL.x + 0.3f && eL.z > eR.z + 0.3f,
                    "Merged MaterialX UDIM / ramplr contrast mismatch");
    }

    const std::string usdPath = (tmpDir / "p32_l4_scene.usda").string();
    TempFileGuard gUsd(usdPath);
    {
        std::ofstream uf(usdPath);
        uf << "#usda 1.0\n"
           << "def Material \"UsdProcMat\" {\n"
           << "    token outputs:surface.connect = </UsdProcMat/Surf.outputs:surface>\n"
           << "    token outputs:displacement.connect = </UsdProcMat/Disp.outputs:displacement>\n"
           << "    def Shader \"Surf\" {\n"
           << "        uniform token info:id = \"UsdPreviewSurface\"\n"
           << "        color3f inputs:diffuseColor.connect = </UsdProcMat/MixCol.outputs:out>\n"
           << "        float inputs:roughness.connect = </UsdProcMat/FbmR.outputs:out>\n"
           << "        float inputs:metallic.connect = </UsdProcMat/FbmR.outputs:out>\n"
           << "        normal3f inputs:normal.connect = </UsdProcMat/NormTex.outputs:rgb>\n"
           << "        color3f inputs:emissiveColor.connect = </UsdProcMat/UdimTex.outputs:rgb>\n"
           << "        float inputs:opacity.connect = </UsdProcMat/RampCut.outputs:out>\n"
           << "        float inputs:opacityThreshold = 0.5\n"
           << "        float inputs:clearcoat = 0.4\n"
           << "    }\n"
           << "    def Shader \"PrimUV\" {\n"
           << "        uniform token info:id = \"UsdPrimvarReader_float2\"\n"
           << "        string inputs:varname = \"st\"\n"
           << "    }\n"
           << "    def Shader \"XformUV\" {\n"
           << "        uniform token info:id = \"UsdTransform2d\"\n"
           << "        float2 inputs:in.connect = </UsdProcMat/PrimUV.outputs:result>\n"
           << "        float2 inputs:scale = (1.0, 1.0)\n"
           << "        float inputs:rotation = 0.0\n"
           << "        float2 inputs:translation = (0.0, 0.0)\n"
           << "    }\n"
           << "    def Shader \"UdimTex\" {\n"
           << "        uniform token info:id = \"UsdUVTexture\"\n"
           << "        asset inputs:file = @p32_l4_udim.<UDIM>.png@\n"
           << "        token inputs:wrapS = \"mirror\"\n"
           << "        token inputs:wrapT = \"clamp\"\n"
           << "        token inputs:filtertype = \"closest\"\n"
           << "        float2 inputs:st.connect = </UsdProcMat/XformUV.outputs:result>\n"
           << "    }\n"
           << "    def Shader \"NormTex\" {\n"
           << "        uniform token info:id = \"UsdUVTexture\"\n"
           << "        asset inputs:file = @p32_l4_norm.png@\n"
           << "        token inputs:sourceColorSpace = \"raw\"\n"
           << "        float4 inputs:scale = (2, 2, 2, 1)\n"
           << "        float4 inputs:bias = (-1, -1, -1, 0)\n"
           << "        float2 inputs:st.connect = </UsdProcMat/PrimUV.outputs:result>\n"
           << "    }\n"
           << "    def Shader \"FbmR\" {\n"
           << "        uniform token info:id = \"ND_fractal3d_float\"\n"
           << "        int inputs:octaves = 3\n"
           << "    }\n"
           << "    def Shader \"RampCut\" {\n"
           << "        uniform token info:id = \"ND_ramplr_float\"\n"
           << "        float inputs:valuel = 0.0\n"
           << "        float inputs:valuer = 1.0\n"
           << "    }\n"
           << "    def Shader \"MixCol\" {\n"
           << "        uniform token info:id = \"ND_mix_color3\"\n"
           << "        color3f inputs:fg.connect = </UsdProcMat/UdimTex.outputs:rgb>\n"
           << "        color3f inputs:bg = (0.05, 0.85, 0.15)\n"
           << "        float inputs:mix = 0.8\n"
           << "    }\n"
           << "    def Shader \"Disp\" {\n"
           << "        uniform token info:id = \"ND_displacement_float\"\n"
           << "        float inputs:displacement.connect = </UsdProcMat/FbmR.outputs:out>\n"
           << "        float inputs:scale = 0.25\n"
           << "    }\n"
           << "}\n"
           << "def Material \"MtlxRefMat\" {\n"
           << "    asset mtlx:sourceAsset = @p32_l4_mat.mtlx@\n"
           << "}\n"
           << "def Mesh \"QuadUsd\" {\n"
           << "    rel material:binding = </UsdProcMat>\n"
           << "    point3f[] points = [(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)]\n"
           << "    int[] faceVertexCounts = [4]\n"
           << "    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           << "    float2[] primvars:st = [(0, 0), (2, 0), (2, 1), (0, 1)]\n"
           << "}\n"
           << "def Mesh \"QuadMtlx\" {\n"
           << "    rel material:binding = </MtlxRefMat>\n"
           << "    point3f[] points = [(3, 0, 0), (5, 0, 0), (5, 1, 0), (3, 1, 0)]\n"
           << "    int[] faceVertexCounts = [4]\n"
           << "    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           << "    float2[] primvars:st = [(0, 0), (2, 0), (2, 1), (0, 1)]\n"
           << "}\n";
    }

    SceneData usdScene;
    TEST_ASSERT(LoadSceneFromFile(usdPath, &usdScene), "Failed to load P32 USDA scene");
    TEST_ASSERT(usdScene.mesh.geom.size() >= 4u, "Expected 4 triangles in P32 USDA scene");
    const uint32_t uMat0 = usdScene.mesh.shading[0].matId;
    const uint32_t uMat1 = usdScene.mesh.shading[2].matId;
    const GpuMaterial& um0 = usdScene.materials[uMat0];

    TEST_ASSERT((um0.flags & kMatFlagProcedural) != 0u && (um0.flags & kMatFlagAlphaMask) != 0u,
                "USD procedural material missing flags");
    TEST_ASSERT(um0.normalTexId >= 0 &&
                    usdScene.textures[static_cast<size_t>(um0.normalTexId)].mipMode ==
                        TextureMipMode::kNormalToksvig,
                "USD normalmap missing kNormalToksvig");

    bool foundUsdUdimMirrorClamp = false;
    for (const HostTexture& ht : usdScene.textures) {
        if (ht.udim.Active() && ht.wrap == TextureWrap::kMirror &&
            ht.wrapV == TextureWrap::kClamp && ht.filter == TextureFilter::kPoint) {
            foundUsdUdimMirrorClamp = true;
            break;
        }
    }
    TEST_ASSERT(foundUsdUdimMirrorClamp, "USD UDIM mirror/clamp/closest texture missing");

    const float usdMtlxDispZ =
        std::max({std::fabs(usdScene.mesh.geom[2].v0.z), std::fabs(usdScene.mesh.geom[2].v1.z),
                  std::fabs(usdScene.mesh.geom[2].v2.z), std::fabs(usdScene.mesh.geom[3].v2.z)});
    TEST_ASSERT(usdMtlxDispZ > 0.005f, "USD referenced .mtlx procedural displacement did not run");

    CompiledProceduralGraphs usdComp;
    TEST_ASSERT(CompileProceduralSceneGraphs(usdScene, &usdComp, nullptr, true),
                "CompileProceduralSceneGraphs failed on USD scene");
    {
        ProceduralEvalHostContext cU1{}, cU2{};
        cU1.uv = Vec2f(0.15f, 0.25f);
        cU1.pref = Point3f(0.25f, 0.25f, 0.0f);
        cU2.uv = Vec2f(1.15f, 0.25f);
        cU2.pref = Point3f(1.25f, 0.25f, 0.0f);
        Vec4f a1, a2, o1, o2, m1, disp1;
        TEST_ASSERT(EvalHostProceduralChannel(usdComp, usdScene.textures, uMat0,
                                              ProceduralChannel::kAlbedo, cU1, &a1) &&
                        EvalHostProceduralChannel(usdComp, usdScene.textures, uMat0,
                                                  ProceduralChannel::kAlbedo, cU2, &a2) &&
                        EvalHostProceduralChannel(usdComp, usdScene.textures, uMat0,
                                                  ProceduralChannel::kOpacity, cU1, &o1) &&
                        EvalHostProceduralChannel(usdComp, usdScene.textures, uMat0,
                                                  ProceduralChannel::kOpacity, cU2, &o2) &&
                        EvalHostProceduralChannel(usdComp, usdScene.textures, uMat0,
                                                  ProceduralChannel::kMetallic, cU1, &m1) &&
                        EvalHostProceduralChannel(usdComp, usdScene.textures, uMat0,
                                                  ProceduralChannel::kDisplacement, cU1, &disp1),
                    "USD procedural channel evaluation failed");
        TEST_ASSERT(a1.x > a2.x + 0.2f && a2.z > a1.z + 0.2f && o1.x < 0.3f && o2.x > 0.7f,
                    "USD ND_mix/UDIM albedo or ND_ramplr opacity contrast failed");
        Vec4f mtlxAlb;
        TEST_ASSERT(EvalHostProceduralChannel(usdComp, usdScene.textures, uMat1,
                                              ProceduralChannel::kAlbedo, cU1, &mtlxAlb) &&
                        IsFinite(Vec3f(mtlxAlb.x, mtlxAlb.y, mtlxAlb.z)),
                    "USD .mtlx-referenced procedural channel evaluation failed");
    }

    {
        TEST_ASSERT(TryParseSceneName("cornell") == BuiltinSceneId::kCornell &&
                        TryParseSceneName("Material") == BuiltinSceneId::kMaterials &&
                        TryParseSceneName("many_lights") == BuiltinSceneId::kManyLights &&
                        TryParseSceneName("volumes") == BuiltinSceneId::kVolumes &&
                        TryParseSceneName("showcase") == BuiltinSceneId::kShowcase &&
                        !TryParseSceneName("bogus").has_value() &&
                        !TryParseSceneName("foo.pbrt").has_value(),
                    "TryParseSceneName strict check failed");
        TEST_ASSERT(TryParseBackendName("auto") == RayTraceBackend::kAuto &&
                        TryParseBackendName("OptiX") == RayTraceBackend::kOptiX &&
                        TryParseBackendName("cwbvh") == RayTraceBackend::kCWBVH8 &&
                        TryParseBackendName("CWBVH8") == RayTraceBackend::kCWBVH8 &&
                        !TryParseBackendName("bogus").has_value() &&
                        !TryParseBackendName("").has_value(),
                    "TryParseBackendName strict check failed");
        TEST_ASSERT(
            TryParseLensPresetName("double_gauss_50mm") == 1u &&
                TryParseLensPresetName("50mm") == 1u && TryParseLensPresetName("wide_22mm") == 2u &&
                TryParseLensPresetName("22mm") == 2u &&
                TryParseLensPresetName("tele_250mm") == 3u &&
                TryParseLensPresetName("250mm") == 3u && TryParseLensPresetName("none") == 0u &&
                !TryParseLensPresetName("bogus").has_value() &&
                !TryParseLensPresetName("lens.zmx").has_value(),
            "TryParseLensPresetName strict check failed");
        const std::string sceneChoices = FormatEnumCliChoices(kBuiltinSceneDescriptors);
        TEST_ASSERT(sceneChoices.find("cornell") != std::string::npos &&
                        sceneChoices.find("showcase") != std::string::npos,
                    "FormatEnumCliChoices mismatch");
    }

    std::printf("[PASS] TestP32LoaderProceduralAndTextureWiringHost\n");
    return true;
}

} // namespace pbrt_tests
