#include "test_harness.hpp"

#include "scene/animation.hpp"
#include "scene/loaders/gltf_loader.hpp"
#include "scene/loaders/loader_utils.hpp"
#include "scene/procedural_graph.hpp"
#include "scene/scene.hpp"
#include "scene/scene_loader.hpp"
#include "scene/texture.hpp"

#include <draco/compression/encode.h>
#include <meshoptimizer.h>

#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace pbrt_tests {

namespace {

using namespace pbrt;

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(std::string name) {
        dir = std::filesystem::path(PBRT_SOURCE_DIR) / "build" / std::move(name);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

std::string EncodeBase64(const uint8_t* data, size_t size) {
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((size + 2u) / 3u) * 4u);
    for (size_t i = 0; i < size; i += 3u) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = (i + 1u < size) ? data[i + 1u] : 0u;
        const uint32_t b2 = (i + 2u < size) ? data[i + 2u] : 0u;
        const uint32_t trip = (b0 << 16u) | (b1 << 8u) | b2;
        out.push_back(kAlphabet[(trip >> 18u) & 0x3Fu]);
        out.push_back(kAlphabet[(trip >> 12u) & 0x3Fu]);
        out.push_back((i + 1u < size) ? kAlphabet[(trip >> 6u) & 0x3Fu] : '=');
        out.push_back((i + 2u < size) ? kAlphabet[trip & 0x3Fu] : '=');
    }
    return out;
}

std::vector<uint8_t> EncodeRgbaPng(int w, int h, const std::vector<uint8_t>& rgba) {
    std::vector<uint8_t> out;
    auto cb = [](void* ctx, void* ptr, int sz) {
        auto* vec = static_cast<std::vector<uint8_t>*>(ctx);
        const auto* bytes = static_cast<const uint8_t*>(ptr);
        vec->insert(vec->end(), bytes, bytes + sz);
    };
    stbi_write_png_to_func(cb, &out, w, h, 4, rgba.data(), w * 4);
    return out;
}

std::vector<uint8_t> BuildMinimalKtx2Rgba8(uint32_t w, uint32_t h, const std::vector<uint8_t>& px) {
    std::vector<uint8_t> ktx(80u + 24u, 0u);
    static constexpr uint8_t kMagic[12] = {0xABu, 0x4Bu, 0x54u, 0x58u, 0x20u, 0x32u,
                                           0x30u, 0xBBu, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    std::memcpy(ktx.data(), kMagic, 12u);
    auto su32 = [&](size_t off, uint32_t v) { std::memcpy(ktx.data() + off, &v, 4u); };
    auto su64 = [&](size_t off, uint64_t v) { std::memcpy(ktx.data() + off, &v, 8u); };
    su32(12u, 37u);
    su32(16u, 1u);
    su32(20u, w);
    su32(24u, h);
    su32(28u, 0u);
    su32(32u, 1u);
    su32(36u, 1u);
    su32(40u, 1u);
    su32(44u, 0u);

    const uint32_t dfdOff = static_cast<uint32_t>(ktx.size());
    const uint32_t dfdLen = 44u;
    ktx.resize(dfdOff + dfdLen, 0u);
    su32(48u, dfdOff);
    su32(52u, dfdLen);
    su32(dfdOff, dfdLen);
    ktx[dfdOff + 4u + 2u] = 2u;
    ktx[dfdOff + 4u + 4u] = 40u;
    ktx[dfdOff + 4u + 8u] = 0u;
    ktx[dfdOff + 4u + 9u] = 1u;
    ktx[dfdOff + 4u + 10u] = 1u;
    ktx[dfdOff + 4u + 12u] = 3u;
    ktx[dfdOff + 4u + 13u] = 3u;

    const uint64_t lvlOff = ktx.size();
    ktx.insert(ktx.end(), px.begin(), px.end());
    su64(80u + 0u, lvlOff);
    su64(80u + 8u, px.size());
    su64(80u + 16u, px.size());
    return ktx;
}

bool WriteBinaryFile(const std::filesystem::path& p, const uint8_t* data, size_t size) {
    std::ofstream ofs(p, std::ios::binary);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    return ofs.good();
}

bool WriteTextFile(const std::filesystem::path& p, const std::string& text) {
    return WriteBinaryFile(p, reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

bool WriteGlbFile(const std::filesystem::path& p, const std::string& rawJson,
                  const std::vector<uint8_t>& rawBin) {
    std::string json = rawJson;
    while ((json.size() & 3u) != 0u) {
        json.push_back(' ');
    }
    std::vector<uint8_t> bin = rawBin;
    while ((bin.size() & 3u) != 0u) {
        bin.push_back(0u);
    }

    const uint32_t jsonLen = static_cast<uint32_t>(json.size());
    const uint32_t binLen = static_cast<uint32_t>(bin.size());
    const uint32_t totalLen = 12u + 8u + jsonLen + (binLen > 0u ? (8u + binLen) : 0u);

    std::vector<uint8_t> glb;
    glb.reserve(totalLen);
    auto pushU32 = [&](uint32_t v) {
        const size_t pos = glb.size();
        glb.resize(pos + 4u);
        std::memcpy(glb.data() + pos, &v, 4u);
    };
    pushU32(0x46546C67u);
    pushU32(2u);
    pushU32(totalLen);

    pushU32(jsonLen);
    pushU32(0x4E4F534Au);
    glb.insert(glb.end(), json.begin(), json.end());

    if (binLen > 0u) {
        pushU32(binLen);
        pushU32(0x004E4942u);
        glb.insert(glb.end(), bin.begin(), bin.end());
    }
    return WriteBinaryFile(p, glb.data(), glb.size());
}

void AppendBytesAligned4(std::vector<uint8_t>* buf, const void* src, size_t size,
                         size_t* outOffset) {
    while ((buf->size() & 3u) != 0u) {
        buf->push_back(0u);
    }
    *outOffset = buf->size();
    const auto* p = static_cast<const uint8_t*>(src);
    buf->insert(buf->end(), p, p + size);
}

bool NearF(float a, float b, float tol = 1e-3f) {
    return std::fabs(a - b) <= tol;
}

bool VerifyDracoGlbParity() {
    TempDirGuard tmp("p33_test_gltf_draco");
    const std::filesystem::path glbPath = tmp.dir / "draco_quad.glb";

    const float posData[12] = {
        0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 2.0f, 3.0f, 0.0f, 0.0f, 3.0f, 0.0f,
    };
    const float normData[12] = {
        0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f,
    };
    const float tanData[16] = {
        1.0f, 0.0f, 0.0f, -1.0f, 1.0f, 0.0f, 0.0f, -1.0f,
        1.0f, 0.0f, 0.0f, -1.0f, 1.0f, 0.0f, 0.0f, -1.0f,
    };
    const float uv0Data[8] = {0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};
    const float uv1Data[8] = {0.25f, 0.5f, 0.75f, 0.5f, 0.75f, 1.0f, 0.25f, 1.0f};
    const float colData[16] = {
        1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f,
    };

    draco::Mesh dmesh;
    dmesh.set_num_points(4);
    auto addAttr = [&](draco::GeometryAttribute::Type gt, int comps, const float* vals,
                       uint32_t uid) {
        draco::GeometryAttribute ga;
        ga.Init(gt, nullptr, static_cast<int8_t>(comps), draco::DT_FLOAT32, false,
                static_cast<int64_t>(comps) * sizeof(float), 0);
        const int attId = dmesh.AddAttribute(ga, true, 4);
        draco::PointAttribute* pa = dmesh.attribute(attId);
        pa->set_unique_id(uid);
        for (uint32_t i = 0; i < 4u; ++i) {
            pa->SetAttributeValue(draco::AttributeValueIndex(i), vals + i * comps);
        }
    };
    addAttr(draco::GeometryAttribute::POSITION, 3, posData, 1u);
    addAttr(draco::GeometryAttribute::NORMAL, 3, normData, 2u);
    addAttr(draco::GeometryAttribute::GENERIC, 4, tanData, 3u);
    addAttr(draco::GeometryAttribute::TEX_COORD, 2, uv0Data, 4u);
    addAttr(draco::GeometryAttribute::GENERIC, 2, uv1Data, 5u);
    addAttr(draco::GeometryAttribute::COLOR, 4, colData, 6u);
    dmesh.AddFace({draco::PointIndex(0), draco::PointIndex(1), draco::PointIndex(2)});
    dmesh.AddFace({draco::PointIndex(0), draco::PointIndex(2), draco::PointIndex(3)});

    draco::Encoder enc;
    enc.SetSpeedOptions(10, 10);
    enc.SetAttributeQuantization(draco::GeometryAttribute::POSITION, 0);
    enc.SetAttributeQuantization(draco::GeometryAttribute::NORMAL, 0);
    enc.SetAttributeQuantization(draco::GeometryAttribute::TEX_COORD, 0);
    enc.SetAttributeQuantization(draco::GeometryAttribute::COLOR, 0);
    enc.SetAttributeQuantization(draco::GeometryAttribute::GENERIC, 0);
    draco::EncoderBuffer encBuf;
    TEST_ASSERT(enc.EncodeMeshToBuffer(dmesh, &encBuf).ok(), "draco::Encoder failed");

    std::vector<uint8_t> bin(reinterpret_cast<const uint8_t*>(encBuf.data()),
                             reinterpret_cast<const uint8_t*>(encBuf.data()) + encBuf.size());
    std::ostringstream json;
    json << "{\n"
         << "  \"asset\": { \"version\": \"2.0\" },\n"
         << "  \"extensionsUsed\": [ \"KHR_draco_mesh_compression\" ],\n"
         << "  \"extensionsRequired\": [ \"KHR_draco_mesh_compression\" ],\n"
         << "  \"buffers\": [{ \"byteLength\": " << bin.size() << " }],\n"
         << "  \"bufferViews\": [{ \"buffer\": 0, \"byteOffset\": 0, \"byteLength\": " << bin.size()
         << " }],\n"
         << "  \"accessors\": [\n"
         << "    { \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" },\n"
         << "    { \"componentType\": 5126, \"count\": 4, \"type\": \"VEC3\", \"min\": [0,0,0], "
            "\"max\": [2,3,0] },\n"
         << "    { \"componentType\": 5126, \"count\": 4, \"type\": \"VEC3\" },\n"
         << "    { \"componentType\": 5126, \"count\": 4, \"type\": \"VEC4\" },\n"
         << "    { \"componentType\": 5126, \"count\": 4, \"type\": \"VEC2\" },\n"
         << "    { \"componentType\": 5126, \"count\": 4, \"type\": \"VEC2\" },\n"
         << "    { \"componentType\": 5126, \"count\": 4, \"type\": \"VEC4\" }\n"
         << "  ],\n"
         << "  \"meshes\": [{\n"
         << "    \"primitives\": [{\n"
         << "      \"attributes\": { \"POSITION\": 1, \"NORMAL\": 2, \"TANGENT\": 3, "
            "\"TEXCOORD_0\": 4, \"TEXCOORD_1\": 5, \"COLOR_0\": 6 },\n"
         << "      \"indices\": 0,\n"
         << "      \"extensions\": {\n"
         << "        \"KHR_draco_mesh_compression\": {\n"
         << "          \"bufferView\": 0,\n"
         << "          \"attributes\": { \"POSITION\": 1, \"NORMAL\": 2, \"TANGENT\": 3, "
            "\"TEXCOORD_0\": 4, \"TEXCOORD_1\": 5, \"COLOR_0\": 6 }\n"
         << "        }\n"
         << "      }\n"
         << "    }]\n"
         << "  }],\n"
         << "  \"nodes\": [{ \"mesh\": 0 }],\n"
         << "  \"scenes\": [{ \"nodes\": [0] }],\n"
         << "  \"scene\": 0\n"
         << "}\n";

    TEST_ASSERT(WriteGlbFile(glbPath, json.str(), bin), "Failed writing Draco GLB");

    SceneData scene;
    TEST_ASSERT(LoadGltfScene(glbPath.string(), &scene), "LoadGltfScene failed on Draco GLB");
    TEST_ASSERT(scene.mesh.geom.size() == 2u, "Draco GLB triangle count mismatch");
    TEST_ASSERT(scene.mesh.vertexExtra.size() == 2u, "Draco GLB vertexExtra count mismatch");

    Bounds3f bounds;
    for (const TriGeom& tg : scene.mesh.geom) {
        bounds.Expand(tg.v0);
        bounds.Expand(tg.v1);
        bounds.Expand(tg.v2);
    }
    TEST_ASSERT(NearF(bounds.pMin.x, 0.0f) && NearF(bounds.pMax.x, 2.0f) &&
                    NearF(bounds.pMin.y, 0.0f) && NearF(bounds.pMax.y, 3.0f),
                "Draco GLB decoded bounds mismatch");
    TEST_ASSERT(NearF(scene.mesh.shading[0].n0.z, 1.0f), "Draco normal mismatch");

    const TriVertexExtra& ve0 = scene.mesh.vertexExtra[0];
    TEST_ASSERT((ve0.extraFlags & kTriExtraTangents) != 0u &&
                    (ve0.extraFlags & kTriExtraUv1) != 0u && (ve0.extraFlags & kTriExtraVcol) != 0u,
                "Draco decoded extraFlags missing tangent/uv1/vcol");
    TEST_ASSERT(NearF(ve0.tangent0.w, -1.0f), "Draco tangent sign mismatch");
    bool foundCornerVcol = false;
    for (size_t ti = 0; ti < scene.mesh.geom.size(); ++ti) {
        const TriGeom& g = scene.mesh.geom[ti];
        const TriVertexExtra& ve = scene.mesh.vertexExtra[ti];
        const Point3f pts[3] = {g.v0, g.v1, g.v2};
        const Vec2f uv1s[3] = {ve.uv1_0, ve.uv1_1, ve.uv1_2};
        const uint32_t vcols[3] = {ve.vcol0, ve.vcol1, ve.vcol2};
        for (int c = 0; c < 3; ++c) {
            if (NearF(pts[c].x, 2.0f) && NearF(pts[c].y, 3.0f)) {
                TEST_ASSERT(NearF(uv1s[c].x, 0.75f) && NearF(uv1s[c].y, 1.0f),
                            "Draco corner UV1 mismatch");
                const uint32_t r = vcols[c] & 0xFFu;
                const uint32_t b = (vcols[c] >> 16u) & 0xFFu;
                TEST_ASSERT(r == 0u && b == 255u, "Draco corner COLOR_0 blue mismatch");
                foundCornerVcol = true;
            }
        }
    }
    TEST_ASSERT(foundCornerVcol, "Draco corner vertex missing in faces");
    return true;
}

bool VerifyMeshoptGlbParity() {
    TempDirGuard tmp("p33_test_gltf_meshopt");
    const std::filesystem::path glbPath = tmp.dir / "meshopt.glb";

    const float pos[12] = {
        -1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 2.0f, 0.0f, -1.0f, 2.0f, 0.0f,
    };
    const float normsIn[16] = {
        0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f,
    };
    std::vector<int8_t> normOct(16u);
    meshopt_encodeFilterOct(normOct.data(), 4u, 4u, 8, normsIn);

    const uint16_t indices[6] = {0u, 1u, 2u, 0u, 2u, 3u};

    std::vector<uint8_t> posEnc(meshopt_encodeVertexBufferBound(4u, 12u));
    const size_t posEncSize =
        meshopt_encodeVertexBuffer(posEnc.data(), posEnc.size(), pos, 4u, 12u);
    posEnc.resize(posEncSize);

    std::vector<uint8_t> normEnc(meshopt_encodeVertexBufferBound(4u, 4u));
    const size_t normEncSize =
        meshopt_encodeVertexBuffer(normEnc.data(), normEnc.size(), normOct.data(), 4u, 4u);
    normEnc.resize(normEncSize);

    std::vector<uint8_t> idxEnc(meshopt_encodeIndexBufferBound(6u, 4u));
    const size_t idxEncSize = meshopt_encodeIndexBuffer(idxEnc.data(), idxEnc.size(), indices, 6u);
    idxEnc.resize(idxEncSize);
    TEST_ASSERT(posEncSize > 0u && normEncSize > 0u && idxEncSize > 0u,
                "meshopt encoder returned empty output");

    std::vector<uint8_t> bin;
    size_t posOff = 0u, normOff = 0u, idxOff = 0u;
    AppendBytesAligned4(&bin, posEnc.data(), posEnc.size(), &posOff);
    AppendBytesAligned4(&bin, normEnc.data(), normEnc.size(), &normOff);
    AppendBytesAligned4(&bin, idxEnc.data(), idxEnc.size(), &idxOff);

    std::ostringstream json;
    json << "{\n"
         << "  \"asset\": { \"version\": \"2.0\" },\n"
         << "  \"extensionsUsed\": [ \"EXT_meshopt_compression\" ],\n"
         << "  \"extensionsRequired\": [ \"EXT_meshopt_compression\" ],\n"
         << "  \"buffers\": [\n"
         << "    { \"byteLength\": " << bin.size() << " },\n"
         << "    { \"byteLength\": 76 }\n"
         << "  ],\n"
         << "  \"bufferViews\": [\n"
         << "    { \"buffer\": 1, \"byteOffset\": 0, \"byteLength\": 48, \"byteStride\": 12,\n"
         << "      \"extensions\": { \"EXT_meshopt_compression\": { \"buffer\": 0, "
            "\"byteOffset\": "
         << posOff << ", \"byteLength\": " << posEnc.size()
         << ", \"byteStride\": 12, \"count\": 4, \"mode\": \"ATTRIBUTES\" } } },\n"
         << "    { \"buffer\": 1, \"byteOffset\": 48, \"byteLength\": 16, \"byteStride\": 4,\n"
         << "      \"extensions\": { \"EXT_meshopt_compression\": { \"buffer\": 0, "
            "\"byteOffset\": "
         << normOff << ", \"byteLength\": " << normEnc.size()
         << ", \"byteStride\": 4, \"count\": 4, \"mode\": \"ATTRIBUTES\", \"filter\": "
            "\"OCTAHEDRAL\" } } },\n"
         << "    { \"buffer\": 1, \"byteOffset\": 64, \"byteLength\": 12,\n"
         << "      \"extensions\": { \"EXT_meshopt_compression\": { \"buffer\": 0, "
            "\"byteOffset\": "
         << idxOff << ", \"byteLength\": " << idxEnc.size()
         << ", \"byteStride\": 2, \"count\": 6, \"mode\": \"TRIANGLES\" } } }\n"
         << "  ],\n"
         << "  \"accessors\": [\n"
         << "    { \"bufferView\": 0, \"componentType\": 5126, \"count\": 4, \"type\": \"VEC3\", "
            "\"min\": [-1,0,0], \"max\": [1,2,0] },\n"
         << "    { \"bufferView\": 1, \"componentType\": 5120, \"normalized\": true, \"count\": "
            "4, \"type\": \"VEC3\" },\n"
         << "    { \"bufferView\": 2, \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" "
            "}\n"
         << "  ],\n"
         << "  \"meshes\": [{ \"primitives\": [{ \"attributes\": { \"POSITION\": 0, \"NORMAL\": 1 "
            "}, \"indices\": 2 }] }],\n"
         << "  \"nodes\": [{ \"mesh\": 0 }],\n"
         << "  \"scenes\": [{ \"nodes\": [0] }],\n"
         << "  \"scene\": 0\n"
         << "}\n";

    TEST_ASSERT(WriteGlbFile(glbPath, json.str(), bin), "Failed writing meshopt GLB");

    SceneData scene;
    TEST_ASSERT(LoadGltfScene(glbPath.string(), &scene), "LoadGltfScene failed on meshopt GLB");
    TEST_ASSERT(scene.mesh.geom.size() == 2u, "Meshopt GLB triangle count mismatch");

    Bounds3f bounds;
    for (const TriGeom& tg : scene.mesh.geom) {
        bounds.Expand(tg.v0);
        bounds.Expand(tg.v1);
        bounds.Expand(tg.v2);
    }
    TEST_ASSERT(NearF(bounds.pMin.x, -1.0f) && NearF(bounds.pMax.x, 1.0f) &&
                    NearF(bounds.pMin.y, 0.0f) && NearF(bounds.pMax.y, 2.0f),
                "Meshopt GLB decoded positions mismatch");
    TEST_ASSERT(NearF(scene.mesh.shading[0].n0.z, 1.0f, 2e-2f),
                "Meshopt octahedral normal filter decode mismatch");
    return true;
}

bool VerifyDataUriWebpKtx2Textures() {
    TempDirGuard tmp("p33_test_gltf_tex");

    const std::vector<uint8_t> pngPx = {
        255u, 0u, 0u, 255u, 0u, 255u, 0u, 255u, 0u, 0u, 255u, 255u, 255u, 255u, 0u, 255u,
    };
    const std::vector<uint8_t> pngBytes = EncodeRgbaPng(2, 2, pngPx);
    const std::string dataUri =
        std::string("data:image/png;base64,") + EncodeBase64(pngBytes.data(), pngBytes.size());

    const std::vector<uint8_t> webpBytes = {
        0x52u, 0x49u, 0x46u, 0x46u, 0x44u, 0x00u, 0x00u, 0x00u, 0x57u, 0x45u, 0x42u, 0x50u, 0x56u,
        0x50u, 0x38u, 0x4Cu, 0x38u, 0x00u, 0x00u, 0x00u, 0x2Fu, 0x07u, 0x40u, 0x00u, 0x10u, 0x5Fu,
        0x20u, 0x16u, 0x4Cu, 0x71u, 0xF7u, 0x48u, 0x1Au, 0x19u, 0x81u, 0x40u, 0x8Au, 0x87u, 0x08u,
        0x67u, 0x02u, 0x49u, 0x1Bu, 0x5Bu, 0x3Du, 0xDEu, 0x79u, 0xBBu, 0xC7u, 0x8Au, 0x7Fu, 0x10u,
        0x50u, 0xD2u, 0x20u, 0x55u, 0xD2u, 0x20u, 0x15u, 0x04u, 0x01u, 0x24u, 0x0Au, 0xB1u, 0xE4u,
        0xB4u, 0xC1u, 0x52u, 0x1Bu, 0x8Cu, 0x1Au, 0xD1u, 0xFFu, 0xC0u, 0x1Eu, 0x33u,
    };
    TEST_ASSERT(WriteBinaryFile(tmp.dir / "tex_webp.webp", webpBytes.data(), webpBytes.size()),
                "Failed writing test webp");

    const std::vector<uint8_t> ktxPx = {20u, 80u, 240u, 200u, 250u, 10u, 30u, 255u};
    const std::vector<uint8_t> ktxBytes = BuildMinimalKtx2Rgba8(2u, 1u, ktxPx);
    TEST_ASSERT(WriteBinaryFile(tmp.dir / "tex_basisu.ktx2", ktxBytes.data(), ktxBytes.size()),
                "Failed writing test ktx2");

    const float verts[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    const std::string triB64 = EncodeBase64(reinterpret_cast<const uint8_t*>(verts), sizeof(verts));

    std::ostringstream gltf;
    gltf << "{\n"
         << "  \"asset\": { \"version\": \"2.0\" },\n"
         << "  \"extensionsUsed\": [ \"EXT_texture_webp\", \"KHR_texture_basisu\" ],\n"
         << "  \"buffers\": [{ \"uri\": \"data:application/octet-stream;base64," << triB64
         << "\", \"byteLength\": 36 }],\n"
         << "  \"bufferViews\": [{ \"buffer\": 0, \"byteOffset\": 0, \"byteLength\": 36 }],\n"
         << "  \"accessors\": [{ \"bufferView\": 0, \"componentType\": 5126, \"count\": 3, "
            "\"type\": \"VEC3\" }],\n"
         << "  \"images\": [\n"
         << "    { \"uri\": \"" << dataUri << "\" },\n"
         << "    { \"uri\": \"tex_webp.webp\" },\n"
         << "    { \"uri\": \"tex_basisu.ktx2\" }\n"
         << "  ],\n"
         << "  \"textures\": [\n"
         << "    { \"source\": 0 },\n"
         << "    { \"extensions\": { \"EXT_texture_webp\": { \"source\": 1 } } },\n"
         << "    { \"extensions\": { \"KHR_texture_basisu\": { \"source\": 2 } } }\n"
         << "  ],\n"
         << "  \"materials\": [\n"
         << "    { \"pbrMetallicRoughness\": { \"baseColorTexture\": { \"index\": 0 } } },\n"
         << "    { \"pbrMetallicRoughness\": { \"baseColorTexture\": { \"index\": 1 } } },\n"
         << "    { \"pbrMetallicRoughness\": { \"baseColorTexture\": { \"index\": 2 } } }\n"
         << "  ],\n"
         << "  \"meshes\": [{ \"primitives\": [\n"
         << "    { \"attributes\": { \"POSITION\": 0 }, \"material\": 0 },\n"
         << "    { \"attributes\": { \"POSITION\": 0 }, \"material\": 1 },\n"
         << "    { \"attributes\": { \"POSITION\": 0 }, \"material\": 2 }\n"
         << "  ] }],\n"
         << "  \"nodes\": [{ \"mesh\": 0 }],\n"
         << "  \"scenes\": [{ \"nodes\": [0] }],\n"
         << "  \"scene\": 0\n"
         << "}\n";

    const std::filesystem::path gltfPath = tmp.dir / "tex_formats.gltf";
    TEST_ASSERT(WriteTextFile(gltfPath, gltf.str()), "Failed writing tex_formats.gltf");

    SceneData scene;
    TEST_ASSERT(LoadGltfScene(gltfPath.string(), &scene), "LoadGltfScene failed on tex_formats");
    TEST_ASSERT(scene.materials.size() >= 4u, "Expected default + 3 materials");

    const GpuMaterial& mData = scene.materials[1];
    const GpuMaterial& mWebp = scene.materials[2];
    const GpuMaterial& mKtx2 = scene.materials[3];
    TEST_ASSERT(mData.albedoTexId >= 0 && mWebp.albedoTexId >= 0 && mKtx2.albedoTexId >= 0,
                "Expected data:/webp/ktx2 albedoTexId >= 0");

    const HostTexture& tData = scene.textures[static_cast<size_t>(mData.albedoTexId)];
    TEST_ASSERT(tData.width == 2u && tData.height == 2u &&
                    tData.FetchLinearTexel(0u, 0u).x > 0.99f &&
                    tData.FetchLinearTexel(1u, 0u).y > 0.99f,
                "data: base64 PNG pixel mismatch");

    const HostTexture& tWebp = scene.textures[static_cast<size_t>(mWebp.albedoTexId)];
    TEST_ASSERT(tWebp.width == 8u && tWebp.height == 2u && !tWebp.rgba8.empty() &&
                    tWebp.rgba8[0] == 50u && tWebp.rgba8[1] == 40u && tWebp.rgba8[2] == 60u &&
                    tWebp.rgba8[3] == 200u,
                "EXT_texture_webp decoded texel mismatch");

    const HostTexture& tKtx2 = scene.textures[static_cast<size_t>(mKtx2.albedoTexId)];
    TEST_ASSERT(tKtx2.width == 2u && tKtx2.height == 1u &&
                    NearF(tKtx2.FetchLinearTexel(1u, 0u).x, SRGBToLinear(250.0f / 255.0f), 1e-2f),
                "KHR_texture_basisu decoded texel mismatch");
    return true;
}

bool VerifyPerTextureUv1AndTransforms() {
    TempDirGuard tmp("p33_test_gltf_uv1");
    const std::filesystem::path glbPath = tmp.dir / "uv1_transforms.glb";

    const std::vector<uint8_t> quadPng = EncodeRgbaPng(2, 2,
                                                       {
                                                           255u,
                                                           0u,
                                                           0u,
                                                           50u,
                                                           0u,
                                                           255u,
                                                           0u,
                                                           220u,
                                                           0u,
                                                           0u,
                                                           255u,
                                                           255u,
                                                           255u,
                                                           255u,
                                                           0u,
                                                           128u,
                                                       });
    const std::vector<uint8_t> mrPng = EncodeRgbaPng(2, 2,
                                                     {
                                                         0u,
                                                         64u,
                                                         255u,
                                                         255u,
                                                         0u,
                                                         200u,
                                                         30u,
                                                         255u,
                                                         0u,
                                                         255u,
                                                         0u,
                                                         255u,
                                                         0u,
                                                         128u,
                                                         128u,
                                                         255u,
                                                     });

    struct Vert {
        float p[3];
        float u0[2];
        float u1[2];
    };
    const Vert verts[3] = {
        {{0.0f, 0.0f, 0.0f}, {0.1f, 0.1f}, {0.8f, 0.8f}},
        {{1.0f, 0.0f, 0.0f}, {0.2f, 0.1f}, {0.9f, 0.8f}},
        {{0.0f, 1.0f, 0.0f}, {0.1f, 0.2f}, {0.8f, 0.9f}},
    };

    std::vector<uint8_t> bin;
    size_t vOff = 0u, png0Off = 0u, png1Off = 0u;
    AppendBytesAligned4(&bin, verts, sizeof(verts), &vOff);
    AppendBytesAligned4(&bin, quadPng.data(), quadPng.size(), &png0Off);
    AppendBytesAligned4(&bin, mrPng.data(), mrPng.size(), &png1Off);

    std::ostringstream json;
    json << "{\n"
         << "  \"asset\": { \"version\": \"2.0\" },\n"
         << "  \"extensionsUsed\": [ \"KHR_texture_transform\", \"KHR_materials_clearcoat\" ],\n"
         << "  \"buffers\": [{ \"byteLength\": " << bin.size() << " }],\n"
         << "  \"bufferViews\": [\n"
         << "    { \"buffer\": 0, \"byteOffset\": " << vOff << ", \"byteLength\": " << sizeof(verts)
         << ", \"byteStride\": " << sizeof(Vert) << " },\n"
         << "    { \"buffer\": 0, \"byteOffset\": " << png0Off
         << ", \"byteLength\": " << quadPng.size() << " },\n"
         << "    { \"buffer\": 0, \"byteOffset\": " << png1Off
         << ", \"byteLength\": " << mrPng.size() << " }\n"
         << "  ],\n"
         << "  \"accessors\": [\n"
         << "    { \"bufferView\": 0, \"byteOffset\": 0, \"componentType\": 5126, \"count\": 3, "
            "\"type\": \"VEC3\" },\n"
         << "    { \"bufferView\": 0, \"byteOffset\": 12, \"componentType\": 5126, \"count\": 3, "
            "\"type\": \"VEC2\" },\n"
         << "    { \"bufferView\": 0, \"byteOffset\": 20, \"componentType\": 5126, \"count\": 3, "
            "\"type\": \"VEC2\" }\n"
         << "  ],\n"
         << "  \"samplers\": [{ \"magFilter\": 9728, \"minFilter\": 9728, \"wrapS\": 33071, "
            "\"wrapT\": 33071 }],\n"
         << "  \"images\": [\n"
         << "    { \"bufferView\": 1, \"mimeType\": \"image/png\" },\n"
         << "    { \"bufferView\": 2, \"mimeType\": \"image/png\" }\n"
         << "  ],\n"
         << "  \"textures\": [\n"
         << "    { \"sampler\": 0, \"source\": 0 },\n"
         << "    { \"sampler\": 0, \"source\": 1 }\n"
         << "  ],\n"
         << "  \"materials\": [{\n"
         << "    \"alphaMode\": \"MASK\", \"alphaCutoff\": 0.5,\n"
         << "    \"pbrMetallicRoughness\": {\n"
         << "      \"baseColorFactor\": [1, 1, 1, 1],\n"
         << "      \"metallicFactor\": 1.0,\n"
         << "      \"roughnessFactor\": 1.0,\n"
         << "      \"baseColorTexture\": {\n"
         << "        \"index\": 0, \"texCoord\": 0,\n"
         << "        \"extensions\": { \"KHR_texture_transform\": { \"offset\": [0.6, 0.0], "
            "\"scale\": [1.0, 1.0] } }\n"
         << "      },\n"
         << "      \"metallicRoughnessTexture\": {\n"
         << "        \"index\": 1, \"texCoord\": 1,\n"
         << "        \"extensions\": { \"KHR_texture_transform\": { \"offset\": [-0.7, -0.7], "
            "\"scale\": [1.0, 1.0] } }\n"
         << "      }\n"
         << "    },\n"
         << "    \"extensions\": {\n"
         << "      \"KHR_materials_clearcoat\": {\n"
         << "        \"clearcoatFactor\": 1.0,\n"
         << "        \"clearcoatTexture\": { \"index\": 1, \"texCoord\": 1 }\n"
         << "      }\n"
         << "    }\n"
         << "  }],\n"
         << "  \"meshes\": [{ \"primitives\": [{ \"attributes\": { \"POSITION\": 0, "
            "\"TEXCOORD_0\": 1, \"TEXCOORD_1\": 2 }, \"material\": 0 }] }],\n"
         << "  \"nodes\": [{ \"mesh\": 0 }],\n"
         << "  \"scenes\": [{ \"nodes\": [0] }],\n"
         << "  \"scene\": 0\n"
         << "}\n";

    TEST_ASSERT(WriteGlbFile(glbPath, json.str(), bin), "Failed writing uv1_transforms.glb");

    SceneData scene;
    TEST_ASSERT(LoadGltfScene(glbPath.string(), &scene), "LoadGltfScene failed on uv1_transforms");
    TEST_ASSERT(scene.mesh.shading.size() == 1u && scene.mesh.vertexExtra.size() == 1u,
                "Expected 1 triangle with vertexExtra");
    TEST_ASSERT(NearF(scene.mesh.shading[0].uv0.x, 0.1f) &&
                    NearF(scene.mesh.shading[0].uv0.y, 0.1f),
                "Raw TEXCOORD_0 should remain untransformed in TriShading");
    TEST_ASSERT((scene.mesh.vertexExtra[0].extraFlags & kTriExtraUv1) != 0u &&
                    NearF(scene.mesh.vertexExtra[0].uv1_0.x, 0.8f) &&
                    NearF(scene.mesh.vertexExtra[0].uv1_0.y, 0.8f),
                "Raw TEXCOORD_1 missing or altered in TriVertexExtra");

    CompiledProceduralGraphs compiled;
    std::string err;
    TEST_ASSERT(CompileProceduralSceneGraphs(scene, &compiled, &err),
                ("CompileProceduralSceneGraphs failed: " + err).c_str());

    const uint32_t matId = scene.mesh.shading[0].matId;
    ProceduralEvalHostContext ctx;
    ctx.uv = Vec2f(0.1f, 0.1f);
    ctx.uv1 = Vec2f(0.8f, 0.8f);

    Vec4f albVal{}, roughVal{}, metalVal{}, opVal{}, ccVal{};
    TEST_ASSERT(EvalHostProceduralChannel(compiled, scene.textures, matId,
                                          ProceduralChannel::kAlbedo, ctx, &albVal),
                "EvalHostProceduralChannel kAlbedo failed");
    TEST_ASSERT(EvalHostProceduralChannel(compiled, scene.textures, matId,
                                          ProceduralChannel::kRoughness, ctx, &roughVal),
                "EvalHostProceduralChannel kRoughness failed");
    TEST_ASSERT(EvalHostProceduralChannel(compiled, scene.textures, matId,
                                          ProceduralChannel::kMetallic, ctx, &metalVal),
                "EvalHostProceduralChannel kMetallic failed");
    TEST_ASSERT(EvalHostProceduralChannel(compiled, scene.textures, matId,
                                          ProceduralChannel::kOpacity, ctx, &opVal),
                "EvalHostProceduralChannel kOpacity failed");
    TEST_ASSERT(EvalHostProceduralChannel(compiled, scene.textures, matId,
                                          ProceduralChannel::kClearcoat, ctx, &ccVal),
                "EvalHostProceduralChannel kClearcoat failed");

    TEST_ASSERT(albVal.y > 0.95f && albVal.x < 0.05f,
                "kAlbedo with KHR_texture_transform on UV0 sampled wrong quadrant");
    TEST_ASSERT(NearF(opVal.x, 220.0f / 255.0f, 2e-2f),
                "kOpacity with kProcGraphFlagOpacityAlphaW mismatch");
    TEST_ASSERT(NearF(roughVal.x, 64.0f / 255.0f, 2e-2f),
                "kRoughness with KHR_texture_transform on UV1 sampled wrong quadrant");
    TEST_ASSERT(NearF(metalVal.x, 1.0f, 2e-2f),
                "kMetallic with KHR_texture_transform on UV1 sampled wrong quadrant");
    TEST_ASSERT(NearF(ccVal.x, 0.0f, 2e-2f), "kClearcoat on UV1 without transform mismatch");
    return true;
}

bool VerifyColor0AndAlphaMaskBlend() {
    TempDirGuard tmp("p33_test_gltf_vcol");
    const std::filesystem::path glbPath = tmp.dir / "vcol.glb";

    struct VColVert {
        float p[3];
        float c[4];
    };
    const VColVert verts[9] = {
        {{0, 0, 0}, {1.0f, 0.2f, 0.1f, 0.9f}}, {{1, 0, 0}, {1.0f, 0.2f, 0.1f, 0.9f}},
        {{0, 1, 0}, {1.0f, 0.2f, 0.1f, 0.9f}}, {{2, 0, 0}, {0.2f, 0.8f, 0.2f, 0.1f}},
        {{3, 0, 0}, {0.2f, 0.8f, 0.2f, 0.1f}}, {{2, 1, 0}, {0.2f, 0.8f, 0.2f, 0.1f}},
        {{4, 0, 0}, {0.3f, 0.4f, 0.9f, 0.4f}}, {{5, 0, 0}, {0.3f, 0.4f, 0.9f, 0.4f}},
        {{4, 1, 0}, {0.3f, 0.4f, 0.9f, 0.4f}},
    };

    std::vector<uint8_t> bin(reinterpret_cast<const uint8_t*>(verts),
                             reinterpret_cast<const uint8_t*>(verts) + sizeof(verts));

    std::ostringstream json;
    json << "{\n"
         << "  \"asset\": { \"version\": \"2.0\" },\n"
         << "  \"buffers\": [{ \"byteLength\": " << bin.size() << " }],\n"
         << "  \"bufferViews\": [\n"
         << "    { \"buffer\": 0, \"byteOffset\": 0, \"byteLength\": " << 6u * sizeof(VColVert)
         << ", \"byteStride\": " << sizeof(VColVert) << " },\n"
         << "    { \"buffer\": 0, \"byteOffset\": " << 6u * sizeof(VColVert)
         << ", \"byteLength\": " << 3u * sizeof(VColVert)
         << ", \"byteStride\": " << sizeof(VColVert) << " }\n"
         << "  ],\n"
         << "  \"accessors\": [\n"
         << "    { \"bufferView\": 0, \"byteOffset\": 0, \"componentType\": 5126, \"count\": 6, "
            "\"type\": \"VEC3\" },\n"
         << "    { \"bufferView\": 0, \"byteOffset\": 12, \"componentType\": 5126, \"count\": 6, "
            "\"type\": \"VEC4\" },\n"
         << "    { \"bufferView\": 1, \"byteOffset\": 0, \"componentType\": 5126, \"count\": 3, "
            "\"type\": \"VEC3\" },\n"
         << "    { \"bufferView\": 1, \"byteOffset\": 12, \"componentType\": 5126, \"count\": 3, "
            "\"type\": \"VEC4\" }\n"
         << "  ],\n"
         << "  \"materials\": [\n"
         << "    { \"alphaMode\": \"MASK\", \"alphaCutoff\": 0.5, \"pbrMetallicRoughness\": { "
            "\"baseColorFactor\": [1,1,1,1] } },\n"
         << "    { \"alphaMode\": \"BLEND\", \"pbrMetallicRoughness\": { \"baseColorFactor\": "
            "[1,1,1,1] } }\n"
         << "  ],\n"
         << "  \"meshes\": [{ \"primitives\": [\n"
         << "    { \"attributes\": { \"POSITION\": 0, \"COLOR_0\": 1 }, \"material\": 0 },\n"
         << "    { \"attributes\": { \"POSITION\": 2, \"COLOR_0\": 3 }, \"material\": 1 }\n"
         << "  ] }],\n"
         << "  \"nodes\": [{ \"mesh\": 0 }],\n"
         << "  \"scenes\": [{ \"nodes\": [0] }],\n"
         << "  \"scene\": 0\n"
         << "}\n";

    TEST_ASSERT(WriteGlbFile(glbPath, json.str(), bin), "Failed writing vcol.glb");

    SceneData scene;
    TEST_ASSERT(LoadGltfScene(glbPath.string(), &scene), "LoadGltfScene failed on vcol.glb");
    TEST_ASSERT(scene.mesh.geom.size() == 2u,
                "Expected masked alpha<cutoff COLOR_0 tri to be culled (2 tris remaining)");
    TEST_ASSERT(scene.mesh.vertexExtra.size() == 2u &&
                    (scene.mesh.vertexExtra[0].extraFlags & kTriExtraVcol) != 0u,
                "COLOR_0 did not populate kTriExtraVcol");

    const uint32_t expected0 = PackVertexColorRGBA8(1.0f, 0.2f, 0.1f, 0.9f);
    TEST_ASSERT(scene.mesh.vertexExtra[0].vcol0 == expected0,
                "Packed COLOR_0 RGBA8 mismatch on surviving triangle");

    const uint32_t blendMatId = scene.mesh.shading[1].matId;
    TEST_ASSERT(NearF(scene.materials[blendMatId].opacity, 0.4f, 1e-2f),
                "COLOR_0 alpha not folded into alphaMode BLEND opacity");
    return true;
}

bool VerifyMaterialsExtensionsPrecedenceVariants() {
    TempDirGuard tmp("p33_test_gltf_mats");
    const std::filesystem::path glbPath = tmp.dir / "mats.glb";

    const std::vector<uint8_t> sgPng = EncodeRgbaPng(1, 1, {128u, 64u, 255u, 64u});
    const std::vector<uint8_t> grayPng = EncodeRgbaPng(1, 1, {180u, 120u, 80u, 150u});
    const float tri[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};

    std::vector<uint8_t> bin;
    size_t vOff = 0u, sgOff = 0u, grayOff = 0u;
    AppendBytesAligned4(&bin, tri, sizeof(tri), &vOff);
    AppendBytesAligned4(&bin, sgPng.data(), sgPng.size(), &sgOff);
    AppendBytesAligned4(&bin, grayPng.data(), grayPng.size(), &grayOff);

    std::ostringstream json;
    json << "{\n"
         << "  \"asset\": { \"version\": \"2.0\" },\n"
         << "  \"extensionsUsed\": [\n"
         << "    \"KHR_materials_pbrSpecularGlossiness\", \"KHR_materials_unlit\",\n"
         << "    \"KHR_materials_clearcoat\", \"KHR_materials_sheen\",\n"
         << "    \"KHR_materials_iridescence\", \"KHR_materials_anisotropy\",\n"
         << "    \"KHR_materials_specular\", \"KHR_materials_transmission\",\n"
         << "    \"KHR_materials_volume\", \"KHR_materials_diffuse_transmission\",\n"
         << "    \"KHR_materials_variants\", \"KHR_materials_emissive_strength\"\n"
         << "  ],\n"
         << "  \"extensions\": { \"KHR_materials_variants\": { \"variants\": [ { \"name\": "
            "\"Day\" }, { \"name\": \"Night\" } ] } },\n"
         << "  \"buffers\": [{ \"byteLength\": " << bin.size() << " }],\n"
         << "  \"bufferViews\": [\n"
         << "    { \"buffer\": 0, \"byteOffset\": " << vOff << ", \"byteLength\": " << sizeof(tri)
         << " },\n"
         << "    { \"buffer\": 0, \"byteOffset\": " << sgOff << ", \"byteLength\": " << sgPng.size()
         << " },\n"
         << "    { \"buffer\": 0, \"byteOffset\": " << grayOff
         << ", \"byteLength\": " << grayPng.size() << " }\n"
         << "  ],\n"
         << "  \"accessors\": [{ \"bufferView\": 0, \"componentType\": 5126, \"count\": 3, "
            "\"type\": \"VEC3\" }],\n"
         << "  \"images\": [\n"
         << "    { \"bufferView\": 1, \"mimeType\": \"image/png\" },\n"
         << "    { \"bufferView\": 2, \"mimeType\": \"image/png\" }\n"
         << "  ],\n"
         << "  \"textures\": [ { \"source\": 0 }, { \"source\": 1 } ],\n"
         << "  \"materials\": [\n"
         << "    {\n"
         << "      \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.05,0.05,0.05,1], "
            "\"metallicFactor\": 1.0 },\n"
         << "      \"extensions\": {\n"
         << "        \"KHR_materials_pbrSpecularGlossiness\": {\n"
         << "          \"diffuseFactor\": [0.9, 0.2, 0.1, 1.0],\n"
         << "          \"specularFactor\": [0.5, 0.6, 0.7],\n"
         << "          \"glossinessFactor\": 0.8,\n"
         << "          \"specularGlossinessTexture\": { \"index\": 0 }\n"
         << "        }\n"
         << "      }\n"
         << "    },\n"
         << "    {\n"
         << "      \"occlusionTexture\": { \"index\": 1, \"strength\": 0.65 },\n"
         << "      \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.8,0.8,0.8,1], "
            "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.25 },\n"
         << "      \"extensions\": {\n"
         << "        \"KHR_materials_transmission\": { \"transmissionFactor\": 0.6, "
            "\"transmissionTexture\": { \"index\": 1 } },\n"
         << "        \"KHR_materials_volume\": { \"thicknessFactor\": 2.0, \"thicknessTexture\": "
            "{ \"index\": 1 }, \"attenuationDistance\": 4.0, \"attenuationColor\": [0.5, 0.8, 0.9] "
            "},\n"
         << "        \"KHR_materials_clearcoat\": { \"clearcoatFactor\": 0.9, "
            "\"clearcoatRoughnessFactor\": 0.15, \"clearcoatTexture\": { \"index\": 1 }, "
            "\"clearcoatRoughnessTexture\": { \"index\": 1 }, \"clearcoatNormalTexture\": { "
            "\"index\": 1, \"scale\": 0.4 } },\n"
         << "        \"KHR_materials_sheen\": { \"sheenColorFactor\": [0.4,0.5,0.6], "
            "\"sheenRoughnessFactor\": 0.55, \"sheenColorTexture\": { \"index\": 1 }, "
            "\"sheenRoughnessTexture\": { \"index\": 1 } },\n"
         << "        \"KHR_materials_iridescence\": { \"iridescenceFactor\": 0.85, "
            "\"iridescenceIor\": 1.4, \"iridescenceThicknessMinimum\": 150.0, "
            "\"iridescenceThicknessMaximum\": 550.0, \"iridescenceTexture\": { \"index\": 1 }, "
            "\"iridescenceThicknessTexture\": { \"index\": 1 } },\n"
         << "        \"KHR_materials_anisotropy\": { \"anisotropyStrength\": 0.5, "
            "\"anisotropyRotation\": 0.7, \"anisotropyTexture\": { \"index\": 1 } },\n"
         << "        \"KHR_materials_specular\": { \"specularFactor\": 0.75, "
            "\"specularColorFactor\": [0.9,0.7,0.5], \"specularTexture\": { \"index\": 1 }, "
            "\"specularColorTexture\": { \"index\": 1 } }\n"
         << "      }\n"
         << "    },\n"
         << "    {\n"
         << "      \"emissiveFactor\": [4.0, 2.0, 1.0],\n"
         << "      \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.2, 0.9, 0.3, 1.0] },\n"
         << "      \"extensions\": { \"KHR_materials_unlit\": {} }\n"
         << "    },\n"
         << "    {\n"
         << "      \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.85, 0.85, 0.85, 1.0] },\n"
         << "      \"extensions\": {\n"
         << "        \"KHR_materials_diffuse_transmission\": {\n"
         << "          \"diffuseTransmissionFactor\": 0.45,\n"
         << "          \"diffuseTransmissionTexture\": { \"index\": 1 },\n"
         << "          \"diffuseTransmissionColorFactor\": [0.3, 0.7, 0.9],\n"
         << "          \"diffuseTransmissionColorTexture\": { \"index\": 1 }\n"
         << "        }\n"
         << "      }\n"
         << "    }\n"
         << "  ],\n"
         << "  \"meshes\": [{ \"primitives\": [\n"
         << "    {\n"
         << "      \"attributes\": { \"POSITION\": 0 }, \"material\": 0,\n"
         << "      \"extensions\": { \"KHR_materials_variants\": { \"mappings\": [\n"
         << "        { \"variants\": [0], \"material\": 0 },\n"
         << "        { \"variants\": [1], \"material\": 2 }\n"
         << "      ] } }\n"
         << "    },\n"
         << "    { \"attributes\": { \"POSITION\": 0 }, \"material\": 1 },\n"
         << "    { \"attributes\": { \"POSITION\": 0 }, \"material\": 2 },\n"
         << "    { \"attributes\": { \"POSITION\": 0 }, \"material\": 3 }\n"
         << "  ] }],\n"
         << "  \"nodes\": [{ \"mesh\": 0 }],\n"
         << "  \"scenes\": [{ \"nodes\": [0] }],\n"
         << "  \"scene\": 0\n"
         << "}\n";

    TEST_ASSERT(WriteGlbFile(glbPath, json.str(), bin), "Failed writing mats.glb");

    SceneData dayScene;
    SceneLoaderOptions dayOpts;
    dayOpts.gltfVariant = "Day";
    TEST_ASSERT(LoadGltfScene(glbPath.string(), &dayScene, dayOpts),
                "LoadGltfScene Day variant failed");
    TEST_ASSERT(dayScene.materials.size() >= 5u && dayScene.mesh.shading.size() == 4u,
                "Expected 4 triangles / materials in mats.glb");

    const uint32_t mSgId = dayScene.mesh.shading[0].matId;
    const GpuMaterial& mSg = dayScene.materials[mSgId];
    TEST_ASSERT(NearF(mSg.albedo.x, 0.9f) && NearF(mSg.albedo.y, 0.2f) && NearF(mSg.albedo.z, 0.1f),
                "pbrSpecularGlossiness precedence over pbrMetallicRoughness failed");
    TEST_ASSERT(mSg.specularTexId >= 0 && (mSg.flags & kMatFlagHasExt) != 0u,
                "SpecGloss missing specularTexId or GpuMaterialExt");
    const GpuMaterialExt& mSgExt = dayScene.materialExt[mSgId];
    TEST_ASSERT(mSgExt.roughnessUTexId >= 0 && mSgExt.roughnessVTexId == mSgExt.roughnessUTexId &&
                    NearF(mSg.roughness, 1.0f),
                "SpecGloss did not wire derived roughnessUTexId/roughnessVTexId with factor=1");
    const float expectedRough = 1.0f - 0.8f * (64.0f / 255.0f);
    const Vec4f rTexel =
        dayScene.textures[static_cast<size_t>(mSgExt.roughnessUTexId)].FetchLinearTexel(0u, 0u);
    TEST_ASSERT(NearF(rTexel.y, expectedRough, 1e-2f),
                "SpecGloss derived roughness texture value mismatch");

    const uint32_t mLayId = dayScene.mesh.shading[1].matId;
    const GpuMaterial& mLay = dayScene.materials[mLayId];
    TEST_ASSERT(static_cast<MaterialType>(mLay.type) == MaterialType::kPrincipled,
                "Layered transmissive material must remain kPrincipled");
    TEST_ASSERT((mLay.flags & kMatFlagHasExt) != 0u, "Layered material missing kMatFlagHasExt");
    const GpuMaterialExt& mLayExt = dayScene.materialExt[mLayId];
    TEST_ASSERT(NearF(mLayExt.transmissionWeight, 0.6f) && mLayExt.transmissionTexId >= 0,
                "Transmission weight/texture missing on layered material");
    TEST_ASSERT(mLayExt.occlusionTexId >= 0 && NearF(mLayExt.occlusionStrength, 0.65f),
                "occlusionTexture/occlusionStrength mismatch");
    TEST_ASSERT(mLayExt.coatTexId >= 0 && mLayExt.coatRoughTexId >= 0 &&
                    mLayExt.coatNormalTexId >= 0 && NearF(mLayExt.coatNormalScale, 0.4f),
                "Clearcoat extension textures/scale missing");
    TEST_ASSERT(mLayExt.sheenColorTexId >= 0 && mLayExt.sheenRoughTexId >= 0 &&
                    NearF(mLay.sheenRoughness, 0.55f),
                "Sheen extension textures/roughness missing");
    TEST_ASSERT(mLayExt.iridescenceTexId >= 0 && mLayExt.iridescenceThickTexId >= 0 &&
                    NearF(mLayExt.iridescenceThicknessMinNm, 150.0f) &&
                    NearF(mLay.iridescenceThicknessNm, 550.0f),
                "Iridescence extension textures/thicknessMin/Max missing");
    TEST_ASSERT(mLayExt.anisotropyTexId >= 0 && NearF(mLayExt.anisotropyRotation, 0.7f),
                "Anisotropy texture/rotation missing");
    TEST_ASSERT(mLay.specularTexId >= 0 && mLayExt.specularFactorTexId >= 0,
                "Specular color/factor textures missing");
    TEST_ASSERT(NearF(mLay.layerThickness, 2.0f) && mLayExt.thicknessTexId >= 0,
                "Volume thickness/texture missing");

    const uint32_t mUnlitId = dayScene.mesh.shading[2].matId;
    const GpuMaterial& mUnlit = dayScene.materials[mUnlitId];
    TEST_ASSERT(static_cast<MaterialType>(mUnlit.type) == MaterialType::kMatte &&
                    static_cast<MaterialCategory>(mUnlit.category) == MaterialCategory::kMatte &&
                    (mUnlit.flags & kMatFlagUnlit) != 0u && mUnlit.emissiveTexId < 0,
                "KHR_materials_unlit must route to matte with kMatFlagUnlit and no emission");
    TEST_ASSERT(dayScene.areaLights.empty(), "Unlit material must not register area lights");

    const uint32_t mDiffTrId = dayScene.mesh.shading[3].matId;
    TEST_ASSERT((dayScene.materials[mDiffTrId].flags & kMatFlagHasExt) != 0u,
                "Diffuse transmission material missing ext");
    const GpuMaterialExt& mDtExt = dayScene.materialExt[mDiffTrId];
    TEST_ASSERT(NearF(mDtExt.diffuseTransmissionWeight, 0.45f) &&
                    NearF(mDtExt.diffuseTransmissionColor.x, 0.3f) &&
                    NearF(mDtExt.diffuseTransmissionColor.z, 0.9f) &&
                    mDtExt.diffuseTransmissionTexId >= 0 &&
                    mDtExt.diffuseTransmissionColorTexId >= 0,
                "KHR_materials_diffuse_transmission fields/textures mismatch");

    SceneData nightScene;
    SceneLoaderOptions nightOpts;
    nightOpts.gltfVariant = "Night";
    TEST_ASSERT(LoadGltfScene(glbPath.string(), &nightScene, nightOpts),
                "LoadGltfScene Night variant failed");
    const uint32_t nightMat0 = nightScene.mesh.shading[0].matId;
    TEST_ASSERT((nightScene.materials[nightMat0].flags & kMatFlagUnlit) != 0u,
                "KHR_materials_variants failed to switch prim 0 to Night unlit material");

    SceneData idxVariantScene;
    SceneLoaderOptions idxOpts;
    idxOpts.gltfVariant = "1";
    TEST_ASSERT(LoadGltfScene(glbPath.string(), &idxVariantScene, idxOpts) &&
                    (idxVariantScene.materials[idxVariantScene.mesh.shading[0].matId].flags &
                     kMatFlagUnlit) != 0u,
                "KHR_materials_variants numeric index override failed");
    return true;
}

bool VerifyNonTriangleTopologies() {
    TempDirGuard tmp("p33_test_gltf_topo");
    const std::filesystem::path glbPath = tmp.dir / "topologies.glb";

    const float pos[4 * 3] = {
        0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f,
    };
    const float fanPos[4 * 3] = {
        0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f,
    };
    const float pts[3 * 3] = {5.0f, 0.0f, 0.0f, 6.0f, 0.0f, 0.0f, 7.0f, 0.0f, 0.0f};
    const float lineVerts[4 * 3] = {0.0f, 0.0f, 2.0f, 1.0f, 0.0f, 2.0f,
                                    1.0f, 1.0f, 2.0f, 0.0f, 1.0f, 2.0f};
    const uint16_t stripIdx[4] = {0u, 1u, 2u, 3u};

    std::vector<uint8_t> bin;
    size_t offStripP = 0u, offFanP = 0u, offPts = 0u, offLines = 0u, offStripIdx = 0u;
    AppendBytesAligned4(&bin, pos, sizeof(pos), &offStripP);
    AppendBytesAligned4(&bin, fanPos, sizeof(fanPos), &offFanP);
    AppendBytesAligned4(&bin, pts, sizeof(pts), &offPts);
    AppendBytesAligned4(&bin, lineVerts, sizeof(lineVerts), &offLines);
    AppendBytesAligned4(&bin, stripIdx, sizeof(stripIdx), &offStripIdx);

    std::ostringstream json;
    json << "{\n"
         << "  \"asset\": { \"version\": \"2.0\" },\n"
         << "  \"buffers\": [{ \"byteLength\": " << bin.size() << " }],\n"
         << "  \"bufferViews\": [\n"
         << "    { \"buffer\": 0, \"byteOffset\": " << offStripP
         << ", \"byteLength\": " << sizeof(pos) << " },\n"
         << "    { \"buffer\": 0, \"byteOffset\": " << offFanP
         << ", \"byteLength\": " << sizeof(fanPos) << " },\n"
         << "    { \"buffer\": 0, \"byteOffset\": " << offPts << ", \"byteLength\": " << sizeof(pts)
         << " },\n"
         << "    { \"buffer\": 0, \"byteOffset\": " << offLines
         << ", \"byteLength\": " << sizeof(lineVerts) << " },\n"
         << "    { \"buffer\": 0, \"byteOffset\": " << offStripIdx
         << ", \"byteLength\": " << sizeof(stripIdx) << " }\n"
         << "  ],\n"
         << "  \"accessors\": [\n"
         << "    { \"bufferView\": 0, \"componentType\": 5126, \"count\": 4, \"type\": \"VEC3\" "
            "},\n"
         << "    { \"bufferView\": 1, \"componentType\": 5126, \"count\": 4, \"type\": \"VEC3\" "
            "},\n"
         << "    { \"bufferView\": 2, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
            "},\n"
         << "    { \"bufferView\": 3, \"componentType\": 5126, \"count\": 4, \"type\": \"VEC3\" "
            "},\n"
         << "    { \"bufferView\": 4, \"componentType\": 5123, \"count\": 4, \"type\": \"SCALAR\" "
            "}\n"
         << "  ],\n"
         << "  \"meshes\": [{ \"primitives\": [\n"
         << "    { \"mode\": 5, \"attributes\": { \"POSITION\": 0 }, \"indices\": 4 },\n"
         << "    { \"mode\": 6, \"attributes\": { \"POSITION\": 1 } },\n"
         << "    { \"mode\": 0, \"attributes\": { \"POSITION\": 2 } },\n"
         << "    { \"mode\": 1, \"attributes\": { \"POSITION\": 3 } },\n"
         << "    { \"mode\": 3, \"attributes\": { \"POSITION\": 3 } },\n"
         << "    { \"mode\": 2, \"attributes\": { \"POSITION\": 3 } }\n"
         << "  ] }],\n"
         << "  \"nodes\": [{ \"mesh\": 0 }],\n"
         << "  \"scenes\": [{ \"nodes\": [0] }],\n"
         << "  \"scene\": 0\n"
         << "}\n";

    TEST_ASSERT(WriteGlbFile(glbPath, json.str(), bin), "Failed writing topologies.glb");

    SceneData scene;
    SceneLoaderOptions opts;
    opts.pointRadius = 0.04f;
    TEST_ASSERT(LoadGltfScene(glbPath.string(), &scene, opts),
                "LoadGltfScene failed on topologies.glb");

    TEST_ASSERT(scene.mesh.geom.size() == 4u, "Strip + fan triangle count mismatch");
    TEST_ASSERT(scene.mesh.shading[0].geomNormal.z > 0.99f &&
                    scene.mesh.shading[1].geomNormal.z > 0.99f,
                "TRIANGLE_STRIP alternating winding wrong on odd triangle");

    TEST_ASSERT(scene.analyticPrims.size() == 3u, "POINTS primitive count mismatch");
    TEST_ASSERT(
        static_cast<AnalyticPrimType>(scene.analyticPrims[0].type) == AnalyticPrimType::kPoint &&
            NearF(scene.analyticPrims[0].p0, 5.0f) && NearF(scene.analyticPrims[0].p3, 0.04f),
        "POINTS kPoint coordinates or pointRadius mismatch");

    TEST_ASSERT(scene.curves.size() == 9u, "LINES/LINE_STRIP/LINE_LOOP curve count mismatch");
    TEST_ASSERT(NearF(scene.curves[0].w0, 0.08f) && NearF(scene.curves[0].p3.x, 1.0f),
                "Curve width or endpoints mismatch");
    return true;
}

bool VerifyMultiSceneCameraAndSkinnedAnim() {
    TempDirGuard tmp("p33_test_gltf_anim");

    {
        const std::filesystem::path glbPath = tmp.dir / "multi_scene_cam_shear.glb";
        const float triA[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
        const float triB[9] = {10, 0, 0, 11, 0, 0, 10, 1, 0};
        const float times[2] = {0.0f, 1.0f};
        const float trans[6] = {0.0f, 0.0f, 0.0f, 0.0f, 5.0f, 0.0f};

        std::vector<uint8_t> bin;
        size_t oA = 0u, oB = 0u, oT = 0u, oTr = 0u;
        AppendBytesAligned4(&bin, triA, sizeof(triA), &oA);
        AppendBytesAligned4(&bin, triB, sizeof(triB), &oB);
        AppendBytesAligned4(&bin, times, sizeof(times), &oT);
        AppendBytesAligned4(&bin, trans, sizeof(trans), &oTr);

        std::ostringstream json;
        json << "{\n"
             << "  \"asset\": { \"version\": \"2.0\" },\n"
             << "  \"buffers\": [{ \"byteLength\": " << bin.size() << " }],\n"
             << "  \"bufferViews\": [\n"
             << "    { \"buffer\": 0, \"byteOffset\": " << oA
             << ", \"byteLength\": " << sizeof(triA) << " },\n"
             << "    { \"buffer\": 0, \"byteOffset\": " << oB
             << ", \"byteLength\": " << sizeof(triB) << " },\n"
             << "    { \"buffer\": 0, \"byteOffset\": " << oT
             << ", \"byteLength\": " << sizeof(times) << " },\n"
             << "    { \"buffer\": 0, \"byteOffset\": " << oTr
             << ", \"byteLength\": " << sizeof(trans) << " }\n"
             << "  ],\n"
             << "  \"accessors\": [\n"
             << "    { \"bufferView\": 0, \"componentType\": 5126, \"count\": 3, \"type\": "
                "\"VEC3\" },\n"
             << "    { \"bufferView\": 1, \"componentType\": 5126, \"count\": 3, \"type\": "
                "\"VEC3\" },\n"
             << "    { \"bufferView\": 2, \"componentType\": 5126, \"count\": 2, \"type\": "
                "\"SCALAR\" },\n"
             << "    { \"bufferView\": 3, \"componentType\": 5126, \"count\": 2, \"type\": "
                "\"VEC3\" }\n"
             << "  ],\n"
             << "  \"cameras\": [\n"
             << "    { \"type\": \"perspective\", \"perspective\": { \"aspectRatio\": 1.75, "
                "\"yfov\": 1.0, \"znear\": 0.25, \"zfar\": 500.0 } },\n"
             << "    { \"type\": \"orthographic\", \"orthographic\": { \"xmag\": 4.0, \"ymag\": "
                "3.0, \"znear\": 0.5, \"zfar\": 250.0 } }\n"
             << "  ],\n"
             << "  \"meshes\": [\n"
             << "    { \"primitives\": [{ \"attributes\": { \"POSITION\": 0 } }] },\n"
             << "    { \"primitives\": [{ \"attributes\": { \"POSITION\": 1 } }] }\n"
             << "  ],\n"
             << "  \"nodes\": [\n"
             << "    { \"mesh\": 0, \"matrix\": [1,0,0,0, 0.5,1,0,0, 0,0,1,0, 0,0,0,1] },\n"
             << "    { \"camera\": 0 },\n"
             << "    { \"mesh\": 1 },\n"
             << "    { \"camera\": 1 }\n"
             << "  ],\n"
             << "  \"animations\": [{\n"
             << "    \"samplers\": [{ \"input\": 2, \"output\": 3, \"interpolation\": \"LINEAR\" "
                "}],\n"
             << "    \"channels\": [{ \"sampler\": 0, \"target\": { \"node\": 2, \"path\": "
                "\"translation\" } }]\n"
             << "  }],\n"
             << "  \"scenes\": [\n"
             << "    { \"nodes\": [0, 1] },\n"
             << "    { \"nodes\": [2, 3] }\n"
             << "  ],\n"
             << "  \"scene\": 0\n"
             << "}\n";

        TEST_ASSERT(WriteGlbFile(glbPath, json.str(), bin), "Failed writing multi_scene_cam_shear");

        SceneData s0;
        SceneLoaderOptions o0;
        o0.gltfSceneIndex = 0;
        TEST_ASSERT(LoadGltfScene(glbPath.string(), &s0, o0), "Load scene 0 failed");
        TEST_ASSERT(s0.mesh.geom.size() == 1u && NearF(s0.mesh.geom[0].v2.x, 0.5f),
                    "Scene 0 sheared matrix triangle mismatch");
        TEST_ASSERT(s0.animation.nodes[0].hasBaseMatrix,
                    "Matrix-authored AnimNode did not set hasBaseMatrix");
        EvaluateSceneAnimation(&s0, 0.5f);
        TEST_ASSERT(NearF(s0.mesh.geom[0].v2.x, 0.5f),
                    "EvaluateSceneAnimation lost baseMatrix shear on AnimNode 0");
        TEST_ASSERT(s0.cameras.size() == 1u && s0.cameras[0].params.hasScreenWindow &&
                        NearF(s0.cameras[0].params.screenWindow[0], -1.75f) &&
                        NearF(s0.cameras[0].params.screenWindow[1], 1.75f) &&
                        NearF(s0.cameras[0].params.clipNear, 0.25f) &&
                        NearF(s0.cameras[0].params.clipFar, 500.0f),
                    "Perspective camera aspectRatio/znear/zfar mismatch");

        SceneData s1;
        SceneLoaderOptions o1;
        o1.gltfSceneIndex = 1;
        TEST_ASSERT(LoadGltfScene(glbPath.string(), &s1, o1), "Load scene 1 failed");
        TEST_ASSERT(s1.mesh.geom.size() == 1u && NearF(s1.mesh.geom[0].v0.x, 10.0f),
                    "gltfSceneIndex=1 did not load scene 1 geometry");
        TEST_ASSERT(s1.cameras.size() == 1u &&
                        s1.cameras[0].params.type == CameraType::kOrthographic &&
                        NearF(s1.cameras[0].params.clipNear, 0.5f) &&
                        NearF(s1.cameras[0].params.clipFar, 250.0f),
                    "Orthographic camera znear/zfar mismatch");
    }

    {
        const std::filesystem::path glbPath = tmp.dir / "instanced_skinned.glb";
        const float tri[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
        const uint16_t joints[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        const float weights[12] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
        const float times[2] = {0.0f, 1.0f};
        const float j0Anim[6] = {0.0f, 3.0f, 0.0f, 0.0f, 7.0f, 0.0f};
        const float j1Anim[6] = {5.0f, 0.0f, 0.0f, 9.0f, 0.0f, 0.0f};

        std::vector<uint8_t> bin;
        size_t oP = 0u, oJ = 0u, oW = 0u, oT = 0u, oA0 = 0u, oA1 = 0u;
        AppendBytesAligned4(&bin, tri, sizeof(tri), &oP);
        AppendBytesAligned4(&bin, joints, sizeof(joints), &oJ);
        AppendBytesAligned4(&bin, weights, sizeof(weights), &oW);
        AppendBytesAligned4(&bin, times, sizeof(times), &oT);
        AppendBytesAligned4(&bin, j0Anim, sizeof(j0Anim), &oA0);
        AppendBytesAligned4(&bin, j1Anim, sizeof(j1Anim), &oA1);

        std::ostringstream json;
        json << "{\n"
             << "  \"asset\": { \"version\": \"2.0\" },\n"
             << "  \"buffers\": [{ \"byteLength\": " << bin.size() << " }],\n"
             << "  \"bufferViews\": [\n"
             << "    { \"buffer\": 0, \"byteOffset\": " << oP << ", \"byteLength\": " << sizeof(tri)
             << " },\n"
             << "    { \"buffer\": 0, \"byteOffset\": " << oJ
             << ", \"byteLength\": " << sizeof(joints) << " },\n"
             << "    { \"buffer\": 0, \"byteOffset\": " << oW
             << ", \"byteLength\": " << sizeof(weights) << " },\n"
             << "    { \"buffer\": 0, \"byteOffset\": " << oT
             << ", \"byteLength\": " << sizeof(times) << " },\n"
             << "    { \"buffer\": 0, \"byteOffset\": " << oA0
             << ", \"byteLength\": " << sizeof(j0Anim) << " },\n"
             << "    { \"buffer\": 0, \"byteOffset\": " << oA1
             << ", \"byteLength\": " << sizeof(j1Anim) << " }\n"
             << "  ],\n"
             << "  \"accessors\": [\n"
             << "    { \"bufferView\": 0, \"componentType\": 5126, \"count\": 3, \"type\": "
                "\"VEC3\" },\n"
             << "    { \"bufferView\": 1, \"componentType\": 5123, \"count\": 3, \"type\": "
                "\"VEC4\" },\n"
             << "    { \"bufferView\": 2, \"componentType\": 5126, \"count\": 3, \"type\": "
                "\"VEC4\" },\n"
             << "    { \"bufferView\": 3, \"componentType\": 5126, \"count\": 2, \"type\": "
                "\"SCALAR\" },\n"
             << "    { \"bufferView\": 4, \"componentType\": 5126, \"count\": 2, \"type\": "
                "\"VEC3\" },\n"
             << "    { \"bufferView\": 5, \"componentType\": 5126, \"count\": 2, \"type\": "
                "\"VEC3\" }\n"
             << "  ],\n"
             << "  \"meshes\": [{ \"primitives\": [{ \"attributes\": { \"POSITION\": 0, "
                "\"JOINTS_0\": 1, \"WEIGHTS_0\": 2 } }] }],\n"
             << "  \"skins\": [\n"
             << "    { \"joints\": [2] },\n"
             << "    { \"joints\": [3] }\n"
             << "  ],\n"
             << "  \"nodes\": [\n"
             << "    { \"mesh\": 0, \"skin\": 0 },\n"
             << "    { \"mesh\": 0, \"skin\": 1 },\n"
             << "    { \"translation\": [0, 3, 0] },\n"
             << "    { \"translation\": [5, 0, 0] }\n"
             << "  ],\n"
             << "  \"animations\": [{\n"
             << "    \"samplers\": [\n"
             << "      { \"input\": 3, \"output\": 4, \"interpolation\": \"LINEAR\" },\n"
             << "      { \"input\": 3, \"output\": 5, \"interpolation\": \"LINEAR\" }\n"
             << "    ],\n"
             << "    \"channels\": [\n"
             << "      { \"sampler\": 0, \"target\": { \"node\": 2, \"path\": \"translation\" } "
                "},\n"
             << "      { \"sampler\": 1, \"target\": { \"node\": 3, \"path\": \"translation\" } }\n"
             << "    ]\n"
             << "  }],\n"
             << "  \"scenes\": [{ \"nodes\": [0, 1, 2, 3] }],\n"
             << "  \"scene\": 0\n"
             << "}\n";

        TEST_ASSERT(WriteGlbFile(glbPath, json.str(), bin), "Failed writing instanced_skinned.glb");

        SceneData skScene;
        TEST_ASSERT(LoadGltfScene(glbPath.string(), &skScene),
                    "LoadGltfScene failed on instanced_skinned.glb");
        TEST_ASSERT(skScene.blasMeshes.empty() && skScene.instances.empty(),
                    "Instanced skinned mesh must NOT be collapsed into static shared BLAS");
        TEST_ASSERT(skScene.animation.deformBindings.size() == 2u && skScene.mesh.geom.size() == 2u,
                    "Expected 2 independent DeformableMeshBinding entries for instanced skinned "
                    "nodes");

        TEST_ASSERT(NearF(skScene.mesh.geom[0].v0.y, 3.0f) &&
                        NearF(skScene.mesh.geom[1].v0.x, 5.0f),
                    "Non-identity bind pose at t=0 not applied on instanced skinned nodes");

        skScene.animation.wrapMode = AnimWrapMode::kClamp;
        EvaluateSceneAnimation(&skScene, 1.0f);
        TEST_ASSERT(NearF(skScene.mesh.geom[0].v0.y, 7.0f) &&
                        NearF(skScene.mesh.geom[1].v0.x, 9.0f),
                    "Instanced skinned meshes did not deform independently in "
                    "EvaluateSceneAnimation");
    }

    return true;
}

} // namespace

bool TestP33GltfParityHost() {
    struct SubTest {
        const char* name;
        bool (*fn)();
    };
    const SubTest suite[] = {
        {"DracoGlbParity", VerifyDracoGlbParity},
        {"MeshoptGlbParity", VerifyMeshoptGlbParity},
        {"DataUriWebpKtx2Textures", VerifyDataUriWebpKtx2Textures},
        {"PerTextureUv1AndTransforms", VerifyPerTextureUv1AndTransforms},
        {"Color0AndAlphaMaskBlend", VerifyColor0AndAlphaMaskBlend},
        {"MaterialsExtensionsPrecedenceVariants", VerifyMaterialsExtensionsPrecedenceVariants},
        {"NonTriangleTopologies", VerifyNonTriangleTopologies},
        {"MultiSceneCameraAndSkinnedAnim", VerifyMultiSceneCameraAndSkinnedAnim},
    };
    for (const SubTest& t : suite) {
        if (!t.fn()) {
            std::fprintf(stderr, "[FAIL] TestP33GltfParityHost::%s\n", t.name);
            return false;
        }
    }
    std::printf("[PASS] TestP33GltfParityHost (%zu sub-tests)\n", sizeof(suite) / sizeof(suite[0]));
    return true;
}

} // namespace pbrt_tests
