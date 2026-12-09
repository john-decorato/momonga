#include "test_harness.hpp"

#include "accel/bvh_common.cuh"
#include "accel/cwbvh_traversal.cuh"
#include "core/math.cuh"
#include "gpu/wavefront_queues.cuh"
#include "lights/env_map.hpp"
#include "lights/ies_loader.hpp"
#include "lights/light_bvh.cuh"
#include "lights/light_eval.cuh"
#include "materials/material.cuh"
#include "sampling/sampler.cuh"
#include "scene/builtin_scenes.hpp"
#include "scene/dds_loader.hpp"
#include "scene/loaders/gltf_loader.hpp"
#include "scene/loaders/mtlx_loader.hpp"
#include "scene/loaders/usd_loader.hpp"
#include "scene/procedural_shader.cuh"
#include "scene/scene_loader.hpp"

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

bool TestFrameAndOffsetOrigin() {
    Vec3f normals[4] = {
        Normalize(Vec3f(0.0f, 1.0f, 0.0f)),
        Normalize(Vec3f(0.0f, 0.0f, -1.0f)),
        Normalize(Vec3f(1.0f, -2.0f, 0.5f)),
        Normalize(Vec3f(-0.3f, 0.7f, -0.6f)),
    };
    for (const Vec3f& n : normals) {
        Frame f = Frame::FromZ(n);
        TEST_ASSERT(fabsf(Length(f.x) - 1.0f) < 1e-5f, "Frame x not unit");
        TEST_ASSERT(fabsf(Length(f.y) - 1.0f) < 1e-5f, "Frame y not unit");
        TEST_ASSERT(fabsf(Length(f.z) - 1.0f) < 1e-5f, "Frame z not unit");
        TEST_ASSERT(fabsf(Dot(f.x, f.y)) < 1e-5f, "Frame x.y != 0");
        TEST_ASSERT(fabsf(Dot(f.x, f.z)) < 1e-5f, "Frame x.z != 0");
        TEST_ASSERT(fabsf(Dot(f.y, f.z)) < 1e-5f, "Frame y.z != 0");
    }

    // Grazing self-intersection check on triangle
    TriGeom tri{};
    tri.v0 = Point3f(-1.0f, 0.0f, -1.0f);
    tri.v1 = Point3f(1.0f, 0.0f, -1.0f);
    tri.v2 = Point3f(0.0f, 0.0f, 1.0f);
    Normal3f n(0.0f, 1.0f, 0.0f);
    Point3f hitP(0.12345f, 0.0f, -0.23456f);
    Vec3f pErr = Gamma(7) * Abs(hitP);
    Vec3f grazingDir = Normalize(Vec3f(10.0f, 0.01f, 3.0f));
    Point3f offsetO = OffsetRayOrigin(hitP, pErr, n, grazingDir);
    Ray grazingRay(offsetO, grazingDir, kInfinity);
    RayHit rh;
    TEST_ASSERT(!IntersectTriangleWatertight(grazingRay, tri, 0, &rh),
                "OffsetRayOrigin self-intersected grazing triangle");

    std::printf("[PASS] TestFrameAndOffsetOrigin\n");
    return true;
}

bool TestWatertightSharedEdge() {
    TriGeom t0{};
    t0.v0 = Point3f(0.0f, 0.0f, 0.0f);
    t0.v1 = Point3f(1.0f, 0.0f, 0.0f);
    t0.v2 = Point3f(1.0f, 1.0f, 0.0f);

    TriGeom t1{};
    t1.v0 = Point3f(0.0f, 0.0f, 0.0f);
    t1.v1 = Point3f(1.0f, 1.0f, 0.0f);
    t1.v2 = Point3f(0.0f, 1.0f, 0.0f);

    for (int i = 1; i < 100; ++i) {
        float s = static_cast<float>(i) / 100.0f;
        Point3f target(s, s, 0.0f);
        Point3f orig(0.27f, -0.43f, 2.31f);
        Ray r(orig, Normalize(target - orig), kInfinity);
        bool hit0 = IntersectTriangleWatertight(r, t0, 0, nullptr);
        bool hit1 = IntersectTriangleWatertight(r, t1, 1, nullptr);
        TEST_ASSERT(hit0 || hit1, "Crack detected on shared triangle diagonal edge");
    }

    std::printf("[PASS] TestWatertightSharedEdge\n");
    return true;
}

bool TestLightBVHNormalization() {
    SceneData sd = CreateBuiltinScene(BuiltinSceneId::kManyLights);
    LightBVHResource lbvh;
    lbvh.BuildAndUpload(sd.areaLights);

    const auto& nodes = lbvh.HostNodes();
    const auto& lights = lbvh.HostLights();
    TEST_ASSERT(lights.size() == 128, "Expected 128 light triangles (64 panels)");

    Point3f testPts[2] = {Point3f(0.0f, 0.5f, 0.0f), Point3f(2.5f, 1.2f, -1.8f)};
    Normal3f n(0.0f, 1.0f, 0.0f);

    for (const Point3f& p : testPts) {
        float sumPmf = 0.0f;
        for (uint32_t i = 0; i < static_cast<uint32_t>(lights.size()); ++i) {
            float pmf = LightBVHPmf(nodes.data(), lights.data(),
                                    static_cast<uint32_t>(nodes.size()), p, n, true, i);
            TEST_ASSERT(pmf > 0.0f && pmf <= 1.0f, "Invalid LightBVH PMF");
            sumPmf += pmf;
        }
        TEST_ASSERT(fabsf(sumPmf - 1.0f) < 1e-4f, "LightBVH PMFs do not sum to 1.0f");

        for (int s = 0; s < 32; ++s) {
            float uSel = SobolSample1D(static_cast<uint32_t>(s), 0, 123u);
            Vec2f uPos = SobolSample2D(static_cast<uint32_t>(s), 1, 456u);
            LightSampleResult ls =
                SampleLightBVH(nodes.data(), lights.data(), static_cast<uint32_t>(nodes.size()), p,
                               n, true, uSel, uPos);
            float pmfCheck =
                LightBVHPmf(nodes.data(), lights.data(), static_cast<uint32_t>(nodes.size()), p, n,
                            true, ls.lightIdx);
            TEST_ASSERT(fabsf(ls.pmf - pmfCheck) < 1e-5f,
                        "SampleLightBVH PMF does not match LightBVHPmf");
        }
    }

    std::printf("[PASS] TestLightBVHNormalization\n");
    return true;
}

bool TestEnvMapNormalization() {
    const char* envPaths[2] = {
        PBRT_SOURCE_DIR "/assets/samples/studio.hdr",
        PBRT_SOURCE_DIR "/assets/samples/studio.exr",
    };

    for (const char* path : envPaths) {
        HostEnvMap hostEnv;
        TEST_ASSERT(LoadEnvMapFromFile(path, &hostEnv), "Failed to load sample env map");
        EnvMapResource res;
        res.BuildAndUpload(hostEnv, 1.0f, 35.0f);
        TEST_ASSERT(res.Valid(), "EnvMapResource invalid after upload");

        const auto& marg = res.HostMarginalCdf();
        const auto& cond = res.HostCondCdf();
        TEST_ASSERT(fabsf(marg.back() - 1.0f) < 1e-5f, "Marginal CDF does not end at 1.0");
        uint32_t w = res.Width();
        uint32_t h = res.Height();
        for (uint32_t y = 0; y < h; ++y) {
            TEST_ASSERT(fabsf(cond[static_cast<size_t>(y) * (w + 1u) + w] - 1.0f) < 1e-5f,
                        "Conditional CDF row does not end at 1.0");
        }

        DeviceEnvMapView hostView = res.View();
        hostView.marginalCdf = marg.data();
        hostView.condCdf = cond.data();

        // Monte Carlo integral of EnvMapPdf over sphere should equal 1.0
        constexpr int kSamples = 16384;
        float pdfSum = 0.0f;
        for (int i = 0; i < kSamples; ++i) {
            Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 0u, 9001u);
            Vec3f dir = SampleUniformSphere(u);
            float p = EnvMapPdf(hostView, dir);
            TEST_ASSERT(isfinite(p) && p >= 0.0f, "Invalid EnvMapPdf");
            pdfSum += p * (4.0f * kPi);
        }
        float integral = pdfSum / static_cast<float>(kSamples);
        TEST_ASSERT(integral > 0.96f && integral < 1.04f,
                    "EnvMapPdf sphere integral deviated from 1.0");

        for (int i = 0; i < 64; ++i) {
            Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 1u, 3333u);
            EnvMapSample es = SampleEnvMapDir(hostView, u);
            TEST_ASSERT(es.valid, "SampleEnvMapDir invalid");
            float pCheck = EnvMapPdf(hostView, es.wi);
            TEST_ASSERT(fabsf(es.pdf - pCheck) < 1e-3f * fmaxf(1.0f, es.pdf),
                        "SampleEnvMapDir PDF mismatch with EnvMapPdf");
        }
    }

    std::printf("[PASS] TestEnvMapNormalization (.hdr & .exr)\n");
    return true;
}

bool TestLightBVH64BitTrail() {
    GpuAreaLight bitTest{};
    uint64_t pattern = (1ull << 45) | (1ull << 33) | 5ull;
    bitTest.SetBitTrail(pattern);
    TEST_ASSERT(bitTest.BitTrail() == pattern, "64-bit LightBVH BitTrail round-trip failed");

    std::vector<GpuAreaLight> lights(2000u);
    for (uint32_t i = 0; i < 2000u; ++i) {
        float x = static_cast<float>(i) * 0.2f;
        lights[i].v0 = Point3f(x, 3.0f, 0.0f);
        lights[i].v1 = Point3f(x + 0.1f, 3.0f, 0.0f);
        lights[i].v2 = Point3f(x, 3.0f, 0.1f);
        lights[i].normal = Vec3f(0.0f, -1.0f, 0.0f);
        lights[i].area = 0.005f;
        lights[i].radiance = Vec3f(5.0f);
        lights[i].power = 5.0f * 0.005f * kPi * 3.0f;
    }

    LightBVHResource lbvh;
    lbvh.BuildAndUpload(lights);
    TEST_ASSERT(lbvh.LightCount() == 2000u && lbvh.MaxDepth() >= 10u,
                "Expected 2000 lights and depth >= 10 in LightBVH");

    const auto& nodes = lbvh.HostNodes();
    const auto& builtLights = lbvh.HostLights();
    Point3f p(200.0f, 0.0f, 0.05f);
    Normal3f n(0.0f, 1.0f, 0.0f);
    float sumPmf = 0.0f;
    for (uint32_t i = 0; i < 2000u; ++i) {
        sumPmf += LightBVHPmf(nodes.data(), builtLights.data(), static_cast<uint32_t>(nodes.size()),
                              p, n, true, i);
    }
    TEST_ASSERT(fabsf(sumPmf - 1.0f) < 1e-3f, "2000-light LightBVH PMF sum != 1.0f");

    std::printf("[PASS] TestLightBVH64BitTrail\n");
    return true;
}

bool TestGltfInstancingAndMirroredWinding() {
    std::string binPath = PBRT_SOURCE_DIR "/build/test_gltf_phase1.bin";
    std::string gltfPath = PBRT_SOURCE_DIR "/build/test_gltf_phase1.gltf";

    // Buffer layout:
    // 0..35:   3x vec3 POSITION ((0,0,0), (1,0,0), (0,1,0))
    // 36..71:  3x vec3 NORMAL   ((0,0,1), (0,0,1), (0,0,1))
    // 72..107: 3x vec3 TRANSLATION ((0,0,0), (5,0,0), (10,0,0))
    // 108..155: 3x vec4 ROTATION ((0,0,0,1) x3)
    // 156..191: 3x vec3 SCALE ((1,1,1) x3)
    float bufData[48]{
        0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,  1.0f, 0.0f,                   // positions
        0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f,  0.0f, 1.0f,                   // normals
        0.0f, 0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 10.0f, 0.0f, 0.0f,                   // translations
        0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f, 0.0f, 1.0f, // rotations
        1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,  1.0f, 1.0f                    // scales
    };
    {
        std::ofstream bfs(binPath, std::ios::binary);
        bfs.write(reinterpret_cast<const char*>(bufData), sizeof(bufData));
    }
    {
        std::ofstream gfs(gltfPath);
        gfs << "{\n"
               "  \"asset\": { \"version\": \"2.0\" },\n"
               "  \"extensionsUsed\": [ \"EXT_mesh_gpu_instancing\" ],\n"
               "  \"scene\": 0,\n"
               "  \"scenes\": [ { \"nodes\": [ 0, 1 ] } ],\n"
               "  \"nodes\": [\n"
               "    {\n"
               "      \"mesh\": 0,\n"
               "      \"extensions\": {\n"
               "        \"EXT_mesh_gpu_instancing\": {\n"
               "          \"attributes\": { \"TRANSLATION\": 2, \"ROTATION\": 3, \"SCALE\": 4 }\n"
               "        }\n"
               "      }\n"
               "    },\n"
               "    { \"mesh\": 0, \"scale\": [ -1.0, 1.0, 1.0 ] }\n"
               "  ],\n"
               "  \"meshes\": [\n"
               "    { \"primitives\": [ { \"attributes\": { \"POSITION\": 0, \"NORMAL\": 1 } } ] "
               "}\n"
               "  ],\n"
               "  \"buffers\": [ { \"uri\": \"test_gltf_phase1.bin\", \"byteLength\": 192 } ],\n"
               "  \"bufferViews\": [\n"
               "    { \"buffer\": 0, \"byteOffset\": 0, \"byteLength\": 36 },\n"
               "    { \"buffer\": 0, \"byteOffset\": 36, \"byteLength\": 36 },\n"
               "    { \"buffer\": 0, \"byteOffset\": 72, \"byteLength\": 36 },\n"
               "    { \"buffer\": 0, \"byteOffset\": 108, \"byteLength\": 48 },\n"
               "    { \"buffer\": 0, \"byteOffset\": 156, \"byteLength\": 36 }\n"
               "  ],\n"
               "  \"accessors\": [\n"
               "    { \"bufferView\": 0, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
               "},\n"
               "    { \"bufferView\": 1, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
               "},\n"
               "    { \"bufferView\": 2, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
               "},\n"
               "    { \"bufferView\": 3, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC4\" "
               "},\n"
               "    { \"bufferView\": 4, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
               "}\n"
               "  ]\n"
               "}\n";
    }

    SceneData sd;
    TEST_ASSERT(LoadSceneFromFile(gltfPath, &sd), "Failed to load Phase 1 glTF test scene");
    TEST_ASSERT(sd.mesh.geom.size() == 4u,
                "Expected 4 triangles (3 GPU instances + 1 mirrored node)");

    float minX = 1e30f;
    float maxX = -1e30f;
    bool foundMirrored = false;
    for (size_t i = 0; i < sd.mesh.geom.size(); ++i) {
        const TriGeom& tg = sd.mesh.geom[i];
        const TriShading& ts = sd.mesh.shading[i];
        minX = fminf(minX, fminf(tg.v0.x, fminf(tg.v1.x, tg.v2.x)));
        maxX = fmaxf(maxX, fmaxf(tg.v0.x, fmaxf(tg.v1.x, tg.v2.x)));
        if (tg.v1.x < -0.5f || tg.v2.x < -0.5f) {
            foundMirrored = true;
            TEST_ASSERT(Dot(ts.geomNormal, ts.n0) > 0.99f,
                        "Mirrored glTF node geometric winding does not match vertex normal");
        }
    }
    TEST_ASSERT(foundMirrored, "Mirrored instance not found");
    TEST_ASSERT(minX < -0.9f && maxX > 10.9f, "Unexpected instanced/mirrored bounds");

    std::printf("[PASS] TestGltfInstancingAndMirroredWinding\n");
    return true;
}

bool TestOctEncodingAndCompactQueues() {
    // 1. Verify EncodeOctUnit / DecodeOctUnit across 1024 Fibonacci sphere directions + cardinals
    float maxErr = 0.0f;
    const float goldenAngle = kPi * (3.0f - sqrtf(5.0f));
    for (uint32_t i = 0u; i < 1024u; ++i) {
        float y = 1.0f - (static_cast<float>(i) / 1023.0f) * 2.0f;
        float r = sqrtf(fmaxf(0.0f, 1.0f - y * y));
        float theta = goldenAngle * static_cast<float>(i);
        Vec3f n = Normalize(Vec3f(cosf(theta) * r, y, sinf(theta) * r));
        Vec3f decoded = DecodeOctUnit(EncodeOctUnit(n));
        TEST_ASSERT(IsFinite(decoded), "Decoded oct vector not finite");
        float err = Length(decoded - n);
        maxErr = fmaxf(maxErr, err);
    }
    const Vec3f cardinals[7] = {Vec3f(1.0f, 0.0f, 0.0f), Vec3f(-1.0f, 0.0f, 0.0f),
                                Vec3f(0.0f, 1.0f, 0.0f), Vec3f(0.0f, -1.0f, 0.0f),
                                Vec3f(0.0f, 0.0f, 1.0f), Vec3f(0.0f, 0.0f, -1.0f),
                                Vec3f(0.0f, 0.0f, 0.0f)};
    for (int c = 0; c < 7; ++c) {
        Vec3f d = DecodeOctUnit(EncodeOctUnit(cardinals[c]));
        TEST_ASSERT(IsFinite(d), "Decoded cardinal oct vector not finite");
        if (c < 6) {
            maxErr = fmaxf(maxErr, Length(d - cardinals[c]));
        }
    }
    TEST_ASSERT(maxErr < 2e-4f, "Octahedral unit encoding error exceeded 2e-4");

    // 2. Verify OffsetRayOriginDist matches OffsetRayOrigin identically
    for (uint32_t i = 0u; i < 128u; ++i) {
        Point3f p(sinf(static_cast<float>(i) * 0.7f) * 10.0f,
                  cosf(static_cast<float>(i) * 1.1f) * 5.0f,
                  sinf(static_cast<float>(i) * 1.9f) * 8.0f);
        Vec3f pErr(1e-5f * static_cast<float>((i % 7u) + 1u),
                   2e-5f * static_cast<float>((i % 5u) + 1u),
                   3e-5f * static_cast<float>((i % 3u) + 1u));
        Normal3f n =
            Normalize(Vec3f(sinf(static_cast<float>(i)), 0.3f, cosf(static_cast<float>(i))));
        Vec3f w = (i & 1u) ? Vec3f(n.x, n.y, n.z) : -Vec3f(n.x, n.y, n.z);
        Point3f a = OffsetRayOrigin(p, pErr, n, w);
        Point3f b = OffsetRayOriginDist(p, Dot(Abs(n), pErr), n, w);
        TEST_ASSERT(a.x == b.x && a.y == b.y && a.z == b.z,
                    "OffsetRayOriginDist diverged from OffsetRayOrigin");
    }

    // 3. Verify pixel/flag bit packing
    uint32_t packed = PackRayPixelFlags(1234567u, kPixelFlagSpecular | kPixelFlagRestirHandled);
    TEST_ASSERT(UnpackRayPixel(packed) == 1234567u, "UnpackRayPixel mismatch");
    TEST_ASSERT(UnpackRayFlags(packed) == (kPixelFlagSpecular | kPixelFlagRestirHandled),
                "UnpackRayFlags mismatch");

    std::printf("[PASS] TestOctEncodingAndCompactQueues (maxOctErr=%.2e)\n", maxErr);
    return true;
}

bool TestPhase5ZSobol64DimBlueNoise() {
    // Verify 64-dimension Sobol uniformity across dims 0..63 (no modulo wrap collisions on d>=8)
    constexpr uint32_t kSamples = 128u;
    float worstMeanErr = 0.0f;
    for (uint32_t dim = 0u; dim < 64u; ++dim) {
        float sum = 0.0f;
        for (uint32_t s = 0u; s < kSamples; ++s) {
            float v = SobolSample1D(s, dim, 0x12345678u);
            TEST_ASSERT(v >= 0.0f && v < 1.0f, "SobolSample1D out of [0,1) range");
            sum += v;
        }
        float mean = sum / static_cast<float>(kSamples);
        worstMeanErr = fmaxf(worstMeanErr, fabsf(mean - 0.5f));
    }
    TEST_ASSERT(worstMeanErr < 0.12f, "64D Sobol sample mean deviated too far from 0.5");

    // Verify dim 10 and dim 42 are distinct sequences
    float diffSum = 0.0f;
    for (uint32_t s = 0u; s < 32u; ++s) {
        float a = SobolSample1D(s, 10u, 99u);
        float b = SobolSample1D(s, 42u, 99u);
        diffSum += fabsf(a - b);
    }
    TEST_ASSERT(diffSum > 1.0f, "High-dimensional Sobol sequences collapsed");

    // Verify ZSobolSampleIndex produces distinct indices across 16x16 pixels for sample 0
    std::vector<uint32_t> seen(256u);
    for (uint32_t y = 0u; y < 16u; ++y) {
        for (uint32_t x = 0u; x < 16u; ++x) {
            uint32_t idx = ZSobolSampleIndex(x, y, 0u, 6u, 0x517CC1B7u);
            seen[y * 16u + x] = idx;
        }
    }
    uint32_t uniqueCount = 0u;
    for (uint32_t i = 0u; i < 256u; ++i) {
        bool dup = false;
        for (uint32_t j = 0u; j < i; ++j) {
            if (seen[i] == seen[j]) {
                dup = true;
                break;
            }
        }
        if (!dup) ++uniqueCount;
    }
    TEST_ASSERT(uniqueCount == 256u, "ZSobolSampleIndex collision on 16x16 pixel block");

    std::printf("[PASS] TestPhase5ZSobol64DimBlueNoise (worstMeanErr=%.4f, unique=%u)\n",
                worstMeanErr, uniqueCount);
    return true;
}

bool TestPhase6UsdaMtlxProceduralAndPbrtV4() {
    // 1. GPU Procedural nodes check (FBM / Checker / Voronoi / ColorRamp)
    GpuProceduralNode nodes[2]{};
    nodes[0].type = static_cast<uint32_t>(ProceduralNodeType::kFbm3D);
    nodes[0].octaves = 4u;
    nodes[0].scale = 2.0f;
    nodes[0].colorA = Vec3f(0.2f, 0.3f, 0.4f);
    nodes[0].colorB = Vec3f(0.8f, 0.7f, 0.6f);
    nodes[1].type = static_cast<uint32_t>(ProceduralNodeType::kColorRamp);
    nodes[1].inputA = 0;
    nodes[1].param0 = 0.2f;
    nodes[1].param1 = 0.8f;
    nodes[1].colorA = Vec3f(0.1f, 0.2f, 0.9f);
    nodes[1].colorB = Vec3f(0.9f, 0.2f, 0.1f);
    Vec3f cA = EvalProceduralNode(nodes, 2u, 1, Point3f(0.25f, 0.5f, 0.75f),
                                  Normal3f(0.0f, 1.0f, 0.0f), nullptr, 0u);
    Vec3f cB = EvalProceduralNode(nodes, 2u, 1, Point3f(2.75f, 1.2f, -0.4f),
                                  Normal3f(0.0f, 1.0f, 0.0f), nullptr, 0u);
    TEST_ASSERT(IsFinite(cA) && IsFinite(cB) && Length(cA - cB) > 1e-3f,
                "Procedural shader evaluation failed");

    // 2. OpenUSD ASCII (.usda) loader check
    const std::string usdaText =
        "#usda 1.0\n"
        "def Xform \"World\" {\n"
        "    matrix4d xformOp:transform = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), "
        "(0, 0.5, 0, 1) )\n"
        "    def Material \"GoldMat\" {\n"
        "        def Shader \"Preview\" {\n"
        "            token info:id = \"UsdPreviewSurface\"\n"
        "            color3f inputs:diffuseColor = (0.95, 0.75, 0.25)\n"
        "            float inputs:metallic = 0.9\n"
        "            float inputs:roughness = 0.15\n"
        "        }\n"
        "    }\n"
        "    def Mesh \"Quad\" {\n"
        "        rel material:binding = </World/GoldMat>\n"
        "        point3f[] points = [(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1)]\n"
        "        int[] faceVertexCounts = [4]\n"
        "        int[] faceVertexIndices = [0, 1, 2, 3]\n"
        "    }\n"
        "    def SphereLight \"Lamp\" {\n"
        "        float inputs:intensity = 25.0\n"
        "        float inputs:radius = 0.2\n"
        "        color3f inputs:color = (1.0, 0.95, 0.9)\n"
        "    }\n"
        "}\n";
    SceneData usdScene;
    bool usdOk = LoadUsdFromString(usdaText, "", &usdScene);
    TEST_ASSERT(usdOk && usdScene.mesh.geom.size() == 2u && !usdScene.punctualLights.empty(),
                "OpenUSD .usda loader failed");
    TEST_ASSERT(fabsf(usdScene.mesh.geom[0].v0.y - 0.5f) < 1e-4f,
                "OpenUSD Xform translation not applied");

    // 3. MaterialX (.mtlx) loader check
    const std::string mtlxText =
        "<materialx version=\"1.38\">\n"
        "  <standard_surface name=\"DispGlass\" type=\"surfaceshader\">\n"
        "    <input name=\"base_color\" type=\"color3\" value=\"0.92, 0.96, 1.0\" />\n"
        "    <input name=\"transmission\" type=\"float\" value=\"1.0\" />\n"
        "    <input name=\"specular_roughness\" type=\"float\" value=\"0.02\" />\n"
        "    <input name=\"specular_IOR\" type=\"float\" value=\"1.65\" />\n"
        "    <input name=\"dispersion_abbe_number\" type=\"float\" value=\"32.0\" />\n"
        "    <input name=\"coat\" type=\"float\" value=\"0.8\" />\n"
        "  </standard_surface>\n"
        "</materialx>\n";
    GpuMaterial mtlxMat{};
    bool mtlxOk = LoadMaterialXString(mtlxText, &mtlxMat);
    TEST_ASSERT(mtlxOk && mtlxMat.type == static_cast<uint32_t>(MaterialType::kGlass) &&
                    fabsf(mtlxMat.dispersionAbbe - 32.0f) < 1e-4f && mtlxMat.clearcoat > 0.7f,
                "MaterialX standard_surface parser failed");

    // 4. Expanded PBRT v4 directives check (MakeNamedMedium, Camera realistic, Shape curve, abbe,
    //    PFM infinite env map, distant light, glass-BK7 Sellmeier spectrum)
    const std::string pfmPath = std::string(PBRT_SOURCE_DIR) + "/build/test_pbrtv4_sky.pfm";
    TempFileGuard pfmGuard(pfmPath);
    {
        std::ofstream pfOut(pfmPath, std::ios::binary);
        pfOut << "PF\n2 2\n-1.0\n";
        const float px[12] = {1.0f, 0.5f, 0.25f, 0.8f, 0.8f, 0.8f,
                              0.2f, 0.4f, 0.9f,  0.5f, 0.6f, 0.7f};
        pfOut.write(reinterpret_cast<const char*>(px), sizeof(px));
    }
    const std::string pbrtPath = std::string(PBRT_SOURCE_DIR) + "/build/test_pbrtv4_phase6.pbrt";
    TempFileGuard pbrtGuard(pbrtPath);
    {
        std::ofstream pf(pbrtPath);
        pf << "Camera \"realistic\" \"string lensfile\" \"wide_22mm\" \"float aperturediameter\" "
              "0.05 \"float focusdistance\" 4.0\n";
        pf << "PixelFilter \"mitchell\"\n";
        pf << "MakeNamedMedium \"haze\" \"float g\" 0.4 \"rgb sigma_s\" [0.1 0.1 0.1]\n";
        pf << "WorldBegin\n";
        pf << "LightSource \"infinite\" \"string filename\" \"test_pbrtv4_sky.pfm\" \"float "
              "scale\" [2]\n";
        pf << "LightSource \"distant\" \"point3 from\" [1 2 1] \"point3 to\" [0 0 0] \"rgb L\" "
              "[5 5 5]\n";
        pf << "Material \"dielectric\" \"spectrum eta\" \"glass-BK7\"\n";
        pf << "Shape \"curve\" \"point3 P\" [0 0 0  0.1 0.4 0  0.2 0.8 0  0.3 1.2 0] \"float "
              "width0\" 0.04 \"float width1\" 0.01\n";
        pf << "Shape \"sphere\" \"float radius\" 0.5\n";
        pf << "WorldEnd\n";
    }
    SceneData pbrtScene;
    bool pbrtOk = LoadSceneFromFile(pbrtPath, &pbrtScene);
    bool hasBk7 = false;
    for (size_t mi = 0u; mi < pbrtScene.materials.size(); ++mi) {
        const auto& m = pbrtScene.materials[mi];
        if (m.type == static_cast<uint32_t>(MaterialType::kGlass) &&
            fabsf(m.eta - 1.5168f) < 0.01f && m.dispersionAbbe > 60.0f &&
            mi < pbrtScene.materialSpectral.size() &&
            pbrtScene.materialSpectral[mi].sellmeierSpdId >= 0) {
            hasBk7 = true;
            break;
        }
    }
    bool pbrtCheckOk = pbrtOk && pbrtScene.defaultCamera.type == CameraType::kRealistic &&
                       pbrtScene.defaultCamera.lensPresetId == 2u && !pbrtScene.media.empty() &&
                       !pbrtScene.curves.empty() && pbrtScene.envMap.width == 2u &&
                       pbrtScene.envMap.height == 2u && pbrtScene.punctualLights.size() == 1u &&
                       pbrtScene.punctualLights[0].type ==
                           static_cast<uint32_t>(PunctualLightType::kDirectional) &&
                       hasBk7;
    if (!pbrtCheckOk) {
        std::printf("  [DIAG PbrtV4] ok=%d camType=%u lens=%u media=%zu curves=%zu env=%ux%u "
                    "punctual=%zu mats=%zu hasBk7=%d\n",
                    pbrtOk ? 1 : 0, static_cast<unsigned>(pbrtScene.defaultCamera.type),
                    pbrtScene.defaultCamera.lensPresetId, pbrtScene.media.size(),
                    pbrtScene.curves.size(), pbrtScene.envMap.width, pbrtScene.envMap.height,
                    pbrtScene.punctualLights.size(), pbrtScene.materials.size(), hasBk7 ? 1 : 0);
        for (size_t mi = 0u; mi < pbrtScene.materials.size(); ++mi) {
            const auto& m = pbrtScene.materials[mi];
            int32_t smId = (mi < pbrtScene.materialSpectral.size())
                               ? pbrtScene.materialSpectral[mi].sellmeierSpdId
                               : -99;
            std::printf("    mat[%zu]: type=%u eta=%.4f abbe=%.2f smId=%d\n", mi, m.type, m.eta,
                        m.dispersionAbbe, smId);
        }
    }
    TEST_ASSERT(pbrtCheckOk, "PBRT v4 directives loader check failed");

    std::printf(
        "[PASS] TestPhase6UsdaMtlxProceduralAndPbrtV4 (usdTris=%zu, pbrtCurves=%zu, abbe=%.1f)\n",
        usdScene.mesh.geom.size(), pbrtScene.curves.size(), mtlxMat.dispersionAbbe);
    return true;
}

// ---------------------------------------------------------------------------
// P5.1 Passing Regression Oracles
// ---------------------------------------------------------------------------

bool TestNegativeAndExtendedLoaders() {
    // 1. Negative / malformed input error-handling checks
    SceneData tmpScene;
    HostTexture tmpTex;
    HostVolumeGrid tmpVol;
    HostEnvMap tmpEnv;
    GpuMaterial tmpMat{};
    const std::string missingPath = std::string(PBRT_SOURCE_DIR) + "/build/nonexistent_asset_xyz";
    TEST_ASSERT(!LoadSceneFromFile(missingPath + ".pbrt", &tmpScene),
                "Missing .pbrt should return false");
    TEST_ASSERT(!LoadSceneFromFile(missingPath + ".glb", &tmpScene),
                "Missing .glb should return false");
    TEST_ASSERT(!LoadUsdScene(missingPath + ".usda", &tmpScene),
                "Missing .usda should return false");
    TEST_ASSERT(!LoadMaterialXFile(missingPath + ".mtlx", &tmpMat),
                "Missing .mtlx should return false");
    TEST_ASSERT(!LoadDdsFromFile(missingPath + ".dds", false, &tmpTex),
                "Missing .dds should return false");
    TEST_ASSERT(!LoadVolumeFile(missingPath + ".vol", &tmpVol), "Missing .vol should return false");
    TEST_ASSERT(!LoadIESProfileFromFile(missingPath + ".ies", &tmpTex),
                "Missing .ies should return false");
    TEST_ASSERT(!LoadEnvMapFromFile(missingPath + ".exr", &tmpEnv),
                "Missing .exr should return false");

    TEST_ASSERT(!LoadUsdFromString("def Mesh \"Broken\" { unclosed", "", &tmpScene),
                "Malformed USDA should fail cleanly");
    TEST_ASSERT(!LoadMaterialXString("<not_mtlx>", &tmpMat),
                "Malformed MaterialX should fail cleanly");
    TEST_ASSERT(!LoadIESProfileFromMemory("GARBAGE_IES_DATA", &tmpTex),
                "Malformed IES should fail cleanly");

    const uint8_t truncBytes[16] = {0x44u, 0x44u, 0x53u, 0x20u, 0u};
    TEST_ASSERT(!LoadDdsFromMemory(truncBytes, sizeof(truncBytes), false, &tmpTex),
                "Truncated DDS buffer should return false");

    const std::string badPlyPath = std::string(PBRT_SOURCE_DIR) + "/build/test_bad_neg.ply";
    TempFileGuard badPlyGuard(badPlyPath);
    {
        std::ofstream pf(badPlyPath, std::ios::binary);
        pf << "ply\nformat ascii 1.0\nend_header\n";
    }
    TEST_ASSERT(!LoadSceneFromFile(badPlyPath, &tmpScene), "Empty PLY without faces should fail");

    // 2. Extended OpenUSD (.usda): DistantLight, RectLight, Camera, normals, primvars:st, xformOps
    const std::string usdaExt = "#usda 1.0\n"
                                "def Xform \"Root\" {\n"
                                "    double3 xformOp:translate = (1.0, 2.0, 3.0)\n"
                                "    float3 xformOp:rotateXYZ = (0.0, 90.0, 0.0)\n"
                                "    float3 xformOp:scale = (2.0, 2.0, 2.0)\n"
                                "    def Mesh \"Tri\" {\n"
                                "        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]\n"
                                "        normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1)]\n"
                                "        texCoord2f[] primvars:st = [(0, 0), (1, 0), (0, 1)]\n"
                                "        int[] faceVertexCounts = [3]\n"
                                "        int[] faceVertexIndices = [0, 1, 2]\n"
                                "    }\n"
                                "    def DistantLight \"Sun\" {\n"
                                "        float inputs:intensity = 5.0\n"
                                "        color3f inputs:color = (1.0, 0.9, 0.8)\n"
                                "    }\n"
                                "    def RectLight \"Area\" {\n"
                                "        float inputs:intensity = 10.0\n"
                                "        float inputs:width = 2.0\n"
                                "        float inputs:height = 1.0\n"
                                "    }\n"
                                "    def Camera \"MainCam\" {\n"
                                "        float focalLength = 35.0\n"
                                "    }\n"
                                "}\n";
    SceneData usdExtScene;
    TEST_ASSERT(LoadUsdFromString(usdaExt, "", &usdExtScene), "Extended USDA parse failed");
    TEST_ASSERT(usdExtScene.mesh.geom.size() == 1u && usdExtScene.punctualLights.size() >= 2u &&
                    usdExtScene.hasCamera,
                "Extended USDA lights/camera/mesh missing");
    TEST_ASSERT(fabsf(usdExtScene.mesh.shading[0].uv1.x - 1.0f) < 1e-4f,
                "Extended USDA primvars:st UVs dropped");

    // 3. Extended MaterialX open_pbr_surface
    const std::string openPbrXml =
        "<materialx version=\"1.39\">\n"
        "  <open_pbr_surface name=\"VelvetMetal\" type=\"surfaceshader\">\n"
        "    <input name=\"base_color\" type=\"color3\" value=\"0.8, 0.6, 0.2\" />\n"
        "    <input name=\"base_metalness\" type=\"float\" value=\"0.85\" />\n"
        "    <input name=\"specular_roughness\" type=\"float\" value=\"0.25\" />\n"
        "    <input name=\"fuzz_weight\" type=\"float\" value=\"0.4\" />\n"
        "    <input name=\"thin_film_weight\" type=\"float\" value=\"0.7\" />\n"
        "    <input name=\"thin_film_thickness\" type=\"float\" value=\"450.0\" />\n"
        "  </open_pbr_surface>\n"
        "</materialx>\n";
    GpuMaterial openPbrMat{};
    TEST_ASSERT(LoadMaterialXString(openPbrXml, &openPbrMat), "open_pbr_surface parse failed");
    TEST_ASSERT(openPbrMat.metallic > 0.8f && openPbrMat.iridescence > 0.6f &&
                    fabsf(openPbrMat.iridescenceThicknessNm - 450.0f) < 1e-3f,
                "open_pbr_surface properties mismatched");

    // 4. Synthetic DDS formats: BC2, BC3, BC4, BC6H_UF16, RGBA16F, RGBA32F, RGBA8
    auto makeDx10Dds = [](uint32_t dxgiFmt, uint32_t w, uint32_t h, size_t payloadBytes) {
        std::vector<uint8_t> buf(148u + payloadBytes, 0u);
        auto writeU32 = [&](size_t off, uint32_t v) { std::memcpy(&buf[off], &v, 4u); };
        writeU32(0u, 0x20534444u);  // "DDS "
        writeU32(4u, 124u);         // dwSize
        writeU32(8u, 0x1007u);      // dwFlags
        writeU32(12u, h);           // dwHeight
        writeU32(16u, w);           // dwWidth
        writeU32(76u, 32u);         // ddspf.dwSize
        writeU32(80u, 0x00000004u); // DDPF_FOURCC
        writeU32(84u, 0x30315844u); // "DX10"
        writeU32(128u, dxgiFmt);    // dxgiFormat
        writeU32(132u, 3u);         // D3D10_RESOURCE_DIMENSION_TEXTURE2D
        writeU32(140u, 1u);         // arraySize
        return buf;
    };
    struct DdsCase {
        uint32_t dxgi;
        uint32_t w;
        uint32_t h;
        size_t bytes;
        CompressedTexFormat expectBc;
        bool expectHdr;
    };
    const DdsCase ddsCases[7] = {
        {74u, 4u, 4u, 16u, CompressedTexFormat::kBC2, false},
        {77u, 4u, 4u, 16u, CompressedTexFormat::kBC3, false},
        {80u, 4u, 4u, 8u, CompressedTexFormat::kBC4, false},
        {95u, 4u, 4u, 16u, CompressedTexFormat::kBC6H_UF16, true},
        {10u, 2u, 2u, 2u * 2u * 8u, CompressedTexFormat::kNone, true},
        {2u, 2u, 2u, 2u * 2u * 16u, CompressedTexFormat::kNone, true},
        {28u, 2u, 2u, 2u * 2u * 4u, CompressedTexFormat::kNone, false},
    };
    for (const DdsCase& dc : ddsCases) {
        std::vector<uint8_t> ddsBytes = makeDx10Dds(dc.dxgi, dc.w, dc.h, dc.bytes);
        HostTexture ddsTex;
        TEST_ASSERT(LoadDdsFromMemory(ddsBytes.data(), ddsBytes.size(), false, &ddsTex),
                    "Synthetic DDS format failed to load");
        TEST_ASSERT(ddsTex.width == dc.w && ddsTex.height == dc.h &&
                        ddsTex.bcFormat == dc.expectBc && ddsTex.isHDR == dc.expectHdr,
                    "Synthetic DDS format metadata mismatch");
    }

    // 5. Extended PBRT directives: Include, ObjectBegin/Instance, ActiveTransform, disk,
    // coateddiffuse
    const std::string incPbrt = std::string(PBRT_SOURCE_DIR) + "/build/test_ext_inc.pbrt";
    const std::string mainPbrt = std::string(PBRT_SOURCE_DIR) + "/build/test_ext_main.pbrt";
    TempFileGuard incGuard(incPbrt);
    TempFileGuard mainGuard(mainPbrt);
    {
        std::ofstream incf(incPbrt);
        incf << "Material \"coateddiffuse\" \"rgb reflectance\" [0.6 0.2 0.1] \"float roughness\" "
                "0.2\n";
        incf << "Shape \"disk\" \"float radius\" 0.5\n";
    }
    {
        std::ofstream mf(mainPbrt);
        mf << "LookAt 0 1 3  0 0 0  0 1 0\n";
        mf << "Camera \"perspective\" \"float fov\" 45\n";
        mf << "ActiveTransform EndTime\n";
        mf << "Translate -1 0 0\n";
        mf << "WorldBegin\n";
        mf << "ObjectBegin \"unit_disk\"\n";
        mf << "Include \"test_ext_inc.pbrt\"\n";
        mf << "ObjectEnd\n";
        mf << "ObjectInstance \"unit_disk\"\n";
        mf << "Translate 2 0 0\n";
        mf << "ObjectInstance \"unit_disk\"\n";
        mf << "WorldEnd\n";
    }
    SceneData pbrtExt;
    TEST_ASSERT(LoadSceneFromFile(mainPbrt, &pbrtExt), "Extended PBRT scene failed to load");
    TEST_ASSERT(pbrtExt.defaultCamera.hasEndPose && Length(pbrtExt.defaultCamera.endPosition -
                                                           pbrtExt.defaultCamera.position) > 0.5f,
                "PBRT ActiveTransform EndTime camera motion not loaded");
    TEST_ASSERT(pbrtExt.mesh.geom.size() >= 32u, "PBRT ObjectInstance disk geometry missing");

    // 6. PLY quad triangulation without normals/UVs
    const std::string quadPly = std::string(PBRT_SOURCE_DIR) + "/build/test_quad_ext.ply";
    TempFileGuard quadPlyGuard(quadPly);
    {
        std::ofstream pf(quadPly);
        pf << "ply\nformat ascii 1.0\n"
           << "element vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
           << "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
           << "-1 0 -1\n1 0 -1\n1 0 1\n-1 0 1\n4 0 1 2 3\n";
    }
    SceneData plyExt;
    TEST_ASSERT(LoadSceneFromFile(quadPly, &plyExt) && plyExt.mesh.geom.size() == 2u,
                "PLY quad triangulation without normals/UVs failed");

    std::printf("[PASS] TestNegativeAndExtendedLoaders\n");
    return true;
}

bool OracleP0_ZSobolNo256Periodicity() {
    uint32_t s0 = ZSobolSampleIndex(13u, 27u, 0u, 8u);
    uint32_t s256 = ZSobolSampleIndex(13u, 27u, 256u, 8u);
    TEST_ASSERT(s0 != s256, "ZSobolSampleIndex wrapped at sampleIdx=256");
    std::printf("[PASS] OracleP0_ZSobolNo256Periodicity (s0=%u, s256=%u)\n", s0, s256);
    return true;
}

bool OracleP0_PbrtFocusDistanceAndMtlxSubsurface() {
    const std::string pbrtPath = std::string(PBRT_SOURCE_DIR) + "/build/test_oracle_focus.pbrt";
    TempFileGuard pbrtGuard(pbrtPath);
    {
        std::ofstream pf(pbrtPath);
        pf << "Camera \"realistic\" \"string lensfile\" \"wide_22mm\" "
              "\"float focusdistance\" 4.0\n";
        pf << "WorldBegin\nShape \"sphere\" \"float radius\" 0.5\nWorldEnd\n";
    }
    SceneData pbrtScene;
    TEST_ASSERT(LoadSceneFromFile(pbrtPath, &pbrtScene), "Failed to load PBRT realistic test");
    TEST_ASSERT(fabsf(pbrtScene.defaultCamera.focalDistance - 4.0f) < 1e-4f,
                "PBRT focusdistance parameter was ignored");

    const std::string mtlxXml =
        "<materialx version=\"1.38\">\n"
        "  <standard_surface name=\"CoatSSS\" type=\"surfaceshader\">\n"
        "    <input name=\"base_color\" type=\"color3\" value=\"0.9, 0.7, 0.6\" />\n"
        "    <input name=\"coat\" type=\"float\" value=\"0.8\" />\n"
        "    <input name=\"subsurface\" type=\"float\" value=\"0.5\" />\n"
        "  </standard_surface>\n"
        "</materialx>\n";
    GpuMaterial m{};
    TEST_ASSERT(LoadMaterialXString(mtlxXml, &m), "LoadMaterialXString failed");
    TEST_ASSERT(m.clearcoat > 0.7f, "MaterialX subsurface overwrote clearcoat");
    TEST_ASSERT(m.type == static_cast<uint32_t>(MaterialType::kSubsurface),
                "MaterialX subsurface failed to select subsurface type");
    std::printf("[PASS] OracleP0_PbrtFocusDistanceAndMtlxSubsurface (focus=%.2f, coat=%.2f)\n",
                pbrtScene.defaultCamera.focalDistance, m.clearcoat);
    return true;
}

} // namespace pbrt_tests
