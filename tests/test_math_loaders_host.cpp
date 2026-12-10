#include "test_harness.hpp"

#include "accel/bvh_common.cuh"
#include "accel/cwbvh_traversal.cuh"
#include "camera/realistic_camera.cuh"
#include "core/math.cuh"
#include "gpu/caustics_sms.cuh"
#include "gpu/path_guiding.cuh"
#include "gpu/wavefront_queues.cuh"
#include "lights/env_map.hpp"
#include "lights/ies_loader.hpp"
#include "lights/light_bvh.cuh"
#include "lights/light_eval.cuh"
#include "lights/physical_sky.hpp"
#include "materials/material.cuh"
#include "materials/medium_stack.cuh"
#include "materials/thin_film.cuh"
#include "media/volume_grid.hpp"
#include "sampling/pixel_filter.cuh"
#include "sampling/sampler.cuh"
#include "scene/animation.hpp"
#include "scene/builtin_scenes.hpp"
#include "scene/dds_loader.hpp"
#include "scene/loaders/gltf_loader.hpp"
#include "scene/loaders/mtlx_loader.hpp"
#include "scene/loaders/pbrt_loader.hpp"
#include "scene/loaders/usd_loader.hpp"
#include "scene/procedural_shader.cuh"
#include "scene/scene_loader.hpp"
#include "scene/subdiv_displace.hpp"
#include "spectral/rgb2spec_lut.cuh"
#include "spectral/spectrum.cuh"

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

        const auto& alias = res.HostAliasTable();
        TEST_ASSERT(!alias.empty() &&
                        alias.size() == static_cast<size_t>(res.SampleWidth()) * res.SampleHeight(),
                    "Alias table size mismatch");

        DeviceEnvMapView hostView = res.View();
        hostView.aliasTable = alias.data();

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

    // 8K synthetic env map must engage FP16 half4 texture storage and capped 1024x512 alias grid.
    {
        HostEnvMap env8k;
        env8k.width = 8192u;
        env8k.height = 4096u;
        env8k.rgbaFloat.assign(static_cast<size_t>(8192u) * 4096u * 4u, 0.25f);
        EnvMapResource res8k;
        res8k.BuildAndUpload(env8k, 1.0f, 0.0f);
        TEST_ASSERT(res8k.Valid(), "8K EnvMapResource invalid");
        TEST_ASSERT(res8k.UsingHalf4(), "8K env map did not select IEEE FP16 half4 texture");
        TEST_ASSERT(res8k.SampleWidth() == 1024u && res8k.SampleHeight() == 512u,
                    "8K alias table grid was not capped at 1024x512");
        const size_t expectedTexBytes = static_cast<size_t>(8192u) * 4096u * 8u;
        const size_t expectedAliasBytes = static_cast<size_t>(1024u) * 512u * sizeof(AliasEntry);
        TEST_ASSERT(res8k.VramBytes() == expectedTexBytes + expectedAliasBytes,
                    "8K EnvMapResource VRAM tracking mismatch");
    }

    // HDR peaks > 65000 must stay in FP32 float4 to prevent FP16 overflow.
    {
        HostEnvMap envHdr;
        envHdr.width = 2049u;
        envHdr.height = 1025u;
        envHdr.rgbaFloat.assign(static_cast<size_t>(envHdr.width) * envHdr.height * 4u, 0.5f);
        envHdr.rgbaFloat[0] = 90000.0f;
        EnvMapResource resHdr;
        resHdr.BuildAndUpload(envHdr, 1.0f, 0.0f);
        TEST_ASSERT(resHdr.Valid() && !resHdr.UsingHalf4(),
                    "High-HDR env map (>65000) should keep FP32 float4 storage");
    }

    std::printf("[PASS] TestEnvMapNormalization (.hdr, .exr, & 8K FP16 Alias)\n");
    return true;
}

bool TestSamplingFiltersCameraAndAnimHost() {
    // 1. 256D Joe-Kuo Sobol + 2D stratification + 4-epoch multi-epoch & odd-log2Spp bijection
    float worst256MeanErr = 0.0f;
    for (uint32_t d = 0u; d < kSobolNumDims; ++d) {
        float sum = 0.0f;
        for (uint32_t s = 0u; s < 256u; ++s) {
            float v = ZSobolSample1D(s, d, kZSobolGlobalSeed);
            TEST_ASSERT(v >= 0.0f && v < 1.0f, "256D Sobol sample out of [0,1)");
            sum += v;
        }
        worst256MeanErr = fmaxf(worst256MeanErr, fabsf(sum / 256.0f - 0.5f));
    }
    TEST_ASSERT(worst256MeanErr < 0.06f, "256D Sobol uniformity deviated beyond tolerance");

    uint32_t worstPairBuckets = 64u;
    uint32_t maxPairBucketLoad = 0u;
    for (uint32_t pair = 0u; pair < 32u; ++pair) {
        uint32_t grid[64]{};
        for (uint32_t s = 0u; s < 64u; ++s) {
            Vec2f p = ZSobolSample2D(s, pair, kZSobolGlobalSeed);
            uint32_t gx = std::min(7u, static_cast<uint32_t>(p.x * 8.0f));
            uint32_t gy = std::min(7u, static_cast<uint32_t>(p.y * 8.0f));
            grid[gy * 8u + gx] += 1u;
        }
        uint32_t occupied = 0u;
        uint32_t maxLoad = 0u;
        for (uint32_t b = 0u; b < 64u; ++b) {
            if (grid[b] > 0u) ++occupied;
            if (grid[b] > maxLoad) maxLoad = grid[b];
        }
        worstPairBuckets = std::min(worstPairBuckets, occupied);
        maxPairBucketLoad = std::max(maxPairBucketLoad, maxLoad);
    }
    TEST_ASSERT(worstPairBuckets >= 32u && maxPairBucketLoad <= 4u,
                "256D Sobol 2D elementary interval t-bound failed");

    uint32_t e0 = ZSobolSampleIndex(13u, 27u, 0u, 8u);
    uint32_t e1 = ZSobolSampleIndex(13u, 27u, 256u, 8u);
    uint32_t e2 = ZSobolSampleIndex(13u, 27u, 512u, 8u);
    uint32_t e3 = ZSobolSampleIndex(13u, 27u, 768u, 8u);
    TEST_ASSERT(e0 != e1 && e0 != e2 && e0 != e3 && e1 != e2 && e1 != e3 && e2 != e3,
                "ZSobol multi-epoch collision detected");

    std::vector<uint32_t> seen(256u);
    for (uint32_t y = 0u; y < 16u; ++y) {
        for (uint32_t x = 0u; x < 16u; ++x) {
            seen[y * 16u + x] = ZSobolSampleIndex(x, y, 0u, 5u, kZSobolGlobalSeed);
        }
    }
    std::sort(seen.begin(), seen.end());
    for (uint32_t i = 1u; i < 256u; ++i) {
        TEST_ASSERT(seen[i] != seen[i - 1u], "Odd log2Spp ZSobol bijection collision");
    }

    // 2. Blue-noise 2x2 spatial error cancellation
    auto evalBlockVar = [](SamplerType st) -> float {
        constexpr uint32_t kW = 64u;
        constexpr uint32_t kSpp = 4u;
        uint32_t cfg = PackSamplerConfig(st, 2u);
        std::vector<float> img(kW * kW, 0.0f);
        for (uint32_t y = 0u; y < kW; ++y) {
            for (uint32_t x = 0u; x < kW; ++x) {
                uint32_t pix = y * kW + x;
                uint32_t pSeed = HashCombine(pix, 0x9E3779B9u);
                float acc = 0.0f;
                for (uint32_t s = 0u; s < kSpp; ++s) {
                    uint32_t key = ComputeSampleKey(pix, kW, s, cfg);
                    Vec2f u = SampleQmc2D(key, 0u, pSeed, cfg);
                    acc += (u.x * u.x + u.y * u.y < 0.5f) ? 1.0f : 0.0f;
                }
                img[pix] = acc / static_cast<float>(kSpp);
            }
        }
        constexpr float kExact = 0.39269908f;
        float mse = 0.0f;
        for (uint32_t by = 0u; by < kW / 2u; ++by) {
            for (uint32_t bx = 0u; bx < kW / 2u; ++bx) {
                float m =
                    0.25f *
                    (img[(by * 2u) * kW + bx * 2u] + img[(by * 2u) * kW + bx * 2u + 1u] +
                     img[(by * 2u + 1u) * kW + bx * 2u] + img[(by * 2u + 1u) * kW + bx * 2u + 1u]);
                float d = m - kExact;
                mse += d * d;
            }
        }
        return mse / static_cast<float>((kW / 2u) * (kW / 2u));
    };
    float bnVarZSobol = evalBlockVar(SamplerType::kZSobol);
    float bnVarOwen = evalBlockVar(SamplerType::kOwenSobol);
    float bnVarIndep = evalBlockVar(SamplerType::kIndependent);
    TEST_ASSERT(bnVarZSobol < 0.35f * bnVarOwen && bnVarZSobol < 0.35f * bnVarIndep,
                "ZSobol failed blue-noise 2x2 block variance reduction");

    // 3. Pixel filters (weight normalization + Mitchell negative lobes + Gaussian edge zero)
    struct FilterCfg {
        PixelFilterType type;
        float radius;
        float sigma;
        float B;
        float C;
    };
    const FilterCfg cfgs[] = {
        {PixelFilterType::kBox, 0.5f, 0.5f, 1.0f / 3.0f, 1.0f / 3.0f},
        {PixelFilterType::kGaussian, 1.5f, 0.5f, 1.0f / 3.0f, 1.0f / 3.0f},
        {PixelFilterType::kMitchell, 2.0f, 0.5f, 1.0f / 3.0f, 1.0f / 3.0f},
        {PixelFilterType::kMitchell, 2.0f, 0.5f, 0.0f, 0.5f},
        {PixelFilterType::kBlackmanHarris, 1.5f, 0.5f, 1.0f / 3.0f, 1.0f / 3.0f},
    };
    float worstFilterNormErr = 0.0f;
    for (const FilterCfg& fc : cfgs) {
        float sumW = 0.0f;
        float minW = 1e9f;
        uint32_t negCnt = 0u;
        for (uint32_t s = 0u; s < 4096u; ++s) {
            Vec2f u = ZSobolSample2D(s, 0u, kZSobolGlobalSeed);
            FilterSample fs =
                SamplePixelFilterWeighted(fc.type, fc.radius, fc.sigma, fc.B, fc.C, u);
            TEST_ASSERT(std::isfinite(fs.offset.x) && std::isfinite(fs.offset.y) &&
                            std::isfinite(fs.weight) && fabsf(fs.offset.x) <= fc.radius + 1e-4f &&
                            fabsf(fs.offset.y) <= fc.radius + 1e-4f,
                        "SamplePixelFilterWeighted invalid sample or weight");
            sumW += fs.weight;
            if (fs.weight < minW) minW = fs.weight;
            if (fs.weight < 0.0f) ++negCnt;
        }
        worstFilterNormErr = fmaxf(worstFilterNormErr, fabsf(sumW / 4096.0f - 1.0f));
        if (fc.type == PixelFilterType::kMitchell && fabsf(fc.B - 1.0f / 3.0f) < 0.01f) {
            TEST_ASSERT(negCnt > 100u && minW < -0.5f,
                        "Mitchell filter failed to sample negative sharpening lobes");
        }
    }
    TEST_ASSERT(worstFilterNormErr < 0.03f,
                "SamplePixelFilterWeighted expected weight deviated from 1.0");
    TEST_ASSERT(EvalPixelFilter(PixelFilterType::kGaussian, Vec2f(1.5f, 0.0f), 1.5f, 0.5f) == 0.0f,
                "Edge-zeroed Gaussian failed to vanish at radius boundary");

    // 4. Realistic camera polygonal aperture, 3 lens presets, and Abbe dispersion
    float maxApothem = cosf(kPi / 6.0f);
    for (int i = 0; i < 64; ++i) {
        Vec2f u(static_cast<float>((i * 17) % 64) / 64.0f + 0.005f,
                static_cast<float>((i * 29) % 64) / 64.0f + 0.005f);
        Vec2f p = SamplePolygonalAperture(u, 6, 0.0f);
        for (int b = 0; b < 6; ++b) {
            float ang = (static_cast<float>(b) + 0.5f) * (2.0f * kPi / 6.0f);
            TEST_ASSERT(p.x * cosf(ang) + p.y * sinf(ang) <= maxApothem + 1e-4f,
                        "Polygonal aperture sample outside N-gon");
        }
    }
    for (uint32_t pid = 1u; pid <= 3u; ++pid) {
        Point3f lo(0.0f);
        Vec3f ld(0.0f);
        float w = 0.0f;
        TEST_ASSERT(GenerateRealisticCameraRay(pid, 6, 0.0f, 36.0f, 0.75f, 0.35f, 0.45f,
                                               {0.5f, 0.5f}, &lo, &ld, &w) &&
                        ld.z > 0.25f && w > 0.05f,
                    "Realistic lens preset ray tracing failed");
    }
    {
        Point3f oB(0.0f), oR(0.0f);
        Vec3f dB(0.0f), dR(0.0f);
        float wB = 0.0f, wR = 0.0f;
        bool dispB = false, dispR = false;
        TEST_ASSERT(GenerateRealisticCameraRay(1u, 6, 0.0f, 36.0f, 1.0f, 0.15f, 0.2f, {0.5f, 0.5f},
                                               &oB, &dB, &wB, 450.0f, &dispB) &&
                        GenerateRealisticCameraRay(1u, 6, 0.0f, 36.0f, 1.0f, 0.15f, 0.2f,
                                                   {0.5f, 0.5f}, &oR, &dR, &wR, 650.0f, &dispR) &&
                        dispB && dispR && Length(dB - dR) > 1e-4f,
                    "RealisticCamera did not exhibit Abbe lens dispersion");
    }

    // 5. EvaluateSceneAnimation: SLERP, kStep, kCubicSpline, AnimSkin, MorphTarget
    {
        SceneData animSd;
        animSd.materials.push_back(MakeMatteMaterial(Vec3f(0.8f)));
        AddTriangle(animSd, Point3f(1.0f, 0.0f, 0.0f), Point3f(1.0f, 1.0f, 0.0f),
                    Point3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 0.0f, 1.0f),
                    Normal3f(0.0f, 0.0f, 1.0f), Normal3f(0.0f, 0.0f, 1.0f), 0u);
        animSd.blasMeshes.push_back(animSd.mesh);
        animSd.instances.push_back(HostInstanceDesc{0u, Mat4f::Identity()});

        AnimNode rootNode{};
        rootNode.instanceIndices.push_back(0);
        rootNode.skinIdx = 0;
        rootNode.baseMorphWeights = {0.0f};
        AnimNode jointNode{};
        animSd.animation.nodes = {rootNode, jointNode};

        AnimClip clip;
        clip.duration = 2.0f;
        AnimSampler rotSmp{
            {0.0f, 2.0f},
            {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, sinf(kPi * 0.25f), 0.0f, cosf(kPi * 0.25f)},
            4u,
            AnimInterpType::kLinear};
        AnimSampler sclSmp{
            {0.0f, 2.0f}, {1.0f, 1.0f, 1.0f, 3.0f, 3.0f, 3.0f}, 3u, AnimInterpType::kStep};
        AnimSampler cubicSmp{{0.0f, 2.0f},
                             {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                              0.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                             3u,
                             AnimInterpType::kCubicSpline};
        AnimSampler morphSmp{{0.0f, 2.0f}, {0.0f, 1.0f}, 1u, AnimInterpType::kLinear};
        clip.samplers = {rotSmp, sclSmp, cubicSmp, morphSmp};
        clip.channels = {
            AnimChannel{0, AnimPathType::kRotation, 0u},
            AnimChannel{0, AnimPathType::kScale, 1u},
            AnimChannel{1, AnimPathType::kTranslation, 2u},
            AnimChannel{0, AnimPathType::kWeights, 3u},
        };
        animSd.animation.clips.push_back(clip);
        animSd.animation.skins.push_back(AnimSkin{{1}, {Mat4f::Identity()}});

        DeformableMeshBinding bind;
        bind.nodeIdx = 0;
        bind.triStart = 0u;
        bind.triCount = 1u;
        for (int vi = 0; vi < 3; ++vi) {
            DeformableVertex dv{};
            dv.basePos = (vi == 0)
                             ? Point3f(1.0f, 0.0f, 0.0f)
                             : ((vi == 1) ? Point3f(1.0f, 1.0f, 0.0f) : Point3f(0.0f, 1.0f, 0.0f));
            dv.baseNormal = Normal3f(0.0f, 0.0f, 1.0f);
            dv.joints[0] = 0u;
            dv.weights[0] = 1.0f;
            bind.restVerts.push_back(dv);
            bind.triVertIndices.push_back(static_cast<uint32_t>(vi));
        }
        MorphTargetData mt;
        mt.posDeltas = {Vec3f(0.0f, 0.5f, 0.0f), Vec3f(0.0f), Vec3f(0.0f)};
        bind.morphTargets.push_back(mt);
        animSd.animation.deformBindings.push_back(bind);

        EvaluateSceneAnimation(&animSd, 1.0f);
        TEST_ASSERT(fabsf(animSd.instances[0].objToWorld.m[0] - cosf(kPi * 0.25f)) < 1e-3f,
                    "kRotation SLERP + kStep scale mismatch at t=1.0");
        TEST_ASSERT(fabsf(animSd.mesh.geom[0].v0.y - 0.25f) < 1e-3f &&
                        fabsf(animSd.mesh.geom[0].v0.x - 3.0f) < 1e-3f,
                    "Morph target or cubic-spline skin deformation mismatch");
    }

    std::printf("[PASS] TestSamplingFiltersCameraAndAnimHost (dim256Err=%.4f, filterErr=%.4f)\n",
                worst256MeanErr, worstFilterNormErr);
    return true;
}

bool TestSpectralLightsGuidingAndSmsHost() {
    // 1. RGB2Spec LUT round-trip MAE + 4-lambda HWSS vs 1-lambda variance + CauchyIOR
    auto integrateRgb2Spec = [](const Vec3f& rgb) -> Vec3f {
        Vec3f xyz(0.0f);
        constexpr int kBins = 128;
        for (int i = 0; i < kBins; ++i) {
            float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(kBins);
            float lam = kLambdaMin + u * kLambdaSpan;
            float lams[4] = {lam, lam, lam, lam};
            float4 s4 = EvalRgbSpectrum4(kRgb2SpecLutHost, rgb, lams);
            Vec3f cie = EvalCieXYZ(lam);
            xyz.x += cie.x * (kCieNormX * s4.x);
            xyz.y += cie.y * (kCieNormY * s4.x);
            xyz.z += cie.z * (kCieNormZ * s4.x);
        }
        xyz *= (1.0f / static_cast<float>(kBins));
        return XYZToLinearRGB(xyz);
    };
    const Vec3f corners[8] = {
        Vec3f(0.0f),
        Vec3f(1.0f),
        Vec3f(1.0f, 0.0f, 0.0f),
        Vec3f(0.0f, 1.0f, 0.0f),
        Vec3f(0.0f, 0.0f, 1.0f),
        Vec3f(1.0f, 1.0f, 0.0f),
        Vec3f(0.0f, 1.0f, 1.0f),
        Vec3f(1.0f, 0.0f, 1.0f),
    };
    float lutMaeSum = 0.0f;
    for (int i = 0; i < 8; ++i) {
        Vec3f err = Abs(integrateRgb2Spec(corners[i]) - corners[i]);
        float mae = (err.x + err.y + err.z) * (1.0f / 3.0f);
        TEST_ASSERT(mae < 0.01f, "RGB2Spec LUT corner round-trip MAE exceeded 0.01");
        lutMaeSum += mae;
    }
    for (uint32_t i = 0u; i < 56u; ++i) {
        Vec3f rgb(fmodf(static_cast<float>(i) * 0.618034f, 1.0f),
                  fmodf(static_cast<float>(i + 17u) * 0.381966f, 1.0f),
                  fmodf(static_cast<float>(i + 31u) * 0.754878f, 1.0f));
        Vec3f err = Abs(integrateRgb2Spec(rgb) - rgb);
        lutMaeSum += (err.x + err.y + err.z) * (1.0f / 3.0f);
    }
    TEST_ASSERT(lutMaeSum / 64.0f < 0.005f, "RGB2Spec LUT mean MAE exceeded 0.005");

    Vec3f sumW4(0.0f), sumW1(0.0f);
    float var4 = 0.0f, var1 = 0.0f;
    const Vec3f skyTarget(0.45f, 0.65f, 0.90f);
    for (int i = 0; i < 256; ++i) {
        SampledWavelengths sw = SampleHeroWavelengths((static_cast<float>(i) + 0.5f) / 256.0f);
        sumW4 += SpectralToLinearRGB4(make_float4(1.0f, 1.0f, 1.0f, 1.0f), sw.lambda[0]);
        sumW1 += SpectralToLinearRGB4(make_float4(1.0f, 0.0f, 0.0f, 0.0f), -sw.lambda[0]);
        float4 s4 = EvalRgbSpectrum4(kRgb2SpecLutHost, skyTarget, sw.lambda);
        var4 += LengthSquared(SpectralToLinearRGB4(s4, sw.lambda[0]) - skyTarget);
        var1 += LengthSquared(
            SpectralToLinearRGB4(make_float4(s4.x, 0.0f, 0.0f, 0.0f), -sw.lambda[0]) - skyTarget);
    }
    TEST_ASSERT(MaxComponent(Abs(sumW4 / 256.0f - Vec3f(1.0f))) < 0.02f &&
                    MaxComponent(Abs(sumW1 / 256.0f - Vec3f(1.0f))) < 0.02f &&
                    sqrtf(var4) < 0.5f * sqrtf(var1),
                "HWSS 4-wavelength flat-white or variance reduction failed");

    float nBlue = CauchyIOR(1.52f, 58.0f, 450.0f);
    float nD = CauchyIOR(1.52f, 58.0f, 587.56f);
    float nRed = CauchyIOR(1.52f, 58.0f, 650.0f);
    TEST_ASSERT(nBlue > nD && fabsf(nD - 1.52f) < 1e-4f && nD > nRed &&
                    fabsf(EvalRgbSpectrum(Vec3f(1.0f), 550.0f) - 1.0f) < 1e-4f,
                "CauchyIOR or flat-white EvalRgbSpectrum failed");

    // 2. Analytic sphere/quad/disk lights, IES profile, .vol round-trip, and BlackbodyRGB
    Point3f origin(0.0f);
    Normal3f up(0.0f, 1.0f, 0.0f);
    GpuPunctualLight sphereL{};
    sphereL.type = static_cast<uint32_t>(PunctualLightType::kSphere);
    sphereL.position = Point3f(0.0f, 3.0f, 0.0f);
    sphereL.radius = 0.75f;
    sphereL.colorIntensity = Vec3f(4.0f);
    float expOmega = 2.0f * kPi * (1.0f - sqrtf(1.0f - (0.75f * 0.75f) / 9.0f));
    float estOmega = 0.0f;
    for (uint32_t i = 0u; i < 1024u; ++i) {
        PunctualSampleResult ps = SamplePunctualLightDist(sphereL, origin, 1e-4f, up,
                                                          SobolSample2D(i, 0u, 101u), nullptr, 0u);
        TEST_ASSERT(ps.valid && !ps.isDelta && ps.pdf > 0.0f, "Invalid sphere light sample");
        estOmega += 1.0f / ps.pdf;
    }
    TEST_ASSERT(fabsf(estOmega / 1024.0f - expOmega) < 1e-3f,
                "Sphere light solid angle PDF mismatch");

    const std::string iesText = "IESNA:LM-63-1995\n[TEST]\nTILT=NONE\n1 1000 1.0 3 1 1 2 0 0 0\n"
                                "1.0 1.0 50.0\n0.0 45.0 90.0\n0.0\n1000.0 500.0 0.0\n";
    HostTexture iesTex;
    float peakCd = 0.0f;
    TEST_ASSERT(LoadIESProfileFromMemory(iesText, &iesTex, &peakCd) &&
                    fabsf(peakCd - 1000.0f) < 1e-2f && iesTex.Valid(),
                "IES profile parse failed");

    HostVolumeGrid cloud = MakeProceduralCloudVolume(16u, 16u, 16u, Point3f(-1.0f), Point3f(1.0f));
    const std::string volPath = std::string(PBRT_SOURCE_DIR) + "/build/test_cloud_host.vol";
    TempFileGuard volGuard(volPath);
    HostVolumeGrid loaded;
    TEST_ASSERT(SaveVolFile(volPath, cloud) && LoadVolumeFile(volPath, &loaded) &&
                    loaded.density.size() == cloud.density.size(),
                ".vol save/reload failed");
    float maxVolDiff = 0.0f;
    for (size_t i = 0; i < cloud.density.size(); ++i)
        maxVolDiff = std::max(maxVolDiff, fabsf(cloud.density[i] - loaded.density[i]));
    TEST_ASSERT(maxVolDiff < 1e-6f, "Reloaded .vol voxel mismatch");
    Vec3f bbCool = BlackbodyRGB(1500.0f);
    Vec3f bbHot = BlackbodyRGB(4800.0f);
    TEST_ASSERT(bbCool.x > bbCool.z && Luminance(bbHot) > Luminance(bbCool),
                "Blackbody Planckian ordering failed");

    // 3. Path guiding 2-lobe EM + SampleVMF + collision-checked spatial hash
    {
        GuidingCell cell{};
        Vec3f dA = Normalize(Vec3f(1.0f, 1.0f, 0.0f));
        Vec3f dB = Normalize(Vec3f(-1.0f, 1.0f, 0.0f));
        for (int iter = 0; iter < 2; ++iter) {
            for (int i = 0; i < 64; ++i) {
                float dx = 0.03f * static_cast<float>((i & 3) - 1);
                float dz = 0.03f * static_cast<float>(((i >> 2) & 3) - 1);
                RecordGuidingSampleAtomic(&cell, 0u, Normalize(dA + Vec3f(dx, 0.0f, dz)), 2.0f);
                RecordGuidingSampleAtomic(&cell, 0u, Normalize(dB + Vec3f(-dx, 0.0f, dz)), 2.0f);
            }
            FinalizeGuidingCellStats(&cell);
        }
        TEST_ASSERT(fmaxf(Dot(cell.dir0, dA), Dot(cell.dir1, dA)) > 0.90f &&
                        fmaxf(Dot(cell.dir0, dB), Dot(cell.dir1, dB)) > 0.90f &&
                        cell.kappa0 > 5.0f && cell.kappa1 > 5.0f && cell.mixWeight >= 0.30f &&
                        cell.mixWeight <= 0.70f,
                    "2-lobe EM guiding failed bimodal separation");
        float vmfPdf = 0.0f;
        Vec3f vmfDir = SampleVMF(dA, 12.0f, Vec2f(0.35f, 0.65f), &vmfPdf);
        TEST_ASSERT(fabsf(Length(vmfDir) - 1.0f) < 1e-4f && vmfPdf > 0.0f,
                    "SampleVMF produced invalid direction or PDF");

        std::vector<GuidingCell> grid(kGuidingGridCells);
        Point3f bMin(-2.0f);
        Vec3f invDiag(0.25f);
        Point3f p1(-0.5f, 0.5f, 0.25f);
        uint32_t k1 = 0u, h1 = 0u;
        HashGuidingKeyAndSlot(p1, bMin, invDiag, &k1, &h1);
        uint32_t slot1 = ClaimOrFindGuidingCell(grid.data(), k1, h1);
        uint32_t slot2 = ClaimOrFindGuidingCell(grid.data(), k1 + 1u, h1);
        TEST_ASSERT(slot1 == h1 && slot2 == ((h1 + 1u) & (kGuidingGridCells - 1u)) &&
                        FindGuidingCell(grid.data(), p1, bMin, invDiag) == slot1,
                    "Guiding spatial hash linear probing failed collision isolation");
    }

    // 4. SMS analytic radiometry (flat mirror, flat glass + Snell's law, analytic sphere)
    {
        std::vector<GpuMaterial> mats{
            MakeMatteMaterial(Vec3f(0.8f)),
            MakeMirrorMaterial(Vec3f(1.0f)),
            MakeGlassMaterial(Vec3f(1.0f), 1.5f),
        };
        std::vector<TriGeom> tgs(1);
        tgs[0].v0 = Point3f(-2.0f, 1.0f, -2.0f);
        tgs[0].v1 = Point3f(2.0f, 1.0f, -2.0f);
        tgs[0].v2 = Point3f(0.0f, 1.0f, 2.0f);
        std::vector<TriShading> tss(1);
        tss[0].n0 = tss[0].n1 = tss[0].n2 = Normal3f(0.0f, -1.0f, 0.0f);
        tss[0].geomNormal = Normal3f(0.0f, -1.0f, 0.0f);
        tss[0].matId = 1u;
        tss[0].lightId = -1;
        std::vector<GpuSpecularPrim> sprims{GpuSpecularPrim{0u, 0xFFFFFFFFu, 1.0f, 1.0f}};
        GpuPunctualLight pl{};
        pl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pl.position = Point3f(0.6f, 0.0f, 0.0f);
        pl.colorIntensity = Vec3f(10.0f);
        std::vector<GpuPunctualLight> pls{pl};
        LightBVHBuildResult lb = BuildLightBVH({}, pls);
        DeviceSceneView sv{};
        sv.triGeom = tgs.data();
        sv.triShading = tss.data();
        sv.materials = mats.data();
        sv.specularPrims = sprims.data();
        sv.specularPrimCount = 1u;
        sv.lightNodes = lb.nodes.data();
        sv.lightNodeCount = static_cast<uint32_t>(lb.nodes.size());
        sv.punctualLights = lb.punctualLights.data();
        sv.punctualLightCount = static_cast<uint32_t>(lb.punctualLights.size());
        sv.probLightBvh = 1.0f;
        SmsCausticResult res{};
        bool ok = TrySolveSmsCaustic<0>(sv, Point3f(-0.6f, 0.0f, 0.0f), 1e-4f, up, up, mats[0], 0u,
                                        Normalize(Vec3f(0.0f, 1.0f, 0.3f)), 0u, 123u, 0.0f, 0.0f,
                                        kEmptyMediumStack, &res);
        float d0 = sqrtf(0.6f * 0.6f + 1.0f);
        float refVal = (0.8f * kInvPi) * 10.0f * (1.0f / d0) / ((2.0f * d0) * (2.0f * d0));
        TEST_ASSERT(ok && fabsf(res.ld4.x - refVal) / refVal < 0.015f,
                    "SMS flat mirror point-light radiometry failed 1.5% tolerance");

        // Glass Snell's law + analytic sphere mirror/glass
        tgs[0].v0 = Point3f(-3.0f, 1.0f, 3.0f);
        tgs[0].v1 = Point3f(3.0f, 1.0f, 3.0f);
        tgs[0].v2 = Point3f(0.0f, 1.0f, -3.0f);
        tss[0].n0 = tss[0].n1 = tss[0].n2 = up;
        tss[0].geomNormal = up;
        tss[0].matId = 2u;
        Point3f xSpec(0.0f);
        Normal3f nSpec(0.0f);
        float detST = 0.0f;
        bool snellOk = SolveSpecularManifoldTriangle(
            tgs[0], tss[0], mats[2], Point3f(-0.4f, 0.0f, 0.0f), Point3f(0.9f, 2.5f, 0.0f), &xSpec,
            &nSpec, &detST, false, Vec3f(0.0f, 1.0f, 0.0f), false);
        float sinAir = Length(Cross(Normalize(Point3f(0.9f, 2.5f, 0.0f) - xSpec), nSpec));
        float sinGlass = Length(Cross(Normalize(Point3f(-0.4f, 0.0f, 0.0f) - xSpec), nSpec));
        TEST_ASSERT(snellOk && fabsf(1.0f * sinAir - 1.5f * sinGlass) < 1e-3f,
                    "SMS off-axis refraction violated Snell's law");

        GpuSpherePrim sph{Point3f(0.0f, 0.6f, 0.0f), 0.35f, 0u, 0u, 0u, 0u};
        Point3f xM(0.0f), xG(0.0f);
        Normal3f nM(0.0f), nG(0.0f);
        float detM = 0.0f, detG = 0.0f;
        TEST_ASSERT(SolveSpecularManifoldSphere(sph, mats[1], Point3f(-0.7f, 0.0f, 0.0f),
                                                Point3f(0.7f, 0.0f, 0.0f), &xM, &nM, &detM) &&
                        detM > 0.0f && fabsf(Length(xM - sph.center) - sph.radius) < 1e-3f &&
                        SolveSpecularManifoldSphere(sph, mats[2], Point3f(0.0f),
                                                    Point3f(0.2f, 2.0f, 0.0f), &xG, &nG, &detG) &&
                        detG > 0.0f && fabsf(Length(xG - sph.center) - sph.radius) < 1e-3f,
                    "Analytic sphere SMS solver failed");
    }

    std::printf("[PASS] TestSpectralLightsGuidingAndSmsHost\n");
    return true;
}

bool TestP23LightBvhAndAnalyticHost() {
    // 1. Unified Light BVH PMF normalization over mixed area + point + spot + sphere + disk + quad
    {
        std::vector<GpuAreaLight> areaLights(2);
        areaLights[0].v0 = Point3f(-0.5f, 3.0f, -0.5f);
        areaLights[0].v1 = Point3f(0.5f, 3.0f, -0.5f);
        areaLights[0].v2 = Point3f(0.5f, 3.0f, 0.5f);
        areaLights[0].normal = Normal3f(0.0f, -1.0f, 0.0f);
        areaLights[0].area = 0.5f;
        areaLights[0].radiance = Vec3f(8.0f, 7.0f, 6.0f);

        areaLights[1].v0 = Point3f(-0.5f, 3.0f, -0.5f);
        areaLights[1].v1 = Point3f(0.5f, 3.0f, 0.5f);
        areaLights[1].v2 = Point3f(-0.5f, 3.0f, 0.5f);
        areaLights[1].normal = Normal3f(0.0f, -1.0f, 0.0f);
        areaLights[1].area = 0.5f;
        areaLights[1].radiance = Vec3f(8.0f, 7.0f, 6.0f);

        std::vector<GpuPunctualLight> punctual(6);
        punctual[0].type = static_cast<uint32_t>(PunctualLightType::kPoint);
        punctual[0].position = Point3f(-1.5f, 2.5f, 0.5f);
        punctual[0].colorIntensity = Vec3f(12.0f, 10.0f, 8.0f);

        punctual[1].type = static_cast<uint32_t>(PunctualLightType::kSpot);
        punctual[1].position = Point3f(1.5f, 3.0f, 0.0f);
        punctual[1].direction = Normalize(Vec3f(-0.3f, -1.0f, 0.0f));
        punctual[1].cosOuter = cosf(Radians(40.0f));
        punctual[1].cosInner = cosf(Radians(20.0f));
        punctual[1].colorIntensity = Vec3f(20.0f);

        punctual[2].type = static_cast<uint32_t>(PunctualLightType::kSphere);
        punctual[2].position = Point3f(0.0f, 2.2f, -1.5f);
        punctual[2].radius = 0.35f;
        punctual[2].colorIntensity = Vec3f(6.0f, 8.0f, 10.0f);

        punctual[3].type = static_cast<uint32_t>(PunctualLightType::kDisk);
        punctual[3].position = Point3f(-1.0f, 2.8f, -1.0f);
        punctual[3].direction = Vec3f(0.0f, -1.0f, 0.0f);
        punctual[3].radius = 0.45f;
        punctual[3].colorIntensity = Vec3f(9.0f);

        punctual[4].type = static_cast<uint32_t>(PunctualLightType::kQuad);
        punctual[4].position = Point3f(0.8f, 2.6f, 0.8f);
        punctual[4].edgeU = Vec3f(0.6f, 0.0f, 0.0f);
        punctual[4].edgeV = Vec3f(0.15f, 0.0f, 0.55f);
        punctual[4].direction = Vec3f(0.0f, -1.0f, 0.0f);
        punctual[4].colorIntensity = Vec3f(11.0f);

        punctual[5].type = static_cast<uint32_t>(PunctualLightType::kDirectional);
        punctual[5].direction = Normalize(Vec3f(0.2f, -1.0f, -0.3f));
        punctual[5].colorIntensity = Vec3f(3.0f);

        LightBVHResource lbvh;
        lbvh.BuildAndUpload(areaLights, punctual);
        TEST_ASSERT(lbvh.HasAnalyticLights(), "Expected analytic lights flag in unified BVH");
        TEST_ASSERT(lbvh.DirectionalCount() == 1u,
                    "Expected 1 directional light excluded from BVH");

        const auto& nodes = lbvh.HostNodes();
        const auto& aLights = lbvh.HostLights();
        const auto& pLights = lbvh.HostPunctualLights();
        Point3f shadeP(0.2f, 0.0f, 0.1f);
        Normal3f shadeN(0.0f, 1.0f, 0.0f);

        float sumPmf = 0.0f;
        for (uint32_t i = 0u; i < static_cast<uint32_t>(aLights.size()); ++i) {
            float pmf = LightBVHPmf(nodes.data(), aLights.data(),
                                    static_cast<uint32_t>(nodes.size()), shadeP, shadeN, true, i);
            TEST_ASSERT(pmf > 0.0f && pmf <= 1.0f, "Invalid unified area PMF");
            sumPmf += pmf;
        }
        for (uint32_t i = 0u; i < 5u; ++i) {
            float pmf =
                LightBVHPmfPunctual(nodes.data(), pLights.data(),
                                    static_cast<uint32_t>(nodes.size()), shadeP, shadeN, true, i);
            TEST_ASSERT(pmf >= 0.0f && pmf <= 1.0f, "Invalid unified punctual PMF");
            sumPmf += pmf;
        }
        TEST_ASSERT(fabsf(sumPmf - 1.0f) < 1e-4f, "Unified LightBVH PMFs must sum to 1.0");

        for (uint32_t s = 0u; s < 32u; ++s) {
            float uSel = SobolSample1D(s, 0u, 777u);
            Vec2f uPos = SobolSample2D(s, 1u, 888u);
            LightSampleResult ls =
                SampleLightBVH(nodes.data(), aLights.data(), pLights.data(), nullptr, nullptr,
                               nullptr, 0u, static_cast<uint32_t>(nodes.size()), shadeP, 0.0f,
                               shadeN, shadeN, true, uSel, uPos);
            TEST_ASSERT(ls.valid && ls.pmf > 0.0f,
                        "Unified SampleLightBVH returned invalid sample");
            float checkPmf =
                ls.isPunctual
                    ? LightBVHPmfPunctual(nodes.data(), pLights.data(),
                                          static_cast<uint32_t>(nodes.size()), shadeP, shadeN, true,
                                          ls.lightIdx)
                    : LightBVHPmf(nodes.data(), aLights.data(), static_cast<uint32_t>(nodes.size()),
                                  shadeP, shadeN, true, ls.lightIdx);
            TEST_ASSERT(fabsf(ls.pmf - checkPmf) < 1e-5f,
                        "Unified SampleLightBVH PMF differs from bottom-up LightBVHPmf");
        }
    }

    // 2. Spotlight cosThetaE pruning (0 importance outside cone, positive inside)
    {
        GpuPunctualLight spot{};
        spot.type = static_cast<uint32_t>(PunctualLightType::kSpot);
        spot.position = Point3f(0.0f, 3.0f, 0.0f);
        spot.direction = Vec3f(0.0f, -1.0f, 0.0f);
        spot.cosOuter = cosf(Radians(25.0f));
        spot.cosInner = cosf(Radians(15.0f));
        spot.colorIntensity = Vec3f(30.0f);

        GpuPunctualLight point{};
        point.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        point.position = Point3f(5.0f, 3.0f, 0.0f);
        point.colorIntensity = Vec3f(10.0f);

        LightBVHResource lbvh;
        lbvh.BuildAndUpload({}, {spot, point});
        const auto& nodes = lbvh.HostNodes();
        const auto& pls = lbvh.HostPunctualLights();
        uint32_t spotLeaf = pls[0].leafNodeIdx;
        TEST_ASSERT(spotLeaf < nodes.size(), "Spotlight leaf index invalid");

        Normal3f up(0.0f, 1.0f, 0.0f);
        Point3f insidePt(0.3f, 0.0f, 0.0f);
        Point3f outsidePt(3.0f, 0.0f, 0.0f); // 45 deg > 25 deg outer cone
        TEST_ASSERT(LightClusterImportance(nodes[spotLeaf], insidePt, up, true) > 0.0f,
                    "Spotlight cluster importance must be positive inside cone");
        TEST_ASSERT(LightClusterImportance(nodes[spotLeaf], outsidePt, up, true) == 0.0f,
                    "Spotlight cluster importance must be 0 outside cosThetaE cone");
        TEST_ASSERT(LightBVHPmfPunctual(nodes.data(), pls.data(),
                                        static_cast<uint32_t>(nodes.size()), outsidePt, up, true,
                                        0u) == 0.0f,
                    "Spotlight PMF outside cone must be pruned to 0");
    }

    // 3. Balanced depth fallback + unlimited depth > 64 parentIdx LightBVHPmf
    {
        std::vector<GpuAreaLight> expLights(128);
        for (int i = 0; i < 128; ++i) {
            float x = std::pow(1.15f, static_cast<float>(i));
            expLights[i].v0 = Point3f(x, 3.0f, -0.1f);
            expLights[i].v1 = Point3f(x + 0.1f, 3.0f, -0.1f);
            expLights[i].v2 = Point3f(x, 3.0f, 0.1f);
            expLights[i].normal = Normal3f(0.0f, -1.0f, 0.0f);
            expLights[i].area = 0.01f;
            expLights[i].radiance = Vec3f(5.0f);
        }
        LightBVHResource balBvh;
        balBvh.BuildAndUpload(expLights);
        TEST_ASSERT(balBvh.MaxDepth() <= 45u,
                    "Exponential light positions must remain depth-balanced <= 45");

        // Synthetic depth-74 chain testing > 64 depth parentIdx bottom-up traversal
        constexpr uint32_t kChainLights = 76u;
        std::vector<LightBVHNode> chainNodes(kChainLights * 2u - 1u);
        std::vector<GpuAreaLight> chainLights(kChainLights);
        for (uint32_t i = 0u; i < kChainLights; ++i) {
            chainLights[i].v0 = Point3f(static_cast<float>(i), 3.0f, -0.2f);
            chainLights[i].v1 = Point3f(static_cast<float>(i) + 0.2f, 3.0f, -0.2f);
            chainLights[i].v2 = Point3f(static_cast<float>(i), 3.0f, 0.2f);
            chainLights[i].normal = Normal3f(0.0f, -1.0f, 0.0f);
            chainLights[i].area = 0.04f;
            chainLights[i].radiance = Vec3f(4.0f);
            chainLights[i].power = 4.0f;
        }
        // Build right-leaning binary chain in preorder: internal i at 2*i, leaf i at 2*i+1
        for (uint32_t i = 0u; i < kChainLights - 1u; ++i) {
            uint32_t intIdx = 2u * i;
            uint32_t leftIdx = 2u * i + 1u;
            uint32_t rightIdx = (i + 1u < kChainLights - 1u) ? (2u * (i + 1u)) : (2u * i + 2u);
            chainNodes[intIdx].bounds =
                Bounds3f(Point3f(0.0f, 3.0f, -0.2f), Point3f(80.0f, 3.0f, 0.2f));
            chainNodes[intIdx].axis = Vec3f(0.0f, -1.0f, 0.0f);
            chainNodes[intIdx].cosThetaO = 1.0f;
            chainNodes[intIdx].cosThetaE = 0.0f;
            chainNodes[intIdx].phi = static_cast<float>(kChainLights - i) * 4.0f;
            chainNodes[intIdx].leftOrLight = rightIdx;
            chainNodes[intIdx].isLeaf = 0u;
            chainNodes[intIdx].parentIdx = (i == 0u) ? 0xFFFFFFFFu : (2u * (i - 1u));

            chainNodes[leftIdx].bounds =
                Bounds3f(Point3f(static_cast<float>(i), 3.0f, -0.2f),
                         Point3f(static_cast<float>(i) + 0.2f, 3.0f, 0.2f));
            chainNodes[leftIdx].axis = Vec3f(0.0f, -1.0f, 0.0f);
            chainNodes[leftIdx].cosThetaO = 1.0f;
            chainNodes[leftIdx].cosThetaE = 0.0f;
            chainNodes[leftIdx].phi = 4.0f;
            chainNodes[leftIdx].leftOrLight = i;
            chainNodes[leftIdx].isLeaf = 1u;
            chainNodes[leftIdx].parentIdx = intIdx;
            chainLights[i].leafNodeIdx = leftIdx;
        }
        uint32_t lastLeafIdx = 2u * (kChainLights - 2u) + 2u;
        uint32_t lastIdx = kChainLights - 1u;
        chainNodes[lastLeafIdx].bounds =
            Bounds3f(Point3f(static_cast<float>(lastIdx), 3.0f, -0.2f),
                     Point3f(static_cast<float>(lastIdx) + 0.2f, 3.0f, 0.2f));
        chainNodes[lastLeafIdx].axis = Vec3f(0.0f, -1.0f, 0.0f);
        chainNodes[lastLeafIdx].cosThetaO = 1.0f;
        chainNodes[lastLeafIdx].cosThetaE = 0.0f;
        chainNodes[lastLeafIdx].phi = 4.0f;
        chainNodes[lastLeafIdx].leftOrLight = lastIdx;
        chainNodes[lastLeafIdx].isLeaf = 1u;
        chainNodes[lastLeafIdx].parentIdx = 2u * (kChainLights - 2u);
        chainLights[lastIdx].leafNodeIdx = lastLeafIdx;

        float chainSum = 0.0f;
        Point3f qP(20.0f, 0.0f, 0.0f);
        Normal3f qN(0.0f, 1.0f, 0.0f);
        for (uint32_t i = 0u; i < kChainLights; ++i) {
            float pmf = LightBVHPmf(chainNodes.data(), chainLights.data(),
                                    static_cast<uint32_t>(chainNodes.size()), qP, qN, true, i);
            TEST_ASSERT(pmf > 0.0f && std::isfinite(pmf), "Depth-75 LightBVHPmf underflowed");
            chainSum += pmf;
        }
        TEST_ASSERT(fabsf(chainSum - 1.0f) < 1e-4f, "Depth-75 LightBVHPmf sum != 1.0");
    }

    // 4. LightBVHResource::Refit matches fresh rebuild after moving lights
    {
        std::vector<GpuAreaLight> a0(2);
        a0[0].v0 = Point3f(-2.0f, 2.0f, -0.5f);
        a0[0].v1 = Point3f(-1.5f, 2.0f, -0.5f);
        a0[0].v2 = Point3f(-1.5f, 2.0f, 0.5f);
        a0[0].normal = Normal3f(0.0f, -1.0f, 0.0f);
        a0[0].area = 0.25f;
        a0[0].radiance = Vec3f(5.0f);
        a0[1].v0 = Point3f(1.5f, 2.0f, -0.5f);
        a0[1].v1 = Point3f(2.0f, 2.0f, -0.5f);
        a0[1].v2 = Point3f(2.0f, 2.0f, 0.5f);
        a0[1].normal = Normal3f(0.0f, -1.0f, 0.0f);
        a0[1].area = 0.25f;
        a0[1].radiance = Vec3f(8.0f);

        GpuPunctualLight p0{};
        p0.type = static_cast<uint32_t>(PunctualLightType::kSphere);
        p0.position = Point3f(0.0f, 2.5f, 0.0f);
        p0.radius = 0.3f;
        p0.colorIntensity = Vec3f(6.0f);

        LightBVHResource refitBvh;
        refitBvh.BuildAndUpload(a0, {p0});

        std::vector<GpuAreaLight> a1 = a0;
        a1[0].v0.y += 0.4f;
        a1[0].v1.y += 0.4f;
        a1[0].v2.y += 0.4f;
        a1[1].radiance = Vec3f(14.0f);
        a1[1].power = 0.0f; // Force recompute from radiance
        GpuPunctualLight p1 = p0;
        p1.position = Point3f(0.1f, 3.1f, 0.2f);
        p1.radius = 0.45f;

        refitBvh.Refit(a1, {p1});
        LightBVHResource freshBvh;
        freshBvh.BuildAndUpload(a1, {p1});

        TEST_ASSERT(fabsf(refitBvh.TotalPower() - freshBvh.TotalPower()) < 1e-3f,
                    "Refit TotalPower mismatch vs fresh rebuild");
        Point3f tp(0.0f, 0.0f, 0.0f);
        Normal3f tn(0.0f, 1.0f, 0.0f);
        for (uint32_t i = 0u; i < 2u; ++i) {
            float pmfR = LightBVHPmf(refitBvh.HostNodes().data(), refitBvh.HostLights().data(),
                                     refitBvh.NodeCount(), tp, tn, true, i);
            float pmfF = LightBVHPmf(freshBvh.HostNodes().data(), freshBvh.HostLights().data(),
                                     freshBvh.NodeCount(), tp, tn, true, i);
            TEST_ASSERT(fabsf(pmfR - pmfF) < 1e-4f, "Refit area PMF mismatch vs fresh rebuild");
        }
        float pmfPR =
            LightBVHPmfPunctual(refitBvh.HostNodes().data(), refitBvh.HostPunctualLights().data(),
                                refitBvh.NodeCount(), tp, tn, true, 0u);
        float pmfPF =
            LightBVHPmfPunctual(freshBvh.HostNodes().data(), freshBvh.HostPunctualLights().data(),
                                freshBvh.NodeCount(), tp, tn, true, 0u);
        TEST_ASSERT(fabsf(pmfPR - pmfPF) < 1e-4f, "Refit punctual PMF mismatch vs fresh rebuild");
    }

    // 5. Solid-angle kDisk PDF agreement (face-on & 75 deg oblique) & MC sphere integral == 1.0
    {
        GpuPunctualLight disk{};
        disk.type = static_cast<uint32_t>(PunctualLightType::kDisk);
        disk.position = Point3f(0.0f, 0.0f, 0.0f);
        disk.direction = Vec3f(0.0f, 1.0f, 0.0f);
        disk.radius = 0.85f;
        disk.colorIntensity = Vec3f(5.0f);

        Point3f facePt(0.0f, 1.5f, 0.0f);
        Point3f obliquePt(2.5f, 2.5f / tanf(Radians(75.0f)), 0.0f);
        Normal3f n(0.0f, -1.0f, 0.0f);

        for (const Point3f& p : {facePt, obliquePt}) {
            double omegaEst = 0.0;
            constexpr uint32_t kNSamp = 1024u;
            for (uint32_t i = 0u; i < kNSamp; ++i) {
                Vec2f u = SobolSample2D(i, 0u, 321u);
                PunctualSampleResult ps = SamplePunctualLightDist(disk, p, 0.0f, n, u, nullptr, 0u);
                TEST_ASSERT(ps.valid && !ps.isDelta && ps.pdf > 0.0f, "Invalid kDisk sample");
                float pdfEval = AnalyticLightSolidAnglePdf(disk, p, ps.wi);
                TEST_ASSERT(fabsf(ps.pdf - pdfEval) / fmaxf(1e-6f, ps.pdf) < 1e-4f,
                            "kDisk Sample vs AnalyticLightSolidAnglePdf mismatch");
                omegaEst += 1.0 / static_cast<double>(ps.pdf);
            }
            omegaEst /= static_cast<double>(kNSamp);

            constexpr uint32_t kNSphere = 16384u;
            double mcIntegral = 0.0;
            double mcOmega = 0.0;
            for (uint32_t i = 0u; i < kNSphere; ++i) {
                Vec3f dir = SampleUniformSphere(SobolSample2D(i, 2u, 654u));
                float pdf = AnalyticLightSolidAnglePdf(disk, p, dir);
                if (pdf > 0.0f) {
                    mcIntegral += static_cast<double>(pdf);
                    mcOmega += 1.0;
                }
            }
            mcIntegral *= (4.0 * static_cast<double>(kPi)) / static_cast<double>(kNSphere);
            mcOmega *= (4.0 * static_cast<double>(kPi)) / static_cast<double>(kNSphere);
            TEST_ASSERT(fabs(mcIntegral - 1.0) < 0.03,
                        "kDisk PDF integral over sphere deviated > 3% from 1.0");
            TEST_ASSERT(fabs(omegaEst - mcOmega) / mcOmega < 0.04,
                        "kDisk sampled solid angle disagreed with MC solid angle");
        }
    }

    // 6. Sheared kQuad exact parallelogram geometry, Sample/Pdf agreement, & MC integral == 1.0
    {
        GpuPunctualLight sQuad{};
        sQuad.type = static_cast<uint32_t>(PunctualLightType::kQuad);
        sQuad.position = Point3f(0.0f, 0.0f, 0.0f);
        sQuad.edgeU = Vec3f(1.2f, 0.0f, 0.0f);
        sQuad.edgeV = Vec3f(0.9f, 0.0f, 1.0f); // strongly sheared
        sQuad.direction = Vec3f(0.0f, 1.0f, 0.0f);
        sQuad.colorIntensity = Vec3f(7.0f);

        // Hit point inside parallelogram (u=0.5, v=0.5 => (1.05, 0, 0.5))
        AnalyticLightHit hit{};
        Ray inRay(Point3f(1.05f, 2.0f, 0.5f), Vec3f(0.0f, -1.0f, 0.0f), kInfinity);
        TEST_ASSERT(IntersectAnalyticLight(inRay, sQuad, &hit) && fabsf(hit.t - 2.0f) < 1e-4f,
                    "Sheared kQuad failed to hit interior point");

        // Point inside bounding orthogonal rectangle (x=0.1, z=0.9 => u=-0.59, v=0.9) MUST miss
        Ray cornerRay(Point3f(0.1f, 2.0f, 0.9f), Vec3f(0.0f, -1.0f, 0.0f), kInfinity);
        TEST_ASSERT(!IntersectAnalyticLight(cornerRay, sQuad, &hit),
                    "Sheared kQuad falsely hit non-parallelogram rectangle corner");

        Point3f shadeP(0.8f, 1.4f, 0.4f);
        Normal3f shadeN(0.0f, -1.0f, 0.0f);
        for (uint32_t i = 0u; i < 512u; ++i) {
            PunctualSampleResult ps = SamplePunctualLightDist(
                sQuad, shadeP, 0.0f, shadeN, SobolSample2D(i, 0u, 987u), nullptr, 0u);
            TEST_ASSERT(ps.valid && !ps.isDelta && ps.pdf > 0.0f, "Invalid sheared kQuad sample");
            AnalyticLightHit sHit{};
            TEST_ASSERT(IntersectAnalyticLight(Ray(shadeP, ps.wi, kInfinity), sQuad, &sHit),
                        "Sampled sheared kQuad direction missed parallelogram");
            float pdfEval = AnalyticLightSolidAnglePdf(sQuad, shadeP, ps.wi);
            TEST_ASSERT(fabsf(ps.pdf - pdfEval) / fmaxf(1e-6f, ps.pdf) < 1e-4f,
                        "Sheared kQuad Sample vs AnalyticLightSolidAnglePdf mismatch");
        }

        constexpr uint32_t kNSphere = 16384u;
        double mcIntegral = 0.0;
        for (uint32_t i = 0u; i < kNSphere; ++i) {
            Vec3f dir = SampleUniformSphere(SobolSample2D(i, 3u, 111u));
            mcIntegral += static_cast<double>(AnalyticLightSolidAnglePdf(sQuad, shadeP, dir));
        }
        mcIntegral *= (4.0 * static_cast<double>(kPi)) / static_cast<double>(kNSphere);
        TEST_ASSERT(fabs(mcIntegral - 1.0) < 0.03,
                    "Sheared kQuad PDF integral over sphere deviated > 3% from 1.0");
    }

    // 7. Textured area light 2D alias table + InvertUniformTriangle + flux integration
    {
        HostTexture tex;
        tex.width = 16u;
        tex.height = 16u;
        tex.isHDR = true;
        tex.rgbaLinear.resize(16u * 16u * 4u);
        for (uint32_t y = 0u; y < 16u; ++y) {
            for (uint32_t x = 0u; x < 16u; ++x) {
                float v = (x < 8u) ? 10.0f : 0.2f; // Left UV half 50x brighter
                size_t idx = (static_cast<size_t>(y) * 16u + x) * 4u;
                tex.rgbaLinear[idx + 0u] = v;
                tex.rgbaLinear[idx + 1u] = v;
                tex.rgbaLinear[idx + 2u] = v;
                tex.rgbaLinear[idx + 3u] = 1.0f;
            }
        }

        // Right-triangle quad half covering u in [0,1], v in [0,1] via (0,0),(1,0),(0,1)
        GpuAreaLight tri{};
        tri.v0 = Point3f(0.0f, 3.0f, 0.0f);
        tri.v1 = Point3f(1.0f, 3.0f, 0.0f);
        tri.v2 = Point3f(0.0f, 3.0f, 1.0f);
        tri.normal = Normal3f(0.0f, -1.0f, 0.0f);
        tri.area = 0.5f;
        tri.radiance = Vec3f(2.0f);
        tri.uv0 = Vec2f(0.0f, 0.0f);
        tri.uv1 = Vec2f(1.0f, 0.0f);
        tri.uv2 = Vec2f(0.0f, 1.0f);
        tri.emissiveTexId = 0;

        std::vector<HostTexture> textures{tex};
        LightBVHResource lbvh;
        lbvh.BuildAndUpload({tri}, {}, &textures);
        TEST_ASSERT(lbvh.HostLights().size() == 1u && lbvh.HostLights()[0].distId == 0 &&
                        lbvh.HostAliasDescs().size() == 1u,
                    "Textured area light did not receive valid 2D alias distId");
        // Analytic flux: triangle spans b0*0 + b1*1 + b2*0 = b1 in [0,1].
        // Fraction with b1 < 0.5 (x < 8, tex=10) is 3/4, b1 >= 0.5 (tex=0.2) is 1/4:
        // mean tex = 0.75 * 10 + 0.25 * 0.2 = 7.55, power = pi * 0.5 * 2.0 * 7.55 = 23.719
        float expPower = kPi * 0.5f * 2.0f * 7.55f;
        TEST_ASSERT(fabsf(lbvh.HostLights()[0].power - expPower) / expPower < 0.04f,
                    "Textured area light integrated power mismatch");

        uint32_t brightCount = 0u;
        constexpr uint32_t kN = 2048u;
        for (uint32_t i = 0u; i < kN; ++i) {
            Vec2f u2 = SobolSample2D(i, 0u, 555u);
            float pdf = 0.0f;
            Vec2f uTri = SampleAliasTable2D(lbvh.HostAliasEntries().data(),
                                            lbvh.HostAliasDescs()[0], u2, &pdf);
            Vec2f bary = SampleUniformTriangle(uTri);
            Vec2f uInv = InvertUniformTriangle(bary.x, bary.y);
            float pdfEval =
                AliasTable2DPdf(lbvh.HostAliasEntries().data(), lbvh.HostAliasDescs()[0], uInv);
            TEST_ASSERT(fabsf(pdf - pdfEval) / fmaxf(1e-6f, pdf) < 1e-4f,
                        "2D alias Sample vs InvertUniformTriangle+AliasTable2DPdf mismatch");
            float uCoord = bary.y; // b0*0 + b1*1 + b2*0
            if (uCoord < 0.5f) ++brightCount;
        }
        float brightFrac = static_cast<float>(brightCount) / static_cast<float>(kN);
        TEST_ASSERT(brightFrac > 0.95f,
                    "Textured 2D alias table did not concentrate samples on bright region");

        // LightBVHResource::Refit must preserve distId only when emissiveTexId is unchanged.
        GpuAreaLight triSameTex = tri;
        triSameTex.v0 = Point3f(0.0f, 2.5f, 0.0f);
        triSameTex.v1 = Point3f(1.0f, 2.5f, 0.0f);
        triSameTex.v2 = Point3f(0.0f, 2.5f, 1.0f);
        triSameTex.distId = -1;
        triSameTex.power = 0.0f;
        lbvh.Refit({triSameTex}, {});
        TEST_ASSERT(lbvh.HostLights().size() == 1u && lbvh.HostLights()[0].distId == 0,
                    "LightBVHResource::Refit did not restore distId for unchanged emissiveTexId");

        GpuAreaLight triChangedTex = triSameTex;
        triChangedTex.emissiveTexId = 1;
        triChangedTex.distId = 0;
        lbvh.Refit({triChangedTex}, {});
        TEST_ASSERT(lbvh.HostLights().size() == 1u && lbvh.HostLights()[0].distId == -1,
                    "LightBVHResource::Refit failed to clear distId when emissiveTexId changed");
    }

    // 4. Multi-directional-light CDF & SampleDirectionalIndex (2 and 3 unequal-power lights)
    {
        auto makeDirLight = [](const Vec3f& dir, const Vec3f& rad) {
            GpuPunctualLight dl{};
            dl.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
            dl.direction = Normalize(dir);
            dl.colorIntensity = rad;
            return dl;
        };

        // 2 directional lights: powers 1 and 3 -> pmf = {0.25, 0.75}
        LightBVHResource lbvh2;
        lbvh2.BuildAndUpload({}, {makeDirLight(Vec3f(-0.3f, -1.0f, 0.0f), Vec3f(1.0f)),
                                  makeDirLight(Vec3f(0.3f, -1.0f, 0.0f), Vec3f(3.0f))});
        const auto& cdf2 = lbvh2.HostDirectionalCdf();
        const auto& pmf2 = lbvh2.HostDirectionalPmf();
        TEST_ASSERT(lbvh2.HostDirectionalIndices().size() == 2u && cdf2.size() == 3u &&
                        pmf2.size() == 2u && fabsf(pmf2[0] - 0.25f) < 1e-4f &&
                        fabsf(pmf2[1] - 0.75f) < 1e-4f && cdf2[0] == 0.0f &&
                        fabsf(cdf2[1] - 0.25f) < 1e-4f && fabsf(cdf2[2] - 1.0f) < 1e-5f,
                    "2-directional-light CDF/PMF table mismatch");
        TEST_ASSERT(SampleDirectionalIndex(cdf2.data(), 2u, 0.0f) == 0u &&
                        SampleDirectionalIndex(cdf2.data(), 2u, 0.249f) == 0u &&
                        SampleDirectionalIndex(cdf2.data(), 2u, 0.25f) == 1u &&
                        SampleDirectionalIndex(cdf2.data(), 2u, 0.999f) == 1u,
                    "SampleDirectionalIndex boundary check failed for 2 directional lights");

        constexpr uint32_t kDraws = 4096u;
        uint32_t counts2[2]{0u, 0u};
        for (uint32_t i = 0u; i < kDraws; ++i) {
            float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(kDraws);
            uint32_t idx = SampleDirectionalIndex(cdf2.data(), 2u, u);
            TEST_ASSERT(idx < 2u, "SampleDirectionalIndex out of range for N=2");
            ++counts2[idx];
        }
        float freq2_0 = static_cast<float>(counts2[0]) / static_cast<float>(kDraws);
        float freq2_1 = static_cast<float>(counts2[1]) / static_cast<float>(kDraws);
        TEST_ASSERT(fabsf(freq2_0 - pmf2[0]) < 1e-3f && fabsf(freq2_1 - pmf2[1]) < 1e-3f,
                    "2-directional-light SampleDirectionalIndex frequency mismatch");

        // 3 directional lights: powers 1, 2, 7 -> pmf = {0.1, 0.2, 0.7}
        LightBVHResource lbvh3;
        lbvh3.BuildAndUpload({}, {makeDirLight(Vec3f(-0.4f, -1.0f, 0.0f), Vec3f(1.0f)),
                                  makeDirLight(Vec3f(0.0f, -1.0f, 0.2f), Vec3f(2.0f)),
                                  makeDirLight(Vec3f(0.4f, -1.0f, -0.2f), Vec3f(7.0f))});
        const auto& cdf3 = lbvh3.HostDirectionalCdf();
        const auto& pmf3 = lbvh3.HostDirectionalPmf();
        TEST_ASSERT(lbvh3.HostDirectionalIndices().size() == 3u && cdf3.size() == 4u &&
                        pmf3.size() == 3u && fabsf(pmf3[0] - 0.1f) < 1e-4f &&
                        fabsf(pmf3[1] - 0.2f) < 1e-4f && fabsf(pmf3[2] - 0.7f) < 1e-4f,
                    "3-directional-light CDF/PMF table mismatch");

        uint32_t counts3[3]{0u, 0u, 0u};
        uint32_t sobolCounts3[3]{0u, 0u, 0u};
        for (uint32_t i = 0u; i < kDraws; ++i) {
            float uStrat = (static_cast<float>(i) + 0.5f) / static_cast<float>(kDraws);
            uint32_t idxStrat = SampleDirectionalIndex(cdf3.data(), 3u, uStrat);
            TEST_ASSERT(idxStrat < 3u, "SampleDirectionalIndex out of range for N=3");
            ++counts3[idxStrat];

            float uSobol = SobolSample1D(i, 0u, 13579u);
            uint32_t idxSobol = SampleDirectionalIndex(cdf3.data(), 3u, uSobol);
            TEST_ASSERT(idxSobol < 3u, "SampleDirectionalIndex Sobol out of range for N=3");
            ++sobolCounts3[idxSobol];
        }
        for (int k = 0; k < 3; ++k) {
            float fStrat = static_cast<float>(counts3[k]) / static_cast<float>(kDraws);
            float fSobol = static_cast<float>(sobolCounts3[k]) / static_cast<float>(kDraws);
            TEST_ASSERT(fabsf(fStrat - pmf3[k]) < 1e-3f && fabsf(fSobol - pmf3[k]) < 0.02f,
                        "3-directional-light SampleDirectionalIndex frequency mismatch");
        }
    }

    std::printf("[PASS] TestP23LightBvhAndAnalyticHost\n");
    return true;
}

bool TestP23IesGoboAndLoadersHost() {
    const std::string buildDir = std::string(PBRT_SOURCE_DIR) + "/build";
    auto writeTextFile = [](const std::string& path, const std::string& content) {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        return ofs.good();
    };
    auto writePpmFile = [](const std::string& path, uint32_t w, uint32_t h,
                           const std::vector<uint8_t>& rgb) {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        ofs << "P6\n" << w << " " << h << "\n255\n";
        ofs.write(reinterpret_cast<const char*>(rgb.data()),
                  static_cast<std::streamsize>(rgb.size()));
        return ofs.good();
    };

    // 1. TILT=INCLUDE (multi-line wrapping) + external TILT=<file>
    {
        const std::string iesInc =
            "IESNA:LM-63-2002\n[TEST] Multi-line TILT=INCLUDE\nTILT=INCLUDE\n"
            "1\n4\n0.0 30.0\n60.0 90.0\n1.0 0.6\n0.4 0.2\n"
            "1 1000 1.0 3 1 1 2 0 0 0\n1.0 1.0 50.0\n"
            "0.0 45.0 90.0\n0.0\n1000.0 500.0 0.0\n";
        HostTexture tex0, tex45;
        IESProfileInfo info0{}, info45{};
        TEST_ASSERT(LoadIESProfileFromMemory(iesInc, &tex0, nullptr, &info0, 0.0f) &&
                        fabsf(info0.tiltMultiplier - 1.0f) < 1e-4f &&
                        fabsf(info0.peakCandela - 1000.0f) < 1e-2f,
                    "TILT=INCLUDE @ 0 deg failed");
        TEST_ASSERT(LoadIESProfileFromMemory(iesInc, &tex45, nullptr, &info45, 45.0f) &&
                        fabsf(info45.tiltMultiplier - 0.5f) < 1e-4f &&
                        fabsf(info45.peakCandela - 500.0f) < 1e-2f,
                    "TILT=INCLUDE @ 45 deg linear interpolation failed");

        const std::string tiltPath = buildDir + "/test_p23_tilt.dat";
        const std::string extIesPath = buildDir + "/test_p23_ext_tilt.ies";
        TempFileGuard gTilt(tiltPath);
        TempFileGuard gExtIes(extIesPath);
        TEST_ASSERT(writeTextFile(tiltPath, "1\n3\n0.0 30.0 60.0\n1.0 0.5 0.1\n"),
                    "Failed to write external tilt file");
        const std::string iesExt = "IESNA:LM-63-1995\nTILT=test_p23_tilt.dat\n"
                                   "1 1000 1.0 3 1 1 2 0 0 0\n1.0 1.0 50.0\n"
                                   "0.0 45.0 90.0\n0.0\n1000.0 500.0 0.0\n";
        TEST_ASSERT(writeTextFile(extIesPath, iesExt), "Failed to write external IES file");
        HostTexture texExt;
        IESProfileInfo infoExt{};
        TEST_ASSERT(LoadIESProfileFromFile(extIesPath, &texExt, nullptr, &infoExt, 15.0f) &&
                        fabsf(infoExt.tiltMultiplier - 0.75f) < 1e-4f &&
                        fabsf(infoExt.peakCandela - 750.0f) < 1e-2f,
                    "External TILT=<file> resolution or interpolation failed");
    }

    // 2. 1-channel rLinear texture, wrap/wrapV, Type C/B/A photometry, fluxScale & cosThetaE
    {
        const std::string iesIso = "IESNA:LM-63-1995\nTILT=NONE\n"
                                   "1 1000 1.0 3 1 1 2 0 0 0\n1.0 1.0 50.0\n"
                                   "0.0 90.0 180.0\n0.0\n100.0 100.0 100.0\n";
        HostTexture texIso;
        IESProfileInfo infoIso{};
        TEST_ASSERT(LoadIESProfileFromMemory(iesIso, &texIso, nullptr, &infoIso) &&
                        texIso.HasRLinear() && !texIso.HasRgbaLinear() && texIso.Valid() &&
                        texIso.width == 128u && texIso.height == 64u &&
                        texIso.wrap == TextureWrap::kRepeat &&
                        texIso.wrapV == TextureWrap::kClamp && texIso.isHDR && !texIso.isSRGB,
                    "IES 1-channel rLinear or wrap/wrapV flags invalid");
        TEST_ASSERT(fabsf(infoIso.fluxScale - 1.0f) < 1e-2f && infoIso.cosThetaE <= -0.99f &&
                        infoIso.photometricType == 1,
                    "Isotropic IES fluxScale or cosThetaE invalid");
        Vec4f ft = texIso.FetchLinearTexel(10u, 10u);
        TEST_ASSERT(fabsf(ft.x - 1.0f) < 1e-5f && fabsf(ft.y - 1.0f) < 1e-5f &&
                        fabsf(ft.w - 1.0f) < 1e-5f,
                    "FetchLinearTexel on rLinear failed");
        HostTexture convTex = texIso;
        convTex.EnsureRgbaLinear();
        TEST_ASSERT(convTex.HasRgbaLinear() && !convTex.HasRLinear() &&
                        fabsf(convTex.FetchLinearTexel(10u, 10u).x - 1.0f) < 1e-5f,
                    "EnsureRgbaLinear on rLinear failed");

        // Type C asymmetric downlight (phi=0 bright 800, phi=180 dim 100 at theta=45)
        const std::string iesTypeC = "IESNA:LM-63-1995\nTILT=NONE\n"
                                     "1 1000 1.0 3 3 1 2 0 0 0\n1.0 1.0 50.0\n"
                                     "0.0 45.0 90.0\n0.0 90.0 180.0\n"
                                     "1000.0 800.0 0.0\n"
                                     "1000.0 400.0 0.0\n"
                                     "1000.0 100.0 0.0\n";
        HostTexture texC;
        IESProfileInfo infoC{};
        TEST_ASSERT(LoadIESProfileFromMemory(iesTypeC, &texC, nullptr, &infoC) &&
                        infoC.photometricType == 1 && infoC.fluxScale < 0.45f &&
                        infoC.cosThetaE > -0.10f && infoC.cosThetaE <= 0.0f,
                    "Type C asymmetric IES fluxScale/cosThetaE mismatch");
        float phi0Val = texC.FetchLinearTexel(0u, 16u).x;
        float phi180Val = texC.FetchLinearTexel(64u, 16u).x;
        float backVal = texC.FetchLinearTexel(0u, 48u).x;
        TEST_ASSERT(phi0Val > 7.0f * phi180Val && backVal == 0.0f,
                    "Type C asymmetric phi lobes or upper-hemisphere zero failed");

        // Type B vs Type A with identical numeric table (distinguishable off-axis response)
        const std::string iesTypeB = "IESNA:LM-63-1995\nTILT=NONE\n"
                                     "1 1000 1.0 3 2 2 2 0 0 0\n1.0 1.0 50.0\n"
                                     "-60.0 0.0 60.0\n0.0 60.0\n"
                                     "100.0 1000.0 1000.0\n"
                                     "10.0 100.0 100.0\n";
        const std::string iesTypeA = "IESNA:LM-63-1995\nTILT=NONE\n"
                                     "1 1000 1.0 3 2 3 2 0 0 0\n1.0 1.0 50.0\n"
                                     "-60.0 0.0 60.0\n0.0 60.0\n"
                                     "100.0 1000.0 1000.0\n"
                                     "10.0 100.0 100.0\n";
        HostTexture texB, texA;
        IESProfileInfo infoB{}, infoA{};
        TEST_ASSERT(LoadIESProfileFromMemory(iesTypeB, &texB, nullptr, &infoB) &&
                        LoadIESProfileFromMemory(iesTypeA, &texA, nullptr, &infoA) &&
                        infoB.photometricType == 2 && infoA.photometricType == 3,
                    "Type B / Type A IES load failed");
        // Check texel (x=16 -> phi~46.4 deg, y=22 -> theta~63.3 deg): Type B ~0.192 vs Type A
        // ~0.430
        float bVal = texB.FetchLinearTexel(16u, 22u).x;
        float aVal = texA.FetchLinearTexel(16u, 22u).x;
        float bNegY = texB.FetchLinearTexel(96u, 20u).x;
        float bBack = texB.FetchLinearTexel(16u, 48u).x;
        float aBack = texA.FetchLinearTexel(16u, 48u).x;
        TEST_ASSERT(fabsf(bVal - 0.192f) < 0.025f && fabsf(aVal - 0.430f) < 0.025f &&
                        fabsf(aVal - bVal) > 0.20f && bNegY < 0.30f && bBack == 0.0f &&
                        aBack == 0.0f,
                    "Type B vs Type A angular mapping failed distinction or z<=0 culling");

        // 3. IES 2D alias importance sampling + Light BVH flux & cosThetaE
        GpuPunctualLight iesPt{};
        iesPt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        iesPt.position = Point3f(0.0f, 3.0f, 0.0f);
        iesPt.direction = Vec3f(0.0f, -1.0f, 0.0f);
        iesPt.edgeU = Vec3f(1.0f, 0.0f, 0.0f);
        iesPt.colorIntensity = Vec3f(10.0f);
        iesPt.flags = kPunctualFlagScalarProfile;
        iesPt.SetProfileTexId(0);

        std::vector<HostTexture> iesTexVec{texC};
        LightBVHResource lbvh;
        lbvh.BuildAndUpload({}, {iesPt}, &iesTexVec);
        TEST_ASSERT(lbvh.HostPunctualLights().size() == 1u &&
                        lbvh.HostPunctualLights()[0].profileDistId == 0 &&
                        lbvh.HostAliasDescs().size() == 1u,
                    "IES punctual light did not build 2D alias table");
        const GpuPunctualLight& builtPl = lbvh.HostPunctualLights()[0];
        float expPower = 4.0f * kPi * 10.0f * infoC.fluxScale;
        TEST_ASSERT(fabsf(builtPl.power - expPower) / expPower < 1e-3f,
                    "IES punctual light power did not integrate fluxScale");
        const LightBVHNode& leafNode = lbvh.HostNodes()[builtPl.leafNodeIdx];
        TEST_ASSERT(leafNode.cosThetaE > -0.15f &&
                        LightClusterImportance(leafNode, Point3f(0.0f, 4.0f, 0.0f),
                                               Vec3f(0.0f, -1.0f, 0.0f), true) == 0.0f,
                    "IES LightBVH leaf cosThetaE did not prune upper hemisphere");

        uint32_t downCount = 0u;
        uint32_t pdfMismatchCount = 0u;
        constexpr uint32_t kNSamp = 1024u;
        for (uint32_t i = 0u; i < kNSamp; ++i) {
            float pdf = 0.0f;
            Vec3f dir =
                SampleIESDirection(builtPl, lbvh.HostAliasEntries().data(),
                                   lbvh.HostAliasDescs().data(), SobolSample2D(i, 0u, 4242u), &pdf);
            float pdfEval = IESDirectionPdf(builtPl, lbvh.HostAliasEntries().data(),
                                            lbvh.HostAliasDescs().data(), dir);
            if (fabsf(Length(dir) - 1.0f) > 1e-4f || pdf <= 0.0f ||
                fabsf(pdf - pdfEval) / fmaxf(1e-6f, pdf) > 1e-3f) {
                ++pdfMismatchCount;
            }
            if (dir.y < 0.0f) ++downCount;
        }
        TEST_ASSERT(
            pdfMismatchCount <= 2u && downCount == kNSamp,
            "SampleIESDirection vs IESDirectionPdf mismatch or leaked into dark hemisphere");

        constexpr uint32_t kNSphere = 16384u;
        double mcInt = 0.0;
        for (uint32_t i = 0u; i < kNSphere; ++i) {
            Vec3f dir = SampleUniformSphere(SobolSample2D(i, 2u, 9191u));
            mcInt += static_cast<double>(IESDirectionPdf(builtPl, lbvh.HostAliasEntries().data(),
                                                         lbvh.HostAliasDescs().data(), dir));
        }
        mcInt *= (4.0 * static_cast<double>(kPi)) / static_cast<double>(kNSphere);
        TEST_ASSERT(fabs(mcInt - 1.0) < 0.03,
                    "IESDirectionPdf MC sphere integral deviated > 3% from 1.0");
    }

    // 4. EvalPhotometricUV gobo aspect & roll
    {
        GpuPunctualLight gobo{};
        gobo.type = static_cast<uint32_t>(PunctualLightType::kSpot);
        gobo.flags = kPunctualFlagGobo;
        gobo.direction = Vec3f(0.0f, 0.0f, 1.0f);
        gobo.edgeU = Vec3f(1.0f, 0.0f, 0.0f);
        gobo.cosOuter = cosf(Radians(45.0f)); // tanO = 1.0
        gobo.goboAspect = 2.0f;
        gobo.goboRollRad = 0.0f;
        Vec2f uv(0.0f);
        TEST_ASSERT(EvalPhotometricUV(gobo, Normalize(Vec3f(1.5f, 0.0f, 1.0f)), &uv) &&
                        fabsf(uv.x - 0.875f) < 1e-4f && fabsf(uv.y - 0.5f) < 1e-4f,
                    "Gobo UV aspect=2.0 projection failed");
        TEST_ASSERT(!EvalPhotometricUV(gobo, Normalize(Vec3f(0.0f, 1.2f, 1.0f)), &uv),
                    "Gobo UV failed vertical clip outside cone");
        gobo.goboRollRad = Radians(45.0f);
        TEST_ASSERT(EvalPhotometricUV(gobo, Normalize(Vec3f(0.5f, 0.5f, 1.0f)), &uv) &&
                        fabsf(uv.y - 0.5f) < 1e-4f && uv.x > 0.65f,
                    "Gobo UV 45-deg roll failed");
    }

    // 5. PBRT, USD, glTF, and AppendSceneFromFile loader wiring
    {
        const std::string iesFile = buildDir + "/test_p23_loader.ies";
        const std::string goboFile = buildDir + "/test_p23_gobo.ppm";
        const std::string pbrtA = buildDir + "/test_p23_scene_a.pbrt";
        const std::string pbrtB = buildDir + "/test_p23_scene_b.pbrt";
        const std::string gltfFile = buildDir + "/test_p23_lights.gltf";
        const std::string binFile = buildDir + "/test_p23_lights.bin";
        TempFileGuard g1(iesFile), g2(goboFile), g3(pbrtA), g4(pbrtB), g5(gltfFile), g6(binFile);

        const std::string iesData = "IESNA:LM-63-1995\nTILT=NONE\n"
                                    "1 1000 1.0 3 1 1 2 0 0 0\n1.0 1.0 50.0\n"
                                    "0.0 45.0 90.0\n0.0\n1000.0 500.0 0.0\n";
        TEST_ASSERT(writeTextFile(iesFile, iesData), "Failed writing test IES");
        std::vector<uint8_t> ppmBytes(4u * 2u * 3u, 200u);
        TEST_ASSERT(writePpmFile(goboFile, 4u, 2u, ppmBytes), "Failed writing test PPM");

        const std::string pbrtASrc =
            "WorldBegin\n"
            "LightSource \"spot\" \"point from\" [0 3 0] \"point to\" [0 0 0] "
            "\"float coneangle\" 30 \"float conedeltaangle\" 10 \"rgb I\" [8 6 4]\n"
            "LightSource \"goniometric\" \"string filename\" \"test_p23_loader.ies\" "
            "\"blackbody I\" [3500 12]\n"
            "AttributeBegin\n"
            "Translate 1 2 0\n"
            "LightSource \"projection\" \"string mapname\" \"test_p23_gobo.ppm\" "
            "\"float fov\" 60 \"float roll\" 30 \"rgb I\" [5 5 5]\n"
            "AttributeEnd\n"
            "Material \"matte\" \"rgb Kd\" [0.7 0.7 0.7]\n"
            "Shape \"trianglemesh\" \"point P\" [-1 0 -1 1 0 -1 1 0 1] \"integer indices\" [0 1 "
            "2]\n"
            "WorldEnd\n";
        TEST_ASSERT(writeTextFile(pbrtA, pbrtASrc), "Failed writing PBRT A");

        const std::string pbrtBSrc =
            "WorldBegin\n"
            "LightSource \"goniometric\" \"string filename\" \"test_p23_loader.ies\" "
            "\"blackbody I\" [5000 5]\n"
            "Material \"matte\" \"rgb Kd\" [0.5 0.5 0.5]\n"
            "Shape \"trianglemesh\" \"point P\" [2 0 -1 4 0 -1 4 0 1] \"integer indices\" [0 1 2]\n"
            "WorldEnd\n";
        TEST_ASSERT(writeTextFile(pbrtB, pbrtBSrc), "Failed writing PBRT B");

        SceneData scPbrt;
        TEST_ASSERT(LoadPbrtScene(pbrtA, &scPbrt) && scPbrt.punctualLights.size() == 3u,
                    "LoadPbrtScene failed to load spot/goniometric/projection lights");
        const GpuPunctualLight& pSpot = scPbrt.punctualLights[0];
        const GpuPunctualLight& pGonio = scPbrt.punctualLights[1];
        const GpuPunctualLight& pProj = scPbrt.punctualLights[2];
        TEST_ASSERT(static_cast<PunctualLightType>(pSpot.type) == PunctualLightType::kSpot &&
                        fabsf(pSpot.cosOuter - cosf(Radians(30.0f))) < 1e-4f &&
                        fabsf(pSpot.cosInner - cosf(Radians(20.0f))) < 1e-4f,
                    "PBRT spot light angles mismatch");
        TEST_ASSERT(static_cast<PunctualLightType>(pGonio.type) == PunctualLightType::kPoint &&
                        pGonio.ProfileTexId() >= 0 &&
                        (pGonio.flags & kPunctualFlagScalarProfile) != 0u && pGonio.spdId >= 0,
                    "PBRT goniometric IES light mismatch");
        TEST_ASSERT(static_cast<PunctualLightType>(pProj.type) == PunctualLightType::kSpot &&
                        (pProj.flags & kPunctualFlagGobo) != 0u && pProj.ProfileTexId() >= 0 &&
                        fabsf(pProj.position.x - 1.0f) < 1e-4f &&
                        fabsf(pProj.goboAspect - 2.0f) < 1e-4f &&
                        fabsf(pProj.goboRollRad - Radians(30.0f)) < 1e-4f &&
                        fabsf(pProj.cosOuter - cosf(Radians(30.0f))) < 1e-4f,
                    "PBRT projection gobo light mismatch");

        SceneData merged;
        TEST_ASSERT(LoadScenesFromFiles({pbrtA, pbrtB}, &merged) &&
                        merged.punctualLights.size() == 4u && merged.textures.size() == 3u &&
                        merged.punctualLights[3].ProfileTexId() == 2 &&
                        merged.punctualLights[3].spdId == 1,
                    "AppendSceneFromFile failed to remap punctual profileTexId or spdId");

        // USD loader checks
        const std::string usdSrc = "#usda 1.0\n"
                                   "def Xform \"World\" {\n"
                                   "  def Mesh \"Tri\" {\n"
                                   "    point3f[] points = [(-1,0,-1),(1,0,-1),(0,0,1)]\n"
                                   "    int[] faceVertexCounts = [3]\n"
                                   "    int[] faceVertexIndices = [0,1,2]\n"
                                   "  }\n"
                                   "  def Xform \"RectX\" {\n"
                                   "    float3 xformOp:translate = (2, 4, 1)\n"
                                   "    def RectLight \"RectL\" {\n"
                                   "      float inputs:width = 2.0\n"
                                   "      float inputs:height = 4.0\n"
                                   "      float inputs:intensity = 5.0\n"
                                   "      float inputs:exposure = 1.0\n"
                                   "      asset inputs:texture:file = @test_p23_gobo.ppm@\n"
                                   "    }\n"
                                   "  }\n"
                                   "  def DiskLight \"DiskL\" {\n"
                                   "    float inputs:radius = 0.5\n"
                                   "    float inputs:intensity = 3.0\n"
                                   "  }\n"
                                   "  def SphereLight \"SpotCone\" {\n"
                                   "    float inputs:intensity = 4.0\n"
                                   "    float inputs:shaping:cone:angle = 30.0\n"
                                   "    float inputs:shaping:cone:softness = 0.5\n"
                                   "  }\n"
                                   "  def SphereLight \"IesRaw\" {\n"
                                   "    float inputs:intensity = 10.0\n"
                                   "    float inputs:radius = 0.2\n"
                                   "    asset inputs:shaping:ies:file = @test_p23_loader.ies@\n"
                                   "    bool inputs:shaping:ies:normalize = false\n"
                                   "  }\n"
                                   "  def SphereLight \"IesNorm\" {\n"
                                   "    float inputs:intensity = 10.0\n"
                                   "    float inputs:radius = 0.2\n"
                                   "    asset inputs:shaping:ies:file = @test_p23_loader.ies@\n"
                                   "    bool inputs:shaping:ies:normalize = true\n"
                                   "  }\n"
                                   "  def SphereLight \"PtLight\" {\n"
                                   "    bool treatAsPoint = true\n"
                                   "    float inputs:intensity = 2.0\n"
                                   "  }\n"
                                   "}\n";
        SceneData scUsd;
        TEST_ASSERT(LoadUsdFromString(usdSrc, buildDir, &scUsd) &&
                        scUsd.punctualLights.size() == 6u,
                    "LoadUsdFromString failed to parse USD lights");
        const GpuPunctualLight& uRect = scUsd.punctualLights[0];
        const GpuPunctualLight& uDisk = scUsd.punctualLights[1];
        const GpuPunctualLight& uSpot = scUsd.punctualLights[2];
        const GpuPunctualLight& uIesRaw = scUsd.punctualLights[3];
        const GpuPunctualLight& uIesNorm = scUsd.punctualLights[4];
        const GpuPunctualLight& uPt = scUsd.punctualLights[5];
        TEST_ASSERT(static_cast<PunctualLightType>(uRect.type) == PunctualLightType::kQuad &&
                        fabsf(uRect.position.x - 1.0f) < 1e-4f &&
                        fabsf(uRect.position.y - 2.0f) < 1e-4f &&
                        fabsf(uRect.colorIntensity.x - 10.0f) < 1e-4f && uRect.ProfileTexId() >= 0,
                    "USD RectLight corner fix, exposure, or texture failed");
        TEST_ASSERT(static_cast<PunctualLightType>(uDisk.type) == PunctualLightType::kDisk &&
                        fabsf(uDisk.radius - 0.5f) < 1e-4f && uDisk.direction.z < -0.99f,
                    "USD DiskLight failed");
        TEST_ASSERT(static_cast<PunctualLightType>(uSpot.type) == PunctualLightType::kSpot &&
                        fabsf(uSpot.cosOuter - cosf(Radians(30.0f))) < 1e-4f &&
                        fabsf(uSpot.cosInner - cosf(Radians(15.0f))) < 1e-4f,
                    "USD shaping:cone angle/softness failed");
        TEST_ASSERT(uIesRaw.ProfileTexId() >= 0 &&
                        (uIesRaw.flags & kPunctualFlagScalarProfile) != 0u &&
                        fabsf(uIesRaw.colorIntensity.x - 10.0f) < 1e-4f &&
                        uIesNorm.colorIntensity.x > uIesRaw.colorIntensity.x * 2.0f,
                    "USD shaping:ies:file or ies:normalize failed");
        TEST_ASSERT(static_cast<PunctualLightType>(uPt.type) == PunctualLightType::kPoint,
                    "USD treatAsPoint failed");

        // glTF KHR_lights_punctual extras test
        std::vector<float> triVerts = {-1.0f, 0.0f, -1.0f, 1.0f, 0.0f, -1.0f, 0.0f, 0.0f, 1.0f};
        std::ofstream binOut(binFile, std::ios::binary | std::ios::trunc);
        binOut.write(reinterpret_cast<const char*>(triVerts.data()),
                     static_cast<std::streamsize>(triVerts.size() * sizeof(float)));
        binOut.close();
        const std::string gltfSrc =
            "{\n"
            "  \"asset\": { \"version\": \"2.0\" },\n"
            "  \"extensionsUsed\": [\"KHR_lights_punctual\"],\n"
            "  \"extensions\": {\n"
            "    \"KHR_lights_punctual\": {\n"
            "      \"lights\": [\n"
            "        { \"type\": \"point\", \"intensity\": 7.0, \"extras\": { \"ies\": "
            "\"test_p23_loader.ies\" } },\n"
            "        { \"type\": \"spot\", \"intensity\": 9.0, \"spot\": { \"outerConeAngle\": 0.5 "
            "}, "
            "\"extras\": { \"gobo\": \"test_p23_gobo.ppm\", \"goboAspect\": 1.75, \"goboRoll\": "
            "25.0 } }\n"
            "      ]\n"
            "    }\n"
            "  },\n"
            "  \"buffers\": [{ \"uri\": \"test_p23_lights.bin\", \"byteLength\": 36 }],\n"
            "  \"bufferViews\": [{ \"buffer\": 0, \"byteOffset\": 0, \"byteLength\": 36 }],\n"
            "  \"accessors\": [{ \"bufferView\": 0, \"componentType\": 5126, \"count\": 3, "
            "\"type\": \"VEC3\" }],\n"
            "  \"meshes\": [{ \"primitives\": [{ \"attributes\": { \"POSITION\": 0 } }] }],\n"
            "  \"nodes\": [\n"
            "    { \"mesh\": 0 },\n"
            "    { \"extensions\": { \"KHR_lights_punctual\": { \"light\": 0 } } },\n"
            "    { \"extensions\": { \"KHR_lights_punctual\": { \"light\": 1 } } }\n"
            "  ],\n"
            "  \"scene\": 0,\n"
            "  \"scenes\": [{ \"nodes\": [0, 1, 2] }]\n"
            "}\n";
        TEST_ASSERT(writeTextFile(gltfFile, gltfSrc), "Failed writing test glTF");
        SceneData scGltf;
        TEST_ASSERT(LoadGltfScene(gltfFile, &scGltf) && scGltf.punctualLights.size() == 2u,
                    "LoadGltfScene failed on KHR_lights_punctual extras");
        const GpuPunctualLight& gIes = scGltf.punctualLights[0];
        const GpuPunctualLight& gGobo = scGltf.punctualLights[1];
        TEST_ASSERT(gIes.ProfileTexId() >= 0 && (gIes.flags & kPunctualFlagScalarProfile) != 0u &&
                        Length(gIes.edgeU) > 0.99f,
                    "glTF IES extras or edgeU failed");
        TEST_ASSERT(gGobo.ProfileTexId() >= 0 && (gGobo.flags & kPunctualFlagGobo) != 0u &&
                        fabsf(gGobo.goboAspect - 1.75f) < 1e-4f &&
                        fabsf(gGobo.goboRollRad - Radians(25.0f)) < 1e-4f,
                    "glTF gobo extras failed");

        // 6. Subdirectory .ies external TILT= resolution + fallback, USD gobo/PortalLight/DiskLight
        // IES, and FinalizeLoadedScene with instanced-only emissive BLAS
        struct TempDirGuard {
            std::filesystem::path dir;
            explicit TempDirGuard(std::filesystem::path p) : dir(std::move(p)) {}
            ~TempDirGuard() {
                std::error_code ec;
                std::filesystem::remove_all(dir, ec);
            }
            TempDirGuard(const TempDirGuard&) = delete;
            TempDirGuard& operator=(const TempDirGuard&) = delete;
        };

        const std::filesystem::path subDir = std::filesystem::path(buildDir) / "test_p23_ies_sub";
        std::filesystem::create_directories(subDir);
        TempDirGuard subDirGuard(subDir);
        const std::string fallbackTiltPath = buildDir + "/test_p23_fallback_tilt.dat";
        TempFileGuard gFbTilt(fallbackTiltPath);

        const std::string subTiltPath = (subDir / "sub_tilt.dat").string();
        const std::string subIesPath = (subDir / "sub_ext.ies").string();
        const std::string subFbIesPath = (subDir / "sub_fallback.ies").string();
        TEST_ASSERT(writeTextFile(subTiltPath, "1\n3\n0.0 30.0 60.0\n1.0 0.5 0.1\n"),
                    "Failed writing subdir tilt file");
        TEST_ASSERT(writeTextFile(fallbackTiltPath, "1\n2\n0.0 90.0\n0.4 0.8\n"),
                    "Failed writing baseDir fallback tilt file");
        const std::string subIesSrc = "IESNA:LM-63-1995\nTILT=sub_tilt.dat\n"
                                      "1 1000 1.0 3 1 1 2 0 0 0\n1.0 1.0 50.0\n"
                                      "0.0 45.0 90.0\n0.0\n1000.0 500.0 0.0\n";
        const std::string subFbIesSrc = "IESNA:LM-63-1995\nTILT=test_p23_fallback_tilt.dat\n"
                                        "1 1000 1.0 3 1 1 2 0 0 0\n1.0 1.0 50.0\n"
                                        "0.0 45.0 90.0\n0.0\n1000.0 500.0 0.0\n";
        TEST_ASSERT(writeTextFile(subIesPath, subIesSrc) &&
                        writeTextFile(subFbIesPath, subFbIesSrc),
                    "Failed writing subdir IES files");

        HostTexture texSub, texFb;
        IESProfileInfo infoSub{}, infoFb{};
        TEST_ASSERT(
            LoadIESProfileFromFile(subIesPath, &texSub, nullptr, &infoSub, 15.0f, buildDir) &&
                fabsf(infoSub.tiltMultiplier - 0.75f) < 1e-4f,
            "Subdirectory .ies external TILT= resolution failed when baseDir != iesDir");
        TEST_ASSERT(
            LoadIESProfileFromFile(subFbIesPath, &texFb, nullptr, &infoFb, 45.0f, buildDir) &&
                fabsf(infoFb.tiltMultiplier - 0.60f) < 1e-4f,
            "Subdirectory .ies external TILT= baseDir fallback failed");

        const std::string usdExtSrc =
            "#usda 1.0\n"
            "def Xform \"World\" {\n"
            "  def Mesh \"Tri\" {\n"
            "    point3f[] points = [(-1,0,-1),(1,0,-1),(0,0,1)]\n"
            "    int[] faceVertexCounts = [3]\n"
            "    int[] faceVertexIndices = [0,1,2]\n"
            "  }\n"
            "  def SphereLight \"GoboSphere\" {\n"
            "    float inputs:intensity = 6.0\n"
            "    float inputs:shaping:cone:angle = 30.0\n"
            "    float inputs:shaping:gobo:roll = 20.0\n"
            "    asset inputs:shaping:gobo:file = @test_p23_gobo.ppm@\n"
            "  }\n"
            "  def DiskLight \"TexConeDisk\" {\n"
            "    float inputs:intensity = 5.0\n"
            "    float inputs:shaping:cone:angle = 25.0\n"
            "    float inputs:shaping:cone:softness = 0.2\n"
            "    asset inputs:texture:file = @test_p23_gobo.ppm@\n"
            "  }\n"
            "  def DiskLight \"IesDisk\" {\n"
            "    float inputs:radius = 0.5\n"
            "    float inputs:intensity = 10.0\n"
            "    asset inputs:shaping:ies:file = @test_p23_ies_sub/sub_ext.ies@\n"
            "    bool inputs:shaping:ies:normalize = false\n"
            "  }\n"
            "  def Xform \"WinX\" {\n"
            "    float3 xformOp:translate = (0, 2, -1)\n"
            "    def PortalLight \"WinPortal\" {\n"
            "      float inputs:width = 2.0\n"
            "      float inputs:height = 3.0\n"
            "    }\n"
            "  }\n"
            "}\n";
        SceneData scUsdExt;
        TEST_ASSERT(LoadUsdFromString(usdExtSrc, buildDir, &scUsdExt) &&
                        scUsdExt.punctualLights.size() == 3u && scUsdExt.portals.size() == 1u,
                    "LoadUsdFromString failed to parse USD gobo, DiskLight IES, or PortalLight");
        const GpuPunctualLight& uGoboSph = scUsdExt.punctualLights[0];
        const GpuPunctualLight& uGoboDsk = scUsdExt.punctualLights[1];
        const GpuPunctualLight& uIesDsk = scUsdExt.punctualLights[2];
        TEST_ASSERT(static_cast<PunctualLightType>(uGoboSph.type) == PunctualLightType::kSpot &&
                        (uGoboSph.flags & kPunctualFlagGobo) != 0u &&
                        uGoboSph.ProfileTexId() >= 0 &&
                        scUsdExt.textures[uGoboSph.ProfileTexId()].wrap == TextureWrap::kBlack &&
                        fabsf(uGoboSph.goboAspect - 2.0f) < 1e-4f &&
                        fabsf(uGoboSph.goboRollRad - Radians(20.0f)) < 1e-4f &&
                        fabsf(uGoboSph.cosOuter - cosf(Radians(30.0f))) < 1e-4f,
                    "USD shaping:gobo:file parsing failed");
        TEST_ASSERT(static_cast<PunctualLightType>(uGoboDsk.type) == PunctualLightType::kSpot &&
                        (uGoboDsk.flags & kPunctualFlagGobo) != 0u &&
                        uGoboDsk.ProfileTexId() >= 0 &&
                        scUsdExt.textures[uGoboDsk.ProfileTexId()].wrap == TextureWrap::kBlack &&
                        fabsf(uGoboDsk.cosOuter - cosf(Radians(25.0f))) < 1e-4f &&
                        fabsf(uGoboDsk.cosInner - cosf(Radians(20.0f))) < 1e-4f,
                    "USD DiskLight texture:file + cone:angle gobo parsing failed");
        TEST_ASSERT(static_cast<PunctualLightType>(uIesDsk.type) == PunctualLightType::kDisk &&
                        uIesDsk.ProfileTexId() >= 0 &&
                        (uIesDsk.flags & kPunctualFlagScalarProfile) != 0u,
                    "USD DiskLight shaping:ies:file parsing failed");
        TEST_ASSERT(fabsf(scUsdExt.portals[0].area - 6.0f) < 1e-4f &&
                        fabsf(scUsdExt.portals[0].p0.x - (-1.0f)) < 1e-4f &&
                        fabsf(scUsdExt.portals[0].p0.y - 0.5f) < 1e-4f &&
                        fabsf(scUsdExt.portals[0].p0.z - (-1.0f)) < 1e-4f &&
                        fabsf(fabsf(scUsdExt.portals[0].normal.z) - 1.0f) < 1e-4f,
                    "USD PortalLight width/height/transform parsing failed");

        LightBVHResource dskLbvh;
        dskLbvh.BuildAndUpload({}, {uIesDsk}, &scUsdExt.textures);
        TEST_ASSERT(dskLbvh.HostPunctualLights().size() == 1u &&
                        dskLbvh.HostPunctualLights()[0].profileDistId >= 0,
                    "kDisk IES light did not build 2D alias table");
        float unprofiledDiskPower =
            kPi * kPi * uIesDsk.radius * uIesDsk.radius * Luminance(uIesDsk.colorIntensity);
        TEST_ASSERT(
            dskLbvh.HostPunctualLights()[0].power < unprofiledDiskPower * 0.5f &&
                dskLbvh.HostNodes()[dskLbvh.HostPunctualLights()[0].leafNodeIdx].cosThetaE >= 0.0f,
            "kDisk IES LightBVH did not apply pm.fluxScale / pm.cosThetaE");

        // FinalizeLoadedScene with instanced-only emissive BLAS (direct + LoadSceneFromFile glTF)
        SceneData scInstOnly;
        scInstOnly.materials.push_back(MakeMatteMaterial(Vec3f(0.5f)));
        AddTriangle(scInstOnly, Point3f(-1.0f, 0.0f, -1.0f), Point3f(1.0f, 0.0f, -1.0f),
                    Point3f(0.0f, 0.0f, 1.0f), Normal3f(0.0f, 1.0f, 0.0f),
                    Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 1.0f, 0.0f), Vec2f(0.0f),
                    Vec2f(1.0f, 0.0f), Vec2f(0.0f, 1.0f), 0u);
        HostTriangleMesh emitBlas;
        TriGeom etg{};
        etg.v0 = Point3f(-0.2f, 1.0f, 0.0f);
        etg.v1 = Point3f(0.2f, 1.0f, 0.0f);
        etg.v2 = Point3f(0.0f, 1.4f, 0.0f);
        TriShading ets{};
        ets.matId = 0u;
        ets.lightId = 0;
        emitBlas.geom.push_back(etg);
        emitBlas.shading.push_back(ets);
        scInstOnly.blasMeshes.push_back(emitBlas);

        SceneData scUninstanced = scInstOnly;
        FinalizeLoadedScene(&scUninstanced);
        TEST_ASSERT(scUninstanced.enableSky,
                    "FinalizeLoadedScene should enable fallback sky when emissive BLAS is "
                    "uninstanced");

        scInstOnly.instances.push_back(HostInstanceDesc{0u, Mat4f::Identity()});
        FinalizeLoadedScene(&scInstOnly);
        TEST_ASSERT(!scInstOnly.enableSky,
                    "FinalizeLoadedScene wrongly enabled fallback sky on instanced-only emissive "
                    "scene");

        const std::string gltfInstFile = buildDir + "/test_p23_inst_emit.gltf";
        TempFileGuard gInstGltf(gltfInstFile);
        const std::string gltfInstSrc =
            "{\n"
            "  \"asset\": { \"version\": \"2.0\" },\n"
            "  \"materials\": [{ \"emissiveFactor\": [4.0, 4.0, 4.0] }],\n"
            "  \"buffers\": [{ \"uri\": \"test_p23_lights.bin\", \"byteLength\": 36 }],\n"
            "  \"bufferViews\": [{ \"buffer\": 0, \"byteOffset\": 0, \"byteLength\": 36 }],\n"
            "  \"accessors\": [{ \"bufferView\": 0, \"componentType\": 5126, \"count\": 3, "
            "\"type\": \"VEC3\" }],\n"
            "  \"meshes\": [{ \"primitives\": [{ \"attributes\": { \"POSITION\": 0 }, "
            "\"material\": 0 }] }],\n"
            "  \"nodes\": [\n"
            "    { \"mesh\": 0, \"translation\": [0, 0, 0] },\n"
            "    { \"mesh\": 0, \"translation\": [2, 0, 0] },\n"
            "    { \"mesh\": 0, \"translation\": [4, 0, 0] },\n"
            "    { \"mesh\": 0, \"translation\": [6, 0, 0] },\n"
            "    { \"mesh\": 0, \"translation\": [8, 0, 0] },\n"
            "    { \"mesh\": 0, \"translation\": [10, 0, 0] },\n"
            "    { \"mesh\": 0, \"translation\": [12, 0, 0] },\n"
            "    { \"mesh\": 0, \"translation\": [14, 0, 0] }\n"
            "  ],\n"
            "  \"scene\": 0,\n"
            "  \"scenes\": [{ \"nodes\": [0, 1, 2, 3, 4, 5, 6, 7] }]\n"
            "}\n";
        TEST_ASSERT(writeTextFile(gltfInstFile, gltfInstSrc), "Failed writing instanced glTF");
        SceneData scInstLoaded;
        TEST_ASSERT(LoadSceneFromFile(gltfInstFile, &scInstLoaded) &&
                        scInstLoaded.areaLights.empty() && !scInstLoaded.instances.empty() &&
                        !scInstLoaded.enableSky,
                    "LoadSceneFromFile wrongly enabled fallback sky on instanced emissive glTF");
    }

    std::printf("[PASS] TestP23IesGoboAndLoadersHost\n");
    return true;
}

bool TestP23EnvPortalsAndHillaireSkyHost() {
    auto evalHostInfiniteTex = [](const HostEnvMap& env, const GpuInfiniteLight& il,
                                  const Vec3f& dir) -> Vec3f {
        Vec2f uv = DirToEnvUV(il.worldToLight, dir);
        float u = uv.x - floorf(uv.x);
        float v = Clamp(uv.y, 0.0f, 0.999999f);
        uint32_t ix = std::min(env.width - 1u, static_cast<uint32_t>(u * env.width));
        uint32_t iy = std::min(env.height - 1u, static_cast<uint32_t>(v * env.height));
        const size_t base = (static_cast<size_t>(iy) * env.width + ix) * 4u;
        return Vec3f(env.rgbaFloat[base], env.rgbaFloat[base + 1u], env.rgbaFloat[base + 2u]) *
               il.tint;
    };

    // 1. Multiple infinite lights + 3D rotation + RGB tint + alias PDF consistency.
    HostEnvMap lobeA;
    lobeA.width = 64u;
    lobeA.height = 32u;
    lobeA.rgbaFloat.assign(static_cast<size_t>(lobeA.width) * lobeA.height * 4u, 0.05f);
    for (uint32_t y = 0u; y < 4u; ++y) {
        for (uint32_t x = 0u; x < lobeA.width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * lobeA.width + x) * 4u;
            lobeA.rgbaFloat[idx] = 8.0f;
            lobeA.rgbaFloat[idx + 1u] = 8.0f;
            lobeA.rgbaFloat[idx + 2u] = 8.0f;
        }
    }
    HostEnvMap lobeB = lobeA;

    EnvMapResource resA, resB;
    Mat4f rotA = Mat4f::Rotate(90.0f, Vec3f(1.0f, 0.0f, 0.0f));  // +Y zenith -> +Z
    Mat4f rotB = Mat4f::Rotate(-90.0f, Vec3f(0.0f, 0.0f, 1.0f)); // +Y zenith -> +X
    resA.BuildAndUpload(lobeA, 1.0f, 0.0f, Vec3f(1.6f, 0.3f, 0.2f), &rotA);
    resB.BuildAndUpload(lobeB, 1.0f, 0.0f, Vec3f(0.2f, 0.7f, 1.9f), &rotB);

    GpuInfiniteLight infList[2]{};
    infList[0] = resA.ToGpuInfiniteLight(0.0f, 10.0f, kInfLightTexEnv);
    infList[0].aliasTable = resA.HostAliasTable().data();
    infList[1] = resB.ToGpuInfiniteLight(0.0f, 10.0f, kInfLightTexEnv);
    infList[1].aliasTable = resB.HostAliasTable().data();
    float totP = infList[0].power + infList[1].power;
    infList[0].selectionPmf = infList[0].power / totP;
    infList[1].selectionPmf = infList[1].power / totP;

    Vec3f lobeAtZ = evalHostInfiniteTex(lobeA, infList[0], Vec3f(0.0f, 0.0f, 1.0f));
    Vec3f lobeAtY = evalHostInfiniteTex(lobeA, infList[0], Vec3f(0.0f, 1.0f, 0.0f));
    Vec3f lobeBAtX = evalHostInfiniteTex(lobeB, infList[1], Vec3f(1.0f, 0.0f, 0.0f));
    TEST_ASSERT(lobeAtZ.x > 8.0f && lobeAtZ.x > 3.0f * lobeAtZ.z &&
                    Luminance(lobeAtY) < 0.25f * Luminance(lobeAtZ) && lobeBAtX.z > 8.0f &&
                    lobeBAtX.z > 3.0f * lobeBAtX.x,
                "3D rotation or RGB tint failed on GpuInfiniteLight");

    constexpr int kMcSamples = 16384;
    double multiPdfInt = 0.0;
    for (int i = 0; i < kMcSamples; ++i) {
        Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 0u, 1111u);
        Vec3f dir = SampleUniformSphere(u);
        float p = InfiniteLightsPdfList(infList, 2u, dir);
        TEST_ASSERT(isfinite(p) && p >= 0.0f, "Invalid InfiniteLightsPdfList");
        multiPdfInt += static_cast<double>(p) * (4.0 * kPi);
    }
    multiPdfInt /= static_cast<double>(kMcSamples);
    TEST_ASSERT(multiPdfInt > 0.96 && multiPdfInt < 1.04,
                "Multiple InfiniteLightsPdfList sphere integral deviated from 1.0");

    for (int i = 0; i < 128; ++i) {
        float uPick = SobolSample1D(static_cast<uint32_t>(i), 2u, 2222u);
        Vec2f u2 = SobolSample2D(static_cast<uint32_t>(i), 4u, 2222u);
        Vec3f wi(0.0f);
        float pdf = 0.0f;
        TEST_ASSERT(SampleInfiniteLightsList(infList, 2u, uPick, u2, &wi, nullptr, &pdf),
                    "SampleInfiniteLightsList failed");
        float pdfCheck = InfiniteLightsPdfList(infList, 2u, wi);
        TEST_ASSERT(fabsf(pdf - pdfCheck) < 1e-3f * fmaxf(1.0f, pdf),
                    "SampleInfiniteLightsList PDF mismatch");
    }

    // 2. Fallback procedural sky closed-form quadratic CDF.
    double procInt = 0.0;
    for (int i = 0; i < kMcSamples; ++i) {
        Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 6u, 3333u);
        Vec3f dir = SampleUniformSphere(u);
        float p = ProceduralSkyPdf(dir);
        TEST_ASSERT(isfinite(p) && p >= 0.0f, "Invalid ProceduralSkyPdf");
        procInt += static_cast<double>(p) * (4.0 * kPi);
    }
    procInt /= static_cast<double>(kMcSamples);
    TEST_ASSERT(procInt > 0.96 && procInt < 1.04,
                "ProceduralSkyPdf sphere integral deviated from 1.0");

    for (int i = 0; i < 128; ++i) {
        Vec2f u2 = SobolSample2D(static_cast<uint32_t>(i), 8u, 4444u);
        float pdf = 0.0f;
        Vec3f wi = SampleProceduralSkyDir(u2, &pdf);
        float pdfCheck = ProceduralSkyPdf(wi);
        TEST_ASSERT(fabsf(pdf - pdfCheck) < 1e-3f * fmaxf(1.0f, pdf),
                    "SampleProceduralSkyDir PDF mismatch");
    }

    // 3. Interior Portal Light mixture sampling & solid-angle PDF.
    GpuPortalLight portals[1]{
        MakePortalLight(Point3f(-0.4f, 1.5f, -0.4f), Point3f(0.4f, 1.5f, -0.4f),
                        Point3f(0.4f, 1.5f, 0.4f), Point3f(-0.4f, 1.5f, 0.4f)),
    };
    const Point3f portalRefP(0.0f, 0.0f, 0.0f);
    const Normal3f portalRefN(0.0f, 1.0f, 0.0f);
    double portalInt = 0.0;
    for (int i = 0; i < 32768; ++i) {
        Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 10u, 5555u);
        Vec3f dir = SampleUniformSphere(u);
        float p = InfiniteLightsPdfWithPortalsList(infList, 2u, portals, 1u, portalRefP, portalRefN,
                                                   true, dir);
        TEST_ASSERT(isfinite(p) && p >= 0.0f, "Invalid portal mixture PDF");
        portalInt += static_cast<double>(p) * (4.0 * kPi);
    }
    portalInt /= 32768.0;
    TEST_ASSERT(portalInt > 0.95 && portalInt < 1.05,
                "InfiniteLightsPdfWithPortalsList sphere integral deviated from 1.0");

    int hitsThroughPortal = 0;
    constexpr int kPortalDraws = 512;
    for (int i = 0; i < kPortalDraws; ++i) {
        float uPick = SobolSample1D(static_cast<uint32_t>(i), 12u, 6666u);
        Vec2f u2 = SobolSample2D(static_cast<uint32_t>(i), 14u, 6666u);
        Vec3f wi(0.0f);
        float pdf = 0.0f;
        TEST_ASSERT(SampleInfiniteLightsWithPortalsList(infList, 2u, portals, 1u, portalRefP,
                                                        portalRefN, true, uPick, u2, &wi, nullptr,
                                                        &pdf),
                    "SampleInfiniteLightsWithPortalsList failed");
        float pCheck = InfiniteLightsPdfWithPortalsList(infList, 2u, portals, 1u, portalRefP,
                                                        portalRefN, true, wi);
        TEST_ASSERT(fabsf(pdf - pCheck) < 2e-3f * fmaxf(1.0f, pdf), "Portal mixture PDF mismatch");
        if (RayHitsPortal(portals[0], portalRefP, wi)) {
            ++hitsThroughPortal;
        }
    }
    TEST_ASSERT(hitsThroughPortal >= (kPortalDraws * 4) / 5,
                "Expected >= 80% of portal mixture samples to pass through portal");

    // 3b. Portal MC integral unbiasedness check: compare E[f(wi)/pdf(wi)] against naive sphere
    // quadrature on a small window portal at (y = 3.0) from floor (0,0,0) and wall (0,1.5,-2).
    {
        GpuPortalLight winPortal[1]{
            MakePortalLight(Point3f(-0.30f, 3.0f, -0.30f), Point3f(0.30f, 3.0f, -0.30f),
                            Point3f(0.30f, 3.0f, 0.30f), Point3f(-0.30f, 3.0f, 0.30f)),
        };
        const Point3f testPts[2]{Point3f(0.0f, 0.0f, 0.0f), Point3f(0.0f, 1.5f, -2.0f)};
        const Normal3f testNrms[2]{Normal3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 0.0f, 1.0f)};
        for (int ti = 0; ti < 2; ++ti) {
            constexpr int kN = 16384;
            double mcSum = 0.0;
            for (int s = 0; s < kN; ++s) {
                float uPick = SobolSample1D(static_cast<uint32_t>(s), 2u, 8888u + ti);
                Vec2f u2 = SobolSample2D(static_cast<uint32_t>(s), 4u, 8888u + ti);
                Vec3f wi(0.0f);
                float pdf = 0.0f;
                TEST_ASSERT(SampleInfiniteLightsWithPortalsList(infList, 2u, winPortal, 1u,
                                                                testPts[ti], testNrms[ti], true,
                                                                uPick, u2, &wi, nullptr, &pdf),
                            "Portal MC sample failed");
                float cosS = std::max(0.0f, Dot(testNrms[ti], wi));
                if (cosS > 0.0f && RayHitsPortal(winPortal[0], testPts[ti], wi)) {
                    mcSum += static_cast<double>(cosS) / static_cast<double>(pdf);
                }
            }
            double mcIrrad = mcSum / static_cast<double>(kN);
            // Reference: uniform hemisphere cosine-weighted MC over 65536 samples
            double refSum = 0.0;
            constexpr int kRefN = 65536;
            for (int s = 0; s < kRefN; ++s) {
                Vec2f u2 = SobolSample2D(static_cast<uint32_t>(s), 6u, 9999u + ti);
                Vec3f local = SampleCosineHemisphere(u2);
                Frame fr = Frame::FromZ(testNrms[ti]);
                Vec3f wi = Normalize(fr.ToWorld(local));
                if (RayHitsPortal(winPortal[0], testPts[ti], wi)) {
                    refSum += static_cast<double>(kPi);
                }
            }
            double refIrrad = refSum / static_cast<double>(kRefN);
            double relDiff = std::abs(mcIrrad - refIrrad) / std::max(1e-6, refIrrad);
            std::printf("  [HostPortalMC pt=%d] portalMc=%.6f refCos=%.6f relDiff=%.4f\n", ti,
                        mcIrrad, refIrrad, relDiff);
            TEST_ASSERT(relDiff < 0.03, "Portal MC cosine irradiance unbiasedness check failed");
        }
    }

    // 4. Hillaire (2020) multi-scattering Physical Sky, analytic Sun Disk, & Aerial Perspective.
    PhysicalSkyParams baseParams;
    baseParams.sunElevationDeg = 18.0f;
    baseParams.sunAzimuthDeg = 45.0f;
    baseParams.turbidity = 2.5f;
    baseParams.width = 128u;
    baseParams.height = 64u;
    baseParams.enableAerialPerspective = true;
    baseParams.aerialPerspectiveScale = 1.0f;

    HillaireSkyData baseSky;
    GenerateHillaireSkyData(baseParams, &baseSky);
    TEST_ASSERT(baseSky.transLut.size() == static_cast<size_t>(kSkyTransLutW) * kSkyTransLutH &&
                    baseSky.multiScatterLut.size() ==
                        static_cast<size_t>(kSkyMsLutRes) * kSkyMsLutRes &&
                    baseSky.sunDisk.enabled != 0u && baseSky.aerialPerspective.enabled != 0u,
                "Hillaire sky LUT or descriptor generation incomplete");

    PhysicalSkyParams groundRedParams = baseParams;
    groundRedParams.groundAlbedo = Vec3f(0.95f, 0.05f, 0.05f);
    HillaireSkyData groundRedSky;
    GenerateHillaireSkyData(groundRedParams, &groundRedSky);

    PhysicalSkyParams ozoneParams = baseParams;
    ozoneParams.ozoneScale = 6.0f;
    HillaireSkyData ozoneSky;
    GenerateHillaireSkyData(ozoneParams, &ozoneSky);

    PhysicalSkyParams aerosolParams = baseParams;
    aerosolParams.aerosolScale = 5.0f;
    HillaireSkyData aerosolSky;
    GenerateHillaireSkyData(aerosolParams, &aerosolSky);

    auto meanEnvHemisphere = [](const HostEnvMap& env, uint32_t yStart, uint32_t yEnd) -> Vec3f {
        Vec3f acc(0.0f);
        uint32_t cnt = 0u;
        for (uint32_t y = yStart; y < yEnd; ++y) {
            for (uint32_t x = 0u; x < env.width; ++x) {
                const size_t idx = (static_cast<size_t>(y) * env.width + x) * 4u;
                acc += Vec3f(env.rgbaFloat[idx], env.rgbaFloat[idx + 1u], env.rgbaFloat[idx + 2u]);
                ++cnt;
            }
        }
        return acc / static_cast<float>(std::max(1u, cnt));
    };

    const uint32_t halfH = baseParams.height / 2u;
    Vec3f baseUp = meanEnvHemisphere(baseSky.skyEnv, 0u, halfH);
    Vec3f baseDown = meanEnvHemisphere(baseSky.skyEnv, halfH, baseParams.height);
    Vec3f groundRedUp = meanEnvHemisphere(groundRedSky.skyEnv, 0u, halfH);
    Vec3f groundRedDown = meanEnvHemisphere(groundRedSky.skyEnv, halfH, baseParams.height);
    Vec3f ozoneUp = meanEnvHemisphere(ozoneSky.skyEnv, 0u, halfH);
    Vec3f aerosolUp = meanEnvHemisphere(aerosolSky.skyEnv, 0u, halfH);

    TEST_ASSERT(
        groundRedDown.x > baseDown.x * 1.5f && groundRedUp.x > baseUp.x * 1.05f &&
            fabsf(Luminance(ozoneUp) - Luminance(baseUp)) > 0.02f &&
            fabsf(Luminance(aerosolUp) - Luminance(baseUp)) > 0.05f,
        "groundAlbedo, ozoneScale, or aerosolScale did not produce physical Hillaire delta");

    // Ensure sky dome does NOT bake a sharp solar disk spike into env texels.
    float maxEnvLum = 0.0f;
    for (size_t idx = 0u; idx + 3u < baseSky.skyEnv.rgbaFloat.size(); idx += 4u) {
        maxEnvLum = std::max(maxEnvLum, Luminance(Vec3f(baseSky.skyEnv.rgbaFloat[idx],
                                                        baseSky.skyEnv.rgbaFloat[idx + 1u],
                                                        baseSky.skyEnv.rgbaFloat[idx + 2u])));
    }
    TEST_ASSERT(maxEnvLum < Luminance(baseSky.sunDisk.sunRadiance) * 0.05f,
                "Hillaire sky dome should not bake sharp sun disk radiance");

    // Analytic Sun Disk cone PDF integral == 1.0 over disk solid angle.
    double diskPdfCheckSum = 0.0;
    for (int i = 0; i < 256; ++i) {
        Vec2f u2 = SobolSample2D(static_cast<uint32_t>(i), 16u, 7777u);
        float pdf = 0.0f;
        Vec3f wi = SampleSunDisk(baseSky.sunDisk, u2, &pdf);
        TEST_ASSERT(Dot(wi, baseSky.sunDisk.sunDir) >= baseSky.sunDisk.cosRadius - 1e-5f,
                    "SampleSunDisk exited sun cone");
        TEST_ASSERT(fabsf(pdf - SunDiskPdf(baseSky.sunDisk, wi)) < 1e-4f * pdf,
                    "SampleSunDisk / SunDiskPdf mismatch");
        TEST_ASSERT(Luminance(EvalSunDiskRadiance(baseSky.sunDisk, wi)) > 0.0f,
                    "EvalSunDiskRadiance zero inside disk");
        diskPdfCheckSum += static_cast<double>(pdf * baseSky.sunDisk.solidAngle);
    }
    TEST_ASSERT(fabs(diskPdfCheckSum / 256.0 - 1.0) < 1e-4,
                "Sun disk cone integral deviated from 1.0");
    TEST_ASSERT(SunDiskPdf(baseSky.sunDisk, -baseSky.sunDisk.sunDir) == 0.0f &&
                    Luminance(EvalSunDiskRadiance(baseSky.sunDisk, -baseSky.sunDisk.sunDir)) ==
                        0.0f,
                "Sun disk non-zero outside disk");

    // Aerial perspective monotonic transmittance decay & inscatter growth with distance.
    GpuAerialPerspective apHost = baseSky.aerialPerspective;
    apHost.transmittanceLut = baseSky.transLut.data();
    apHost.multiScatterLut = baseSky.multiScatterLut.data();
    Vec3f tr500(1.0f), in500(0.0f), tr2k(1.0f), in2k(0.0f), tr8k(1.0f), in8k(0.0f);
    Vec3f horizDir = Normalize(Vec3f(1.0f, 0.05f, 0.0f));
    EvalAerialPerspectivePtr(&apHost, Point3f(0.0f), horizDir, 500.0f, &tr500, &in500);
    EvalAerialPerspectivePtr(&apHost, Point3f(0.0f), horizDir, 2000.0f, &tr2k, &in2k);
    EvalAerialPerspectivePtr(&apHost, Point3f(0.0f), horizDir, 8000.0f, &tr8k, &in8k);
    TEST_ASSERT(Luminance(tr8k) < Luminance(tr2k) && Luminance(tr2k) < Luminance(tr500) &&
                    Luminance(tr500) < 1.0f && Luminance(in8k) > Luminance(in2k) &&
                    Luminance(in2k) > Luminance(in500) && Luminance(in500) > 0.0f,
                "Aerial perspective failed monotonic transmittance/inscatter check");

    // 5. PBRT multi-infinite + 3D rotation + portal AND USD DomeLight parsing.
    TempFileGuard pbrtGuard("test_p23_env_portal_tmp.pbrt");
    {
        std::ofstream pf(pbrtGuard.path);
        TEST_ASSERT(pf.is_open(), "Failed opening temp .pbrt");
        pf << "WorldBegin\n"
           << "AttributeBegin\n"
           << "  Rotate 90 1 0 0\n"
           << "  LightSource \"infinite\" \"rgb L\" [0.4 0.8 1.2] "
           << "\"point3 portal\" [-1 2 -1 1 2 -1 1 2 1 -1 2 1]\n"
           << "AttributeEnd\n"
           << "LightSource \"infinite\" \"rgb L\" [0.3 0.5 0.7] \"rgb scale\" [2 2 2]\n"
           << "Shape \"trianglemesh\" \"point P\" [0 0 0 1 0 0 0 1 0] \"integer indices\" [0 1 2]\n"
           << "WorldEnd\n";
    }
    SceneData scPbrt;
    TEST_ASSERT(LoadPbrtScene(pbrtGuard.path, &scPbrt), "LoadPbrtScene failed");
    TEST_ASSERT(!scPbrt.envMap.rgbaFloat.empty() && scPbrt.infiniteLights.size() == 1u &&
                    scPbrt.portals.size() == 1u && scPbrt.hasEnvLightToWorld &&
                    fabsf(scPbrt.envTint.x - 0.4f) < 1e-4f &&
                    fabsf(scPbrt.envTint.z - 1.2f) < 1e-4f &&
                    fabsf(scPbrt.infiniteLights[0].tint.x - 0.6f) < 1e-4f &&
                    fabsf(scPbrt.infiniteLights[0].tint.z - 1.4f) < 1e-4f,
                "PBRT multiple infinite lights / tint / portal parsing mismatch");
    TEST_ASSERT(fabsf(scPbrt.portals[0].area - 4.0f) < 1e-3f &&
                    fabsf(scPbrt.portals[0].p0.z - 2.0f) < 1e-3f,
                "PBRT portal CTM transformation failed");

    const std::string usdSrc = "#usda 1.0\n"
                               "def Mesh \"Tri\" {\n"
                               "  point3f[] points = [(-1, 0, -1), (1, 0, -1), (0, 0, 1)]\n"
                               "  int[] faceVertexCounts = [3]\n"
                               "  int[] faceVertexIndices = [0, 1, 2]\n"
                               "}\n"
                               "def DomeLight \"SkyDome\" {\n"
                               "  color3f inputs:color = (0.5, 0.75, 1.0)\n"
                               "  float inputs:intensity = 2.0\n"
                               "  float inputs:exposure = 1.0\n"
                               "  float3 xformOp:rotateXYZ = (30, 45, 0)\n"
                               "}\n";
    SceneData scUsd;
    TEST_ASSERT(LoadUsdFromString(usdSrc, "", &scUsd), "LoadUsdFromString DomeLight failed");
    TEST_ASSERT(scUsd.infiniteLights.size() == 1u && scUsd.infiniteLights[0].hasMatrix &&
                    fabsf(scUsd.infiniteLights[0].tint.x - 2.0f) < 1e-4f &&
                    fabsf(scUsd.infiniteLights[0].tint.y - 3.0f) < 1e-4f &&
                    fabsf(scUsd.infiniteLights[0].tint.z - 4.0f) < 1e-4f,
                "USD DomeLight HostInfiniteLight tint or transform mismatch");

    std::printf("[PASS] TestP23EnvPortalsAndHillaireSkyHost\n");
    return true;
}

} // namespace pbrt_tests
