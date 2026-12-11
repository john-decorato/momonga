#include "test_harness.hpp"

#include "accel/bvh_common.cuh"
#include "accel/cwbvh_traversal.cuh"
#include "camera/realistic_camera.cuh"
#include "core/math.cuh"
#include "core/ray_differential.cuh"
#include "gpu/caustics_sms.cuh"
#include "gpu/path_guiding.cuh"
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
#include "scene/loaders/gltf_loader.hpp"
#include "scene/loaders/mtlx_loader.hpp"
#include "scene/loaders/pbrt_loader.hpp"
#include "scene/loaders/usd_loader.hpp"
#include "scene/procedural_shader.cuh"
#include "scene/scene_loader.hpp"
#include "scene/subdiv_displace.hpp"
#include "spectral/rgb2spec_lut.cuh"
#include "spectral/spectral_bsdf.cuh"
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
    for (LensPresetId pid :
         {LensPresetId::kDoubleGauss50mm, LensPresetId::kWide22mm, LensPresetId::kTele250mm}) {
        std::vector<LensElement> raw;
        CompiledLensSystem compiled{};
        TEST_ASSERT(LoadLensPresetElements(pid, &raw) &&
                        CompileLensSystem(raw, 1e6f, 0.0f, 36.0f, 4.0f / 3.0f, &compiled),
                    "Failed to compile realistic lens preset");
        GpuCameraResources res = compiled.MakeHostResources();
        float fx = -(0.35f - 0.5f) * 36.0f;
        float fy = (0.45f - 0.5f) * 27.0f;
        RealisticRaySample rs = GenerateRealisticCameraRay(&res, 6, 0.0f, fx, fy, {0.5f, 0.5f});
        TEST_ASSERT(rs.valid && rs.localDir.z > 0.25f && rs.weight > 0.05f,
                    "Realistic lens preset ray tracing failed");
    }
    {
        std::vector<LensElement> raw;
        CompiledLensSystem compiled{};
        TEST_ASSERT(LoadLensPresetElements(LensPresetId::kDoubleGauss50mm, &raw) &&
                        CompileLensSystem(raw, 1e6f, 0.0f, 36.0f, 1.0f, &compiled),
                    "Failed to compile 50mm lens for dispersion check");
        GpuCameraResources res = compiled.MakeHostResources();
        float fx = -(0.15f - 0.5f) * 36.0f;
        float fy = (0.20f - 0.5f) * 36.0f;
        RealisticRaySample rB =
            GenerateRealisticCameraRay(&res, 6, 0.0f, fx, fy, {0.72f, 0.5f}, 450.0f);
        RealisticRaySample rR =
            GenerateRealisticCameraRay(&res, 6, 0.0f, fx, fy, {0.72f, 0.5f}, 650.0f);
        TEST_ASSERT(rB.valid && rR.valid && rB.dispersed && rR.dispersed &&
                        Length(rB.localDir - rR.localDir) > 1e-4f,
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
                                        kAirSpectralMediumIds, &res);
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

bool TestP24VolumeFormatsAndSparseBricks() {
    auto refTrilinearScalar = [](const std::vector<float>& vals, uint32_t nx, uint32_t ny,
                                 uint32_t nz, const Vec3f& uvw) -> float {
        float gx = Clamp(uvw.x * static_cast<float>(nx) - 0.5f, 0.0f, static_cast<float>(nx - 1u));
        float gy = Clamp(uvw.y * static_cast<float>(ny) - 0.5f, 0.0f, static_cast<float>(ny - 1u));
        float gz = Clamp(uvw.z * static_cast<float>(nz) - 0.5f, 0.0f, static_cast<float>(nz - 1u));
        uint32_t x0 = static_cast<uint32_t>(std::floor(gx));
        uint32_t y0 = static_cast<uint32_t>(std::floor(gy));
        uint32_t z0 = static_cast<uint32_t>(std::floor(gz));
        uint32_t x1 = std::min(x0 + 1u, nx - 1u);
        uint32_t y1 = std::min(y0 + 1u, ny - 1u);
        uint32_t z1 = std::min(z0 + 1u, nz - 1u);
        float fx = gx - static_cast<float>(x0);
        float fy = gy - static_cast<float>(y0);
        float fz = gz - static_cast<float>(z0);
        auto at = [&](uint32_t x, uint32_t y, uint32_t z) {
            return vals[(static_cast<size_t>(z) * ny + y) * nx + x];
        };
        float x00 = Lerp(fx, at(x0, y0, z0), at(x1, y0, z0));
        float x10 = Lerp(fx, at(x0, y1, z0), at(x1, y1, z0));
        float x01 = Lerp(fx, at(x0, y0, z1), at(x1, y0, z1));
        float x11 = Lerp(fx, at(x0, y1, z1), at(x1, y1, z1));
        return Lerp(fz, Lerp(fy, x00, x10), Lerp(fy, x01, x11));
    };

    // 1. Build a multi-channel sparse 32x32x32 volume (only ~20% occupied) + rotated affine xform
    HostVolumeGrid src;
    src.nx = 32u;
    src.ny = 32u;
    src.nz = 32u;
    src.bMin = Point3f(-1.0f, -1.0f, -1.0f);
    src.bMax = Point3f(1.0f, 1.0f, 1.0f);
    const size_t nVox = 32u * 32u * 32u;
    src.density.assign(nVox, 0.0f);
    src.temperature.assign(nVox, 0.0f);
    src.albedo.assign(nVox * 3u, 0.0f);
    src.velocity.assign(nVox * 3u, 0.0f);
    src.gGrid.assign(nVox, 0.0f);

    // Populate two active corners (0..7)^3 and (24..31)^3 -> 2/64 bricks (3.1%) active + border
    // neighbors, leaving > 60% bricks empty while spanning full [0..31]^3 index bounding box!
    for (uint32_t z = 0u; z < 32u; ++z) {
        for (uint32_t y = 0u; y < 32u; ++y) {
            for (uint32_t x = 0u; x < 32u; ++x) {
                const bool inCornerA = (x < 7u && y < 7u && z < 7u);
                const bool inCornerB = (x >= 25u && y >= 25u && z >= 25u);
                if (!inCornerA && !inCornerB) continue;
                size_t idx = (static_cast<size_t>(z) * 32u + y) * 32u + x;
                float u = static_cast<float>(x) / 31.0f;
                float v = static_cast<float>(y) / 31.0f;
                float w = static_cast<float>(z) / 31.0f;
                src.density[idx] = 0.25f + 0.5f * u + 0.25f * v;
                src.temperature[idx] = 0.4f + 0.6f * w;
                src.albedo[idx * 3u + 0u] = 0.9f;
                src.albedo[idx * 3u + 1u] = 0.35f + 0.25f * u;
                src.albedo[idx * 3u + 2u] = 0.15f + 0.35f * v;
                src.velocity[idx * 3u + 0u] = 0.5f * (u - 0.5f);
                src.velocity[idx * 3u + 1u] = 1.25f;
                src.velocity[idx * 3u + 2u] = -0.3f * w;
                src.gGrid[idx] = -0.4f + 0.8f * w;
            }
        }
    }

    Mat4f rotXform = Mat4f::Translate(Vec3f(1.5f, -0.5f, 0.25f)) *
                     Mat4f::Rotate(30.0f, Vec3f(0.0f, 1.0f, 0.0f)) *
                     Mat4f::Scale(Vec3f(1.2f, 0.8f, 1.0f));
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            src.worldFromVolume[r * 4 + c] = rotXform(r, c);
        }
    }
    TEST_ASSERT(src.HasNonIdentityTransform(), "Expected rotated volume to report non-identity");

    // 2. Real OpenVDB (.vdb) ZLIB compressed multi-grid + affine transform round-trip
    std::string vdbPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_roundtrip.vdb";
    TempFileGuard vdbGuard(vdbPath);
    TEST_ASSERT(SaveVdbFile(vdbPath, src, true), "SaveVdbFile failed");
    HostVolumeGrid vdbLoaded;
    TEST_ASSERT(LoadVolumeFile(vdbPath, &vdbLoaded), "LoadVolumeFile(.vdb) failed");
    TEST_ASSERT(vdbLoaded.nx == src.nx && vdbLoaded.ny == src.ny && vdbLoaded.nz == src.nz,
                "OpenVDB round-trip dimensions mismatch");
    TEST_ASSERT(vdbLoaded.temperature.size() == nVox && vdbLoaded.albedo.size() == nVox * 3u &&
                    vdbLoaded.velocity.size() == nVox * 3u && vdbLoaded.gGrid.size() == nVox,
                "OpenVDB multi-grid channel extraction incomplete");
    TEST_ASSERT(vdbLoaded.HasNonIdentityTransform(),
                "OpenVDB AffineMap transform was not preserved");
    float maxVdbErr = 0.0f;
    for (size_t i = 0u; i < nVox; ++i) {
        maxVdbErr = std::max(maxVdbErr, std::fabs(vdbLoaded.density[i] - src.density[i]));
        maxVdbErr = std::max(maxVdbErr, std::fabs(vdbLoaded.temperature[i] - src.temperature[i]));
        maxVdbErr = std::max(maxVdbErr, std::fabs(vdbLoaded.gGrid[i] - src.gGrid[i]));
        for (size_t c = 0u; c < 3u; ++c) {
            maxVdbErr = std::max(maxVdbErr,
                                 std::fabs(vdbLoaded.albedo[i * 3u + c] - src.albedo[i * 3u + c]));
            maxVdbErr = std::max(
                maxVdbErr, std::fabs(vdbLoaded.velocity[i * 3u + c] - src.velocity[i * 3u + c]));
        }
    }
    TEST_ASSERT(maxVdbErr < 1e-5f, "OpenVDB round-trip voxel values drifted");

    // 3. Standard sparse NanoVDB (.nvdb) raw NanoVDB0 AND compressed NanoVDB1 round-trip
    for (int mode = 0; mode < 2; ++mode) {
        const bool zip = (mode == 1);
        std::string nvdbPath = std::string(PBRT_SOURCE_DIR) +
                               (zip ? "/build/test_p24_zip.nvdb" : "/build/test_p24_raw.nvdb");
        TempFileGuard nvdbGuard(nvdbPath);
        TEST_ASSERT(SaveNanoVdbFile(nvdbPath, src, zip), "SaveNanoVdbFile failed");
        HostVolumeGrid nvdbLoaded;
        TEST_ASSERT(LoadVolumeFile(nvdbPath, &nvdbLoaded), "LoadVolumeFile(.nvdb) failed");
        TEST_ASSERT(nvdbLoaded.nx == src.nx && nvdbLoaded.ny == src.ny && nvdbLoaded.nz == src.nz,
                    "NanoVDB round-trip dimensions mismatch");
        TEST_ASSERT(nvdbLoaded.temperature.size() == nVox &&
                        nvdbLoaded.albedo.size() == nVox * 3u &&
                        nvdbLoaded.velocity.size() == nVox * 3u,
                    "NanoVDB multi-grid channels missing");
        TEST_ASSERT(nvdbLoaded.HasNonIdentityTransform(), "NanoVDB affine Map not preserved");
        float maxNvdbErr = 0.0f;
        for (size_t i = 0u; i < nVox; ++i) {
            maxNvdbErr = std::max(maxNvdbErr, std::fabs(nvdbLoaded.density[i] - src.density[i]));
            maxNvdbErr =
                std::max(maxNvdbErr, std::fabs(nvdbLoaded.temperature[i] - src.temperature[i]));
            for (size_t c = 0u; c < 3u; ++c) {
                maxNvdbErr = std::max(
                    maxNvdbErr, std::fabs(nvdbLoaded.albedo[i * 3u + c] - src.albedo[i * 3u + c]));
                maxNvdbErr = std::max(maxNvdbErr, std::fabs(nvdbLoaded.velocity[i * 3u + c] -
                                                            src.velocity[i * 3u + c]));
            }
        }
        TEST_ASSERT(maxNvdbErr < 1e-5f, "NanoVDB round-trip voxel values drifted");
    }

    // 4. Multi-channel .vol (float32 + float16, 2/4/5/8 channels) round-trip
    {
        HostVolumeGrid volBase;
        volBase.nx = 8u;
        volBase.ny = 8u;
        volBase.nz = 8u;
        volBase.bMin = Point3f(-0.5f, -0.5f, -0.5f);
        volBase.bMax = Point3f(0.5f, 0.5f, 0.5f);
        const size_t nSmall = 512u;
        volBase.density.resize(nSmall);
        for (size_t i = 0u; i < nSmall; ++i) {
            volBase.density[i] = 0.1f + 0.8f * static_cast<float>(i % 17u) / 16.0f;
        }
        for (int chMode : {2, 4, 5, 8}) {
            HostVolumeGrid g = volBase;
            if (chMode == 2 || chMode == 5 || chMode == 8) {
                g.temperature.resize(nSmall);
                for (size_t i = 0u; i < nSmall; ++i)
                    g.temperature[i] = 0.25f + 0.5f * (i % 5u) / 4.0f;
            }
            if (chMode == 4 || chMode == 5 || chMode == 8) {
                g.albedo.resize(nSmall * 3u);
                for (size_t i = 0u; i < nSmall; ++i) {
                    g.albedo[i * 3u + 0u] = 0.8f;
                    g.albedo[i * 3u + 1u] = 0.4f;
                    g.albedo[i * 3u + 2u] = 0.2f;
                }
            }
            if (chMode == 8) {
                g.velocity.resize(nSmall * 3u);
                for (size_t i = 0u; i < nSmall; ++i) {
                    g.velocity[i * 3u + 0u] = -0.25f;
                    g.velocity[i * 3u + 1u] = 0.75f;
                    g.velocity[i * 3u + 2u] = 0.125f;
                }
            }
            for (int32_t enc : {1, 2}) {
                std::string volPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_ch" +
                                      std::to_string(chMode) + "_e" + std::to_string(enc) + ".vol";
                TempFileGuard volGuard(volPath);
                TEST_ASSERT(SaveVolFile(volPath, g, enc), "SaveVolFile multi-channel failed");
                HostVolumeGrid loaded;
                TEST_ASSERT(LoadVolumeFile(volPath, &loaded), "LoadVolumeFile(.vol) failed");
                const float tol = (enc == 1) ? 1e-5f : 2e-3f;
                TEST_ASSERT(loaded.nx == 8u && loaded.ny == 8u && loaded.nz == 8u,
                            "VOL dimensions mismatch");
                for (size_t i = 0u; i < nSmall; ++i) {
                    TEST_ASSERT(std::fabs(loaded.density[i] - g.density[i]) < tol,
                                "VOL density round-trip mismatch");
                    if (!g.temperature.empty()) {
                        TEST_ASSERT(loaded.temperature.size() == nSmall &&
                                        std::fabs(loaded.temperature[i] - g.temperature[i]) < tol,
                                    "VOL temperature round-trip mismatch");
                    }
                    if (!g.albedo.empty()) {
                        TEST_ASSERT(
                            loaded.albedo.size() == nSmall * 3u &&
                                std::fabs(loaded.albedo[i * 3u + 1u] - g.albedo[i * 3u + 1u]) < tol,
                            "VOL albedo round-trip mismatch");
                    }
                    if (!g.velocity.empty()) {
                        TEST_ASSERT(loaded.velocity.size() == nSmall * 3u &&
                                        std::fabs(loaded.velocity[i * 3u + 1u] -
                                                  g.velocity[i * 3u + 1u]) < tol,
                                    "VOL velocity round-trip mismatch");
                    }
                }
            }
        }
    }

    // 5. Sparse FP16 brick builder: <40% allocation on sparse volume + <2e-3 trilinear accuracy
    HostSparseVolumeData sparseData;
    BuildHostSparseVolumes({src}, &sparseData);
    TEST_ASSERT(sparseData.descs.size() == 1u && sparseData.totalBricks > 0u,
                "BuildHostSparseVolumes produced empty result");
    float allocRatio =
        static_cast<float>(sparseData.allocatedBricks) / static_cast<float>(sparseData.totalBricks);
    TEST_ASSERT(allocRatio < 0.40f, "Sparse brick pool allocated >= 40% of total bricks");

    const GpuSparseVolumeDesc& desc = sparseData.descs[0];
    uint32_t rng = 0x12345678u;
    float maxTriErr = 0.0f;
    for (int s = 0; s < 256; ++s) {
        Vec3f uvw(MediumRand01(rng), MediumRand01(rng), MediumRand01(rng));
        float gotD = SampleSparseVolumeScalar(desc, sparseData.brickTables.data(),
                                              sparseData.brickPool.data(), desc.densityTableOffset,
                                              desc.densityValScale, uvw);
        float refD = refTrilinearScalar(src.density, src.nx, src.ny, src.nz, uvw);
        maxTriErr = std::max(maxTriErr, std::fabs(gotD - refD));

        Vec3f gotVel =
            SampleSparseVolumeVec3(desc, sparseData.brickTables.data(), sparseData.brickPool.data(),
                                   desc.velocityTableOffset, desc.velocityValScale, uvw);
        std::vector<float> velY(nVox);
        for (size_t i = 0u; i < nVox; ++i)
            velY[i] = src.velocity[i * 3u + 1u];
        float refVy = refTrilinearScalar(velY, src.nx, src.ny, src.nz, uvw);
        maxTriErr = std::max(maxTriErr, std::fabs(gotVel.y - refVy));
    }
    TEST_ASSERT(maxTriErr < 2e-3f, "Sparse FP16 brick trilinear error exceeded 2e-3");

    // 6. PBRT MakeNamedMedium (nanovdb/heterogeneous) + USD Volume/OpenVDBAsset loader tests
    {
        std::string pbrtPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_med.pbrt";
        TempFileGuard pbrtGuard(pbrtPath);
        {
            std::ofstream ofs(pbrtPath);
            ofs << "WorldBegin\n"
                << "Translate 2 1 -3\n"
                << "MakeNamedMedium \"cloud\" \"string type\" \"nanovdb\" "
                << "\"string filename\" \"test_p24_roundtrip.vdb\" "
                << "\"rgb sigma_a\" [0.1 0.1 0.1] \"rgb sigma_s\" [1.5 1.5 1.5] "
                << "\"float g\" 0.4 \"float scale\" 2.0\n"
                << "WorldEnd\n";
        }
        SceneData pbrtScene;
        TEST_ASSERT(LoadPbrtScene(pbrtPath, &pbrtScene), "LoadPbrtScene volume-only failed");
        TEST_ASSERT(pbrtScene.media.size() == 1u && pbrtScene.volumes.size() == 1u &&
                        pbrtScene.mediumTransforms.size() == 1u &&
                        pbrtScene.media[0].volumeIdx == 0 && pbrtScene.media[0].transformIdx == 0 &&
                        fabsf(pbrtScene.media[0].densityScale - 2.0f) < 1e-4f,
                    "PBRT MakeNamedMedium heterogeneous/CTM wiring mismatch");

        const std::string usdVol = "#usda 1.0\n"
                                   "def Volume \"SmokeCloud\" {\n"
                                   "  double3 xformOp:translate = (1.0, 2.0, -1.0)\n"
                                   "  float3 xformOp:rotateXYZ = (0, 45, 0)\n"
                                   "  def OpenVDBAsset \"density\" {\n"
                                   "    asset filePath = @test_p24_roundtrip.vdb@\n"
                                   "    token fieldName = \"density\"\n"
                                   "  }\n"
                                   "}\n";
        SceneData usdScene;
        std::string buildDir = std::string(PBRT_SOURCE_DIR) + "/build";
        TEST_ASSERT(LoadUsdFromString(usdVol, buildDir, &usdScene),
                    "LoadUsdFromString volume-only failed");
        TEST_ASSERT(usdScene.media.size() == 1u && usdScene.volumes.size() == 1u &&
                        usdScene.mediumTransforms.size() == 1u &&
                        usdScene.media[0].volumeIdx == 0 && usdScene.media[0].transformIdx == 0,
                    "USD Volume/OpenVDBAsset wiring mismatch");
    }

    std::printf("[PASS] TestP24VolumeFormatsAndSparseBricks (alloc=%.1f%%, vdbErr=%.2e, "
                "triErr=%.2e)\n",
                allocRatio * 100.0f, maxVdbErr, maxTriErr);
    return true;
}

bool TestP24MediumStackAndInterfaceHost() {
    // 1. 6+ nested entries (>4 slots) push/pop integrity + SoA round-trip
    std::vector<GpuMaterial> mats(8u);
    std::vector<GpuMedium> media(4u);
    for (uint32_t i = 0u; i < 8u; ++i) {
        mats[i] = MakeGlassMaterial(Vec3f(1.0f), 1.30f + 0.05f * static_cast<float>(i), 0.0f);
        mats[i].dielectricPriority = (i + 1u) * 10u;
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        media[i] = MakeMeshBoundedHomogeneousMedium(Vec3f(0.1f * static_cast<float>(i + 1u)),
                                                    Vec3f(0.0f), 0.0f, Vec3f(0.0f), 15u + i * 20u);
    }

    MediumStack st = MakeEmptyMediumStack();
    TEST_ASSERT(MediumStackIsEmpty(st), "Empty MediumStack must report empty");
    TEST_ASSERT(ResolveTopDielectricMatId(st) == kAirMediumEntry,
                "Empty MediumStack dielectric matId must be kAirMediumEntry");
    TEST_ASSERT(ResolveTopMediumId(st, nullptr, nullptr, 0u) == -1,
                "Empty MediumStack top medium must be -1");

    // Push 7 distinct entries (5 materials + 2 raw media) out of priority order
    st = PushMediumEntry(st, 1u, false, mats.data(), media.data()); // prio 20
    st = PushMediumEntry(st, 0u, true, mats.data(), media.data());  // prio 15 (raw)
    st = PushMediumEntry(st, 5u, false, mats.data(), media.data()); // prio 60
    st = PushMediumEntry(st, 2u, true, mats.data(), media.data());  // prio 55 (raw)
    st = PushMediumEntry(st, 3u, false, mats.data(), media.data()); // prio 40
    st = PushMediumEntry(st, 6u, false, mats.data(), media.data()); // prio 70
    st = PushMediumEntry(st, 0u, false, mats.data(), media.data()); // prio 10

    const uint32_t expectedIds[7] = {6u, 5u, 2u, 3u, 1u, 0u, 0u};
    const bool expectedRaw[7] = {false, false, true, false, false, true, false};
    for (int s = 0; s < 7; ++s) {
        TEST_ASSERT(MediumStackSlotRefCount(st, s) == 1u, "Expected refCount=1 for 7-deep stack");
        TEST_ASSERT(st.ids[s] == expectedIds[s] && MediumStackSlotIsRaw(st, s) == expectedRaw[s],
                    "7-deep MediumStack priority ordering mismatch");
    }
    TEST_ASSERT(MediumStackSlotRefCount(st, 7) == 0u, "Slot 7 must remain empty");

    // Verify SoA StoreMediumStack / LoadMediumStack round-trip for 7-deep stack
    constexpr uint32_t kCap = 4u;
    std::vector<uint32_t> soaIds(static_cast<size_t>(kCap) * kMaxMediumStackDepth, 0u);
    std::vector<uint64_t> soaMeta(kCap, 0ull);
    StoreMediumStack(soaIds.data(), soaMeta.data(), kCap, 2u, st);
    MediumStack loaded = LoadMediumStack(soaIds.data(), soaMeta.data(), kCap, 2u);
    TEST_ASSERT(loaded.meta == st.meta, "SoA MediumStack meta mismatch");
    for (int s = 0; s < 7; ++s) {
        TEST_ASSERT(loaded.ids[s] == st.ids[s], "SoA MediumStack ids mismatch");
    }
    MediumStack emptySlot = LoadMediumStack(soaIds.data(), soaMeta.data(), kCap, 0u);
    TEST_ASSERT(MediumStackIsEmpty(emptySlot), "Unused SoA slot must load empty");

    // Pop all 7 entries in arbitrary order and confirm exact return to empty
    st = RemoveMediumEntry(st, 2u, true);
    st = RemoveMediumEntry(st, 6u, false);
    st = RemoveMediumEntry(st, 0u, false);
    st = RemoveMediumEntry(st, 5u, false);
    st = RemoveMediumEntry(st, 1u, false);
    st = RemoveMediumEntry(st, 3u, false);
    st = RemoveMediumEntry(st, 0u, true);
    TEST_ASSERT(MediumStackIsEmpty(st) && st.meta == 0ull,
                "Removing all 7 entries must restore exact empty MediumStack");

    // 2. Full 32-bit matId (> 65535) round-trip without 16-bit truncation
    {
        constexpr uint32_t kBigMatA = 0x00020005u;
        constexpr uint32_t kBigMatB = 0x0002000Au;
        std::vector<GpuMaterial> bigMats(kBigMatB + 1u);
        bigMats[kBigMatA] = MakeGlassMaterial(Vec3f(1.0f), 1.33f, 0.0f);
        bigMats[kBigMatA].dielectricPriority = 10u;
        bigMats[kBigMatB] = MakeGlassMaterial(Vec3f(1.0f), 1.52f, 0.0f);
        bigMats[kBigMatB].dielectricPriority = 20u;

        MediumStack bigSt = MakeEmptyMediumStack();
        DielectricInterfaceInfo infoA =
            ResolveDielectricInterface(bigSt, kBigMatA, true, bigMats.data(), media.data());
        TEST_ASSERT(!infoA.isFalseInterface && fabsf(infoA.etaI - 1.0f) < 1e-5f &&
                        fabsf(infoA.etaT - 1.33f) < 1e-5f,
                    "32-bit matId A entry IOR mismatch");
        TEST_ASSERT(ResolveTopDielectricMatId(infoA.transmittedStack) == kBigMatA,
                    "32-bit matId A truncated in MediumStack");

        DielectricInterfaceInfo infoB = ResolveDielectricInterface(
            infoA.transmittedStack, kBigMatB, true, bigMats.data(), media.data());
        TEST_ASSERT(!infoB.isFalseInterface && fabsf(infoB.etaI - 1.33f) < 1e-5f &&
                        fabsf(infoB.etaT - 1.52f) < 1e-5f,
                    "32-bit matId B nested entry IOR mismatch");
        TEST_ASSERT(ResolveTopDielectricMatId(infoB.transmittedStack) == kBigMatB &&
                        infoB.transmittedStack.ids[1] == kBigMatA,
                    "32-bit matId stack order mismatch");
        TEST_ASSERT(infoB.etaIMatId == kBigMatA && infoB.etaTMatId == kBigMatB,
                    "32-bit DielectricInterfaceInfo etaI/etaT matIds truncated");

        uint64_t packedSpec = PackSpectralMediumIds(infoB.etaIMatId, infoB.etaTMatId);
        TEST_ASSERT(UnpackSpectralEtaIMatId(packedSpec) == kBigMatA &&
                        UnpackSpectralEtaTMatId(packedSpec) == kBigMatB,
                    "PackSpectralMediumIds truncated 32-bit matIds");

        StoreMediumStack(soaIds.data(), soaMeta.data(), kCap, 3u, infoB.transmittedStack);
        MediumStack bigLoaded = LoadMediumStack(soaIds.data(), soaMeta.data(), kCap, 3u);
        TEST_ASSERT(bigLoaded.ids[0] == kBigMatB && bigLoaded.ids[1] == kBigMatA,
                    "32-bit matId SoA round-trip failed");
    }

    // 3. Reference counting (push twice -> refCount 2, pop once -> refCount 1, pop twice -> empty)
    {
        MediumStack rc = MakeEmptyMediumStack();
        rc = PushMediumEntry(rc, 2u, false, mats.data(), media.data());
        rc = PushMediumEntry(rc, 2u, false, mats.data(), media.data());
        TEST_ASSERT(MediumStackSlotRefCount(rc, 0) == 2u && MediumStackSlotRefCount(rc, 1) == 0u,
                    "Duplicate push must increment refCount to 2 without duplicating slot");

        // Exiting while refCount==2 must be a false interface leaving refCount==1
        DielectricInterfaceInfo exitFirst =
            ResolveDielectricInterface(rc, 2u, false, mats.data(), media.data());
        TEST_ASSERT(exitFirst.isFalseInterface &&
                        MediumStackSlotRefCount(exitFirst.transmittedStack, 0) == 1u &&
                        ResolveTopDielectricMatId(exitFirst.transmittedStack) == 2u,
                    "First exit of refCount=2 entry must be false interface leaving refCount=1");

        // Second exit transitions back to air
        DielectricInterfaceInfo exitSecond = ResolveDielectricInterface(
            exitFirst.transmittedStack, 2u, false, mats.data(), media.data());
        TEST_ASSERT(!exitSecond.isFalseInterface &&
                        MediumStackIsEmpty(exitSecond.transmittedStack) &&
                        fabsf(exitSecond.etaI - mats[2].eta) < 1e-5f &&
                        fabsf(exitSecond.etaT - 1.0f) < 1e-5f,
                    "Second exit of refCount=2 entry must transition back to air");
    }

    // 4. Deterministic equal-priority tie-breaking regardless of insertion order
    {
        std::vector<GpuMaterial> tieMats(4u);
        tieMats[0] = MakeGlassMaterial(Vec3f(1.0f), 1.40f, 0.0f);
        tieMats[0].dielectricPriority = 25u;
        tieMats[1] = MakeGlassMaterial(Vec3f(1.0f), 1.60f, 0.0f);
        tieMats[1].dielectricPriority = 25u;
        GpuMedium tieMed =
            MakeMeshBoundedHomogeneousMedium(Vec3f(0.2f), Vec3f(0.0f), 0.0f, Vec3f(0.0f), 25u);

        MediumStack stAB = MakeEmptyMediumStack();
        stAB = PushMediumEntry(stAB, 0u, false, tieMats.data(), &tieMed);
        stAB = PushMediumEntry(stAB, 1u, false, tieMats.data(), &tieMed);
        stAB = PushMediumEntry(stAB, 0u, true, tieMats.data(), &tieMed);

        MediumStack stBA = MakeEmptyMediumStack();
        stBA = PushMediumEntry(stBA, 0u, true, tieMats.data(), &tieMed);
        stBA = PushMediumEntry(stBA, 1u, false, tieMats.data(), &tieMed);
        stBA = PushMediumEntry(stBA, 0u, false, tieMats.data(), &tieMed);

        TEST_ASSERT(stAB.meta == stBA.meta && stAB.ids[0] == stBA.ids[0] &&
                        stAB.ids[1] == stBA.ids[1] && stAB.ids[2] == stBA.ids[2],
                    "Equal-priority tie-breaking must be independent of push order");
        TEST_ASSERT(stAB.ids[0] == 0u && !MediumStackSlotIsRaw(stAB, 0) && stAB.ids[1] == 1u &&
                        !MediumStackSlotIsRaw(stAB, 1) && stAB.ids[2] == 0u &&
                        MediumStackSlotIsRaw(stAB, 2),
                    "Tie-break order must be (priority DESC, isRaw ASC, id ASC)");
    }

    // 5. Symmetric ResolveMediumInterfaceTransition round-trip (air and exterior medium)
    {
        std::vector<GpuMaterial> ifMats(2u);
        std::vector<GpuMaterialExt> ifExt(2u);
        ifMats[0] = MakeInterfaceMaterial();
        ifMats[0].flags |= kMatFlagHasExt;
        InitDefaultMaterialExt(&ifExt[0]);
        ifExt[0].insideMediumId = 0;
        ifExt[0].outsideMediumId = 1;

        // Starting from air
        MediumStack sAir = MakeEmptyMediumStack();
        MediumStack sIn = ResolveMediumInterfaceTransition(sAir, 0u, true, ifMats.data(),
                                                           ifExt.data(), 2u, media.data());
        TEST_ASSERT(ResolveTopMediumId(sIn, ifMats.data(), ifExt.data(), 2u) == 0,
                    "Entering kInterface must activate insideMediumId");
        MediumStack sOut = ResolveMediumInterfaceTransition(sIn, 0u, false, ifMats.data(),
                                                            ifExt.data(), 2u, media.data());
        TEST_ASSERT(ResolveTopMediumId(sOut, ifMats.data(), ifExt.data(), 2u) == 1,
                    "Exiting kInterface with explicit outsideMediumId must expose outsideMediumId");

        // Starting from exterior medium 1: entering then exiting restores exact stack
        MediumStack sExt0 = MakeSingleRawMediumStack(1u);
        MediumStack sExtIn = ResolveMediumInterfaceTransition(sExt0, 0u, true, ifMats.data(),
                                                              ifExt.data(), 2u, media.data());
        TEST_ASSERT(ResolveTopMediumId(sExtIn, ifMats.data(), ifExt.data(), 2u) == 0,
                    "Entering kInterface from outsideMedium must switch to insideMedium");
        MediumStack sExtOut = ResolveMediumInterfaceTransition(sExtIn, 0u, false, ifMats.data(),
                                                               ifExt.data(), 2u, media.data());
        TEST_ASSERT(sExtOut.meta == sExt0.meta && sExtOut.ids[0] == sExt0.ids[0],
                    "Entering then exiting kInterface from outsideMedium must round-trip exactly");

        // 5b. Glass inside kInterface volume (glassMatId > ifaceMatId at equal & higher raw prio)
        ifMats.resize(3u);
        ifExt.resize(3u);
        ifMats[0] = MakeInterfaceMaterial(10u);
        ifMats[0].flags |= kMatFlagHasExt;
        InitDefaultMaterialExt(&ifExt[0]);
        ifExt[0].insideMediumId = 0;
        ifExt[0].outsideMediumId = 1;
        ifMats[2] = MakeGlassMaterial(Vec3f(1.0f), 1.52f, 0.0f);
        ifMats[2].dielectricPriority = 10u;
        ifMats[2].flags |= kMatFlagHasExt;
        InitDefaultMaterialExt(&ifExt[2]);
        ifExt[2].outsideMediumId = 0;

        std::vector<GpuMedium> hiMedia = media;
        hiMedia[0].priority = 30u; // Higher than glass priority 10

        MediumStack inFog = ResolveMediumInterfaceTransition(
            MakeEmptyMediumStack(), 0u, true, ifMats.data(), ifExt.data(), 3u, hiMedia.data());
        TEST_ASSERT(ResolveTopMediumId(inFog, ifMats.data(), ifExt.data(), 3u) == 0 &&
                        ResolveTopDielectricMatId(inFog, ifMats.data()) == kAirMediumEntry,
                    "kInterface must push raw insideMedium without masking dielectric lookup");

        DielectricInterfaceInfo glassInFog =
            ResolveDielectricInterface(inFog, 2u, true, ifMats.data(), hiMedia.data());
        TEST_ASSERT(!glassInFog.isFalseInterface && fabsf(glassInFog.etaI - 1.0f) < 1e-5f &&
                        fabsf(glassInFog.etaT - 1.52f) < 1e-5f,
                    "Glass inside kInterface volume must NOT become a false interface");
        TEST_ASSERT(ResolveTopDielectricMatId(glassInFog.transmittedStack, ifMats.data()) == 2u,
                    "Raw medium must not mask enclosing dielectric in ResolveTopDielectricMatId");
        StoreMediumStack(soaIds.data(), soaMeta.data(), kCap, 1u, glassInFog.transmittedStack);
        TEST_ASSERT(
            LoadTopDielectricMatId(soaIds.data(), soaMeta.data(), kCap, 1u, ifMats.data()) == 2u,
            "Raw medium must not mask enclosing dielectric in LoadTopDielectricMatId");

        // TransitionDielectricMediumStack handles matExt[glass].outsideMediumId symmetrically
        MediumStack trEnter = TransitionDielectricMediumStack(inFog, 2u, true, ifMats.data(),
                                                              ifExt.data(), 3u, hiMedia.data());
        TEST_ASSERT(!MediumStackHasEntry(trEnter, 0u, true) &&
                        MediumStackHasEntry(trEnter, 2u, false),
                    "Dielectric entry must remove declared outsideMediumId");
        MediumStack trExit = TransitionDielectricMediumStack(trEnter, 2u, false, ifMats.data(),
                                                             ifExt.data(), 3u, hiMedia.data());
        TEST_ASSERT(MediumStackHasEntry(trExit, 0u, true) &&
                        !MediumStackHasEntry(trExit, 2u, false),
                    "Dielectric exit must restore declared outsideMediumId");
    }

    // 6. Non-glass etaI physics: conductor (kMetal) & translucent (kTranslucent) in water vs air
    {
        GpuMaterial chrome = MakeMetalMaterial(Vec3f(3.0f), Vec3f(3.5f), 0.015f);
        GpuMaterial leaf =
            MakeTranslucentMaterial(Vec3f(0.25f, 0.5f, 0.15f), Vec3f(0.15f, 0.35f, 0.08f));
        leaf.specular = Vec3f(1.0f);
        leaf.roughness = 0.2f;
        leaf.eta = 1.5f;
        GpuMaterial water = MakeGlassMaterial(Vec3f(1.0f), 1.33f, 0.0f);
        GpuMaterial sceneMats[3] = {chrome, leaf, water};

        Vec3f wo = Normalize(Vec3f(0.25f, 0.0f, 0.9682458f));
        Vec3f wiRefl = Normalize(Vec3f(-0.25f, 0.0f, 0.9682458f));
        Vec3f wiTrans = Normalize(Vec3f(-0.20f, 0.0f, -0.9797959f));

        Vec3f chromeAir = EvalGlossyBSDF(chrome, wo, wiRefl, nullptr, nullptr, nullptr, 1.0f, 1.0f);
        Vec3f chromeWater =
            EvalGlossyBSDF(chrome, wo, wiRefl, nullptr, nullptr, nullptr, 1.0f, 1.33f);
        Vec3f wh = Normalize(wo + wiRefl);
        float cosH = Dot(wo, wh);
        Vec3f fAirRef = FresnelConductor(cosH, Vec3f(1.0f), chrome.specular, chrome.k);
        Vec3f fWatRef = FresnelConductor(cosH, Vec3f(1.33f), chrome.specular, chrome.k);
        float expectedRatio = fWatRef.x / fAirRef.x;
        float gotRatio = chromeWater.x / chromeAir.x;
        TEST_ASSERT(chromeWater.x < chromeAir.x && fabsf(gotRatio - expectedRatio) < 1e-4f,
                    "Conductor Fresnel in water (etaI=1.33) must match scaled eta/etaI, k/etaI");

        Vec3f leafReflAir = EvalMatteBSDF(leaf, wo, wiRefl, nullptr, 1.0f);
        Vec3f leafReflWater = EvalMatteBSDF(leaf, wo, wiRefl, nullptr, 1.33f);
        Vec3f leafTransAir = EvalMatteBSDF(leaf, wo, wiTrans, nullptr, 1.0f);
        Vec3f leafTransWater = EvalMatteBSDF(leaf, wo, wiTrans, nullptr, 1.33f);
        TEST_ASSERT(leafReflWater.x < leafReflAir.x && leafTransWater.y > leafTransAir.y,
                    "Translucent reflection must decrease and transmission increase in water");

        // Spectral parity for non-glass etaI on both kMetal and kTranslucent
        DeviceSceneView sv{};
        sv.materials = sceneMats;
        SampledWavelengths sw = SampleHeroWavelengths(0.5f);
        float4 specMetAir = EvalGlossyBsdfSpectral4(sv, chrome, 0u, wo, wiRefl, sw, nullptr,
                                                    nullptr, 1.0f, kAirSpectralMediumIds);
        float4 specMetWat =
            EvalGlossyBsdfSpectral4(sv, chrome, 0u, wo, wiRefl, sw, nullptr, nullptr, 1.0f,
                                    PackSpectralMediumIds(2u, kAirMediumEntry));
        TEST_ASSERT(specMetWat.x < specMetAir.x &&
                        fabsf((specMetWat.x / specMetAir.x) - expectedRatio) < 1e-3f,
                    "Spectral kMetal etaI scaling mismatch");

        float4 specLeafReflAir =
            EvalMatteBsdfSpectral4(sv, leaf, 1u, wo, wiRefl, sw, nullptr, kAirMediumEntry);
        float4 specLeafReflWat = EvalMatteBsdfSpectral4(sv, leaf, 1u, wo, wiRefl, sw, nullptr, 2u);
        TEST_ASSERT(specLeafReflWat.x < specLeafReflAir.x,
                    "Spectral kTranslucent etaI scaling mismatch");
    }

    // 7. PBRT MakeNamedMedium + global/per-shape MediumInterface + Material "interface" parsing
    {
        std::string pbrtPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_iface.pbrt";
        TempFileGuard pbrtGuard(pbrtPath);
        {
            std::ofstream ofs(pbrtPath);
            ofs << "MakeNamedMedium \"fog\" \"string type\" \"homogeneous\" "
                << "\"rgb sigma_a\" [0.05 0.05 0.05] \"rgb sigma_s\" [0.1 0.1 0.1] "
                << "\"integer priority\" 5\n"
                << "MakeNamedMedium \"glassFog\" \"string type\" \"homogeneous\" "
                << "\"rgb sigma_a\" [0.2 0.6 0.9] \"rgb sigma_s\" [0.0 0.0 0.0] "
                << "\"integer priority\" 20\n"
                << "MediumInterface \"\" \"fog\"\n"
                << "WorldBegin\n"
                << "MakeNamedMaterial \"nullBound\" \"string type\" \"interface\"\n"
                << "AttributeBegin\n"
                << "  NamedMaterial \"nullBound\"\n"
                << "  MediumInterface \"glassFog\" \"fog\"\n"
                << "  Shape \"trianglemesh\" \"point P\" [0 0 0 1 0 0 0 1 0] \"integer indices\" "
                   "[0 1 2]\n"
                << "AttributeEnd\n"
                << "AttributeBegin\n"
                << "  Material \"interface\"\n"
                << "  MediumInterface \"glassFog\" \"\"\n"
                << "  Shape \"trianglemesh\" \"point P\" [0 0 1 1 0 1 0 1 1] \"integer indices\" "
                   "[0 1 2]\n"
                << "AttributeEnd\n"
                << "AttributeBegin\n"
                << "  Material \"none\"\n"
                << "  MediumInterface \"glassFog\" \"fog\"\n"
                << "  Shape \"trianglemesh\" \"point P\" [0 0 2 1 0 2 0 1 2] \"integer indices\" "
                   "[0 1 2]\n"
                << "AttributeEnd\n"
                << "WorldEnd\n";
        }
        SceneData sc;
        TEST_ASSERT(LoadPbrtScene(pbrtPath, &sc), "LoadPbrtScene MediumInterface failed");
        TEST_ASSERT(sc.media.size() == 2u, "Expected 2 media from PBRT MakeNamedMedium");
        TEST_ASSERT(sc.cameraMediumId == 0,
                    "Pre-WorldBegin MediumInterface must set cameraMediumId");
        TEST_ASSERT(sc.media[0].priority == 5u && sc.media[1].priority == 20u,
                    "MakeNamedMedium integer priority mismatch");
        TEST_ASSERT(sc.media[0].isMeshBounded == 1u && sc.media[1].isMeshBounded == 1u,
                    "MediumInterface-referenced media must set isMeshBounded=1");
        TEST_ASSERT(sc.mesh.shading.size() == 3u, "Expected 3 triangles");

        uint32_t m0 = sc.mesh.shading[0].matId;
        uint32_t m1 = sc.mesh.shading[1].matId;
        uint32_t m2 = sc.mesh.shading[2].matId;
        TEST_ASSERT(m0 != m1,
                    "Distinct MediumInterface pairs must produce distinct material clones");
        TEST_ASSERT(
            static_cast<MaterialType>(sc.materials[m0].type) == MaterialType::kInterface &&
                static_cast<MaterialType>(sc.materials[m1].type) == MaterialType::kInterface &&
                static_cast<MaterialType>(sc.materials[m2].type) == MaterialType::kInterface,
            "Expected MaterialType::kInterface for interface and Material \"none\" shapes");
        TEST_ASSERT(m0 < sc.materialExt.size() && m1 < sc.materialExt.size() &&
                        m2 < sc.materialExt.size(),
                    "Interface material clones must populate materialExt");
        TEST_ASSERT(sc.materialExt[m0].insideMediumId == 1 &&
                        sc.materialExt[m0].outsideMediumId == 0,
                    "First shape MediumInterface inside/outside IDs mismatch");
        TEST_ASSERT(sc.materialExt[m1].insideMediumId == 1 &&
                        sc.materialExt[m1].outsideMediumId == -1,
                    "Second shape MediumInterface inside/outside IDs mismatch");
        TEST_ASSERT(sc.materialExt[m2].insideMediumId == 1 &&
                        sc.materialExt[m2].outsideMediumId == 0,
                    "Material \"none\" MediumInterface inside/outside IDs mismatch");

        // Verify AppendSceneFromFile remaps inside/outside medium IDs and preserves cameraMediumId
        SceneData combined;
        combined.media.push_back(
            MakeMeshBoundedHomogeneousMedium(Vec3f(0.01f), Vec3f(0.0f), 0.0f, Vec3f(0.0f), 1u));
        TEST_ASSERT(AppendSceneFromFile(pbrtPath, &combined),
                    "AppendSceneFromFile on PBRT MediumInterface failed");
        TEST_ASSERT(combined.cameraMediumId == 1,
                    "AppendSceneFromFile must offset cameraMediumId by medOffset");
        uint32_t cm0 = combined.mesh.shading[0].matId;
        TEST_ASSERT(combined.materialExt[cm0].insideMediumId == 2 &&
                        combined.materialExt[cm0].outsideMediumId == 1,
                    "AppendSceneFromFile must remap insideMediumId/outsideMediumId by medOffset");
    }

    // 8. OpenVDB NO_MASK_AND_MINUS_BG (metadata == 1) leaf decoding without stream desync
    {
        HostVolumeGrid src;
        src.nx = 8u;
        src.ny = 8u;
        src.nz = 8u;
        src.bMin = Point3f(0.0f, 0.0f, 0.0f);
        src.bMax = Point3f(1.0f, 1.0f, 1.0f);
        src.density.assign(512u, 0.0f);
        // Active voxels at (0,0,0) -> bit 0 and (2,1,0) -> bit (2<<6)|(1<<3)|0 = 136
        src.density[0] = 3.5f;
        src.density[1u * 8u + 2u] = 7.25f;

        std::string vdbPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_minus_bg.vdb";
        TempFileGuard vdbGuard(vdbPath);
        TEST_ASSERT(SaveVdbFile(vdbPath, src, false), "SaveVdbFile for metadata=1 test failed");

        std::vector<uint8_t> bytes;
        {
            std::ifstream ifs(vdbPath, std::ios::binary | std::ios::ate);
            TEST_ASSERT(ifs.is_open(), "Failed to reopen VDB file for metadata=1 patch");
            std::streamsize sz = ifs.tellg();
            ifs.seekg(0);
            bytes.resize(static_cast<size_t>(sz));
            ifs.read(reinterpret_cast<char*>(bytes.data()), sz);
        }
        // Locate gridPos/blockPos/endPos offsets right after grid header strings
        size_t pos = 8u + 4u + 4u + 4u + 1u + 36u + 4u + 4u;
        for (int s = 0; s < 3; ++s) {
            uint32_t len = 0u;
            std::memcpy(&len, bytes.data() + pos, 4u);
            pos += 4u + len;
        }
        int64_t gridPos = 0;
        int64_t blockPos = 0;
        std::memcpy(&gridPos, bytes.data() + pos + 0u, 8u);
        std::memcpy(&blockPos, bytes.data() + pos + 8u, 8u);

        // Enable ACTIVE_MASK compression and rewrite the single leaf to metadata == 1
        // (NO_MASK_AND_MINUS_BG: zero inactive bytes before the 2 active floats)
        uint32_t compMask = 0x2u;
        std::memcpy(bytes.data() + static_cast<size_t>(gridPos), &compMask, 4u);
        const size_t leafMetaOff = static_cast<size_t>(blockPos) + 64u;
        TEST_ASSERT(leafMetaOff < bytes.size() && bytes[leafMetaOff] == 6u,
                    "Unexpected VDB leaf metadata byte offset");
        bytes[leafMetaOff] = 1u;
        bytes.resize(leafMetaOff + 1u + 2u * sizeof(float));
        const float activeVals[2] = {3.5f, 7.25f};
        std::memcpy(bytes.data() + leafMetaOff + 1u, activeVals, sizeof(activeVals));
        int64_t newEndPos = static_cast<int64_t>(bytes.size());
        std::memcpy(bytes.data() + pos + 16u, &newEndPos, 8u);
        {
            std::ofstream ofs(vdbPath, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
        }

        HostVolumeGrid decoded;
        TEST_ASSERT(LoadVolumeFile(vdbPath, &decoded),
                    "LoadVolumeFile failed on OpenVDB NO_MASK_AND_MINUS_BG (metadata == 1)");
        TEST_ASSERT(decoded.density.size() == decoded.nx * decoded.ny * decoded.nz &&
                        !decoded.density.empty(),
                    "Decoded metadata=1 VDB density grid empty");
        float maxVal = 0.0f;
        int count35 = 0;
        int count725 = 0;
        for (float v : decoded.density) {
            if (v > maxVal) maxVal = v;
            if (fabsf(v - 3.5f) < 1e-4f) ++count35;
            if (fabsf(v - 7.25f) < 1e-4f) ++count725;
        }
        TEST_ASSERT(fabsf(maxVal - 7.25f) < 1e-4f && count35 >= 1 && count725 >= 1,
                    "OpenVDB metadata=1 leaf decoded corrupted active voxel values");
    }

    std::printf("[PASS] TestP24MediumStackAndInterfaceHost (7-deep, 32-bit, refCount, tie-break, "
                "etaI, PBRT MediumInterface)\n");
    return true;
}

bool TestP24PhasePlanckAndEquiangularHost() {
    using namespace pbrt;

    // 1. All 5 phase functions: MC sphere normalization, SamplePhase PDF == EvalPhase, mean cosine
    const Vec3f wo = Normalize(Vec3f(0.31f, -0.68f, 0.665f));
    struct PhaseCase {
        const char* name;
        PhaseParams params;
        float minMeanMu;
        float maxMeanMu;
    };
    const PhaseCase cases[5] = {
        {"HG",
         PhaseParams{static_cast<uint32_t>(PhaseFunctionType::kHenyeyGreenstein), 0.65f, 0.0f, 0.0f,
                     1.0f},
         0.635f, 0.665f},
        {"DualHG",
         PhaseParams{static_cast<uint32_t>(PhaseFunctionType::kDualHenyeyGreenstein), 0.75f, -0.35f,
                     0.30f, 1.0f},
         0.405f, 0.435f},
        {"Rayleigh",
         PhaseParams{static_cast<uint32_t>(PhaseFunctionType::kRayleigh), 0.0f, 0.0f, 0.0f, 1.0f},
         -0.015f, 0.015f},
        {"Mie10um",
         PhaseParams{static_cast<uint32_t>(PhaseFunctionType::kMie), 0.0f, 0.0f, 0.0f, 10.0f},
         0.78f, 0.92f},
        {"HGDraine",
         PhaseParams{static_cast<uint32_t>(PhaseFunctionType::kHgDraine), 0.55f, 0.72f, 0.60f,
                     2.5f},
         0.55f, 0.78f},
    };

    float maxNormErr = 0.0f;
    float maxPdfErr = 0.0f;
    float maxMeanCosErr = 0.0f;
    constexpr int kThetaBins = 4096;
    constexpr int kSampleChecks = 2048;
    Frame woFrame = Frame::FromZ(wo);
    for (int ci = 0; ci < 5; ++ci) {
        const PhaseParams& p = cases[ci].params;
        double pdfInt = 0.0;
        double muInt = 0.0;
        const double dTheta = static_cast<double>(kPi) / static_cast<double>(kThetaBins);
        for (int i = 0; i < kThetaBins; ++i) {
            double theta = (static_cast<double>(i) + 0.5) * dTheta;
            float cosT = static_cast<float>(cos(theta));
            float sinT = static_cast<float>(sin(theta));
            float phi =
                2.0f * kPi *
                SobolSample1D(static_cast<uint32_t>(i), 0u, 101u + static_cast<uint32_t>(ci));
            Vec3f wi = Normalize(woFrame.ToWorld(Vec3f(sinT * cosf(phi), sinT * sinf(phi), -cosT)));
            float pv = EvalPhase(p, wo, wi);
            TEST_ASSERT(isfinite(pv) && pv >= 0.0f, "EvalPhase returned non-finite or negative");
            double w = 2.0 * static_cast<double>(kPi) * static_cast<double>(sinT) * dTheta;
            pdfInt += static_cast<double>(pv) * w;
            muInt += static_cast<double>(pv) * static_cast<double>(cosT) * w;
        }
        float normErr = fabsf(static_cast<float>(pdfInt) - 1.0f);
        maxNormErr = std::max(maxNormErr, normErr);
        TEST_ASSERT(normErr < 0.005f, "Phase function sphere integral deviated from 1.0");

        double sampledMuSum = 0.0;
        for (int i = 0; i < kSampleChecks; ++i) {
            Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 2u, 202u + static_cast<uint32_t>(ci));
            Vec3f wi(0.0f);
            float samplePdf = 0.0f;
            SamplePhase(p, wo, u, &wi, &samplePdf);
            TEST_ASSERT(IsFinite(wi) && fabsf(Length(wi) - 1.0f) < 1e-4f,
                        "SamplePhase returned non-unit direction");
            float evalPdf = EvalPhase(p, wo, wi);
            float pdfErr = fabsf(samplePdf - evalPdf) / fmaxf(1.0f, evalPdf);
            maxPdfErr = std::max(maxPdfErr, pdfErr);
            TEST_ASSERT(pdfErr < 1e-4f, "SamplePhase PDF did not match EvalPhase");
            sampledMuSum += static_cast<double>(Clamp(-Dot(wo, wi), -1.0f, 1.0f));
        }
        float sampledMu = static_cast<float>(sampledMuSum / static_cast<double>(kSampleChecks));
        float meanCosErr = fabsf(sampledMu - static_cast<float>(muInt));
        maxMeanCosErr = std::max(maxMeanCosErr, meanCosErr);
        TEST_ASSERT(meanCosErr < 0.025f && sampledMu >= cases[ci].minMeanMu &&
                        sampledMu <= cases[ci].maxMeanMu,
                    "SamplePhase mean cosine deviated from analytic/MC expectation");
    }

    // 2. True physical Planck blackbody: Stefan-Boltzmann ordering, chromaticity, RGB vs 4-lambda
    // HWSS parity
    Vec3f bbCold = BlackbodyPlanckRGB(500.0f);
    Vec3f bb1800 = BlackbodyPlanckRGB(1800.0f);
    Vec3f bb3400 = BlackbodyPlanckRGB(3400.0f);
    Vec3f bb6500 = BlackbodyPlanckRGB(6500.0f);
    TEST_ASSERT(Luminance(bbCold) == 0.0f, "Blackbody below 600K cutoff must be zero");
    TEST_ASSERT(Luminance(bb1800) > 0.0f && Luminance(bb3400) > 50.0f * Luminance(bb1800) &&
                    Luminance(bb6500) > 10.0f * Luminance(bb3400),
                "Planck blackbody luminosity must grow physically with temperature");
    TEST_ASSERT(bb1800.x > bb1800.y && bb1800.y > bb1800.z && bb3400.x > bb3400.z,
                "Warm Planck blackbody chromatic ordering R > G > B failed");
    Vec3f bb5500 = BlackbodyPlanckRGB(5500.0f);
    Vec3f bb10000 = BlackbodyPlanckRGB(10000.0f);
    float ratio5500RG = bb5500.x / fmaxf(1e-6f, bb5500.y);
    float ratio5500BG = bb5500.z / fmaxf(1e-6f, bb5500.y);
    TEST_ASSERT(ratio5500RG > 0.85f && ratio5500RG < 1.15f && ratio5500BG > 0.85f &&
                    ratio5500BG < 1.15f && bb10000.z > bb10000.y && bb10000.y > bb10000.x,
                "5500K neutral white or 10000K blue-shift Planck chromaticity failed");

    const float temps[3] = {1800.0f, 3400.0f, 6500.0f};
    float maxBbSpecRel = 0.0f;
    constexpr int kSpecSamples = 16384;
    for (int ti = 0; ti < 3; ++ti) {
        float tempK = temps[ti];
        Vec3f rgbRef = BlackbodyPlanckRGB(tempK);
        Vec3f specSum(0.0f);
        for (int i = 0; i < kSpecSamples; ++i) {
            float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(kSpecSamples);
            SampledWavelengths sw = SampleHeroWavelengths(u);
            float vals[4];
            for (int c = 0; c < 4; ++c) {
                vals[c] = BlackbodyPlanckSpectral(sw.lambda[c], tempK);
            }
            specSum += SpectralToLinearRGB(vals, sw.lambda, sw.pdf);
        }
        Vec3f rgbSpec = specSum / static_cast<float>(kSpecSamples);
        float relErr =
            fabsf(Luminance(rgbSpec) - Luminance(rgbRef)) / fmaxf(1e-8f, Luminance(rgbRef));
        maxBbSpecRel = std::max(maxBbSpecRel, relErr);
        TEST_ASSERT(relErr < 0.02f, "Planck RGB quadrature disagreed with 4-lambda HWSS > 2%");
    }

    // 3. Equiangular sampling: normalization (finite + unbounded), exact PDF match, >10x variance
    // reduction on 1/r^2 integral
    Point3f eqO(0.0f, 0.0f, 0.0f);
    Vec3f eqD(0.0f, 0.0f, 1.0f);
    const float perpDists[3] = {0.05f, 0.5f, 2.0f};
    float maxEqPdfErr = 0.0f;
    for (int di = 0; di < 3; ++di) {
        Point3f lp(perpDists[di], 0.0f, 4.0f);
        for (int i = 0; i < 512; ++i) {
            float u = (static_cast<float>(i) + 0.5f) / 512.0f;
            float tS = 0.0f;
            float pdfS = 0.0f;
            TEST_ASSERT(SampleEquiangular(eqO, eqD, 0.5f, 12.0f, lp, u, &tS, &pdfS),
                        "SampleEquiangular finite segment failed");
            float pdfE = PdfEquiangular(eqO, eqD, 0.5f, 12.0f, lp, tS);
            float err = fabsf(pdfS - pdfE) / fmaxf(1e-6f, pdfE);
            maxEqPdfErr = std::max(maxEqPdfErr, err);
            TEST_ASSERT(err < 1e-5f, "SampleEquiangular PDF did not match PdfEquiangular");
        }
    }

    // Finite integral of PdfEquiangular == 1.0
    Point3f lpInt(0.35f, 0.0f, 3.0f);
    double eqFiniteInt = 0.0;
    constexpr int kEqQuad = 4096;
    for (int i = 0; i < kEqQuad; ++i) {
        float t = 0.5f + (static_cast<float>(i) + 0.5f) * (11.5f / static_cast<float>(kEqQuad));
        eqFiniteInt += static_cast<double>(PdfEquiangular(eqO, eqD, 0.5f, 12.0f, lpInt, t)) *
                       (11.5 / static_cast<double>(kEqQuad));
    }
    TEST_ASSERT(fabs(eqFiniteInt - 1.0) < 0.01, "Finite PdfEquiangular did not integrate to 1.0");

    // Unbounded semi-infinite [0.2, kInfinity] exact match + 1/r^2 integral unbiasedness
    Point3f lpVar(0.15f, 0.0f, 5.0f);
    double exactInfInt = (0.5 * kPi - atan2(0.2 - 5.0, 0.15)) / 0.15;
    double eqInfEst = 0.0;
    for (int i = 0; i < 4096; ++i) {
        float u = (static_cast<float>(i) + 0.5f) / 4096.0f;
        float tS = 0.0f;
        float pdfS = 0.0f;
        TEST_ASSERT(SampleEquiangular(eqO, eqD, 0.2f, kInfinity, lpVar, u, &tS, &pdfS),
                    "SampleEquiangular semi-infinite segment failed");
        float pdfE = PdfEquiangular(eqO, eqD, 0.2f, kInfinity, lpVar, tS);
        TEST_ASSERT(fabsf(pdfS - pdfE) / fmaxf(1e-6f, pdfE) < 1e-4f,
                    "Semi-infinite PdfEquiangular mismatch");
        Point3f pt = eqO + tS * eqD;
        double r2 = static_cast<double>(LengthSquared(pt - lpVar));
        eqInfEst += (1.0 / r2) / static_cast<double>(pdfS);
    }
    eqInfEst /= 4096.0;
    TEST_ASSERT(fabs(eqInfEst - exactInfInt) / exactInfInt < 0.01,
                "Semi-infinite equiangular 1/r^2 integral deviated from analytic value");

    // Variance reduction comparison on finite [0, 20] 1/r^2 integral with light at D = 0.15
    double exactFinInt = (atan2(20.0 - 5.0, 0.15) - atan2(0.0 - 5.0, 0.15)) / 0.15;
    double unifSum = 0.0, unifSq = 0.0;
    double eqSum = 0.0, eqSq = 0.0;
    constexpr int kVarN = 4096;
    for (int i = 0; i < kVarN; ++i) {
        float u = SobolSample1D(static_cast<uint32_t>(i), 0u, 777u);
        float tU = u * 20.0f;
        double fU = 20.0 / static_cast<double>(LengthSquared((eqO + tU * eqD) - lpVar));
        unifSum += fU;
        unifSq += fU * fU;

        float tE = 0.0f, pdfE = 0.0f;
        TEST_ASSERT(SampleEquiangular(eqO, eqD, 0.0f, 20.0f, lpVar, u, &tE, &pdfE),
                    "SampleEquiangular variance check failed");
        double fE = (1.0 / static_cast<double>(LengthSquared((eqO + tE * eqD) - lpVar))) /
                    static_cast<double>(pdfE);
        eqSum += fE;
        eqSq += fE * fE;
    }
    double unifMean = unifSum / static_cast<double>(kVarN);
    double eqMean = eqSum / static_cast<double>(kVarN);
    double unifVar = unifSq / static_cast<double>(kVarN) - unifMean * unifMean;
    double eqVar = std::max(1e-12, eqSq / static_cast<double>(kVarN) - eqMean * eqMean);
    double eqVarRatio = unifVar / eqVar;
    TEST_ASSERT(fabs(eqMean - exactFinInt) / exactFinInt < 1e-3 && eqVarRatio > 10.0,
                "Equiangular estimator failed unbiasedness or >10x variance reduction");

    std::printf("[PASS] TestP24PhasePlanckAndEquiangularHost (phaseNormErr=%.4f phasePdfErr=%.2e "
                "phaseCosErr=%.4f bbSpecRel=%.4f eqPdfErr=%.2e eqVarRatio=%.1fx)\n",
                maxNormErr, maxPdfErr, maxMeanCosErr, maxBbSpecRel, maxEqPdfErr, eqVarRatio);
    return true;
}

bool TestP25LensParserFocusAndExitPupilHost() {
    using namespace pbrt;

    const std::string pbrtDat = R"(
# Double Gauss 50mm prescription
# radius  axpos  ior  aperture_diameter  [abbe_vd]
166.4   4.5   1.670   35.0   47.2
448.0   0.5   0       35.0
121.6   5.5   1.670   29.0   47.2
-153.6  3.0   0.0     29.0
0.0     8.0   0       22.0   # aperture stop
240.0   6.0   1.620   30.0   36.4
-176.0  46.0  1.0     30.0
)";
    std::vector<LensElement> datElems;
    TEST_ASSERT(ParsePbrtLensString(pbrtDat, &datElems), "ParsePbrtLensString failed");
    TEST_ASSERT(datElems.size() == 7u, "Expected 7 elements from PBRT .dat");
    TEST_ASSERT(fabsf(datElems[0].curvatureRadiusMm - 166.4f) < 1e-4f &&
                    fabsf(datElems[0].semiDiameterMm - 17.5f) < 1e-4f &&
                    fabsf(datElems[0].abbeVd - 47.2f) < 1e-4f,
                "PBRT .dat front element mismatch");
    TEST_ASSERT(fabsf(datElems[1].ior - 1.0f) < 1e-5f &&
                    fabsf(datElems[4].curvatureRadiusMm) < 1e-5f &&
                    fabsf(datElems[4].semiDiameterMm - 11.0f) < 1e-4f,
                "PBRT .dat air IOR or stop element mismatch");

    const std::string zmxText = R"(
VERS 140124
UNIT MM
SURF 0
  CURV 0.0
  DISZ INFINITY
SURF 1
  CURV 0.0125
  DISZ 6.0
  GLAS N-BK7 0 0 1.5168 64.17
  DIAM 16.0
SURF 2
  CURV -0.008
  DISZ 4.0
  DIAM 16.0
SURF 3
  STOP
  CURV 0.0
  DISZ 5.0
  DIAM 9.0
SURF 4
  CURV 0.01
  DISZ 5.0
  GLAS N-SF11 0 0 1.7847 25.76
  DIAM 15.0
SURF 5
  CURV -0.01
  DISZ 40.0
  DIAM 15.0
SURF 6
  CURV 0.0
  DISZ 0.0
  DIAM 21.6
)";
    std::vector<LensElement> zmxElems;
    int zmxStop = -1;
    TEST_ASSERT(ParseZemaxLensString(zmxText, &zmxElems, &zmxStop), "ParseZemaxLensString failed");
    TEST_ASSERT(zmxElems.size() == 5u && zmxStop == 2,
                "Zemax element count or STOP index mismatch");
    TEST_ASSERT(fabsf(zmxElems[0].curvatureRadiusMm - 80.0f) < 1e-3f &&
                    fabsf(zmxElems[0].ior - 1.5168f) < 1e-4f &&
                    fabsf(zmxElems[0].abbeVd - 64.17f) < 1e-2f &&
                    fabsf(zmxElems[0].semiDiameterMm - 16.0f) < 1e-4f,
                "Zemax front glass element mismatch");
    TEST_ASSERT(fabsf(zmxElems[3].ior - 1.7847f) < 1e-4f &&
                    fabsf(zmxElems[3].abbeVd - 25.76f) < 1e-2f,
                "Zemax flint glass element mismatch");

    CompiledLensSystem lensInf{}, lens5m{}, lens2m{};
    TEST_ASSERT(CompileLensSystem(datElems, 1e6f, 0.0f, 36.0f, 1.5f, &lensInf) &&
                    CompileLensSystem(datElems, 5.0f, 0.0f, 36.0f, 1.5f, &lens5m) &&
                    CompileLensSystem(datElems, 2.0f, 0.0f, 36.0f, 1.5f, &lens2m),
                "Failed to compile Double Gauss at inf/5m/2m");
    TEST_ASSERT(lensInf.cardinal.valid && lensInf.cardinal.effFocalLengthMm > 40.0f &&
                    lensInf.cardinal.effFocalLengthMm < 65.0f,
                "Double Gauss effective focal length out of physical range");
    TEST_ASSERT(lens2m.filmZMm > lens5m.filmZMm && lens5m.filmZMm > lensInf.filmZMm,
                "Focusing closer did not increase rear-element-to-film distance");

    auto measureFocusErrMm = [](const CompiledLensSystem& sys, float targetDistM) -> float {
        GpuCameraResources res = sys.MakeHostResources();
        RealisticRaySample rs =
            GenerateRealisticCameraRay(&res, 0, 0.0f, 0.0f, 0.0f, {0.55f, 0.5f});
        if (!rs.valid) {
            return 1e9f;
        }
        float tObj = (targetDistM - rs.localOrig.z) / rs.localDir.z;
        Point3f pAtObj = rs.localOrig + tObj * rs.localDir;
        return sqrtf(pAtObj.x * pAtObj.x + pAtObj.y * pAtObj.y) * 1000.0f;
    };
    float err2m = measureFocusErrMm(lens2m, 2.0f);
    float err5m = measureFocusErrMm(lens5m, 5.0f);
    TEST_ASSERT(err2m < 0.05f && err5m < 0.05f,
                "Solved focus plane radial convergence error exceeded 0.05 mm");

    CompiledLensSystem zmx3m{};
    TEST_ASSERT(CompileLensSystem(zmxElems, 3.0f, 0.0f, 36.0f, 1.5f, &zmx3m, zmxStop) &&
                    zmx3m.cardinal.valid,
                "Zemax lens compilation or cardinal points failed");
    float errZmx3m = measureFocusErrMm(zmx3m, 3.0f);
    TEST_ASSERT(errZmx3m < 0.05f, "Zemax lens focus error exceeded 0.05 mm");

    CompiledLensSystem apOpen{}, ap8mm{}, ap4mm{};
    TEST_ASSERT(CompileLensSystem(datElems, 2.0f, 0.0f, 36.0f, 1.5f, &apOpen) &&
                    CompileLensSystem(datElems, 2.0f, 0.008f, 36.0f, 1.5f, &ap8mm) &&
                    CompileLensSystem(datElems, 2.0f, 0.004f, 36.0f, 1.5f, &ap4mm),
                "Aperture-scaled lens compilations failed");
    TEST_ASSERT(apOpen.effectiveStopSemiDiamMm > ap8mm.effectiveStopSemiDiamMm &&
                    ap8mm.effectiveStopSemiDiamMm > ap4mm.effectiveStopSemiDiamMm &&
                    fabsf(ap4mm.effectiveStopSemiDiamMm - 4.0f) < 1e-4f,
                "Aperture scaling did not clamp stop semi-diameter monotonically");
    TEST_ASSERT(apOpen.exitPupilArea0 > ap8mm.exitPupilArea0 &&
                    ap8mm.exitPupilArea0 > ap4mm.exitPupilArea0,
                "Exit-pupil zone-0 area did not shrink monotonically with smaller aperture");

    TEST_ASSERT(ap4mm.exitPupils.size() == kExitPupilZones, "Expected 64 exit pupil zones");
    const float rearR = ap4mm.elements.back().semiDiameterMm;
    int falseNegatives = 0;
    int totalPassingDense = 0;
    for (int ri = 0; ri < 8; ++ri) {
        float rFilm = (static_cast<float>(ri) + 0.5f) / 8.0f * ap4mm.halfDiagMm;
        int zIdx = std::clamp(
            static_cast<int>((rFilm / ap4mm.halfDiagMm) * static_cast<float>(kExitPupilZones)), 0,
            static_cast<int>(kExitPupilZones) - 1);
        const GpuExitPupilBound b = ap4mm.exitPupils[static_cast<size_t>(zIdx)];
        for (int ix = 0; ix < 24; ++ix) {
            float px = -rearR + (static_cast<float>(ix) + 0.5f) * (2.0f * rearR / 24.0f);
            for (int iy = 0; iy < 24; ++iy) {
                float py = -rearR + (static_cast<float>(iy) + 0.5f) * (2.0f * rearR / 24.0f);
                if (px * px + py * py > rearR * rearR) continue;
                Point3f ro(rFilm, 0.0f, 0.0f);
                Vec3f rd = Normalize(Point3f(px, py, ap4mm.filmZMm) - ro);
                float zV = ap4mm.filmZMm;
                float curIor = 1.0f;
                bool passed = true;
                for (int idx = static_cast<int>(ap4mm.elements.size()) - 1; idx >= 0; --idx) {
                    const GpuLensElement& e = ap4mm.elements[static_cast<size_t>(idx)];
                    float tH = 0.0f;
                    Normal3f n(0.0f, 0.0f, -1.0f);
                    if (!IntersectLensInterface(ro, rd, zV, e.curvatureRadiusMm, &tH, &n,
                                                e.IsFlat())) {
                        passed = false;
                        break;
                    }
                    Point3f ph = ro + tH * rd;
                    float maxR = ((e.flags & kLensElemFlagStop) != 0u)
                                     ? ap4mm.effectiveStopSemiDiamMm
                                     : e.semiDiameterMm;
                    if (ph.x * ph.x + ph.y * ph.y > maxR * maxR) {
                        passed = false;
                        break;
                    }
                    float nextIor =
                        (idx == 0) ? 1.0f : ap4mm.elements[static_cast<size_t>(idx - 1)].ior;
                    if (fabsf(curIor - nextIor) > 1e-4f) {
                        float eta = curIor / nextIor;
                        float cosI = Clamp(Dot(-rd, n), 0.0f, 1.0f);
                        float sin2T = eta * eta * fmaxf(0.0f, 1.0f - cosI * cosI);
                        if (sin2T >= 1.0f) {
                            passed = false;
                            break;
                        }
                        float cosT = sqrtf(1.0f - sin2T);
                        rd = Normalize(eta * rd + (eta * cosI - cosT) * Vec3f(n.x, n.y, n.z));
                    }
                    ro = ph;
                    curIor = nextIor;
                    if (idx > 0) zV += ap4mm.elements[static_cast<size_t>(idx - 1)].thicknessMm;
                }
                if (passed && rd.z > 0.05f) {
                    ++totalPassingDense;
                    if (px < b.minX || px > b.maxX || py < b.minY || py > b.maxY) {
                        ++falseNegatives;
                    }
                }
            }
        }
    }
    TEST_ASSERT(totalPassingDense > 20 && falseNegatives == 0,
                "Exit-pupil bounds had false-negative misses against dense lens trace");

    GpuCameraResources boundedRes = ap4mm.MakeHostResources();
    GpuCameraResources naiveRes = boundedRes;
    naiveRes.exitPupils = nullptr;
    naiveRes.exitPupilZones = 0u;
    int passBounded = 0;
    int passNaive = 0;
    constexpr int kEffSamples = 512;
    for (int i = 0; i < kEffSamples; ++i) {
        Vec2f u(SobolSample1D(static_cast<uint32_t>(i), 0u, 101u),
                SobolSample1D(static_cast<uint32_t>(i), 1u, 202u));
        if (GenerateRealisticCameraRay(&boundedRes, 0, 0.0f, 10.0f, 0.0f, u).valid) {
            ++passBounded;
        }
        if (GenerateRealisticCameraRay(&naiveRes, 0, 0.0f, 10.0f, 0.0f, u).valid) {
            ++passNaive;
        }
    }
    TEST_ASSERT(
        passBounded > passNaive * 2,
        "Exit-pupil bounding did not substantially improve ray pass efficiency vs naive disk");

    GpuCameraResources openRes = apOpen.MakeHostResources();
    double sumCenterW = 0.0;
    double sumCornerW = 0.0;
    constexpr int kRadSamples = 1024;
    for (int i = 0; i < kRadSamples; ++i) {
        Vec2f u(SobolSample1D(static_cast<uint32_t>(i), 0u, 303u),
                SobolSample1D(static_cast<uint32_t>(i), 1u, 404u));
        RealisticRaySample rc = GenerateRealisticCameraRay(&openRes, 0, 0.0f, 0.0f, 0.0f, u);
        if (rc.valid) {
            sumCenterW += static_cast<double>(rc.weight);
        }
        RealisticRaySample rk = GenerateRealisticCameraRay(&openRes, 0, 0.0f, 16.0f, 10.0f, u);
        if (rk.valid) {
            sumCornerW += static_cast<double>(rk.weight);
        }
    }
    double meanCenterW = sumCenterW / static_cast<double>(kRadSamples);
    double meanCornerW = sumCornerW / static_cast<double>(kRadSamples);
    TEST_ASSERT(meanCenterW > 0.35 && meanCornerW > 0.01 && meanCornerW < 0.90 * meanCenterW,
                "Double-Gauss 50mm natural cos^4*A_exit falloff did not match physical optics");

    std::vector<LensElement> wideRaw;
    CompiledLensSystem wideSys{};
    TEST_ASSERT(LoadLensPresetElements(LensPresetId::kWide22mm, &wideRaw) &&
                    CompileLensSystem(wideRaw, 2.0f, 0.0f, 36.0f, 1.5f, &wideSys),
                "Wide 22mm lens compilation failed");
    GpuCameraResources wideRes = wideSys.MakeHostResources();
    double wideCenterW = 0.0, wideCornerW = 0.0;
    for (int i = 0; i < kRadSamples; ++i) {
        Vec2f u(SobolSample1D(static_cast<uint32_t>(i), 0u, 505u),
                SobolSample1D(static_cast<uint32_t>(i), 1u, 606u));
        RealisticRaySample rc = GenerateRealisticCameraRay(&wideRes, 0, 0.0f, 0.0f, 0.0f, u);
        if (rc.valid) wideCenterW += static_cast<double>(rc.weight);
        RealisticRaySample rk = GenerateRealisticCameraRay(&wideRes, 0, 0.0f, 16.0f, 10.0f, u);
        if (rk.valid) wideCornerW += static_cast<double>(rk.weight);
    }
    wideCenterW /= static_cast<double>(kRadSamples);
    wideCornerW /= static_cast<double>(kRadSamples);
    TEST_ASSERT(wideCenterW > 0.25 && wideCornerW < 0.65 * wideCenterW,
                "Wide 22mm natural cos^4*A_exit falloff was not steeper than 50mm");

    {
        const char* kMinMesh = "WorldBegin\n"
                               "Shape \"trianglemesh\" \"point P\" [ 0 0 0  1 0 0  0 1 0 ] "
                               "\"integer indices\" [ 0 1 2 ]\n"
                               "WorldEnd\n";
        TempFileGuard tmpReal("test_p25_cam_real.pbrt");
        {
            std::ofstream ofs(tmpReal.path);
            ofs << "Film \"rgb\" \"integer xresolution\" [640] \"integer yresolution\" [480]\n"
                << "LookAt 0 1 4  0 1 0  0 1 0\n"
                << "Camera \"realistic\" \"string lensfile\" [\"double_gauss_50mm\"] "
                << "\"float aperturediameter\" [10.0] \"float focusdistance\" [2.5] "
                << "\"float sensorwidth\" [24.0] \"float shiftx\" [0.15] \"float tilty\" [12.0] "
                << "\"float k1\" [-0.1] \"float catseye\" [0.4]\n"
                << kMinMesh;
        }
        SceneData sdReal;
        TEST_ASSERT(LoadPbrtScene(tmpReal.path, &sdReal), "LoadPbrtScene realistic failed");
        TEST_ASSERT(
            sdReal.defaultCamera.type == CameraType::kRealistic &&
                sdReal.defaultCamera.lensPresetId == 1u &&
                fabsf(sdReal.defaultCamera.lensRadius - 0.005f) < 1e-6f &&
                fabsf(sdReal.defaultCamera.focalDistance - 2.5f) < 1e-4f &&
                fabsf(sdReal.defaultCamera.sensorWidthMm - 24.0f) < 1e-4f &&
                fabsf(sdReal.defaultCamera.shiftX - 0.15f) < 1e-4f &&
                fabsf(sdReal.defaultCamera.tiltYDeg - 12.0f) < 1e-4f &&
                fabsf(sdReal.defaultCamera.radialK1 - (-0.1f)) < 1e-4f &&
                fabsf(sdReal.defaultCamera.catsEyeStrength - 0.4f) < 1e-4f,
            "PBRT realistic camera parameters or mm->m aperturediameter conversion mismatch");

        TempFileGuard tmpFish("test_p25_cam_fish.pbrt");
        {
            std::ofstream ofs(tmpFish.path);
            ofs << "Camera \"fisheye\" \"float fov\" [210.0]\n" << kMinMesh;
        }
        SceneData sdFish;
        TEST_ASSERT(LoadPbrtScene(tmpFish.path, &sdFish) &&
                        sdFish.defaultCamera.type == CameraType::kFisheye &&
                        fabsf(sdFish.defaultCamera.fisheyeFovDeg - 210.0f) < 1e-4f,
                    "PBRT fisheye camera parsing failed");

        TempFileGuard tmpOds("test_p25_cam_ods.pbrt");
        {
            std::ofstream ofs(tmpOds.path);
            ofs << "Camera \"spherical\" \"float interoculardistance\" [0.072]\n" << kMinMesh;
        }
        SceneData sdOds;
        TEST_ASSERT(LoadPbrtScene(tmpOds.path, &sdOds) &&
                        sdOds.defaultCamera.type == CameraType::kSphericalStereo &&
                        fabsf(sdOds.defaultCamera.interocularDist - 0.072f) < 1e-5f,
                    "PBRT spherical stereo (ODS) camera parsing failed");

        // Verify unified ApplyCameraCliOverrides semantics:
        // 1) lensPresetId clears lensFile and forces kRealistic
        // 2) shutterTime populates [0, shutterTime] when explicit open/close are absent
        // 3) explicit shutterOpen/shutterClose take precedence over shutterTime
        CameraParams camOv{};
        camOv.lensFile = "custom.zmx";
        camOv.lensPresetId = 0u;
        camOv.type = CameraType::kPerspective;
        CameraCliOverrides cliOv1{};
        cliOv1.lensPresetId = 1u;
        cliOv1.shutterTime = 0.25f;
        cliOv1.shiftX = 0.1f;
        ApplyCameraCliOverrides(cliOv1, &camOv);
        TEST_ASSERT(camOv.lensFile.empty() && camOv.lensPresetId == 1u &&
                        camOv.type == CameraType::kRealistic && fabsf(camOv.shutterOpen) < 1e-6f &&
                        fabsf(camOv.shutterClose - 0.25f) < 1e-6f &&
                        fabsf(camOv.shiftX - 0.1f) < 1e-6f,
                    "ApplyCameraCliOverrides lensPresetId/shutterTime semantics failed");

        CameraCliOverrides cliOv2{};
        cliOv2.shutterTime = 0.5f;
        cliOv2.hasShutterOpen = true;
        cliOv2.shutterOpen = 0.1f;
        cliOv2.hasShutterClose = true;
        cliOv2.shutterClose = 0.35f;
        ApplyCameraCliOverrides(cliOv2, &camOv);
        TEST_ASSERT(fabsf(camOv.shutterOpen - 0.1f) < 1e-6f &&
                        fabsf(camOv.shutterClose - 0.35f) < 1e-6f,
                    "ApplyCameraCliOverrides shutterOpen/shutterClose precedence failed");
    }

    std::printf("[PASS] TestP25LensParserFocusAndExitPupilHost (efl=%.2fmm err2m=%.4fmm "
                "err5m=%.4fmm errZmx=%.4fmm falseNeg=%d eff=%d/%d centerW=%.3f cornerW=%.3f)\n",
                lensInf.cardinal.effFocalLengthMm, err2m, err5m, errZmx3m, falseNegatives,
                passBounded, passNaive, meanCenterW, meanCornerW);
    return true;
}

bool TestP25SlerpMotionAndStbvhHost() {
    auto maxMat3x4Err = [](const float a[12], const float b[12]) -> float {
        float mx = 0.0f;
        for (int i = 0; i < 12; ++i) {
            mx = std::max(mx, fabsf(a[i] - b[i]));
        }
        return mx;
    };
    auto det3x4 = [](const float m[12]) -> float {
        return m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) +
               m[2] * (m[4] * m[9] - m[5] * m[8]);
    };

    Mat4f mRigid = Mat4f::Translate(Vec3f(1.5f, -2.25f, 3.75f)) *
                   Mat4f::Rotate(127.0f, Vec3f(1.0f, 2.0f, -0.5f));
    Mat4f mScale = Mat4f::Translate(Vec3f(-0.8f, 0.4f, 1.2f)) *
                   Mat4f::Rotate(53.0f, Vec3f(0.0f, 1.0f, 0.0f)) *
                   Mat4f::Scale(Vec3f(2.5f, 0.4f, 1.7f));
    Mat4f mShear = Mat4f::Identity();
    mShear(0, 0) = 1.4f;
    mShear(0, 1) = 0.35f;
    mShear(0, 2) = -0.20f;
    mShear(0, 3) = 2.0f;
    mShear(1, 0) = -0.15f;
    mShear(1, 1) = 0.9f;
    mShear(1, 2) = 0.45f;
    mShear(1, 3) = -1.0f;
    mShear(2, 0) = 0.25f;
    mShear(2, 1) = -0.30f;
    mShear(2, 2) = 1.2f;
    mShear(2, 3) = 0.5f;
    Mat4f mReflect = Mat4f::Translate(Vec3f(0.3f, 0.6f, -0.9f)) *
                     Mat4f::Rotate(40.0f, Vec3f(0.0f, 0.0f, 1.0f)) *
                     Mat4f::Scale(Vec3f(-1.5f, 0.8f, 1.2f));

    const Mat4f cases[4] = {mRigid, mScale, mShear, mReflect};
    float maxRoundTripErr = 0.0f;
    for (int ci = 0; ci < 4; ++ci) {
        GpuDecomposedTransform d = DecomposeAffine3x4ToSRT(cases[ci].m.data(), 0.25f);
        float rot[9];
        Quaternion{d.qx, d.qy, d.qz, d.qw}.ToMat3x3(rot);
        float rotDet = rot[0] * (rot[4] * rot[8] - rot[5] * rot[7]) -
                       rot[1] * (rot[3] * rot[8] - rot[5] * rot[6]) +
                       rot[2] * (rot[3] * rot[7] - rot[4] * rot[6]);
        TEST_ASSERT(fabsf(rotDet - 1.0f) < 1e-5f,
                    "Decomposed rotation matrix must always be proper SO(3) with det = +1");
        if (ci == 3) {
            TEST_ASSERT(d.sz < 0.0f,
                        "Negative-determinant reflection must be absorbed into S_upper.sz");
        }
        float recomposed[12];
        ComposeSRTToAffine3x4(d, recomposed);
        float err = maxMat3x4Err(cases[ci].m.data(), recomposed);
        maxRoundTripErr = std::max(maxRoundTripErr, err);
        TEST_ASSERT(err < 1e-5f, "SRT decompose/recompose round-trip error exceeded 1e-5");
    }

    Mat4f r0 = Mat4f::Identity();
    Mat4f r1 = Mat4f::Rotate(150.0f, Vec3f(0.0f, 0.0f, 1.0f));
    GpuDecomposedTransform d0 = DecomposeAffine3x4ToSRT(r0.m.data(), 0.0f);
    GpuDecomposedTransform d1 = DecomposeAffine3x4ToSRT(r1.m.data(), 1.0f);
    float maxDetErr = 0.0f;
    float maxLenErr = 0.0f;
    for (int i = 0; i <= 20; ++i) {
        float t = static_cast<float>(i) / 20.0f;
        float mOut[12];
        InterpolateSRT(d0, d1, t, mOut);
        maxDetErr = std::max(maxDetErr, fabsf(det3x4(mOut) - 1.0f));
        Vec3f vRot = TransformVector3x4(mOut, Vec3f(1.0f, 0.0f, 0.0f));
        maxLenErr = std::max(maxLenErr, fabsf(Length(vRot) - 1.0f));
        float expectedRad = Radians(150.0f * t);
        TEST_ASSERT(fabsf(vRot.x - cosf(expectedRad)) < 1e-5f &&
                        fabsf(vRot.y - sinf(expectedRad)) < 1e-5f && fabsf(vRot.z) < 1e-5f,
                    "150 deg SLERP rotated vector deviated from exact circular arc");
    }
    TEST_ASSERT(maxDetErr < 1e-5f && maxLenErr < 1e-5f,
                "150 deg rigid SLERP suffered determinant or length shrinkage");

    std::vector<Mat4f> curvedMats = {
        Mat4f::Translate(Vec3f(0.0f, 0.0f, 0.0f)),
        Mat4f::Translate(Vec3f(1.0f, 2.0f, 0.0f)) * Mat4f::Rotate(60.0f, Vec3f(0.0f, 0.0f, 1.0f)),
        Mat4f::Translate(Vec3f(2.0f, 0.0f, 0.0f)) * Mat4f::Rotate(120.0f, Vec3f(0.0f, 0.0f, 1.0f)),
    };
    AnimatedTransform curved = AnimatedTransform::FromMatrices(curvedMats, 0.25f, 0.75f);
    Mat4f mAtStart = curved.Evaluate(0.25f);
    Mat4f mAtMid = curved.Evaluate(0.50f);
    Mat4f mAtEnd = curved.Evaluate(0.75f);
    Mat4f mBefore = curved.Evaluate(0.0f);
    Mat4f mAfter = curved.Evaluate(1.0f);
    Mat4f mQuarter = curved.Evaluate(0.375f);
    TEST_ASSERT(
        maxMat3x4Err(mAtStart.m.data(), curvedMats[0].m.data()) < 1e-5f &&
            maxMat3x4Err(mAtMid.m.data(), curvedMats[1].m.data()) < 1e-5f &&
            maxMat3x4Err(mAtEnd.m.data(), curvedMats[2].m.data()) < 1e-5f,
        "3-keyframe AnimatedTransform did not hit exact keyframe poses at [0.25,0.50,0.75]");
    TEST_ASSERT(maxMat3x4Err(mBefore.m.data(), curvedMats[0].m.data()) < 1e-5f &&
                    maxMat3x4Err(mAfter.m.data(), curvedMats[2].m.data()) < 1e-5f,
                "AnimatedTransform failed to clamp outside [0.25, 0.75]");
    Point3f pQuarter = mQuarter.TransformPoint(Point3f(0.0f, 0.0f, 0.0f));
    TEST_ASSERT(fabsf(pQuarter.x - 0.5f) < 1e-5f && fabsf(pQuarter.y - 1.0f) < 1e-5f,
                "3-keyframe midpoint at t=0.375 translation mismatch");

    auto decodeNodeSurfaceArea = [](const CWBVHNode& node) -> float {
        auto decodeScale = [](uint8_t e) -> float {
            return BitsToFloat(static_cast<uint32_t>(e) << 23u);
        };
        float sx = decodeScale(node.e[0]);
        float sy = decodeScale(node.e[1]);
        float sz = decodeScale(node.e[2]);
        Bounds3f b;
        for (int s = 0; s < 8; ++s) {
            if (node.meta[s] == 0) continue;
            Point3f lo(node.pMin[0] + static_cast<float>(node.qloX[s]) * sx,
                       node.pMin[1] + static_cast<float>(node.qloY[s]) * sy,
                       node.pMin[2] + static_cast<float>(node.qloZ[s]) * sz);
            Point3f hi(node.pMin[0] + static_cast<float>(node.qhiX[s]) * sx,
                       node.pMin[1] + static_cast<float>(node.qhiY[s]) * sy,
                       node.pMin[2] + static_cast<float>(node.qhiZ[s]) * sz);
            b.Expand(lo);
            b.Expand(hi);
        }
        Vec3f d = b.Diagonal();
        return 2.0f * (d.x * d.y + d.y * d.z + d.z * d.x);
    };

    SceneData fastFlat;
    fastFlat.materials.push_back(MakeMatteMaterial(Vec3f(0.8f)));
    AddBox(fastFlat, Point3f(-0.25f, -0.25f, -0.25f), Point3f(0.25f, 0.25f, 0.25f), Point3f(0.0f),
           0.0f, 0u);
    std::vector<TriGeomMotion> fastTriMot(fastFlat.mesh.geom.size());
    for (TriGeomMotion& tm : fastTriMot) {
        tm.dv0 = Vec3f(12.0f, 0.0f, 0.0f);
        tm.dv1 = Vec3f(12.0f, 0.0f, 0.0f);
        tm.dv2 = Vec3f(12.0f, 0.0f, 0.0f);
    }
    FlatMotionBuildDesc flatNoSplit{};
    flatNoSplit.triMotion = &fastTriMot;
    flatNoSplit.allowTemporalSplits = false;
    CWBVHData flatSingle = BuildCWBVH8FromEmbreeMotion(fastFlat.mesh, flatNoSplit);

    FlatMotionBuildDesc flatSplit{};
    flatSplit.triMotion = &fastTriMot;
    flatSplit.allowTemporalSplits = true;
    CWBVHData flatStbvh = BuildCWBVH8FromEmbreeMotion(fastFlat.mesh, flatSplit);

    TEST_ASSERT(flatSingle.temporalBinCount == 1u && flatStbvh.temporalBinCount > 1u,
                "STBVH flat temporal split did not activate on fast-moving mesh");
    float flatSingleArea = decodeNodeSurfaceArea(flatSingle.nodes[0]);
    float flatAvgBinArea = 0.0f;
    for (uint32_t b = 0u; b < flatStbvh.temporalBinCount; ++b) {
        flatAvgBinArea += decodeNodeSurfaceArea(flatStbvh.nodes[flatStbvh.temporalRootNodes[b]]);
    }
    flatAvgBinArea /= static_cast<float>(flatStbvh.temporalBinCount);
    float flatAreaRatio = flatAvgBinArea / std::max(1e-6f, flatSingleArea);
    TEST_ASSERT(flatAreaRatio < 0.6f,
                "STBVH flat average per-bin root AABB area was not < 0.6x single-slab union");

    std::vector<HostTriangleMesh> blasList = {fastFlat.mesh};
    std::vector<HostInstanceDesc> insts = {
        HostInstanceDesc{0u, Mat4f::Translate(Vec3f(-6.0f, 0.0f, 0.0f))},
    };
    std::vector<Mat4f> instEnds = {Mat4f::Translate(Vec3f(6.0f, 0.0f, 0.0f))};
    HostTriangleMesh emptyStatic;
    TwoLevelMotionBuildDesc tlNoSplit{};
    tlNoSplit.instanceEndTransforms = &instEnds;
    tlNoSplit.allowTemporalSplits = false;
    TwoLevelCWBVHData tlSingle =
        BuildTwoLevelCWBVH8FromEmbreeMotion(emptyStatic, blasList, insts, tlNoSplit);

    TwoLevelMotionBuildDesc tlSplit{};
    tlSplit.instanceEndTransforms = &instEnds;
    tlSplit.allowTemporalSplits = true;
    TwoLevelCWBVHData tlStbvh =
        BuildTwoLevelCWBVH8FromEmbreeMotion(emptyStatic, blasList, insts, tlSplit);

    TEST_ASSERT(tlSingle.temporalBinCount == 1u && tlStbvh.temporalBinCount > 1u,
                "STBVH TLAS temporal split did not activate on fast-moving instance");
    float tlSingleArea = decodeNodeSurfaceArea(tlSingle.tlasNodes[0]);
    float tlAvgBinArea = 0.0f;
    for (uint32_t b = 0u; b < tlStbvh.temporalBinCount; ++b) {
        tlAvgBinArea += decodeNodeSurfaceArea(tlStbvh.tlasNodes[tlStbvh.temporalRootNodes[b]]);
    }
    tlAvgBinArea /= static_cast<float>(tlStbvh.temporalBinCount);
    float tlAreaRatio = tlAvgBinArea / std::max(1e-6f, tlSingleArea);
    TEST_ASSERT(tlAreaRatio < 0.6f,
                "STBVH TLAS average per-bin root AABB area was not < 0.6x single-slab union");

    {
        TempFileGuard tmpShutter("test_p25_shutter.pbrt");
        {
            std::ofstream ofs(tmpShutter.path);
            ofs << "ActiveTransform StartTime\n"
                << "LookAt 0 1 4  0 1 0  0 1 0\n"
                << "ActiveTransform EndTime\n"
                << "LookAt 1 1 4  0 1 0  0 1 0\n"
                << "ActiveTransform All\n"
                << "Camera \"perspective\" \"float fov\" [45] \"float shutteropen\" [0.2] "
                << "\"float shutterclose\" [0.8]\n"
                << "WorldBegin\n"
                << "Shape \"trianglemesh\" \"point P\" [ 0 0 0  1 0 0  0 1 0 ] "
                << "\"integer indices\" [ 0 1 2 ]\n"
                << "WorldEnd\n";
        }
        SceneData sd;
        TEST_ASSERT(LoadPbrtScene(tmpShutter.path, &sd), "LoadPbrtScene shutter test failed");
        TEST_ASSERT(sd.defaultCamera.hasEndPose &&
                        fabsf(sd.defaultCamera.shutterOpen - 0.2f) < 1e-6f &&
                        fabsf(sd.defaultCamera.shutterClose - 0.8f) < 1e-6f,
                    "PBRT loader failed to preserve explicit shutteropen/shutterclose");
        Vec3f startDir = Normalize(sd.defaultCamera.lookAt - sd.defaultCamera.position);
        Vec3f endDir = Normalize(sd.defaultCamera.endLookAt - sd.defaultCamera.endPosition);
        Vec3f expStartDir = Normalize(Point3f(0.0f, 1.0f, 0.0f) - Point3f(0.0f, 1.0f, 4.0f));
        Vec3f expEndDir = Normalize(Point3f(0.0f, 1.0f, 0.0f) - Point3f(1.0f, 1.0f, 4.0f));
        TEST_ASSERT(Length(sd.defaultCamera.position - Point3f(0.0f, 1.0f, 4.0f)) < 1e-4f &&
                        Length(sd.defaultCamera.endPosition - Point3f(1.0f, 1.0f, 4.0f)) < 1e-4f &&
                        Dot(startDir, expStartDir) > 0.9999f && Dot(endDir, expEndDir) > 0.9999f,
                    "ActiveTransform StartTime/EndTime LookAt camera start/end poses mismatch");
    }

    std::printf("[PASS] TestP25SlerpMotionAndStbvhHost (rtErr=%.2e detErr=%.2e lenErr=%.2e "
                "flatBins=%u ratio=%.3f tlBins=%u ratio=%.3f)\n",
                maxRoundTripErr, maxDetErr, maxLenErr, flatStbvh.temporalBinCount, flatAreaRatio,
                tlStbvh.temporalBinCount, tlAreaRatio);
    return true;
}

bool TestP25RayDifferentialsHost() {
    using namespace pbrt;

    {
        Point3f v0(-2.0f, 0.0f, 0.0f);
        Point3f v1(2.0f, 0.0f, 0.0f);
        Point3f v2(2.0f, 0.0f, -10.0f);
        Vec2f uv0(0.0f, 0.0f);
        Vec2f uv1(4.0f, 0.0f);
        Vec2f uv2(4.0f, 5.0f);
        Vec3f dpdu(0.0f);
        Vec3f dpdv(0.0f);
        TEST_ASSERT(ComputeTriangleSurfacePartials(v0, v1, v2, uv0, uv1, uv2, &dpdu, &dpdv),
                    "ComputeTriangleSurfacePartials failed on valid ground triangle");
        TEST_ASSERT(Length(dpdu - Vec3f(1.0f, 0.0f, 0.0f)) < 1e-5f &&
                        Length(dpdv - Vec3f(0.0f, 0.0f, -2.0f)) < 1e-5f,
                    "ComputeTriangleSurfacePartials did not preserve unnormalized world/UV scale");

        Vec3f degU(0.0f);
        Vec3f degV(0.0f);
        TEST_ASSERT(!ComputeTriangleSurfacePartials(v0, v1, v2, Vec2f(0.5f, 0.5f),
                                                    Vec2f(0.5f, 0.5f), Vec2f(0.5f, 0.5f), &degU,
                                                    &degV),
                    "ComputeTriangleSurfacePartials must reject degenerate UVs");
    }

    float anisoRatio = 0.0f;
    float grazingGradErr = 0.0f;
    {
        Point3f camPos(0.0f, 0.30f, 0.0f);
        Point3f hitP(0.0f, 0.0f, -2.0f);
        Vec3f camFwd = Normalize(hitP - camPos);
        Vec3f camRight = Normalize(Cross(camFwd, Vec3f(0.0f, 1.0f, 0.0f)));
        Vec3f camUp = Normalize(Cross(camRight, camFwd));
        float tanHalfFov = tanf(0.5f * Radians(45.0f));
        float dPx = 2.0f / 512.0f;

        Vec3f rxD = Normalize(camFwd + camRight * (dPx * tanHalfFov));
        Vec3f ryD = Normalize(camFwd - camUp * (dPx * tanHalfFov));
        GpuRayDiff diff = MakeRayDiff(camPos, rxD, camPos, ryD);

        Normal3f ng(0.0f, 1.0f, 0.0f);
        Vec3f dpdu(1.0f, 0.0f, 0.0f);
        Vec3f dpdv(0.0f, 0.0f, -1.0f);
        float4 g = ComputeSurfaceUvGrad(hitP, ng, dpdu, dpdv, diff, 0.01f);

        float txRef = -camPos.y / rxD.y;
        float tyRef = -camPos.y / ryD.y;
        Point3f pxRef = camPos + txRef * rxD;
        Point3f pyRef = camPos + tyRef * ryD;
        float refDudx = pxRef.x - hitP.x;
        float refDvdx = -(pxRef.z - hitP.z);
        float refDudy = pyRef.x - hitP.x;
        float refDvdy = -(pyRef.z - hitP.z);
        grazingGradErr = fmaxf(fmaxf(fabsf(g.x - refDudx), fabsf(g.y - refDvdx)),
                               fmaxf(fabsf(g.z - refDudy), fabsf(g.w - refDvdy)));

        float lenX = hypotf(g.x, g.y);
        float lenY = hypotf(g.z, g.w);
        anisoRatio = lenY / fmaxf(1e-7f, lenX);

        float4 iso = MakeIsoUvGrad(0.01f);
        float isoRatio = hypotf(iso.z, iso.w) / fmaxf(1e-7f, hypotf(iso.x, iso.y));
        TEST_ASSERT(grazingGradErr < 1e-4f && anisoRatio > 5.0f && fabsf(isoRatio - 1.0f) < 1e-6f,
                    "Grazing-angle ComputeSurfaceUvGrad failed anisotropy or analytical accuracy");
    }

    float mirrorOrigErr = 0.0f;
    float mirrorDirErr = 0.0f;
    {
        Point3f camPos(0.3f, 1.2f, 2.0f);
        Point3f pMirror(0.1f, 0.0f, -1.5f);
        Normal3f ng = Normalize(Vec3f(0.25f, 0.90f, 0.35f));
        Vec3f d = Normalize(pMirror - camPos);
        Vec3f wo = -d;
        Vec3f wi = Normalize(d - (2.0f * Dot(d, ng)) * ng);

        Frame cf = Frame::FromZ(d);
        float eps = 1.5e-3f;
        Vec3f rxD = Normalize(d + cf.x * eps);
        Vec3f ryD = Normalize(d + cf.y * eps);
        GpuRayDiff inDiff = MakeRayDiff(camPos, rxD, camPos, ryD);

        GpuRayDiff outDiff =
            TransferSpecularRayDiff(pMirror, ng, wo, wi, 1.0f, false, inDiff, 0.0f, 0.01f);
        TEST_ASSERT(outDiff.IsValid(), "Mirror TransferSpecularRayDiff produced invalid diff");

        float tx = Dot(ng, pMirror - camPos) / Dot(ng, rxD);
        float ty = Dot(ng, pMirror - camPos) / Dot(ng, ryD);
        Point3f pxRef = camPos + tx * rxD;
        Point3f pyRef = camPos + ty * ryD;
        Vec3f rxDRef = Normalize(rxD - (2.0f * Dot(rxD, ng)) * ng);
        Vec3f ryDRef = Normalize(ryD - (2.0f * Dot(ryD, ng)) * ng);

        mirrorOrigErr = fmaxf(Length(Point3f(outDiff.rxO.x, outDiff.rxO.y, outDiff.rxO.z) - pxRef),
                              Length(Point3f(outDiff.ryO.x, outDiff.ryO.y, outDiff.ryO.z) - pyRef));
        mirrorDirErr = fmaxf(Length(Vec3f(outDiff.rxD.x, outDiff.rxD.y, outDiff.rxD.z) - rxDRef),
                             Length(Vec3f(outDiff.ryD.x, outDiff.ryD.y, outDiff.ryD.z) - ryDRef));
        TEST_ASSERT(mirrorOrigErr < 1e-5f && mirrorDirErr < 1e-5f,
                    "Mirror TransferSpecularRayDiff deviated from finite-difference reflection");
    }

    float refrEnterErr = 0.0f;
    float refrExitErr = 0.0f;
    {
        auto testRefraction = [](float eta, float* maxDirErrOut) -> bool {
            Point3f camPos(-0.15f, 2.2f, 0.6f);
            Point3f pGlass(0.0f, 0.0f, 0.0f);
            Normal3f ng = Normalize(Vec3f(-0.15f, 0.98f, 0.12f));
            Vec3f d = Normalize(pGlass - camPos);
            Vec3f wo = -d;
            Normal3f nFace = FaceForward(ng, wo);

            auto snellRefract = [&](const Vec3f& incDir, Vec3f* outDir) -> bool {
                float cosI = Dot(-incDir, nFace);
                float sin2T = eta * eta * fmaxf(0.0f, 1.0f - cosI * cosI);
                if (sin2T >= 1.0f) return false;
                float cosT = sqrtf(1.0f - sin2T);
                *outDir = Normalize(eta * incDir + (eta * cosI - cosT) * nFace);
                return true;
            };

            Vec3f wi(0.0f);
            if (!snellRefract(d, &wi)) return false;

            Frame cf = Frame::FromZ(d);
            float eps = 1.0e-3f;
            Vec3f rxD = Normalize(d + cf.x * eps);
            Vec3f ryD = Normalize(d + cf.y * eps);
            Vec3f rxDSnell(0.0f);
            Vec3f ryDSnell(0.0f);
            if (!snellRefract(rxD, &rxDSnell) || !snellRefract(ryD, &ryDSnell)) return false;

            GpuRayDiff inDiff = MakeRayDiff(camPos, rxD, camPos, ryD);
            GpuRayDiff outDiff =
                TransferSpecularRayDiff(pGlass, ng, wo, wi, eta, true, inDiff, 0.0f, 0.01f);
            if (!outDiff.IsValid()) return false;

            float tx = Dot(nFace, pGlass - camPos) / Dot(nFace, rxD);
            float ty = Dot(nFace, pGlass - camPos) / Dot(nFace, ryD);
            Point3f pxRef = camPos + tx * rxD;
            Point3f pyRef = camPos + ty * ryD;
            float origErr =
                fmaxf(Length(Point3f(outDiff.rxO.x, outDiff.rxO.y, outDiff.rxO.z) - pxRef),
                      Length(Point3f(outDiff.ryO.x, outDiff.ryO.y, outDiff.ryO.z) - pyRef));
            float dirErr =
                fmaxf(Length(Vec3f(outDiff.rxD.x, outDiff.rxD.y, outDiff.rxD.z) - rxDSnell),
                      Length(Vec3f(outDiff.ryD.x, outDiff.ryD.y, outDiff.ryD.z) - ryDSnell));
            *maxDirErrOut = dirErr;
            return (origErr < 1e-5f) && (dirErr < 1e-4f);
        };
        TEST_ASSERT(testRefraction(1.0f / 1.5f, &refrEnterErr),
                    "Dielectric entering refraction (eta=1/1.5) RayDiff exceeded 1e-4 vs Snell FD");
        TEST_ASSERT(testRefraction(1.5f, &refrExitErr),
                    "Dielectric exiting refraction (eta=1.5) RayDiff exceeded 1e-4 vs Snell FD");
    }

    {
        Point3f p(0.0f, 0.0f, 0.0f);
        Normal3f ng(0.0f, 1.0f, 0.0f);
        Vec3f dpdu(1.0f, 0.0f, 0.0f);
        Vec3f dpdv(0.0f, 0.0f, -1.0f);

        float4 gInv = ComputeSurfaceUvGrad(p, ng, dpdu, dpdv, GpuRayDiff::Invalid(), 0.025f);
        TEST_ASSERT(fabsf(gInv.x - 0.025f) < 1e-6f && fabsf(gInv.w - 0.025f) < 1e-6f &&
                        gInv.y == 0.0f && gInv.z == 0.0f,
                    "Invalid GpuRayDiff did not fall back to MakeIsoUvGrad");

        GpuRayDiff parallelDiff = MakeRayDiff(Point3f(0.0f, 1.0f, 0.0f), Vec3f(1.0f, 0.0f, 0.0f),
                                              Point3f(0.0f, 1.0f, 0.0f), Vec3f(0.0f, 0.0f, -1.0f));
        float4 gPar = ComputeSurfaceUvGrad(p, ng, dpdu, dpdv, parallelDiff, 0.03f);
        TEST_ASSERT(std::isfinite(gPar.x) && std::isfinite(gPar.y) && std::isfinite(gPar.z) &&
                        std::isfinite(gPar.w) && fabsf(gPar.x - 0.03f) < 1e-6f,
                    "Parallel grazing ray did not fall back cleanly");

        float4 gDeg = ComputeSurfaceUvGrad(
            p, ng, Vec3f(0.0f), Vec3f(0.0f),
            MakeRayDiff(Point3f(0.0f, 1.0f, 0.0f), Normalize(Vec3f(0.1f, -1.0f, 0.0f)),
                        Point3f(0.0f, 1.0f, 0.0f), Normalize(Vec3f(0.0f, -1.0f, -0.1f))),
            0.04f);
        TEST_ASSERT(std::isfinite(gDeg.x) && fabsf(gDeg.x - 0.04f) < 1e-6f,
                    "Degenerate dpdu/dpdv did not fall back cleanly");

        GpuRayDiff tirFallback = TransferSpecularRayDiff(
            p, ng, Normalize(Vec3f(0.0f, 0.7f, 0.7f)), Vec3f(0.0f, 0.0f, -1.0f), 1.5f, true,
            MakeRayDiff(Point3f(0.0f, 1.0f, 1.0f), Normalize(Vec3f(0.01f, -0.7f, -0.7f)),
                        Point3f(0.0f, 1.0f, 1.0f), Normalize(Vec3f(0.0f, -0.69f, -0.71f))),
            0.01f, 0.005f);
        TEST_ASSERT(tirFallback.IsValid() &&
                        IsFinite(Vec3f(tirFallback.rxD.x, tirFallback.rxD.y, tirFallback.rxD.z)) &&
                        IsFinite(Vec3f(tirFallback.ryD.x, tirFallback.ryD.y, tirFallback.ryD.z)),
                    "Grazing/TIR TransferSpecularRayDiff fallback produced non-finite output");
    }

    std::printf("[PASS] TestP25RayDifferentialsHost (aniso=%.2fx gradErr=%.2e mirO=%.2e mirD=%.2e "
                "refrIn=%.2e refrOut=%.2e)\n",
                anisoRatio, grazingGradErr, mirrorOrigErr, mirrorDirErr, refrEnterErr, refrExitErr);
    return true;
}

} // namespace pbrt_tests
