#include "test_harness.hpp"

#include "accel/bvh_cache.hpp"
#include "accel/bvh_common.cuh"
#include "accel/cwbvh_traversal.cuh"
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
    Vec3f pErr = Gamma(7) * Vec3f(Abs(hitP));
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

        GpuInfiniteLight hostLight = res.ToGpuInfiniteLight(1.0f, 1.0f, kInfLightTexEnv);
        hostLight.aliasTable = alias.data();

        constexpr int kSamples = 16384;
        float pdfSum = 0.0f;
        for (int i = 0; i < kSamples; ++i) {
            Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 0u, 9001u);
            Vec3f dir = SampleUniformSphere(u);
            float p = SingleInfiniteLightPdf(hostLight, dir);
            TEST_ASSERT(isfinite(p) && p >= 0.0f, "Invalid SingleInfiniteLightPdf");
            pdfSum += p * (4.0f * kPi);
        }
        float integral = pdfSum / static_cast<float>(kSamples);
        TEST_ASSERT(integral > 0.96f && integral < 1.04f,
                    "SingleInfiniteLightPdf sphere integral deviated from 1.0");

        for (int i = 0; i < 64; ++i) {
            Vec2f u = SobolSample2D(static_cast<uint32_t>(i), 1u, 3333u);
            EnvMapSample es = SampleSingleInfiniteLight(hostLight, u);
            TEST_ASSERT(es.valid, "SampleSingleInfiniteLight invalid");
            float pCheck = SingleInfiniteLightPdf(hostLight, es.wi);
            TEST_ASSERT(fabsf(es.pdf - pCheck) < 1e-3f * fmaxf(1.0f, es.pdf),
                        "SampleSingleInfiniteLight PDF mismatch with SingleInfiniteLightPdf");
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
        bool ok = TrySolveSmsCaustic<BsdfCategoryMode::kMatte>(
            sv, Point3f(-0.6f, 0.0f, 0.0f), 1e-4f, up, up, mats[0], 0u,
            Normalize(Vec3f(0.0f, 1.0f, 0.3f)), 0u, 123u, 0.0f, 0.0f, kAirSpectralMediumIds, &res);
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
                                               Normal3f(0.0f, -1.0f, 0.0f), true) == 0.0f,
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
                                   "    uniform token[] xformOpOrder = [\"xformOp:translate\"]\n"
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
            "    uniform token[] xformOpOrder = [\"xformOp:translate\"]\n"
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
    TEST_ASSERT(scPbrt.HasEnvMap() && scPbrt.infiniteLights.size() == 2u &&
                    scPbrt.portals.size() == 1u && scPbrt.infiniteLights[0].hasMatrix &&
                    fabsf(scPbrt.infiniteLights[0].tint.x - 0.4f) < 1e-4f &&
                    fabsf(scPbrt.infiniteLights[0].tint.z - 1.2f) < 1e-4f &&
                    fabsf(scPbrt.infiniteLights[1].tint.x - 0.6f) < 1e-4f &&
                    fabsf(scPbrt.infiniteLights[1].tint.z - 1.4f) < 1e-4f,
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
                               "  uniform token[] xformOpOrder = [\"xformOp:rotateXYZ\"]\n"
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
    src.worldFromVolume = Affine3x4::FromMat4f(rotXform);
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

    // 3b. Upstream NanoVDB ReadAccessor ABI check + Blosc-compressed .nvdb (LZ4 + BloscLZ)
    {
        std::string rawPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_abi_raw.nvdb";
        std::string bloscPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_blosc.nvdb";
        TempFileGuard rawGuard(rawPath);
        TempFileGuard bloscGuard(bloscPath);
        TEST_ASSERT(SaveNanoVdbFile(rawPath, src, false), "SaveNanoVdbFile raw for Blosc failed");

        std::vector<uint8_t> rawBytes;
        {
            std::ifstream ifs(rawPath, std::ios::binary | std::ios::ate);
            TEST_ASSERT(ifs.is_open(), "Failed to read raw NanoVDB buffer");
            rawBytes.resize(static_cast<size_t>(ifs.tellg()));
            ifs.seekg(0);
            ifs.read(reinterpret_cast<char*>(rawBytes.data()),
                     static_cast<std::streamsize>(rawBytes.size()));
        }

        // Verify raw buffer directly via upstream nanovdb::NanoGrid + ReadAccessor and re-pack with
        // Blosc (alternating LZ4+byte-shuffle and BloscLZ+bit-shuffle)
        struct alignas(NANOVDB_DATA_ALIGNMENT) Block32 {
            uint8_t b[NANOVDB_DATA_ALIGNMENT]{};
        };
        std::vector<nanovdb::io::FileMetaData> metas;
        std::vector<std::string> names;
        std::vector<std::vector<uint8_t>> compGrids;
        size_t cursor = 0u;
        bool checkedDensityAcc = false;
        bool checkedAlbedoAcc = false;
        while (cursor + sizeof(nanovdb::GridData) <= rawBytes.size()) {
            nanovdb::GridData gd{};
            std::memcpy(&gd, rawBytes.data() + cursor, sizeof(gd));
            TEST_ASSERT(gd.isValid() && cursor + gd.mGridSize <= rawBytes.size(),
                        "Saved NanoVDB GridData failed upstream isValid()");
            const size_t gSize = static_cast<size_t>(gd.mGridSize);
            std::vector<Block32> aligned((gSize + NANOVDB_DATA_ALIGNMENT - 1u) /
                                         NANOVDB_DATA_ALIGNMENT);
            std::memcpy(aligned.data(), rawBytes.data() + cursor, gSize);
            const auto* alignedGd = reinterpret_cast<const nanovdb::GridData*>(aligned.data());
            const std::string gName = alignedGd->gridName();
            if (gName == "density") {
                const auto* g = reinterpret_cast<const nanovdb::NanoGrid<float>*>(alignedGd);
                auto acc = g->getAccessor();
                const float got = acc.getValue(nanovdb::Coord(10, 12, 14));
                const float want = src.density[(14u * 32u + 12u) * 32u + 10u];
                TEST_ASSERT(std::fabs(got - want) < 1e-5f,
                            "Upstream NanoVDB ReadAccessor<float> value mismatch");
                checkedDensityAcc = true;
            } else if (gName == "albedo") {
                const auto* g =
                    reinterpret_cast<const nanovdb::NanoGrid<nanovdb::Vec3f>*>(alignedGd);
                auto acc = g->getAccessor();
                const nanovdb::Vec3f got = acc.getValue(nanovdb::Coord(10, 12, 14));
                const size_t idx = (14u * 32u + 12u) * 32u + 10u;
                TEST_ASSERT(std::fabs(got[0] - src.albedo[idx * 3u + 0u]) < 1e-5f &&
                                std::fabs(got[1] - src.albedo[idx * 3u + 1u]) < 1e-5f &&
                                std::fabs(got[2] - src.albedo[idx * 3u + 2u]) < 1e-5f,
                            "Upstream NanoVDB ReadAccessor<Vec3f> value mismatch");
                checkedAlbedoAcc = true;
            }

            const bool useBitShuffle = (metas.size() % 2u) == 1u;
            std::vector<uint8_t> comp(gSize + BLOSC_MAX_OVERHEAD);
            const int cBytes = blosc_compress_ctx(
                5, useBitShuffle ? BLOSC_BITSHUFFLE : BLOSC_SHUFFLE, 4, gSize, aligned.data(),
                comp.data(), comp.size(),
                useBitShuffle ? BLOSC_BLOSCLZ_COMPNAME : BLOSC_LZ4_COMPNAME, 0, 1);
            TEST_ASSERT(cBytes > 0, "blosc_compress_ctx failed for NanoVDB test");
            comp.resize(static_cast<size_t>(cBytes));

            nanovdb::io::FileMetaData meta{};
            meta.gridSize = gSize;
            meta.fileSize = comp.size();
            meta.gridType = alignedGd->mGridType;
            meta.gridClass = alignedGd->mGridClass;
            meta.worldBBox = alignedGd->mWorldBBox;
            meta.voxelSize = alignedGd->mVoxelSize;
            meta.nameSize = static_cast<uint32_t>(gName.size());
            meta.codec = nanovdb::io::Codec::BLOSC;
            meta.version = alignedGd->mVersion;
            metas.push_back(meta);
            names.push_back(gName);
            compGrids.push_back(std::move(comp));
            cursor += gSize;
        }
        TEST_ASSERT(checkedDensityAcc && checkedAlbedoAcc && metas.size() == 5u,
                    "Expected upstream NanoVDB ReadAccessor checks on all 5 saved grids");

        {
            std::ofstream ofs(bloscPath, std::ios::binary | std::ios::trunc);
            const nanovdb::io::FileHeader head{NANOVDB_MAGIC_FILE, nanovdb::Version(),
                                               static_cast<uint16_t>(metas.size()),
                                               nanovdb::io::Codec::BLOSC};
            ofs.write(reinterpret_cast<const char*>(&head), sizeof(head));
            for (size_t i = 0u; i < metas.size(); ++i) {
                ofs.write(reinterpret_cast<const char*>(&metas[i]), sizeof(metas[i]));
                ofs.write(names[i].data(), static_cast<std::streamsize>(names[i].size()));
            }
            for (const auto& cb : compGrids) {
                ofs.write(reinterpret_cast<const char*>(cb.data()),
                          static_cast<std::streamsize>(cb.size()));
            }
            TEST_ASSERT(ofs.good(), "Failed writing Blosc NanoVDB test file");
        }

        HostVolumeGrid bloscLoaded;
        TEST_ASSERT(LoadVolumeFile(bloscPath, &bloscLoaded),
                    "LoadVolumeFile failed on Blosc-compressed .nvdb");
        TEST_ASSERT(bloscLoaded.nx == src.nx && bloscLoaded.ny == src.ny &&
                        bloscLoaded.nz == src.nz && bloscLoaded.HasNonIdentityTransform(),
                    "Blosc NanoVDB dimensions or transform mismatch");
        float maxBloscErr = 0.0f;
        for (size_t i = 0u; i < nVox; ++i) {
            maxBloscErr = std::max(maxBloscErr, std::fabs(bloscLoaded.density[i] - src.density[i]));
            maxBloscErr =
                std::max(maxBloscErr, std::fabs(bloscLoaded.temperature[i] - src.temperature[i]));
            for (size_t c = 0u; c < 3u; ++c) {
                maxBloscErr = std::max(maxBloscErr, std::fabs(bloscLoaded.albedo[i * 3u + c] -
                                                              src.albedo[i * 3u + c]));
                maxBloscErr = std::max(maxBloscErr, std::fabs(bloscLoaded.velocity[i * 3u + c] -
                                                              src.velocity[i * 3u + c]));
            }
        }
        TEST_ASSERT(maxBloscErr < 1e-5f, "Blosc NanoVDB decoded voxel values drifted");
    }

    // 3c. Blosc-compressed OpenVDB (.vdb) leaf decode (LZ4 + byte-shuffle)
    {
        HostVolumeGrid smallVol;
        smallVol.nx = 8u;
        smallVol.ny = 8u;
        smallVol.nz = 8u;
        smallVol.bMin = Point3f(0.0f, 0.0f, 0.0f);
        smallVol.bMax = Point3f(1.0f, 1.0f, 1.0f);
        smallVol.density.resize(512u);
        for (size_t i = 0u; i < 512u; ++i) {
            smallVol.density[i] = 0.1f + 0.002f * static_cast<float>(i);
        }
        std::string vdbBloscPath = std::string(PBRT_SOURCE_DIR) + "/build/test_p24_blosc.vdb";
        TempFileGuard vdbBloscGuard(vdbBloscPath);
        TEST_ASSERT(SaveVdbFile(vdbBloscPath, smallVol, false),
                    "SaveVdbFile uncompressed for Blosc test failed");

        std::vector<uint8_t> bytes;
        {
            std::ifstream ifs(vdbBloscPath, std::ios::binary | std::ios::ate);
            TEST_ASSERT(ifs.is_open(), "Failed reopening VDB for Blosc patch");
            bytes.resize(static_cast<size_t>(ifs.tellg()));
            ifs.seekg(0);
            ifs.read(reinterpret_cast<char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
        }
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

        // Locate the 3 uncompressed value blobs (upper 32768f, lower 4096f, leaf 512f) and wrap
        // them in OpenVDB Blosc format (int64_t cLen + Blosc chunk).
        std::vector<uint8_t> out(bytes.begin(), bytes.begin() + static_cast<size_t>(gridPos));
        const uint32_t bloscComp = 0x4u;
        const auto appendBytes = [&](const void* srcPtr, size_t n) {
            const auto* p = static_cast<const uint8_t*>(srcPtr);
            out.insert(out.end(), p, p + n);
        };
        const auto appendBloscBlob = [&](const uint8_t* rawPtr, size_t rawLen, const char* compName,
                                         int shuffle) {
            std::vector<uint8_t> comp(rawLen + BLOSC_MAX_OVERHEAD);
            const int cBytes = blosc_compress_ctx(5, shuffle, 4, rawLen, rawPtr, comp.data(),
                                                  comp.size(), compName, 0, 1);
            TEST_ASSERT(cBytes > 0, "blosc_compress_ctx failed for OpenVDB blob");
            const int64_t cLen64 = static_cast<int64_t>(cBytes);
            appendBytes(&cLen64, 8u);
            appendBytes(comp.data(), static_cast<size_t>(cBytes));
            return true;
        };

        appendBytes(&bloscComp, 4u);
        // Copy grid meta + transform + root header + upper origin + upper masks + metaAll
        // Upper values start at blockPos - 64 - (4096*4) - 1 - 512 - 512 - (32768*4)
        const size_t leafValOff = static_cast<size_t>(blockPos) + 64u + 1u;
        const size_t lowerValOff = static_cast<size_t>(blockPos) - 64u - 4096u * 4u;
        const size_t upperValOff = lowerValOff - 1u - 512u - 512u - 32768u * 4u;
        appendBytes(bytes.data() + static_cast<size_t>(gridPos) + 4u,
                    upperValOff - (static_cast<size_t>(gridPos) + 4u));
        TEST_ASSERT(appendBloscBlob(bytes.data() + upperValOff, 32768u * 4u, BLOSC_LZ4_COMPNAME,
                                    BLOSC_SHUFFLE),
                    "Blosc compress upper failed");
        appendBytes(bytes.data() + upperValOff + 32768u * 4u,
                    lowerValOff - (upperValOff + 32768u * 4u));
        TEST_ASSERT(appendBloscBlob(bytes.data() + lowerValOff, 4096u * 4u, BLOSC_BLOSCLZ_COMPNAME,
                                    BLOSC_BITSHUFFLE),
                    "Blosc compress lower failed");
        appendBytes(bytes.data() + lowerValOff + 4096u * 4u,
                    static_cast<size_t>(blockPos) - (lowerValOff + 4096u * 4u));
        const int64_t newBlockPos = static_cast<int64_t>(out.size());
        appendBytes(bytes.data() + static_cast<size_t>(blockPos), 65u);
        TEST_ASSERT(appendBloscBlob(bytes.data() + leafValOff, 512u * 4u, BLOSC_LZ4_COMPNAME,
                                    BLOSC_SHUFFLE),
                    "Blosc compress leaf failed");
        const int64_t newEndPos = static_cast<int64_t>(out.size());
        std::memcpy(out.data() + pos + 8u, &newBlockPos, 8u);
        std::memcpy(out.data() + pos + 16u, &newEndPos, 8u);
        {
            std::ofstream ofs(vdbBloscPath, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(out.data()),
                      static_cast<std::streamsize>(out.size()));
            TEST_ASSERT(ofs.good(), "Failed writing Blosc VDB file");
        }

        HostVolumeGrid vdbBloscLoaded;
        TEST_ASSERT(LoadVolumeFile(vdbBloscPath, &vdbBloscLoaded),
                    "LoadVolumeFile failed on Blosc-compressed .vdb");
        TEST_ASSERT(vdbBloscLoaded.nx == 8u && vdbBloscLoaded.ny == 8u && vdbBloscLoaded.nz == 8u,
                    "Blosc VDB dimensions mismatch");
        float maxVdbBloscErr = 0.0f;
        for (size_t i = 0u; i < 512u; ++i) {
            maxVdbBloscErr = std::max(maxVdbBloscErr,
                                      std::fabs(vdbBloscLoaded.density[i] - smallVol.density[i]));
        }
        TEST_ASSERT(maxVdbBloscErr < 1e-5f, "Blosc VDB decoded voxel values drifted");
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

        const std::string usdVol =
            "#usda 1.0\n"
            "def Volume \"SmokeCloud\" {\n"
            "  double3 xformOp:translate = (1.0, 2.0, -1.0)\n"
            "  float3 xformOp:rotateXYZ = (0, 45, 0)\n"
            "  uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateXYZ\"]\n"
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
        const CameraParams& realCam = sdReal.ActiveCamera();
        TEST_ASSERT(
            sdReal.HasCamera() && realCam.type == CameraType::kRealistic &&
                realCam.lensPresetId == 1u && fabsf(realCam.lensRadius - 0.005f) < 1e-6f &&
                fabsf(realCam.focalDistance - 2.5f) < 1e-4f &&
                fabsf(realCam.sensorWidthMm - 24.0f) < 1e-4f &&
                fabsf(realCam.shiftX - 0.15f) < 1e-4f && fabsf(realCam.tiltYDeg - 12.0f) < 1e-4f &&
                fabsf(realCam.radialK1 - (-0.1f)) < 1e-4f &&
                fabsf(realCam.catsEyeStrength - 0.4f) < 1e-4f,
            "PBRT realistic camera parameters or mm->m aperturediameter conversion mismatch");

        TempFileGuard tmpFish("test_p25_cam_fish.pbrt");
        {
            std::ofstream ofs(tmpFish.path);
            ofs << "Camera \"fisheye\" \"float fov\" [210.0]\n" << kMinMesh;
        }
        SceneData sdFish;
        TEST_ASSERT(LoadPbrtScene(tmpFish.path, &sdFish) &&
                        sdFish.ActiveCamera().type == CameraType::kFisheye &&
                        fabsf(sdFish.ActiveCamera().fisheyeFovDeg - 210.0f) < 1e-4f,
                    "PBRT fisheye camera parsing failed");

        TempFileGuard tmpOds("test_p25_cam_ods.pbrt");
        {
            std::ofstream ofs(tmpOds.path);
            ofs << "Camera \"spherical\" \"float interoculardistance\" [0.072]\n" << kMinMesh;
        }
        SceneData sdOds;
        TEST_ASSERT(LoadPbrtScene(tmpOds.path, &sdOds) &&
                        sdOds.ActiveCamera().type == CameraType::kSphericalStereo &&
                        fabsf(sdOds.ActiveCamera().interocularDist - 0.072f) < 1e-5f,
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
        cliOv2.shutterOpen = 0.1f;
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
        GpuDecomposedTransform d = DecomposeAffine3x4ToSRT(cases[ci].Data(), 0.25f);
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
        float err = maxMat3x4Err(cases[ci].Data(), recomposed);
        maxRoundTripErr = std::max(maxRoundTripErr, err);
        TEST_ASSERT(err < 1e-5f, "SRT decompose/recompose round-trip error exceeded 1e-5");
    }

    Mat4f r0 = Mat4f::Identity();
    Mat4f r1 = Mat4f::Rotate(150.0f, Vec3f(0.0f, 0.0f, 1.0f));
    GpuDecomposedTransform d0 = DecomposeAffine3x4ToSRT(r0.Data(), 0.0f);
    GpuDecomposedTransform d1 = DecomposeAffine3x4ToSRT(r1.Data(), 1.0f);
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
        maxMat3x4Err(mAtStart.Data(), curvedMats[0].Data()) < 1e-5f &&
            maxMat3x4Err(mAtMid.Data(), curvedMats[1].Data()) < 1e-5f &&
            maxMat3x4Err(mAtEnd.Data(), curvedMats[2].Data()) < 1e-5f,
        "3-keyframe AnimatedTransform did not hit exact keyframe poses at [0.25,0.50,0.75]");
    TEST_ASSERT(maxMat3x4Err(mBefore.Data(), curvedMats[0].Data()) < 1e-5f &&
                    maxMat3x4Err(mAfter.Data(), curvedMats[2].Data()) < 1e-5f,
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
    InstanceKeyframesByTime instKeys = {
        {Mat4f::Translate(Vec3f(-6.0f, 0.0f, 0.0f))},
        {Mat4f::Translate(Vec3f(6.0f, 0.0f, 0.0f))},
    };
    HostTriangleMesh emptyStatic;
    TwoLevelMotionBuildDesc tlNoSplit{};
    tlNoSplit.instanceKeyTransforms = &instKeys;
    tlNoSplit.allowTemporalSplits = false;
    TwoLevelCWBVHData tlSingle =
        BuildTwoLevelCWBVH8FromEmbreeMotion(emptyStatic, blasList, insts, tlNoSplit);

    TwoLevelMotionBuildDesc tlSplit{};
    tlSplit.instanceKeyTransforms = &instKeys;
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
        const CameraParams& sdCam = sd.ActiveCamera();
        TEST_ASSERT(sdCam.motionKeyframes.size() == 2u && fabsf(sdCam.shutterOpen - 0.2f) < 1e-6f &&
                        fabsf(sdCam.shutterClose - 0.8f) < 1e-6f &&
                        fabsf(sdCam.motionKeyframes[0].time - 0.2f) < 1e-6f &&
                        fabsf(sdCam.motionKeyframes[1].time - 0.8f) < 1e-6f,
                    "PBRT loader failed to preserve explicit shutteropen/shutterclose");
        const CameraKeyframe& startKey = sdCam.motionKeyframes[0];
        const CameraKeyframe& endKey = sdCam.motionKeyframes[1];
        Vec3f startDir = Normalize(startKey.lookAt - startKey.position);
        Vec3f endDir = Normalize(endKey.lookAt - endKey.position);
        Vec3f expStartDir = Normalize(Point3f(0.0f, 1.0f, 0.0f) - Point3f(0.0f, 1.0f, 4.0f));
        Vec3f expEndDir = Normalize(Point3f(0.0f, 1.0f, 0.0f) - Point3f(1.0f, 1.0f, 4.0f));
        TEST_ASSERT(Length(startKey.position - Point3f(0.0f, 1.0f, 4.0f)) < 1e-4f &&
                        Length(endKey.position - Point3f(1.0f, 1.0f, 4.0f)) < 1e-4f &&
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
        Normal3f ng = Normalize(Normal3f(0.25f, 0.90f, 0.35f));
        Vec3f d = Normalize(pMirror - camPos);
        Vec3f wo = -d;
        Vec3f wi = Normalize(d - (2.0f * Dot(d, ng)) * Vec3f(ng));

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
        Vec3f rxDRef = Normalize(rxD - (2.0f * Dot(rxD, ng)) * Vec3f(ng));
        Vec3f ryDRef = Normalize(ryD - (2.0f * Dot(ryD, ng)) * Vec3f(ng));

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
            Normal3f ng = Normalize(Normal3f(-0.15f, 0.98f, 0.12f));
            Vec3f d = Normalize(pGlass - camPos);
            Vec3f wo = -d;
            Normal3f nFace = FaceForward(ng, wo);

            auto snellRefract = [&](const Vec3f& incDir, Vec3f* outDir) -> bool {
                float cosI = Dot(-incDir, nFace);
                float sin2T = eta * eta * fmaxf(0.0f, 1.0f - cosI * cosI);
                if (sin2T >= 1.0f) return false;
                float cosT = sqrtf(1.0f - sin2T);
                *outDir = Normalize(eta * incDir + (eta * cosI - cosT) * Vec3f(nFace));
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

bool TestP31MergeAutoFrameAndMicroTriOracle() {
    using namespace pbrt;
    std::printf("Running TestP31MergeAutoFrameAndMicroTriOracle...\n");

    const std::string tmpDir = std::filesystem::temp_directory_path().string();
    auto writeText = [](const std::string& p, const std::string& s) {
        std::ofstream ofs(p, std::ios::binary);
        if (!ofs) return false;
        ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
        return ofs.good();
    };
    auto writeBin = [](const std::string& p, const std::vector<uint8_t>& b) {
        std::ofstream ofs(p, std::ios::binary);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
        return ofs.good();
    };

    auto writeAnimatedGltf = [&](const std::string& gltfPath, const std::string& binPath,
                                 const std::string& binName, float tx0, float tx1, float deformDy0,
                                 float deformDy1, float duration, bool addExtraClip) -> bool {
        std::vector<uint8_t> bin;
        auto appendBytes = [&](const void* src, size_t nbytes) -> size_t {
            while ((bin.size() & 3u) != 0u)
                bin.push_back(0u);
            size_t off = bin.size();
            const auto* p = static_cast<const uint8_t*>(src);
            bin.insert(bin.end(), p, p + nbytes);
            return off;
        };

        const float pos[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
        const uint16_t joints[12] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        const float weights[12] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f,
                                   0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
        const float ibm[16] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
                               0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
        const float times[2] = {0.0f, duration};
        const float instTrans[6] = {tx0, 0.0f, 0.0f, tx1, 0.0f, 0.0f};
        const float jointTrans[6] = {0.0f, deformDy0, 0.0f, 0.0f, deformDy1, 0.0f};

        const size_t offPos = appendBytes(pos, sizeof(pos));
        const size_t offJoints = appendBytes(joints, sizeof(joints));
        const size_t offWeights = appendBytes(weights, sizeof(weights));
        const size_t offIbm = appendBytes(ibm, sizeof(ibm));
        const size_t offTimes = appendBytes(times, sizeof(times));
        const size_t offInstTrans = appendBytes(instTrans, sizeof(instTrans));
        const size_t offJointTrans = appendBytes(jointTrans, sizeof(jointTrans));

        if (!writeBin(binPath, bin)) return false;

        std::string extraClipJson;
        if (addExtraClip) {
            extraClipJson = ",\n    {\n"
                            "      \"samplers\": [{\"input\": 4, \"output\": 5, \"interpolation\": "
                            "\"LINEAR\"}],\n"
                            "      \"channels\": [{\"sampler\": 0, \"target\": {\"node\": 0, "
                            "\"path\": \"translation\"}}]\n"
                            "    }";
        }

        char buf[4096];
        std::snprintf(
            buf, sizeof(buf),
            "{\n"
            "  \"asset\": {\"version\": \"2.0\"},\n"
            "  \"buffers\": [{\"uri\": \"%s\", \"byteLength\": %zu}],\n"
            "  \"bufferViews\": [\n"
            "    {\"buffer\": 0, \"byteOffset\": %zu, \"byteLength\": %zu},\n"
            "    {\"buffer\": 0, \"byteOffset\": %zu, \"byteLength\": %zu},\n"
            "    {\"buffer\": 0, \"byteOffset\": %zu, \"byteLength\": %zu},\n"
            "    {\"buffer\": 0, \"byteOffset\": %zu, \"byteLength\": %zu},\n"
            "    {\"buffer\": 0, \"byteOffset\": %zu, \"byteLength\": %zu},\n"
            "    {\"buffer\": 0, \"byteOffset\": %zu, \"byteLength\": %zu},\n"
            "    {\"buffer\": 0, \"byteOffset\": %zu, \"byteLength\": %zu}\n"
            "  ],\n"
            "  \"accessors\": [\n"
            "    {\"bufferView\": 0, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\", "
            "\"min\": [0,0,0], \"max\": [1,1,0]},\n"
            "    {\"bufferView\": 1, \"componentType\": 5123, \"count\": 3, \"type\": \"VEC4\"},\n"
            "    {\"bufferView\": 2, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC4\"},\n"
            "    {\"bufferView\": 3, \"componentType\": 5126, \"count\": 1, \"type\": \"MAT4\"},\n"
            "    {\"bufferView\": 4, \"componentType\": 5126, \"count\": 2, \"type\": \"SCALAR\", "
            "\"min\": [0], \"max\": [%g]},\n"
            "    {\"bufferView\": 5, \"componentType\": 5126, \"count\": 2, \"type\": \"VEC3\"},\n"
            "    {\"bufferView\": 6, \"componentType\": 5126, \"count\": 2, \"type\": \"VEC3\"}\n"
            "  ],\n"
            "  \"meshes\": [\n"
            "    {\"primitives\": [{\"attributes\": {\"POSITION\": 0}}]},\n"
            "    {\"primitives\": [{\"attributes\": {\"POSITION\": 0, \"JOINTS_0\": 1, "
            "\"WEIGHTS_0\": 2}}]}\n"
            "  ],\n"
            "  \"skins\": [{\"joints\": [9], \"inverseBindMatrices\": 3}],\n"
            "  \"nodes\": [\n"
            "    {\"children\": [1]},\n"
            "    {\"mesh\": 0},\n"
            "    {\"mesh\": 0, \"translation\": [0, 0, 1]},\n"
            "    {\"mesh\": 0, \"translation\": [0, 0, 2]},\n"
            "    {\"mesh\": 0, \"translation\": [0, 0, 3]},\n"
            "    {\"mesh\": 0, \"translation\": [0, 0, 4]},\n"
            "    {\"mesh\": 0, \"translation\": [0, 0, 5]},\n"
            "    {\"mesh\": 0, \"translation\": [0, 0, 6]},\n"
            "    {\"mesh\": 0, \"translation\": [0, 0, 7]},\n"
            "    {\"translation\": [0, 0, 0]},\n"
            "    {\"mesh\": 1, \"skin\": 0}\n"
            "  ],\n"
            "  \"scenes\": [{\"nodes\": [0, 2, 3, 4, 5, 6, 7, 8, 9, 10]}],\n"
            "  \"scene\": 0,\n"
            "  \"animations\": [\n"
            "    {\n"
            "      \"samplers\": [\n"
            "        {\"input\": 4, \"output\": 5, \"interpolation\": \"LINEAR\"},\n"
            "        {\"input\": 4, \"output\": 6, \"interpolation\": \"LINEAR\"}\n"
            "      ],\n"
            "      \"channels\": [\n"
            "        {\"sampler\": 0, \"target\": {\"node\": 0, \"path\": \"translation\"}},\n"
            "        {\"sampler\": 1, \"target\": {\"node\": 9, \"path\": \"translation\"}}\n"
            "      ]\n"
            "    }%s\n"
            "  ]\n"
            "}\n",
            binName.c_str(), bin.size(), offPos, sizeof(pos), offJoints, sizeof(joints), offWeights,
            sizeof(weights), offIbm, sizeof(ibm), offTimes, sizeof(times), offInstTrans,
            sizeof(instTrans), offJointTrans, sizeof(jointTrans), static_cast<double>(duration),
            extraClipJson.c_str());
        return writeText(gltfPath, buf);
    };

    {
        const std::string gltfA = tmpDir + "/test_p31_anim_a.gltf";
        const std::string binA = tmpDir + "/test_p31_anim_a.bin";
        const std::string gltfB = tmpDir + "/test_p31_anim_b.gltf";
        const std::string binB = tmpDir + "/test_p31_anim_b.bin";
        const std::string pbrtMerge = tmpDir + "/test_p31_merge_extra.pbrt";
        const std::string iesPath = tmpDir + "/test_p31_profile.ies";
        TempFileGuard gA(gltfA), gBA(binA), gB(gltfB), gBB(binB), gPbrt(pbrtMerge), gIes(iesPath);

        TEST_ASSERT(writeAnimatedGltf(gltfA, binA, "test_p31_anim_a.bin", 1.0f, 3.0f, 2.0f, 6.0f,
                                      1.0f, false),
                    "Failed writing animated glTF A");
        TEST_ASSERT(writeAnimatedGltf(gltfB, binB, "test_p31_anim_b.bin", 10.0f, 20.0f, 10.0f,
                                      30.0f, 2.0f, true),
                    "Failed writing animated glTF B");

        SceneData baseScene;
        baseScene.name = "static_base";
        baseScene.materials.push_back(MakeMatteMaterial(Vec3f(0.4f)));
        baseScene.materials.push_back(MakeMatteMaterial(Vec3f(0.6f)));
        AddTriangle(baseScene, Point3f(-5.0f, 0.0f, 0.0f), Point3f(-4.0f, 0.0f, 0.0f),
                    Point3f(-5.0f, 1.0f, 0.0f), Normal3f(0.0f, 0.0f, 1.0f),
                    Normal3f(0.0f, 0.0f, 1.0f), Normal3f(0.0f, 0.0f, 1.0f), 0u);
        AddTriangle(baseScene, Point3f(-3.0f, 0.0f, 0.0f), Point3f(-2.0f, 0.0f, 0.0f),
                    Point3f(-3.0f, 1.0f, 0.0f), Normal3f(0.0f, 0.0f, 1.0f),
                    Normal3f(0.0f, 0.0f, 1.0f), Normal3f(0.0f, 0.0f, 1.0f), 1u);
        baseScene.triMotion.resize(2u);
        baseScene.triMotion[0].dv0 = Vec3f(0.25f, 0.0f, 0.0f);
        baseScene.triMotion[1].dv1 = Vec3f(0.5f, 0.0f, 0.0f);

        HostTriangleMesh staticBlas;
        TriGeom blasTri{};
        blasTri.v0 = Point3f(0.0f, 0.0f, 0.0f);
        blasTri.v1 = Point3f(0.5f, 0.0f, 0.0f);
        blasTri.v2 = Point3f(0.0f, 0.5f, 0.0f);
        staticBlas.geom.push_back(blasTri);
        TriShading blasShade{};
        blasShade.matId = 0u;
        blasShade.geomNormal = Normal3f(0.0f, 0.0f, 1.0f);
        staticBlas.shading.push_back(blasShade);
        baseScene.blasMeshes.push_back(std::move(staticBlas));
        baseScene.instanceKeyTransforms.resize(2u);
        for (int ii = 0; ii < 3; ++ii) {
            Mat4f m = Mat4f::Translate(Vec3f(-10.0f - static_cast<float>(ii), 0.0f, 0.0f));
            baseScene.instances.push_back(HostInstanceDesc{0u, m});
            baseScene.instanceKeyTransforms[0].push_back(m);
            baseScene.instanceKeyTransforms[1].push_back(
                Mat4f::Translate(Vec3f(-10.0f - static_cast<float>(ii), 1.0f, 0.0f)));
        }
        baseScene.usePhysicalSky = true;
        baseScene.physicalSky.sunElevationDeg = 37.0f;

        TEST_ASSERT(AppendSceneFromFile(gltfB, &baseScene),
                    "AppendSceneFromFile(gltfB) onto static base failed");
        TEST_ASSERT(baseScene.mesh.geom.size() == 3u && baseScene.instances.size() == 11u,
                    "Static+animated merge triangle/instance counts mismatch");
        TEST_ASSERT(baseScene.triMotion.size() == 3u &&
                        fabsf(baseScene.triMotion[0].dv0.x - 0.25f) < 1e-6f &&
                        LengthSquared(baseScene.triMotion[2].dv0) < 1e-12f,
                    "Static+animated merge failed to preserve/pad triMotion");
        TEST_ASSERT(baseScene.instanceKeyTransforms.size() == 2u &&
                        baseScene.instanceKeyTransforms[0].size() == 11u &&
                        baseScene.instanceKeyTransforms[1].size() == 11u &&
                        fabsf(baseScene.instanceKeyTransforms[1][0](1, 3) - 1.0f) < 1e-6f,
                    "Static+animated merge failed to preserve/pad instanceKeyTransforms");
        TEST_ASSERT(baseScene.usePhysicalSky &&
                        fabsf(baseScene.physicalSky.sunElevationDeg - 37.0f) < 1e-5f,
                    "Static+animated merge clobbered usePhysicalSky");
        TEST_ASSERT(baseScene.animation.deformBindings.size() == 1u &&
                        baseScene.animation.deformBindings[0].triStart == 2u,
                    "AppendSceneFromFile failed to remap deformBindings.triStart onto static base");
        TEST_ASSERT(
            baseScene.animation.nodes.size() == 11u &&
                baseScene.animation.nodes[1].instanceIndices.size() == 1u &&
                baseScene.animation.nodes[1].instanceIndices[0] == 3,
            "AppendSceneFromFile failed to remap AnimNode::instanceIndices onto static base");

        EvaluateSceneAnimation(&baseScene, 0.5f);
        TEST_ASSERT(fabsf(baseScene.mesh.geom[0].v0.x - (-5.0f)) < 1e-5f &&
                        fabsf(baseScene.instances[0].objToWorld(0, 3) - (-10.0f)) < 1e-5f,
                    "EvaluateSceneAnimation corrupted static base geometry/instances");
        TEST_ASSERT(fabsf(baseScene.instances[3].objToWorld(0, 3) - 12.5f) < 1e-4f,
                    "EvaluateSceneAnimation did not move remapped appended instance");
        TEST_ASSERT(fabsf(baseScene.mesh.geom[2].v0.y - 15.0f) < 1e-4f &&
                        fabsf(baseScene.mesh.geom[2].v2.y - 16.0f) < 1e-4f,
                    "EvaluateSceneAnimation did not deform remapped triangle at triStart");

        SceneData mergedAnim;
        TEST_ASSERT(LoadScenesFromFiles({gltfA, gltfB}, &mergedAnim),
                    "LoadScenesFromFiles({gltfA, gltfB}) failed");
        TEST_ASSERT(mergedAnim.animation.nodes.size() == 22u &&
                        mergedAnim.animation.skins.size() == 2u &&
                        mergedAnim.animation.deformBindings.size() == 2u &&
                        mergedAnim.animation.clips.size() == 2u,
                    "Two-animated-scene merge counts mismatch");
        TEST_ASSERT(mergedAnim.animation.nodes[12].parentIdx == 11 &&
                        mergedAnim.animation.nodes[21].skinIdx == 1 &&
                        mergedAnim.animation.skins[1].jointNodes.size() == 1u &&
                        mergedAnim.animation.skins[1].jointNodes[0] == 20,
                    "Two-animated-scene merge failed to remap parentIdx/skinIdx/jointNodes");
        TEST_ASSERT(mergedAnim.animation.nodes[1].instanceIndices[0] == 0 &&
                        mergedAnim.animation.nodes[12].instanceIndices[0] == 8 &&
                        mergedAnim.animation.deformBindings[0].triStart == 0u &&
                        mergedAnim.animation.deformBindings[1].triStart == 1u &&
                        mergedAnim.animation.deformBindings[1].nodeIdx == 21,
                    "Two-animated-scene merge failed to remap instanceIndices/triStart/nodeIdx");
        TEST_ASSERT(fabsf(mergedAnim.animation.clips[0].duration - 2.0f) < 1e-5f &&
                        mergedAnim.animation.clips[0].samplers.size() == 4u &&
                        mergedAnim.animation.clips[0].channels.size() == 4u &&
                        mergedAnim.animation.clips[0].channels[2].nodeIdx == 11 &&
                        mergedAnim.animation.clips[0].channels[2].samplerIdx == 2u &&
                        mergedAnim.animation.clips[0].channels[3].nodeIdx == 20 &&
                        mergedAnim.animation.clips[0].channels[3].samplerIdx == 3u &&
                        mergedAnim.animation.clips[1].channels.size() == 1u &&
                        mergedAnim.animation.clips[1].channels[0].nodeIdx == 11,
                    "Two-animated-scene merge failed to merge clip 0 or remap extra clip");

        EvaluateSceneAnimation(&mergedAnim, 0.5f);
        TEST_ASSERT(
            fabsf(mergedAnim.instances[0].objToWorld(0, 3) - 2.0f) < 1e-4f &&
                fabsf(mergedAnim.instances[8].objToWorld(0, 3) - 12.5f) < 1e-4f,
            "EvaluateSceneAnimation on merged animated scenes produced wrong instance poses");
        TEST_ASSERT(
            fabsf(mergedAnim.mesh.geom[0].v0.y - 4.0f) < 1e-4f &&
                fabsf(mergedAnim.mesh.geom[1].v0.y - 15.0f) < 1e-4f,
            "EvaluateSceneAnimation on merged animated scenes produced wrong deform positions");

        const std::string iesData = "IESNA:LM-63-1995\nTILT=NONE\n"
                                    "1 1000 1.0 3 1 1 2 0 0 0\n1.0 1.0 50.0\n"
                                    "0.0 45.0 90.0\n0.0\n1000.0 500.0 0.0\n";
        TEST_ASSERT(writeText(iesPath, iesData), "Failed writing test IES profile");
        const std::string pbrtSrc =
            "WorldBegin\n"
            "LightSource \"goniometric\" \"string filename\" \"test_p31_profile.ies\" "
            "\"rgb I\" [5 5 5]\n"
            "Material \"coateddiffuse\" \"rgb reflectance\" [0.2 0.7 0.3] \"float roughness\" 0.1\n"
            "Shape \"curve\" \"point3 P\" [0 0 0 0 1 0 0 2 0 0 3 0] \"float width0\" 0.2 \"float "
            "width1\" 0.1\n"
            "WorldEnd\n";
        TEST_ASSERT(writeText(pbrtMerge, pbrtSrc), "Failed writing test PBRT merge scene");

        SceneData matMergeBase;
        matMergeBase.materials.push_back(MakeMatteMaterial(Vec3f(0.1f)));
        matMergeBase.materials.push_back(MakeMatteMaterial(Vec3f(0.2f)));
        matMergeBase.materials.push_back(MakeMatteMaterial(Vec3f(0.3f)));
        HostTexture dummyTex{};
        dummyTex.width = 1u;
        dummyTex.height = 1u;
        dummyTex.rgba8 = {255u, 255u, 255u, 255u};
        matMergeBase.textures.push_back(dummyTex);
        matMergeBase.textures.push_back(dummyTex);
        GpuSpherePrim baseSphere{};
        baseSphere.center = Point3f(1.0f, 2.0f, 3.0f);
        baseSphere.radius = 0.5f;
        baseSphere.matId = 1u;
        matMergeBase.spherePrims.push_back(baseSphere);

        const uint32_t matOff = static_cast<uint32_t>(matMergeBase.materials.size());
        const int32_t texOff = static_cast<int32_t>(matMergeBase.textures.size());
        TEST_ASSERT(AppendSceneFromFile(pbrtMerge, &matMergeBase),
                    "AppendSceneFromFile(pbrtMerge) failed");
        bool foundRemappedLayered = false;
        for (size_t mi = matOff; mi < matMergeBase.materials.size(); ++mi) {
            const GpuMaterial& m = matMergeBase.materials[mi];
            if (static_cast<MaterialType>(m.type) == MaterialType::kLayered) {
                TEST_ASSERT(m.layerBottomMatId >= matOff &&
                                m.layerBottomMatId < matMergeBase.materials.size(),
                            "AppendSceneFromFile failed to remap layerBottomMatId");
                foundRemappedLayered = true;
            }
        }
        TEST_ASSERT(foundRemappedLayered, "Expected layered material in appended PBRT scene");
        TEST_ASSERT(matMergeBase.punctualLights.size() == 1u &&
                        matMergeBase.punctualLights[0].ProfileTexId() == texOff,
                    "AppendSceneFromFile failed to remap punctual profileTexId");
        TEST_ASSERT(matMergeBase.curves.size() == 1u && matMergeBase.curves[0].matId >= matOff &&
                        matMergeBase.curves[0].matId < matMergeBase.materials.size(),
                    "AppendSceneFromFile failed to remap curve matId");
        TEST_ASSERT(matMergeBase.spherePrims.size() == 1u &&
                        matMergeBase.spherePrims[0].matId == 1u,
                    "AppendSceneFromFile altered base spherePrims");
    }

    {
        const CameraParams defaultCam{};

        SceneData curveScene;
        GpuCurve cv{};
        cv.p0 = Point3f(8.0f, 18.0f, -6.0f);
        cv.p1 = Point3f(9.0f, 19.0f, -5.0f);
        cv.p2 = Point3f(11.0f, 21.0f, -5.0f);
        cv.p3 = Point3f(12.0f, 22.0f, -4.0f);
        cv.w0 = 0.4f;
        cv.w1 = 0.2f;
        cv.matId = 0u;
        curveScene.curves.push_back(cv);

        CameraParams curveCam = AutoFrameCamera(curveScene);
        const Point3f expCurveCenter(10.0f, 20.0f, -5.0f);
        const Vec3f expCurveDiag(4.4f, 4.4f, 2.4f);
        const float expCurveDist =
            (0.5f * Length(expCurveDiag)) / tanf(0.5f * Radians(42.0f)) * 1.45f;
        TEST_ASSERT(Length(curveCam.lookAt - expCurveCenter) < 1e-3f,
                    "AutoFrameCamera did not center on curve-only scene");
        TEST_ASSERT(Length(curveCam.lookAt - defaultCam.lookAt) > 1.0f,
                    "AutoFrameCamera fell back to default Cornell camera on curve-only scene");
        TEST_ASSERT(fabsf(Length(curveCam.position - curveCam.lookAt) - expCurveDist) < 1e-2f,
                    "AutoFrameCamera distance mismatch for curve-only scene");

        Bounds3f curveExtraBounds;
        ExpandExtraPrimitiveBounds(curveScene.curves, curveScene.curveExts, curveScene.curveMotion,
                                   curveScene.spherePrims, curveScene.analyticPrims,
                                   curveScene.extraPrimTransforms, curveScene.extraPrimMotion,
                                   &curveExtraBounds);
        CWBVHBackend curveAccel;
        curveAccel.SetExtraPrimitiveBounds(curveExtraBounds);
        Bounds3f curveWb = curveAccel.WorldBounds();
        TEST_ASSERT(Length(curveWb.pMin - Point3f(7.8f, 17.8f, -6.2f)) < 1e-4f &&
                        Length(curveWb.pMax - Point3f(12.2f, 22.2f, -3.8f)) < 1e-4f,
                    "CWBVHBackend::WorldBounds() failed to cover curve-only scene");

        SceneData sphereScene;
        GpuSpherePrim sp{};
        sp.center = Point3f(-7.0f, 4.0f, 12.0f);
        sp.radius = 3.0f;
        sp.matId = 0u;
        sphereScene.spherePrims.push_back(sp);

        CameraParams sphereCam = AutoFrameCamera(sphereScene);
        const float expSphereDist =
            (0.5f * Length(Vec3f(6.0f, 6.0f, 6.0f))) / tanf(0.5f * Radians(42.0f)) * 1.45f;
        TEST_ASSERT(Length(sphereCam.lookAt - sp.center) < 1e-3f,
                    "AutoFrameCamera did not center on spherePrim-only scene");
        TEST_ASSERT(fabsf(Length(sphereCam.position - sphereCam.lookAt) - expSphereDist) < 1e-2f,
                    "AutoFrameCamera distance mismatch for spherePrim-only scene");

        Bounds3f sphereExtraBounds;
        ExpandExtraPrimitiveBounds(sphereScene.curves, sphereScene.curveExts,
                                   sphereScene.curveMotion, sphereScene.spherePrims,
                                   sphereScene.analyticPrims, sphereScene.extraPrimTransforms,
                                   sphereScene.extraPrimMotion, &sphereExtraBounds);
        CWBVHBackend sphereAccel;
        sphereAccel.SetExtraPrimitiveBounds(sphereExtraBounds);
        Bounds3f sphereWb = sphereAccel.WorldBounds();
        TEST_ASSERT(Length(sphereWb.pMin - Point3f(-10.0f, 1.0f, 9.0f)) < 1e-4f &&
                        Length(sphereWb.pMax - Point3f(-4.0f, 7.0f, 15.0f)) < 1e-4f,
                    "CWBVHBackend::WorldBounds() failed to cover spherePrim-only scene");
    }

    {
        SceneData microScene;
        microScene.materials.push_back(MakeMatteMaterial(Vec3f(0.8f)));
        const Normal3f nz(0.0f, 0.0f, 1.0f);

        AddTriangle(microScene, Point3f(0.0f, 0.0f, 0.0f), Point3f(5e-5f, 0.0f, 0.0f),
                    Point3f(0.0f, 5e-5f, 0.0f), nz, nz, nz, 0u);
        AddTriangle(microScene, Point3f(1.0f, 2.0f, 3.0f), Point3f(1.0f + 5e-6f, 2.0f, 3.0f),
                    Point3f(1.0f, 2.0f + 5e-6f, 3.0f), nz, nz, nz, 0u);
        AddTriangle(microScene, Point3f(0.0f, 0.0f, 0.0f), Point3f(1.0f, 0.0f, 0.0f),
                    Point3f(2.0f, 0.0f, 0.0f), nz, nz, nz, 0u);
        AddTriangle(microScene, Point3f(0.0f, 0.0f, 0.0f), Point3f(0.0f, 0.0f, 0.0f),
                    Point3f(0.0f, 1.0f, 0.0f), nz, nz, nz, 0u);
        TEST_ASSERT(microScene.mesh.geom.size() == 2u,
                    "AddTriangle failed micro-triangle survival or collinear rejection");
        for (size_t i = 0; i < microScene.mesh.shading.size(); ++i) {
            const Normal3f& gn = microScene.mesh.shading[i].geomNormal;
            TEST_ASSERT(IsFinite(gn) && fabsf(Length(gn) - 1.0f) < 1e-5f && gn.z > 0.9999f,
                        "AddTriangle micro-triangle produced invalid geometric normal");
        }

        const std::string objPath = tmpDir + "/test_p31_micro.obj";
        const std::string plyPath = tmpDir + "/test_p31_micro.ply";
        const std::string pbrtPath = tmpDir + "/test_p31_micro.pbrt";
        const std::string usdPath = tmpDir + "/test_p31_micro.usda";
        TempFileGuard gObj(objPath), gPly(plyPath), gPbrt(pbrtPath), gUsd(usdPath);

        TEST_ASSERT(writeText(objPath, "v 0 0 0\n"
                                       "v 0.00005 0 0\n"
                                       "v 0 0.00005 0\n"
                                       "v 1 0 0\n"
                                       "v 2 0 0\n"
                                       "f 1 2 3\n"
                                       "f 1 4 5\n"),
                    "Failed writing micro OBJ");
        TEST_ASSERT(writeText(plyPath, "ply\n"
                                       "format ascii 1.0\n"
                                       "element vertex 5\n"
                                       "property float x\n"
                                       "property float y\n"
                                       "property float z\n"
                                       "element face 2\n"
                                       "property list uchar int vertex_indices\n"
                                       "end_header\n"
                                       "0 0 0\n"
                                       "0.00005 0 0\n"
                                       "0 0.00005 0\n"
                                       "1 0 0\n"
                                       "2 0 0\n"
                                       "3 0 1 2\n"
                                       "3 0 3 4\n"),
                    "Failed writing micro PLY");
        TEST_ASSERT(writeText(pbrtPath, "WorldBegin\n"
                                        "Material \"matte\" \"rgb Kd\" [0.7 0.7 0.7]\n"
                                        "Shape \"trianglemesh\" \"point P\" "
                                        "[0 0 0 0.00005 0 0 0 0.00005 0 1 0 0 2 0 0] "
                                        "\"integer indices\" [0 1 2 0 3 4]\n"
                                        "WorldEnd\n"),
                    "Failed writing micro PBRT");
        TEST_ASSERT(
            writeText(usdPath,
                      "#usda 1.0\n"
                      "def Mesh \"MicroTri\" {\n"
                      "  point3f[] points = [(0,0,0),(0.00005,0,0),(0,0.00005,0),(1,0,0),(2,0,0)]\n"
                      "  int[] faceVertexCounts = [3, 3]\n"
                      "  int[] faceVertexIndices = [0, 1, 2, 0, 3, 4]\n"
                      "}\n"),
            "Failed writing micro USD");

        auto checkLoaderMicroTri = [](const SceneData& sc, const char* label) -> bool {
            if (sc.mesh.geom.size() != 1u || sc.mesh.shading.size() != 1u) {
                std::fprintf(stderr, "FAIL: %s expected 1 surviving micro-tri, got %zu\n", label,
                             sc.mesh.geom.size());
                return false;
            }
            const TriShading& ts = sc.mesh.shading[0];
            if (!IsFinite(ts.geomNormal) || fabsf(Length(ts.geomNormal) - 1.0f) > 1e-5f ||
                !IsFinite(ts.n0) || fabsf(Length(ts.n0) - 1.0f) > 1e-5f || !IsFinite(ts.n1) ||
                fabsf(Length(ts.n1) - 1.0f) > 1e-5f || !IsFinite(ts.n2) ||
                fabsf(Length(ts.n2) - 1.0f) > 1e-5f) {
                std::fprintf(stderr, "FAIL: %s produced non-unit or non-finite normal\n", label);
                return false;
            }
            return true;
        };

        SceneData objSc;
        TEST_ASSERT(LoadObjScene(objPath, &objSc) && checkLoaderMicroTri(objSc, "OBJ"),
                    "OBJ loader micro-triangle check failed");
        SceneData plySc;
        plySc.materials.push_back(MakeMatteMaterial(Vec3f(0.5f)));
        TEST_ASSERT(LoadPlyMesh(plyPath, Mat4f::Identity(), 0u, Vec3f(0.0f), &plySc) &&
                        checkLoaderMicroTri(plySc, "PLY"),
                    "PLY loader micro-triangle check failed");
        SceneData pbrtSc;
        TEST_ASSERT(LoadPbrtScene(pbrtPath, &pbrtSc) && checkLoaderMicroTri(pbrtSc, "PBRT"),
                    "PBRT loader micro-triangle check failed");
        SceneData usdSc;
        TEST_ASSERT(LoadUsdScene(usdPath, &usdSc) && checkLoaderMicroTri(usdSc, "USD"),
                    "USD loader micro-triangle check failed");
    }

    std::printf("[PASS] TestP31MergeAutoFrameAndMicroTriOracle\n");
    return true;
}

bool TestP31ExtraPrimMathAndBvhOracle() {
    using namespace pbrt;

    {
        SceneData sc;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.5f, 0.2f)));

        GpuCurve cBez{};
        cBez.p0 = Point3f(-0.4f, 0.0f, 0.0f);
        cBez.p1 = Point3f(-0.2f, 0.4f, 0.25f);
        cBez.p2 = Point3f(0.2f, 0.8f, -0.25f);
        cBez.p3 = Point3f(0.4f, 1.2f, 0.0f);
        cBez.w0 = 0.08f;
        cBez.w1 = 0.04f;
        cBez.matId = 0u;
        cBez.flags = PackCurveFlags(CurveBasis::kBezier, CurveType::kCylinder);

        GpuCurve cBsp = cBez;
        cBsp.flags = PackCurveFlags(CurveBasis::kBSpline, CurveType::kCylinder);

        GpuCurve cCr = cBez;
        cCr.flags = PackCurveFlags(CurveBasis::kCatmullRom, CurveType::kFlat);

        GpuCurve cRib{};
        cRib.p0 = Point3f(0.0f, 0.0f, 0.0f);
        cRib.p1 = Point3f(0.0f, 0.33f, 0.0f);
        cRib.p2 = Point3f(0.0f, 0.67f, 0.0f);
        cRib.p3 = Point3f(0.0f, 1.0f, 0.0f);
        cRib.w0 = 0.20f;
        cRib.w1 = 0.20f;
        cRib.matId = 0u;
        cRib.flags = PackCurveFlags(CurveBasis::kBezier, CurveType::kRibbon);

        GpuCurveExt ribExt{};
        ribExt.n0 = Normalize(Normal3f(0.0f, 0.0f, 1.0f));
        ribExt.n1 = Normalize(Normal3f(0.0f, 0.0f, 1.0f));
        ribExt.transformIdx = 0xFFFFFFFFu;
        ribExt.motionIdx = 0xFFFFFFFFu;
        ribExt.objectId = 77u;

        GpuExtraPrimResources res{};
        res.curveExts = &ribExt;
        res.curveExtCount = 1u;

        auto testCurveSelfHit = [&](const GpuCurve& c, const GpuExtraPrimResources* rPtr,
                                    const Point3f& target, const char* label) -> bool {
            Ray ray(Point3f(target.x, target.y, target.z + 2.0f), Vec3f(0.0f, 0.0f, -1.0f), 10.0f);
            ExtraPrimHit hit{};
            if (!IntersectCurvePrim(ray, 0.0f, c, 0u, rPtr, &hit) || !hit.hit) {
                std::fprintf(stderr, "FAIL: %s curve missed expected target\n", label);
                return false;
            }
            if (!(hit.uv.x >= 0.0f && hit.uv.x <= 1.0f && hit.uv.y >= 0.0f && hit.uv.y <= 1.0f)) {
                std::fprintf(stderr, "FAIL: %s curve uv out of [0,1]: (%.3f, %.3f)\n", label,
                             hit.uv.x, hit.uv.y);
                return false;
            }
            if (!IsFinite(hit.ng) || fabsf(Length(hit.ng) - 1.0f) > 1e-4f) {
                std::fprintf(stderr, "FAIL: %s curve normal invalid\n", label);
                return false;
            }
            Vec3f ngVec(hit.ng);
            Vec3f outDirs[4] = {
                ngVec,
                Normalize(ngVec + Vec3f(0.3f, 0.2f, 0.0f)),
                Normalize(ngVec + Vec3f(-0.3f, -0.2f, 0.0f)),
                Normalize(ngVec + Vec3f(0.0f, 0.4f, 0.1f)),
            };
            for (const Vec3f& dOut : outDirs) {
                if (Dot(dOut, hit.ng) <= 0.0f) continue;
                Point3f o2 = OffsetRayOrigin(hit.p, hit.pError, hit.ng, dOut);
                Ray secRay(o2, dOut, 10.0f);
                ExtraPrimHit secHit{};
                if (IntersectCurvePrim(secRay, 0.0f, c, 0u, rPtr, &secHit)) {
                    std::fprintf(stderr, "FAIL: %s curve self-intersected at t=%.6f\n", label,
                                 secHit.t);
                    return false;
                }
            }
            return true;
        };

        Point3f bezMid = EvalCubicBezierPoints(cBez.p0, cBez.p1, cBez.p2, cBez.p3, 0.5f);
        Point3f bspCp[4];
        BSplineToBezier(cBsp.p0, cBsp.p1, cBsp.p2, cBsp.p3, bspCp);
        Point3f bspMid = EvalCubicBezierPoints(bspCp[0], bspCp[1], bspCp[2], bspCp[3], 0.5f);
        Point3f crCp[4];
        CatmullRomToBezier(cCr.p0, cCr.p1, cCr.p2, cCr.p3, crCp);
        Point3f crMid = EvalCubicBezierPoints(crCp[0], crCp[1], crCp[2], crCp[3], 0.5f);

        TEST_ASSERT(testCurveSelfHit(cBez, nullptr, bezMid, "Bezier"), "Bezier curve check failed");
        TEST_ASSERT(testCurveSelfHit(cBsp, nullptr, bspMid, "BSpline"),
                    "BSpline curve check failed");
        TEST_ASSERT(testCurveSelfHit(cCr, nullptr, crMid, "CatmullRom"),
                    "CatmullRom curve check failed");
        TEST_ASSERT(testCurveSelfHit(cRib, &res, Point3f(0.05f, 0.5f, 0.0f), "Ribbon"),
                    "Ribbon curve check failed");

        Ray edgeOnRib(Point3f(-2.0f, 0.5f, 0.0f), Vec3f(1.0f, 0.0f, 0.0f), 10.0f);
        ExtraPrimHit ribMiss{};
        TEST_ASSERT(!IntersectCurvePrim(edgeOnRib, 0.0f, cRib, 0u, &res, &ribMiss),
                    "Ribbon should miss edge-on ray");

        GpuCurve cMot = cRib;
        cMot.flags = PackCurveFlags(CurveBasis::kBezier, CurveType::kCylinder, true, false);
        GpuCurveMotion dm{};
        dm.dp0 = Vec3f(2.0f, 0.0f, 0.0f);
        dm.dp1 = Vec3f(2.0f, 0.0f, 0.0f);
        dm.dp2 = Vec3f(2.0f, 0.0f, 0.0f);
        dm.dp3 = Vec3f(2.0f, 0.0f, 0.0f);
        GpuExtraPrimResources motRes{};
        motRes.curveMotion = &dm;
        motRes.curveMotionCount = 1u;
        motRes.motionTimeStart = 0.0f;
        motRes.motionTimeEnd = 1.0f;
        Ray midMotRay(Point3f(1.0f, 0.5f, 2.0f), Vec3f(0.0f, 0.0f, -1.0f), 10.0f);
        ExtraPrimHit mh0{};
        ExtraPrimHit mhHalf{};
        TEST_ASSERT(!IntersectCurvePrim(midMotRay, 0.0f, cMot, 0u, &motRes, &mh0) &&
                        IntersectCurvePrim(midMotRay, 0.5f, cMot, 0u, &motRes, &mhHalf),
                    "Curve motion blur evaluation failed at t=0.5");
    }

    {
        auto makePrim = [](AnalyticPrimType t, float p0, float p1, float p2, float p3) {
            GpuAnalyticPrim ap{};
            ap.type = static_cast<uint32_t>(t);
            ap.matId = 0u;
            ap.transformIdx = 0xFFFFFFFFu;
            ap.motionIdx = 0xFFFFFFFFu;
            ap.p0 = p0;
            ap.p1 = p1;
            ap.p2 = p2;
            ap.p3 = p3;
            return ap;
        };

        GpuAnalyticPrim pSph = makePrim(AnalyticPrimType::kPartialSphere, 1.0f, -0.5f, 0.5f, kPi);
        ExtraPrimHit h{};
        TEST_ASSERT(IntersectAnalyticPrim(Ray(Point3f(0.0f, 2.0f, 0.0f), Vec3f(0.0f, -1.0f, 0.0f)),
                                          0.0f, pSph, 0u, nullptr, &h) &&
                        fabsf(h.t - 1.0f) < 1e-4f && fabsf(h.ng.y - 1.0f) < 1e-4f,
                    "PartialSphere valid hit failed");
        TEST_ASSERT(!IntersectAnalyticPrim(Ray(Point3f(0.0f, 2.0f, 0.8f), Vec3f(0.0f, -1.0f, 0.0f)),
                                           0.0f, pSph, 0u, nullptr, &h),
                    "PartialSphere zMax clip failed");
        TEST_ASSERT(IntersectAnalyticPrim(Ray(Point3f(0.0f, -2.0f, 0.0f), Vec3f(0.0f, 1.0f, 0.0f)),
                                          0.0f, pSph, 0u, nullptr, &h) &&
                        fabsf(h.t - 3.0f) < 1e-4f,
                    "PartialSphere back-wall interior hit failed");

        GpuAnalyticPrim cyl = makePrim(AnalyticPrimType::kCylinder, 0.5f, -1.0f, 1.0f, 2.0f * kPi);
        TEST_ASSERT(IntersectAnalyticPrim(Ray(Point3f(2.0f, 0.0f, 0.2f), Vec3f(-1.0f, 0.0f, 0.0f)),
                                          0.0f, cyl, 1u, nullptr, &h) &&
                        fabsf(h.t - 1.5f) < 1e-4f && fabsf(h.ng.x - 1.0f) < 1e-4f,
                    "Cylinder hit failed");
        TEST_ASSERT(!IntersectAnalyticPrim(Ray(Point3f(2.0f, 0.0f, 1.5f), Vec3f(-1.0f, 0.0f, 0.0f)),
                                           0.0f, cyl, 1u, nullptr, &h),
                    "Cylinder zMax clip failed");

        GpuAnalyticPrim cone = makePrim(AnalyticPrimType::kCone, 1.0f, 2.0f, 2.0f * kPi, 0.0f);
        TEST_ASSERT(IntersectAnalyticPrim(Ray(Point3f(2.0f, 0.0f, 1.0f), Vec3f(-1.0f, 0.0f, 0.0f)),
                                          0.0f, cone, 2u, nullptr, &h) &&
                        fabsf(h.t - 1.5f) < 1e-4f && h.ng.x > 0.8f && h.ng.z > 0.4f,
                    "Cone hit/normal failed");
        TEST_ASSERT(!IntersectAnalyticPrim(Ray(Point3f(2.0f, 0.0f, 2.2f), Vec3f(-1.0f, 0.0f, 0.0f)),
                                           0.0f, cone, 2u, nullptr, &h),
                    "Cone above-apex clip failed");

        GpuAnalyticPrim disk = makePrim(AnalyticPrimType::kDisk, 0.5f, 1.0f, 0.4f, kPi);
        TEST_ASSERT(IntersectAnalyticPrim(Ray(Point3f(0.0f, 0.7f, 2.0f), Vec3f(0.0f, 0.0f, -1.0f)),
                                          0.0f, disk, 3u, nullptr, &h) &&
                        fabsf(h.t - 1.5f) < 1e-4f && fabsf(h.ng.z - 1.0f) < 1e-4f,
                    "Disk valid annulus hit failed");
        TEST_ASSERT(!IntersectAnalyticPrim(Ray(Point3f(0.0f, 0.2f, 2.0f), Vec3f(0.0f, 0.0f, -1.0f)),
                                           0.0f, disk, 3u, nullptr, &h),
                    "Disk innerRadius hole clip failed");
        TEST_ASSERT(
            !IntersectAnalyticPrim(Ray(Point3f(0.0f, -0.7f, 2.0f), Vec3f(0.0f, 0.0f, -1.0f)), 0.0f,
                                   disk, 3u, nullptr, &h),
            "Disk phiMax clip failed");

        GpuAnalyticPrim para =
            makePrim(AnalyticPrimType::kParaboloid, 1.0f, 0.0f, 1.0f, 2.0f * kPi);
        TEST_ASSERT(IntersectAnalyticPrim(Ray(Point3f(2.0f, 0.0f, 0.25f), Vec3f(-1.0f, 0.0f, 0.0f)),
                                          0.0f, para, 4u, nullptr, &h) &&
                        fabsf(h.t - 1.5f) < 1e-4f && h.ng.x > 0.5f && h.ng.z < -0.5f,
                    "Paraboloid hit/normal failed");

        GpuAnalyticPrim ptDisc = makePrim(AnalyticPrimType::kPoint, 0.0f, 0.0f, 0.0f, 0.3f);
        ptDisc.q0 = 0.0f;
        ptDisc.q1 = 0.0f;
        ptDisc.q2 = 1.0f;
        TEST_ASSERT(IntersectAnalyticPrim(Ray(Point3f(0.1f, 0.1f, 2.0f), Vec3f(0.0f, 0.0f, -1.0f)),
                                          0.0f, ptDisc, 5u, nullptr, &h) &&
                        fabsf(h.t - 2.0f) < 1e-4f && fabsf(h.ng.z - 1.0f) < 1e-4f,
                    "Point oriented disc splat failed");
        GpuAnalyticPrim ptSph = makePrim(AnalyticPrimType::kPoint, 0.0f, 0.0f, 0.0f, 0.3f);
        TEST_ASSERT(IntersectAnalyticPrim(Ray(Point3f(0.0f, 0.0f, 2.0f), Vec3f(0.0f, 0.0f, -1.0f)),
                                          0.0f, ptSph, 6u, nullptr, &h) &&
                        fabsf(h.t - 1.7f) < 1e-4f,
                    "Point spherical splat failed");

        Mat4f m0 = Mat4f::Translate(Vec3f(0.0f, 0.0f, 0.0f));
        Mat4f m1 = Mat4f::Translate(Vec3f(2.0f, 0.0f, 0.0f)) *
                   Mat4f::Rotate(90.0f, Vec3f(0.0f, 1.0f, 0.0f));
        GpuExtraPrimMotion mot{};
        mot.startSrt = DecomposeAffine3x4ToSRT(m0.Data(), 0.0f);
        mot.endSrt = DecomposeAffine3x4ToSRT(m1.Data(), 1.0f);
        GpuAnalyticPrim movCyl = cyl;
        movCyl.motionIdx = 0u;
        GpuExtraPrimResources mRes{};
        mRes.motionTransforms = &mot;
        mRes.motionTransformCount = 1u;
        Ray hitMid(Point3f(1.0f, 2.0f, 0.0f), Vec3f(0.0f, -1.0f, 0.0f), 10.0f);
        ExtraPrimHit hMov{};
        TEST_ASSERT(!IntersectAnalyticPrim(hitMid, 0.0f, movCyl, 0u, &mRes, &hMov) &&
                        IntersectAnalyticPrim(hitMid, 0.5f, movCyl, 0u, &mRes, &hMov) &&
                        fabsf(hMov.t - 1.5f) < 1e-3f,
                    "Analytic SLERP motion blur hit failed");
    }

    {
        SceneData sc;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.7f)));
        uint32_t rng = 0x12345678u;
        auto rand01 = [&]() -> float {
            rng ^= rng << 13u;
            rng ^= rng >> 17u;
            rng ^= rng << 5u;
            return static_cast<float>(rng & 0x00FFFFFFu) * (1.0f / 16777216.0f);
        };

        for (int i = 0; i < 200; ++i) {
            Point3f c((rand01() - 0.5f) * 20.0f, (rand01() - 0.5f) * 20.0f,
                      (rand01() - 0.5f) * 20.0f);
            sc.spherePrims.push_back(GpuSpherePrim{c, 0.15f + 0.15f * rand01(), 0u, 0u, 0u, 0u});
        }
        for (int i = 0; i < 200; ++i) {
            Point3f base((rand01() - 0.5f) * 20.0f, (rand01() - 0.5f) * 20.0f,
                         (rand01() - 0.5f) * 20.0f);
            GpuCurve cv{};
            cv.p0 = base;
            cv.p1 = base + Vec3f(0.1f, 0.25f, 0.05f);
            cv.p2 = base + Vec3f(-0.1f, 0.5f, -0.05f);
            cv.p3 = base + Vec3f(0.05f, 0.75f, 0.0f);
            cv.w0 = 0.08f;
            cv.w1 = 0.05f;
            cv.matId = 0u;
            CurveBasis b = static_cast<CurveBasis>(i % 3);
            CurveType t = static_cast<CurveType>(i % 2);
            cv.flags = PackCurveFlags(b, t);
            sc.curves.push_back(cv);
        }
        for (int i = 0; i < 200; ++i) {
            Mat4f xfMat = Mat4f::Translate(Vec3f(
                (rand01() - 0.5f) * 20.0f, (rand01() - 0.5f) * 20.0f, (rand01() - 0.5f) * 20.0f));
            GpuExtraPrimTransform xf{};
            Mat4f inv = xfMat.Inverse();
            for (int k = 0; k < 12; ++k) {
                xf.objToWorld[k] = xfMat.m[k];
                xf.worldToObj[k] = inv.m[k];
            }
            uint32_t xfIdx = static_cast<uint32_t>(sc.extraPrimTransforms.size());
            sc.extraPrimTransforms.push_back(xf);

            GpuAnalyticPrim ap{};
            ap.type = static_cast<uint32_t>(i % 6);
            ap.matId = 0u;
            ap.transformIdx = xfIdx;
            ap.motionIdx = 0xFFFFFFFFu;
            if (ap.type == static_cast<uint32_t>(AnalyticPrimType::kPartialSphere)) {
                ap.p0 = 0.25f;
                ap.p1 = -0.2f;
                ap.p2 = 0.2f;
                ap.p3 = 1.5f * kPi;
            } else if (ap.type == static_cast<uint32_t>(AnalyticPrimType::kCylinder)) {
                ap.p0 = 0.2f;
                ap.p1 = -0.3f;
                ap.p2 = 0.3f;
                ap.p3 = 2.0f * kPi;
            } else if (ap.type == static_cast<uint32_t>(AnalyticPrimType::kCone)) {
                ap.p0 = 0.25f;
                ap.p1 = 0.5f;
                ap.p2 = 2.0f * kPi;
            } else if (ap.type == static_cast<uint32_t>(AnalyticPrimType::kDisk)) {
                ap.p0 = 0.0f;
                ap.p1 = 0.3f;
                ap.p2 = 0.08f;
                ap.p3 = 2.0f * kPi;
            } else if (ap.type == static_cast<uint32_t>(AnalyticPrimType::kParaboloid)) {
                ap.p0 = 0.25f;
                ap.p1 = 0.0f;
                ap.p2 = 0.4f;
                ap.p3 = 2.0f * kPi;
            } else {
                ap.p0 = 0.0f;
                ap.p1 = 0.0f;
                ap.p2 = 0.0f;
                ap.p3 = 0.2f;
            }
            sc.analyticPrims.push_back(ap);
        }

        std::vector<GpuExtraPrimBvhNode> nodes;
        std::vector<uint32_t> refs;
        Bounds3f wb;
        BuildExtraPrimBVH(sc, &nodes, &refs, &wb);
        TEST_ASSERT(!nodes.empty() && refs.size() == 600u, "BuildExtraPrimBVH count mismatch");

        GpuExtraPrimResources bvhRes{};
        bvhRes.bvhNodes = nodes.data();
        bvhRes.bvhPrimRefs = refs.data();
        bvhRes.curves = sc.curves.data();
        bvhRes.spheres = sc.spherePrims.data();
        bvhRes.bvhNodeCount = static_cast<uint32_t>(nodes.size());
        bvhRes.curveCount = static_cast<uint32_t>(sc.curves.size());
        bvhRes.sphereCount = static_cast<uint32_t>(sc.spherePrims.size());
        bvhRes.analyticPrims = sc.analyticPrims.data();
        bvhRes.analyticPrimCount = static_cast<uint32_t>(sc.analyticPrims.size());
        bvhRes.transforms = sc.extraPrimTransforms.data();
        bvhRes.transformCount = static_cast<uint32_t>(sc.extraPrimTransforms.size());

        GpuExtraPrimResources bruteRes = bvhRes;
        bruteRes.bvhNodes = nullptr;
        bruteRes.bvhNodeCount = 0u;

        uint64_t totalVisited = 0ull;
        uint32_t hitCount = 0u;
        constexpr uint32_t kTestRays = 400u;
        for (uint32_t r = 0u; r < kTestRays; ++r) {
            Point3f orig((rand01() - 0.5f) * 24.0f, (rand01() - 0.5f) * 24.0f, -15.0f);
            Point3f dst((rand01() - 0.5f) * 16.0f, (rand01() - 0.5f) * 16.0f, 15.0f);
            Ray ray(orig, Normalize(dst - orig), 100.0f);

            uint32_t visited = 0u;
            ExtraPrimHit hBvh{};
            IntersectExtraPrimitivesBVH(ray, 0.0f, &bvhRes, &hBvh, 0xFFu, &visited);
            ExtraPrimHit hBrute{};
            IntersectExtraPrimitivesBVH(ray, 0.0f, &bruteRes, &hBrute);
            totalVisited += visited;
            TEST_ASSERT(hBvh.hit == hBrute.hit, "ExtraPrim BVH hit/miss mismatch vs brute force");
            if (hBvh.hit) {
                ++hitCount;
                TEST_ASSERT(hBvh.primRef == hBrute.primRef && fabsf(hBvh.t - hBrute.t) < 1e-4f,
                            "ExtraPrim BVH closest hit mismatch vs brute force");
            }
            bool occBvh = OccludedExtraPrimitivesBVH(ray, 0.0f, &bvhRes);
            TEST_ASSERT(occBvh == hBrute.hit, "OccludedExtraPrimitivesBVH mismatch");
        }
        double avgVisited = static_cast<double>(totalVisited) / static_cast<double>(kTestRays);
        TEST_ASSERT(hitCount >= 20u && avgVisited < 45.0,
                    "ExtraPrim BVH expected O(log N) node visits << 600 prims");
        std::printf("  [INFO] ExtraPrim BVH 600 prims: hits=%u/%u, avgNodesVisited=%.2f\n",
                    hitCount, kTestRays, avgVisited);
    }

    {
        const std::string tmpDir = std::string(PBRT_SOURCE_DIR) + "/build";
        const std::string pA = tmpDir + "/test_p31_extra_a.pbrt";
        const std::string pB = tmpDir + "/test_p31_extra_b.pbrt";
        TempFileGuard gA(pA), gB(pB);
        auto writeFile = [](const std::string& p, const std::string& s) {
            std::ofstream ofs(p, std::ios::binary);
            if (!ofs) return false;
            ofs << s;
            return static_cast<bool>(ofs);
        };
        const std::string srcA =
            "WorldBegin\n"
            "Material \"matte\" \"rgb Kd\" [0.7 0.2 0.2]\n"
            "Shape \"curve\" \"string basis\" \"bspline\" \"string type\" \"ribbon\" "
            "\"point P\" [0 0 0 0 0.3 0 0 0.7 0 0 1 0] "
            "\"normal N\" [0 0 1 0 0 1] \"float width\" 0.1\n"
            "Translate 1 0 0\n"
            "Shape \"cylinder\" \"float radius\" 0.5 \"float zmin\" -0.5 \"float zmax\" 0.5\n"
            "Shape \"cone\" \"float radius\" 0.4 \"float height\" 0.8\n"
            "Shape \"paraboloid\" \"float radius\" 0.4 \"float zmin\" 0.0 \"float zmax\" 0.6\n"
            "Shape \"sphere\" \"float radius\" 0.5 \"float zmin\" -0.25 \"float zmax\" 0.25\n"
            "Shape \"disk\" \"float radius\" 0.5 \"float innerradius\" 0.2 \"float phimax\" 180\n"
            "WorldEnd\n";
        const std::string srcB =
            "WorldBegin\n"
            "Material \"matte\" \"rgb Kd\" [0.2 0.7 0.2]\n"
            "Translate -2 0 0\n"
            "Shape \"cylinder\" \"float radius\" 0.3 \"float zmin\" -0.4 \"float zmax\" 0.4\n"
            "WorldEnd\n";
        TEST_ASSERT(writeFile(pA, srcA) && writeFile(pB, srcB), "Failed writing test PBRT files");

        SceneData merged;
        TEST_ASSERT(LoadScenesFromFiles({pA, pB}, &merged), "LoadScenesFromFiles failed");
        TEST_ASSERT(merged.curves.size() == 1u && merged.curveExts.size() == 1u &&
                        GetCurveBasis(merged.curves[0].flags) == CurveBasis::kBSpline &&
                        GetCurveType(merged.curves[0].flags) == CurveType::kRibbon,
                    "PBRT curve basis/type/ribbon parsing failed");
        TEST_ASSERT(merged.analyticPrims.size() == 6u && merged.extraPrimTransforms.size() == 6u &&
                        merged.analyticPrims[5].transformIdx == 5u &&
                        merged.analyticPrims[5].matId > merged.analyticPrims[0].matId,
                    "PBRT analytic shapes or AppendSceneFromFile remapping failed");
    }

    std::printf("[PASS] TestP31ExtraPrimMathAndBvhOracle\n");
    return true;
}

bool TestP31HierarchyAndInstanceMasksHostOracle() {
    {
        TEST_ASSERT(GetRayVisMask(0u) == kVisAll, "Legacy depthState=0 must default to kVisAll");
        uint32_t stCam = MakeRayDepthState(2u, 1u, 3u, kVisCamera);
        TEST_ASSERT(UnpackSurfaceDepth(stCam) == 2u && UnpackPassThroughCount(stCam) == 1u &&
                        UnpackVolDepth(stCam) == 3u && GetRayVisMask(stCam) == kVisCamera,
                    "MakeRayDepthState round-trip mismatch");
        uint32_t stPass = IncrementPassThroughCount(stCam);
        TEST_ASSERT(UnpackPassThroughCount(stPass) == 2u && GetRayVisMask(stPass) == kVisCamera,
                    "Pass-through increment must preserve rayVisMask");
        uint32_t stGlossy = WithRayVisMask(IncrementSurfaceDepth(stCam), kVisGlossy);
        TEST_ASSERT(UnpackSurfaceDepth(stGlossy) == 3u && GetRayVisMask(stGlossy) == kVisGlossy,
                    "WithRayVisMask bounce update mismatch");

        TEST_ASSERT(GetInstanceVisMask(kInstFlagNone) == kVisAll,
                    "Legacy instance flags=0 must default to kVisAll");
        TEST_ASSERT(GetInstanceVisMask(PackInstanceVisMask(0u)) == 0u,
                    "Explicit zero visibility mask must unpack as 0");
        uint8_t customMask = static_cast<uint8_t>(kVisGlossy | kVisShadow);
        uint32_t packedInst = kInstFlagFlipWinding | PackInstanceVisMask(customMask);
        TEST_ASSERT((packedInst & kInstFlagFlipWinding) != 0u &&
                        GetInstanceVisMask(packedInst) == customMask,
                    "Instance visibility mask packing collided with lower flags");
    }

    {
        SceneData sc;
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.5f)));
        sc.materials.push_back(MakeMatteMaterial(Vec3f(0.9f, 0.1f, 0.1f)));
        GpuMaterial alphaMat = MakeMatteMaterial(Vec3f(0.1f, 0.8f, 0.1f));
        alphaMat.flags |= kMatFlagAlphaMask;
        sc.materials.push_back(alphaMat);

        SceneData tmpBox;
        tmpBox.materials = sc.materials;
        AddBox(tmpBox, Point3f(-0.5f), Point3f(0.5f), Point3f(0.0f), 0.0f, 0u);
        sc.blasMeshes.push_back(std::move(tmpBox.mesh));

        HostInstanceGroup gLeaf;
        HostInstanceDesc leaf0{};
        leaf0.blasIdx = 0u;
        leaf0.objToWorld = Mat4f::Translate(Vec3f(1.0f, 0.0f, 0.0f));
        leaf0.materialOverride = 1u;
        leaf0.visibilityMask = static_cast<uint8_t>(kVisAll & ~kVisShadow);
        leaf0.objectIdOverride = 77u;
        gLeaf.leafInstances.push_back(leaf0);

        HostInstanceDesc leaf1{};
        leaf1.blasIdx = 0u;
        leaf1.objToWorld = Mat4f::Translate(Vec3f(0.0f, 2.0f, 0.0f));
        leaf1.materialOverride = kNoMaterialOverride;
        leaf1.visibilityMask = static_cast<uint8_t>(kVisCamera | kVisGlossy);
        gLeaf.leafInstances.push_back(leaf1);

        HostInstanceGroup gMid;
        HostChildGroupRef refA{};
        refA.groupIdx = 0u;
        refA.localToParent = Mat4f::Translate(Vec3f(0.0f, 0.0f, 3.0f));
        refA.materialOverride = kNoMaterialOverride;
        refA.visibilityMask = static_cast<uint8_t>(kVisAll & ~kVisCamera);
        gMid.childGroups.push_back(refA);

        HostChildGroupRef refB{};
        refB.groupIdx = 0u;
        refB.localToParent =
            Mat4f::Translate(Vec3f(0.0f, 0.0f, -3.0f)) * Mat4f::Scale(Vec3f(2.0f, 2.0f, 2.0f));
        refB.materialOverride = 2u;
        refB.visibilityMask = kVisAll;
        refB.objectIdOverride = 900u;
        gMid.childGroups.push_back(refB);

        HostInstanceGroup gRoot;
        HostChildGroupRef refRoot{};
        refRoot.groupIdx = 1u;
        refRoot.localToParent = Mat4f::Translate(Vec3f(10.0f, 0.0f, 0.0f));
        gRoot.childGroups.push_back(refRoot);

        sc.instanceGroups.push_back(gLeaf);
        sc.instanceGroups.push_back(gMid);
        sc.instanceGroups.push_back(gRoot);

        HostGroupInstance rootInst{};
        rootInst.groupIdx = 2u;
        rootInst.objToWorld = Mat4f::Translate(Vec3f(0.0f, 5.0f, 0.0f));
        rootInst.keyTransforms = {
            Mat4f::Translate(Vec3f(0.0f, 5.0f, 0.0f)),
            Mat4f::Translate(Vec3f(0.0f, 8.0f, 0.0f)),
        };
        sc.groupInstances.push_back(rootInst);

        std::vector<HostInstanceDesc> flat;
        InstanceKeyframesByTime keyXforms;
        FlattenInstanceHierarchies(sc, &flat, &keyXforms);
        TEST_ASSERT(flat.size() == 4u, "Expected 4 flattened leaves from 3-level DAG");
        TEST_ASSERT(keyXforms.size() == 2u && keyXforms[0].size() == 4u &&
                        keyXforms[1].size() == 4u,
                    "Expected 2 composed motion keyframes for all 4 flattened leaves");

        Point3f p0 = flat[0].objToWorld.TransformPoint(Point3f(0.0f));
        TEST_ASSERT(fabsf(p0.x - 11.0f) < 1e-4f && fabsf(p0.y - 5.0f) < 1e-4f &&
                        fabsf(p0.z - 3.0f) < 1e-4f,
                    "3-level composed transform mismatch for flat[0]");
        Point3f p0Key1 = keyXforms[1][0].TransformPoint(Point3f(0.0f));
        TEST_ASSERT(fabsf(p0Key1.x - 11.0f) < 1e-4f && fabsf(p0Key1.y - 8.0f) < 1e-4f &&
                        fabsf(p0Key1.z - 3.0f) < 1e-4f,
                    "Composed motion keyframe 1 mismatch for flat[0]");
        TEST_ASSERT(flat[0].materialOverride == 1u && !flat[0].forceAlphaTest &&
                        flat[0].objectIdOverride == 77u,
                    "Leaf material/objectId inheritance mismatch for flat[0]");
        uint8_t expMask0 = static_cast<uint8_t>(kVisAll & ~kVisCamera & ~kVisShadow);
        TEST_ASSERT(flat[0].visibilityMask == expMask0,
                    "Composed visibilityMask bitwise AND mismatch for flat[0]");

        TEST_ASSERT(flat[1].visibilityMask == kVisGlossy &&
                        flat[1].materialOverride == kNoMaterialOverride,
                    "Composed visibilityMask mismatch for flat[1]");

        Point3f p2 = flat[2].objToWorld.TransformPoint(Point3f(0.0f));
        TEST_ASSERT(fabsf(p2.x - 12.0f) < 1e-4f && fabsf(p2.y - 5.0f) < 1e-4f &&
                        fabsf(p2.z + 3.0f) < 1e-4f,
                    "3-level scale+translate composition mismatch for flat[2]");
        TEST_ASSERT(flat[2].materialOverride == 2u && flat[2].forceAlphaTest &&
                        flat[2].objectIdOverride == 900u,
                    "Outer explicit materialOverride/objectIdOverride must override inner leaf");

        CameraParams autoCam = AutoFrameCamera(sc);
        TEST_ASSERT(autoCam.lookAt.x > 8.0f && autoCam.lookAt.y > 3.0f,
                    "AutoFrameCamera did not include nested groupInstances");

        SceneData mixedKeys = sc;
        mixedKeys.instances.push_back(
            HostInstanceDesc{0u, Mat4f::Translate(Vec3f(0.0f, 0.0f, 0.0f))});
        mixedKeys.instanceKeyTransforms = {
            {Mat4f::Translate(Vec3f(0.0f, 0.0f, 0.0f))},
            {Mat4f::Translate(Vec3f(2.0f, 0.0f, 0.0f))},
            {Mat4f::Translate(Vec3f(4.0f, 0.0f, 0.0f))},
        };
        std::vector<HostInstanceDesc> flatMixed;
        InstanceKeyframesByTime keysMixed;
        FlattenInstanceHierarchies(mixedKeys, &flatMixed, &keysMixed);
        TEST_ASSERT(flatMixed.size() == 5u && keysMixed.size() == 3u && keysMixed[1].size() == 5u,
                    "Mixed 3-key direct + 2-key group flatten did not produce 3 keys for 5 leaves");
        Point3f midGroupLeaf = keysMixed[1][1].TransformPoint(Point3f(0.0f));
        TEST_ASSERT(fabsf(midGroupLeaf.x - 11.0f) < 1e-4f && fabsf(midGroupLeaf.y - 6.5f) < 1e-4f &&
                        fabsf(midGroupLeaf.z - 3.0f) < 1e-4f,
                    "Mixed-key resampled group leaf midpoint transform mismatch");

        auto makeFpInputs = [&](const std::vector<HostInstanceDesc>& insts) {
            SceneAccelBuildInputs in{};
            in.accel.staticMesh = &sc.mesh;
            in.accel.blasMeshes = &sc.blasMeshes;
            in.accel.instances = &insts;
            in.areaLights = &sc.areaLights;
            return in;
        };
        uint64_t fpBase = ComputeSceneAccelFingerprint(makeFpInputs(flat));
        std::vector<HostInstanceDesc> flatMat = flat;
        flatMat[0].materialOverride = 0u;
        uint64_t fpMat = ComputeSceneAccelFingerprint(makeFpInputs(flatMat));
        std::vector<HostInstanceDesc> flatVis = flat;
        flatVis[0].visibilityMask = kVisCamera;
        uint64_t fpVis = ComputeSceneAccelFingerprint(makeFpInputs(flatVis));
        std::vector<HostInstanceDesc> flatObj = flat;
        flatObj[0].objectIdOverride = 1234u;
        uint64_t fpObj = ComputeSceneAccelFingerprint(makeFpInputs(flatObj));
        TEST_ASSERT(fpBase != fpMat && fpBase != fpVis && fpBase != fpObj,
                    "ComputeSceneAccelFingerprint must hash materialOverride, visibilityMask, and "
                    "objectIdOverride");
    }

    {
        SceneData cyc;
        cyc.materials.push_back(MakeMatteMaterial(Vec3f(0.6f)));
        SceneData tmp;
        tmp.materials = cyc.materials;
        AddBox(tmp, Point3f(-0.5f), Point3f(0.5f), Point3f(0.0f), 0.0f, 0u);
        cyc.blasMeshes.push_back(std::move(tmp.mesh));

        HostInstanceGroup gA;
        gA.leafInstances.push_back(HostInstanceDesc{0u, Mat4f::Identity()});
        gA.childGroups.push_back(HostChildGroupRef{1u, Mat4f::Translate(Vec3f(1.0f, 0.0f, 0.0f))});

        HostInstanceGroup gB;
        gB.leafInstances.push_back(HostInstanceDesc{0u, Mat4f::Identity()});
        gB.childGroups.push_back(HostChildGroupRef{0u, Mat4f::Translate(Vec3f(1.0f, 0.0f, 0.0f))});

        HostInstanceGroup gC;
        gC.leafInstances.push_back(HostInstanceDesc{0u, Mat4f::Identity()});
        gC.childGroups.push_back(HostChildGroupRef{2u, Mat4f::Identity()});

        cyc.instanceGroups = {gA, gB, gC};
        cyc.groupInstances.push_back(HostGroupInstance{0u, Mat4f::Identity()});
        cyc.groupInstances.push_back(HostGroupInstance{2u, Mat4f::Identity()});

        std::vector<HostInstanceDesc> flatCyc;
        FlattenInstanceHierarchies(cyc, &flatCyc);
        TEST_ASSERT(flatCyc.size() == 3u,
                    "Cyclic instance groups must terminate safely and emit each visited leaf once");
    }

    {
        const std::string tmpGltf =
            std::string(PBRT_SOURCE_DIR) + "/build/test_p31_hier_append.gltf";
        const std::string tmpBin = std::string(PBRT_SOURCE_DIR) + "/build/test_p31_hier_append.bin";
        TempFileGuard guardGltf(tmpGltf);
        TempFileGuard guardBin(tmpBin);
        {
            const float verts[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
            std::ofstream bofs(tmpBin, std::ios::binary);
            bofs.write(reinterpret_cast<const char*>(verts), sizeof(verts));
        }
        {
            std::ofstream ofs(tmpGltf, std::ios::binary);
            ofs << "{\n"
                << "  \"asset\": { \"version\": \"2.0\" },\n"
                << "  \"buffers\": [{ \"uri\": \"test_p31_hier_append.bin\", \"byteLength\": 36 "
                   "}],\n"
                << "  \"bufferViews\": [{ \"buffer\": 0, \"byteOffset\": 0, \"byteLength\": 36 "
                   "}],\n"
                << "  \"accessors\": [{ \"bufferView\": 0, \"componentType\": 5126, \"count\": 3, "
                   "\"type\": \"VEC3\", \"min\": [0,0,0], \"max\": [1,1,0] }],\n"
                << "  \"meshes\": [{ \"primitives\": [{ \"attributes\": { \"POSITION\": 0 } }] "
                   "}],\n"
                << "  \"nodes\": [\n"
                << "    { \"mesh\": 0, \"translation\": [0, 0, 0] },\n"
                << "    { \"mesh\": 0, \"translation\": [1, 0, 0] },\n"
                << "    { \"mesh\": 0, \"translation\": [2, 0, 0] },\n"
                << "    { \"mesh\": 0, \"translation\": [3, 0, 0] },\n"
                << "    { \"mesh\": 0, \"translation\": [4, 0, 0] },\n"
                << "    { \"mesh\": 0, \"translation\": [5, 0, 0] },\n"
                << "    { \"mesh\": 0, \"translation\": [6, 0, 0] },\n"
                << "    { \"mesh\": 0, \"translation\": [7, 0, 0] }\n"
                << "  ],\n"
                << "  \"scenes\": [{ \"nodes\": [0, 1, 2, 3, 4, 5, 6, 7] }],\n"
                << "  \"scene\": 0\n"
                << "}\n";
        }
        SceneData dst;
        dst.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.2f, 0.2f)));
        SceneData tmp;
        tmp.materials = dst.materials;
        AddBox(tmp, Point3f(-0.2f), Point3f(0.2f), Point3f(0.0f), 0.0f, 0u);
        dst.blasMeshes.push_back(std::move(tmp.mesh));

        HostInstanceGroup g0;
        HostInstanceDesc l0{};
        l0.blasIdx = 0u;
        l0.materialOverride = 0u;
        g0.leafInstances.push_back(l0);
        dst.instanceGroups.push_back(g0);
        dst.groupInstances.push_back(
            HostGroupInstance{0u, Mat4f::Translate(Vec3f(-2.0f, 0.0f, 0.0f))});

        TEST_ASSERT(AppendSceneFromFile(tmpGltf, &dst), "AppendSceneFromFile failed");
        TEST_ASSERT(dst.instanceGroups.size() == 1u && dst.groupInstances.size() == 1u &&
                        dst.blasMeshes.size() == 2u && dst.instances.size() == 8u &&
                        dst.instances[0].blasIdx == 1u,
                    "AppendSceneFromFile did not preserve groups and remap appended BLAS indices");

        std::vector<HostInstanceDesc> flatMerged;
        FlattenInstanceHierarchies(dst, &flatMerged);
        TEST_ASSERT(flatMerged.size() == 9u,
                    "Expected 9 flattened instances (8 direct + 1 from group) after append");
    }

    {
        HostInstanceDesc staticDesc{};
        staticDesc.objToWorld = Mat4f::Identity();
        staticDesc.isStaticMesh = true;
        GpuInstance staticInst = BuildGpuInstance(staticDesc, 0u, 0u, 0u);
        HostInstanceDesc dynDesc{};
        dynDesc.objToWorld = Mat4f::Translate(Vec3f(2.0f, 0.0f, 0.0f));
        GpuInstance dynInst = BuildGpuInstance(dynDesc, 0u, 0u, 0u);

        GpuDecomposedTransform keys[2]{};
        keys[0] = DecomposeAffine3x4ToSRT(
            Affine3x4::FromMat4f(Mat4f::Translate(Vec3f(2.0f, 0.0f, 0.0f))).Data(), 0.0f);
        keys[1] = DecomposeAffine3x4ToSRT(
            Affine3x4::FromMat4f(Mat4f::Translate(Vec3f(6.0f, 0.0f, 0.0f))).Data(), 1.0f);
        GpuMotionKeyRange range{0u, 2u};
        GpuMotionResources motionRes{};
        motionRes.instKeys = keys;
        motionRes.instKeyRanges = &range;
        motionRes.instCount = 1u;

        uint32_t matOv[1] = {7u};
        GpuInstanceExtResources extRes{};
        extRes.matOverrides = matOv;
        extRes.count = 1u;

        float o2w[12]{};
        float w2o[12]{};
        uint32_t staticCid = 0u;
        bool staticMoved = LoadInstanceMats(staticInst, &motionRes, 0.5f, o2w, w2o, &staticCid);
        TEST_ASSERT(!staticMoved && staticCid == kInvalidIndex && fabsf(o2w[3]) < 1e-6f &&
                        ResolveInstanceMatId(3u, staticCid, &extRes) == 3u,
                    "kInstFlagStaticMesh must mask canonicalInstId to kInvalidIndex and ignore "
                    "motion keys and instance overrides");

        uint32_t dynCid = kInvalidIndex;
        bool dynMoved = LoadInstanceMats(dynInst, &motionRes, 0.5f, o2w, w2o, &dynCid);
        TEST_ASSERT(dynMoved && dynCid == 0u && fabsf(o2w[3] - 4.0f) < 1e-4f &&
                        ResolveInstanceMatId(3u, dynCid, &extRes) == 7u,
                    "Non-static instance must evaluate motion keys and apply material override");
    }

    std::printf("[PASS] TestP31HierarchyAndInstanceMasksHostOracle\n");
    return true;
}

bool TestP31SubdivDisplaceAndLoadersOracle() {
    auto makeUnitCubePoly = [](float creaseSharpness) -> HostPolyMesh {
        HostPolyMesh cube;
        cube.positions = {
            {-1.0f, -1.0f, -1.0f}, {1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, -1.0f}, {-1.0f, 1.0f, -1.0f},
            {-1.0f, -1.0f, 1.0f},  {1.0f, -1.0f, 1.0f},  {1.0f, 1.0f, 1.0f},  {-1.0f, 1.0f, 1.0f},
        };
        cube.faceVertexCounts = {4u, 4u, 4u, 4u, 4u, 4u};
        cube.faceVertexIndices = {
            4u, 5u, 6u, 7u, 1u, 0u, 3u, 2u, 5u, 1u, 2u, 6u,
            0u, 4u, 7u, 3u, 7u, 6u, 2u, 3u, 0u, 1u, 5u, 4u,
        };
        cube.faceMatIds = {0u, 0u, 0u, 0u, 0u, 0u};
        if (creaseSharpness > 0.0f) {
            const uint32_t edges[12][2] = {
                {0u, 1u}, {1u, 2u}, {2u, 3u}, {3u, 0u}, {4u, 5u}, {5u, 6u},
                {6u, 7u}, {7u, 4u}, {0u, 4u}, {1u, 5u}, {2u, 6u}, {3u, 7u},
            };
            for (const auto& e : edges) {
                cube.creases.push_back({e[0], e[1], creaseSharpness});
            }
        }
        return cube;
    };

    auto maxCornerRadius = [](const HostPolyMesh& pm) -> float {
        float r = 0.0f;
        for (size_t i = 0u; i < std::min<size_t>(8u, pm.positions.size()); ++i) {
            r = std::max(r, Distance(pm.positions[i], Point3f(0.0f)));
        }
        return r;
    };

    SubdivOptions ccOpts;
    ccOpts.scheme = SubdivScheme::kCatmullClark;
    ccOpts.levels = 2u;
    ccOpts.preserveHardEdges = true;

    HostPolyMesh ccSmooth = SubdivideCatmullClarkPolyMesh(makeUnitCubePoly(0.0f), ccOpts);
    HostPolyMesh ccSemi = SubdivideCatmullClarkPolyMesh(makeUnitCubePoly(1.5f), ccOpts);
    HostPolyMesh ccSharp = SubdivideCatmullClarkPolyMesh(makeUnitCubePoly(10.0f), ccOpts);

    const float rSmooth = maxCornerRadius(ccSmooth);
    const float rSemi = maxCornerRadius(ccSemi);
    const float rSharp = maxCornerRadius(ccSharp);
    const float kCubeCornerR = std::sqrt(3.0f);
    TEST_ASSERT(ccSmooth.faceVertexCounts.size() == 96u,
                "Expected 6 * 4^2 = 96 quads after 2 levels of Catmull-Clark on cube");
    TEST_ASSERT(rSmooth < 1.35f, "Smooth Catmull-Clark cube corners did not shrink inward");
    TEST_ASSERT(std::fabs(rSharp - kCubeCornerR) < 1e-4f,
                "Sharp Catmull-Clark cube (sharpness=10) did not preserve exact corners");
    TEST_ASSERT(rSemi > rSmooth + 0.05f && rSemi < rSharp - 0.05f,
                "Semi-sharp Catmull-Clark cube (sharpness=1.5) not strictly between smooth and "
                "sharp");

    HostTriangleMesh ccSharpTri = TriangulatePolyMesh(ccSharp, true);
    TEST_ASSERT(ccSharpTri.geom.size() == 192u, "Expected 192 triangles for sharp CC cube");
    for (const TriShading& ts : ccSharpTri.shading) {
        TEST_ASSERT(Dot(ts.n0, ts.geomNormal) > 0.999f && Dot(ts.n1, ts.geomNormal) > 0.999f &&
                        Dot(ts.n2, ts.geomNormal) > 0.999f,
                    "Sharp Catmull-Clark cube lost crisp 90-degree face normals");
    }

    HostPolyMesh bndQuad;
    bndQuad.positions = {
        {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}};
    bndQuad.faceVertexCounts = {4u};
    bndQuad.faceVertexIndices = {0u, 1u, 2u, 3u};
    SubdivOptions bndPinOpts = ccOpts;
    bndPinOpts.levels = 1u;
    bndPinOpts.boundaryRule = SubdivBoundaryRule::kEdgeAndCorner;
    HostPolyMesh pinnedQuad = SubdivideCatmullClarkPolyMesh(bndQuad, bndPinOpts);
    SubdivOptions bndSmoothOpts = bndPinOpts;
    bndSmoothOpts.boundaryRule = SubdivBoundaryRule::kEdgeOnly;
    HostPolyMesh roundedQuad = SubdivideCatmullClarkPolyMesh(bndQuad, bndSmoothOpts);
    TEST_ASSERT(Length(pinnedQuad.positions[0] - Point3f(0.0f, 0.0f, 0.0f)) < 1e-5f,
                "kEdgeAndCorner did not pin quad corner");
    TEST_ASSERT(Length(roundedQuad.positions[0] - Point3f(0.0f, 0.0f, 0.0f)) > 0.1f,
                "kEdgeOnly did not round quad corner");

    SceneData attrScene;
    GpuMaterial emMat = MakeMatteMaterial(Vec3f(0.2f));
    emMat.flags |= kMatFlagHasExt | kMatFlagAlphaMask;
    attrScene.materials.push_back(emMat);
    GpuMaterialExt emExt{};
    InitDefaultMaterialExt(&emExt);
    emExt.emissionColor = Vec3f(10.0f, 8.0f, 6.0f);
    emExt.emissionScale = 1.0f;
    attrScene.materialExt.push_back(emExt);

    auto pushAttrTri = [&](const Point3f& a, const Point3f& b, const Point3f& c, const Vec2f& ua,
                           const Vec2f& ub, const Vec2f& uc, uint32_t vcol) {
        TriGeom tg{};
        tg.v0 = a;
        tg.v1 = b;
        tg.v2 = c;
        tg.origTriIdx = static_cast<uint32_t>(attrScene.mesh.geom.size());
        tg.flags = kTriFlagAlphaMask;
        attrScene.mesh.geom.push_back(tg);

        TriShading ts{};
        ts.n0 = Normal3f(0.0f, 1.0f, 0.0f);
        ts.n1 = Normal3f(0.0f, 1.0f, 0.0f);
        ts.n2 = Normal3f(0.0f, 1.0f, 0.0f);
        ts.geomNormal = Normal3f(0.0f, 1.0f, 0.0f);
        ts.uv0 = ua;
        ts.uv1 = ub;
        ts.uv2 = uc;
        ts.matId = 0u;
        ts.objectId = 42u;
        ts.lightId = -1;
        attrScene.mesh.shading.push_back(ts);

        TriVertexExtra ve{};
        ve.tangent0 = {1.0f, 0.0f, 0.0f, -1.0f};
        ve.tangent1 = {1.0f, 0.0f, 0.0f, -1.0f};
        ve.tangent2 = {1.0f, 0.0f, 0.0f, -1.0f};
        ve.uv1_0 = {0.25f, 0.75f};
        ve.uv1_1 = {0.25f, 0.75f};
        ve.uv1_2 = {0.25f, 0.75f};
        ve.vcol0 = vcol;
        ve.vcol1 = vcol;
        ve.vcol2 = vcol;
        ve.extraFlags = kTriExtraTangents | kTriExtraUv1 | kTriExtraVcol;
        attrScene.mesh.vertexExtra.push_back(ve);
    };
    pushAttrTri({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 1.0f}, {0.0f, 0.0f},
                {0.2f, 0.0f}, {0.2f, 0.2f}, 0xFF204080u);
    pushAttrTri({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.8f, 0.8f},
                {1.0f, 0.8f}, {1.0f, 1.0f}, 0xFF804020u);

    for (SubdivScheme sc : {SubdivScheme::kLoop, SubdivScheme::kCatmullClark}) {
        SubdivOptions aOpts;
        aOpts.scheme = sc;
        aOpts.levels = (sc == SubdivScheme::kLoop) ? 2u : 1u;
        aOpts.boundaryRule = SubdivBoundaryRule::kEdgeAndCorner;
        SceneData testSc = attrScene;
        testSc.mesh = SubdivideMesh(attrScene.mesh, aOpts);
        TEST_ASSERT(testSc.mesh.geom.size() >= 12u, "Subdivision produced too few child tris");
        TEST_ASSERT(testSc.mesh.vertexExtra.size() == testSc.mesh.geom.size(),
                    "TriVertexExtra was not preserved through subdivision");

        uint32_t lowIslandCount = 0u;
        uint32_t highIslandCount = 0u;
        for (size_t i = 0u; i < testSc.mesh.geom.size(); ++i) {
            TEST_ASSERT((testSc.mesh.geom[i].flags & kTriFlagAlphaMask) != 0u,
                        "kTriFlagAlphaMask lost during subdivision");
            TEST_ASSERT(testSc.mesh.shading[i].objectId == 42u,
                        "TriShading::objectId lost during subdivision");
            TEST_ASSERT(testSc.mesh.shading[i].lightId == -1,
                        "TriangulatePolyMesh must reset lightId to -1");
            const TriVertexExtra& ve = testSc.mesh.vertexExtra[i];
            TEST_ASSERT(ve.extraFlags == (kTriExtraTangents | kTriExtraUv1 | kTriExtraVcol),
                        "TriVertexExtra::extraFlags lost during subdivision");
            TEST_ASSERT(ve.tangent0.w < 0.0f && ve.tangent1.w < 0.0f && ve.tangent2.w < 0.0f,
                        "Tangent handedness lost during subdivision");
            TEST_ASSERT(std::fabs(ve.uv1_0.x - 0.25f) < 1e-4f &&
                            std::fabs(ve.uv1_0.y - 0.75f) < 1e-4f,
                        "UV1 stream corrupted during subdivision");
            TEST_ASSERT(ve.vcol0 != 0xFFFFFFFFu, "Vertex color lost during subdivision");

            const TriShading& ts = testSc.mesh.shading[i];
            float uMin = std::min({ts.uv0.x, ts.uv1.x, ts.uv2.x});
            float uMax = std::max({ts.uv0.x, ts.uv1.x, ts.uv2.x});
            if (uMax <= 0.25f) {
                ++lowIslandCount;
            } else if (uMin >= 0.75f) {
                ++highIslandCount;
            } else {
                TEST_ASSERT(false, "Split UV seam collapsed across shared edge during subdivision");
            }
        }
        TEST_ASSERT(lowIslandCount > 0u && highIslandCount > 0u,
                    "Both split UV islands must be present after subdivision");

        RefreshSceneAreaLights(&testSc);
        TEST_ASSERT(testSc.areaLights.size() == testSc.mesh.geom.size(),
                    "RefreshSceneAreaLights did not emit 1-to-1 area lights for emissive mesh");
        float totalArea = 0.0f;
        for (size_t i = 0u; i < testSc.mesh.geom.size(); ++i) {
            TEST_ASSERT(testSc.mesh.shading[i].lightId == static_cast<int32_t>(i),
                        "Refreshed area lightId not unique 1-to-1");
            totalArea += testSc.areaLights[i].area;
        }
        TEST_ASSERT(std::fabs(totalArea - 1.0f) < 1e-3f,
                    "Refreshed emissive subdivided quad area did not match original 1.0 area");
    }

    const std::string tmpExrPath =
        (std::filesystem::temp_directory_path() / "test_p31_hdr_disp.exr").string();
    TempFileGuard exrGuard(tmpExrPath);
    {
        std::vector<float> exrRgb(4u * 4u * 3u, 0.0f);
        for (uint32_t y = 0u; y < 4u; ++y) {
            for (uint32_t x = 0u; x < 4u; ++x) {
                float v = (x < 2u) ? -0.75f : 2.25f;
                size_t idx = (static_cast<size_t>(y) * 4u + x) * 3u;
                exrRgb[idx + 0u] = v;
                exrRgb[idx + 1u] = v;
                exrRgb[idx + 2u] = v;
            }
        }
        TEST_ASSERT(SaveEXR(tmpExrPath, 4u, 4u, exrRgb.data()), "SaveEXR failed for HDR disp test");
    }

    HostTexture exrTex;
    TEST_ASSERT(LoadTextureFromFile(tmpExrPath, false, &exrTex),
                "LoadTextureFromFile failed to load HDR EXR");
    TEST_ASSERT(exrTex.isHDR && exrTex.HasRgbaLinear() && exrTex.width == 4u && exrTex.height == 4u,
                "Loaded EXR metadata invalid");
    TEST_ASSERT(std::fabs(exrTex.FetchLinearTexel(0u, 0u).x - (-0.75f)) < 1e-3f,
                "HDR EXR negative value not preserved");
    TEST_ASSERT(std::fabs(exrTex.FetchLinearTexel(3u, 3u).x - 2.25f) < 1e-3f,
                "HDR EXR >1.0 value not preserved");

    SceneData matBndScene;
    matBndScene.materials.push_back(MakeMatteMaterial(Vec3f(0.8f, 0.2f, 0.2f)));
    matBndScene.materials.push_back(MakeMatteMaterial(Vec3f(0.2f, 0.2f, 0.8f)));
    AddTriangle(matBndScene, {-1.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f},
                {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f},
                {0.5f, 1.0f}, {0.5f, 0.0f}, 0u);
    AddTriangle(matBndScene, {-1.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f},
                {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f},
                {0.5f, 0.0f}, {0.0f, 0.0f}, 0u);
    AddTriangle(matBndScene, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f},
                {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.5f, 1.0f},
                {1.0f, 1.0f}, {1.0f, 0.0f}, 1u);
    AddTriangle(matBndScene, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
                {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.5f, 1.0f},
                {1.0f, 0.0f}, {0.5f, 0.0f}, 1u);

    SubdivOptions planeSubOpts;
    planeSubOpts.scheme = SubdivScheme::kLoop;
    planeSubOpts.levels = 2u;
    matBndScene.mesh = SubdivideMesh(matBndScene.mesh, planeSubOpts);

    DisplacementOptions hdrDispOpts;
    hdrDispOpts.scale = 0.5f;
    hdrDispOpts.midlevel = 0.0f;
    hdrDispOpts.isVector = false;
    hdrDispOpts.recomputeNormals = true;
    DisplaceMesh(&matBndScene.mesh, exrTex, hdrDispOpts);

    float minDispY = 1e9f;
    float maxDispY = -1e9f;
    std::vector<Point3f> seamMat0;
    std::vector<Point3f> seamMat1;
    for (size_t i = 0u; i < matBndScene.mesh.geom.size(); ++i) {
        const TriGeom& tg = matBndScene.mesh.geom[i];
        const uint32_t mid = matBndScene.mesh.shading[i].matId;
        for (const Point3f& p : {tg.v0, tg.v1, tg.v2}) {
            minDispY = std::min(minDispY, p.y);
            maxDispY = std::max(maxDispY, p.y);
            if (std::fabs(p.x) < 1e-4f) {
                if (mid == 0u) seamMat0.push_back(p);
                if (mid == 1u) seamMat1.push_back(p);
            }
        }
    }
    TEST_ASSERT(minDispY < -0.25f && maxDispY > 0.9f,
                "HDR EXR displacement did not produce both negative and >1.0 displacements");
    TEST_ASSERT(!seamMat0.empty() && !seamMat1.empty(), "Missing material boundary vertices");
    float maxSeamGap = 0.0f;
    for (const Point3f& p0 : seamMat0) {
        float bestD = 1e9f;
        for (const Point3f& p1 : seamMat1) {
            bestD = std::min(bestD, Length(p0 - p1));
        }
        maxSeamGap = std::max(maxSeamGap, bestD);
    }
    TEST_ASSERT(maxSeamGap < 1e-6f, "Material-boundary displacement cracked along seam");

    auto buildMinimalDdsDx10 = [](uint32_t dxgiFmt, uint32_t w, uint32_t h,
                                  const std::vector<uint8_t>& blockPayload) {
        std::vector<uint8_t> dds(148u + blockPayload.size(), 0u);
        auto writeU32 = [&](size_t off, uint32_t v) { std::memcpy(dds.data() + off, &v, 4u); };
        writeU32(0u, 0x20534444u);
        writeU32(4u, 124u);
        writeU32(8u, 0x00001007u);
        writeU32(12u, h);
        writeU32(16u, w);
        writeU32(76u, 32u);
        writeU32(80u, 0x00000004u);
        writeU32(84u, 0x30315844u);
        writeU32(128u, dxgiFmt);
        writeU32(132u, 3u);
        writeU32(140u, 1u);
        std::memcpy(dds.data() + 148u, blockPayload.data(), blockPayload.size());
        return dds;
    };

    std::vector<uint8_t> bc4Blk(8u, 0u);
    bc4Blk[0] = 204u;
    bc4Blk[1] = 51u;
    bc4Blk[2] = 0x08u;
    std::vector<uint8_t> bc4Dds = buildMinimalDdsDx10(80u, 4u, 4u, bc4Blk);
    HostTexture bc4Tex;
    TEST_ASSERT(LoadDdsFromMemory(bc4Dds.data(), bc4Dds.size(), false, &bc4Tex),
                "Failed to load synthetic BC4 DDS");
    TEST_ASSERT(std::fabs(bc4Tex.FetchLinearTexel(0u, 0u).x - (204.0f / 255.0f)) < 1e-4f &&
                    std::fabs(bc4Tex.FetchLinearTexel(1u, 0u).x - (51.0f / 255.0f)) < 1e-4f,
                "BC4 UNORM CPU decompression mismatch");

    std::vector<uint8_t> bc1Blk = {0x00u, 0xF8u, 0x1Fu, 0x00u, 0x24u, 0x00u, 0x00u, 0x00u};
    std::vector<uint8_t> bc1Dds = buildMinimalDdsDx10(71u, 4u, 4u, bc1Blk);
    HostTexture bc1Tex;
    TEST_ASSERT(LoadDdsFromMemory(bc1Dds.data(), bc1Dds.size(), false, &bc1Tex),
                "Failed to load synthetic BC1 DDS");
    Vec4f bc1P0 = bc1Tex.FetchLinearTexel(0u, 0u);
    Vec4f bc1P1 = bc1Tex.FetchLinearTexel(1u, 0u);
    Vec4f bc1P2 = bc1Tex.FetchLinearTexel(2u, 0u);
    TEST_ASSERT(bc1P0.x > 0.99f && bc1P0.z < 0.01f, "BC1 pixel 0 not red");
    TEST_ASSERT(bc1P1.z > 0.99f && bc1P1.x < 0.01f, "BC1 pixel 1 not blue");
    TEST_ASSERT(std::fabs(bc1P2.x - (2.0f / 3.0f)) < 0.02f &&
                    std::fabs(bc1P2.z - (1.0f / 3.0f)) < 0.02f,
                "BC1 interpolated pixel 2 mismatch");

    uint8_t bc4SnormBlk[8] = {static_cast<uint8_t>(static_cast<int8_t>(127)),
                              static_cast<uint8_t>(static_cast<int8_t>(-127)),
                              0x08u,
                              0u,
                              0u,
                              0u,
                              0u,
                              0u};
    Vec4f snormP0{}, snormP1{};
    TEST_ASSERT(DecodeBCnTexel(81u, bc4SnormBlk, 4u, 4u, 0u, 0u, &snormP0) &&
                    DecodeBCnTexel(81u, bc4SnormBlk, 4u, 4u, 1u, 0u, &snormP1),
                "BC4 SNORM decode failed");
    TEST_ASSERT(std::fabs(snormP0.x - 1.0f) < 1e-4f && std::fabs(snormP1.x + 1.0f) < 1e-4f,
                "BC4 SNORM decoded values mismatch");

    auto writeBits = [](uint8_t* dst, uint32_t& pos, uint32_t val, uint32_t cnt) {
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (((val >> i) & 1u) != 0u) {
                dst[pos >> 3u] |= static_cast<uint8_t>(1u << (pos & 7u));
            }
            ++pos;
        }
    };
    {
        uint8_t bc7Mode3[16]{};
        uint32_t bp = 0u;
        writeBits(bc7Mode3, bp, 8u, 4u);
        writeBits(bc7Mode3, bp, 17u, 6u);
        writeBits(bc7Mode3, bp, 0u, 7u);
        writeBits(bc7Mode3, bp, 0u, 7u);
        writeBits(bc7Mode3, bp, 0u, 7u);
        writeBits(bc7Mode3, bp, 127u, 7u);
        writeBits(bc7Mode3, bp, 0u, 7u);
        writeBits(bc7Mode3, bp, 127u, 7u);
        writeBits(bc7Mode3, bp, 0u, 7u);
        writeBits(bc7Mode3, bp, 0u, 7u);
        for (int i = 0; i < 4; ++i)
            writeBits(bc7Mode3, bp, 0u, 7u);
        writeBits(bc7Mode3, bp, 0u, 1u);
        writeBits(bc7Mode3, bp, 1u, 1u);
        writeBits(bc7Mode3, bp, 0u, 1u);
        writeBits(bc7Mode3, bp, 1u, 1u);
        writeBits(bc7Mode3, bp, 0x3FFFFFFFu, 30u);

        Vec4f p00{}, p10{}, p20{}, p01{};
        TEST_ASSERT(DecodeBCnTexel(98u, bc7Mode3, 4u, 4u, 0u, 0u, &p00) &&
                        DecodeBCnTexel(98u, bc7Mode3, 4u, 4u, 1u, 0u, &p10) &&
                        DecodeBCnTexel(98u, bc7Mode3, 4u, 4u, 2u, 0u, &p20) &&
                        DecodeBCnTexel(98u, bc7Mode3, 4u, 4u, 0u, 1u, &p01),
                    "BC7 Mode 3 multi-subset decode failed");
        TEST_ASSERT(std::fabs(p00.y - (84.0f / 255.0f)) < 0.02f && p00.x < 0.01f && p01.y > 0.99f &&
                        p01.x < 0.01f && p10.x > 0.99f && p10.y < 0.01f &&
                        std::fabs(p20.x - (84.0f / 255.0f)) < 0.02f && p20.y < 0.01f,
                    "BC7 Mode 3 partition 17 / anchor1=2 decoded colors mismatch");

        uint8_t bc7Mode2[16]{};
        bp = 0u;
        writeBits(bc7Mode2, bp, 4u, 3u);
        writeBits(bc7Mode2, bp, 14u, 6u);
        for (int i = 0; i < 6; ++i)
            writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 31u, 5u);
        writeBits(bc7Mode2, bp, 31u, 5u);
        writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 0u, 5u);
        writeBits(bc7Mode2, bp, 31u, 5u);
        writeBits(bc7Mode2, bp, 31u, 5u);
        writeBits(bc7Mode2, bp, 0u, 29u);
        Vec4f t0{}, t1{}, t2{};
        TEST_ASSERT(DecodeBCnTexel(98u, bc7Mode2, 4u, 4u, 0u, 0u, &t0) &&
                        DecodeBCnTexel(98u, bc7Mode2, 4u, 4u, 3u, 0u, &t1) &&
                        DecodeBCnTexel(98u, bc7Mode2, 4u, 4u, 3u, 3u, &t2),
                    "BC7 Mode 2 3-subset decode failed");
        TEST_ASSERT(t0.y < 0.01f && t0.z < 0.01f && t1.y > 0.99f && t1.z < 0.01f && t2.z > 0.99f &&
                        t2.y < 0.01f,
                    "BC7 Mode 2 3-subset partition 14 mismatch");

        uint8_t bc6hBlk[16]{};
        bp = 0u;
        writeBits(bc6hBlk, bp, 3u, 5u);
        writeBits(bc6hBlk, bp, 600u, 10u);
        writeBits(bc6hBlk, bp, 550u, 10u);
        writeBits(bc6hBlk, bp, 400u, 10u);
        writeBits(bc6hBlk, bp, 600u, 10u);
        writeBits(bc6hBlk, bp, 550u, 10u);
        writeBits(bc6hBlk, bp, 400u, 10u);
        Vec4f hdrPx{};
        TEST_ASSERT(DecodeBCnTexel(95u, bc6hBlk, 4u, 4u, 2u, 1u, &hdrPx),
                    "BC6H_UF16 (DXGI 95) decode failed");
        TEST_ASSERT(std::isfinite(hdrPx.x) && std::isfinite(hdrPx.y) && std::isfinite(hdrPx.z) &&
                        hdrPx.x > 8.0f && hdrPx.y > 2.0f && hdrPx.z > 0.05f && hdrPx.z < 0.5f &&
                        std::fabs(hdrPx.w - 1.0f) < 1e-5f,
                    "BC6H_UF16 HDR decoded values out of expected range");
    }

    HostTexture wrapTex;
    wrapTex.width = 2u;
    wrapTex.height = 1u;
    wrapTex.rLinear = {0.2f, 0.8f};
    wrapTex.wrap = TextureWrap::kRepeat;
    float sRepeat = SampleHostTextureBilinear(wrapTex, {1.25f, 0.5f}).x;
    wrapTex.wrap = TextureWrap::kClamp;
    float sClamp = SampleHostTextureBilinear(wrapTex, {1.25f, 0.5f}).x;
    wrapTex.wrap = TextureWrap::kBlack;
    float sBlack = SampleHostTextureBilinear(wrapTex, {1.75f, 0.5f}).x;
    TEST_ASSERT(std::fabs(sRepeat - 0.2f) < 1e-4f, "Wrap kRepeat sampling mismatch");
    TEST_ASSERT(std::fabs(sClamp - 0.8f) < 1e-4f, "Wrap kClamp sampling mismatch");
    TEST_ASSERT(std::fabs(sBlack - 0.0f) < 1e-4f, "Wrap kBlack border sampling mismatch");

    HostTexture vecTex;
    vecTex.width = 2u;
    vecTex.height = 2u;
    vecTex.rgbaLinear = {
        0.8f, 0.2f, 0.6f, 1.0f, 0.8f, 0.2f, 0.6f, 1.0f,
        0.8f, 0.2f, 0.6f, 1.0f, 0.8f, 0.2f, 0.6f, 1.0f,
    };
    auto makeVecTestQuad = []() {
        HostTriangleMesh m;
        TriGeom tg{};
        tg.v0 = {0.0f, 0.0f, 0.0f};
        tg.v1 = {1.0f, 0.0f, 0.0f};
        tg.v2 = {1.0f, 0.0f, 1.0f};
        m.geom.push_back(tg);
        TriShading ts{};
        ts.n0 = ts.n1 = ts.n2 = ts.geomNormal = {0.0f, 1.0f, 0.0f};
        ts.uv0 = {0.0f, 0.0f};
        ts.uv1 = {1.0f, 0.0f};
        ts.uv2 = {1.0f, 1.0f};
        m.shading.push_back(ts);
        TriVertexExtra ve{};
        ve.tangent0 = ve.tangent1 = ve.tangent2 = {1.0f, 0.0f, 0.0f, 1.0f};
        ve.extraFlags = kTriExtraTangents;
        m.vertexExtra.push_back(ve);
        return m;
    };
    HostTriangleMesh objVecMesh = makeVecTestQuad();
    DisplacementOptions objVecOpts{1.0f, 0.5f, true, true, false};
    DisplaceMesh(&objVecMesh, vecTex, objVecOpts);
    TEST_ASSERT(std::fabs(objVecMesh.geom[0].v0.x - 0.3f) < 1e-4f &&
                    std::fabs(objVecMesh.geom[0].v0.y - (-0.3f)) < 1e-4f &&
                    std::fabs(objVecMesh.geom[0].v0.z - 0.1f) < 1e-4f,
                "Object-space vector displacement offset mismatch");

    HostTriangleMesh tanVecMesh = makeVecTestQuad();
    DisplacementOptions tanVecOpts{1.0f, 0.5f, true, false, false};
    DisplaceMesh(&tanVecMesh, vecTex, tanVecOpts);
    TEST_ASSERT(std::fabs(tanVecMesh.geom[0].v0.x - 0.3f) < 1e-4f &&
                    std::fabs(tanVecMesh.geom[0].v0.y - 0.1f) < 1e-4f &&
                    std::fabs(tanVecMesh.geom[0].v0.z - 0.3f) < 1e-4f,
                "Tangent-space vector displacement offset mismatch");

    HostPolyMesh strip;
    strip.positions = {
        {-1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, -1.0f},   {-1.0f, 0.0f, -2.5f},
        {1.0f, 0.0f, -2.5f},  {-1.0f, 0.0f, -20.0f}, {1.0f, 0.0f, -20.0f},
    };
    strip.faceVertexCounts = {4u, 4u};
    strip.faceVertexIndices = {0u, 1u, 3u, 2u, 2u, 3u, 5u, 4u};
    strip.faceMatIds = {0u, 1u};

    SubdivOptions adaptOpts;
    adaptOpts.scheme = SubdivScheme::kLoop;
    adaptOpts.adaptive.enabled = true;
    adaptOpts.adaptive.cameraPos = Point3f(0.0f, 0.5f, 0.0f);
    adaptOpts.adaptive.fovYDeg = 45.0f;
    adaptOpts.adaptive.viewportHeight = 600u;
    adaptOpts.adaptive.targetEdgePixels = 80.0f;
    adaptOpts.adaptive.maxLevels = 4u;

    auto countTJunctions = [](const HostTriangleMesh& m) -> uint32_t {
        std::vector<Point3f> uniqueVerts;
        for (const TriGeom& tg : m.geom) {
            for (const Point3f& p : {tg.v0, tg.v1, tg.v2}) {
                bool found = false;
                for (const Point3f& u : uniqueVerts) {
                    if (Length(p - u) < 1e-5f) {
                        found = true;
                        break;
                    }
                }
                if (!found) uniqueVerts.push_back(p);
            }
        }
        uint32_t tJunctionCount = 0u;
        for (const TriGeom& tg : m.geom) {
            const Point3f edges[3][2] = {{tg.v0, tg.v1}, {tg.v1, tg.v2}, {tg.v2, tg.v0}};
            for (const auto& e : edges) {
                Vec3f ab = e[1] - e[0];
                float ab2 = LengthSquared(ab);
                if (ab2 < 1e-10f) continue;
                for (const Point3f& p : uniqueVerts) {
                    if (Length(p - e[0]) < 1e-4f || Length(p - e[1]) < 1e-4f) continue;
                    float t = Dot(p - e[0], ab) / ab2;
                    if (t > 0.01f && t < 0.99f) {
                        Point3f proj = e[0] + ab * t;
                        if (Length(p - proj) < 1e-4f) {
                            ++tJunctionCount;
                        }
                    }
                }
            }
        }
        return tJunctionCount;
    };

    HostTriangleMesh adaptMesh = SubdivideMeshAdaptive(strip, adaptOpts);
    uint32_t nearTris = 0u;
    uint32_t farTris = 0u;
    for (size_t i = 0u; i < adaptMesh.geom.size(); ++i) {
        if (adaptMesh.shading[i].matId == 0u) {
            ++nearTris;
        } else {
            ++farTris;
        }
    }
    TEST_ASSERT(nearTris > farTris,
                "Adaptive tessellation did not refine near quad more finely than far quad");

    uint32_t tJunctionCount = countTJunctions(adaptMesh);
    TEST_ASSERT(tJunctionCount == 0u,
                "Adaptive screen-space tessellation produced T-junction cracks");

    {
        SubdivOptions ccAdaptOpts = adaptOpts;
        ccAdaptOpts.scheme = SubdivScheme::kCatmullClark;
        HostTriangleMesh ccAdaptMesh = SubdivideMeshAdaptive(strip, ccAdaptOpts);
        uint32_t ccNearTris = 0u;
        uint32_t ccFarTris = 0u;
        for (size_t i = 0u; i < ccAdaptMesh.geom.size(); ++i) {
            if (ccAdaptMesh.shading[i].matId == 0u) {
                ++ccNearTris;
            } else {
                ++ccFarTris;
            }
        }
        TEST_ASSERT(ccNearTris > ccFarTris && ccNearTris >= 16u,
                    "Adaptive Catmull-Clark did not refine near quad more finely than far quad");
        TEST_ASSERT(countTJunctions(ccAdaptMesh) == 0u,
                    "Adaptive Catmull-Clark produced T-junction cracks on near/far strip");

        SubdivOptions noneAdaptOpts = adaptOpts;
        noneAdaptOpts.scheme = SubdivScheme::kNone;
        HostTriangleMesh noneAdaptMesh = SubdivideMeshAdaptive(strip, noneAdaptOpts);
        TEST_ASSERT(noneAdaptMesh.geom.size() == 4u,
                    "Adaptive SubdivScheme::kNone must not subdivide strip");
    }

    {
        HostPolyMesh peak;
        peak.positions = {
            {-1.0f, 0.0f, -1.0f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f, -1.0f},
            {-1.0f, 0.0f, 0.0f},  {0.0f, 1.0f, 0.0f},  {1.0f, 0.0f, 0.0f},
            {-1.0f, 0.0f, 1.0f},  {0.0f, 0.0f, 1.0f},  {1.0f, 0.0f, 1.0f},
        };
        peak.faceVertexCounts = {4u, 4u, 4u, 4u};
        peak.faceVertexIndices = {0, 1, 4, 3, 1, 2, 5, 4, 3, 4, 7, 6, 4, 5, 8, 7};
        SubdivOptions cornerOpts = adaptOpts;
        cornerOpts.adaptive.cameraPos = Point3f(0.0f, 2.0f, 0.0f);
        cornerOpts.adaptive.targetEdgePixels = 40.0f;
        cornerOpts.adaptive.maxLevels = 2u;
        auto maxY = [](const HostTriangleMesh& m) {
            float my = -1e9f;
            for (const TriGeom& tg : m.geom) {
                my = std::max({my, tg.v0.y, tg.v1.y, tg.v2.y});
            }
            return my;
        };

        SubdivOptions loopOneOpts = cornerOpts;
        loopOneOpts.scheme = SubdivScheme::kLoop;
        loopOneOpts.adaptive.maxLevels = 1u;
        SubdivOptions ccOneOpts = loopOneOpts;
        ccOneOpts.scheme = SubdivScheme::kCatmullClark;
        HostTriangleMesh loopOnePeak = SubdivideMeshAdaptive(peak, loopOneOpts);
        HostTriangleMesh ccOnePeak = SubdivideMeshAdaptive(peak, ccOneOpts);
        TEST_ASSERT(std::fabs(maxY(ccOnePeak) - 0.5625f) < 1e-4f,
                    "Adaptive Catmull-Clark peak height did not match exact Catmull-Clark stencil");
        TEST_ASSERT(std::fabs(maxY(ccOnePeak) - maxY(loopOnePeak)) > 0.05f,
                    "Adaptive Catmull-Clark must produce geometry distinct from adaptive Loop");
        TEST_ASSERT(ccOnePeak.geom.size() == 32u && countTJunctions(ccOnePeak) == 0u,
                    "Adaptive Catmull-Clark level-1 4-quad peak should emit 16 quads = 32 tris "
                    "with zero T-junctions");

        HostTriangleMesh smoothPeak = SubdivideMeshAdaptive(peak, cornerOpts);
        SubdivOptions ccCornerOpts = cornerOpts;
        ccCornerOpts.scheme = SubdivScheme::kCatmullClark;
        HostTriangleMesh ccSmoothPeak = SubdivideMeshAdaptive(peak, ccCornerOpts);
        peak.corners.push_back({4u, 10.0f});
        HostTriangleMesh sharpPeak = SubdivideMeshAdaptive(peak, cornerOpts);
        HostTriangleMesh ccSharpPeak = SubdivideMeshAdaptive(peak, ccCornerOpts);
        TEST_ASSERT(maxY(smoothPeak) < 0.85f && std::fabs(maxY(sharpPeak) - 1.0f) < 1e-4f,
                    "SubdivideMeshAdaptive (Loop) did not pin sharp corner vertex");
        TEST_ASSERT(maxY(ccSmoothPeak) < 0.60f && std::fabs(maxY(ccSharpPeak) - 1.0f) < 1e-4f &&
                        countTJunctions(ccSharpPeak) == 0u,
                    "SubdivideMeshAdaptive (Catmull-Clark) did not pin sharp corner vertex");

        SubdivOptions cubeAdaptOpts = ccCornerOpts;
        cubeAdaptOpts.adaptive.cameraPos = Point3f(0.0f, 0.0f, 3.0f);
        cubeAdaptOpts.adaptive.targetEdgePixels = 160.0f;
        cubeAdaptOpts.adaptive.maxLevels = 2u;
        HostTriangleMesh ccAdaptCubeSmooth =
            SubdivideMeshAdaptive(makeUnitCubePoly(0.0f), cubeAdaptOpts);
        HostTriangleMesh ccAdaptCubeSharp =
            SubdivideMeshAdaptive(makeUnitCubePoly(10.0f), cubeAdaptOpts);
        auto maxTriRadius = [](const HostTriangleMesh& m) {
            float r = 0.0f;
            for (const TriGeom& tg : m.geom) {
                r = std::max({r, Distance(tg.v0, Point3f(0.0f)), Distance(tg.v1, Point3f(0.0f)),
                              Distance(tg.v2, Point3f(0.0f))});
            }
            return r;
        };
        TEST_ASSERT(maxTriRadius(ccAdaptCubeSmooth) < kCubeCornerR - 0.1f &&
                        std::fabs(maxTriRadius(ccAdaptCubeSharp) - kCubeCornerR) < 1e-4f,
                    "Adaptive Catmull-Clark did not honor crease sharpness on cube");
        TEST_ASSERT(countTJunctions(ccAdaptCubeSmooth) == 0u &&
                        countTJunctions(ccAdaptCubeSharp) == 0u,
                    "Adaptive Catmull-Clark produced T-junction cracks on partially refined cube");
    }

    const std::string tmpPbrtPath =
        (std::filesystem::temp_directory_path() / "test_p31_loopsubdiv.pbrt").string();
    TempFileGuard pbrtGuard(tmpPbrtPath);
    {
        std::ofstream ofs(tmpPbrtPath);
        std::string exrEsc = tmpExrPath;
        std::replace(exrEsc.begin(), exrEsc.end(), '\\', '/');
        ofs << "WorldBegin\n"
            << "Material \"matte\" \"rgb Kd\" [ 0.7 0.7 0.7 ]\n"
            << "Shape \"loopsubdiv\"\n"
            << "  \"integer levels\" [ 2 ]\n"
            << "  \"point P\" [ 0 0 0  1 0 0  1 0 1  0 0 1 ]\n"
            << "  \"integer indices\" [ 0 1 2  0 2 3 ]\n"
            << "  \"float uv\" [ 0 0  1 0  1 1  0 1 ]\n"
            << "  \"string displacement\" [ \"" << exrEsc << "\" ]\n"
            << "  \"float displacementscale\" [ 0.25 ]\n"
            << "  \"float displacementmidlevel\" [ 0.0 ]\n"
            << "WorldEnd\n";
    }
    SceneData pbrtScene;
    TEST_ASSERT(LoadSceneFromFile(tmpPbrtPath, &pbrtScene),
                "Failed to load PBRT Shape loopsubdiv scene");
    TEST_ASSERT(pbrtScene.mesh.geom.size() == 32u,
                "PBRT loopsubdiv levels=2 on 2 tris should produce 2 * 4^2 = 32 tris");
    float pbrtMaxAbsY = 0.0f;
    for (const TriGeom& tg : pbrtScene.mesh.geom) {
        pbrtMaxAbsY =
            std::max({pbrtMaxAbsY, std::fabs(tg.v0.y), std::fabs(tg.v1.y), std::fabs(tg.v2.y)});
    }
    TEST_ASSERT(pbrtMaxAbsY > 0.2f, "PBRT Shape displacement was not applied");

    const std::string usdHeader = R"USDA(#usda 1.0
def Mesh "Cube" {
    uniform token subdivisionScheme = "catmullClark"
    int subdivLevels = 2
    point3f[] points = [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]
    int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
    int[] faceVertexIndices = [4,5,6,7, 1,0,3,2, 5,1,2,6, 0,4,7,3, 7,6,2,3, 0,1,5,4]
)USDA";
    const std::string usdSmoothStr = usdHeader + "}\n";
    const std::string usdSharpStr =
        usdHeader + "    int[] creaseIndices = [0,1,2,3,0, 4,5,6,7,4, 0,4, 1,5, 2,6, 3,7]\n"
                    "    int[] creaseLengths = [5, 5, 2, 2, 2, 2]\n"
                    "    float[] creaseSharpnesses = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0]\n"
                    "}\n";
    SceneData usdSmoothScene;
    SceneData usdSharpScene;
    TEST_ASSERT(LoadUsdFromString(usdSmoothStr, "", &usdSmoothScene),
                "Failed to load smooth USD Catmull-Clark cube");
    TEST_ASSERT(LoadUsdFromString(usdSharpStr, "", &usdSharpScene),
                "Failed to load creased USD Catmull-Clark cube");
    TEST_ASSERT(usdSmoothScene.mesh.geom.size() == 192u && usdSharpScene.mesh.geom.size() == 192u,
                "USD Catmull-Clark levels=2 cube should have 192 triangles");
    auto meshMaxR = [](const HostTriangleMesh& m) {
        float mr = 0.0f;
        for (const TriGeom& tg : m.geom) {
            mr = std::max({mr, Distance(tg.v0, Point3f(0.0f)), Distance(tg.v1, Point3f(0.0f)),
                           Distance(tg.v2, Point3f(0.0f))});
        }
        return mr;
    };
    TEST_ASSERT(meshMaxR(usdSmoothScene.mesh) < 1.35f &&
                    std::fabs(meshMaxR(usdSharpScene.mesh) - kCubeCornerR) < 1e-4f,
                "USD creaseSharpnesses did not differentiate smooth vs sharp Catmull-Clark cube");

    const std::string mtlxDispXml = R"XML(
<materialx version="1.38">
  <image name="disp_img" type="float">
    <input name="file" type="filename" value="heights/rock.exr" />
  </image>
  <standard_surface name="sr_rock" type="surfaceshader">
    <input name="base_color" type="color3" value="0.5, 0.5, 0.5" />
    <input name="specular_roughness" type="float" value="0.4" />
  </standard_surface>
  <displacement name="dp_rock" type="displacementshader">
    <input name="displacement" type="float" nodename="disp_img" />
    <input name="scale" type="float" value="0.35" />
    <input name="midlevel" type="float" value="0.5" />
  </displacement>
  <surfacematerial name="mat_rock" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="sr_rock" />
    <input name="displacementshader" type="displacementshader" nodename="dp_rock" />
  </surfacematerial>
</materialx>
)XML";
    MaterialXResult mtlxRes;
    TEST_ASSERT(LoadMaterialXString(mtlxDispXml, &mtlxRes),
                "Failed to parse MaterialX with <displacement>");
    TEST_ASSERT(mtlxRes.displacement.valid && mtlxRes.displacement.mapPath == "heights/rock.exr" &&
                    std::fabs(mtlxRes.displacement.scale - 0.35f) < 1e-5f &&
                    std::fabs(mtlxRes.displacement.midlevel - 0.5f) < 1e-5f &&
                    !mtlxRes.displacement.isVector,
                "MaterialX <displacement> metadata mismatch");

    const std::string mtlxVecXml = R"XML(
<materialx version="1.38">
  <image name="vdisp_img" type="vector3">
    <input name="file" type="filename" value="vec.exr" />
  </image>
  <vector_displacement name="vdp" type="displacementshader">
    <input name="vector" type="vector3" nodename="vdisp_img" />
    <input name="scale" type="float" value="0.2" />
    <input name="space" type="string" value="object" />
  </vector_displacement>
</materialx>
)XML";
    MaterialXResult mtlxVecRes;
    TEST_ASSERT(LoadMaterialXString(mtlxVecXml, &mtlxVecRes),
                "Failed to parse MaterialX <vector_displacement>");
    TEST_ASSERT(mtlxVecRes.displacement.valid && mtlxVecRes.displacement.isVector &&
                    mtlxVecRes.displacement.vectorObjectSpace &&
                    mtlxVecRes.displacement.mapPath == "vec.exr",
                "MaterialX <vector_displacement> metadata mismatch");

    {
        const std::string tmpMtlxPath =
            (std::filesystem::temp_directory_path() / "test_p31_usd_layered.mtlx").string();
        TempFileGuard mtlxGuard(tmpMtlxPath);
        {
            std::ofstream mfs(tmpMtlxPath);
            mfs << R"XML(<materialx version="1.38">
  <standard_surface name="sr_coat" type="surfaceshader">
    <input name="base_color" type="color3" value="0.8, 0.2, 0.1" />
    <input name="specular_roughness" type="float" value="0.35" />
    <input name="coat" type="float" value="1.0" />
    <input name="coat_roughness" type="float" value="0.05" />
  </standard_surface>
</materialx>)XML";
        }
        std::string mtlxEsc = tmpMtlxPath;
        std::replace(mtlxEsc.begin(), mtlxEsc.end(), '\\', '/');
        std::string usdMtlx = "#usda 1.0\ndef Material \"MtlxCoat\" {\n"
                              "  asset mtlx:sourceAsset = @" +
                              mtlxEsc +
                              "@\n}\ndef Mesh \"Quad\" {\n"
                              "  rel material:binding = </MtlxCoat>\n"
                              "  point3f[] points = [(0,0,0),(1,0,0),(1,1,0),(0,1,0)]\n"
                              "  int[] faceVertexCounts = [4]\n"
                              "  int[] faceVertexIndices = [0,1,2,3]\n}\n";
        SceneData usdMtlxScene;
        TEST_ASSERT(LoadUsdFromString(usdMtlx, "", &usdMtlxScene),
                    "Failed to load USD scene with .mtlx layered coat material");
        TEST_ASSERT(usdMtlxScene.materials.size() >= 3u &&
                        usdMtlxScene.materialExt.size() == usdMtlxScene.materials.size(),
                    "USD .mtlx loader did not append extraMaterials or sync materialExt");
        const uint32_t coatMatId = usdMtlxScene.mesh.shading[0].matId;
        const uint32_t botMatId = usdMtlxScene.materials[coatMatId].layerBottomMatId;
        TEST_ASSERT(botMatId != 0xFFFFFFFFu && botMatId < usdMtlxScene.materials.size() &&
                        botMatId != coatMatId,
                    "USD .mtlx loader did not remap layerBottomMatId into appended extraMaterials");
    }

    SceneData cliScene = CreateBuiltinScene(BuiltinSceneId::kCornell);
    cliScene.triMotion.resize(cliScene.mesh.geom.size());
    cliScene.animation.deformBindings.push_back(DeformableMeshBinding{});
    const size_t baseCornellTris = cliScene.mesh.geom.size();
    const size_t baseCornellLights = cliScene.areaLights.size();
    SceneGeometryCliOverrides geoOv;
    geoOv.subdivLevels = 1u;
    geoOv.subdivScheme = SubdivScheme::kCatmullClark;
    geoOv.displacementMap = tmpExrPath;
    geoOv.displacementScale = 0.01f;
    geoOv.displacementMidlevel = 0.0f;
    TEST_ASSERT(ApplySceneGeometryOverrides(&cliScene, geoOv, 600u),
                "ApplySceneGeometryOverrides failed on Cornell scene");
    TEST_ASSERT(cliScene.mesh.geom.size() > baseCornellTris * 2u,
                "ApplySceneGeometryOverrides did not subdivide Cornell mesh");
    TEST_ASSERT(cliScene.areaLights.size() > baseCornellLights,
                "ApplySceneGeometryOverrides did not re-expand Cornell emissive area lights");
    TEST_ASSERT(cliScene.triMotion.empty() && cliScene.animation.deformBindings.empty(),
                "ApplySceneGeometryOverrides did not clear stale motion/deformBindings on subdiv");

    // Verify SceneData parallel material sidecars, textured-emissive power, DDS EnsureRgbaLinear
    // clearing, and multi-shader USD parsing (dangling curMatOwner regression guard)
    {
        SceneData sd;
        GpuMaterial m0 = MakeMatteMaterial(Vec3f(0.4f));
        GpuMaterial m1 = MakeMatteMaterial(Vec3f(0.0f));
        m1.emissiveTexId = 0;
        const uint32_t id0 = sd.AddMaterial(m0);
        GpuMaterialSpectral sp1{};
        sp1.albedoSpdId = 3;
        const uint32_t id1 = sd.AddMaterial(m1, nullptr, &sp1);
        GpuMaterialExt& ext1 = sd.EnsureMaterialExt(id1);
        ext1.emissionColor = Vec3f(0.0f);
        ext1.emissionScale = 1.0f;
        const uint32_t id2 = sd.CloneMaterial(id1);
        TEST_ASSERT(id0 == 0u && id1 == 1u && id2 == 2u && sd.materials.size() == 3u &&
                        sd.materialExt.size() == 3u && sd.materialSpectral.size() == 3u &&
                        sd.materialSpectral[id2].albedoSpdId == 3,
                    "SceneData::AddMaterial/EnsureMaterialExt/CloneMaterial misaligned sidecars");

        Vec3f emRad(0.0f);
        int32_t emTex = -1;
        bool ds = false;
        TEST_ASSERT(ResolveMaterialEmission(sd, id1, &emRad, &emTex, &ds) && emTex == 0 &&
                        Luminance(emRad) > 0.5f,
                    "ResolveMaterialEmission failed on textured emissive material");
        GpuAreaLight al = MakeTriangleAreaLight(
            Point3f(0.0f, 0.0f, 0.0f), Point3f(1.0f, 0.0f, 0.0f), Point3f(0.0f, 1.0f, 0.0f),
            Normal3f(0.0f, 0.0f, 1.0f), 0.5f, Vec2f(0.0f), Vec2f(1.0f, 0.0f), Vec2f(0.0f, 1.0f),
            Vec3f(0.0f), 0, false);
        TEST_ASSERT(al.power > 1.0f,
                    "MakeTriangleAreaLight produced zero power for textured emissive triangle");

        HostTexture compTex;
        compTex.width = 4u;
        compTex.height = 4u;
        compTex.bcFormat = CompressedTexFormat::kBC1;
        compTex.bcData.assign(8u, 0xFFu);
        compTex.bcMips.push_back(CompressedMipSlice{4u, 4u, 0u, 8u});
        TEST_ASSERT(compTex.HasCompressed(), "Expected valid compressed test texture");
        compTex.EnsureRgbaLinear();
        TEST_ASSERT(compTex.HasRgbaLinear() && !compTex.HasCompressed(),
                    "HostTexture::EnsureRgbaLinear must clear compressed bcData/bcFormat");

        {
            HostTexture rgbaMipTex;
            rgbaMipTex.width = 8u;
            rgbaMipTex.height = 8u;
            rgbaMipTex.isSRGB = false;
            rgbaMipTex.rgba8.assign(8u * 8u * 4u, 128u);

            HostTexture bcMipTex;
            bcMipTex.width = 16u;
            bcMipTex.height = 16u;
            bcMipTex.bcFormat = CompressedTexFormat::kBC1;
            bcMipTex.bcData.assign((16u + 4u + 1u) * 8u, 0xAAu);
            bcMipTex.bcMips.push_back(CompressedMipSlice{16u, 16u, 0u, 128u});
            bcMipTex.bcMips.push_back(CompressedMipSlice{8u, 8u, 128u, 32u});
            bcMipTex.bcMips.push_back(CompressedMipSlice{4u, 4u, 160u, 8u});

            GpuTextureSet gpuTexSet;
            gpuTexSet.BuildAndUpload({rgbaMipTex, bcMipTex});
            const size_t expectedRgbaBytes = (64u + 16u + 4u + 1u) * sizeof(uchar4);
            const size_t expectedBcBytes = (16u + 4u + 1u) * 8u;
            TEST_ASSERT(gpuTexSet.TotalVramBytes() == expectedRgbaBytes + expectedBcBytes,
                        "GpuTextureSet::TotalVramBytes must account for all mipmap levels");
        }
    }

    std::printf("[PASS] TestP31SubdivDisplaceAndLoadersOracle "
                "(ccRadius[smooth=%.3f semi=%.3f sharp=%.3f] seamGap=%.2e "
                "adapt[near=%u far=%u tJunc=%u] cornellLights[%zu->%zu])\n",
                rSmooth, rSemi, rSharp, maxSeamGap, nearTris, farTris, tJunctionCount,
                baseCornellLights, cliScene.areaLights.size());
    return true;
}

bool TestP31AnimSkinningAndPointersHostOracle() {
    float invTransOrthoErr = 1.0f;
    {
        SceneData sd;
        sd.materials.push_back(MakeMatteMaterial(Vec3f(0.8f)));
        const Normal3f n0 = Normalize(Normal3f(-1.0f, 1.0f, 0.0f));
        const Vec3f t0 = Normalize(Vec3f(1.0f, 1.0f, 0.0f));
        AddTriangle(sd, Point3f(0.0f, 0.0f, 0.0f), Point3f(1.0f, 1.0f, 0.0f),
                    Point3f(0.0f, 0.0f, 1.0f), n0, n0, n0, 0u);
        TriVertexExtra ve{};
        ve.tangent0 = Vec4f(t0.x, t0.y, t0.z, 1.0f);
        ve.tangent1 = ve.tangent0;
        ve.tangent2 = ve.tangent0;
        ve.vcol0 = ve.vcol1 = ve.vcol2 = 0xFFFFFFFFu;
        ve.extraFlags = kTriExtraTangents;
        sd.mesh.vertexExtra.push_back(ve);

        AnimNode meshNode{};
        meshNode.skinIdx = 0;
        AnimNode jointNode{};
        jointNode.baseS = Vec3f(2.0f, 0.5f, 1.0f);
        sd.animation.nodes = {meshNode, jointNode};
        sd.animation.skins.push_back(AnimSkin{{1}, {Mat4f::Identity()}});

        DeformableMeshBinding dm{};
        dm.nodeIdx = 0;
        dm.triStart = 0u;
        dm.triCount = 1u;
        const Point3f pts[3] = {Point3f(0.0f, 0.0f, 0.0f), Point3f(1.0f, 1.0f, 0.0f),
                                Point3f(0.0f, 0.0f, 1.0f)};
        for (int vi = 0; vi < 3; ++vi) {
            DeformableVertex dv{};
            dv.basePos = pts[vi];
            dv.baseNormal = n0;
            dv.baseTangent = Vec4f(t0.x, t0.y, t0.z, -1.0f);
            dv.joints[0] = 0u;
            dv.weights[0] = 1.0f;
            dm.restVerts.push_back(dv);
            dm.triVertIndices.push_back(static_cast<uint32_t>(vi));
        }
        sd.animation.deformBindings.push_back(dm);

        AnimEvalDirtyFlags flags = EvaluateSceneAnimation(&sd, 0.0f);
        TEST_ASSERT(flags.deformDirty, "EvaluateSceneAnimation did not mark deformDirty");
        const Vec3f edgeT = Normalize(sd.mesh.geom[0].v1 - sd.mesh.geom[0].v0);
        const Normal3f skinnedN = sd.mesh.shading[0].n0;
        invTransOrthoErr = std::fabs(Dot(skinnedN, edgeT));
        TEST_ASSERT(invTransOrthoErr < 1e-5f,
                    "Inverse-transpose normal skinning failed under non-uniform scale (2,0.5,1)");
        const Vec4f skinnedTan = sd.mesh.vertexExtra[0].tangent0;
        TEST_ASSERT(std::fabs(Dot(skinnedN, Vec3f(skinnedTan.x, skinnedTan.y, skinnedTan.z))) <
                            1e-5f &&
                        skinnedTan.w == -1.0f,
                    "Skinned tangent not orthogonalized or handedness sign lost");
    }

    {
        SceneData sd;
        sd.materials.push_back(MakeMatteMaterial(Vec3f(0.7f)));
        AddTriangle(sd, Point3f(1.0f, 0.0f, 0.0f), Point3f(2.0f, 0.0f, 0.0f),
                    Point3f(1.0f, 1.0f, 0.0f), Normal3f(1.0f, 0.0f, 0.0f),
                    Normal3f(1.0f, 0.0f, 0.0f), Normal3f(1.0f, 0.0f, 0.0f), 0u);

        AnimNode meshNode{};
        meshNode.baseT = Vec3f(0.0f, 3.0f, 0.0f);
        meshNode.baseR[0] = 0.0f;
        meshNode.baseR[1] = 0.0f;
        meshNode.baseR[2] = std::sin(0.25f * kPi);
        meshNode.baseR[3] = std::cos(0.25f * kPi);
        meshNode.skinIdx = 0;
        AnimNode jointNode{};
        sd.animation.nodes = {meshNode, jointNode};
        sd.animation.skins.push_back(AnimSkin{{1}, {Mat4f::Identity()}});

        DeformableMeshBinding dm{};
        dm.nodeIdx = 0;
        dm.triStart = 0u;
        dm.triCount = 1u;
        const Point3f pts[3] = {Point3f(1.0f, 0.0f, 0.0f), Point3f(2.0f, 0.0f, 0.0f),
                                Point3f(1.0f, 1.0f, 0.0f)};
        for (int vi = 0; vi < 3; ++vi) {
            DeformableVertex dv{};
            dv.basePos = pts[vi];
            dv.baseNormal = Normal3f(1.0f, 0.0f, 0.0f);
            dm.restVerts.push_back(dv);
            dm.triVertIndices.push_back(static_cast<uint32_t>(vi));
        }
        sd.animation.deformBindings.push_back(dm);

        EvaluateSceneAnimation(&sd, 0.0f);
        TEST_ASSERT(std::fabs(sd.mesh.geom[0].v0.x - 0.0f) < 1e-4f &&
                        std::fabs(sd.mesh.geom[0].v0.y - 4.0f) < 1e-4f,
                    "Zero-weight fallback failed to transform position by nodeWorld");
        TEST_ASSERT(std::fabs(sd.mesh.shading[0].n0.x - 0.0f) < 1e-4f &&
                        std::fabs(sd.mesh.shading[0].n0.y - 1.0f) < 1e-4f,
                    "Zero-weight fallback failed to transform normal by nodeWorld");
    }

    float rLbs = 0.0f;
    float rDqs = 0.0f;
    constexpr float rRest = 1.0f;
    {
        auto buildTwistScene = [&](SkinningMode mode) -> SceneData {
            SceneData sd;
            sd.materials.push_back(MakeMatteMaterial(Vec3f(0.8f)));
            sd.animation.skinningMode = mode;
            const Point3f p0(rRest, 0.5f, 0.0f);
            const Point3f p1(0.0f, 0.5f, rRest);
            const Point3f p2(rRest, 1.0f, 0.0f);
            AddTriangle(sd, p0, p1, p2, Normal3f(1.0f, 0.0f, 0.0f), Normal3f(0.0f, 0.0f, 1.0f),
                        Normal3f(1.0f, 0.0f, 0.0f), 0u);

            AnimNode meshNode{};
            meshNode.skinIdx = 0;
            AnimNode j0{};
            AnimNode j1{};
            j1.baseR[0] = 0.0f;
            j1.baseR[1] = 1.0f;
            j1.baseR[2] = 0.0f;
            j1.baseR[3] = 0.0f;
            sd.animation.nodes = {meshNode, j0, j1};
            sd.animation.skins.push_back(AnimSkin{{1, 2}, {Mat4f::Identity(), Mat4f::Identity()}});

            DeformableMeshBinding dm{};
            dm.nodeIdx = 0;
            dm.triStart = 0u;
            dm.triCount = 1u;
            const Point3f pts[3] = {p0, p1, p2};
            const Normal3f nrms[3] = {Normal3f(1.0f, 0.0f, 0.0f), Normal3f(0.0f, 0.0f, 1.0f),
                                      Normal3f(1.0f, 0.0f, 0.0f)};
            for (int vi = 0; vi < 3; ++vi) {
                DeformableVertex dv{};
                dv.basePos = pts[vi];
                dv.baseNormal = nrms[vi];
                dv.joints[0] = 0u;
                dv.joints[1] = 1u;
                dv.weights[0] = (vi < 2) ? 0.5f : 0.0f;
                dv.weights[1] = (vi < 2) ? 0.5f : 1.0f;
                dm.restVerts.push_back(dv);
                dm.triVertIndices.push_back(static_cast<uint32_t>(vi));
            }
            sd.animation.deformBindings.push_back(dm);
            return sd;
        };

        SceneData lbsSd = buildTwistScene(SkinningMode::kLinearBlend);
        EvaluateSceneAnimation(&lbsSd, 0.0f);
        rLbs = std::hypot(lbsSd.mesh.geom[0].v0.x, lbsSd.mesh.geom[0].v0.z);

        SceneData dqsSd = buildTwistScene(SkinningMode::kDualQuaternion);
        EvaluateSceneAnimation(&dqsSd, 0.0f);
        rDqs = std::hypot(dqsSd.mesh.geom[0].v0.x, dqsSd.mesh.geom[0].v0.z);

        TEST_ASSERT(rLbs < 0.25f * rRest, "LBS did not exhibit expected candy-wrapper collapse");
        TEST_ASSERT(rDqs > 0.95f * rRest,
                    "DQS failed to preserve cylinder midpoint radius under 180-deg twist");
    }

    {
        SceneData sd;
        sd.materials.push_back(MakeMatteMaterial(Vec3f(0.5f)));
        AddTriangle(sd, Point3f(0.0f, 0.0f, 0.0f), Point3f(1.0f, 0.0f, 0.0f),
                    Point3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 0.0f, 1.0f),
                    Normal3f(0.0f, 0.0f, 1.0f), Normal3f(0.0f, 0.0f, 1.0f), 0u);
        sd.blasMeshes.push_back(sd.mesh);
        sd.instances.push_back(HostInstanceDesc{0u, Mat4f::Identity()});

        AnimNode n0{};
        n0.parentIdx = 1;
        n0.instanceIndices.push_back(0);
        AnimNode n1{};
        n1.parentIdx = 0;
        n1.baseT = Vec3f(2.0f, 0.0f, 0.0f);
        sd.animation.nodes = {n0, n1};

        AnimClip clip;
        clip.duration = 2.0f;
        AnimSampler truncSmp{
            {0.0f, 1.0f, 2.0f}, {0.0f, 0.0f, 0.0f, 10.0f, 0.0f, 0.0f}, 3u, AnimInterpType::kLinear};
        AnimSampler truncRot{{0.0f, 2.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, 4u, AnimInterpType::kLinear};
        clip.samplers = {truncSmp, truncRot};
        clip.channels = {AnimChannel{0, AnimPathType::kTranslation, 0u},
                         AnimChannel{0, AnimPathType::kRotation, 1u}};
        sd.animation.clips.push_back(clip);

        sd.animation.wrapMode = AnimWrapMode::kLoop;
        EvaluateSceneAnimation(&sd, -1.0f);
        TEST_ASSERT(std::isfinite(sd.instances[0].objToWorld.m[3]) &&
                        std::fabs(sd.instances[0].objToWorld.m[3] - 12.0f) < 1e-3f,
                    "Cycle protection or negative-time kLoop wrap failed");

        sd.animation.wrapMode = AnimWrapMode::kClamp;
        EvaluateSceneAnimation(&sd, -1.0f);
        TEST_ASSERT(std::isfinite(sd.instances[0].objToWorld.m[3]) &&
                        std::fabs(sd.instances[0].objToWorld.m[3] - 2.0f) < 1e-3f,
                    "Negative-time kClamp failed");
    }

    {
        SceneData sd;
        sd.materials.push_back(MakeMatteMaterial(Vec3f(0.5f)));
        AddTriangle(sd, Point3f(0.0f, 0.0f, 0.0f), Point3f(1.0f, 0.0f, 0.0f),
                    Point3f(0.0f, 1.0f, 0.0f), Normal3f(0.0f, 0.0f, 1.0f),
                    Normal3f(0.0f, 0.0f, 1.0f), Normal3f(0.0f, 0.0f, 1.0f), 0u);
        sd.blasMeshes.push_back(sd.mesh);
        sd.instances.push_back(HostInstanceDesc{0u, Mat4f::Identity()});

        AnimNode n0{};
        n0.instanceIndices.push_back(0);
        sd.animation.nodes = {n0};

        AnimClip c0;
        c0.name = "Idle";
        c0.duration = 1.0f;
        c0.samplers.push_back(AnimSampler{{0.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f}, 3u});
        c0.channels.push_back(AnimChannel{0, AnimPathType::kTranslation, 0u});

        AnimClip c1;
        c1.name = "Run";
        c1.duration = 1.0f;
        c1.samplers.push_back(AnimSampler{{0.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 10.0f, 0.0f, 0.0f}, 3u});
        c1.channels.push_back(AnimChannel{0, AnimPathType::kTranslation, 0u});

        AnimClip cAdd;
        cAdd.name = "Bob";
        cAdd.duration = 1.0f;
        cAdd.samplers.push_back(
            AnimSampler{{0.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 0.0f, 4.0f, 0.0f}, 3u});
        cAdd.channels.push_back(AnimChannel{0, AnimPathType::kTranslation, 0u});

        sd.animation.clips = {c0, c1, cAdd};

        sd.animation.activeClipIdx = 1u;
        EvaluateSceneAnimation(&sd, 0.5f);
        TEST_ASSERT(std::fabs(sd.instances[0].objToWorld.m[3] - 5.0f) < 1e-4f,
                    "Multi-clip activeClipIdx selection failed");

        sd.animation.blendLayers = {
            AnimClipBlendLayer{0u, 0.5f, 0.0f, 1.0f, false},
            AnimClipBlendLayer{1u, 0.5f, 0.0f, 1.0f, false},
            AnimClipBlendLayer{2u, 0.5f, 0.0f, 1.0f, true},
        };
        EvaluateSceneAnimation(&sd, 0.5f);
        TEST_ASSERT(std::fabs(sd.instances[0].objToWorld.m[3] - 3.0f) < 1e-4f &&
                        std::fabs(sd.instances[0].objToWorld.m[7] - 1.0f) < 1e-4f,
                    "Multi-clip 50/50 + additive blending failed");
    }

    {
        const std::string binName = "p31_anim_oracle_tmp.bin";
        const std::string gltfName = "p31_anim_oracle_tmp.gltf";
        TempFileGuard binGuard(binName);
        TempFileGuard gltfGuard(gltfName);

        std::vector<uint8_t> bin;
        auto appendBytes = [&](const void* ptr, size_t bytes) -> size_t {
            while ((bin.size() & 3u) != 0u)
                bin.push_back(0u);
            size_t off = bin.size();
            const auto* p = static_cast<const uint8_t*>(ptr);
            bin.insert(bin.end(), p, p + bytes);
            return off;
        };

        const float pos[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
        const float nrm[9] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
        const float tan[12] = {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f,
                               0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f};
        const uint16_t j0[12] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
        const float w0[12] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                              0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const uint16_t j1[12] = {4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7};
        const float w1[12] = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f,
                              0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
        const float mPos[9] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
        const float mNrm[9] = {0.0f, 1.0f, -1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 1.0f, -1.0f};
        const float mTan[9] = {-1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 1.0f};

        const float times[2] = {0.0f, 1.0f};
        const float morphVals[2] = {0.0f, 1.0f};
        const float lightIntVals[2] = {2.0f, 12.0f};
        const float baseColVals[8] = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f};
        const float yfovVals[2] = {Radians(40.0f), Radians(80.0f)};

        const size_t oPos = appendBytes(pos, sizeof(pos));
        const size_t oNrm = appendBytes(nrm, sizeof(nrm));
        const size_t oTan = appendBytes(tan, sizeof(tan));
        const size_t oJ0 = appendBytes(j0, sizeof(j0));
        const size_t oW0 = appendBytes(w0, sizeof(w0));
        const size_t oJ1 = appendBytes(j1, sizeof(j1));
        const size_t oW1 = appendBytes(w1, sizeof(w1));
        const size_t oMPos = appendBytes(mPos, sizeof(mPos));
        const size_t oMNrm = appendBytes(mNrm, sizeof(mNrm));
        const size_t oMTan = appendBytes(mTan, sizeof(mTan));
        const size_t oTimes = appendBytes(times, sizeof(times));
        const size_t oMW = appendBytes(morphVals, sizeof(morphVals));
        const size_t oLInt = appendBytes(lightIntVals, sizeof(lightIntVals));
        const size_t oBCol = appendBytes(baseColVals, sizeof(baseColVals));
        const size_t oFov = appendBytes(yfovVals, sizeof(yfovVals));

        {
            std::ofstream bf(binName, std::ios::binary);
            TEST_ASSERT(bf.good(), "Failed to write temporary glTF bin file");
            bf.write(reinterpret_cast<const char*>(bin.data()),
                     static_cast<std::streamsize>(bin.size()));
        }

        std::ofstream gf(gltfName);
        TEST_ASSERT(gf.good(), "Failed to write temporary glTF json file");
        gf << "{\n"
           << "  \"asset\": { \"version\": \"2.0\" },\n"
           << "  \"extensionsUsed\": [\"KHR_lights_punctual\", \"KHR_animation_pointer\"],\n"
           << "  \"extensions\": {\n"
           << "    \"KHR_lights_punctual\": {\n"
           << "      \"lights\": [{ \"type\": \"point\", \"color\": [1.0, 0.5, 0.25], "
              "\"intensity\": 2.0 }]\n"
           << "    }\n"
           << "  },\n"
           << "  \"cameras\": [{ \"type\": \"perspective\", \"perspective\": { \"yfov\": "
           << Radians(40.0f) << ", \"znear\": 0.1 } }],\n"
           << "  \"materials\": [{ \"pbrMetallicRoughness\": { \"baseColorFactor\": [1, 0, 0, 1], "
              "\"metallicFactor\": 0, \"roughnessFactor\": 0.5 } }],\n"
           << "  \"buffers\": [{ \"uri\": \"" << binName << "\", \"byteLength\": " << bin.size()
           << " }],\n"
           << "  \"bufferViews\": [\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oPos << ", \"byteLength\": 36 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oNrm << ", \"byteLength\": 36 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oTan << ", \"byteLength\": 48 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oJ0 << ", \"byteLength\": 24 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oW0 << ", \"byteLength\": 48 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oJ1 << ", \"byteLength\": 24 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oW1 << ", \"byteLength\": 48 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oMPos << ", \"byteLength\": 36 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oMNrm << ", \"byteLength\": 36 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oMTan << ", \"byteLength\": 36 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oTimes << ", \"byteLength\": 8 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oMW << ", \"byteLength\": 8 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oLInt << ", \"byteLength\": 8 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oBCol << ", \"byteLength\": 32 },\n"
           << "    { \"buffer\": 0, \"byteOffset\": " << oFov << ", \"byteLength\": 8 }\n"
           << "  ],\n"
           << "  \"accessors\": [\n"
           << "    { \"bufferView\": 0, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
              "},\n"
           << "    { \"bufferView\": 1, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
              "},\n"
           << "    { \"bufferView\": 2, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC4\" "
              "},\n"
           << "    { \"bufferView\": 3, \"componentType\": 5123, \"count\": 3, \"type\": \"VEC4\" "
              "},\n"
           << "    { \"bufferView\": 4, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC4\" "
              "},\n"
           << "    { \"bufferView\": 5, \"componentType\": 5123, \"count\": 3, \"type\": \"VEC4\" "
              "},\n"
           << "    { \"bufferView\": 6, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC4\" "
              "},\n"
           << "    { \"bufferView\": 7, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
              "},\n"
           << "    { \"bufferView\": 8, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
              "},\n"
           << "    { \"bufferView\": 9, \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" "
              "},\n"
           << "    { \"bufferView\": 10, \"componentType\": 5126, \"count\": 2, \"type\": "
              "\"SCALAR\" },\n"
           << "    { \"bufferView\": 11, \"componentType\": 5126, \"count\": 2, \"type\": "
              "\"SCALAR\" },\n"
           << "    { \"bufferView\": 12, \"componentType\": 5126, \"count\": 2, \"type\": "
              "\"SCALAR\" },\n"
           << "    { \"bufferView\": 13, \"componentType\": 5126, \"count\": 2, \"type\": \"VEC4\" "
              "},\n"
           << "    { \"bufferView\": 14, \"componentType\": 5126, \"count\": 2, \"type\": "
              "\"SCALAR\" }\n"
           << "  ],\n"
           << "  \"meshes\": [{\n"
           << "    \"weights\": [0.0],\n"
           << "    \"primitives\": [{\n"
           << "      \"material\": 0,\n"
           << "      \"attributes\": { \"POSITION\": 0, \"NORMAL\": 1, \"TANGENT\": 2, "
              "\"JOINTS_0\": 3, \"WEIGHTS_0\": 4, \"JOINTS_1\": 5, \"WEIGHTS_1\": 6 },\n"
           << "      \"targets\": [{ \"POSITION\": 7, \"NORMAL\": 8, \"TANGENT\": 9 }]\n"
           << "    }]\n"
           << "  }],\n"
           << "  \"skins\": [{ \"joints\": [1, 2, 3, 4, 5, 6, 7, 8] }],\n"
           << "  \"nodes\": [\n"
           << "    { \"mesh\": 0, \"skin\": 0 },\n"
           << "    {},\n"
           << "    {},\n"
           << "    {},\n"
           << "    {},\n"
           << "    {},\n"
           << "    { \"matrix\": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,5,0,1] },\n"
           << "    {},\n"
           << "    {},\n"
           << "    { \"extensions\": { \"KHR_lights_punctual\": { \"light\": 0 } }, "
              "\"translation\": [0, 2, 0] },\n"
           << "    { \"camera\": 0, \"translation\": [0, 1, 5] }\n"
           << "  ],\n"
           << "  \"animations\": [{\n"
           << "    \"name\": \"PointerAnd8BoneClip\",\n"
           << "    \"samplers\": [\n"
           << "      { \"input\": 10, \"output\": 11, \"interpolation\": \"LINEAR\" },\n"
           << "      { \"input\": 10, \"output\": 12, \"interpolation\": \"LINEAR\" },\n"
           << "      { \"input\": 10, \"output\": 13, \"interpolation\": \"LINEAR\" },\n"
           << "      { \"input\": 10, \"output\": 14, \"interpolation\": \"LINEAR\" }\n"
           << "    ],\n"
           << "    \"channels\": [\n"
           << "      { \"sampler\": 0, \"target\": { \"node\": 0, \"path\": \"weights\" } },\n"
           << "      { \"sampler\": 1, \"target\": { \"path\": \"pointer\", \"extensions\": { "
              "\"KHR_animation_pointer\": { \"pointer\": \"/lights/0/intensity\" } } } },\n"
           << "      { \"sampler\": 2, \"target\": { \"path\": \"pointer\", \"extensions\": { "
              "\"KHR_animation_pointer\": { \"pointer\": "
              "\"/materials/0/pbrMetallicRoughness/baseColorFactor\" } } } },\n"
           << "      { \"sampler\": 3, \"target\": { \"path\": \"pointer\", \"extensions\": { "
              "\"KHR_animation_pointer\": { \"pointer\": \"/cameras/0/perspective/yfov\" } } } }\n"
           << "    ]\n"
           << "  }],\n"
           << "  \"scenes\": [{ \"nodes\": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10] }],\n"
           << "  \"scene\": 0\n"
           << "}\n";
        gf.close();

        SceneData loaded;
        TEST_ASSERT(LoadSceneFromFile(gltfName, &loaded), "Failed to load P3.1 glTF anim oracle");
        TEST_ASSERT(!loaded.animation.clips.empty() &&
                        loaded.animation.clips[0].name == "PointerAnd8BoneClip",
                    "AnimClip::name not populated from glTF");
        TEST_ASSERT(loaded.animation.clips[0].propertyChannels.size() == 3u,
                    "KHR_animation_pointer did not parse all 3 property channels");
        TEST_ASSERT(loaded.animation.nodes.size() > 6u &&
                        std::fabs(loaded.animation.nodes[6].baseT.y - 5.0f) < 1e-4f,
                    "Matrix-authored glTF AnimNode not decomposed into baseT/R/S");
        TEST_ASSERT(!loaded.animation.deformBindings.empty() &&
                        loaded.animation.deformBindings[0].restVerts[0].joints[5] == 5u &&
                        std::fabs(loaded.animation.deformBindings[0].restVerts[0].weights[5] -
                                  1.0f) < 1e-4f,
                    "glTF JOINTS_1/WEIGHTS_1 not loaded into slots 4..7");

        loaded.animation.wrapMode = AnimWrapMode::kClamp;
        AnimEvalDirtyFlags df = EvaluateSceneAnimation(&loaded, 1.0f);
        TEST_ASSERT(df.deformDirty && df.lightsDirty && df.materialsDirty && df.cameraDirty,
                    "AnimEvalDirtyFlags missing expected dirty bits");
        TEST_ASSERT(std::fabs(loaded.mesh.geom[0].v0.y - 5.0f) < 1e-3f &&
                        std::fabs(loaded.mesh.geom[0].v0.z - 1.0f) < 1e-3f,
                    "8-bone JOINTS_1 skinning + morph posDelta mismatch");
        TEST_ASSERT(std::fabs(loaded.mesh.shading[0].n0.y - 1.0f) < 1e-3f,
                    "Morph normalDelta not applied");
        TEST_ASSERT(!loaded.mesh.vertexExtra.empty() &&
                        std::fabs(loaded.mesh.vertexExtra[0].tangent0.z - 1.0f) < 1e-3f,
                    "Morph tangentDelta not applied to vertexExtra");
        TEST_ASSERT(!loaded.punctualLights.empty() &&
                        std::fabs(loaded.punctualLights[0].colorIntensity.x - 12.0f) < 1e-3f &&
                        std::fabs(loaded.punctualLights[0].colorIntensity.y - 6.0f) < 1e-3f,
                    "KHR_animation_pointer light intensity did not update punctualLights");
        TEST_ASSERT(loaded.materials.size() >= 2u &&
                        std::fabs(loaded.materials[1].albedo.x - 0.0f) < 1e-3f &&
                        std::fabs(loaded.materials[1].albedo.z - 1.0f) < 1e-3f,
                    "KHR_animation_pointer material baseColorFactor mismatch");
        TEST_ASSERT(!loaded.cameras.empty() &&
                        std::fabs(loaded.cameras[0].params.vfovDeg - 80.0f) < 1e-2f &&
                        std::fabs(loaded.ActiveCamera().vfovDeg - 80.0f) < 1e-2f,
                    "KHR_animation_pointer camera yfov mismatch");
    }

    {
        SceneData emSc;
        uint32_t m0 = static_cast<uint32_t>(emSc.materials.size());
        emSc.materials.push_back(MakeMatteMaterial(Vec3f(0.5f, 0.5f, 0.5f)));
        AddQuad(emSc, Point3f(-1.0f, 0.0f, -1.0f), Point3f(1.0f, 0.0f, -1.0f),
                Point3f(1.0f, 0.0f, 1.0f), Point3f(-1.0f, 0.0f, 1.0f), m0);
        TEST_ASSERT(emSc.areaLights.empty() && emSc.mesh.shading[0].lightId == -1,
                    "Initial non-emissive quad should have no area lights");

        AnimClip clip;
        clip.name = "EmissiveTurnOn";
        clip.duration = 1.0f;
        AnimSampler sp;
        sp.times = {0.0f, 1.0f};
        sp.values = {0.0f, 0.0f, 0.0f, 5.0f, 3.0f, 1.0f};
        sp.components = 3u;
        clip.samplers.push_back(sp);
        AnimPropertyChannel pc;
        pc.target = AnimPropertyTarget::kMaterialEmissive;
        pc.targetIndex = m0;
        pc.samplerIdx = 0u;
        clip.propertyChannels.push_back(pc);
        emSc.animation.clips.push_back(clip);
        emSc.animation.wrapMode = AnimWrapMode::kClamp;

        AnimEvalDirtyFlags dfEm = EvaluateSceneAnimation(&emSc, 1.0f);
        TEST_ASSERT(dfEm.lightsDirty && emSc.areaLights.size() == 2u &&
                        emSc.mesh.shading[0].lightId >= 0 && emSc.mesh.shading[1].lightId >= 0,
                    "kMaterialEmissive zero-to-nonzero did not create area lights via "
                    "RefreshSceneAreaLights");
    }

    std::printf("[PASS] TestP31AnimSkinningAndPointersHostOracle "
                "(invTransOrtho=%.2e rLbs=%.3f rDqs=%.3f)\n",
                invTransOrthoErr, rLbs, rDqs);
    return true;
}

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
        auto appendPngChunk = [&](std::vector<uint8_t>& png, const char type[4],
                                  const std::vector<uint8_t>& data) {
            writeU32Be(png, static_cast<uint32_t>(data.size()));
            png.insert(png.end(), type, type + 4);
            png.insert(png.end(), data.begin(), data.end());
            mz_ulong crc = mz_crc32(0u, reinterpret_cast<const unsigned char*>(type), 4u);
            if (!data.empty()) {
                crc = mz_crc32(crc, data.data(), data.size());
            }
            writeU32Be(png, static_cast<uint32_t>(crc));
        };
        std::vector<uint8_t> ihdr;
        writeU32Be(ihdr, 2u);
        writeU32Be(ihdr, 1u);
        ihdr.push_back(16u);
        ihdr.push_back(6u);
        ihdr.push_back(0u);
        ihdr.push_back(0u);
        ihdr.push_back(0u);
        std::vector<uint8_t> scan;
        scan.push_back(0u);
        writeU16Be(scan, 32768u);
        writeU16Be(scan, 10000u);
        writeU16Be(scan, 50000u);
        writeU16Be(scan, 65535u);
        writeU16Be(scan, 32800u);
        writeU16Be(scan, 10032u);
        writeU16Be(scan, 50032u);
        writeU16Be(scan, 65535u);
        std::vector<uint8_t> idat = zlibCompress(scan);
        TEST_ASSERT(!idat.empty(), "mz_compress failed for 16-bit PNG");

        std::vector<uint8_t> png16 = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
        appendPngChunk(png16, "IHDR", ihdr);
        appendPngChunk(png16, "IDAT", idat);
        appendPngChunk(png16, "IEND", {});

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

        const std::string png16Path = (tmpDir / "test_p32_16bit.png").string();
        TempFileGuard png16Guard(png16Path);
        {
            std::ofstream ofs(png16Path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(png16.data()),
                      static_cast<std::streamsize>(png16.size()));
        }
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
            for (int f = 0; f < 6; ++f) {
                for (int px = 0; px < 4; ++px) {
                    writeF32Le(cubePayload, faceColors[f].x);
                    writeF32Le(cubePayload, faceColors[f].y);
                    writeF32Le(cubePayload, faceColors[f].z);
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
        for (size_t ti = 0u; ti < mirTriAo.size(); ++ti) {
            TEST_ASSERT(unpackMid(mirTriAo[ti]) > 0.5f,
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

bool TestP41RenderControlsHost() {
    using namespace pbrt;

    {
        RenderCropWindow full{};
        TEST_ASSERT(full.IsFullFrame(), "Default RenderCropWindow should be full-frame");
        RenderTile tFull = full.ToPixelTile(128u, 64u);
        TEST_ASSERT(tFull.x == 0u && tFull.y == 0u && tFull.w == 128u && tFull.h == 64u,
                    "Full-frame crop tile mismatch");

        RenderCropWindow quarter{0.25f, 0.75f, 0.25f, 0.75f};
        TEST_ASSERT(!quarter.IsFullFrame(), "Quarter crop must not be full-frame");
        RenderTile tQ = quarter.ToPixelTile(128u, 64u);
        TEST_ASSERT(tQ.x == 32u && tQ.y == 16u && tQ.w == 64u && tQ.h == 32u,
                    "Quarter crop tile bounds mismatch");

        RenderCropWindow oob{-0.5f, 1.5f, 0.1f, 0.9f};
        RenderTile tOob = oob.ToPixelTile(100u, 100u);
        TEST_ASSERT(tOob.x == 0u && tOob.w == 100u && tOob.y == 10u && tOob.h == 80u,
                    "Out-of-bounds crop clamping mismatch");

        RenderCropWindow inv{0.6f, 0.4f, 0.8f, 0.2f};
        RenderTile tInv = inv.ToPixelTile(100u, 100u);
        TEST_ASSERT(tInv.w == 0u && tInv.h == 0u, "Inverted crop must return an empty 0x0 tile");

        RenderCropWindow tiny{0.5f, 0.501f, 0.5f, 0.501f};
        RenderTile tTiny = tiny.ToPixelTile(100u, 100u);
        TEST_ASSERT(tTiny.x == 50u && tTiny.y == 50u && tTiny.w == 1u && tTiny.h == 1u,
                    "Tiny valid crop must cover at least 1x1 pixel inside image");

        RenderTile tZero = quarter.ToPixelTile(0u, 64u);
        TEST_ASSERT(tZero.w == 0u && tZero.h == 0u, "Zero-dimension image crop must return 0 tile");
    }

    {
        uint32_t defCtrl = PackBounceControl(-1, -1, -1, -1, false);
        TEST_ASSERT(defCtrl == kBounceCtrlDefault && !NeedsPathStateTracking(defCtrl) &&
                        !IsPathRegularizationEnabled(defCtrl) && !HasPerTypeBounceLimit(defCtrl),
                    "Default BounceControl must disable path state tracking");

        uint32_t ctrl = PackBounceControl(0, 2, 3, 1, true);
        TEST_ASSERT(NeedsPathStateTracking(ctrl) && IsPathRegularizationEnabled(ctrl) &&
                        HasPerTypeBounceLimit(ctrl) && UnpackMaxDiffuseDepth(ctrl) == 0u &&
                        UnpackMaxGlossyDepth(ctrl) == 2u &&
                        UnpackMaxTransmissionDepth(ctrl) == 3u && UnpackMaxSssDepth(ctrl) == 1u,
                    "PackBounceControl round-trip mismatch");

        uint32_t maxReachCtrl = PackBounceControl(15, 15, 15, 7, false);
        TEST_ASSERT(UnpackMaxDiffuseDepth(maxReachCtrl) == 15u &&
                        UnpackMaxGlossyDepth(maxReachCtrl) == 15u &&
                        UnpackMaxTransmissionDepth(maxReachCtrl) == 15u &&
                        UnpackMaxSssDepth(maxReachCtrl) == 7u,
                    "PackBounceControl must preserve max reachable counter limits");
        uint32_t overReachCtrl = PackBounceControl(16, 20, 32, 8, false);
        TEST_ASSERT(overReachCtrl == kBounceCtrlDefault && !HasPerTypeBounceLimit(overReachCtrl),
                    "Unreachable bounce limits (>15 or >7 for SSS) must map to unlimited");

        uint32_t ps = 0u;
        uint32_t nextPs = 0u;
        TEST_ASSERT(!TryAdvancePathBounceState(ctrl, ps, kVisDiffuse, true, &nextPs),
                    "maxDiffuseDepth=0 must reject first indirect diffuse bounce");

        TEST_ASSERT(TryAdvancePathBounceState(ctrl, ps, kVisGlossy, false, &nextPs) &&
                        UnpackGlossyBounces(nextPs) == 1u && !PathHasNonSpecular(nextPs),
                    "First specular glossy bounce should succeed without setting non-spec flag");
        float rU = 0.0f;
        float rV = 0.0f;
        ApplyPathRegularizationRoughness(&rU, &rV, nullptr, 0.0f, ctrl, nextPs);
        TEST_ASSERT(rU == 0.0f && rV == 0.0f,
                    "Regularization must NOT roughen primary specular paths");

        uint32_t ps2 = 0u;
        TEST_ASSERT(TryAdvancePathBounceState(ctrl, nextPs, kVisGlossy, true, &ps2) &&
                        UnpackGlossyBounces(ps2) == 2u && PathHasNonSpecular(ps2),
                    "Second rough glossy bounce should succeed and set non-spec flag");
        ApplyPathRegularizationRoughness(&rU, &rV, nullptr, 0.0f, ctrl, ps2);
        TEST_ASSERT(fabsf(rU - kPathRegularizeMinRoughness) < 1e-6f &&
                        fabsf(rV - kPathRegularizeMinRoughness) < 1e-6f,
                    "Regularization must clamp roughness to 0.15 after non-specular bounce");

        uint32_t ps3 = 0u;
        TEST_ASSERT(!TryAdvancePathBounceState(ctrl, ps2, kVisGlossy, false, &ps3),
                    "maxGlossyDepth=2 must reject 3rd glossy bounce");

        uint32_t psSss1 = 0u;
        uint32_t psSss2 = 0u;
        TEST_ASSERT(TryAdvancePathBounceState(ctrl, 0u, kVisSss, true, &psSss1) &&
                        UnpackSssBounces(psSss1) == 1u &&
                        !TryAdvancePathBounceState(ctrl, psSss1, kVisSss, true, &psSss2),
                    "maxSssDepth=1 must allow 1 SSS bounce and reject 2nd");

        uint32_t sat = 0u;
        for (int k = 0; k < 20; ++k) {
            sat = IncrementDiffuseBounces(sat);
        }
        TEST_ASSERT(UnpackDiffuseBounces(sat) == 15u && UnpackGlossyBounces(sat) == 0u &&
                        UnpackTransmissionBounces(sat) == 0u && UnpackSssBounces(sat) == 0u,
                    "Diffuse bounce counter must saturate at 15 without overflowing neighbors");
    }

    {
        TEST_ASSERT(IsObjectVisible(nullptr, 5u, kVisCamera) &&
                        IsAreaLightVisible(nullptr, 2u, kVisDiffuse) &&
                        IsPunctualLightVisible(nullptr, 1u, kVisGlossy) &&
                        IsInfiniteLightVisible(nullptr, 0u, kVisCamera),
                    "Null GpuPassResources must default to visible");

        uint8_t objM[3] = {kVisAll, kVisAll, static_cast<uint8_t>(kVisAll & ~kVisCamera)};
        uint8_t areaM[2] = {static_cast<uint8_t>(kVisAll & ~kVisDiffuse), kVisAll};
        uint8_t puncM[1] = {static_cast<uint8_t>(kVisAll & ~kVisShadow)};
        uint8_t infM[1] = {static_cast<uint8_t>(kVisAll & ~kVisCamera)};
        GpuPassResources pr{};
        pr.objectVisMasks = objM;
        pr.objectVisMaskCount = 3u;
        pr.areaLightVisMasks = areaM;
        pr.areaLightVisMaskCount = 2u;
        pr.punctualLightVisMasks = puncM;
        pr.punctualLightVisMaskCount = 1u;
        pr.infiniteLightVisMasks = infM;
        pr.infiniteLightVisMaskCount = 1u;
        pr.passFlags = kPassFlagHasObjectVis | kPassFlagHasLightVis;

        TEST_ASSERT(!IsObjectVisible(&pr, 2u, kVisCamera) && IsObjectVisible(&pr, 2u, kVisShadow) &&
                        IsObjectVisible(&pr, 99u, kVisCamera),
                    "IsObjectVisible bitmask or out-of-range check failed");
        TEST_ASSERT(!IsAreaLightVisible(&pr, 0u, kVisDiffuse) &&
                        IsAreaLightVisible(&pr, 0u, kVisCamera) &&
                        IsAreaLightVisible(&pr, 1u, kVisDiffuse),
                    "IsAreaLightVisible bitmask check failed");
        TEST_ASSERT(!IsPunctualLightVisible(&pr, 0u, kVisShadow) &&
                        IsPunctualLightVisible(&pr, 0u, kVisDiffuse),
                    "IsPunctualLightVisible bitmask check failed");
        TEST_ASSERT(!IsInfiniteLightVisible(&pr, 0u, kVisCamera) &&
                        IsInfiniteLightVisible(&pr, 0u, kVisDiffuse),
                    "IsInfiniteLightVisible bitmask check failed");
    }

    {
        const std::filesystem::path tmpPbrt =
            std::filesystem::temp_directory_path() / "momonga_test_p41_directives.pbrt";
        {
            std::ofstream ofs(tmpPbrt);
            TEST_ASSERT(ofs.good(), "Failed creating temp .pbrt file for P4.1 host test");
            ofs << "Film \"rgb\" \"integer xresolution\" [64] \"integer yresolution\" [64] "
                   "\"float cropwindow\" [0.25 0.75 0.1 0.9]\n"
                   "Integrator \"volpath\" \"integer maxdepth\" [6] \"bool regularize\" true\n"
                   "Camera \"perspective\" \"float fov\" [45]\n"
                   "WorldBegin\n"
                   "  LightSource \"point\" \"rgb I\" [10 10 10]\n"
                   "  LightSource \"infinite\" \"rgb L\" [0.5 0.5 0.5]\n"
                   "  AttributeBegin\n"
                   "    AreaLightSource \"diffuse\" \"rgb L\" [5 5 5]\n"
                   "    Shape \"trianglemesh\" \"point3 P\" [ -1 2 -1 1 2 -1 1 2 1 ] "
                   "\"integer indices\" [0 1 2]\n"
                   "  AttributeEnd\n"
                   "  Material \"diffuse\" \"rgb reflectance\" [0.5 0.5 0.5]\n"
                   "  Shape \"trianglemesh\" \"point3 P\" [ -2 0 -2 2 0 -2 2 0 2 ] "
                   "\"integer indices\" [0 1 2]\n"
                   "WorldEnd\n";
        }

        SceneData parsed{};
        TEST_ASSERT(LoadSceneFromFile(tmpPbrt.string(), &parsed),
                    "LoadSceneFromFile failed on P4.1 directive .pbrt");
        TEST_ASSERT(parsed.renderDirectives.cropWindow.has_value() &&
                        fabsf((*parsed.renderDirectives.cropWindow)[0] - 0.25f) < 1e-5f &&
                        fabsf((*parsed.renderDirectives.cropWindow)[1] - 0.75f) < 1e-5f &&
                        fabsf((*parsed.renderDirectives.cropWindow)[2] - 0.1f) < 1e-5f &&
                        fabsf((*parsed.renderDirectives.cropWindow)[3] - 0.9f) < 1e-5f,
                    "PBRT cropwindow directive parsing mismatch");
        TEST_ASSERT(parsed.renderDirectives.regularize.has_value() &&
                        *parsed.renderDirectives.regularize == true,
                    "PBRT Integrator bool regularize directive parsing mismatch");

        SceneData base = CreateBuiltinScene(BuiltinSceneId::kCornell);
        base.SetObjectVisibilityMask(1u, static_cast<uint8_t>(kVisAll & ~kVisShadow));
        base.SetAreaLightVisibilityMask(0u, static_cast<uint8_t>(kVisAll & ~kVisDiffuse));
        GpuPunctualLight baseP{};
        baseP.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        baseP.colorIntensity = Vec3f(1.0f);
        base.punctualLights.push_back(baseP);
        base.SetPunctualLightVisibilityMask(0u, static_cast<uint8_t>(kVisAll & ~kVisGlossy));
        HostInfiniteLight baseInf{};
        baseInf.envMap.width = 2u;
        baseInf.envMap.height = 1u;
        baseInf.envMap.rgbaFloat = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        base.infiniteLights.push_back(baseInf);
        base.SetInfiniteLightVisibilityMask(0u, static_cast<uint8_t>(kVisAll & ~kVisCamera));

        const size_t baseAreaCount = base.areaLights.size();
        const size_t basePunctCount = base.punctualLights.size();
        const size_t baseInfCount = base.infiniteLights.size();
        TEST_ASSERT(AppendSceneFromFile(tmpPbrt.string(), &base),
                    "AppendSceneFromFile failed with visibility masks");
        TEST_ASSERT(base.objectVisMasks.size() >= 2u &&
                        base.objectVisMasks[1u] == static_cast<uint8_t>(kVisAll & ~kVisShadow),
                    "AppendSceneFromFile corrupted base objectVisMasks");
        TEST_ASSERT(base.areaLightVisMasks.size() == base.areaLights.size() &&
                        base.areaLightVisMasks[0u] ==
                            static_cast<uint8_t>(kVisAll & ~kVisDiffuse) &&
                        base.areaLights.size() > baseAreaCount &&
                        base.areaLightVisMasks[baseAreaCount] == kVisAll,
                    "AppendSceneFromFile failed merging areaLightVisMasks");
        TEST_ASSERT(base.punctualLightVisMasks.size() == base.punctualLights.size() &&
                        base.punctualLightVisMasks[0u] ==
                            static_cast<uint8_t>(kVisAll & ~kVisGlossy) &&
                        base.punctualLights.size() > basePunctCount &&
                        base.punctualLightVisMasks[basePunctCount] == kVisAll,
                    "AppendSceneFromFile failed merging punctualLightVisMasks");
        TEST_ASSERT(base.infiniteLightVisMasks.size() == base.infiniteLights.size() &&
                        base.infiniteLightVisMasks[0u] ==
                            static_cast<uint8_t>(kVisAll & ~kVisCamera) &&
                        base.infiniteLights.size() > baseInfCount &&
                        base.infiniteLightVisMasks[baseInfCount] == kVisAll,
                    "AppendSceneFromFile failed merging infiniteLightVisMasks");

        std::error_code ec;
        std::filesystem::remove(tmpPbrt, ec);
    }

    std::printf("[PASS] TestP41RenderControlsHost\n");
    return true;
}

bool TestP41HoldoutCatcherLinkHost() {
    {
        TEST_ASSERT(GetObjectLightLinkBits(nullptr, 5u) == kDefaultLinkBit &&
                        GetObjectShadowLinkBits(nullptr, 5u) == kDefaultLinkBit &&
                        IsAreaLightLinked(nullptr, 2u, 0u) &&
                        IsPunctualLightLinked(nullptr, 2u, 0u) &&
                        IsInfiniteLightLinked(nullptr, 2u, 0u) &&
                        GetAreaLightShadowMask(nullptr, 0u) == kDefaultLinkMask &&
                        GetPunctualLightShadowMask(nullptr, 0u) == kDefaultLinkMask &&
                        GetInfiniteLightShadowMask(nullptr, 0u) == kDefaultLinkMask &&
                        IsObjectShadowLinked(nullptr, 2u, 1ull << 7u),
                    "Null GpuPassResources must default to linked/default bitmasks");

        uint64_t objLight[4] = {kDefaultLinkBit, 1ull << 0u, 1ull << 1u, 1ull << 62u};
        uint64_t objShadow[4] = {kDefaultLinkBit, 1ull << 0u, 1ull << 2u, 0ull};
        uint64_t areaLight[2] = {1ull << 0u, (1ull << 1u) | (1ull << 62u)};
        uint64_t areaShadow[2] = {1ull << 0u, 1ull << 2u};
        uint64_t punctLight[2] = {1ull << 1u, 0ull};
        uint64_t punctShadow[2] = {1ull << 0u, (1ull << 0u) | (1ull << 2u)};
        uint64_t infLight[1] = {1ull << 62u};
        uint64_t infShadow[1] = {1ull << 2u};

        GpuPassResources pr{};
        pr.objectLightLinkBits = objLight;
        pr.objectLightLinkCount = 4u;
        pr.objectShadowLinkBits = objShadow;
        pr.objectShadowLinkCount = 4u;
        pr.areaLightLinkMasks = areaLight;
        pr.areaLightLinkCount = 2u;
        pr.areaShadowLinkMasks = areaShadow;
        pr.areaShadowLinkCount = 2u;
        pr.punctualLightLinkMasks = punctLight;
        pr.punctualLightLinkCount = 2u;
        pr.punctualShadowLinkMasks = punctShadow;
        pr.punctualShadowLinkCount = 2u;
        pr.infiniteLightLinkMasks = infLight;
        pr.infiniteLightLinkCount = 1u;
        pr.infiniteShadowLinkMasks = infShadow;
        pr.infiniteShadowLinkCount = 1u;
        pr.passFlags = kPassFlagHasLightLinks | kPassFlagHasShadowLinks;

        TEST_ASSERT(IsAreaLightLinked(&pr, 1u, 0u) && !IsAreaLightLinked(&pr, 2u, 0u) &&
                        IsAreaLightLinked(&pr, 2u, 1u) && IsAreaLightLinked(&pr, 3u, 1u) &&
                        !IsAreaLightLinked(&pr, 1u, 1u),
                    "Area light linking selective include/exclude mismatch");
        TEST_ASSERT(IsPunctualLightLinked(&pr, 2u, 0u) && !IsPunctualLightLinked(&pr, 1u, 0u) &&
                        !IsPunctualLightLinked(&pr, 2u, 1u),
                    "Punctual light linking selective include/exclude or empty mask mismatch");
        TEST_ASSERT(IsInfiniteLightLinked(&pr, 3u, 0u) && !IsInfiniteLightLinked(&pr, 1u, 0u) &&
                        IsInfiniteLightLinked(&pr, kNoLightLinkObjId, 0u),
                    "Infinite light linking 64-bit high bit or kNoLightLinkObjId mismatch");
        TEST_ASSERT(IsAreaLightLinked(&pr, 99u, 0u) && !IsAreaLightLinked(&pr, 99u, 1u) &&
                        IsAreaLightLinked(&pr, 3u, 99u) && IsPunctualLightLinked(&pr, 3u, 99u) &&
                        IsInfiniteLightLinked(&pr, 3u, 99u),
                    "Light linking out-of-bounds default semantics mismatch");

        TEST_ASSERT(GetAreaLightShadowMask(&pr, 0u) == (1ull << 0u) &&
                        GetAreaLightShadowMask(&pr, 99u) == kDefaultLinkMask &&
                        GetPunctualLightShadowMask(&pr, 1u) == ((1ull << 0u) | (1ull << 2u)) &&
                        GetInfiniteLightShadowMask(&pr, 0u) == (1ull << 2u),
                    "Shadow mask lookup or out-of-bounds default mismatch");
        TEST_ASSERT(IsObjectShadowLinked(&pr, 1u, GetAreaLightShadowMask(&pr, 0u)) &&
                        !IsObjectShadowLinked(&pr, 2u, GetAreaLightShadowMask(&pr, 0u)) &&
                        IsObjectShadowLinked(&pr, 2u, GetAreaLightShadowMask(&pr, 1u)) &&
                        !IsObjectShadowLinked(&pr, 3u, kDefaultLinkMask) &&
                        IsObjectShadowLinked(&pr, 99u, GetAreaLightShadowMask(&pr, 0u)) &&
                        !IsObjectShadowLinked(&pr, 99u, GetAreaLightShadowMask(&pr, 1u)),
                    "IsObjectShadowLinked bitmask or out-of-bounds default mismatch");
    }

    {
        const std::filesystem::path tmpPbrt =
            std::filesystem::temp_directory_path() / "momonga_test_p41_links_merge.pbrt";
        {
            std::ofstream ofs(tmpPbrt);
            TEST_ASSERT(ofs.good(), "Failed creating temp .pbrt file for P4.1 link merge test");
            ofs << "Camera \"perspective\" \"float fov\" [45]\n"
                   "WorldBegin\n"
                   "  LightSource \"point\" \"rgb I\" [10 10 10]\n"
                   "  LightSource \"infinite\" \"rgb L\" [0.5 0.5 0.5]\n"
                   "  AttributeBegin\n"
                   "    AreaLightSource \"diffuse\" \"rgb L\" [5 5 5]\n"
                   "    Shape \"trianglemesh\" \"point3 P\" [ -1 2 -1 1 2 -1 1 2 1 ] "
                   "\"integer indices\" [0 1 2]\n"
                   "  AttributeEnd\n"
                   "  Material \"diffuse\" \"rgb reflectance\" [0.5 0.5 0.5]\n"
                   "  Shape \"trianglemesh\" \"point3 P\" [ -2 0 -2 2 0 -2 2 0 2 ] "
                   "\"integer indices\" [0 1 2]\n"
                   "WorldEnd\n";
        }

        SceneData base = CreateBuiltinScene(BuiltinSceneId::kCornell);
        GpuPunctualLight baseP{};
        baseP.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        baseP.colorIntensity = Vec3f(2.0f);
        base.punctualLights.push_back(baseP);
        HostInfiniteLight baseInf{};
        baseInf.envMap.width = 2u;
        baseInf.envMap.height = 1u;
        baseInf.envMap.rgbaFloat = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        base.infiniteLights.push_back(baseInf);

        base.SetObjectLightLinkBits(1u, 1ull << 3u);
        base.SetObjectShadowLinkBits(2u, 1ull << 5u);
        base.SetAreaLightLinkMask(0u, 1ull << 3u);
        base.SetAreaLightShadowMask(0u, 1ull << 4u);
        base.SetPunctualLightLinkMask(0u, 1ull << 6u);
        base.SetPunctualLightShadowMask(0u, 1ull << 7u);
        base.SetInfiniteLightLinkMask(0u, 1ull << 8u);
        base.SetInfiniteLightShadowMask(0u, 1ull << 9u);

        const size_t baseAreaCount = base.areaLights.size();
        const size_t basePunctCount = base.punctualLights.size();
        const size_t baseInfCount = base.infiniteLights.size();
        TEST_ASSERT(AppendSceneFromFile(tmpPbrt.string(), &base),
                    "AppendSceneFromFile failed with light/shadow link tables");

        TEST_ASSERT(base.objectLightLinkBits.size() >= 2u &&
                        base.objectLightLinkBits[1u] == (1ull << 3u),
                    "AppendSceneFromFile corrupted objectLightLinkBits");
        TEST_ASSERT(base.objectShadowLinkBits.size() >= 3u &&
                        base.objectShadowLinkBits[2u] == (1ull << 5u),
                    "AppendSceneFromFile corrupted objectShadowLinkBits");
        TEST_ASSERT(base.areaLightLinkMasks.size() == base.areaLights.size() &&
                        base.areaLightLinkMasks[0u] == (1ull << 3u) &&
                        base.areaLights.size() > baseAreaCount &&
                        base.areaLightLinkMasks[baseAreaCount] == kDefaultLinkMask,
                    "AppendSceneFromFile failed merging areaLightLinkMasks");
        TEST_ASSERT(base.areaShadowLinkMasks.size() == base.areaLights.size() &&
                        base.areaShadowLinkMasks[0u] == (1ull << 4u) &&
                        base.areaShadowLinkMasks[baseAreaCount] == kDefaultLinkMask,
                    "AppendSceneFromFile failed merging areaShadowLinkMasks");
        TEST_ASSERT(base.punctualLightLinkMasks.size() == base.punctualLights.size() &&
                        base.punctualLightLinkMasks[0u] == (1ull << 6u) &&
                        base.punctualLights.size() > basePunctCount &&
                        base.punctualLightLinkMasks[basePunctCount] == kDefaultLinkMask,
                    "AppendSceneFromFile failed merging punctualLightLinkMasks");
        TEST_ASSERT(base.punctualShadowLinkMasks.size() == base.punctualLights.size() &&
                        base.punctualShadowLinkMasks[0u] == (1ull << 7u) &&
                        base.punctualShadowLinkMasks[basePunctCount] == kDefaultLinkMask,
                    "AppendSceneFromFile failed merging punctualShadowLinkMasks");
        TEST_ASSERT(base.infiniteLightLinkMasks.size() == base.infiniteLights.size() &&
                        base.infiniteLightLinkMasks[0u] == (1ull << 8u) &&
                        base.infiniteLights.size() > baseInfCount &&
                        base.infiniteLightLinkMasks[baseInfCount] == kDefaultLinkMask,
                    "AppendSceneFromFile failed merging infiniteLightLinkMasks");
        TEST_ASSERT(base.infiniteShadowLinkMasks.size() == base.infiniteLights.size() &&
                        base.infiniteShadowLinkMasks[0u] == (1ull << 9u) &&
                        base.infiniteShadowLinkMasks[baseInfCount] == kDefaultLinkMask,
                    "AppendSceneFromFile failed merging infiniteShadowLinkMasks");

        SceneLightingCliOverrides overrides{};
        overrides.holdoutMaterials = {0u};
        overrides.shadowCatcherMaterials = {1u};
        ApplyLightingOverrides(overrides, &base);
        TEST_ASSERT((base.materials[0u].flags & kMatFlagHoldout) != 0u &&
                        (base.materials[0u].flags & kMatFlagShadowCatcher) == 0u &&
                        (base.materials[1u].flags & kMatFlagShadowCatcher) != 0u &&
                        (base.materials[1u].flags & kMatFlagHoldout) == 0u,
                    "ApplyLightingOverrides failed applying holdout/shadow-catcher flags");

        std::error_code ec;
        std::filesystem::remove(tmpPbrt, ec);
    }

    {
        const uint32_t w = 4u;
        const uint32_t h = 3u;
        std::vector<float> rgba(static_cast<size_t>(w) * h * 4u, 0.0f);
        for (uint32_t y = 0u; y < h; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                size_t p = (static_cast<size_t>(y) * w + x) * 4u;
                rgba[p + 0u] = 0.1f * static_cast<float>(x + 1u);
                rgba[p + 1u] = 0.2f * static_cast<float>(y + 1u);
                rgba[p + 2u] = 0.05f * static_cast<float>(x + y * w);
                rgba[p + 3u] = (x == 0u) ? 0.0f : ((x == 1u) ? 0.25f : ((x == 2u) ? 0.75f : 1.0f));
            }
        }
        const std::filesystem::path tmpExr =
            std::filesystem::temp_directory_path() / "momonga_test_p41_rgba4.exr";
        TEST_ASSERT(SaveMultiLayerEXR(tmpExr.string(), w, h, {ExrLayer{"", rgba.data(), 4u}}),
                    "SaveMultiLayerEXR failed writing 4-channel RGBA EXR");

        ExrReadInfo exrInfo;
        std::string exrErr;
        TEST_ASSERT(ReadExrFile(tmpExr.string(), &exrInfo, &exrErr) && exrInfo.width == w &&
                        exrInfo.height == h,
                    "ReadExrFile failed reading back 4-channel RGBA EXR");
        const auto itR = exrInfo.channels.find("R");
        const auto itG = exrInfo.channels.find("G");
        const auto itB = exrInfo.channels.find("B");
        const auto itA = exrInfo.channels.find("A");
        TEST_ASSERT(exrInfo.channelNames.size() == 4u && itR != exrInfo.channels.end() &&
                        itG != exrInfo.channels.end() && itB != exrInfo.channels.end() &&
                        itA != exrInfo.channels.end(),
                    "4-channel EXR header missing R/G/B/A channels");
        float maxDiff = 0.0f;
        for (size_t i = 0u; i < static_cast<size_t>(w) * h; ++i) {
            maxDiff = std::max(maxDiff, fabsf(itR->second[i] - rgba[i * 4u + 0u]));
            maxDiff = std::max(maxDiff, fabsf(itG->second[i] - rgba[i * 4u + 1u]));
            maxDiff = std::max(maxDiff, fabsf(itB->second[i] - rgba[i * 4u + 2u]));
            maxDiff = std::max(maxDiff, fabsf(itA->second[i] - rgba[i * 4u + 3u]));
        }
        TEST_ASSERT(maxDiff < 1e-6f, "4-channel RGBA EXR pixel readback mismatch");

        std::error_code ec;
        std::filesystem::remove(tmpExr, ec);
    }

    std::printf("[PASS] TestP41HoldoutCatcherLinkHost\n");
    return true;
}

bool TestP41LpeLightGroupCryptoHost() {
    {
        const std::vector<std::string> groups = {"default", "key", "fill", "sky"};
        const std::vector<LpeSpec> specs = {
            {"direct_light", "CL"},
            {"direct_diff", "C<RD>L"},
            {"indirect_diff", "C<RD>.+L"},
            {"glossy_all", "C<RG>.*L"},
            {"ds_plus", "C[DS]+L"},
            {"no_spec_area", "C[^S]*O"},
            {"key_only", "C.*<L.'key'>"},
            {"env_all", "C.*B"},
            {"all", "C.*L"},
            {"trans_spec", "C<TS>.*L"},
            {"mirror_spec", "C<RS>.*L"},
        };
        GpuLpeDfa dfa{};
        std::string err;
        TEST_ASSERT(CompileLpeSet(specs, groups, &dfa, &err),
                    ("CompileLpeSet failed: " + err).c_str());
        TEST_ASSERT(dfa.stateCount > 0u && dfa.stateCount <= kMaxLpeDfaStates,
                    "Compiled DFA state count out of bounds");
        TEST_ASSERT(dfa.aovCount == specs.size(), "Compiled DFA aovCount mismatch");
        TEST_ASSERT(dfa.aovGroupMask[6] == (1u << 1u), "key_only group mask must select group 1");
        TEST_ASSERT(dfa.aovGroupMask[8] == 0xFFFFu, "all LPE group mask must default to 0xFFFF");

        auto evalPath = [&](const std::vector<LpeSymbol>& bounces, LpeSymbol lightSym,
                            uint32_t grp) -> uint16_t {
            uint8_t st = 0u;
            for (LpeSymbol sym : bounces) {
                st = StepLpeDfa(&dfa, st, sym);
            }
            return EvalLpeAcceptMask(&dfa, st, lightSym, grp);
        };

        uint16_t mDirectAreaKey = evalPath({}, kLpeLightArea, 1u);
        TEST_ASSERT(mDirectAreaKey == ((1u << 0u) | (1u << 5u) | (1u << 6u) | (1u << 8u)),
                    "LPE direct area light (key) mask mismatch");

        uint16_t mDirectEnvSky = evalPath({}, kLpeLightEnv, 3u);
        TEST_ASSERT(mDirectEnvSky == ((1u << 0u) | (1u << 7u) | (1u << 8u)),
                    "LPE direct env light (sky) mask mismatch");

        uint16_t mDiff1Key = evalPath({kLpeReflectDiffuse}, kLpeLightArea, 1u);
        TEST_ASSERT(mDiff1Key == ((1u << 1u) | (1u << 4u) | (1u << 5u) | (1u << 6u) | (1u << 8u)),
                    "LPE 1-bounce diffuse (key) mask mismatch");

        uint16_t mDiff2Fill =
            evalPath({kLpeReflectDiffuse, kLpeReflectDiffuse}, kLpeLightPunctual, 2u);
        TEST_ASSERT(mDiff2Fill == ((1u << 2u) | (1u << 4u) | (1u << 8u)),
                    "LPE 2-bounce diffuse punctual (fill) mask mismatch");

        uint16_t mGlossyEnv = evalPath({kLpeReflectGlossy, kLpeReflectDiffuse}, kLpeLightEnv, 3u);
        TEST_ASSERT(mGlossyEnv == ((1u << 3u) | (1u << 7u) | (1u << 8u)),
                    "LPE glossy->diffuse->env mask mismatch");

        uint16_t mMirrorArea = evalPath({kLpeReflectSpecular}, kLpeLightArea, 0u);
        TEST_ASSERT(mMirrorArea == ((1u << 4u) | (1u << 8u) | (1u << 10u)),
                    "LPE mirror reflection mask mismatch");

        uint16_t mGlassArea =
            evalPath({kLpeTransmitSpecular, kLpeTransmitSpecular}, kLpeLightArea, 0u);
        TEST_ASSERT(mGlassArea == ((1u << 4u) | (1u << 8u) | (1u << 9u)),
                    "LPE glass transmission mask mismatch");

        uint16_t mVolArea = evalPath({kLpeVolume}, kLpeLightArea, 0u);
        TEST_ASSERT(mVolArea == ((1u << 5u) | (1u << 8u)), "LPE volume scatter mask mismatch");

        const std::vector<std::string> badExprs = {
            "",
            "D.*L",
            "L",
            "C(D|G",
            "C[DG",
            "C<RD",
            "C<XY>L",
            "*CL",
            "C||L",
            "C<L.''>",
            "C[]L",
            "C[^]L",
            "C<L.'unclosed>L",
            "C.*<L.'warm'>|C.*<L.'cool'>",
            "C.*<L.'warm'>|C.*L",
        };
        for (const std::string& bad : badExprs) {
            GpuLpeDfa badDfa{};
            std::string badErr;
            TEST_ASSERT(!CompileLpeSet({{"bad", bad}}, groups, &badDfa, &badErr) && !badErr.empty(),
                        ("Invalid LPE expression should be rejected: " + bad).c_str());
        }
        {
            GpuLpeDfa sameGrpDfa{};
            std::string sameGrpErr;
            TEST_ASSERT(CompileLpeSet({{"same", "C(D<L.'warm'>|G<L.'warm'>)"}}, groups, &sameGrpDfa,
                                      &sameGrpErr),
                        ("Repeated identical group tag should compile: " + sameGrpErr).c_str());
        }

        std::vector<LpeSpec> tooMany;
        for (uint32_t k = 0u; k <= kMaxLpeAovs; ++k) {
            tooMany.push_back({"l" + std::to_string(k), "C.*L"});
        }
        GpuLpeDfa overDfa{};
        std::string overErr;
        TEST_ASSERT(!CompileLpeSet(tooMany, groups, &overDfa, &overErr),
                    "CompileLpeSet must reject more than kMaxLpeAovs expressions");
    }

    {
        const uint32_t edgeHashes[] = {0x00000000u, 0x80000000u, 0xFF800000u, 0x7F800001u,
                                       0xFFFFFFFFu, 0x00000001u, 0x7FFFFFFFu, 0xBEAD1234u};
        for (uint32_t h : edgeHashes) {
            uint32_t fb = CryptoHashToFloatBits(h);
            float fv = CryptoBitsToFloat(fb);
            uint32_t exp = (fb >> 23u) & 0xFFu;
            TEST_ASSERT(fb != 0u && exp >= 1u && exp <= 254u,
                        "CryptoHashToFloatBits produced invalid exponent or zero");
            TEST_ASSERT((fb & 0x80000000u) == (h & 0x80000000u),
                        "CryptoHashToFloatBits must preserve bit-31 sign per Cryptomatte 1.2.0");
            TEST_ASSERT(std::isfinite(fv) && std::fpclassify(fv) == FP_NORMAL,
                        "CryptoBitsToFloat must always produce a finite normal float");
        }
        TEST_ASSERT(CryptoHashToFloatBits(0x00000000u) == 0x00800000u &&
                        CryptoHashToFloatBits(0x80000000u) == 0x80800000u &&
                        CryptoHashToFloatBits(0xFF800000u) == 0xFF000000u &&
                        CryptoHashToFloatBits(0xBEAD1234u) == 0xBEAD1234u,
                    "CryptoHashToFloatBits must match Psyop Cryptomatte 1.2.0 uint32_to_float32");
        TEST_ASSERT(CryptoHashFallbackId(false, 0x40000000u | 3u) ==
                        CryptoHashToFloatBits(CryptoMurmurHash3_32("light_2", 7u, 0u)),
                    "CryptoHashFallbackId must map analytic light IDs to light_<idx>");

        const std::vector<std::string> names = {"object_1", "object_2", "hero_mesh", "material_0",
                                                "material_1"};
        std::vector<uint32_t> fbits;
        for (const std::string& nm : names) {
            uint32_t raw = CryptoMurmurHash3_32(nm.data(), static_cast<uint32_t>(nm.size()), 0u);
            uint32_t fb = CryptoHashToFloatBits(raw);
            for (uint32_t prev : fbits) {
                TEST_ASSERT(fb != prev, "Distinct Cryptomatte names collided in hash-to-float");
            }
            fbits.push_back(fb);
        }
        TEST_ASSERT(CryptoHashFallbackId(false, 7u) ==
                        CryptoHashToFloatBits(CryptoMurmurHash3_32("object_7", 8u, 0u)),
                    "CryptoHashFallbackId object mismatch");
        TEST_ASSERT(CryptoHashFallbackId(true, 3u) ==
                        CryptoHashToFloatBits(CryptoMurmurHash3_32("material_3", 10u, 0u)),
                    "CryptoHashFallbackId material mismatch");

        std::string objPrefix = CryptoLayerPrefixId("crypto_object");
        std::string matPrefix = CryptoLayerPrefixId("crypto_material");
        TEST_ASSERT(objPrefix.size() == 7u && matPrefix.size() == 7u && objPrefix != matPrefix,
                    "CryptoLayerPrefixId must return distinct 7-hex prefixes");
    }

    {
        const std::filesystem::path tmpPbrt =
            std::filesystem::temp_directory_path() / "momonga_test_p41_lpe_merge.pbrt";
        {
            std::ofstream os(tmpPbrt);
            os << "LookAt 0 1 3 0 0 0 0 1 0\n"
               << "Camera \"perspective\" \"float fov\" 45\n"
               << "WorldBegin\n"
               << "  LightSource \"infinite\" \"rgb L\" [0.2 0.2 0.2]\n"
               << "  LightSource \"point\" \"point3 from\" [0 2 0] \"rgb I\" [4 4 4]\n"
               << "  AttributeBegin\n"
               << "    AreaLightSource \"diffuse\" \"rgb L\" [2 2 2]\n"
               << "    Shape \"trianglemesh\" \"point3 P\" [ -1 2 -1 1 2 -1 1 2 1 ] "
                  "\"integer indices\" [0 1 2]\n"
               << "  AttributeEnd\n"
               << "  Material \"diffuse\" \"rgb reflectance\" [0.5 0.5 0.5]\n"
               << "  Shape \"trianglemesh\" \"point3 P\" [ -2 0 -2 2 0 -2 2 0 2 ] "
                  "\"integer indices\" [0 1 2]\n"
               << "WorldEnd\n";
        }

        SceneData base = CreateBuiltinScene(BuiltinSceneId::kCornell);
        GpuPunctualLight baseP{};
        baseP.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        baseP.colorIntensity = Vec3f(2.0f);
        base.punctualLights.push_back(baseP);
        HostInfiniteLight baseInf{};
        baseInf.envMap.width = 2u;
        baseInf.envMap.height = 1u;
        baseInf.envMap.rgbaFloat = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        base.infiniteLights.push_back(baseInf);

        uint8_t gWarm = base.GetOrAddLightGroup("warm");
        uint8_t gCool = base.GetOrAddLightGroup("cool");
        uint8_t gSky = base.GetOrAddLightGroup("sky");
        base.SetAreaLightGroup(0u, gWarm);
        base.SetPunctualLightGroup(0u, gCool);
        base.SetInfiniteLightGroup(0u, gSky);
        base.SetObjectName(1u, "base_room");
        base.SetMaterialName(0u, "base_white");

        const size_t baseAreaCount = base.areaLights.size();
        const size_t basePunctCount = base.punctualLights.size();
        const size_t baseInfCount = base.infiniteLights.size();
        const size_t baseMatCount = base.materials.size();
        TEST_ASSERT(AppendSceneFromFile(tmpPbrt.string(), &base),
                    "AppendSceneFromFile failed with light group & crypto name tables");

        TEST_ASSERT(base.lightGroupNames.size() == 4u && base.lightGroupNames[gWarm] == "warm" &&
                        base.lightGroupNames[gCool] == "cool" &&
                        base.lightGroupNames[gSky] == "sky",
                    "AppendSceneFromFile corrupted lightGroupNames");
        TEST_ASSERT(base.areaLightGroups.size() == base.areaLights.size() &&
                        base.areaLightGroups[0u] == gWarm &&
                        base.areaLights.size() > baseAreaCount &&
                        base.areaLightGroups[baseAreaCount] == 0u,
                    "AppendSceneFromFile failed merging areaLightGroups");
        TEST_ASSERT(base.punctualLightGroups.size() == base.punctualLights.size() &&
                        base.punctualLightGroups[0u] == gCool &&
                        base.punctualLights.size() > basePunctCount &&
                        base.punctualLightGroups[basePunctCount] == 0u,
                    "AppendSceneFromFile failed merging punctualLightGroups");
        TEST_ASSERT(base.infiniteLightGroups.size() == base.infiniteLights.size() &&
                        base.infiniteLightGroups[0u] == gSky &&
                        base.infiniteLights.size() > baseInfCount &&
                        base.infiniteLightGroups[baseInfCount] == 0u,
                    "AppendSceneFromFile failed merging infiniteLightGroups");
        TEST_ASSERT(base.objectNames.size() >= 2u && base.objectNames[1u] == "base_room",
                    "AppendSceneFromFile corrupted objectNames");
        TEST_ASSERT(base.materialNames.size() == base.materials.size() &&
                        base.materialNames[0u] == "base_white" &&
                        base.materials.size() > baseMatCount,
                    "AppendSceneFromFile failed merging materialNames");

        std::error_code ec;
        std::filesystem::remove(tmpPbrt, ec);
    }

    {
        const uint32_t w = 4u;
        const uint32_t h = 3u;
        const size_t pix = static_cast<size_t>(w) * h;
        const uint32_t hObj1 = CryptoHashToFloatBits(CryptoMurmurHash3_32("hero_A", 6u, 0u));
        const uint32_t hObj2 = CryptoHashToFloatBits(CryptoMurmurHash3_32("hero_B", 6u, 0u));

        std::vector<float> beauty(pix * 3u, 0.5f);
        std::vector<float> crypto00(pix * 4u, 0.0f);
        for (size_t i = 0u; i < pix; ++i) {
            crypto00[i * 4u + 0u] = CryptoBitsToFloat(hObj1);
            crypto00[i * 4u + 1u] = 0.75f;
            crypto00[i * 4u + 2u] = CryptoBitsToFloat(hObj2);
            crypto00[i * 4u + 3u] = 0.25f;
        }
        char manifestBuf[128];
        std::snprintf(manifestBuf, sizeof(manifestBuf), "{\"hero_A\":\"%08x\",\"hero_B\":\"%08x\"}",
                      hObj1, hObj2);
        std::string pfx = "cryptomatte/" + CryptoLayerPrefixId("crypto_object") + "/";
        std::vector<ExrStringAttr> attrs = {
            {pfx + "name", "crypto_object"},
            {pfx + "hash", "MurmurHash3_32"},
            {pfx + "conversion", "uint32_to_float32"},
            {pfx + "manifest", manifestBuf},
        };

        const std::filesystem::path tmpExr =
            std::filesystem::temp_directory_path() / "momonga_test_p41_crypto_strattr.exr";
        std::vector<ExrLayer> layers = {
            {"", beauty.data(), 3u},
            {"crypto_object00", crypto00.data(), 4u},
        };
        TEST_ASSERT(SaveMultiLayerEXR(tmpExr.string(), w, h, layers, attrs),
                    "SaveMultiLayerEXR with stringAttrs failed");

        ExrReadInfo exrInfo;
        std::string exrErr;
        TEST_ASSERT(ReadExrFile(tmpExr.string(), &exrInfo, &exrErr),
                    "ReadExrFile failed on Cryptomatte EXR");

        int matchedAttrs = 0;
        for (const ExrStringAttr& expected : attrs) {
            const auto it = exrInfo.stringAttrs.find(expected.name);
            if (it != exrInfo.stringAttrs.end()) {
                TEST_ASSERT(it->second == expected.value,
                            "Cryptomatte header attribute value mismatch");
                ++matchedAttrs;
            }
        }
        TEST_ASSERT(matchedAttrs == static_cast<int>(attrs.size()),
                    "Missing Cryptomatte custom string attributes in EXR header");

        auto findCh = [&](const char* cname) -> const float* {
            const auto it = exrInfo.channels.find(cname);
            return (it != exrInfo.channels.end()) ? it->second.data() : nullptr;
        };
        const float* chR = findCh("crypto_object00.R");
        const float* chG = findCh("crypto_object00.G");
        const float* chB = findCh("crypto_object00.B");
        const float* chA = findCh("crypto_object00.A");
        TEST_ASSERT(chR != nullptr && chG != nullptr && chB != nullptr && chA != nullptr,
                    "Missing crypto_object00.R/G/B/A channels in EXR");
        TEST_ASSERT(FloatToBits(chR[0]) == hObj1 && fabsf(chG[0] - 0.75f) < 1e-6f &&
                        FloatToBits(chB[0]) == hObj2 && fabsf(chA[0] - 0.25f) < 1e-6f,
                    "Cryptomatte float-bit ID or coverage mismatch on EXR readback");

        std::error_code ec;
        std::filesystem::remove(tmpExr, ec);
    }

    std::printf("[PASS] TestP41LpeLightGroupCryptoHost\n");
    return true;
}

bool TestP41SppmMathAndCliHost() {
    using namespace pbrt;

    {
        const float vals[] = {-1e6f, -12.5f, -1e-5f, -0.0f, 0.0f, 1e-5f, 0.5f, 42.25f, 1e6f};
        uint32_t prevOrdered = 0u;
        for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); ++i) {
            uint32_t u = SppmFloatToOrderedUint(vals[i]);
            float rt = SppmOrderedUintToFloat(u);
            TEST_ASSERT(rt == vals[i] || (vals[i] == 0.0f && rt == 0.0f),
                        "SppmFloatToOrderedUint round-trip mismatch");
            if (i > 0u) {
                TEST_ASSERT(u >= prevOrdered, "SppmFloatToOrderedUint must preserve order");
            }
            prevOrdered = u;
        }
    }

    {
        const Point3f gridMin(-5.0f, -2.0f, -4.0f);
        const float maxR = 0.08f;
        const float cellSize = SppmComputeCellSize(maxR, 1e-4f);
        const float invCellSize = 1.0f / cellSize;

        uint32_t rng = 0x517CC1B7u;
        auto nextF = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            return static_cast<float>(rng & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
        };

        for (int i = 0; i < 200; ++i) {
            Point3f vpPos(gridMin.x + 10.0f * nextF(), gridMin.y + 6.0f * nextF(),
                          gridMin.z + 8.0f * nextF());
            float r = maxR * (0.1f + 0.9f * nextF());
            SppmCellRange cr = SppmComputeVisiblePointCellRange(vpPos, r, gridMin, invCellSize);
            uint32_t count = cr.CellCount();
            TEST_ASSERT(count >= 1u && count <= 8u,
                        "SPPM visible point must overlap between 1 and 8 hash cells");

            for (int k = 0; k < 16; ++k) {
                Vec3f d(nextF() * 2.0f - 1.0f, nextF() * 2.0f - 1.0f, nextF() * 2.0f - 1.0f);
                float len = Length(d);
                if (len < 1e-4f) continue;
                Vec3f off = (d / len) * (r * 0.99f * nextF());
                Point3f pPhoton = vpPos + off;
                SppmCellCoord pc = SppmPointToCell(pPhoton, gridMin, invCellSize);
                TEST_ASSERT(
                    pc.x >= cr.minX && pc.x <= cr.maxX && pc.y >= cr.minY && pc.y <= cr.maxY &&
                        pc.z >= cr.minZ && pc.z <= cr.maxZ,
                    "Photon within radius r must land inside VP's inserted hash cell range");
                uint32_t bucket = SppmHashCell(pc.x, pc.y, pc.z);
                TEST_ASSERT(bucket < kSppmHashSize, "SPPM hash bucket out of range");
            }
        }
    }

    {
        const Vec3f trueIrradiance(2.4f, 1.35f, 0.72f);
        const float alpha = 2.0f / 3.0f;
        const float sceneArea = 10.0f;
        const uint32_t photonsPerIter = 200000u;
        const float initialRadius = 0.25f;
        float radius = initialRadius;
        float N = 0.0f;
        Vec3f tau(0.0f);
        uint64_t totalPhotons = 0ull;

        float prevRadius = radius;
        for (int iter = 0; iter < 64; ++iter) {
            float diskArea = kPi * radius * radius;
            float expectedM = static_cast<float>(photonsPerIter) * (diskArea / sceneArea);
            uint32_t M = static_cast<uint32_t>(std::max(1.0f, std::round(expectedM)));
            Vec3f phi = trueIrradiance * (sceneArea * static_cast<float>(M));

            float rNext = 0.0f;
            float nNext = 0.0f;
            Vec3f tauNext(0.0f);
            SppmProgressiveUpdate(radius, N, tau, M, phi, alpha, &rNext, &nNext, &tauNext);
            TEST_ASSERT(rNext < prevRadius, "SPPM radius must shrink monotonically when M > 0");
            TEST_ASSERT(nNext > N, "SPPM effective photon count N must grow");

            radius = rNext;
            N = nNext;
            tau = tauNext;
            prevRadius = radius;
            totalPhotons += static_cast<uint64_t>(photonsPerIter);
        }

        TEST_ASSERT(radius < initialRadius * 0.55f,
                    "SPPM radius should shrink substantially over 64 iterations");
        Vec3f est = SppmEvalIndirectRadiance(tau, radius, totalPhotons);
        float errR = fabsf(est.x - trueIrradiance.x) / trueIrradiance.x;
        float errG = fabsf(est.y - trueIrradiance.y) / trueIrradiance.y;
        float errB = fabsf(est.z - trueIrradiance.z) / trueIrradiance.z;
        TEST_ASSERT(errR < 0.01f && errG < 0.01f && errB < 0.01f,
                    "SPPM progressive estimator must converge within <1% of analytic irradiance");

        float rSame = 0.0f;
        float nSame = 0.0f;
        Vec3f tauSame(0.0f);
        SppmProgressiveUpdate(radius, N, tau, 0u, Vec3f(0.0f), alpha, &rSame, &nSame, &tauSame);
        TEST_ASSERT(rSame == radius && nSame == N && tauSame.x == tau.x && tauSame.y == tau.y &&
                        tauSame.z == tau.z,
                    "SPPM update with M=0 must leave state unchanged");
    }

    {
        auto pPath = TryParseEnumDescriptor(kIntegratorTypeDescriptors, "path");
        auto pPt = TryParseEnumDescriptor(kIntegratorTypeDescriptors, "pt");
        auto pPathTracer = TryParseEnumDescriptor(kIntegratorTypeDescriptors, "pathtracer");
        auto pSppm = TryParseEnumDescriptor(kIntegratorTypeDescriptors, "sppm");
        auto pPhoton = TryParseEnumDescriptor(kIntegratorTypeDescriptors, "photon");
        auto pPhotons = TryParseEnumDescriptor(kIntegratorTypeDescriptors, "photons");
        auto pBad = TryParseEnumDescriptor(kIntegratorTypeDescriptors, "bdpt_invalid");
        auto pEmpty = TryParseEnumDescriptor(kIntegratorTypeDescriptors, "");
        TEST_ASSERT(pPath.has_value() && *pPath == IntegratorType::kPath,
                    "Expected 'path' -> IntegratorType::kPath");
        TEST_ASSERT(pPt.has_value() && *pPt == IntegratorType::kPath,
                    "Expected 'pt' -> IntegratorType::kPath");
        TEST_ASSERT(pPathTracer.has_value() && *pPathTracer == IntegratorType::kPath,
                    "Expected 'pathtracer' -> IntegratorType::kPath");
        TEST_ASSERT(pSppm.has_value() && *pSppm == IntegratorType::kSppm,
                    "Expected 'sppm' -> IntegratorType::kSppm");
        TEST_ASSERT(pPhoton.has_value() && *pPhoton == IntegratorType::kSppm,
                    "Expected 'photon' -> IntegratorType::kSppm");
        TEST_ASSERT(pPhotons.has_value() && *pPhotons == IntegratorType::kSppm,
                    "Expected 'photons' -> IntegratorType::kSppm");
        TEST_ASSERT(!pBad.has_value() && !pEmpty.has_value(),
                    "Invalid integrator strings must be rejected");

        std::filesystem::path tmpPbrt =
            std::filesystem::temp_directory_path() / "momonga_test_p41_sppm_directive.pbrt";
        TempFileGuard guard(tmpPbrt.string());
        {
            std::ofstream ofs(tmpPbrt);
            TEST_ASSERT(ofs.good(),
                        "Failed to create temporary PBRT scene for SPPM directive test");
            ofs << "Integrator \"sppm\" \"integer maxdepth\" [ 7 ]\n"
                << "Sampler \"zsobol\" \"integer pixelsamples\" [ 16 ]\n"
                << "Camera \"perspective\" \"float fov\" [ 45 ]\n"
                << "WorldBegin\n"
                << "LightSource \"point\" \"point3 from\" [ 0 2 0 ] \"rgb I\" [ 10 10 10 ]\n"
                << "Material \"diffuse\" \"rgb reflectance\" [ 0.7 0.7 0.7 ]\n"
                << "Shape \"trianglemesh\" \"integer indices\" [ 0 1 2 ] "
                   "\"point3 P\" [ -1 0 -1  1 0 -1  0 0 1 ]\n"
                << "WorldEnd\n";
        }
        SceneData loaded{};
        TEST_ASSERT(LoadSceneFromFile(tmpPbrt.string(), &loaded),
                    "Failed to load temporary PBRT scene with Integrator \"sppm\"");
        TEST_ASSERT(loaded.renderDirectives.integratorName.has_value() &&
                        *loaded.renderDirectives.integratorName == "sppm",
                    "PBRT Integrator \"sppm\" directive must populate integratorName");
        TEST_ASSERT(loaded.renderDirectives.maxDepth.has_value() &&
                        *loaded.renderDirectives.maxDepth == 7,
                    "PBRT Integrator maxdepth must parse alongside sppm");
    }

    std::printf("[PASS] TestP41SppmMathAndCliHost\n");
    return true;
}

bool TestP52CoreMathAndStrongTypesHost() {
    using namespace pbrt;

    static_assert(sizeof(Vec3f) == 12 && sizeof(Point3f) == 12 && sizeof(Normal3f) == 12);
    static_assert(sizeof(TriGeom) == 48 && alignof(TriGeom) == 16);
    static_assert(sizeof(GpuRayDiff) == 64 && alignof(GpuRayDiff) == 16);
    static_assert(sizeof(Quaternion) == 16 && alignof(Quaternion) == 16);
    static_assert(std::is_trivially_copyable_v<Vec3f> && std::is_standard_layout_v<Vec3f>);
    static_assert(std::is_trivially_copyable_v<Point3f> && std::is_standard_layout_v<Point3f>);
    static_assert(std::is_trivially_copyable_v<Normal3f> && std::is_standard_layout_v<Normal3f>);
    static_assert(std::is_trivially_copyable_v<Vec2i> && std::is_standard_layout_v<Vec2i>);
    static_assert(std::is_trivially_copyable_v<Vec3i> && std::is_standard_layout_v<Vec3i>);
    static_assert(std::is_trivially_copyable_v<Vec2f> && std::is_standard_layout_v<Vec2f>);
    static_assert(std::is_trivially_copyable_v<Vec4f> && std::is_standard_layout_v<Vec4f>);

    static_assert(!std::is_same_v<Point3f, Vec3f> && !std::is_convertible_v<Point3f, Vec3f>);
    static_assert(!std::is_same_v<Vec3f, Point3f> && !std::is_convertible_v<Vec3f, Point3f>);
    static_assert(!std::is_same_v<Point3f, Normal3f> && !std::is_convertible_v<Point3f, Normal3f>);
    static_assert(!std::is_same_v<Normal3f, Point3f> && !std::is_convertible_v<Normal3f, Point3f>);
    static_assert(!std::is_same_v<Vec3f, Normal3f> && !std::is_convertible_v<Vec3f, Normal3f>);
    static_assert(!std::is_same_v<Normal3f, Vec3f> && !std::is_convertible_v<Normal3f, Vec3f>);

    static_assert(std::is_constructible_v<Vec3f, Point3f>);
    static_assert(std::is_constructible_v<Vec3f, Normal3f>);
    static_assert(std::is_constructible_v<Point3f, Vec3f>);
    static_assert(std::is_constructible_v<Normal3f, Vec3f>);
    static_assert(!std::is_constructible_v<Point3f, Normal3f>);
    static_assert(!std::is_constructible_v<Normal3f, Point3f>);

    {
        Point3f p1(1.0f, 2.0f, 3.0f);
        Point3f p2(4.0f, 6.0f, 3.0f);
        Vec3f v(0.5f, -1.0f, 2.0f);
        Normal3f n(0.0f, 3.0f, 4.0f);

        static_assert(std::is_same_v<decltype(p1 + v), Point3f>);
        static_assert(std::is_same_v<decltype(p1 - v), Point3f>);
        static_assert(std::is_same_v<decltype(p2 - p1), Vec3f>);
        static_assert(std::is_same_v<decltype(p1 + p2), Point3f>);
        static_assert(std::is_same_v<decltype(Normalize(n)), Normal3f>);
        static_assert(std::is_same_v<decltype(FaceForward(n, v)), Normal3f>);
        static_assert(std::is_same_v<decltype(FaceForward(n, n)), Normal3f>);
        static_assert(std::is_same_v<decltype(FaceForward(v, n)), Vec3f>);
        static_assert(std::is_same_v<decltype(FaceForward(v, v)), Vec3f>);
        static_assert(std::is_same_v<decltype(Cross(n, v)), Vec3f>);
        static_assert(std::is_same_v<decltype(Cross(v, n)), Vec3f>);
        static_assert(std::is_same_v<decltype(Cross(n, n)), Vec3f>);

        TEST_ASSERT(fabsf(DistanceSquared(p1, p2) - 25.0f) < 1e-6f &&
                        fabsf(Distance(p1, p2) - 5.0f) < 1e-6f,
                    "Point3f Distance / DistanceSquared mismatch");
        Point3f mid = Lerp(0.5f, p1, p2);
        TEST_ASSERT(mid == Point3f(2.5f, 4.0f, 3.0f), "Point3f Lerp mismatch");
        TEST_ASSERT(Min(p1, p2) == Point3f(1.0f, 2.0f, 3.0f) &&
                        Max(p1, p2) == Point3f(4.0f, 6.0f, 3.0f),
                    "Point3f Min / Max mismatch");
        TEST_ASSERT(Floor(Point3f(1.9f, -1.1f, 0.0f)) == Point3f(1.0f, -2.0f, 0.0f) &&
                        Ceil(Point3f(1.1f, -1.9f, 0.0f)) == Point3f(2.0f, -1.0f, 0.0f),
                    "Point3f Floor / Ceil mismatch");
        TEST_ASSERT(Permute(p1, 2, 0, 1) == Point3f(3.0f, 1.0f, 2.0f) &&
                        ClampVec(Point3f(-1.0f, 0.5f, 5.0f), 0.0f, 1.0f) ==
                            Point3f(0.0f, 0.5f, 1.0f),
                    "Point3f Permute / ClampVec mismatch");

        Normal3f nu = Normalize(n);
        TEST_ASSERT(fabsf(Length(nu) - 1.0f) < 1e-6f && fabsf(nu.y - 0.6f) < 1e-6f &&
                        fabsf(nu.z - 0.8f) < 1e-6f,
                    "Normal3f Normalize mismatch");
        Normal3f ff = FaceForward(nu, Vec3f(0.0f, -1.0f, -1.0f));
        TEST_ASSERT(Dot(ff, Vec3f(0.0f, -1.0f, -1.0f)) > 0.0f &&
                        fabsf(AbsDot(ff, nu) - 1.0f) < 1e-6f,
                    "Normal3f FaceForward / AbsDot mismatch");
        TEST_ASSERT(Length(Cross(nu, Vec3f(1.0f, 0.0f, 0.0f)) - Vec3f(0.0f, 0.8f, -0.6f)) < 1e-6f,
                    "Cross(Normal3f, Vec3f) mismatch");

        Vec3f vDiv(2.0f, 4.0f, 8.0f);
        vDiv /= 2.0f;
        TEST_ASSERT(vDiv == Vec3f(1.0f, 2.0f, 4.0f) &&
                        fabsf(MinComponent(Vec3f(3.0f, -2.0f, 5.0f)) - (-2.0f)) < 1e-6f &&
                        MinDimension(Vec3f(3.0f, -2.0f, 5.0f)) == 1 &&
                        Floor(Vec3f(1.7f, -0.2f, 2.0f)) == Vec3f(1.0f, -1.0f, 2.0f) &&
                        Ceil(Vec3f(1.2f, -0.8f, 2.0f)) == Vec3f(2.0f, 0.0f, 2.0f),
                    "Vec3f /= / MinComponent / MinDimension / Floor / Ceil mismatch");

        Vec3f gs = GramSchmidt(Vec3f(1.0f, 2.0f, 3.0f), Normalize(Vec3f(0.0f, 0.0f, 1.0f)));
        TEST_ASSERT(fabsf(Dot(gs, Vec3f(0.0f, 0.0f, 1.0f))) < 1e-6f &&
                        Length(gs - Vec3f(1.0f, 2.0f, 0.0f)) < 1e-6f,
                    "GramSchmidt failed");

        Vec3f cs1 = Normalize(Vec3f(0.3f, -0.7f, 0.6f));
        Vec3f cs2(0.0f);
        Vec3f cs3(0.0f);
        CoordinateSystem(cs1, &cs2, &cs3);
        TEST_ASSERT(fabsf(Length(cs2) - 1.0f) < 1e-5f && fabsf(Length(cs3) - 1.0f) < 1e-5f &&
                        fabsf(Dot(cs1, cs2)) < 1e-5f && fabsf(Dot(cs1, cs3)) < 1e-5f &&
                        fabsf(Dot(cs2, cs3)) < 1e-5f &&
                        fabsf(Dot(Cross(cs2, cs3), cs1) - 1.0f) < 1e-5f,
                    "CoordinateSystem did not form right-handed orthonormal basis");

        Frame fn = Frame::FromZ(nu);
        TEST_ASSERT(fabsf(Dot(fn.z, nu) - 1.0f) < 1e-5f && fabsf(Dot(fn.x, fn.y)) < 1e-5f,
                    "Frame::FromZ(Normal3f) failed");
        Normal3f octDec = DecodeOctNormal(EncodeOctUnit(nu));
        TEST_ASSERT(Dot(octDec, nu) > 0.9999f, "EncodeOctUnit(Normal3f) round-trip failed");

        const float qnan = std::numeric_limits<float>::quiet_NaN();
        TEST_ASSERT(HasNaN(Point3f(qnan, 0.0f, 0.0f)) && !IsFinite(Point3f(qnan, 0.0f, 0.0f)) &&
                        HasNaN(Normal3f(0.0f, qnan, 0.0f)) && !IsFinite(Normal3f(0.0f, qnan, 0.0f)),
                    "HasNaN / IsFinite failed for Point3f / Normal3f");
    }

    {
        const float af = 10000.125f;
        const float bf = 10000.125f;
        const float cf = 10000.0f;
        const float df = 10000.25f;
        const float exactF = 0.015625f;
        const float naiveF = af * bf - cf * df;
        const float fmaDiffF = DifferenceOfProducts(af, bf, cf, df);
        const float fmaSumF = SumOfProducts(af, bf, -cf, df);
        TEST_ASSERT(fabsf(naiveF - exactF) > 1.0f,
                    "Cancellation test input did not trigger naive FP32 cancellation");
        TEST_ASSERT(fabsf(fmaDiffF - exactF) < 1e-7f && fabsf(fmaSumF - exactF) < 1e-7f,
                    "FP32 DifferenceOfProducts / SumOfProducts lost accuracy under cancellation");

        const double ad = 1e8 + 0.125;
        const double bd = 1e8 + 0.125;
        const double cd = 1e8;
        const double dd = 1e8 + 0.25;
        const double exactD = 0.015625;
        const double naiveD = ad * bd - cd * dd;
        const double fmaDiffD = DifferenceOfProducts(ad, bd, cd, dd);
        const double fmaSumD = SumOfProducts(ad, bd, -cd, dd);
        TEST_ASSERT(std::fabs(naiveD - exactD) > 0.01,
                    "Cancellation test input did not trigger naive FP64 cancellation");
        TEST_ASSERT(std::fabs(fmaDiffD - exactD) < 1e-12 && std::fabs(fmaSumD - exactD) < 1e-12,
                    "FP64 DifferenceOfProducts / SumOfProducts lost accuracy under cancellation");
    }

    {
        const float x = 1.0f / 3.0f;
        const float y = 1.0f / 7.0f;
        const double xd = static_cast<double>(x);
        const double yd = static_cast<double>(y);
        TEST_ASSERT(static_cast<double>(AddRoundDown(x, y)) <= xd + yd &&
                        static_cast<double>(AddRoundUp(x, y)) >= xd + yd,
                    "AddRoundDown/Up failed containment");
        TEST_ASSERT(static_cast<double>(SubRoundDown(x, y)) <= xd - yd &&
                        static_cast<double>(SubRoundUp(x, y)) >= xd - yd,
                    "SubRoundDown/Up failed containment");
        TEST_ASSERT(static_cast<double>(MulRoundDown(x, y)) <= xd * yd &&
                        static_cast<double>(MulRoundUp(x, y)) >= xd * yd,
                    "MulRoundDown/Up failed containment");
        TEST_ASSERT(static_cast<double>(DivRoundDown(x, y)) <= xd / yd &&
                        static_cast<double>(DivRoundUp(x, y)) >= xd / yd,
                    "DivRoundDown/Up failed containment");
        TEST_ASSERT(static_cast<double>(SqrtRoundDown(x)) <= std::sqrt(xd) &&
                        static_cast<double>(SqrtRoundUp(x)) >= std::sqrt(xd),
                    "SqrtRoundDown/Up failed containment");

        Interval ivA = Interval::FromValueAndError(3.0f, 1e-4f);
        Interval ivB = Interval::FromValueAndError(-2.0f, 2e-4f);
        TEST_ASSERT(ivA.InRange(3.0f) && ivA.Width() >= 2e-4f && ivA.AbsoluteError() >= 1e-4f &&
                        fabsf(ivA.Midpoint() - 3.0f) < 1e-6f,
                    "Interval::FromValueAndError invariants failed");

        Interval ivChain = FMA(ivA, ivB, Interval(10.0f)) / Interval(3.0f);
        const float trueChain = static_cast<float>((3.0 * -2.0 + 10.0) / 3.0);
        TEST_ASSERT(ivChain.InRange(trueChain) && ivChain.Width() < 2e-3f,
                    "Interval arithmetic chain did not tightly contain true value");

        Interval straddle(-2.0f, 3.0f);
        Interval sq = Sqr(straddle);
        TEST_ASSERT(sq.low == 0.0f && sq.high >= 9.0f && sq.high < 9.001f,
                    "Interval Sqr across zero did not tighten lower bound to 0");
        Interval ab = Abs(straddle);
        TEST_ASSERT(ab.low == 0.0f && ab.high == 3.0f, "Interval Abs across zero failed");
        Interval divZero = Interval(1.0f, 2.0f) / straddle;
        TEST_ASSERT(
            divZero.low == -kInfinity && divZero.high == kInfinity,
            "Interval division by zero-containing interval must span [-kInfinity, kInfinity]");

        const double r0Ref = 5000.0 - std::sqrt(25000000.0 - 1.0);
        const double r1Ref = 5000.0 + std::sqrt(25000000.0 - 1.0);
        Interval it0, it1;
        TEST_ASSERT(Quadratic(Interval(1.0f), Interval(-1e4f), Interval(1.0f), &it0, &it1),
                    "Interval Quadratic failed to find roots");
        TEST_ASSERT(
            static_cast<double>(it0.low) <= r0Ref && static_cast<double>(it0.high) >= r0Ref &&
                static_cast<double>(it1.low) <= r1Ref && static_cast<double>(it1.high) >= r1Ref &&
                it0.Width() < 1e-6f && it1.Width() < 1e-2f,
            "Interval Quadratic did not tightly bracket exact cancellation roots");

        Interval noT0, noT1;
        TEST_ASSERT(!Quadratic(Interval(1.0f), Interval(2.0f), Interval(5.0f), &noT0, &noT1),
                    "Interval Quadratic should reject negative discriminant");
        Interval linT0, linT1;
        TEST_ASSERT(Quadratic(Interval(0.0f), Interval(2.0f), Interval(-6.0f), &linT0, &linT1) &&
                        linT0.InRange(3.0f) && linT1.InRange(3.0f),
                    "Interval Quadratic degenerate linear case failed");

        EFloat efA(1.0f / 3.0f, 1e-6f);
        EFloat efB(7.0f, 1e-5f);
        EFloat efC = (efA * efB + EFloat(2.0f)) / EFloat(5.0f);
        const double efTrue = ((1.0 / 3.0) * 7.0 + 2.0) / 5.0;
        TEST_ASSERT(efC.LowerBound() <= efC.v && efC.v <= efC.UpperBound() &&
                        static_cast<double>(efC.LowerBound()) <= efTrue &&
                        static_cast<double>(efC.UpperBound()) >= efTrue &&
                        efC.GetAbsoluteError() >= fabsf(efC.v - static_cast<float>(efTrue)) &&
                        efC.ToInterval() == Interval(efC.LowerBound(), efC.UpperBound()),
                    "EFloat arithmetic / ToInterval / GetAbsoluteError containment failed");

        EFloat et0, et1;
        TEST_ASSERT(Quadratic(EFloat(1.0f), EFloat(-1e4f), EFloat(1.0f), &et0, &et1),
                    "EFloat Quadratic failed to find roots");
        TEST_ASSERT(et0.LowerBound() <= et0.v && et0.v <= et0.UpperBound() &&
                        et1.LowerBound() <= et1.v && et1.v <= et1.UpperBound() &&
                        static_cast<double>(et0.LowerBound()) <= r0Ref &&
                        static_cast<double>(et0.UpperBound()) >= r0Ref &&
                        static_cast<double>(et1.LowerBound()) <= r1Ref &&
                        static_cast<double>(et1.UpperBound()) >= r1Ref &&
                        fabsf(et0.v - static_cast<float>(r0Ref)) < 1e-9f,
                    "EFloat Quadratic did not bracket exact cancellation roots");
        EFloat eno0, eno1;
        TEST_ASSERT(!Quadratic(EFloat(1.0f), EFloat(2.0f), EFloat(5.0f), &eno0, &eno1),
                    "EFloat Quadratic should reject negative discriminant");
    }

    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        TEST_ASSERT(TanTheta(Vec3f(0.0f, 0.0f, 0.0f)) == 0.0f &&
                        Tan2Theta(Vec3f(0.0f, 0.0f, 0.0f)) == 0.0f,
                    "Zero-length TanTheta/Tan2Theta must return 0");
        TEST_ASSERT(TanTheta(Vec3f(0.0f, 0.0f, 1.0f)) == 0.0f &&
                        Tan2Theta(Vec3f(0.0f, 0.0f, -1.0f)) == 0.0f,
                    "Pole TanTheta/Tan2Theta must return 0");
        TEST_ASSERT(TanTheta(Vec3f(qnan, 0.0f, 0.0f)) == 0.0f &&
                        Tan2Theta(Vec3f(qnan, 0.0f, 0.0f)) == 0.0f,
                    "NaN TanTheta/Tan2Theta must return finite 0");

        const float tanPos = TanTheta(Vec3f(1.0f, 0.0f, 1e-15f));
        const float tanNeg = TanTheta(Vec3f(1.0f, 0.0f, -1e-15f));
        const float tanZeroZ = TanTheta(Vec3f(1.0f, 0.0f, 0.0f));
        const float tan2ZeroZ = Tan2Theta(Vec3f(1.0f, 0.0f, 0.0f));
        TEST_ASSERT(std::isfinite(tanPos) && std::isfinite(tanNeg) && std::isfinite(tanZeroZ) &&
                        std::isfinite(tan2ZeroZ) && tanPos > 0.0f && tanNeg < 0.0f &&
                        fabsf(tanPos + tanNeg) < 1e-3f && fabsf(tanZeroZ - 1e12f) < 1e6f &&
                        fabsf(tan2ZeroZ - 1e24f) < 1e18f,
                    "Grazing TanTheta/Tan2Theta did not clamp finitely with preserved sign");

        TEST_ASSERT(fabsf(TanTheta(Vec3f(0.6f, 0.0f, 0.8f)) - 0.75f) < 1e-6f &&
                        fabsf(TanTheta(Vec3f(0.6f, 0.0f, -0.8f)) + 0.75f) < 1e-6f &&
                        fabsf(Tan2Theta(Vec3f(0.6f, 0.0f, 0.8f)) - 0.5625f) < 1e-6f,
                    "Regular-angle TanTheta/Tan2Theta inaccurate");
    }

    {
        Vec2i i2a(3, -4);
        Vec2i i2b(1, 2);
        TEST_ASSERT((i2a + i2b) == Vec2i(4, -2) && (i2a - i2b) == Vec2i(2, -6) &&
                        (i2a * 2) == Vec2i(6, -8) && (2 * i2b) == Vec2i(2, 4) &&
                        (-i2a) == Vec2i(-3, 4) && Abs(i2a) == Vec2i(3, 4) &&
                        Min(i2a, i2b) == Vec2i(1, -4) && Max(i2a, i2b) == Vec2i(3, 2) &&
                        Dot(i2a, i2b) == -5 && LengthSquared(i2a) == 25,
                    "Vec2i operations failed");

        Vec3i i3a(2, -3, 6);
        Vec3i i3b(1, 4, -2);
        TEST_ASSERT((i3a + i3b) == Vec3i(3, 1, 4) && (i3a - i3b) == Vec3i(1, -7, 8) &&
                        Abs(i3a) == Vec3i(2, 3, 6) && Min(i3a, i3b) == Vec3i(1, -3, -2) &&
                        Max(i3a, i3b) == Vec3i(2, 4, 6) && Dot(i3a, i3b) == -22 &&
                        LengthSquared(i3a) == 49,
                    "Vec3i operations failed");

        Vec2f f2a(3.0f, -4.0f);
        Vec2f f2b(1.0f, 2.0f);
        TEST_ASSERT(fabsf(Length(f2a) - 5.0f) < 1e-6f && fabsf(Dot(f2a, f2b) + 5.0f) < 1e-6f &&
                        fabsf(Length(Normalize(f2a)) - 1.0f) < 1e-6f &&
                        MinComponent(f2a) == -4.0f && MaxComponent(f2a) == 3.0f &&
                        MaxDimension(f2a) == 0 && Floor(Vec2f(1.9f, -1.1f)) == Vec2f(1.0f, -2.0f) &&
                        Ceil(Vec2f(1.1f, -1.9f)) == Vec2f(2.0f, -1.0f) &&
                        ClampVec(f2a, -1.0f, 1.0f) == Vec2f(1.0f, -1.0f) &&
                        Lerp(0.5f, f2a, f2b) == Vec2f(2.0f, -1.0f),
                    "Vec2f operations failed");

        Vec4f f4a(1.0f, 2.0f, 3.0f, 4.0f);
        Vec4f f4b(2.0f, 0.0f, -1.0f, 2.0f);
        TEST_ASSERT(f4a.XYZ() == Vec3f(1.0f, 2.0f, 3.0f) && fabsf(Dot(f4a, f4b) - 7.0f) < 1e-6f &&
                        fabsf(LengthSquared(f4a) - 30.0f) < 1e-6f &&
                        fabsf(Length(Normalize(f4a)) - 1.0f) < 1e-6f &&
                        (f4a + f4b) == Vec4f(3.0f, 2.0f, 2.0f, 6.0f) &&
                        Min(f4a, f4b) == Vec4f(1.0f, 0.0f, -1.0f, 2.0f) &&
                        Max(f4a, f4b) == Vec4f(2.0f, 2.0f, 3.0f, 4.0f),
                    "Vec4f operations failed");

        Bounds2i b2iEmpty;
        TEST_ASSERT(b2iEmpty.Empty() && b2iEmpty.Degenerate() && b2iEmpty.Area() == 0,
                    "Default Bounds2i should be empty/degenerate");
        Bounds2i b2iA(Vec2i(0, 0), Vec2i(10, 20));
        Bounds2i b2iB(Vec2i(5, 10), Vec2i(15, 30));
        TEST_ASSERT(b2iA.Area() == 200 && b2iA.Corner(3) == Vec2i(10, 20) &&
                        Inside(Vec2i(10, 20), b2iA) && !InsideExclusive(Vec2i(10, 20), b2iA) &&
                        InsideExclusive(Vec2i(9, 19), b2iA) && Overlaps(b2iA, b2iB) &&
                        Intersect(b2iA, b2iB) == Bounds2i(Vec2i(5, 10), Vec2i(10, 20)) &&
                        Union(b2iA, b2iB) == Bounds2i(Vec2i(0, 0), Vec2i(15, 30)) &&
                        Expand(b2iA, 2) == Bounds2i(Vec2i(-2, -2), Vec2i(12, 22)),
                    "Bounds2i operations failed");
        Bounds2i b2iDisjoint = Intersect(b2iA, Bounds2i(Vec2i(20, 0), Vec2i(30, 10)));
        TEST_ASSERT(b2iDisjoint.Empty() && b2iDisjoint.Degenerate() && b2iDisjoint.Area() == 0,
                    "Disjoint Bounds2i Intersect must be degenerate");

        Bounds2f b2f(Vec2f(1.0f, 2.0f), Vec2f(5.0f, 10.0f));
        TEST_ASSERT(fabsf(b2f.Area() - 32.0f) < 1e-5f &&
                        Length(b2f.Lerp(Vec2f(0.25f, 0.5f)) - Vec2f(2.0f, 6.0f)) < 1e-6f &&
                        Length(b2f.Offset(Vec2f(2.0f, 6.0f)) - Vec2f(0.25f, 0.5f)) < 1e-6f,
                    "Bounds2f Area / Lerp / Offset failed");

        Bounds3f b3Empty;
        TEST_ASSERT(b3Empty.Empty() && b3Empty.Degenerate() && b3Empty.Volume() == 0.0f &&
                        !b3Empty.IntersectP(Ray(Point3f(0.0f), Vec3f(1.0f, 0.0f, 0.0f))),
                    "Default Bounds3f empty/degenerate checks failed");
        Bounds3f b3A(Point3f(0.0f, 0.0f, 0.0f), Point3f(2.0f, 6.0f, 4.0f));
        Bounds3f b3B(Point3f(1.0f, 3.0f, 2.0f), Point3f(5.0f, 7.0f, 6.0f));
        Point3f sphC;
        float sphR = 0.0f;
        b3A.BoundingSphere(&sphC, &sphR);
        TEST_ASSERT(fabsf(b3A.Volume() - 48.0f) < 1e-5f && b3A.MaximumExtent() == 1 &&
                        b3A.Corner(7) == Point3f(2.0f, 6.0f, 4.0f) &&
                        b3A.Lerp(Vec3f(0.5f, 0.5f, 0.5f)) == Point3f(1.0f, 3.0f, 2.0f) &&
                        Length(b3A.Offset(Point3f(1.0f, 3.0f, 2.0f)) - Vec3f(0.5f)) < 1e-6f &&
                        Inside(Point3f(2.0f, 6.0f, 4.0f), b3A) &&
                        !InsideExclusive(Point3f(2.0f, 6.0f, 4.0f), b3A) && Overlaps(b3A, b3B) &&
                        Intersect(b3A, b3B) ==
                            Bounds3f(Point3f(1.0f, 3.0f, 2.0f), Point3f(2.0f, 6.0f, 4.0f)) &&
                        Expand(b3A, 1.0f) ==
                            Bounds3f(Point3f(-1.0f, -1.0f, -1.0f), Point3f(3.0f, 7.0f, 5.0f)) &&
                        sphC == Point3f(1.0f, 3.0f, 2.0f) &&
                        fabsf(sphR - sqrtf(1.0f + 9.0f + 4.0f)) < 1e-5f &&
                        DistanceSquared(Point3f(1.0f, 1.0f, 1.0f), b3A) == 0.0f &&
                        fabsf(DistanceSquared(Point3f(5.0f, 10.0f, 4.0f), b3A) - 25.0f) < 1e-5f,
                    "Bounds3f API checks failed");
        float ht0 = 0.0f;
        float ht1 = 0.0f;
        TEST_ASSERT(
            b3A.IntersectP(Ray(Point3f(-2.0f, 3.0f, 2.0f), Vec3f(1.0f, 0.0f, 0.0f)), &ht0, &ht1) &&
                fabsf(ht0 - 2.0f) < 1e-5f && fabsf(ht1 - 4.0f) < 1e-4f,
            "Bounds3f::IntersectP hit mismatch");
        TEST_ASSERT(!b3A.IntersectP(Ray(Point3f(-2.0f, 9.0f, 2.0f), Vec3f(1.0f, 0.0f, 0.0f))),
                    "Bounds3f::IntersectP should miss ray outside Y slab");
    }

    {
        Quaternion q1 = Quaternion::FromAxisAngle(Vec3f(0.0f, 1.0f, 0.0f), kPiOver2);
        Quaternion q2 = Quaternion::FromAxisAngle(Vec3f(1.0f, 0.0f, 0.0f), kPiOver4);
        Quaternion qProd = q2 * q1;
        Vec3f v(1.0f, 2.0f, 3.0f);
        TEST_ASSERT(Length(qProd.Rotate(v) - q2.Rotate(q1.Rotate(v))) < 1e-5f,
                    "Quaternion Hamilton product * did not compose rotations");
        Quaternion qScaled = 2.5f * q1;
        Quaternion qInv = qScaled.Inverse();
        Quaternion qId = qScaled * qInv;
        TEST_ASSERT(fabsf(qId.x) < 1e-5f && fabsf(qId.y) < 1e-5f && fabsf(qId.z) < 1e-5f &&
                        fabsf(qId.w - 1.0f) < 1e-5f,
                    "Quaternion * Inverse did not produce identity for non-unit quaternion");
        Quaternion qSum = q1 + q2;
        Quaternion qDiff = qSum - q2;
        Quaternion qDiv = (q1 * 4.0f) / 4.0f;
        TEST_ASSERT(fabsf(qDiff.x - q1.x) < 1e-6f && fabsf(qDiff.w - q1.w) < 1e-6f &&
                        fabsf(qDiv.y - q1.y) < 1e-6f && (-q1) == (q1 * -1.0f) && q1 != q2,
                    "Quaternion arithmetic / equality operators failed");
    }

    {
        Ray primary(Point3f(1.0f, 2.0f, 3.0f), Normalize(Vec3f(0.0f, -0.2f, -1.0f)), 50.0f);
        RayDifferential rdInvalid(primary);
        TEST_ASSERT(!rdInvalid.hasDifferentials && !rdInvalid.ToGpuRayDiff().IsValid() &&
                        !RayDifferential::FromRayAndGpuDiff(primary, GpuRayDiff::Invalid())
                             .hasDifferentials,
                    "Invalid RayDifferential round-trip failed");

        RayDifferential rd(primary);
        rd.hasDifferentials = true;
        rd.rxOrigin = primary.o + Vec3f(0.02f, 0.0f, 0.0f);
        rd.ryOrigin = primary.o + Vec3f(0.0f, 0.04f, 0.0f);
        rd.rxDirection = primary.d + Vec3f(0.01f, 0.0f, 0.0f);
        rd.ryDirection = primary.d + Vec3f(0.0f, 0.02f, 0.0f);

        GpuRayDiff gpuDiff = rd.ToGpuRayDiff();
        RayDifferential rt = RayDifferential::FromRayAndGpuDiff(primary, gpuDiff);
        TEST_ASSERT(gpuDiff.IsValid() && rt.hasDifferentials && rt.rxOrigin == rd.rxOrigin &&
                        rt.ryOrigin == rd.ryOrigin && rt.rxDirection == rd.rxDirection &&
                        rt.ryDirection == rd.ryDirection && rt.o == primary.o &&
                        rt.d == primary.d && rt.tMax == primary.tMax,
                    "RayDifferential <-> GpuRayDiff round-trip mismatch");

        rt.ScaleDifferentials(0.5f);
        TEST_ASSERT(Length((rt.rxOrigin - rt.o) - Vec3f(0.01f, 0.0f, 0.0f)) < 1e-6f &&
                        Length((rt.ryOrigin - rt.o) - Vec3f(0.0f, 0.02f, 0.0f)) < 1e-6f &&
                        Length((rt.rxDirection - rt.d) - Vec3f(0.005f, 0.0f, 0.0f)) < 1e-6f &&
                        Length((rt.ryDirection - rt.d) - Vec3f(0.0f, 0.01f, 0.0f)) < 1e-6f,
                    "RayDifferential::ScaleDifferentials(0.5) mismatch");
    }

    {
        const RGBColorSpace srgb = RGBColorSpace::sRGB();
        const RGBColorSpace spaces[4] = {
            RGBColorSpace::sRGB(),
            RGBColorSpace::ACEScg(),
            RGBColorSpace::Rec2020(),
            RGBColorSpace::DisplayP3(),
        };
        const ColorSpace enums[4] = {
            ColorSpace::kLinearSRGB,
            ColorSpace::kACEScg,
            ColorSpace::kRec2020,
            ColorSpace::kDisplayP3,
        };
        const Vec3f testColors[4] = {
            Vec3f(1.0f, 1.0f, 1.0f),
            Vec3f(0.8f, 0.25f, 0.1f),
            Vec3f(0.15f, 0.7f, 0.35f),
            Vec3f(0.2f, 0.3f, 0.9f),
        };

        float maxForwardErr = 0.0f;
        float maxReverseErr = 0.0f;
        for (int si = 0; si < 4; ++si) {
            const RGBColorSpace& cs = spaces[si];
            const RGBColorSpace fromE = RGBColorSpace::FromEnum(enums[si]);
            TEST_ASSERT(cs.r == fromE.r && cs.g == fromE.g && cs.b == fromE.b && cs.w == fromE.w,
                        "RGBColorSpace factory / FromEnum chromaticity mismatch");

            Vec3f whiteXYZ = cs.ToXYZ(Vec3f(1.0f, 1.0f, 1.0f));
            Vec3f expWhiteXYZ = color_detail::CieXYToXYZ(cs.w);
            TEST_ASSERT(Length(whiteXYZ - expWhiteXYZ) < 1e-5f && fabsf(whiteXYZ.y - 1.0f) < 1e-5f,
                        "RGBColorSpace whitepoint ToXYZ mismatch");

            const Mat3f refFwd = GetLinearSRGBToSpaceMatrix(enums[si]);
            const Mat3f refRev = GetSpaceToLinearSRGBMatrix(enums[si]);
            for (const Vec3f& rgb : testColors) {
                Vec3f xyz = cs.ToXYZ(rgb);
                Vec3f rt = cs.FromXYZ(xyz);
                TEST_ASSERT(Length(rt - rgb) < 1e-5f && fabsf(cs.Luminance(rgb) - xyz.y) < 1e-6f,
                            "RGBColorSpace ToXYZ / FromXYZ / Luminance mismatch");

                Vec3f conv = srgb.ConvertRGBTo(rgb, cs);
                Vec3f refConv = MulMat3f(refFwd, rgb);
                float fwdErr = Length(conv - refConv);
                maxForwardErr = fmaxf(maxForwardErr, fwdErr);

                Vec3f back = cs.ConvertRGBTo(conv, srgb);
                Vec3f refBack = MulMat3f(refRev, conv);
                float revErr = fmaxf(Length(back - rgb), Length(back - refBack));
                maxReverseErr = fmaxf(maxReverseErr, revErr);
            }
        }
        TEST_ASSERT(
            maxForwardErr < 1e-4f && maxReverseErr < 1e-4f,
            "RGBColorSpace::ConvertRGBTo deviated from canonical GetLinearSRGBToSpaceMatrix");

        Vec3f acesWhite = srgb.ConvertRGBTo(Vec3f(1.0f, 1.0f, 1.0f), RGBColorSpace::ACEScg());
        TEST_ASSERT(
            Length(acesWhite - Vec3f(1.0f, 1.0f, 1.0f)) < 1e-4f,
            "Bradford chromatic adaptation did not preserve achromatic white sRGB -> ACEScg");

        const float qNan = std::numeric_limits<float>::quiet_NaN();
        TEST_ASSERT(isnan(NextFloatUp(qNan)) && isnan(NextFloatDown(qNan)),
                    "NextFloatUp/NextFloatDown must preserve NaN");
        Bounds3f unitBox(Point3f(0.0f, 0.0f, 0.0f), Point3f(1.0f, 1.0f, 1.0f));
        TEST_ASSERT(
            !unitBox.IntersectP(Ray(Point3f(qNan, 0.5f, 0.5f), Vec3f(1.0f, 0.0f, 0.0f))) &&
                !unitBox.IntersectP(Ray(Point3f(-1.0f, 0.5f, 0.5f), Vec3f(1.0f, qNan, 0.0f))) &&
                !unitBox.IntersectP(Ray(Point3f(-1.0f, 0.5f, 0.5f), Vec3f(1.0f, 0.0f, 0.0f), qNan)),
            "Bounds3f::IntersectP must reject NaN rays");
        TEST_ASSERT(
            unitBox.IntersectP(Ray(Point3f(0.0f, 0.5f, -1.0f), Vec3f(-0.0f, 0.0f, 1.0f))) &&
                unitBox.IntersectP(Ray(Point3f(1.0f, 0.5f, -1.0f), Vec3f(-0.0f, 0.0f, 1.0f))),
            "Bounds3f::IntersectP must handle -0.0f ray directions on box faces");
        Interval nanIv(qNan, 1.0f);
        TEST_ASSERT(isnan(nanIv.low) || isnan(nanIv.high), "Interval(NaN, x) must preserve NaN");
        TEST_ASSERT(isnan(Sqrt(Interval(qNan)).low) && isnan(Sqrt(EFloat(qNan)).v),
                    "Sqrt(Interval/EFloat NaN) must propagate NaN");
        Interval qIv0, qIv1;
        EFloat qEf0, qEf1;
        TEST_ASSERT(!Quadratic(Interval(0.0f), Interval(qNan), Interval(1.0f), &qIv0, &qIv1) &&
                        !Quadratic(Interval(1.0f), Interval(qNan), Interval(1.0f), &qIv0, &qIv1) &&
                        !Quadratic(EFloat(0.0f), EFloat(qNan), EFloat(1.0f), &qEf0, &qEf1) &&
                        !Quadratic(EFloat(1.0f), EFloat(qNan), EFloat(1.0f), &qEf0, &qEf1),
                    "Interval/EFloat Quadratic must reject NaN coefficients");

        std::printf(
            "[PASS] TestP52CoreMathAndStrongTypesHost (colorFwdErr=%.2e, colorRevErr=%.2e)\n",
            maxForwardErr, maxReverseErr);
    }

    return true;
}

bool TestP52TransformAndAnimatedTransformHost() {
    using namespace pbrt;

    auto maxMat4IdentityErr = [](const Mat4f& a) -> float {
        float maxErr = 0.0f;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                float target = (r == c) ? 1.0f : 0.0f;
                maxErr = fmaxf(maxErr, fabsf(a(r, c) - target));
            }
        }
        return maxErr;
    };

    auto maxMat4Diff = [](const Mat4f& a, const Mat4f& b) -> float {
        float maxErr = 0.0f;
        for (int i = 0; i < 16; ++i) {
            maxErr = fmaxf(maxErr, fabsf(a.m[i] - b.m[i]));
        }
        return maxErr;
    };

    float illCondMaxErr = 0.0f;
    float zeroPivotTinyDetMaxErr = 0.0f;
    {
        Mat4f shear;
        shear(0, 1) = 0.5f;
        shear(0, 2) = -0.25f;
        shear(1, 2) = 0.3f;

        Mat4f mIll = Mat4f::Scale(1e-3f, 2e-3f, 5e-4f) *
                     Mat4f::Rotate(37.0f, Vec3f(1.0f, 2.0f, 3.0f)) * shear *
                     Mat4f::Translate(Vec3f(1e5f, -5e4f, 2e5f));
        bool invOk = false;
        Mat4f mIllInv = mIll.Inverse(&invOk);
        illCondMaxErr = maxMat4IdentityErr(mIll * mIllInv);
        TEST_ASSERT(invOk && illCondMaxErr < 1e-5f,
                    "FP64 pivoted Mat4f::Inverse failed accuracy bar on ill-conditioned matrix");

        Mat4f perm;
        for (int i = 0; i < 16; ++i)
            perm.m[i] = 0.0f;
        perm(0, 1) = 1.0f;
        perm(1, 2) = 1.0f;
        perm(2, 0) = 1.0f;
        perm(3, 3) = 1.0f;
        Mat4f mTiny = perm * Mat4f::Scale(1e-4f, 2e-4f, 5e-5f) * shear *
                      Mat4f::Translate(Vec3f(1e5f, -5e4f, 2e5f));
        bool tinyOk = false;
        Mat4f mTinyInv = mTiny.Inverse(&tinyOk);
        zeroPivotTinyDetMaxErr = maxMat4IdentityErr(mTiny * mTinyInv);
        TEST_ASSERT(tinyOk && zeroPivotTinyDetMaxErr < 1e-5f,
                    "FP64 pivoted Mat4f::Inverse failed on zero-diagonal tiny-det matrix");

        {
            bool bigTransOk = false;
            Mat4f bigTrans = Mat4f::Translate(Vec3f(1e14f, 0.0f, 0.0f));
            Mat4f bigTransInv = bigTrans.Inverse(&bigTransOk);
            TEST_ASSERT(bigTransOk && fabsf(bigTransInv(0, 3) + 1e14f) < 1e8f,
                        "Mat4f::Inverse falsely rejected Translate(1e14)");

            bool mixedOk = false;
            Mat4f mixed =
                Mat4f::Translate(Vec3f(1e8f, 0.0f, 0.0f)) * Mat4f::Scale(1e-6f, 1.0f, 1.0f);
            Mat4f mixedInv = mixed.Inverse(&mixedOk);
            TEST_ASSERT(mixedOk && maxMat4IdentityErr(mixed * mixedInv) < 1e-4f,
                        "Mat4f::Inverse falsely rejected Translate(1e8)*Scale(1e-6)");

            bool subScaleOk = false;
            Mat4f subScale = Mat4f::Scale(1e-31f, 1e-31f, 1e-31f);
            Mat4f subScaleInv = subScale.Inverse(&subScaleOk);
            TEST_ASSERT(subScaleOk && maxMat4IdentityErr(subScale * subScaleInv) < 1e-5f,
                        "Mat4f::Inverse falsely rejected Scale(1e-31)");
        }

        Mat4f singZeroRow = Mat4f::Scale(1.0f, 0.0f, 1.0f);
        bool singOk = true;
        Mat4f singInv = singZeroRow.Inverse(&singOk);
        TEST_ASSERT(!singOk && singInv == Mat4f::Identity(),
                    "Singular zero-scale matrix must set invertible=false and return Identity");

        Mat4f singDep;
        singDep(0, 0) = 1.0f;
        singDep(0, 1) = 2.0f;
        singDep(0, 2) = 3.0f;
        singDep(1, 0) = 4.0f;
        singDep(1, 1) = 5.0f;
        singDep(1, 2) = 6.0f;
        singDep(2, 0) = 5.0f;
        singDep(2, 1) = 7.0f;
        singDep(2, 2) = 9.0f;
        bool depOk = true;
        Mat4f depInv = singDep.Inverse(&depOk);
        TEST_ASSERT(!depOk && depInv == Mat4f::Identity(),
                    "Rank-deficient matrix must set invertible=false and return Identity");

        Mat4f nanMat;
        nanMat(1, 2) = std::numeric_limits<float>::quiet_NaN();
        bool nanOk = true;
        Mat4f nanInv = nanMat.Inverse(&nanOk);
        TEST_ASSERT(!nanOk && nanInv == Mat4f::Identity(),
                    "NaN matrix must set invertible=false and return Identity");

        TEST_ASSERT(maxMat4Diff(Mat4f::RotateX(35.0f),
                                Mat4f::Rotate(35.0f, Vec3f(1.0f, 0.0f, 0.0f))) < 1e-6f &&
                        maxMat4Diff(Mat4f::RotateY(-42.0f),
                                    Mat4f::Rotate(-42.0f, Vec3f(0.0f, 1.0f, 0.0f))) < 1e-6f &&
                        maxMat4Diff(Mat4f::RotateZ(117.0f),
                                    Mat4f::Rotate(117.0f, Vec3f(0.0f, 0.0f, 1.0f))) < 1e-6f,
                    "Mat4f::RotateX/Y/Z mismatch vs Mat4f::Rotate");

        Mat4f mDet =
            Mat4f::Scale(2.0f, -3.0f, 5.0f) * Mat4f::Rotate(40.0f, Vec3f(1.0f, 1.0f, 0.0f));
        TEST_ASSERT(fabsf(mDet.Determinant3x3() + 30.0f) < 1e-4f &&
                        fabsf(mDet.Determinant() + 30.0f) < 1e-4f,
                    "Mat4f::Determinant / Determinant3x3 mismatch");
        TEST_ASSERT(mDet.Transpose().Transpose() == mDet && mDet != Mat4f::Identity(),
                    "Mat4f::Transpose / equality mismatch");
    }

    {
        Transform id = Transform::Identity();
        TEST_ASSERT(id.IsIdentity() && !id.HasScale() && !id.SwapsHandedness(),
                    "Transform::Identity flags mismatch");

        Transform tTrans = Transform::Translate(Vec3f(3.0f, -5.0f, 7.0f));
        Transform tRot = Transform::Rotate(33.0f, Vec3f(1.0f, 2.0f, 3.0f));
        Transform tScale = Transform::Scale(2.0f, 0.5f, 4.0f);
        Transform tComp = tTrans * tRot * tScale;

        TEST_ASSERT(!tComp.IsIdentity() && tComp.HasScale() && !tComp.SwapsHandedness(),
                    "Composed TRS Transform flags mismatch");
        TEST_ASSERT(!(tTrans * tRot).HasScale(),
                    "Rigid Translate*Rotate Transform must not report HasScale");
        TEST_ASSERT(Transform::Scale(-1.0f, 1.0f, 1.0f).SwapsHandedness() &&
                        !Transform::Scale(-1.0f, -1.0f, 1.0f).SwapsHandedness(),
                    "Transform::SwapsHandedness reflection check failed");

        Transform tInv = tComp.Inverse();
        TEST_ASSERT(tInv.m == tComp.mInv && tInv.mInv == tComp.m && tInv.Inverse() == tComp &&
                        maxMat4IdentityErr(tComp.m * tComp.mInv) < 1e-5f,
                    "Transform O(1) Inverse or cached mInv parity failed");

        Transform tT = tComp.Transpose();
        TEST_ASSERT(tT.m == tComp.m.Transpose() && tT.mInv == tComp.mInv.Transpose(),
                    "Transform::Transpose failed");

        Quaternion q = Quaternion::FromAxisAngle(Vec3f(1.0f, -2.0f, 0.5f), Radians(57.0f));
        Transform tTrs = Transform::FromTRS(Vec3f(3.0f, -5.0f, 7.0f), q, Vec3f(2.0f, 0.5f, 4.0f));
        Mat4f mTrsRef = Mat4f::FromTRS(Vec3f(3.0f, -5.0f, 7.0f), q, Vec3f(2.0f, 0.5f, 4.0f));
        TEST_ASSERT(maxMat4Diff(tTrs.m, mTrsRef) < 1e-5f &&
                        maxMat4IdentityErr(tTrs.m * tTrs.mInv) < 1e-5f,
                    "Transform::FromTRS matrix or cached inverse mismatch");

        Point3f p(1.25f, -2.5f, 0.75f);
        Vec3f v(0.4f, -0.8f, 1.2f);
        Point3f tp = tComp(p);
        Point3f tpv = tComp(p + v);
        Vec3f tv = tComp(v);
        TEST_ASSERT(Length((tpv - tp) - tv) < 1e-5f && Length(tInv(tp) - p) < 1e-5f &&
                        Length(tInv(tv) - v) < 1e-5f,
                    "Transform Point3f / Vec3f affinity or round-trip failed");

        Normal3f n = Normalize(Normal3f(1.0f, 2.0f, -1.5f));
        Vec3f t1 = Normalize(Vec3f(2.0f, -1.0f, 0.0f));
        Vec3f t2 = Normalize(Cross(Vec3f(n), t1));
        TEST_ASSERT(fabsf(Dot(n, t1)) < 1e-6f && fabsf(Dot(n, t2)) < 1e-6f,
                    "Input normal/tangent frame not orthogonal");

        Normal3f nt = tComp(n);
        Vec3f t1t = tComp(t1);
        Vec3f t2t = tComp(t2);
        Vec3f wrongNormalAsVec = tComp(Vec3f(n));
        TEST_ASSERT(fabsf(Dot(nt, t1t)) < 1e-5f && fabsf(Dot(nt, t2t)) < 1e-5f &&
                        fabsf(Dot(wrongNormalAsVec, t1t)) > 0.25f,
                    "Transform(Normal3f) failed inverse-transpose orthogonality under non-uniform "
                    "scale");
        TEST_ASSERT(tComp(Normal3f(0.0f, 0.0f, 0.0f)) == Normal3f(0.0f, 0.0f, 0.0f),
                    "Transform(Normal3f(0)) must return finite zero normal");
    }

    {
        Point3f eye(3.0f, 4.0f, 5.0f);
        Point3f target(0.0f, 1.0f, -2.0f);
        Vec3f up(0.0f, 1.0f, 0.0f);
        Transform look = Transform::LookAt(eye, target, up);
        TEST_ASSERT(!look.HasScale() && !look.SwapsHandedness() &&
                        maxMat4IdentityErr(look.m * look.mInv) < 1e-5f,
                    "Transform::LookAt must be right-handed orthonormal");
        Point3f camEye = look(eye);
        Point3f camTarget = look(target);
        float dist = Distance(eye, target);
        TEST_ASSERT(Length(Vec3f(camEye)) < 1e-5f &&
                        Length(camTarget - Point3f(0.0f, 0.0f, dist)) < 1e-5f &&
                        Length(look.Inverse()(Point3f(0.0f, 0.0f, 0.0f)) - eye) < 1e-5f,
                    "Transform::LookAt eye/target mapping mismatch");

        Transform lookCollinear = Transform::LookAt(
            Point3f(0.0f, 0.0f, 0.0f), Point3f(0.0f, 5.0f, 0.0f), Vec3f(0.0f, 1.0f, 0.0f));
        TEST_ASSERT(!lookCollinear.SwapsHandedness() &&
                        maxMat4IdentityErr(lookCollinear.m * lookCollinear.mInv) < 1e-5f,
                    "Transform::LookAt collinear up/dir fallback failed");

        Transform ortho = Transform::Orthographic(2.0f, 102.0f);
        Point3f oNear = ortho(Point3f(3.0f, -4.0f, 2.0f));
        Point3f oFar = ortho(Point3f(3.0f, -4.0f, 102.0f));
        Point3f oMid = ortho(Point3f(3.0f, -4.0f, 52.0f));
        TEST_ASSERT(Length(oNear - Point3f(3.0f, -4.0f, 0.0f)) < 1e-5f &&
                        Length(oFar - Point3f(3.0f, -4.0f, 1.0f)) < 1e-5f &&
                        Length(oMid - Point3f(3.0f, -4.0f, 0.5f)) < 1e-5f &&
                        Length(ortho.Inverse()(oMid) - Point3f(3.0f, -4.0f, 52.0f)) < 1e-4f,
                    "Transform::Orthographic mapping or inverse mismatch");

        Transform persp = Transform::Perspective(90.0f, 1.0f, 101.0f);
        Point3f pNear = persp(Point3f(0.0f, 0.0f, 1.0f));
        Point3f pFar = persp(Point3f(0.0f, 0.0f, 101.0f));
        Point3f pEdge = persp(Point3f(5.0f, -5.0f, 5.0f));
        Point3f pSample(1.5f, -0.8f, 10.0f);
        Point3f pRoundTrip = persp.Inverse()(persp(pSample));
        TEST_ASSERT(Length(pNear - Point3f(0.0f, 0.0f, 0.0f)) < 1e-5f &&
                        Length(pFar - Point3f(0.0f, 0.0f, 1.0f)) < 1e-5f &&
                        fabsf(pEdge.x - 1.0f) < 1e-5f && fabsf(pEdge.y + 1.0f) < 1e-5f &&
                        Length(pRoundTrip - pSample) < 1e-4f,
                    "Transform::Perspective projection or inverse round-trip mismatch");

        Transform viewProj = persp * look;
        Vec3f viewDir = Normalize(target - eye);
        Point3f ndcNear = viewProj(eye + viewDir * 1.0f);
        Point3f ndcFar = viewProj(eye + viewDir * 101.0f);
        TEST_ASSERT(Length(ndcNear - Point3f(0.0f, 0.0f, 0.0f)) < 1e-4f &&
                        Length(ndcFar - Point3f(0.0f, 0.0f, 1.0f)) < 1e-4f,
                    "Perspective * LookAt composition near/far mapping mismatch");
    }

    {
        Transform xf = Transform::Translate(Vec3f(123.456f, -78.901f, 45.678f)) *
                       Transform::Rotate(61.0f, Vec3f(1.0f, -1.0f, 2.0f)) *
                       Transform::Scale(1.75f, 0.65f, 2.35f);
        Point3f p(17.3f, -29.7f, 11.1f);
        Vec3f pErr;
        Point3f pt = xf.ApplyPoint(p, &pErr);

        double ex = static_cast<double>(xf.m(0, 0)) * p.x + static_cast<double>(xf.m(0, 1)) * p.y +
                    static_cast<double>(xf.m(0, 2)) * p.z + static_cast<double>(xf.m(0, 3));
        double ey = static_cast<double>(xf.m(1, 0)) * p.x + static_cast<double>(xf.m(1, 1)) * p.y +
                    static_cast<double>(xf.m(1, 2)) * p.z + static_cast<double>(xf.m(1, 3));
        double ez = static_cast<double>(xf.m(2, 0)) * p.x + static_cast<double>(xf.m(2, 1)) * p.y +
                    static_cast<double>(xf.m(2, 2)) * p.z + static_cast<double>(xf.m(2, 3));
        TEST_ASSERT(std::fabs(static_cast<double>(pt.x) - ex) <= static_cast<double>(pErr.x) &&
                        std::fabs(static_cast<double>(pt.y) - ey) <= static_cast<double>(pErr.y) &&
                        std::fabs(static_cast<double>(pt.z) - ez) <= static_cast<double>(pErr.z) &&
                        MaxComponent(pErr) > 0.0f && MaxComponent(pErr) < 1e-3f,
                    "Transform::ApplyPoint error bound did not tightly contain FP64 exact result");

        Vec3f errIn(1e-3f, 2e-3f, 1.5e-3f);
        Vec3f errOut;
        Point3f ptProp = xf.ApplyPoint(p, errIn, &errOut);
        for (int mask = 0; mask < 8; ++mask) {
            double px = static_cast<double>(p.x) + ((mask & 1) ? errIn.x : -errIn.x);
            double py = static_cast<double>(p.y) + ((mask & 2) ? errIn.y : -errIn.y);
            double pz = static_cast<double>(p.z) + ((mask & 4) ? errIn.z : -errIn.z);
            double tx = static_cast<double>(xf.m(0, 0)) * px +
                        static_cast<double>(xf.m(0, 1)) * py +
                        static_cast<double>(xf.m(0, 2)) * pz + static_cast<double>(xf.m(0, 3));
            double ty = static_cast<double>(xf.m(1, 0)) * px +
                        static_cast<double>(xf.m(1, 1)) * py +
                        static_cast<double>(xf.m(1, 2)) * pz + static_cast<double>(xf.m(1, 3));
            double tz = static_cast<double>(xf.m(2, 0)) * px +
                        static_cast<double>(xf.m(2, 1)) * py +
                        static_cast<double>(xf.m(2, 2)) * pz + static_cast<double>(xf.m(2, 3));
            TEST_ASSERT(
                std::fabs(static_cast<double>(ptProp.x) - tx) <= static_cast<double>(errOut.x) &&
                    std::fabs(static_cast<double>(ptProp.y) - ty) <=
                        static_cast<double>(errOut.y) &&
                    std::fabs(static_cast<double>(ptProp.z) - tz) <= static_cast<double>(errOut.z),
                "Transform::ApplyPoint(p, pErrorIn, &pErrorOut) missed perturbed FP64 corner");
        }

        Ray r(Point3f(1.0f, 2.0f, 3.0f), Normalize(Vec3f(0.3f, -0.4f, 0.8f)), 25.0f);
        RayDifferential rd(r);
        rd.hasDifferentials = true;
        rd.rxOrigin = r.o + Vec3f(0.05f, 0.0f, 0.0f);
        rd.ryOrigin = r.o + Vec3f(0.0f, 0.05f, 0.0f);
        rd.rxDirection = Normalize(r.d + Vec3f(0.02f, 0.0f, 0.0f));
        rd.ryDirection = Normalize(r.d + Vec3f(0.0f, 0.02f, 0.0f));

        RayDifferential rdT = xf(rd);
        TEST_ASSERT(rdT.hasDifferentials && Length(rdT.d - xf(r.d)) < 1e-5f &&
                        Length(rdT.At(rdT.tMax) - xf(r.At(r.tMax))) < 1e-3f &&
                        Length(rdT.rxOrigin - xf(rd.rxOrigin)) < 1e-5f &&
                        Length(rdT.ryOrigin - xf(rd.ryOrigin)) < 1e-5f &&
                        Length(rdT.rxDirection - xf(rd.rxDirection)) < 1e-5f &&
                        Length(rdT.ryDirection - xf(rd.ryDirection)) < 1e-5f,
                    "Transform(RayDifferential) mismatch");

        RayDifferential rdNoDiff(r);
        TEST_ASSERT(!xf(rdNoDiff).hasDifferentials,
                    "Transform(RayDifferential) must preserve hasDifferentials=false");

        Bounds3f localB(Point3f(-1.0f, -2.0f, -0.5f), Point3f(2.0f, 1.0f, 3.0f));
        Bounds3f worldB = xf(localB);
        for (int mask = 0; mask < 8; ++mask) {
            Point3f wc = xf(localB.Corner(mask));
            TEST_ASSERT(Inside(wc, worldB),
                        "Transform(Bounds3f) did not contain transformed box corner");
        }
        TEST_ASSERT(xf(Bounds3f{}).Degenerate(),
                    "Transform(empty Bounds3f) must remain degenerate");
    }

    {
        Transform startXf = Transform::Translate(Vec3f(-1.0f, 0.5f, 0.0f)) *
                            Transform::Rotate(10.0f, Vec3f(0.0f, 1.0f, 0.0f)) *
                            Transform::Scale(1.0f, 1.5f, 0.75f);
        Transform endXf = Transform::Translate(Vec3f(3.0f, -1.5f, 2.0f)) *
                          Transform::Rotate(130.0f, Vec3f(0.0f, 1.0f, 0.0f)) *
                          Transform::Scale(2.0f, 0.5f, 1.25f);

        FixedAnimatedTransform fixed(startXf, 0.2f, endXf, 0.8f);
        AnimatedTransform hostAnim =
            AnimatedTransform::FromTransforms({startXf, endXf}, 0.2f, 0.8f);
        AnimatedTransformView view = hostAnim.View();

        FixedAnimatedTransform staticFixed(startXf, 0.0f, startXf, 1.0f);
        TEST_ASSERT(fixed.HasMotion() && hostAnim.HasMotion() && view.HasMotion() &&
                        !staticFixed.HasMotion(),
                    "Animated transform HasMotion detection mismatch");

        const float sampleTimes[7] = {0.0f, 0.2f, 0.35f, 0.5f, 0.65f, 0.8f, 1.0f};
        Point3f p(0.5f, -0.25f, 1.0f);
        Vec3f v(1.0f, 0.0f, 0.0f);
        Normal3f n(0.0f, 1.0f, 0.0f);
        Ray r(p, Normalize(Vec3f(0.2f, -0.5f, 0.8f)), 10.0f);

        for (float t : sampleTimes) {
            Transform tfFixed = fixed.Evaluate(t);
            Transform tfAnim = hostAnim.EvaluateTransform(t);
            Transform tfView = view.EvaluateTransform(t);
            TEST_ASSERT(maxMat4Diff(tfFixed.m, tfAnim.m) < 1e-6f &&
                            maxMat4Diff(tfFixed.mInv, tfAnim.mInv) < 1e-5f &&
                            maxMat4Diff(tfFixed.m, tfView.m) < 1e-6f &&
                            maxMat4IdentityErr(tfFixed.m * tfFixed.mInv) < 1e-5f,
                        "FixedAnimatedTransform / AnimatedTransformView / AnimatedTransform matrix "
                        "parity failed");

            Point3f pf = fixed(t, p);
            Point3f pv = view(t, p);
            Point3f pa = hostAnim(t, p);
            Vec3f vf = fixed(t, v);
            Normal3f nf = fixed(t, n);
            Ray rf = fixed(t, r);
            TEST_ASSERT(Length(pf - pv) < 1e-6f && Length(pf - pa) < 1e-6f &&
                            Length(vf - view(t, v)) < 1e-6f &&
                            Length(Vec3f(nf - view(t, n))) < 1e-5f && fabsf(Dot(nf, vf)) < 1e-5f &&
                            Length(rf.o - view(t, r).o) < 1e-6f &&
                            Length(rf.d - view(t, r).d) < 1e-6f,
                        "Animated transform application or normal orthogonality parity failed");
        }

        Bounds3f localBox(Point3f(-0.5f, -0.25f, -0.5f), Point3f(1.5f, 0.75f, 0.5f));
        Bounds3f mbFixed = fixed.MotionBounds(localBox, 0.2f, 0.8f);
        Bounds3f mbView = view.MotionBounds(localBox, 0.2f, 0.8f);
        Bounds3f mbHost = hostAnim.MotionBounds(localBox, 0.2f, 0.8f);
        TEST_ASSERT(Length(mbFixed.pMin - mbView.pMin) < 1e-6f &&
                        Length(mbFixed.pMax - mbView.pMax) < 1e-6f &&
                        Length(mbFixed.pMin - mbHost.pMin) < 1e-6f &&
                        Length(mbFixed.pMax - mbHost.pMax) < 1e-6f,
                    "MotionBounds parity across Fixed / View / AnimatedTransform failed");

        for (int s = 0; s <= 100; ++s) {
            float t = 0.2f + 0.6f * (static_cast<float>(s) / 100.0f);
            for (int mask = 0; mask < 8; ++mask) {
                Point3f wp = fixed(t, localBox.Corner(mask));
                TEST_ASSERT(Inside(wp, mbFixed),
                            "MotionBounds failed to contain swept corner along rotating arc");
            }
        }
    }

    std::printf("[PASS] TestP52TransformAndAnimatedTransformHost "
                "(illCondErr=%.2e, zeroPivotTinyDetErr=%.2e)\n",
                illCondMaxErr, zeroPivotTinyDetMaxErr);
    return true;
}

bool TestP52MemoryArenaHardeningHost() {
    struct alignas(32) Aligned32 {
        uint32_t data[8]{};
    };
    struct alignas(64) Aligned64 {
        uint64_t data[8]{};
    };
    struct alignas(128) Aligned128 {
        uint64_t data[16]{};
    };
    struct alignas(256) Aligned256 {
        uint64_t data[32]{};
    };

    {
        MemoryArena arena(512);
        auto isAligned = [](const void* p, std::size_t align) {
            return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) % align) == 0u;
        };

        uint8_t* odd1 = static_cast<uint8_t*>(arena.Alloc(1, 1));
        *odd1 = 0xA1u;
        Aligned32* p32 = arena.AllocNew<Aligned32>();
        for (uint32_t i = 0; i < 8u; ++i)
            p32->data[i] = 0x32000000u + i;

        uint8_t* odd3 = static_cast<uint8_t*>(arena.Alloc(3, 1));
        for (int i = 0; i < 3; ++i)
            odd3[i] = static_cast<uint8_t>(0xB0 + i);
        Aligned64* p64 = arena.AllocNew<Aligned64>();
        for (uint64_t i = 0; i < 8u; ++i)
            p64->data[i] = 0x6400000000000000ull + i;

        uint8_t* odd7 = static_cast<uint8_t*>(arena.Alloc(7, 1));
        for (int i = 0; i < 7; ++i)
            odd7[i] = static_cast<uint8_t>(0xC0 + i);
        Aligned128* p128 = arena.AllocNew<Aligned128>();
        for (uint64_t i = 0; i < 16u; ++i)
            p128->data[i] = 0x1280000000000000ull + i;

        uint8_t* odd13 = static_cast<uint8_t*>(arena.Alloc(13, 1));
        for (int i = 0; i < 13; ++i)
            odd13[i] = static_cast<uint8_t>(0xD0 + i);
        Aligned256* p256 = arena.AllocNew<Aligned256>();
        for (uint64_t i = 0; i < 32u; ++i)
            p256->data[i] = 0x2560000000000000ull + i;

        void* def16 = arena.Alloc(5);
        Aligned64* arr64 = arena.AllocArray<Aligned64>(3, true);
        uint32_t* emptyArr = arena.AllocArray<uint32_t>(0);

        TEST_ASSERT(isAligned(p32, 32), "Aligned32 pointer not 32-byte aligned");
        TEST_ASSERT(isAligned(p64, 64), "Aligned64 pointer not 64-byte aligned");
        TEST_ASSERT(isAligned(p128, 128), "Aligned128 pointer not 128-byte aligned");
        TEST_ASSERT(isAligned(p256, 256), "Aligned256 pointer not 256-byte aligned");
        TEST_ASSERT(isAligned(def16, 16), "Default Alloc pointer not 16-byte aligned");
        TEST_ASSERT(isAligned(arr64, 64) && isAligned(arr64 + 1, 64) && isAligned(arr64 + 2, 64),
                    "AllocArray<Aligned64> elements not 64-byte aligned");
        TEST_ASSERT(emptyArr == nullptr, "AllocArray(0) should return nullptr");

        TEST_ASSERT(*odd1 == 0xA1u, "odd1 corrupted");
        for (uint32_t i = 0; i < 8u; ++i) {
            TEST_ASSERT(p32->data[i] == 0x32000000u + i, "Aligned32 contents corrupted");
        }
        for (int i = 0; i < 3; ++i) {
            TEST_ASSERT(odd3[i] == static_cast<uint8_t>(0xB0 + i), "odd3 corrupted");
        }
        for (uint64_t i = 0; i < 8u; ++i) {
            TEST_ASSERT(p64->data[i] == 0x6400000000000000ull + i, "Aligned64 contents corrupted");
        }
        for (int i = 0; i < 7; ++i) {
            TEST_ASSERT(odd7[i] == static_cast<uint8_t>(0xC0 + i), "odd7 corrupted");
        }
        for (uint64_t i = 0; i < 16u; ++i) {
            TEST_ASSERT(p128->data[i] == 0x1280000000000000ull + i,
                        "Aligned128 contents corrupted");
        }
        for (int i = 0; i < 13; ++i) {
            TEST_ASSERT(odd13[i] == static_cast<uint8_t>(0xD0 + i), "odd13 corrupted");
        }
        for (uint64_t i = 0; i < 32u; ++i) {
            TEST_ASSERT(p256->data[i] == 0x2560000000000000ull + i,
                        "Aligned256 contents corrupted");
        }
        for (int k = 0; k < 3; ++k) {
            for (int j = 0; j < 8; ++j) {
                TEST_ASSERT(arr64[k].data[j] == 0ull, "AllocArray<Aligned64> zero-init failed");
            }
        }
    }

    {
        static std::vector<int>* sLog = nullptr;
        static int sNextId = 0;

        struct TrackedObj {
            int id = 0;
            std::string label;
            TrackedObj() : id(sNextId++), label("arr") {}
            explicit TrackedObj(int customId) : id(customId), label("single") {}
            ~TrackedObj() {
                if (sLog != nullptr) {
                    sLog->push_back(id);
                }
            }
        };

        std::vector<int> dtorLog;
        sLog = &dtorLog;
        sNextId = 100;

        {
            MemoryArena arena(512);
            TrackedObj* o1 = arena.AllocNew<TrackedObj>(10);
            TrackedObj* arr = arena.AllocArray<TrackedObj>(4);
            TrackedObj* o2 = arena.AllocNew<TrackedObj>(20);
            void* b256 = arena.Alloc(256, 256);
            void* b64 = arena.Alloc(256, 64);

            TEST_ASSERT(o1->id == 10 && o2->id == 20, "TrackedObj AllocNew ids mismatch");
            TEST_ASSERT(arr[0].id == 100 && arr[1].id == 101 && arr[2].id == 102 &&
                            arr[3].id == 103 && arr[0].label == "arr",
                        "TrackedObj AllocArray default construction mismatch");
            TEST_ASSERT((reinterpret_cast<std::uintptr_t>(b256) % 256u) == 0u &&
                            (reinterpret_cast<std::uintptr_t>(b64) % 64u) == 0u,
                        "Over-aligned block allocations misaligned");
            TEST_ASSERT(dtorLog.empty(), "Destructors ran prematurely before Reset");

            const std::size_t allocatedBeforeReset = arena.TotalAllocated();
            TEST_ASSERT(allocatedBeforeReset >= 512u, "Unexpected TotalAllocated before Reset");

            arena.Reset();
            const std::vector<int> expectedResetOrder = {20, 103, 102, 101, 100, 10};
            TEST_ASSERT(dtorLog == expectedResetOrder,
                        "Reset() did not invoke destructors in strict reverse LIFO order");
            dtorLog.clear();

            TrackedObj* o3 = arena.AllocNew<TrackedObj>(30);
            TrackedObj* arr2 = arena.AllocArray<TrackedObj>(2);
            void* reused256 = arena.Alloc(256, 256);
            void* reused64 = arena.Alloc(256, 64);
            TEST_ASSERT(o3->id == 30 && arr2[0].id == 104 && arr2[1].id == 105,
                        "Post-Reset TrackedObj ids mismatch");
            TEST_ASSERT((reinterpret_cast<std::uintptr_t>(reused256) % 256u) == 0u &&
                            (reinterpret_cast<std::uintptr_t>(reused64) % 64u) == 0u,
                        "Post-Reset reused blocks misaligned");
            TEST_ASSERT(arena.TotalAllocated() == allocatedBeforeReset,
                        "MemoryArena failed to reuse blocks after Reset()");
            TEST_ASSERT(dtorLog.empty(), "Destructors ran prematurely before ~MemoryArena");
        }

        const std::vector<int> expectedDtorOrder = {105, 104, 30};
        TEST_ASSERT(dtorLog == expectedDtorOrder,
                    "~MemoryArena() did not invoke destructors in strict reverse LIFO order");
        sLog = nullptr;
    }

    {
        static std::vector<int>* sRollbackLog = nullptr;
        static int sConstructCount = 0;

        struct ThrowOnThird {
            int id = 0;
            ThrowOnThird() {
                if (sConstructCount == 2) {
                    throw std::runtime_error("intentional ctor failure");
                }
                id = sConstructCount++;
            }
            ~ThrowOnThird() {
                if (sRollbackLog != nullptr) {
                    sRollbackLog->push_back(id);
                }
            }
        };

        std::vector<int> rollbackLog;
        sRollbackLog = &rollbackLog;
        sConstructCount = 0;

        MemoryArena arena(512);
        bool caughtCtorError = false;
        try {
            (void)arena.AllocArray<ThrowOnThird>(5);
        } catch (const std::runtime_error&) {
            caughtCtorError = true;
        }
        TEST_ASSERT(caughtCtorError, "AllocArray did not propagate constructor exception");
        const std::vector<int> expectedRollback = {1, 0};
        TEST_ASSERT(rollbackLog == expectedRollback,
                    "AllocArray exception rollback did not destroy elements in LIFO order");
        rollbackLog.clear();
        arena.Reset();
        TEST_ASSERT(rollbackLog.empty(),
                    "Reset() double-destroyed elements after failed AllocArray");
        sRollbackLog = nullptr;
    }

    {
        MemoryArena arena(512);
        uint64_t* sentinel = arena.AllocNew<uint64_t>(0xCAFEBABE12345678ull);
        TEST_ASSERT(sentinel != nullptr && *sentinel == 0xCAFEBABE12345678ull,
                    "Initial sentinel allocation failed");

        auto expectBadAlloc = [](auto&& fn) -> bool {
            try {
                (void)fn();
                return false;
            } catch (const std::bad_alloc&) {
                return true;
            }
        };

        constexpr std::size_t kMaxSz = std::numeric_limits<std::size_t>::max();
        TEST_ASSERT(expectBadAlloc([&]() { return arena.Alloc(kMaxSz, 16); }),
                    "Alloc(SIZE_MAX) did not throw std::bad_alloc");
        TEST_ASSERT(expectBadAlloc([&]() { return arena.Alloc(kMaxSz - 3u, 64); }),
                    "Alloc(SIZE_MAX - 3, 64) did not throw std::bad_alloc");
        TEST_ASSERT(expectBadAlloc([&]() { return arena.AllocArray<uint64_t>(kMaxSz / 4u); }),
                    "AllocArray overflow did not throw std::bad_alloc");
        TEST_ASSERT(
            expectBadAlloc([&]() { return arena.Alloc(static_cast<std::size_t>(1) << 60, 64); }),
            "Huge OOM Alloc(1<<60) did not throw std::bad_alloc");
        TEST_ASSERT(expectBadAlloc([&]() { return arena.Alloc(64, 24); }),
                    "Non-power-of-2 alignment did not throw std::bad_alloc");

        TEST_ASSERT(*sentinel == 0xCAFEBABE12345678ull,
                    "Sentinel corrupted after failed OOM/overflow allocations");

        Aligned128* postOom = arena.AllocNew<Aligned128>();
        TEST_ASSERT(postOom != nullptr && (reinterpret_cast<std::uintptr_t>(postOom) % 128u) == 0u,
                    "Post-OOM Aligned128 allocation failed or misaligned");
        postOom->data[0] = 0x1122334455667788ull;
        postOom->data[15] = 0x8877665544332211ull;
        TEST_ASSERT(postOom->data[0] == 0x1122334455667788ull &&
                        postOom->data[15] == 0x8877665544332211ull,
                    "Post-OOM memory write/read failed");
        PBRT_ASSERT(postOom != nullptr);
        PBRT_DASSERT(*sentinel == 0xCAFEBABE12345678ull);
    }

    std::printf("[PASS] TestP52MemoryArenaHardeningHost "
                "(aligns=32/64/128/256, LIFO=ok, rollback=ok, OOM=5/5 bad_alloc)\n");
    return true;
}

} // namespace pbrt_tests
