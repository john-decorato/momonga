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
    const std::string envPaths[2] = {
        TestSourceDir() + "/assets/samples/studio.hdr",
        TestSourceDir() + "/assets/samples/studio.exr",
    };

    for (const std::string& path : envPaths) {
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
        for (uint32_t cellCount : grid) {
            if (cellCount > 0u) ++occupied;
            if (cellCount > maxLoad) maxLoad = cellCount;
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

    // 1b. Cross-epoch (>= 256D) decorrelation and stratification for ZSobol and OwenSobol
    {
        constexpr uint32_t kPixCount = 64u;
        constexpr uint32_t kSpp = 64u;
        uint32_t zLoCnt = 0u;
        uint32_t zLoMatch = 0u;
        float zLoSum = 0.0f;
        uint32_t sLoCnt = 0u;
        uint32_t sLoMatch = 0u;
        for (uint32_t pix = 0u; pix < kPixCount; ++pix) {
            uint32_t bins1d[kSpp]{};
            uint32_t grid2d[64]{};
            for (uint32_t s = 0u; s < kSpp; ++s) {
                uint32_t q = ZSobolSampleIndex(pix & 7u, pix >> 3u, s, 6u, kZSobolGlobalSeed);
                float u14 = ZSobolSample1D(q, 14u, kZSobolGlobalSeed);
                float u2062 = ZSobolSample1D(q, 2062u, kZSobolGlobalSeed);
                bins1d[std::min(kSpp - 1u, static_cast<uint32_t>(u2062 * kSpp))] += 1u;
                Vec2f u2 = ZSobolSample2D(q, 1028u, kZSobolGlobalSeed);
                uint32_t gx = std::min(7u, static_cast<uint32_t>(u2.x * 8.0f));
                uint32_t gy = std::min(7u, static_cast<uint32_t>(u2.y * 8.0f));
                grid2d[gy * 8u + gx] += 1u;
                if (u14 < 0.5f) {
                    ++zLoCnt;
                    zLoSum += u2062;
                    if (u2062 < 0.5f) ++zLoMatch;
                }
                uint32_t pSeed = HashCombine(pix, 0x12345678u);
                float s14 = SobolSample1D(s, 14u, pSeed);
                float s2062 = SobolSample1D(s, 2062u, pSeed);
                if (s14 < 0.5f) {
                    ++sLoCnt;
                    if (s2062 < 0.5f) ++sLoMatch;
                }
            }
            for (uint32_t b = 0u; b < kSpp; ++b) {
                TEST_ASSERT(bins1d[b] == 1u && grid2d[b] == 1u,
                            "Cross-epoch ZSobol lost 1D/2D stratification");
            }
        }
        float zProb = static_cast<float>(zLoMatch) / static_cast<float>(zLoCnt);
        float zMean = zLoSum / static_cast<float>(zLoCnt);
        float sProb = static_cast<float>(sLoMatch) / static_cast<float>(sLoCnt);
        TEST_ASSERT(fabsf(zProb - 0.5f) < 0.05f && fabsf(zMean - 0.5f) < 0.05f,
                    "ZSobol cross-epoch dim wrap caused dyadic correlation bias");
        TEST_ASSERT(fabsf(sProb - 0.5f) < 0.05f,
                    "OwenSobol cross-epoch dim wrap caused dyadic correlation bias");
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
        constexpr uint32_t kHalfW = kW / 2u;
        return mse / static_cast<float>(kHalfW * kHalfW);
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
    for (const Vec3f& corner : corners) {
        Vec3f err = Abs(integrateRgb2Spec(corner) - corner);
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
    const std::string volPath = TestSourceDir() + "/build/test_cloud_host.vol";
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
        SurfaceClosure cDiff = BuildClosureFromMaterial(mats[0]);
        SmsCausticResult res{};
        bool ok = TrySolveSmsCausticClosure<false>(
            sv, Point3f(-0.6f, 0.0f, 0.0f), 1e-4f, up, up, false, 0u, cDiff,
            Normalize(Vec3f(0.0f, 1.0f, 0.3f)), 0u, 123u, 0.0f, 0.0f, kAirMediumEntry, &res);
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
        for (float& elem : perm.m)
            elem = 0.0f;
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
            for (uint64_t word : arr64[k].data) {
                TEST_ASSERT(word == 0ull, "AllocArray<Aligned64> zero-init failed");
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
