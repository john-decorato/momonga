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
        DeviceSceneView sv{};
        sv.triGeom = tgs.data();
        sv.triShading = tss.data();
        sv.materials = mats.data();
        sv.specularPrims = sprims.data();
        sv.specularPrimCount = 1u;
        sv.punctualLights = pls.data();
        sv.punctualLightCount = 1u;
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

} // namespace pbrt_tests
