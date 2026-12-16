#include "test_harness.hpp"

#include "core/math.cuh"
#include "display/image_io.hpp"
#include "materials/material.cuh"
#include "scene/loaders/gltf_loader.hpp"
#include "scene/loaders/mtlx_loader.hpp"
#include "scene/loaders/pbrt_loader.hpp"
#include "scene/loaders/usd_loader.hpp"
#include "scene/procedural_graph.hpp"
#include "scene/procedural_shader.cuh"
#include "scene/scene_loader.hpp"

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
