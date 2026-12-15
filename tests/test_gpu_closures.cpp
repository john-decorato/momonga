#include "test_gpu_helpers.hpp"
#include "test_harness.hpp"
#include "test_kernels.hpp"

#include "accel/bvh_cache.hpp"
#include "accel/cwbvh_traversal.cuh"
#include "camera/realistic_camera.cuh"
#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "denoise/denoiser.hpp"
#include "display/image_io.hpp"
#include "gpu/caustics_sms.cuh"
#include "gpu/path_guiding.cuh"
#include "gpu/restir_gi.cuh"
#include "gpu/wavefront_closure.cuh"
#include "gpu/wavefront_integrator.hpp"
#include "gpu/wavefront_launchers.hpp"
#include "lights/env_map.hpp"
#include "lights/ies_loader.hpp"
#include "lights/light_eval.cuh"
#include "lights/physical_sky.hpp"
#include "materials/bsdf_eval.cuh"
#include "materials/hair_bsdf.cuh"
#include "materials/layered_bsdf.cuh"
#include "materials/medium_stack.cuh"
#include "sampling/pixel_filter.cuh"
#include "sampling/sampler.cuh"
#include "scene/builtin_scenes.hpp"
#include "scene/dds_loader.hpp"
#include "scene/loaders/gltf_loader.hpp"
#include "scene/loaders/mtlx_loader.hpp"
#include "scene/loaders/usd_loader.hpp"
#include "scene/procedural_shader.cuh"
#include "scene/scene_loader.hpp"
#include "scene/subdiv_displace.hpp"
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

bool TestWaveA2ClosureStage1GpuOracle() {
    using namespace pbrt;
    using namespace pbrt_test_kernels;

    auto makeConstTex = [](uint32_t w, uint32_t h, float r, float g, float b, float a,
                           TextureFilter filter = TextureFilter::kPoint) -> HostTexture {
        HostTexture t{};
        t.width = w;
        t.height = h;
        t.filter = filter;
        t.wrap = TextureWrap::kRepeat;
        t.isSRGB = false;
        t.isHDR = true;
        t.rgbaLinear.resize(static_cast<size_t>(w) * h * 4u);
        for (size_t k = 0u; k < static_cast<size_t>(w) * h; ++k) {
            t.rgbaLinear[k * 4u + 0u] = r;
            t.rgbaLinear[k * 4u + 1u] = g;
            t.rgbaLinear[k * 4u + 2u] = b;
            t.rgbaLinear[k * 4u + 3u] = a;
        }
        return t;
    };

    auto makeBumpRampTex = [](uint32_t dim, float slopeU, float slopeV) -> HostTexture {
        HostTexture t{};
        t.width = dim;
        t.height = dim;
        t.filter = TextureFilter::kLinear;
        t.wrap = TextureWrap::kClamp;
        t.isSRGB = false;
        t.isHDR = true;
        t.rgbaLinear.resize(static_cast<size_t>(dim) * dim * 4u);
        for (uint32_t y = 0u; y < dim; ++y) {
            for (uint32_t x = 0u; x < dim; ++x) {
                float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(dim);
                float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(dim);
                float h = 0.1f + slopeU * u + slopeV * v;
                size_t idx = (static_cast<size_t>(y) * dim + x) * 4u;
                t.rgbaLinear[idx + 0u] = h;
                t.rgbaLinear[idx + 1u] = h;
                t.rgbaLinear[idx + 2u] = h;
                t.rgbaLinear[idx + 3u] = 1.0f;
            }
        }
        return t;
    };

    auto packVcol = [](const Vec3f& c) -> uint32_t {
        uint32_t r = static_cast<uint32_t>(std::lround(Clamp(c.x, 0.0f, 1.0f) * 255.0f));
        uint32_t g = static_cast<uint32_t>(std::lround(Clamp(c.y, 0.0f, 1.0f) * 255.0f));
        uint32_t b = static_cast<uint32_t>(std::lround(Clamp(c.z, 0.0f, 1.0f) * 255.0f));
        return r | (g << 8u) | (b << 16u) | 0xFF000000u;
    };

    auto unpackVcol = [](uint32_t vp) -> Vec3f {
        if (vp == 0xFFFFFFFFu) return Vec3f(1.0f);
        return Vec3f(static_cast<float>(vp & 0xFFu) * (1.0f / 255.0f),
                     static_cast<float>((vp >> 8u) & 0xFFu) * (1.0f / 255.0f),
                     static_cast<float>((vp >> 16u) & 0xFFu) * (1.0f / 255.0f));
    };

    SceneData sc;

    const int32_t texAlbedo = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.50f, 0.80f, 0.40f, 1.0f));
    const int32_t texRoughMetal = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.60f, 0.50f, 0.75f, 1.0f));
    const int32_t texNormal = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.65f, 0.35f, 0.90f, 1.0f));
    const int32_t texBump = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeBumpRampTex(8u, 0.32f, 0.24f));
    const int32_t texEmissive = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.80f, 0.40f, 0.20f, 1.0f));
    const int32_t texMixHigh = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.96f, 0.0f, 0.0f, 1.0f));
    const int32_t texCoat = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.80f, 0.60f, 0.0f, 1.0f));
    const int32_t texSheenColor = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.70f, 0.50f, 0.90f, 1.0f));
    const int32_t texSheenRough = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.0f, 0.0f, 0.0f, 0.65f));
    const int32_t texAniso = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.85f, 0.75f, 0.60f, 1.0f));
    const int32_t texTrans = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.70f, 0.0f, 0.0f, 1.0f));
    const int32_t texDiffTrans = static_cast<int32_t>(sc.textures.size());
    sc.textures.push_back(makeConstTex(4u, 4u, 0.60f, 0.80f, 0.50f, 0.75f));

    GpuMaterial matMedGlass = MakeGlassMaterial(Vec3f(1.0f), Vec3f(0.95f), 1.42f, 0.0f);
    matMedGlass.dielectricPriority = 20u;
    const uint32_t mDielectricMed = sc.AddMaterial(matMedGlass);

    GpuMaterial matMatte = MakeMatteMaterial(Vec3f(0.80f, 0.60f, 0.50f), 0.50f);
    matMatte.albedoTexId = texAlbedo;
    matMatte.roughMetalTexId = texRoughMetal;
    matMatte.normalTexId = texNormal;
    matMatte.bumpTexId = texBump;
    matMatte.normalScale = 0.8f;
    matMatte.emissiveTexId = texEmissive;
    matMatte.flags |= kMatFlagHasExt;
    GpuMaterialExt extMatte{};
    InitDefaultMaterialExt(&extMatte);
    extMatte.emissionColor = Vec3f(2.0f, 1.5f, 0.5f);
    extMatte.emissionScale = 1.5f;
    const uint32_t mMatte = sc.AddMaterial(matMatte, &extMatte);

    GpuMaterial matMirror = MakeMirrorMaterial(Vec3f(0.95f, 0.92f, 0.88f));
    const uint32_t mMirror = sc.AddMaterial(matMirror);

    GpuMaterial matGlassSmooth =
        MakeGlassMaterial(Vec3f(0.98f, 0.98f, 0.98f), Vec3f(0.85f, 0.95f, 0.90f), 1.62f, 0.0f);
    matGlassSmooth.dispersionAbbe = 42.0f;
    matGlassSmooth.iridescence = 0.45f;
    matGlassSmooth.iridescenceIor = 1.35f;
    matGlassSmooth.iridescenceThicknessNm = 380.0f;
    const uint32_t mGlassSmooth = sc.AddMaterial(matGlassSmooth);

    GpuMaterial matGlassRough = MakeGlassMaterial(Vec3f(0.96f, 0.94f, 0.92f),
                                                  Vec3f(0.80f, 0.88f, 0.94f), 1.55f, 0.25f, 0.12f);
    const uint32_t mGlassRough = sc.AddMaterial(matGlassRough);

    GpuMaterial matMetal =
        MakeMetalMaterial(Vec3f(0.28f, 0.42f, 1.15f), Vec3f(3.40f, 2.50f, 1.90f), 0.35f, 0.08f);
    matMetal.flags |= kMatFlagHasExt;
    GpuMaterialExt extMetal{};
    InitDefaultMaterialExt(&extMetal);
    extMetal.anisotropyTexId = texAniso;
    extMetal.anisotropyRotation = 0.50f;
    const uint32_t mMetal = sc.AddMaterial(matMetal, &extMetal);

    GpuMaterial matPlastic =
        MakePlasticMaterial(Vec3f(0.70f, 0.30f, 0.20f), Vec3f(0.90f, 0.90f, 0.90f), 0.18f, 1.50f);
    matPlastic.albedoTexId = texAlbedo;
    matPlastic.iridescence = 0.30f;
    matPlastic.iridescenceIor = 1.32f;
    matPlastic.iridescenceThicknessNm = 310.0f;
    const uint32_t mPlastic = sc.AddMaterial(matPlastic);

    GpuMaterial matSubstrate =
        MakeSubstrateMaterial(Vec3f(0.60f, 0.50f, 0.40f), Vec3f(0.30f, 0.35f, 0.40f), 0.22f, 0.12f);
    const uint32_t mSubstrate = sc.AddMaterial(matSubstrate);

    GpuMaterial matTranslucent =
        MakeTranslucentMaterial(Vec3f(0.60f, 0.80f, 0.40f), Vec3f(0.30f, 0.50f, 0.20f));
    matTranslucent.specular = Vec3f(0.40f, 0.40f, 0.40f);
    matTranslucent.roughness = 0.25f;
    matTranslucent.roughnessV = 0.25f;
    matTranslucent.albedoTexId = texAlbedo;
    const uint32_t mTranslucent = sc.AddMaterial(matTranslucent);

    GpuMaterial matPrinUber =
        MakePrincipledMaterial(Vec3f(0.80f, 0.60f, 0.40f), 0.25f, 0.30f, 1.52f, 0.15f);
    matPrinUber.clearcoat = 0.80f;
    matPrinUber.clearcoatRoughness = 0.12f;
    matPrinUber.sheenColor = Vec3f(0.90f, 0.70f, 0.60f);
    matPrinUber.sheenRoughness = 0.45f;
    matPrinUber.iridescence = 0.35f;
    matPrinUber.iridescenceIor = 1.36f;
    matPrinUber.iridescenceThicknessNm = 410.0f;
    matPrinUber.emissiveTexId = texEmissive;
    matPrinUber.flags |= kMatFlagHasExt;
    GpuMaterialExt extPrinUber{};
    InitDefaultMaterialExt(&extPrinUber);
    extPrinUber.coatColor = Vec3f(0.90f, 0.80f, 1.00f);
    extPrinUber.coatIor = 1.60f;
    extPrinUber.coatDarkening = 0.50f;
    extPrinUber.coatTexId = texCoat;
    extPrinUber.coatRoughTexId = texCoat;
    extPrinUber.sheenColorTexId = texSheenColor;
    extPrinUber.sheenRoughTexId = texSheenRough;
    extPrinUber.transmissionWeight = 0.30f;
    extPrinUber.transmissionTexId = texTrans;
    extPrinUber.diffuseTransmissionWeight = 0.25f;
    extPrinUber.diffuseTransmissionColor = Vec3f(0.80f, 0.90f, 0.70f);
    extPrinUber.diffuseTransmissionTexId = texDiffTrans;
    extPrinUber.diffuseTransmissionColorTexId = texDiffTrans;
    extPrinUber.anisotropyTexId = texAniso;
    extPrinUber.anisotropyRotation = 0.35f;
    extPrinUber.emissionColor = Vec3f(0.50f, 0.25f, 0.10f);
    extPrinUber.emissionScale = 2.0f;
    const uint32_t mPrinUber = sc.AddMaterial(matPrinUber, &extPrinUber);

    GpuMaterial matPrinProc =
        MakePrincipledMaterial(Vec3f(0.50f, 0.50f, 0.50f), 0.10f, 0.40f, 1.50f);
    matPrinProc.flags |= kMatFlagProcedural;
    const uint32_t mPrinProc = sc.AddMaterial(matPrinProc);

    GpuMaterial matInterface = MakeInterfaceMaterial(15u);
    const uint32_t mInterface = sc.AddMaterial(matInterface);

    GpuMaterial matUnlit = MakeMatteMaterial(Vec3f(0.90f, 0.40f, 0.15f));
    matUnlit.flags |= kMatFlagUnlit;
    const uint32_t mUnlit = sc.AddMaterial(matUnlit);

    GpuMaterial matHoldout = MakeMatteMaterial(Vec3f(0.20f, 0.20f, 0.20f));
    matHoldout.flags |= kMatFlagHoldout;
    const uint32_t mHoldout = sc.AddMaterial(matHoldout);

    GpuMaterial matShadowCatcher = MakeMatteMaterial(Vec3f(0.50f, 0.50f, 0.50f));
    matShadowCatcher.flags |= kMatFlagShadowCatcher;
    const uint32_t mShadowCatcher = sc.AddMaterial(matShadowCatcher);

    GpuMaterial matSss = MakeSubsurfaceMaterial(Vec3f(0.85f, 0.55f, 0.45f),
                                                Vec3f(0.04f, 0.02f, 0.015f), 1.38f, 0.35f);
    matSss.roughness = 0.20f;
    matSss.roughnessV = 0.20f;
    matSss.flags |= kMatFlagHasExt;
    GpuMaterialExt extSss{};
    InitDefaultMaterialExt(&extSss);
    extSss.sssMode = 2u;
    extSss.sssScale = 1.50f;
    extSss.sssDwivediWeight = 0.70f;
    const uint32_t mSubsurface = sc.AddMaterial(matSss, &extSss);

    GpuMaterial matHair = MakeHairMaterial(0.40f, 0.60f, 0.05f, 0.10f, 1.55f);
    matHair.flags |= kMatFlagHasExt;
    GpuMaterialExt extHair{};
    InitDefaultMaterialExt(&extHair);
    extHair.hairColorMode = 1u;
    extHair.hairSigmaA = Vec3f(0.35f, 0.65f, 1.15f);
    extHair.hairCuticleAngle = 3.0f;
    extHair.hairMedullaWeight = 0.25f;
    extHair.hairMedullaRadius = 0.40f;
    extHair.hairDualScatter = 0.50f;
    const uint32_t mHair = sc.AddMaterial(matHair, &extHair);

    GpuMaterial matLayeredCollapseAir = MakeLayeredMaterial(mPlastic, 1.0f, 0.05f, 0.0f);
    const uint32_t mLayeredCollapseAir = sc.AddMaterial(matLayeredCollapseAir);

    GpuMaterial matLayeredCollapseMed = MakeLayeredMaterial(mSubstrate, 1.42f, 0.05f, 0.0f);
    const uint32_t mLayeredCollapseMed = sc.AddMaterial(matLayeredCollapseMed);

    GpuMaterial matLayBotRich =
        MakePrincipledMaterial(Vec3f(0.75f, 0.45f, 0.35f), 0.40f, 0.06f, 1.50f);
    matLayBotRich.albedoTexId = texAlbedo;
    matLayBotRich.roughMetalTexId = texRoughMetal;
    matLayBotRich.sheenColor = Vec3f(0.60f, 0.50f, 0.40f);
    matLayBotRich.flags |= kMatFlagHasExt;
    GpuMaterialExt extLayBotRich{};
    InitDefaultMaterialExt(&extLayBotRich);
    extLayBotRich.sheenColorTexId = texSheenColor;
    extLayBotRich.transmissionWeight = 0.20f;
    extLayBotRich.transmissionTexId = texTrans;
    extLayBotRich.coatIor = 1.55f;
    const uint32_t mLayBotRich = sc.AddMaterial(matLayBotRich, &extLayBotRich);

    GpuMaterial matLayeredSpecial =
        MakeLayeredMaterial(mLayBotRich, 1.52f, 0.08f, 0.25f, Vec3f(0.30f, 0.12f, 0.06f));
    matLayeredSpecial.normalTexId = texNormal;
    matLayeredSpecial.roughMetalTexId = texRoughMetal;
    matLayeredSpecial.emissiveTexId = texEmissive;
    matLayeredSpecial.flags |= kMatFlagHasExt | kMatFlagProcedural;
    GpuMaterialExt extLayeredSpecial{};
    InitDefaultMaterialExt(&extLayeredSpecial);
    extLayeredSpecial.emissionColor = Vec3f(1.0f, 1.0f, 1.0f);
    extLayeredSpecial.emissionScale = 1.5f;
    extLayeredSpecial.anisotropyRotation = 0.25f;
    const uint32_t mLayeredSpecial = sc.AddMaterial(matLayeredSpecial, &extLayeredSpecial);

    GpuMaterial matLayeredNoBotExt =
        MakeLayeredMaterial(mSubstrate, 1.48f, 0.12f, 0.15f, Vec3f(0.10f, 0.20f, 0.30f));
    const uint32_t mLayeredNoBotExt = sc.AddMaterial(matLayeredNoBotExt);

    GpuMaterial matMixHop2Std = MakeMixMaterial(Vec3f(0.5f));
    GpuMaterialExt extMixHop2Std{};
    InitDefaultMaterialExt(&extMixHop2Std);
    extMixHop2Std.mixAmount = 1.0f;
    extMixHop2Std.mixAmountTexId = texMixHigh;
    extMixHop2Std.mixMatId0 = mMatte;
    extMixHop2Std.mixMatId1 = mPlastic;
    const uint32_t mMixHop2Std = sc.AddMaterial(matMixHop2Std, &extMixHop2Std);

    GpuMaterial matMixHop1ToStd = MakeMixMaterial(Vec3f(0.5f));
    GpuMaterialExt extMixHop1ToStd{};
    InitDefaultMaterialExt(&extMixHop1ToStd);
    extMixHop1ToStd.mixAmount = 1.0f;
    extMixHop1ToStd.mixAmountTexId = texMixHigh;
    extMixHop1ToStd.mixMatId0 = mHair;
    extMixHop1ToStd.mixMatId1 = mMixHop2Std;
    const uint32_t mMixHop1ToStd = sc.AddMaterial(matMixHop1ToStd, &extMixHop1ToStd);

    GpuMaterial matMixHop2Spec = MakeMixMaterial(Vec3f(0.5f));
    GpuMaterialExt extMixHop2Spec{};
    InitDefaultMaterialExt(&extMixHop2Spec);
    extMixHop2Spec.mixAmount = 1.0f;
    extMixHop2Spec.mixAmountTexId = texMixHigh;
    extMixHop2Spec.mixMatId0 = mSubstrate;
    extMixHop2Spec.mixMatId1 = mHair;
    const uint32_t mMixHop2Spec = sc.AddMaterial(matMixHop2Spec, &extMixHop2Spec);

    GpuMaterial matMixHop1ToSpec = MakeMixMaterial(Vec3f(0.5f));
    GpuMaterialExt extMixHop1ToSpec{};
    InitDefaultMaterialExt(&extMixHop1ToSpec);
    extMixHop1ToSpec.mixAmount = 1.0f;
    extMixHop1ToSpec.mixAmountTexId = texMixHigh;
    extMixHop1ToSpec.mixMatId0 = mMatte;
    extMixHop1ToSpec.mixMatId1 = mMixHop2Spec;
    const uint32_t mMixHop1ToSpec = sc.AddMaterial(matMixHop1ToSpec, &extMixHop1ToSpec);

    auto addConstProcNode = [&](const Vec3f& val) -> int32_t {
        int32_t idx = static_cast<int32_t>(sc.proceduralNodes.size());
        GpuProceduralNode node{};
        node.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        node.colorA = val;
        sc.proceduralNodes.push_back(node);
        return idx;
    };

    const Vec3f kProcPrinAlbedo(0.32f, 0.74f, 0.48f);
    const float kProcPrinRough = 0.24f;
    const float kProcPrinMetal = 0.62f;
    const float kProcPrinCoat = 0.55f;
    const Vec3f kProcPrinEmit(0.90f, 0.45f, 0.20f);
    const Vec3f kProcPrinWorldN = Normalize(Vec3f(0.18f, -0.12f, 0.976f));
    {
        HostProceduralMaterialBinding b{};
        b.matId = mPrinProc;
        b.albedoReplace = true;
        b.normalIsWorldSpace = true;
        b.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] =
            addConstProcNode(kProcPrinAlbedo);
        b.channelNode[static_cast<size_t>(ProceduralChannel::kRoughness)] =
            addConstProcNode(Vec3f(kProcPrinRough));
        b.channelNode[static_cast<size_t>(ProceduralChannel::kMetallic)] =
            addConstProcNode(Vec3f(kProcPrinMetal));
        b.channelNode[static_cast<size_t>(ProceduralChannel::kClearcoat)] =
            addConstProcNode(Vec3f(kProcPrinCoat));
        b.channelNode[static_cast<size_t>(ProceduralChannel::kEmission)] =
            addConstProcNode(kProcPrinEmit);
        b.channelNode[static_cast<size_t>(ProceduralChannel::kNormal)] =
            addConstProcNode(kProcPrinWorldN);
        sc.proceduralBindings.push_back(b);
    }

    const Vec3f kProcLayAlbMul(0.80f, 0.90f, 0.70f);
    const Vec3f kProcLayEmit(0.40f, 0.60f, 0.80f);
    {
        HostProceduralMaterialBinding b{};
        b.matId = mLayeredSpecial;
        b.albedoReplace = false;
        b.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] =
            addConstProcNode(kProcLayAlbMul);
        b.channelNode[static_cast<size_t>(ProceduralChannel::kEmission)] =
            addConstProcNode(kProcLayEmit);
        sc.proceduralBindings.push_back(b);
    }

    AddQuad(sc, Point3f(-1.0f, -1.0f, 0.0f), Point3f(1.0f, -1.0f, 0.0f), Point3f(1.0f, 1.0f, 0.0f),
            Point3f(-1.0f, 1.0f, 0.0f), mMatte);

    SceneResource sceneRes;
    sceneRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
    TEST_ASSERT(sceneRes.TextureCount() == static_cast<uint32_t>(sc.textures.size()),
                "SceneResource failed to upload all Wave A.2 test textures");
    TEST_ASSERT(sceneRes.HasProceduralShaders(),
                "SceneResource failed to compile procedural graphs");

    const DeviceSceneView sceneView = sceneRes.View();
    const uint32_t kDepth = 1u;
    const uint32_t kSampleIdx = 3u;
    const uint32_t kActiveWidth = 64u;
    const uint32_t kSamplerCfg = 0u;

    auto findMixPixel = [&](uint32_t startPix, float w0, float w1, bool wantPick0,
                            bool wantPick1) -> uint32_t {
        uint32_t basePair = 4u + kDepth * 8u;
        for (uint32_t pix = startPix; pix < startPix + 4096u; ++pix) {
            uint32_t seed = HashCombine(pix, kDepth * 0x85EBCA6Bu + 0xC2B2AE35u);
            uint32_t sk = ComputeSampleKey(pix, kActiveWidth, kSampleIdx, kSamplerCfg);
            float u0 = SampleQmc1D(sk, basePair * 2u + 10u, seed, kSamplerCfg);
            float u1 = SampleQmc1D(sk, basePair * 2u + 11u, seed, kSamplerCfg);
            if (((u0 < w0) == wantPick0) && ((u1 < w1) == wantPick1)) {
                return pix;
            }
        }
        return startPix;
    };

    struct alignas(16) SyntheticHit {
        GpuRayDiff rayDiff{};
        MediumStack medStack{};
        uint32_t pix = 0u;
        uint32_t matId = 0u;
        uint32_t matFlags = 0u;
        float errDist = 1e-4f;
        Point3f p{0.1f, -0.2f, 0.3f};
        float coneWidth = 0.015f;
        Vec3f wo = Normalize(Vec3f(0.18f, 0.24f, 0.954f));
        float coneSpread = 0.004f;
        Normal3f ng{0.0f, 0.0f, 1.0f};
        float rayTime = 0.25f;
        Normal3f ns{0.0f, 0.0f, 1.0f};
        float heroLambda = 540.0f;
        Vec3f dpdu{1.0f, 0.0f, 0.0f};
        float betaW = 0.55f;
        Vec3f beta{0.8f, 0.7f, 0.6f};
        uint32_t vcolPacked = 0xFFFFFFFFu;
        Vec2f uv{0.375f, 0.375f};
        uint32_t rayDepthState = PackRayDepthState(1u, 0u, 0u, 0xFFu);
        uint32_t objectId = 1u;
        uint32_t pathState = 0u;
        uint32_t pad0 = 0u;
        uint32_t pad1 = 0u;
        uint32_t pad2 = 0u;
    };

    auto makeHit = [&](uint32_t pix, uint32_t matId, uint32_t extraFlags = 0u) -> SyntheticHit {
        SyntheticHit h{};
        h.pix = pix;
        h.matId = matId;
        h.matFlags = extraFlags;
        h.p = Point3f(0.1f * static_cast<float>(pix % 17u), -0.05f * static_cast<float>(pix % 11u),
                      0.2f + 0.01f * static_cast<float>(pix % 7u));
        h.errDist = 1e-4f * static_cast<float>(1u + (pix % 5u));
        h.wo = Normalize(Vec3f(0.18f, 0.24f, 0.954f));
        h.ng = Normal3f(0.0f, 0.0f, 1.0f);
        h.ns = Normal3f(0.0f, 0.0f, 1.0f);
        h.dpdu = Vec3f(1.0f, 0.0f, 0.0f);
        h.beta = Vec3f(0.5f + 0.02f * static_cast<float>(pix % 13u), 0.7f, 0.9f);
        h.uv = Vec2f(0.375f, 0.375f);
        h.rayDepthState = PackRayDepthState(kDepth, pix % 3u, pix % 2u, 0x7Fu);
        h.coneWidth = 0.01f * static_cast<float>(1u + (pix % 4u));
        h.coneSpread = 0.002f * static_cast<float>(1u + (pix % 3u));
        h.rayTime = 0.1f * static_cast<float>(pix % 9u);
        h.heroLambda = 440.0f + 15.0f * static_cast<float>(pix % 12u);
        h.betaW = 0.4f + 0.03f * static_cast<float>(pix % 9u);
        h.objectId = 1000u + pix;
        h.rayDiff = MakeRayDiff(Point3f(h.p.x + 0.003f, h.p.y, h.p.z), h.wo,
                                Point3f(h.p.x, h.p.y + 0.003f, h.p.z), h.wo);
        h.pathState = IncrementDiffuseBounces(0u);
        return h;
    };

    const MediumStack kMedStackInGlass = PushMediumEntry(MakeEmptyMediumStack(), mDielectricMed,
                                                         false, sc.materials.data(), nullptr);

    auto uploadMaterialHits = [&](const std::vector<SyntheticHit>& hits, MaterialEvalQueue& mq) {
        const uint32_t n = static_cast<uint32_t>(hits.size());
        const uint32_t cap = std::max(n, 64u);
        mq.Resize(cap);
        mq.mediumStack.Allocate(cap);
        mq.spectral.Allocate(cap);
        mq.objectId.Allocate(cap);
        mq.rayDiff.Allocate(cap);
        mq.procResolved.Allocate(cap);
        mq.pathState.Allocate(cap);

        std::vector<float> px(cap, 0.0f), py(cap, 0.0f), pz(cap, 0.0f), errDist(cap, 0.0f);
        std::vector<uint32_t> woOct(cap, 0u), ngOct(cap, 0u), nsOct(cap, 0u), dpduOct(cap, 0u);
        std::vector<uint32_t> vcol(cap, 0xFFFFFFFFu), matIdFlags(cap, 0u), pix(cap, 0u);
        std::vector<float> bR(cap, 0.0f), bG(cap, 0.0f), bB(cap, 0.0f), uvX(cap, 0.0f),
            uvY(cap, 0.0f);
        std::vector<uint32_t> depthSt(cap, 0u), objId(cap, 0u), pathSt(cap, 0u);
        std::vector<float> coneW(cap, 0.0f), coneS(cap, 0.0f), coneFp(cap, 0.0f), rTime(cap, 0.0f);
        std::vector<float> hLam(cap, 0.0f), bW(cap, 0.0f);
        std::vector<uint32_t> medIds(static_cast<size_t>(cap) * kMaxMediumStackDepth, 0u);
        std::vector<uint64_t> medMeta(cap, 0ull);
        std::vector<GpuRayDiff> rDiff(cap, GpuRayDiff::Invalid());
        std::vector<float4> uvGrad(cap, make_float4(0.0f, 0.0f, 0.0f, 0.0f));

        for (uint32_t i = 0u; i < n; ++i) {
            const SyntheticHit& h = hits[i];
            px[i] = h.p.x;
            py[i] = h.p.y;
            pz[i] = h.p.z;
            errDist[i] = h.errDist;
            woOct[i] = EncodeOctUnit(h.wo);
            ngOct[i] = EncodeOctUnit(h.ng);
            nsOct[i] = EncodeOctUnit(h.ns);
            dpduOct[i] = EncodeOctUnit(h.dpdu);
            vcol[i] = h.vcolPacked;
            bR[i] = h.beta.x;
            bG[i] = h.beta.y;
            bB[i] = h.beta.z;
            uvX[i] = h.uv.x;
            uvY[i] = h.uv.y;
            matIdFlags[i] = (h.matId & kMatIdMask) | (h.matFlags & ~kMatIdMask);
            pix[i] = h.pix;
            depthSt[i] = h.rayDepthState;
            coneW[i] = h.coneWidth;
            coneS[i] = h.coneSpread;
            coneFp[i] = 0.0f;
            rTime[i] = h.rayTime;
            hLam[i] = h.heroLambda;
            bW[i] = h.betaW;
            objId[i] = h.objectId;
            rDiff[i] = h.rayDiff;
            pathSt[i] = h.pathState;
            StoreMediumStack(medIds.data(), medMeta.data(), cap, i, h.medStack);
        }

        mq.px.Upload(px);
        mq.py.Upload(py);
        mq.pz.Upload(pz);
        mq.errDist.Upload(errDist);
        mq.woOct.Upload(woOct);
        mq.ngOct.Upload(ngOct);
        mq.nsOct.Upload(nsOct);
        mq.dpduOct.Upload(dpduOct);
        mq.vcolPacked.Upload(vcol);
        mq.betaR.Upload(bR);
        mq.betaG.Upload(bG);
        mq.betaB.Upload(bB);
        mq.uvX.Upload(uvX);
        mq.uvY.Upload(uvY);
        mq.matIdFlags.Upload(matIdFlags);
        mq.pixelIdx.Upload(pix);
        mq.rayDepthState.Upload(depthSt);
        mq.coneWidth.Upload(coneW);
        mq.coneSpread.Upload(coneS);
        mq.coneFootprint.Upload(coneFp);
        mq.rayTime.Upload(rTime);
        mq.mediumStack.ids.Upload(medIds);
        mq.mediumStack.meta.Upload(medMeta);
        mq.spectral.heroLambda.Upload(hLam);
        mq.spectral.weightW.Upload(bW);
        mq.objectId.data.Upload(objId);
        mq.rayDiff.diff.data.Upload(rDiff);
        mq.rayDiff.uvGrad.data.Upload(uvGrad);
        mq.pathState.data.Upload(pathSt);
        mq.procResolved.Reset(nullptr);
        mq.count.Upload(&n, 1u);
    };

    struct alignas(16) ExpectedStage1 {
        SurfaceClosure closure{};
        GpuMaterial botMat{};
        GpuMaterialExt botExt{};
        Normal3f ns{};
        uint32_t dpduOct = 0u;
        uint32_t hitFlags = 0u;
        ClosureTier expectedTier = ClosureTier::kStandard;
        bool hasBotMat = false;
        bool hasBotExt = false;
        uint8_t pad0 = 0u;
        uint32_t pad1 = 0u;
        uint32_t pad2 = 0u;
    };

    auto evalHostNormalAndBump = [&](const GpuMaterial& mat, uint32_t matFlags, const Normal3f& ng,
                                     Normal3f ns, uint32_t dpduOct) -> Normal3f {
        Vec3f dpdu = ((matFlags & kMatFlagHasTangent) != 0u) ? DecodeOctUnit(dpduOct) : Vec3f(0.0f);
        float bitanSign = ((matFlags & kMatFlagBitangentSignNeg) != 0u) ? -1.0f : 1.0f;
        if (mat.normalTexId == texNormal) {
            Frame nf = Frame::FromZAndTangent(ns, dpdu);
            Vec3f nTS = DecodeTangentNormalTexel(make_float4(0.65f, 0.35f, 0.90f, 1.0f), false,
                                                 false, mat.normalScale);
            Normal3f nsMap =
                Normal3f(Normalize(nf.x * nTS.x + (nf.y * bitanSign) * nTS.y + nf.z * nTS.z));
            if (Dot(nsMap, ng) * Dot(ns, ng) > 0.0f) ns = nsMap;
        }
        if (mat.bumpTexId == texBump) {
            Frame bf = Frame::FromZAndTangent(ns, dpdu);
            float scale = (mat.normalScale > 0.0f) ? mat.normalScale : 1.0f;
            float dHdU = Clamp(0.32f * scale, -8.0f, 8.0f);
            float dHdV = Clamp(0.24f * scale, -8.0f, 8.0f);
            Normal3f nsB = Normalize(ns - Normal3f(dHdU * bf.x + (dHdV * bitanSign) * bf.y));
            if (Dot(nsB, ng) * Dot(ns, ng) > 0.0f) ns = nsB;
        }
        return ns;
    };

    auto evalHostAniso = [&](const GpuMaterialExt* ext, const Normal3f& ns, GpuMaterial* mat,
                             uint32_t* dpduOctOut) {
        if (ext == nullptr) return;
        bool hasAnisoTex = (ext->anisotropyTexId == texAniso);
        if (!hasAnisoTex && (ext->anisotropyRotation == 0.0f || dpduOctOut == nullptr)) return;
        Vec2f dir(1.0f, 0.0f);
        bool hasDir = (ext->anisotropyRotation != 0.0f);
        if (hasAnisoTex) {
            Vec2f tDir(0.85f * 2.0f - 1.0f, 0.75f * 2.0f - 1.0f);
            float len = std::sqrt(tDir.x * tDir.x + tDir.y * tDir.y);
            if (len > 1e-5f) {
                dir = Vec2f(tDir.x / len, tDir.y / len);
                hasDir = true;
            }
            float b = 0.60f;
            float rU2 = mat->roughness * mat->roughness;
            float rV2 = mat->roughnessV * mat->roughnessV;
            mat->roughness = Clamp(std::sqrt(std::max(0.0f, Lerp(b * b, rV2, rU2))), 0.02f, 1.0f);
        }
        if (hasDir && dpduOctOut != nullptr) {
            if (ext->anisotropyRotation != 0.0f) {
                float cs = std::cos(ext->anisotropyRotation);
                float sn = std::sin(ext->anisotropyRotation);
                dir = Vec2f(dir.x * cs - dir.y * sn, dir.x * sn + dir.y * cs);
            }
            Frame tf = Frame::FromZAndTangent(ns, DecodeOctUnit(*dpduOctOut));
            *dpduOctOut = EncodeOctUnit(Normalize(dir.x * tf.x + dir.y * tf.y));
        }
    };

    auto evalHostStage1 = [&](const SyntheticHit& h, bool allowSpecial,
                              uint32_t bounceCtrl) -> ExpectedStage1 {
        ExpectedStage1 exp{};
        uint32_t matId = h.matId;
        if (allowSpecial) {
            uint32_t basePair = 4u + kDepth * 8u;
            uint32_t seed = HashCombine(h.pix, kDepth * 0x85EBCA6Bu + 0xC2B2AE35u);
            uint32_t sk = ComputeSampleKey(h.pix, kActiveWidth, kSampleIdx, kSamplerCfg);
            for (int d = 0;
                 d < 4 && static_cast<MaterialType>(sc.materials[matId].type) == MaterialType::kMix;
                 ++d) {
                const GpuMaterialExt& me = sc.materialExt[matId];
                float w = me.mixAmount;
                if (me.mixAmountTexId == texMixHigh) w = Clamp(w * 0.96f, 0.0f, 1.0f);
                float u = SampleQmc1D(sk, basePair * 2u + 10u + static_cast<uint32_t>(d), seed,
                                      kSamplerCfg);
                matId = (u < w) ? me.mixMatId1 : me.mixMatId0;
            }
        }

        uint32_t topMed = ResolveTopDielectricMatId(h.medStack, sc.materials.data());
        float medEta1 = ResolveIncidentEtaFromTopMatId(topMed, sc.materials.data());
        Normal3f ng = DecodeOctNormal(EncodeOctUnit(h.ng));
        Normal3f ns = DecodeOctNormal(EncodeOctUnit(h.ns));
        bool hasTan = (h.matFlags & kMatFlagHasTangent) != 0u;
        uint32_t dpduOct = hasTan ? EncodeOctUnit(h.dpdu) : 0u;
        bool regularize =
            IsPathRegularizationEnabled(bounceCtrl) && PathHasNonSpecular(h.pathState);

        auto mType = static_cast<MaterialType>(sc.materials[matId].type);
        if (allowSpecial && mType == MaterialType::kLayered) {
            GpuMaterial topMat = sc.materials[matId];
            const GpuMaterialExt* topExt =
                (topMat.flags & kMatFlagHasExt) != 0u ? &sc.materialExt[matId] : nullptr;
            ns = evalHostNormalAndBump(topMat, h.matFlags, ng, ns, dpduOct);
            if (topMat.roughMetalTexId == texRoughMetal) {
                topMat.roughness = std::max(0.02f, topMat.roughness * 0.50f);
                topMat.roughnessV = std::max(0.02f, topMat.roughnessV * 0.50f);
            }
            evalHostAniso(topExt, ns, &topMat, hasTan ? &dpduOct : nullptr);

            Vec3f procEmit(-1.0f, -1.0f, -1.0f);
            if (matId == mLayeredSpecial) {
                topMat.albedo *= kProcLayAlbMul;
                procEmit = kProcLayEmit;
            }

            uint32_t botId = topMat.layerBottomMatId;
            GpuMaterial botMat = sc.materials[botId];
            GpuMaterialExt botExt{};
            bool botHasExt = (botMat.flags & kMatFlagHasExt) != 0u;
            if (botHasExt) botExt = sc.materialExt[botId];
            if (botMat.albedoTexId == texAlbedo) {
                botMat.albedo *= Vec3f(0.50f, 0.80f, 0.40f);
            }
            if (botMat.roughMetalTexId == texRoughMetal) {
                botMat.roughness = std::max(0.02f, botMat.roughness * 0.50f);
                botMat.roughnessV = std::max(0.02f, botMat.roughnessV * 0.50f);
                botMat.metallic = Clamp(botMat.metallic * 0.75f, 0.0f, 1.0f);
            }
            if (botHasExt) {
                if (botExt.sheenColorTexId == texSheenColor) {
                    botMat.sheenColor *= Vec3f(0.70f, 0.50f, 0.90f);
                }
                if (botExt.transmissionTexId == texTrans) {
                    botExt.transmissionWeight =
                        Clamp(botExt.transmissionWeight * 0.70f, 0.0f, 1.0f);
                }
            }
            if (matId == mLayeredSpecial) {
                botMat.albedo *= kProcLayAlbMul;
            }
            botMat.albedo *= unpackVcol(h.vcolPacked);
            if (regularize) {
                ApplyPathRegularizationRoughness(&botMat.roughness, &botMat.roughnessV,
                                                 &botMat.clearcoatRoughness, botMat.clearcoat,
                                                 bounceCtrl, h.pathState);
            }

            ClosureBuildParams bp{};
            bp.mediumEta1 = medEta1;
            bp.hairH = Clamp(2.0f * h.uv.y - 1.0f, -1.0f, 1.0f);
            bp.matId = matId;
            bp.materials = sc.materials.data();
            bp.materialExt = sc.materialExt.data();
            bp.materialCount = static_cast<uint32_t>(sc.materials.size());
            bp.layeredBotMat = &botMat;
            bp.layeredBotExt = botHasExt ? &botExt : nullptr;

            SurfaceClosure c = BuildClosureFromMaterial(topMat, topExt, bp);
            if (regularize) ApplyClosureRegularization(&c, kPathRegularizeMinRoughness);

            bool isLay = ClosureHasFlag(c, kClosureFlagLayered);
            if (isLay) {
                c.aovAlbedo = ClampVec(botMat.albedo, 0.0f, 1.0f);
                c.aovMetallic = Clamp(botMat.metallic, 0.0f, 1.0f);
                Vec3f em =
                    (procEmit.x >= 0.0f && topExt != nullptr)
                        ? (topExt->emissionColor * procEmit * topExt->emissionScale)
                        : ((topExt != nullptr) ? (topExt->emissionColor * topExt->emissionScale)
                                               : Vec3f(0.0f));
                if (topMat.emissiveTexId == texEmissive) em *= Vec3f(0.80f, 0.40f, 0.20f);
                c.emission = em;
            } else {
                c.emission = ((botMat.flags & kMatFlagUnlit) != 0u) ? botMat.albedo : Vec3f(0.0f);
            }

            exp.expectedTier = c.tier;
            exp.closure = c;
            exp.ns = ns;
            exp.dpduOct = dpduOct;
            exp.hasBotMat = isLay;
            exp.botMat = botMat;
            exp.hasBotExt = isLay && botHasExt;
            exp.botExt = botExt;
            uint32_t hf = 0u;
            if ((h.matFlags & kMatFlagPrimaryAov) != 0u) hf |= kClosureHitFlagPrimaryAov;
            if ((h.matFlags & kMatFlagFromAreaLight) != 0u) hf |= kClosureHitFlagFromAreaLight;
            if ((h.matFlags & kMatFlagFromNonSms) != 0u) hf |= kClosureHitFlagFromNonSms;
            if (hasTan) hf |= kClosureHitFlagHasTangent;
            if ((h.matFlags & kMatFlagDeferredAlpha) != 0u) hf |= kClosureHitFlagDeferredAlpha;
            if (exp.hasBotExt) hf |= kClosureHitFlagHasLayeredBotExt;
            exp.hitFlags = hf;
            return exp;
        }

        GpuMaterial mat = sc.materials[matId];
        GpuMaterialExt extLoc{};
        GpuMaterialExt* extPtr = nullptr;
        if ((mat.flags & kMatFlagHasExt) != 0u) {
            extLoc = sc.materialExt[matId];
            extPtr = &extLoc;
        }
        if (matId == mPrinProc) {
            ns = Normal3f(kProcPrinWorldN);
        }
        ns = evalHostNormalAndBump(mat, h.matFlags, ng, ns, dpduOct);
        if (mat.albedoTexId == texAlbedo) {
            mat.albedo *= Vec3f(0.50f, 0.80f, 0.40f);
            if (mType == MaterialType::kTranslucent) mat.k *= Vec3f(0.50f, 0.80f, 0.40f);
        }
        if (mat.roughMetalTexId == texRoughMetal) {
            bool isMatteCat =
                (static_cast<MaterialCategory>(mat.category) == MaterialCategory::kMatte);
            if (isMatteCat) {
                mat.roughness = Clamp(mat.roughness * 0.50f, 0.0f, 1.0f);
                mat.roughnessV = mat.roughness;
            } else {
                mat.roughness = std::max(0.02f, mat.roughness * 0.50f);
                mat.roughnessV = std::max(0.02f, mat.roughnessV * 0.50f);
                mat.metallic = Clamp(mat.metallic * 0.75f, 0.0f, 1.0f);
            }
        }
        if (extPtr != nullptr) {
            if (extPtr->coatTexId == texCoat)
                mat.clearcoat = Clamp(mat.clearcoat * 0.80f, 0.0f, 1.0f);
            if (extPtr->sheenColorTexId == texSheenColor) {
                mat.sheenColor *= Vec3f(0.70f, 0.50f, 0.90f);
            }
            if (extPtr->transmissionTexId == texTrans && mType == MaterialType::kPrincipled) {
                extPtr->transmissionWeight = Clamp(extPtr->transmissionWeight * 0.70f, 0.0f, 1.0f);
            }
            if (extPtr->coatRoughTexId == texCoat) {
                mat.clearcoatRoughness = Clamp(mat.clearcoatRoughness * 0.60f, 0.01f, 1.0f);
            }
            if (extPtr->sheenRoughTexId == texSheenRough) {
                mat.sheenRoughness = Clamp(mat.sheenRoughness * 0.65f, 0.01f, 1.0f);
            }
            evalHostAniso(extPtr, ns, &mat, hasTan ? &dpduOct : nullptr);
            if (extPtr->diffuseTransmissionTexId == texDiffTrans) {
                extPtr->diffuseTransmissionWeight =
                    Clamp(extPtr->diffuseTransmissionWeight * 0.75f, 0.0f, 1.0f);
            }
            if (extPtr->diffuseTransmissionColorTexId == texDiffTrans) {
                extPtr->diffuseTransmissionColor *= Vec3f(0.60f, 0.80f, 0.50f);
            }
        }

        Vec3f procEmit(-1.0f, -1.0f, -1.0f);
        if (matId == mPrinProc) {
            mat.albedo = kProcPrinAlbedo;
            mat.roughness = kProcPrinRough;
            mat.roughnessV = kProcPrinRough;
            mat.metallic = kProcPrinMetal;
            mat.clearcoat = kProcPrinCoat;
            procEmit = kProcPrinEmit;
        }
        Vec3f vc = unpackVcol(h.vcolPacked);
        mat.albedo *= vc;
        if (mType == MaterialType::kTranslucent) mat.k *= vc;

        ClosureBuildParams bp{};
        bp.mediumEta1 = medEta1;
        bp.hairH = (allowSpecial && mType == MaterialType::kHair)
                       ? Clamp(2.0f * h.uv.y - 1.0f, -1.0f, 1.0f)
                       : 0.0f;
        bp.matId = matId;
        bp.materials = sc.materials.data();
        bp.materialExt = sc.materialExt.data();
        bp.materialCount = static_cast<uint32_t>(sc.materials.size());
        SurfaceClosure c = BuildClosureFromMaterial(mat, extPtr, bp);

        if ((mat.flags & kMatFlagUnlit) != 0u) {
            c.emission = mat.albedo;
        } else {
            Vec3f em(0.0f);
            if (procEmit.x >= 0.0f) {
                if (extPtr != nullptr) {
                    em = (Luminance(extPtr->emissionColor) > 0.0f)
                             ? (extPtr->emissionColor * procEmit * extPtr->emissionScale)
                             : (procEmit * extPtr->emissionScale);
                } else {
                    em = procEmit;
                }
            } else if (extPtr != nullptr) {
                em = extPtr->emissionColor * extPtr->emissionScale;
            }
            if (mat.emissiveTexId == texEmissive) em *= Vec3f(0.80f, 0.40f, 0.20f);
            c.emission = em;
        }

        if (regularize) ApplyClosureRegularization(&c, kPathRegularizeMinRoughness);

        exp.expectedTier = c.tier;
        exp.closure = c;
        exp.ns = ns;
        exp.dpduOct = dpduOct;
        uint32_t hf = 0u;
        if ((h.matFlags & kMatFlagPrimaryAov) != 0u) hf |= kClosureHitFlagPrimaryAov;
        if ((h.matFlags & kMatFlagFromAreaLight) != 0u) hf |= kClosureHitFlagFromAreaLight;
        if ((h.matFlags & kMatFlagFromNonSms) != 0u) hf |= kClosureHitFlagFromNonSms;
        if (hasTan) hf |= kClosureHitFlagHasTangent;
        if ((h.matFlags & kMatFlagDeferredAlpha) != 0u) hf |= kClosureHitFlagDeferredAlpha;
        exp.hitFlags = hf;
        return exp;
    };

    auto nearTol = [](float a, float b, float absTol = 1e-3f, float relTol = 2e-3f) -> bool {
        if (!std::isfinite(a) || !std::isfinite(b)) return false;
        float diff = std::fabs(a - b);
        return diff <= absTol + relTol * std::max(std::fabs(a), std::fabs(b));
    };

    auto nearVecTol = [&](const Vec3f& a, const Vec3f& b, float absTol = 1e-3f,
                          float relTol = 2e-3f) -> bool {
        return nearTol(a.x, b.x, absTol, relTol) && nearTol(a.y, b.y, absTol, relTol) &&
               nearTol(a.z, b.z, absTol, relTol);
    };

    auto nearF4Tol = [&](float4 a, float4 b, float absTol = 1e-3f, float relTol = 2e-3f) -> bool {
        return nearTol(a.x, b.x, absTol, relTol) && nearTol(a.y, b.y, absTol, relTol) &&
               nearTol(a.z, b.z, absTol, relTol) && nearTol(a.w, b.w, absTol, relTol);
    };

    auto verifyTierQueue =
        [&](ClosureQueue& q, bool isSpecialTier, const LayeredBottomSidecar* layBot,
            const std::vector<SyntheticHit>& allHits, const std::vector<ExpectedStage1>& allExp,
            const ClosureStage2Params& s2Params, const std::vector<ClosureStage2Result>& gpuS2,
            uint32_t* outMatchedCount) -> bool {
        uint32_t count = 0u;
        q.count.Download(&count, 1u);
        uint32_t expectedCount = 0u;
        for (const ExpectedStage1& e : allExp) {
            if ((e.expectedTier == ClosureTier::kSpecial) == isSpecialTier) ++expectedCount;
        }
        TEST_ASSERT(count == expectedCount, "ClosureQueue count mismatch vs expected tier count");
        if (count == 0u) {
            *outMatchedCount = 0u;
            return true;
        }

        auto downloadCount = [count](const auto& buf) {
            using ElemT = std::remove_const_t<std::remove_pointer_t<decltype(buf.Data())>>;
            std::vector<ElemT> out(count);
            buf.Download(out.data(), count);
            return out;
        };
        const auto dPx = downloadCount(q.px);
        const auto dPy = downloadCount(q.py);
        const auto dPz = downloadCount(q.pz);
        const auto dErr = downloadCount(q.errDist);
        const auto dWoOct = downloadCount(q.woOct);
        const auto dNgOct = downloadCount(q.ngOct);
        const auto dNsOct = downloadCount(q.nsOct);
        const auto dDpduOct = downloadCount(q.dpduOct);
        const auto dBetaR = downloadCount(q.betaR);
        const auto dBetaG = downloadCount(q.betaG);
        const auto dBetaB = downloadCount(q.betaB);
        const auto dPix = downloadCount(q.pixelIdx);
        const auto dHitFlags = downloadCount(q.hitFlags);
        const auto dDepthSt = downloadCount(q.rayDepthState);
        const auto dConeW = downloadCount(q.coneWidth);
        const auto dConeS = downloadCount(q.coneSpread);
        const auto dRayTime = downloadCount(q.rayTime);
        std::vector<SurfaceClosure> dClosures;
        q.DownloadClosures(&dClosures, count);
        const auto dMedIds = q.mediumStack.ids.DownloadVector();
        const auto dMedMeta = downloadCount(q.mediumStack.meta);
        const auto dHeroLam = downloadCount(q.spectral.heroLambda);
        const auto dBetaW = downloadCount(q.spectral.weightW);
        const auto dObjId = downloadCount(q.objectId.data);
        const auto dRayDiff = downloadCount(q.rayDiff.data);
        const auto dPathSt = downloadCount(q.pathState.data);

        std::vector<GpuMaterial> dBotMat;
        std::vector<GpuMaterialExt> dBotExt;
        if (isSpecialTier && layBot != nullptr && layBot->IsAllocated()) {
            dBotMat = downloadCount(layBot->botMat);
            dBotExt = downloadCount(layBot->botExt);
        }

        std::vector<bool> seen(allHits.size(), false);
        uint32_t matched = 0u;
        for (uint32_t slot = 0u; slot < count; ++slot) {
            uint32_t pix = dPix[slot];
            size_t hi = allHits.size();
            for (size_t k = 0u; k < allHits.size(); ++k) {
                if (allHits[k].pix == pix) {
                    hi = k;
                    break;
                }
            }
            TEST_ASSERT(hi < allHits.size(), "ClosureQueue emitted unknown pixelIdx");
            TEST_ASSERT(!seen[hi], "ClosureQueue emitted duplicate pixelIdx");
            seen[hi] = true;
            ++matched;

            const SyntheticHit& h = allHits[hi];
            const ExpectedStage1& e = allExp[hi];
            TEST_ASSERT((e.expectedTier == ClosureTier::kSpecial) == isSpecialTier,
                        "Closure routed to wrong tier");

            TEST_ASSERT(Near(dPx[slot], h.p.x, 1e-6f) && Near(dPy[slot], h.p.y, 1e-6f) &&
                            Near(dPz[slot], h.p.z, 1e-6f) && Near(dErr[slot], h.errDist, 1e-7f),
                        "ClosureQueue position/errDist passthrough mismatch");
            TEST_ASSERT(dWoOct[slot] == EncodeOctUnit(h.wo) && dNgOct[slot] == EncodeOctUnit(h.ng),
                        "ClosureQueue woOct or unflipped ngOct passthrough mismatch");
            TEST_ASSERT(Near(dBetaR[slot], h.beta.x, 1e-6f) &&
                            Near(dBetaG[slot], h.beta.y, 1e-6f) &&
                            Near(dBetaB[slot], h.beta.z, 1e-6f),
                        "ClosureQueue beta passthrough mismatch");
            TEST_ASSERT(dDepthSt[slot] == h.rayDepthState &&
                            Near(dConeW[slot], h.coneWidth, 1e-6f) &&
                            Near(dConeS[slot], h.coneSpread, 1e-6f) &&
                            Near(dRayTime[slot], h.rayTime, 1e-6f),
                        "ClosureQueue depth/cone/time passthrough mismatch");
            TEST_ASSERT(dHitFlags[slot] == e.hitFlags, "ClosureQueue hitFlags mismatch");

            Normal3f gpuNs = DecodeOctNormal(dNsOct[slot]);
            TEST_ASSERT(Length(Vec3f(gpuNs) - Vec3f(e.ns)) < 2e-3f,
                        "ClosureQueue post-normal/bump nsOct mismatch");
            if ((e.hitFlags & kClosureHitFlagHasTangent) != 0u) {
                Vec3f gpuTan = DecodeOctUnit(dDpduOct[slot]);
                Vec3f expTan = DecodeOctUnit(e.dpduOct);
                TEST_ASSERT(Length(gpuTan - expTan) < 2e-3f,
                            "ClosureQueue post-aniso dpduOct mismatch");
            } else {
                TEST_ASSERT(dDpduOct[slot] == 0u,
                            "ClosureQueue dpduOct must be 0 when kClosureHitFlagHasTangent unset");
            }

            MediumStack gpuMed = LoadMediumStack(dMedIds.data(), dMedMeta.data(), q.capacity, slot);
            TEST_ASSERT(gpuMed.meta == h.medStack.meta, "ClosureQueue mediumStack meta mismatch");
            for (int k = 0; k < kMaxMediumStackDepth; ++k) {
                if (MediumStackSlotRefCount(h.medStack, k) > 0u) {
                    TEST_ASSERT(gpuMed.ids[k] == h.medStack.ids[k],
                                "ClosureQueue mediumStack slot id mismatch");
                }
            }
            TEST_ASSERT(Near(dHeroLam[slot], h.heroLambda, 1e-5f) &&
                            Near(dBetaW[slot], h.betaW, 1e-6f),
                        "ClosureQueue spectral sidecar mismatch");
            TEST_ASSERT(dObjId[slot] == h.objectId, "ClosureQueue objectId sidecar mismatch");
            TEST_ASSERT(dRayDiff[slot].IsValid() == h.rayDiff.IsValid() &&
                            Near(dRayDiff[slot].rxO.x, h.rayDiff.rxO.x, 1e-6f) &&
                            Near(dRayDiff[slot].ryO.y, h.rayDiff.ryO.y, 1e-6f),
                        "ClosureQueue rayDiff sidecar mismatch");
            TEST_ASSERT(dPathSt[slot] == h.pathState, "ClosureQueue pathState sidecar mismatch");

            const SurfaceClosure& gc = dClosures[slot];
            const SurfaceClosure& ec = e.closure;
            TEST_ASSERT(gc.tier == ec.tier && gc.flags == ec.flags &&
                            gc.sourceMatId == ec.sourceMatId &&
                            gc.dielectricPriority == ec.dielectricPriority &&
                            gc.specialSubMatId == ec.specialSubMatId &&
                            gc.lobeCount == ec.lobeCount && gc.sssMode == ec.sssMode,
                        "SurfaceClosure discrete header field mismatch");
            TEST_ASSERT(nearTol(gc.mediumEta1, ec.mediumEta1, 1e-4f) &&
                            nearTol(gc.dispersionAbbe, ec.dispersionAbbe, 1e-4f) &&
                            nearTol(gc.iridescence, ec.iridescence, 1e-4f) &&
                            nearTol(gc.iridescenceIor, ec.iridescenceIor, 1e-4f) &&
                            nearTol(gc.iridescenceThicknessNm, ec.iridescenceThicknessNm, 1e-3f) &&
                            nearTol(gc.opaqueScale, ec.opaqueScale, 1e-4f) &&
                            nearTol(gc.coatWeight, ec.coatWeight, 1e-4f) &&
                            nearVecTol(gc.coatColor, ec.coatColor, 1e-4f) &&
                            nearVecTol(gc.sheenColor, ec.sheenColor, 1e-4f) &&
                            nearTol(gc.sheenRoughness, ec.sheenRoughness, 1e-4f) &&
                            nearTol(gc.hairH, ec.hairH, 1e-4f) &&
                            nearTol(gc.hairDualScatter, ec.hairDualScatter, 1e-4f) &&
                            nearVecTol(gc.aovAlbedo, ec.aovAlbedo, 2e-3f) &&
                            nearTol(gc.aovRoughness, ec.aovRoughness, 2e-3f) &&
                            nearTol(gc.aovMetallic, ec.aovMetallic, 2e-3f) &&
                            nearVecTol(gc.emission, ec.emission, 2e-3f),
                        "SurfaceClosure scalar/color header field mismatch");

            for (uint8_t li = 0u; li < ec.lobeCount; ++li) {
                const ClosureLobe& gl = gc.lobes[li];
                const ClosureLobe& el = ec.lobes[li];
                TEST_ASSERT(gl.kind == el.kind && gl.fresnelKind == el.fresnelKind &&
                                gl.attenKind == el.attenKind && gl.spdSlot == el.spdSlot &&
                                gl.flags == el.flags,
                            "ClosureLobe metadata mismatch");
                TEST_ASSERT(nearVecTol(gl.colorA, el.colorA, 2e-3f) &&
                                nearVecTol(gl.colorB, el.colorB, 2e-3f) &&
                                nearTol(gl.weight, el.weight, 1e-3f) &&
                                nearTol(gl.sampleWeight, el.sampleWeight, 1e-3f) &&
                                nearTol(gl.roughnessU, el.roughnessU, 2e-3f) &&
                                nearTol(gl.roughnessV, el.roughnessV, 2e-3f) &&
                                nearTol(gl.eta, el.eta, 1e-4f) &&
                                nearTol(gl.param0, el.param0, 1e-3f) &&
                                nearTol(gl.param1, el.param1, 1e-3f) &&
                                nearTol(gl.param2, el.param2, 1e-3f),
                            "ClosureLobe continuous parameter mismatch");
            }

            if (e.hasBotMat) {
                TEST_ASSERT(slot < dBotMat.size(), "layeredBotMat sidecar missing slot");
                TEST_ASSERT(dBotMat[slot].type == e.botMat.type &&
                                nearVecTol(dBotMat[slot].albedo, e.botMat.albedo, 2e-3f) &&
                                nearTol(dBotMat[slot].roughness, e.botMat.roughness, 2e-3f) &&
                                nearTol(dBotMat[slot].metallic, e.botMat.metallic, 2e-3f) &&
                                nearVecTol(dBotMat[slot].sheenColor, e.botMat.sheenColor, 2e-3f),
                            "layeredBotMat evaluated material mismatch");
                if (e.hasBotExt) {
                    TEST_ASSERT((dHitFlags[slot] & kClosureHitFlagHasLayeredBotExt) != 0u &&
                                    slot < dBotExt.size(),
                                "layeredBotExt flag or storage missing");
                    TEST_ASSERT(nearTol(dBotExt[slot].transmissionWeight,
                                        e.botExt.transmissionWeight, 2e-3f) &&
                                    nearTol(dBotExt[slot].coatIor, e.botExt.coatIor, 1e-4f),
                                "layeredBotExt evaluated parameter mismatch");
                } else {
                    TEST_ASSERT((dHitFlags[slot] & kClosureHitFlagHasLayeredBotExt) == 0u,
                                "kClosureHitFlagHasLayeredBotExt set when bottom has no ext");
                }
            }

            const ClosureStage2Result& gr = gpuS2[slot];
            bool hasTan = (dHitFlags[slot] & kClosureHitFlagHasTangent) != 0u;
            Frame frame = hasTan ? Frame::FromZAndTangent(gpuNs, DecodeOctUnit(dDpduOct[slot]))
                                 : Frame::FromZ(gpuNs);
            Vec3f woLocal = frame.ToLocal(DecodeOctUnit(dWoOct[slot]));
            Vec3f wiLocal = Normalize(s2Params.wiLocal);

            uint32_t topMedId = LoadTopDielectricMatId(dMedIds.data(), dMedMeta.data(), q.capacity,
                                                       slot, sc.materials.data());
            ClosureSpectralContext hostSctx{};
            hostSctx.dielectricELut = kDielectricELutHost;
            hostSctx.dielectricEAvgLut = kDielectricEAvgHost;
            hostSctx.sheenLtcLut = kSheenLtcLutHost;
            hostSctx.materials = sc.materials.data();
            hostSctx.materialExt = sc.materialExt.data();
            hostSctx.materialCount = static_cast<uint32_t>(sc.materials.size());
            hostSctx.layerSeed = s2Params.layerSeed;
            hostSctx.rgb2specLut = kRgb2SpecLutHost;
            hostSctx.topMedMatId = topMedId;
            hostSctx.etaTMedMatId = 0xFFFFFFFFu;
            if (isSpecialTier && ClosureHasFlag(gc, kClosureFlagLayered) && slot < dBotMat.size()) {
                hostSctx.layeredBotMat = &dBotMat[slot];
                if ((dHitFlags[slot] & kClosureHitFlagHasLayeredBotExt) != 0u &&
                    slot < dBotExt.size()) {
                    hostSctx.layeredBotExt = &dBotExt[slot];
                }
            }
            ClosureEvalContext hostCtx = ToClosureEvalContext(hostSctx);

            SampledWavelengths sw{};
            float heroLam = (dHeroLam[slot] != 0.0f) ? dHeroLam[slot] : s2Params.defaultHeroLambda;
            ReconstructHeroWavelengths(heroLam, &sw);

            ClosureEvalResult hEv =
                isSpecialTier
                    ? EvalClosure(gc, woLocal, wiLocal, hostCtx, s2Params.lobeMask)
                    : EvalClosureStandard(gc, woLocal, wiLocal, hostCtx, s2Params.lobeMask);
            ClosureSample hSp =
                isSpecialTier ? SampleClosure(gc, woLocal, s2Params.uSample, s2Params.uChoice,
                                              hostCtx, s2Params.lobeMask)
                              : SampleClosureStandard(gc, woLocal, s2Params.uSample,
                                                      s2Params.uChoice, hostCtx, s2Params.lobeMask);
            ClosureSpectralEvalResult hSev =
                isSpecialTier
                    ? EvalClosureSpectral4(gc, woLocal, wiLocal, sw, hostSctx, s2Params.lobeMask)
                    : EvalClosureStandardSpectral4(gc, woLocal, wiLocal, sw, hostSctx,
                                                   s2Params.lobeMask);
            ClosureSpectralSample hSsp =
                isSpecialTier
                    ? SampleClosureSpectral4(gc, woLocal, s2Params.uSample, s2Params.uChoice, sw,
                                             hostSctx, s2Params.lobeMask)
                    : SampleClosureStandardSpectral4(gc, woLocal, s2Params.uSample,
                                                     s2Params.uChoice, sw, hostSctx,
                                                     s2Params.lobeMask);

            auto packFlagsHost = [](const ClosureSample& s, bool termSec) -> uint32_t {
                uint32_t f = 0u;
                if (s.valid) f |= 1u << 0u;
                if (s.isDelta) f |= 1u << 1u;
                if (s.isTransmission) f |= 1u << 2u;
                if (s.isDiffuse) f |= 1u << 3u;
                if (termSec) f |= 1u << 4u;
                return f;
            };

            TEST_ASSERT(nearVecTol(gr.rgbEvalF, hEv.f, 2e-3f, 5e-3f) &&
                            nearTol(gr.rgbEvalPdfFwd, hEv.pdfFwd, 2e-3f, 5e-3f) &&
                            nearTol(gr.rgbEvalPdfRev, hEv.pdfRev, 2e-3f, 5e-3f),
                        "GPU Stage 2 RGB EvalClosure parity mismatch vs host reference");
            TEST_ASSERT(gr.rgbSampleFlags == packFlagsHost(hSp, false) &&
                            nearVecTol(gr.rgbSampleWi, hSp.wiLocal, 2e-3f, 5e-3f) &&
                            nearVecTol(gr.rgbSampleF, hSp.f, 2e-3f, 5e-3f) &&
                            nearTol(gr.rgbSamplePdfFwd, hSp.pdfFwd, 2e-3f, 5e-3f) &&
                            nearTol(gr.rgbSamplePdfRev, hSp.pdfRev, 2e-3f, 5e-3f),
                        "GPU Stage 2 RGB SampleClosure parity mismatch vs host reference");
            TEST_ASSERT(nearF4Tol(gr.specEvalF4, hSev.f4, 2e-3f, 5e-3f) &&
                            nearTol(gr.specEvalPdfFwd, hSev.pdfFwd, 2e-3f, 5e-3f) &&
                            nearTol(gr.specEvalPdfRev, hSev.pdfRev, 2e-3f, 5e-3f),
                        "GPU Stage 2 Spectral4 EvalClosure parity mismatch vs host reference");
            TEST_ASSERT(gr.specSampleFlags == packFlagsHost(hSsp.sample, hSsp.terminateSecondary) &&
                            nearVecTol(gr.specSampleWi, hSsp.sample.wiLocal, 2e-3f, 5e-3f) &&
                            nearF4Tol(gr.specSampleW4, hSsp.w4, 2e-3f, 5e-3f) &&
                            nearTol(gr.specSamplePdfFwd, hSsp.sample.pdfFwd, 2e-3f, 5e-3f) &&
                            nearTol(gr.specSamplePdfRev, hSsp.sample.pdfRev, 2e-3f, 5e-3f),
                        "GPU Stage 2 Spectral4 SampleClosure parity mismatch vs host reference");
        }

        *outMatchedCount = matched;
        return true;
    };

    const ClosureStage2Params s2Params{};
    MaterialEvalQueue matQ;
    ClosureQueues closureQ;
    DeviceBuffer<ClosureStage2Result> dS2Std(64u);
    DeviceBuffer<ClosureStage2Result> dS2Spec(64u);
    dS2Std.Zero();
    dS2Spec.Zero();

    std::vector<SyntheticHit> stdHits;
    {
        SyntheticHit hMatte = makeHit(10u, mMatte,
                                      kMatFlagPrimaryAov | kMatFlagHasTangent |
                                          kMatFlagBitangentSignNeg | kMatFlagDeferredAlpha);
        hMatte.vcolPacked = packVcol(Vec3f(0.80f, 0.50f, 0.90f));
        stdHits.push_back(hMatte);

        stdHits.push_back(makeHit(11u, mMirror, kMatFlagFromNonSms));

        SyntheticHit hGlass = makeHit(12u, mGlassSmooth, kMatFlagFromAreaLight);
        hGlass.medStack = kMedStackInGlass;
        stdHits.push_back(hGlass);

        stdHits.push_back(makeHit(13u, mGlassRough, 0u));
        stdHits.push_back(makeHit(14u, mMetal, kMatFlagHasTangent));
        stdHits.push_back(makeHit(15u, mPlastic, kMatFlagPrimaryAov));
        stdHits.push_back(makeHit(16u, mSubstrate, 0u));

        SyntheticHit hTrans = makeHit(17u, mTranslucent, 0u);
        hTrans.vcolPacked = packVcol(Vec3f(0.60f, 0.75f, 0.85f));
        stdHits.push_back(hTrans);

        stdHits.push_back(makeHit(18u, mPrinUber, kMatFlagHasTangent | kMatFlagPrimaryAov));
        stdHits.push_back(makeHit(19u, mPrinProc, kMatFlagPrimaryAov));
        stdHits.push_back(makeHit(20u, mInterface, 0u));
        stdHits.push_back(makeHit(21u, mUnlit, kMatFlagPrimaryAov));
        stdHits.push_back(makeHit(22u, mHoldout, kMatFlagPrimaryAov));
        stdHits.push_back(makeHit(23u, mShadowCatcher, kMatFlagPrimaryAov));
    }

    closureQ.Resize(64u, false);
    TEST_ASSERT(closureQ.standard.capacity == 64u && closureQ.special.capacity == 0u &&
                    !closureQ.layeredBottom.IsAllocated(),
                "ClosureQueues::Resize(cap, false) must keep special/layeredBottom unallocated");
    closureQ.EnsureMediumStackAllocated();
    closureQ.standard.mediumStack.Reset(nullptr);
    closureQ.EnsureSpectralAllocated();
    closureQ.EnsureObjectIdAllocated();
    closureQ.EnsureRayDiffAllocated();
    closureQ.EnsurePathStateAllocated();

    uploadMaterialHits(stdHits, matQ);
    kernels::LaunchEvalProceduralShaders(1u, sceneView, matQ.GetView(), nullptr);
    closureQ.ResetCountsAsync(nullptr);
    kernels::LaunchEvalSurfaceClosure(false, 1u, sceneView, matQ.GetView(), closureQ.GetView(),
                                      kDepth, kSampleIdx, kActiveWidth, kSamplerCfg,
                                      kBounceCtrlDefault, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));

    LaunchTestClosureStage2Standard(sceneView, closureQ.standard.GetView(), s2Params,
                                    dS2Std.Data());
    std::vector<ClosureStage2Result> pass1S2 = dS2Std.DownloadVector();

    std::vector<ExpectedStage1> pass1Exp;
    pass1Exp.reserve(stdHits.size());
    for (const SyntheticHit& h : stdHits) {
        pass1Exp.push_back(evalHostStage1(h, false, kBounceCtrlDefault));
    }
    uint32_t pass1Matched = 0u;
    TEST_ASSERT(verifyTierQueue(closureQ.standard, false, nullptr, stdHits, pass1Exp, s2Params,
                                pass1S2, &pass1Matched),
                "Pass 1 (standard-only) verification failed");
    TEST_ASSERT(pass1Matched == static_cast<uint32_t>(stdHits.size()),
                "Pass 1 matched count mismatch");

    closureQ.EnsureLayeredBottomAllocated(64u);
    closureQ.special.mediumStack.Reset(nullptr);
    TEST_ASSERT(
        closureQ.special.capacity == 64u && closureQ.layeredBottom.IsAllocated() &&
            closureQ.special.mediumStack.IsAllocated() && closureQ.special.spectral.IsAllocated() &&
            closureQ.special.objectId.IsAllocated() && closureQ.special.rayDiff.IsAllocated() &&
            closureQ.special.pathState.IsAllocated(),
        "EnsureLayeredBottomAllocated failed to allocate special or mirror sidecars");

    std::vector<SyntheticHit> fullHits = stdHits;
    fullHits.push_back(makeHit(30u, mSubsurface, kMatFlagPrimaryAov));

    SyntheticHit hHair = makeHit(31u, mHair, kMatFlagHasTangent);
    hHair.uv = Vec2f(0.25f, 0.80f);
    fullHits.push_back(hHair);

    fullHits.push_back(makeHit(32u, mLayeredCollapseAir, kMatFlagPrimaryAov));

    SyntheticHit hLayColMed = makeHit(33u, mLayeredCollapseMed, 0u);
    hLayColMed.medStack = kMedStackInGlass;
    fullHits.push_back(hLayColMed);

    SyntheticHit hLaySpec = makeHit(34u, mLayeredSpecial, kMatFlagHasTangent | kMatFlagPrimaryAov);
    hLaySpec.vcolPacked = packVcol(Vec3f(0.85f, 0.70f, 0.90f));
    fullHits.push_back(hLaySpec);

    fullHits.push_back(makeHit(35u, mLayeredNoBotExt, 0u));

    const uint32_t pixMixToStd = findMixPixel(40u, 0.96f, 0.96f, true, true);
    fullHits.push_back(makeHit(pixMixToStd, mMixHop1ToStd, 0u));

    const uint32_t pixMixToSpec = findMixPixel(pixMixToStd + 1u, 0.96f, 0.96f, true, true);
    SyntheticHit hMixSpec = makeHit(pixMixToSpec, mMixHop1ToSpec, kMatFlagHasTangent);
    hMixSpec.uv = Vec2f(0.50f, 0.20f);
    fullHits.push_back(hMixSpec);

    uploadMaterialHits(fullHits, matQ);
    kernels::LaunchEvalProceduralShaders(1u, sceneView, matQ.GetView(), nullptr);
    closureQ.ResetCountsAsync(nullptr);
    kernels::LaunchEvalSurfaceClosure(true, 1u, sceneView, matQ.GetView(), closureQ.GetView(),
                                      kDepth, kSampleIdx, kActiveWidth, kSamplerCfg,
                                      kBounceCtrlDefault, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));

    LaunchTestClosureStage2Standard(sceneView, closureQ.standard.GetView(), s2Params,
                                    dS2Std.Data());
    LaunchTestClosureStage2Special(sceneView, closureQ.GetView(), s2Params, dS2Spec.Data());
    std::vector<ClosureStage2Result> pass2S2Std = dS2Std.DownloadVector();
    std::vector<ClosureStage2Result> pass2S2Spec = dS2Spec.DownloadVector();

    std::vector<ExpectedStage1> pass2Exp;
    pass2Exp.reserve(fullHits.size());
    for (const SyntheticHit& h : fullHits) {
        pass2Exp.push_back(evalHostStage1(h, true, kBounceCtrlDefault));
    }
    uint32_t pass2StdMatched = 0u;
    uint32_t pass2SpecMatched = 0u;
    TEST_ASSERT(verifyTierQueue(closureQ.standard, false, nullptr, fullHits, pass2Exp, s2Params,
                                pass2S2Std, &pass2StdMatched),
                "Pass 2 (standard tier) verification failed");
    TEST_ASSERT(verifyTierQueue(closureQ.special, true, &closureQ.layeredBottom, fullHits, pass2Exp,
                                s2Params, pass2S2Spec, &pass2SpecMatched),
                "Pass 2 (special tier) verification failed");
    TEST_ASSERT(pass2StdMatched == static_cast<uint32_t>(stdHits.size()) + 3u &&
                    pass2SpecMatched == 5u,
                "Pass 2 tier split counts mismatch (expected std+3 collapsed/mix, 5 special)");

    const uint32_t kRegBounceCtrl = PackBounceControl(-1, -1, -1, -1, true);
    std::vector<SyntheticHit> regHits;
    {
        SyntheticHit hMirNoReg = makeHit(200u, mMirror, 0u);
        hMirNoReg.pathState = 0u;
        regHits.push_back(hMirNoReg);

        SyntheticHit hMirReg = makeHit(201u, mMirror, 0u);
        hMirReg.pathState = SetPathNonSpecular(0u);
        regHits.push_back(hMirReg);

        SyntheticHit hGlassNoReg = makeHit(202u, mGlassSmooth, 0u);
        hGlassNoReg.pathState = 0u;
        regHits.push_back(hGlassNoReg);

        SyntheticHit hGlassReg = makeHit(203u, mGlassSmooth, 0u);
        hGlassReg.pathState = SetPathNonSpecular(0u);
        regHits.push_back(hGlassReg);

        SyntheticHit hIfcReg = makeHit(204u, mInterface, 0u);
        hIfcReg.pathState = SetPathNonSpecular(0u);
        regHits.push_back(hIfcReg);

        SyntheticHit hHairReg = makeHit(205u, mHair, kMatFlagHasTangent);
        hHairReg.pathState = SetPathNonSpecular(0u);
        hHairReg.uv = Vec2f(0.4f, 0.7f);
        regHits.push_back(hHairReg);

        SyntheticHit hLayReg = makeHit(206u, mLayeredSpecial, kMatFlagHasTangent);
        hLayReg.pathState = SetPathNonSpecular(0u);
        regHits.push_back(hLayReg);
    }

    uploadMaterialHits(regHits, matQ);
    kernels::LaunchEvalProceduralShaders(1u, sceneView, matQ.GetView(), nullptr);
    closureQ.ResetCountsAsync(nullptr);
    kernels::LaunchEvalSurfaceClosure(true, 1u, sceneView, matQ.GetView(), closureQ.GetView(),
                                      kDepth, kSampleIdx, kActiveWidth, kSamplerCfg, kRegBounceCtrl,
                                      nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));

    LaunchTestClosureStage2Standard(sceneView, closureQ.standard.GetView(), s2Params,
                                    dS2Std.Data());
    LaunchTestClosureStage2Special(sceneView, closureQ.GetView(), s2Params, dS2Spec.Data());
    std::vector<ClosureStage2Result> pass3S2Std = dS2Std.DownloadVector();
    std::vector<ClosureStage2Result> pass3S2Spec = dS2Spec.DownloadVector();

    std::vector<ExpectedStage1> pass3Exp;
    pass3Exp.reserve(regHits.size());
    for (const SyntheticHit& h : regHits) {
        pass3Exp.push_back(evalHostStage1(h, true, kRegBounceCtrl));
    }
    uint32_t pass3StdMatched = 0u;
    uint32_t pass3SpecMatched = 0u;
    TEST_ASSERT(verifyTierQueue(closureQ.standard, false, nullptr, regHits, pass3Exp, s2Params,
                                pass3S2Std, &pass3StdMatched),
                "Pass 3 (regularized standard tier) verification failed");
    TEST_ASSERT(verifyTierQueue(closureQ.special, true, &closureQ.layeredBottom, regHits, pass3Exp,
                                s2Params, pass3S2Spec, &pass3SpecMatched),
                "Pass 3 (regularized special tier) verification failed");
    TEST_ASSERT(pass3StdMatched == 5u && pass3SpecMatched == 2u,
                "Pass 3 regularized tier split count mismatch");

    {
        std::vector<uint32_t> dStdPix(pass3StdMatched);
        std::vector<SurfaceClosure> dStdCl;
        closureQ.standard.pixelIdx.Download(dStdPix.data(), pass3StdMatched);
        closureQ.standard.DownloadClosures(&dStdCl, pass3StdMatched);
        for (uint32_t s = 0u; s < pass3StdMatched; ++s) {
            if (dStdPix[s] == 200u) {
                TEST_ASSERT(static_cast<ClosureLobeKind>(dStdCl[s].lobes[0].kind) ==
                                ClosureLobeKind::kDeltaReflect,
                            "Unregularized mirror must stay kDeltaReflect");
            } else if (dStdPix[s] == 201u) {
                TEST_ASSERT(
                    static_cast<ClosureLobeKind>(dStdCl[s].lobes[0].kind) ==
                            ClosureLobeKind::kMicrofacetReflect &&
                        Near(dStdCl[s].lobes[0].roughnessU, kPathRegularizeMinRoughness, 1e-5f),
                    "Regularized mirror must convert to kMicrofacetReflect at r=0.15");
            } else if (dStdPix[s] == 202u) {
                TEST_ASSERT(static_cast<ClosureLobeKind>(dStdCl[s].lobes[0].kind) ==
                                ClosureLobeKind::kDeltaGlass,
                            "Unregularized glass must stay kDeltaGlass");
            } else if (dStdPix[s] == 203u) {
                TEST_ASSERT(
                    static_cast<ClosureLobeKind>(dStdCl[s].lobes[0].kind) ==
                            ClosureLobeKind::kMicrofacetGlass &&
                        Near(dStdCl[s].lobes[0].roughnessU, kPathRegularizeMinRoughness, 1e-5f),
                    "Regularized glass must convert to kMicrofacetGlass at r=0.15");
            } else if (dStdPix[s] == 204u) {
                TEST_ASSERT(ClosureIsInterface(dStdCl[s]) &&
                                (dStdCl[s].lobes[0].flags & kLobeFlagDelta) != 0u,
                            "Regularization must leave kInterface delta untouched");
            }
        }
        std::vector<uint32_t> dSpecPix(pass3SpecMatched);
        std::vector<SurfaceClosure> dSpecCl;
        std::vector<GpuMaterial> dSpecBot(pass3SpecMatched);
        closureQ.special.pixelIdx.Download(dSpecPix.data(), pass3SpecMatched);
        closureQ.special.DownloadClosures(&dSpecCl, pass3SpecMatched);
        closureQ.layeredBottom.botMat.Download(dSpecBot.data(), pass3SpecMatched);
        for (uint32_t s = 0u; s < pass3SpecMatched; ++s) {
            if (dSpecPix[s] == 205u) {
                TEST_ASSERT(
                    Near(dSpecCl[s].lobes[0].roughnessU, kPathRegularizeMinRoughness, 1e-5f) &&
                        Near(dSpecCl[s].lobes[0].roughnessV, kPathRegularizeMinRoughness, 1e-5f),
                    "Regularized kHair must clamp roughnessU/V to 0.15");
            } else if (dSpecPix[s] == 206u) {
                TEST_ASSERT(
                    Near(dSpecCl[s].lobes[0].roughnessU, kPathRegularizeMinRoughness, 1e-5f) &&
                        Near(dSpecBot[s].roughness, kPathRegularizeMinRoughness, 1e-5f),
                    "Regularized kLayered must clamp both top closure and layeredBotMat");
            }
        }
    }

    std::printf("[PASS] TestWaveA2ClosureStage1GpuOracle "
                "(pass1=%u pass2=(%u std, %u spec) pass3Reg=(%u std, %u spec))\n",
                pass1Matched, pass2StdMatched, pass2SpecMatched, pass3StdMatched, pass3SpecMatched);
    return true;
}

bool TestWaveA3ClosurePathAndSidecarsGpuOracle() {
    auto sampleScalarWorld = [](const std::vector<float>& buf, uint32_t w, uint32_t h,
                                const CameraParams& cam, const Point3f& worldPt,
                                int radiusPx = 1) -> float {
        int cx = 0;
        int cy = 0;
        if (!ProjectWorldToPixel(cam, w, h, worldPt, &cx, &cy)) return -1.0f;
        double sum = 0.0;
        int cnt = 0;
        for (int dy = -radiusPx; dy <= radiusPx; ++dy) {
            int y = std::clamp(cy + dy, 0, static_cast<int>(h) - 1);
            for (int dx = -radiusPx; dx <= radiusPx; ++dx) {
                int x = std::clamp(cx + dx, 0, static_cast<int>(w) - 1);
                sum +=
                    static_cast<double>(buf[static_cast<size_t>(y) * w + static_cast<size_t>(x)]);
                ++cnt;
            }
        }
        return (cnt > 0) ? static_cast<float>(sum / static_cast<double>(cnt)) : -1.0f;
    };

    auto renderLinearOffset = [](const SceneResource& res, const CameraParams& cam, uint32_t w,
                                 uint32_t h, const RenderSettings& set, uint32_t startSpp,
                                 uint32_t spp, float* meanLumOut = nullptr) -> std::vector<float> {
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderTileSamples(res, cam, set, RenderTile{0u, 0u, w, h}, startSpp, spp);
        integ.SetCompletedSampleCount(spp);
        integ.ResolveAOVs();
        std::vector<float> lin = integ.Film().linearColor.DownloadVector();
        if (!AllFiniteBuffer(lin)) return {};
        if (meanLumOut != nullptr) {
            *meanLumOut = MeanImageLuminance(lin);
        }
        return lin;
    };

    float oxColorRmse = 1.0f;
    float oxAovRmse = 1.0f;
    float specRelLum = 1.0f;
    float specRmse = 1.0f;
    {
        const uint32_t w = 64u;
        const uint32_t h = 32u;
        const uint32_t spp = 24u;
        const size_t pixels = static_cast<size_t>(w) * h;

        SceneData sc;
        GpuMaterial mFloorSc = MakeMatteMaterial(Vec3f(0.55f, 0.55f, 0.55f), 0.5f);
        mFloorSc.flags |= kMatFlagShadowCatcher;
        uint32_t idFloorSc = sc.AddMaterial(mFloorSc);

        uint32_t idMatte = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.78f, 0.22f, 0.18f), 0.85f));
        uint32_t idInterface = sc.AddMaterial(MakeInterfaceMaterial(10u));
        uint32_t idTranslucent = sc.AddMaterial(
            MakeTranslucentMaterial(Vec3f(0.32f, 0.52f, 0.24f), Vec3f(0.40f, 0.65f, 0.30f)));

        GpuMaterial mPrin = MakePrincipledMaterial(Vec3f(0.25f, 0.55f, 0.80f), 0.35f, 0.30f);
        mPrin.clearcoat = 0.50f;
        mPrin.clearcoatRoughness = 0.12f;
        mPrin.sheenColor = Vec3f(0.45f, 0.35f, 0.55f);
        mPrin.sheenRoughness = 0.40f;
        GpuMaterialExt extPrin{};
        InitDefaultMaterialExt(&extPrin);
        extPrin.transmissionWeight = 0.20f;
        extPrin.diffuseTransmissionWeight = 0.15f;
        extPrin.diffuseTransmissionColor = Vec3f(0.40f, 0.70f, 0.50f);
        uint32_t idPrincipled = sc.AddMaterial(mPrin, &extPrin);

        uint32_t idGlass =
            sc.AddMaterial(MakeGlassMaterial(Vec3f(0.95f, 0.98f, 0.95f), 1.5f, 0.0f));
        uint32_t idMirror = sc.AddMaterial(MakeMirrorMaterial(Vec3f(0.92f, 0.92f, 0.92f)));
        uint32_t idMetal = sc.AddMaterial(
            MakeMetalMaterial(Vec3f(0.18f, 0.42f, 1.37f), Vec3f(3.42f, 2.35f, 1.77f), 0.22f));

        uint32_t idHair = sc.AddMaterial(MakeHairMaterial(0.35f, 0.50f, 0.30f, 0.30f));
        uint32_t idLayBot = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.75f, 0.28f, 0.18f), 0.25f));
        uint32_t idLayered = sc.AddMaterial(MakeLayeredMaterial(idLayBot, 1.5f, 0.18f, 0.15f));
        uint32_t idSss = sc.AddMaterial(MakeSubsurfaceMaterial(
            Vec3f(0.82f, 0.46f, 0.34f), Vec3f(0.14f, 0.08f, 0.06f), 1.35f, 0.12f));

        GpuMaterialExt extMix{};
        InitDefaultMaterialExt(&extMix);
        extMix.mixAmount = 0.50f;
        extMix.mixMatId0 = idMatte;
        extMix.mixMatId1 = idMetal;
        uint32_t idMix = sc.AddMaterial(MakeMixMaterial(Vec3f(0.6f, 0.4f, 0.3f)), &extMix);

        GpuMaterial mUnlit = MakeMatteMaterial(Vec3f(0.88f, 0.22f, 0.78f), 0.5f);
        mUnlit.flags |= kMatFlagUnlit;
        uint32_t idUnlit = sc.AddMaterial(mUnlit);

        GpuMaterial mHoldout = MakeMatteMaterial(Vec3f(0.80f, 0.80f, 0.80f), 0.5f);
        mHoldout.flags |= kMatFlagHoldout;
        uint32_t idHoldout = sc.AddMaterial(mHoldout);

        AddQuadWithObjectId(sc, Point3f(-5.0f, 0.0f, 4.0f), Point3f(5.0f, 0.0f, 4.0f),
                            Point3f(5.0f, 0.0f, -4.0f), Point3f(-5.0f, 0.0f, -4.0f), idFloorSc, 1u);

        const Point3f pMatte(-2.5f, 1.45f, 0.0f);
        const Point3f pTrans(-1.5f, 1.45f, 0.0f);
        const Point3f pPrin(-0.5f, 1.45f, 0.0f);
        const Point3f pGlass(0.5f, 1.45f, 0.0f);
        const Point3f pMirror(1.5f, 1.45f, 0.0f);
        const Point3f pMetal(2.5f, 1.45f, 0.0f);

        AddSphereWithObjectId(sc, pMatte, 0.34f, idMatte, 2u, 20, 12);
        AddQuadWithObjectId(sc, Point3f(-2.92f, 1.03f, 0.50f), Point3f(-2.08f, 1.03f, 0.50f),
                            Point3f(-2.08f, 1.87f, 0.50f), Point3f(-2.92f, 1.87f, 0.50f),
                            idInterface, 3u);
        AddQuadWithObjectId(sc, Point3f(-1.84f, 1.11f, 0.0f), Point3f(-1.16f, 1.11f, 0.0f),
                            Point3f(-1.16f, 1.79f, 0.0f), Point3f(-1.84f, 1.79f, 0.0f),
                            idTranslucent, 4u);
        AddSphereWithObjectId(sc, pPrin, 0.34f, idPrincipled, 5u, 20, 12);
        AddSphereWithObjectId(sc, pGlass, 0.34f, idGlass, 6u, 20, 12);
        AddSphereWithObjectId(sc, pMirror, 0.34f, idMirror, 7u, 20, 12);
        AddSphereWithObjectId(sc, pMetal, 0.34f, idMetal, 8u, 20, 12);

        const Point3f pHair(-2.5f, 0.52f, 0.35f);
        const Point3f pLayered(-1.5f, 0.52f, 0.35f);
        const Point3f pSss(-0.5f, 0.52f, 0.35f);
        const Point3f pMix(0.5f, 0.52f, 0.35f);
        const Point3f pUnlit(1.5f, 0.52f, 0.35f);
        const Point3f pHoldout(2.5f, 0.52f, 0.35f);

        AddSphereWithObjectId(sc, pHair, 0.34f, idHair, 9u, 20, 12);
        AddSphereWithObjectId(sc, pLayered, 0.34f, idLayered, 10u, 20, 12);
        AddSphereWithObjectId(sc, pSss, 0.34f, idSss, 11u, 20, 12);
        AddSphereWithObjectId(sc, pMix, 0.34f, idMix, 12u, 20, 12);
        AddSphereWithObjectId(sc, pUnlit, 0.34f, idUnlit, 13u, 20, 12);
        AddSphereWithObjectId(sc, pHoldout, 0.34f, idHoldout, 14u, 20, 12);

        HostInfiniteLight env{};
        env.envMap.width = 4u;
        env.envMap.height = 2u;
        env.envMap.rgbaFloat.resize(4u * 2u * 4u);
        for (size_t k = 0u; k < 8u; ++k) {
            env.envMap.rgbaFloat[k * 4u + 0u] = 0.40f;
            env.envMap.rgbaFloat[k * 4u + 1u] = 0.48f;
            env.envMap.rgbaFloat[k * 4u + 2u] = 0.62f;
            env.envMap.rgbaFloat[k * 4u + 3u] = 1.0f;
        }
        sc.infiniteLights.push_back(env);

        GpuPunctualLight keyPt{};
        keyPt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        keyPt.position = Point3f(0.0f, 3.2f, -0.8f);
        keyPt.colorIntensity = Vec3f(150.0f, 145.0f, 135.0f);
        sc.punctualLights.push_back(keyPt);

        CameraParams cam;
        cam.position = Point3f(0.0f, 1.80f, 5.20f);
        cam.lookAt = Point3f(0.0f, 0.85f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        struct CombinedResult {
            std::vector<float> color;
            std::vector<float> albedo;
            std::vector<float> normal;
            std::vector<float> roughness;
            std::vector<float> metallic;
            std::vector<float> alpha;
            std::vector<float> shadowCatcher;
            bool valid = false;
        };

        auto runCombined = [&](const SceneResource& res, bool spectral) -> CombinedResult {
            CombinedResult out{};
            RenderSettings set{};
            set.maxDepth = 5;
            set.targetSpp = spp;
            set.enableSpectral = spectral;

            WavefrontIntegrator integ;
            integ.Initialize(w, h);
            integ.RenderSamples(res, cam, set, spp);
            integ.ResolveAOVs();

            out.color = integ.Film().linearColor.DownloadVector();
            out.albedo = integ.Film().linearAlbedo.DownloadVector();
            out.normal = integ.Film().linearNormal.DownloadVector();
            out.roughness = integ.Film().linearRoughness.DownloadVector();
            out.metallic = integ.Film().linearMetallic.DownloadVector();
            if (!integ.Film().passBuffers.HasAlpha() ||
                !integ.Film().passBuffers.HasShadowCatcher()) {
                return out;
            }
            out.alpha.resize(pixels);
            integ.Film().passBuffers.linearAlpha.Download(out.alpha.data(), pixels);
            out.shadowCatcher.resize(pixels * 3u);
            integ.Film().passBuffers.linearShadowCatcher.Download(out.shadowCatcher.data(),
                                                                  pixels * 3u);
            out.valid = AllFiniteBuffer(out.color) && AllFiniteBuffer(out.albedo) &&
                        AllFiniteBuffer(out.normal) && AllFiniteBuffer(out.roughness) &&
                        AllFiniteBuffer(out.metallic) && AllFiniteBuffer(out.alpha) &&
                        AllFiniteBuffer(out.shadowCatcher);
            return out;
        };

        SceneResource cwRes;
        cwRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        SceneResource oxRes;
        oxRes.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        TEST_ASSERT(oxRes.UsingOptix(),
                    "OptiX must be active for Wave A.3 combined closure parity oracle");

        CombinedResult cwRgb = runCombined(cwRes, false);
        CombinedResult oxRgb = runCombined(oxRes, false);
        CombinedResult cwSpec = runCombined(cwRes, true);
        TEST_ASSERT(cwRgb.valid && oxRgb.valid && cwSpec.valid,
                    "Combined 14-material closure renders produced non-finite values");

        Vec3f matteAlb = SampleProjectedWorldRgb(cwRgb.albedo, w, h, cam, pMatte, 1);
        Vec3f matteNrm = SampleProjectedWorldRgb(cwRgb.normal, w, h, cam, pMatte, 0);
        float matteRough = sampleScalarWorld(cwRgb.roughness, w, h, cam, pMatte, 1);
        float matteMetal = sampleScalarWorld(cwRgb.metallic, w, h, cam, pMatte, 1);
        float matteAlpha = sampleScalarWorld(cwRgb.alpha, w, h, cam, pMatte, 1);
        TEST_ASSERT(MaxComponent(Abs(matteAlb - Vec3f(0.78f, 0.22f, 0.18f))) < 0.05f &&
                        matteRough > 0.75f && matteMetal < 0.05f && matteAlpha > 0.99f &&
                        Length(matteNrm) > 0.90f && Length(matteNrm) < 1.10f,
                    "kMatte behind kInterface primary AOV pass-through mismatch");

        float metalVal = sampleScalarWorld(cwRgb.metallic, w, h, cam, pMetal, 1);
        float metalRough = sampleScalarWorld(cwRgb.roughness, w, h, cam, pMetal, 1);
        float prinMetal = sampleScalarWorld(cwRgb.metallic, w, h, cam, pPrin, 1);
        float prinRough = sampleScalarWorld(cwRgb.roughness, w, h, cam, pPrin, 1);
        float glassRough = sampleScalarWorld(cwRgb.roughness, w, h, cam, pGlass, 1);
        float mirrorRough = sampleScalarWorld(cwRgb.roughness, w, h, cam, pMirror, 1);
        TEST_ASSERT(metalVal > 0.95f && fabsf(metalRough - 0.22f) < 0.06f,
                    "kMetal primary metallic/roughness AOV mismatch");
        TEST_ASSERT(fabsf(prinMetal - 0.35f) < 0.06f && fabsf(prinRough - 0.30f) < 0.06f,
                    "kPrincipled uber primary metallic/roughness AOV mismatch");
        TEST_ASSERT(glassRough < 0.05f && mirrorRough < 0.05f,
                    "kGlass / kMirror primary roughness AOV must be near 0");

        Vec3f unlitRgb = SampleProjectedWorldRgb(cwRgb.color, w, h, cam, pUnlit, 0);
        float unlitAlpha = sampleScalarWorld(cwRgb.alpha, w, h, cam, pUnlit, 0);
        Vec3f holdRgb = SampleProjectedWorldRgb(cwRgb.color, w, h, cam, pHoldout, 0);
        float holdAlpha = sampleScalarWorld(cwRgb.alpha, w, h, cam, pHoldout, 0);
        TEST_ASSERT(MaxComponent(Abs(unlitRgb - Vec3f(0.88f, 0.22f, 0.78f))) < 1e-3f &&
                        unlitAlpha > 0.99f,
                    "kMatFlagUnlit beauty/alpha mismatch");
        TEST_ASSERT(MaxComponent(Abs(holdRgb)) < 1e-5f && holdAlpha < 1e-5f,
                    "kMatFlagHoldout must have exact zero beauty and alpha");

        Vec3f unlitSpecRgb = SampleProjectedWorldRgb(cwSpec.color, w, h, cam, pUnlit, 1);
        Vec3f holdSpecRgb = SampleProjectedWorldRgb(cwSpec.color, w, h, cam, pHoldout, 0);
        float holdSpecAlpha = sampleScalarWorld(cwSpec.alpha, w, h, cam, pHoldout, 0);
        if (MaxComponent(Abs(unlitSpecRgb - Vec3f(0.88f, 0.22f, 0.78f))) >= 0.08f ||
            MaxComponent(Abs(holdSpecRgb)) >= 1e-5f || holdSpecAlpha >= 1e-5f) {
            std::printf("  [DIAG 1-spec] unlitSpec=(%.4f,%.4f,%.4f) holdSpec=(%.5f,%.5f,%.5f) "
                        "holdA=%.5f\n",
                        unlitSpecRgb.x, unlitSpecRgb.y, unlitSpecRgb.z, holdSpecRgb.x,
                        holdSpecRgb.y, holdSpecRgb.z, holdSpecAlpha);
        }
        TEST_ASSERT(MaxComponent(Abs(unlitSpecRgb - Vec3f(0.88f, 0.22f, 0.78f))) < 0.08f &&
                        MaxComponent(Abs(holdSpecRgb)) < 1e-5f && holdSpecAlpha < 1e-5f,
                    "Spectral kMatFlagUnlit / kMatFlagHoldout mismatch");

        const Point3f pFloorUnocc(-1.8f, 0.0f, 1.8f);
        const Point3f pFloorShadow(0.60f, 0.0f, 0.58f);
        Vec3f scUnocc = SampleProjectedWorldRgb(cwRgb.shadowCatcher, w, h, cam, pFloorUnocc, 1);
        float aUnocc = sampleScalarWorld(cwRgb.alpha, w, h, cam, pFloorUnocc, 1);
        Vec3f scShad = SampleProjectedWorldRgb(cwRgb.shadowCatcher, w, h, cam, pFloorShadow, 0);
        float aShad = sampleScalarWorld(cwRgb.alpha, w, h, cam, pFloorShadow, 0);
        if (Luminance(scUnocc) <= 0.90f || aUnocc >= 0.10f || Luminance(scShad) >= 0.60f ||
            aShad <= 0.35f) {
            std::printf("  [DIAG 1-sc] scUnocc=%.4f aUnocc=%.4f scShad=%.4f aShad=%.4f\n",
                        Luminance(scUnocc), aUnocc, Luminance(scShad), aShad);
        }
        TEST_ASSERT(Luminance(scUnocc) > 0.90f && aUnocc < 0.10f && Luminance(scShad) < 0.60f &&
                        aShad > 0.35f,
                    "kMatFlagShadowCatcher floor unoccluded/shadowed ratio or alpha mismatch");

        float lTrans = Luminance(SampleProjectedWorldRgb(cwRgb.color, w, h, cam, pTrans, 1));
        float lHair = Luminance(SampleProjectedWorldRgb(cwRgb.color, w, h, cam, pHair, 1));
        float lLay = Luminance(SampleProjectedWorldRgb(cwRgb.color, w, h, cam, pLayered, 1));
        float lSss = Luminance(SampleProjectedWorldRgb(cwRgb.color, w, h, cam, pSss, 1));
        float lMix = Luminance(SampleProjectedWorldRgb(cwRgb.color, w, h, cam, pMix, 1));
        if (lTrans <= 0.05f || lHair <= 0.02f || lLay <= 0.05f || lSss <= 0.05f || lMix <= 0.05f) {
            std::printf("  [DIAG 1-obj] trans=%.4f hair=%.4f lay=%.4f sss=%.4f mix=%.4f\n", lTrans,
                        lHair, lLay, lSss, lMix);
        }
        TEST_ASSERT(lTrans > 0.05f && lHair > 0.02f && lLay > 0.05f && lSss > 0.05f && lMix > 0.05f,
                    "Special/mix/translucent closure objects unexpectedly dark");

        oxColorRmse = ComputeClampedRmse(cwRgb.color, oxRgb.color, 4.0f);
        oxAovRmse = std::max({ComputeImageRmse(cwRgb.albedo, oxRgb.albedo),
                              ComputeImageRmse(cwRgb.roughness, oxRgb.roughness),
                              ComputeImageRmse(cwRgb.metallic, oxRgb.metallic),
                              ComputeImageRmse(cwRgb.alpha, oxRgb.alpha)});
        if (oxColorRmse >= 0.03f || oxAovRmse >= 0.02f) {
            std::printf("  [DIAG 1-ox] colorRmse=%.5f aovRmse=%.5f\n", oxColorRmse, oxAovRmse);
        }
        TEST_ASSERT(oxColorRmse < 0.03f && oxAovRmse < 0.02f,
                    "Combined 14-material closure OptiX vs CWBVH8 parity failed");

        float lumRgb = MeanImageLuminance(cwRgb.color);
        float lumSpec = MeanImageLuminance(cwSpec.color);
        specRelLum = fabsf(lumSpec - lumRgb) / fmaxf(1e-4f, lumRgb);
        specRmse = ComputeReinhardRmse(cwRgb.color, cwSpec.color);
        if (lumRgb <= 0.10f || specRelLum >= 0.08f || specRmse >= 0.06f) {
            std::printf("  [DIAG 1-specParity] lumRgb=%.4f lumSpec=%.4f rel=%.4f rmse=%.4f\n",
                        lumRgb, lumSpec, specRelLum, specRmse);
        }
        TEST_ASSERT(lumRgb > 0.10f && specRelLum < 0.08f && specRmse < 0.06f,
                    "Combined 14-material closure RGB vs Spectral parity failed");
    }

    float lpeAllRmse = 1.0f;
    {
        const uint32_t w = 48u;
        const uint32_t h = 32u;
        const uint32_t spp = 16u;
        const size_t pixels = static_cast<size_t>(w) * h;

        SceneData sc;
        uint32_t idMatte = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.80f, 0.72f, 0.65f), 0.5f));
        uint32_t idTransDiff = sc.AddMaterial(
            MakeTranslucentMaterial(Vec3f(0.0f, 0.0f, 0.0f), Vec3f(0.85f, 0.85f, 0.85f)));
        uint32_t idGlossy = sc.AddMaterial(
            MakeMetalMaterial(Vec3f(0.25f, 0.25f, 0.25f), Vec3f(3.2f, 3.2f, 3.2f), 0.25f));
        uint32_t idGlass =
            sc.AddMaterial(MakeGlassMaterial(Vec3f(0.98f, 0.98f, 0.98f), 1.5f, 0.0f));
        uint32_t idEmit = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.0f, 0.0f, 0.0f)));

        const Point3f pRd(-1.65f, 0.80f, 0.0f);
        const Point3f pTd(-0.55f, 0.80f, 0.0f);
        const Point3f pRg(0.55f, 0.80f, 0.0f);
        const Point3f pTs(1.65f, 0.80f, 0.0f);

        AddQuad(sc, Point3f(-2.05f, 0.40f, 0.0f), Point3f(-1.25f, 0.40f, 0.0f),
                Point3f(-1.25f, 1.20f, 0.0f), Point3f(-2.05f, 1.20f, 0.0f), idMatte);
        AddQuad(sc, Point3f(-0.95f, 0.40f, 0.0f), Point3f(-0.15f, 0.40f, 0.0f),
                Point3f(-0.15f, 1.20f, 0.0f), Point3f(-0.95f, 1.20f, 0.0f), idTransDiff);
        AddQuad(sc, Point3f(0.15f, 0.40f, 0.0f), Point3f(0.95f, 0.40f, 0.0f),
                Point3f(0.95f, 1.20f, 0.0f), Point3f(0.15f, 1.20f, 0.0f), idGlossy);
        AddSphere(sc, pTs, 0.40f, idGlass, 24, 14);

        GpuPunctualLight frontPt{};
        frontPt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        frontPt.position = Point3f(0.0f, 1.2f, 2.8f);
        frontPt.colorIntensity = Vec3f(32.0f, 32.0f, 32.0f);
        sc.punctualLights.push_back(frontPt);

        AddQuad(sc, Point3f(-1.2f, 0.0f, -1.6f), Point3f(2.4f, 0.0f, -1.6f),
                Point3f(2.4f, 1.8f, -1.6f), Point3f(-1.2f, 1.8f, -1.6f), idEmit,
                Vec3f(6.0f, 6.0f, 6.0f));

        CameraParams cam;
        cam.position = Point3f(0.0f, 0.80f, 3.80f);
        cam.lookAt = Point3f(0.0f, 0.80f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 42.0f;

        RenderSettings lpeSet{};
        lpeSet.maxDepth = 5;
        lpeSet.targetSpp = spp;
        lpeSet.lpeExpressions = {
            {"all", "C.*L"},  {"rd", "C<RD>L"},   {"td", "C<TD>L"},
            {"rg", "C<RG>L"}, {"ts", "C<TS>.*L"},
        };

        SceneResource lpeRes;
        lpeRes.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        WavefrontIntegrator integ;
        integ.Initialize(w, h);
        integ.RenderSamples(lpeRes, cam, lpeSet, spp);
        integ.ResolveAOVs();

        std::vector<float> beauty = integ.Film().linearColor.DownloadVector();
        uint32_t nLpe = integ.Film().passBuffers.lpeCount;
        TEST_ASSERT(nLpe == 5u && AllFiniteBuffer(beauty), "LPE pass count or finiteness failed");

        std::vector<float> allLpe(static_cast<size_t>(nLpe) * pixels * 3u, 0.0f);
        integ.Film().passBuffers.linearLpe.Download(allLpe.data(), allLpe.size());
        TEST_ASSERT(AllFiniteBuffer(allLpe), "LPE buffer contained non-finite values");

        std::vector<std::vector<float>> lpes(nLpe, std::vector<float>(pixels * 3u, 0.0f));
        for (uint32_t k = 0u; k < nLpe; ++k) {
            std::memcpy(lpes[k].data(), allLpe.data() + static_cast<size_t>(k) * pixels * 3u,
                        pixels * 3u * sizeof(float));
        }

        lpeAllRmse = ComputeImageRmse(lpes[0], beauty);
        TEST_ASSERT(lpeAllRmse < 1e-4f, "Closure LPE C.*L must match beauty (RMSE < 1e-4)");

        auto lpeLum = [&](uint32_t idx, const Point3f& pt) -> float {
            return Luminance(SampleProjectedWorldRgb(lpes[idx], w, h, cam, pt, 1));
        };
        TEST_ASSERT(lpeLum(1u, pRd) > 0.15f && lpeLum(2u, pRd) < 1e-4f && lpeLum(3u, pRd) < 1e-4f &&
                        lpeLum(4u, pRd) < 1e-4f,
                    "LPE C<RD>L isolation failed on matte closure");
        TEST_ASSERT(lpeLum(2u, pTd) > 0.15f && lpeLum(1u, pTd) < 1e-4f && lpeLum(3u, pTd) < 1e-4f &&
                        lpeLum(4u, pTd) < 1e-4f,
                    "LPE C<TD>L isolation failed on kTranslucent closure");
        TEST_ASSERT(lpeLum(3u, pRg) > 0.15f && lpeLum(1u, pRg) < 1e-4f && lpeLum(2u, pRg) < 1e-4f &&
                        lpeLum(4u, pRg) < 1e-4f,
                    "LPE C<RG>L isolation failed on glossy metal closure");
        TEST_ASSERT(lpeLum(4u, pTs) > 0.30f && lpeLum(1u, pTs) < 1e-4f && lpeLum(2u, pTs) < 1e-4f &&
                        lpeLum(3u, pTs) < 1e-4f,
                    "LPE C<TS>.*L isolation failed on glass closure");
    }

    float regVarUnreg = 0.0f;
    float regVarReg = 0.0f;
    {
        const uint32_t w = 48u;
        const uint32_t h = 48u;

        SceneData cornellSc = CreateBuiltinScene(BuiltinSceneId::kCornell);
        SceneResource cornellRes;
        cornellRes.Build(cornellSc, 0u, "", RayTraceBackend::kCWBVH8);
        RenderSettings setD0{};
        setD0.maxDepth = 5;
        setD0.maxDiffuseDepth = 0;
        std::vector<float> imgD0 =
            RenderResourceLinear(cornellRes, cornellSc.ActiveCamera(), setD0, w, h, 24u);
        RenderSettings setD4 = setD0;
        setD4.maxDiffuseDepth = 4;
        std::vector<float> imgD4 =
            RenderResourceLinear(cornellRes, cornellSc.ActiveCamera(), setD4, w, h, 24u);
        TEST_ASSERT(!imgD0.empty() && !imgD4.empty(), "maxDiffuseDepth closure render non-finite");
        float d0Lum = RoiMeanLuminance(imgD0, w, 6u, 12u, 42u, 42u);
        float d4Lum = RoiMeanLuminance(imgD4, w, 6u, 12u, 42u, 42u);
        TEST_ASSERT(d0Lum > 0.05f && d4Lum > d0Lum * 1.25f,
                    "maxDiffuseDepth=0 must keep direct light while dropping indirect diffuse");

        SceneData glossSc;
        uint32_t idGloss = glossSc.AddMaterial(
            MakeMetalMaterial(Vec3f(0.2f, 0.2f, 0.2f), Vec3f(3.8f, 3.8f, 3.8f), 0.12f));
        GpuMaterial mUnlitBack = MakeMatteMaterial(Vec3f(4.0f, 1.2f, 0.5f));
        mUnlitBack.flags |= kMatFlagUnlit;
        uint32_t idUnlitBack = glossSc.AddMaterial(mUnlitBack);
        AddQuad(glossSc, Point3f(-1.5f, -1.5f, 0.0f), Point3f(1.5f, -1.5f, 0.0f),
                Point3f(1.5f, 1.5f, 0.0f), Point3f(-1.5f, 1.5f, 0.0f), idGloss);
        AddQuad(glossSc, Point3f(-4.0f, -4.0f, 3.5f), Point3f(4.0f, -4.0f, 3.5f),
                Point3f(4.0f, 4.0f, 3.5f), Point3f(-4.0f, 4.0f, 3.5f), idUnlitBack);
        CameraParams camG;
        camG.position = Point3f(0.0f, 0.0f, 2.2f);
        camG.lookAt = Point3f(0.0f, 0.0f, 0.0f);
        camG.up = Vec3f(0.0f, 1.0f, 0.0f);
        camG.vfovDeg = 45.0f;
        SceneResource glossRes;
        glossRes.Build(glossSc, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings setG0{};
        setG0.maxDepth = 5;
        setG0.maxGlossyDepth = 0;
        std::vector<float> imgG0 = RenderResourceLinear(glossRes, camG, setG0, w, h, 16u);
        RenderSettings setG4 = setG0;
        setG4.maxGlossyDepth = 4;
        std::vector<float> imgG4 = RenderResourceLinear(glossRes, camG, setG4, w, h, 16u);
        TEST_ASSERT(!imgG0.empty() && !imgG4.empty(), "maxGlossyDepth closure render non-finite");
        float g0Lum = RoiMeanLuminance(imgG0, w, 14u, 14u, 34u, 34u);
        float g4Lum = RoiMeanLuminance(imgG4, w, 14u, 14u, 34u, 34u);
        TEST_ASSERT(g0Lum < 1e-4f && g4Lum > 0.50f,
                    "maxGlossyDepth=0 must block glossy reflection bounce while depth=4 passes it");

        SceneData transSc;
        uint32_t idGlass = transSc.AddMaterial(MakeGlassMaterial(Vec3f(1.0f), 1.5f, 0.0f));
        GpuMaterial mUnlitBg = MakeMatteMaterial(Vec3f(3.0f, 3.0f, 3.0f));
        mUnlitBg.flags |= kMatFlagUnlit;
        uint32_t idBg = transSc.AddMaterial(mUnlitBg);
        transSc.spherePrims.push_back(
            GpuSpherePrim{Point3f(0.0f, 0.0f, 0.0f), 0.7f, idGlass, 0u, 0u, 0u});
        AddQuad(transSc, Point3f(-4.0f, -4.0f, -3.0f), Point3f(4.0f, -4.0f, -3.0f),
                Point3f(4.0f, 4.0f, -3.0f), Point3f(-4.0f, 4.0f, -3.0f), idBg);
        SceneResource transRes;
        transRes.Build(transSc, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings setT0{};
        setT0.maxDepth = 6;
        setT0.maxTransmissionDepth = 0;
        std::vector<float> imgT0 = RenderResourceLinear(transRes, camG, setT0, w, h, 16u);
        RenderSettings setT6 = setT0;
        setT6.maxTransmissionDepth = 6;
        std::vector<float> imgT6 = RenderResourceLinear(transRes, camG, setT6, w, h, 16u);
        TEST_ASSERT(!imgT0.empty() && !imgT6.empty(),
                    "maxTransmissionDepth closure render non-finite");
        float t0Lum = RoiMeanLuminance(imgT0, w, 16u, 16u, 32u, 32u);
        float t6Lum = RoiMeanLuminance(imgT6, w, 16u, 16u, 32u, 32u);
        TEST_ASSERT(t6Lum > 0.80f && t0Lum < t6Lum * 0.20f,
                    "maxTransmissionDepth=0 must block glass transmission");

        SceneData regSc;
        uint32_t idFlr = regSc.AddMaterial(MakeMatteMaterial(Vec3f(0.85f, 0.85f, 0.85f)));
        uint32_t idMir = regSc.AddMaterial(MakeMirrorMaterial(Vec3f(0.98f, 0.98f, 0.98f)));
        uint32_t idBlk = regSc.AddMaterial(MakeMatteMaterial(Vec3f(0.0f, 0.0f, 0.0f)));
        AddQuad(regSc, Point3f(-1.0f, 0.0f, 1.0f), Point3f(0.15f, 0.0f, 1.0f),
                Point3f(0.15f, 0.0f, -1.0f), Point3f(-1.0f, 0.0f, -1.0f), idFlr);
        AddQuad(regSc, Point3f(-1.0f, 0.85f, -1.0f), Point3f(1.0f, 0.85f, -1.0f),
                Point3f(1.0f, 0.85f, 1.0f), Point3f(-1.0f, 0.85f, 1.0f), idMir);
        AddQuad(regSc, Point3f(0.15f, 0.0f, -1.0f), Point3f(0.15f, 0.0f, 1.0f),
                Point3f(0.15f, 0.45f, 1.0f), Point3f(0.15f, 0.45f, -1.0f), idBlk);
        AddQuad(regSc, Point3f(0.47f, 0.20f, 0.03f), Point3f(0.53f, 0.20f, 0.03f),
                Point3f(0.53f, 0.20f, -0.03f), Point3f(0.47f, 0.20f, -0.03f), idBlk,
                Vec3f(1800.0f, 1800.0f, 1800.0f));

        CameraParams camReg;
        camReg.position = Point3f(-0.35f, 0.65f, 0.95f);
        camReg.lookAt = Point3f(-0.35f, 0.0f, 0.0f);
        camReg.up = Vec3f(0.0f, 1.0f, 0.0f);
        camReg.vfovDeg = 42.0f;

        SceneResource regRes;
        regRes.Build(regSc, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings setUnreg{};
        setUnreg.maxDepth = 5;
        setUnreg.enablePathRegularization = false;
        std::vector<float> imgUnreg = RenderResourceLinear(regRes, camReg, setUnreg, w, h, 32u);

        RenderSettings setReg = setUnreg;
        setReg.enablePathRegularization = true;
        std::vector<float> imgReg = RenderResourceLinear(regRes, camReg, setReg, w, h, 32u);
        TEST_ASSERT(!imgUnreg.empty() && !imgReg.empty(),
                    "Path regularization variance render non-finite");

        Vec3f meanUnreg(0.0f);
        Vec3f meanReg(0.0f);
        RoiMeanAndVariance(imgUnreg, w, 14u, 14u, 34u, 34u, &meanUnreg, &regVarUnreg);
        RoiMeanAndVariance(imgReg, w, 14u, 14u, 34u, 34u, &meanReg, &regVarReg);
        if (Luminance(meanReg) <= 0.05f || regVarUnreg <= 0.05f ||
            regVarReg >= regVarUnreg * 0.35f) {
            std::printf("  [DIAG 3d-reg] meanUnreg=%.4f varUnreg=%.5f meanReg=%.4f varReg=%.5f\n",
                        Luminance(meanUnreg), regVarUnreg, Luminance(meanReg), regVarReg);
        }
        TEST_ASSERT(
            Luminance(meanReg) > 0.05f && regVarUnreg > 0.05f && regVarReg < regVarUnreg * 0.35f,
            "Closure path regularization failed to reduce diffuse->mirror caustic variance");
    }

    float guideRmseOff = 1.0f;
    float guideRmseOn = 1.0f;
    float guideRelLum = 1.0f;
    {
        const uint32_t w = 64u;
        const uint32_t h = 64u;

        SceneData gSc;
        uint32_t mWall = gSc.AddMaterial(MakeMatteMaterial(Vec3f(0.75f, 0.75f, 0.75f)));
        uint32_t mRed =
            gSc.AddMaterial(MakePrincipledMaterial(Vec3f(0.80f, 0.20f, 0.20f), 0.0f, 0.55f));
        uint32_t mGreen =
            gSc.AddMaterial(MakePrincipledMaterial(Vec3f(0.20f, 0.80f, 0.20f), 0.0f, 0.55f));
        uint32_t mBaffle =
            gSc.AddMaterial(MakePrincipledMaterial(Vec3f(0.72f, 0.70f, 0.68f), 0.0f, 0.45f));
        uint32_t mEmit = gSc.AddMaterial(MakeMatteMaterial(Vec3f(1.0f, 1.0f, 1.0f)));

        AddQuad(gSc, Point3f(-1.2f, 0.0f, 2.5f), Point3f(1.2f, 0.0f, 2.5f),
                Point3f(1.2f, 0.0f, -1.2f), Point3f(-1.2f, 0.0f, -1.2f), mWall);
        AddQuad(gSc, Point3f(-1.2f, 2.0f, -1.2f), Point3f(1.2f, 2.0f, -1.2f),
                Point3f(1.2f, 2.0f, 2.5f), Point3f(-1.2f, 2.0f, 2.5f), mWall);
        AddQuad(gSc, Point3f(-1.2f, 0.0f, -1.2f), Point3f(1.2f, 0.0f, -1.2f),
                Point3f(1.2f, 2.0f, -1.2f), Point3f(-1.2f, 2.0f, -1.2f), mWall);
        AddQuad(gSc, Point3f(-1.2f, 0.0f, 2.5f), Point3f(-1.2f, 0.0f, -1.2f),
                Point3f(-1.2f, 2.0f, -1.2f), Point3f(-1.2f, 2.0f, 2.5f), mRed);
        AddQuad(gSc, Point3f(1.2f, 0.0f, -1.2f), Point3f(1.2f, 0.0f, 2.5f),
                Point3f(1.2f, 2.0f, 2.5f), Point3f(1.2f, 2.0f, -1.2f), mGreen);
        AddQuad(gSc, Point3f(1.2f, 0.0f, 2.5f), Point3f(-1.2f, 0.0f, 2.5f),
                Point3f(-1.2f, 2.0f, 2.5f), Point3f(1.2f, 2.0f, 2.5f), mWall);
        AddBox(gSc, Point3f(-0.30f, 0.0f, -1.2f), Point3f(-0.20f, 1.68f, 2.5f), Point3f(0.0f), 0.0f,
               mBaffle);
        AddQuad(gSc, Point3f(-1.1f, 0.4f, 0.5f), Point3f(-0.4f, 0.4f, 0.5f),
                Point3f(-0.4f, 0.4f, -0.5f), Point3f(-1.1f, 0.4f, -0.5f), mEmit,
                Vec3f(75.0f, 70.0f, 60.0f));

        SceneResource gRes;
        gRes.Build(gSc, 0u, "", RayTraceBackend::kCWBVH8);

        CameraParams gCam;
        gCam.position = Point3f(0.45f, 0.75f, 1.9f);
        gCam.lookAt = Point3f(0.25f, 0.55f, -0.2f);
        gCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        gCam.vfovDeg = 55.0f;

        RenderSettings gBase{};
        gBase.maxDepth = 5;
        gBase.rrStartDepth = 4;
        gBase.enablePathGuiding = false;
        RenderSettings gGuided = gBase;
        gGuided.enablePathGuiding = true;

        float lumRef = 0.0f;
        float lumOff = 0.0f;
        float lumOn = 0.0f;
        std::vector<float> imgRef = RenderResourceLinear(gRes, gCam, gBase, w, h, 512u, &lumRef);
        std::vector<float> imgOff = renderLinearOffset(gRes, gCam, w, h, gBase, 512u, 64u, &lumOff);
        std::vector<float> imgOn = renderLinearOffset(gRes, gCam, w, h, gGuided, 512u, 64u, &lumOn);

        guideRmseOff = ComputeClampedRmse(imgRef, imgOff, 8.0f);
        guideRmseOn = ComputeClampedRmse(imgRef, imgOn, 8.0f);
        guideRelLum = fabsf(lumOn - lumRef) / fmaxf(1e-4f, lumRef);
        if (lumRef <= 0.02f || guideRelLum >= 0.08f || guideRmseOn >= guideRmseOff * 0.92f) {
            std::printf("  [DIAG 4-guide] lumRef=%.4f lumOff=%.4f lumOn=%.4f rel=%.4f "
                        "rmseOff=%.4f rmseOn=%.4f\n",
                        lumRef, lumOff, lumOn, guideRelLum, guideRmseOff, guideRmseOn);
        }
        TEST_ASSERT(!imgRef.empty() && !imgOff.empty() && !imgOn.empty() && lumRef > 0.02f &&
                        guideRelLum < 0.08f && guideRmseOn < guideRmseOff * 0.92f,
                    "Closure path guiding unbiasedness or RMSE reduction failed");
    }

    float smsGainRgb = 0.0f;
    float smsGainSpec = 0.0f;
    {
        const uint32_t w = 48u;
        const uint32_t h = 48u;
        const uint32_t spp = 24u;

        SceneData sSc;
        sSc.textures.push_back(MakeCheckerTexture(64u, 64u, Vec3f(0.95f, 0.35f, 0.20f),
                                                  Vec3f(0.25f, 0.70f, 0.95f), 4.0f, 4.0f));
        GpuMaterial mGlossyRecv = MakePrincipledMaterial(Vec3f(1.0f, 1.0f, 1.0f), 0.70f, 0.30f);
        mGlossyRecv.albedoTexId = 0;
        mGlossyRecv.clearcoat = 0.30f;
        mGlossyRecv.clearcoatRoughness = 0.15f;
        uint32_t idRecv = sSc.AddMaterial(mGlossyRecv);

        uint32_t idMir = sSc.AddMaterial(MakeMirrorMaterial(Vec3f(0.95f, 0.95f, 0.95f)));
        GpuMaterial mDispGlass = MakeGlassMaterial(Vec3f(1.0f, 1.0f, 1.0f), 1.55f, 0.0f);
        mDispGlass.dispersionAbbe = 25.0f;
        uint32_t idDispGlass = sSc.AddMaterial(mDispGlass);

        AddTexturedQuad(sSc, Point3f(-2.2f, 0.0f, 2.2f), Point3f(2.2f, 0.0f, 2.2f),
                        Point3f(2.2f, 0.0f, -2.2f), Point3f(-2.2f, 0.0f, -2.2f), Vec2f(0.0f, 0.0f),
                        Vec2f(2.0f, 0.0f), Vec2f(2.0f, 2.0f), Vec2f(0.0f, 2.0f), idRecv);
        AddQuad(sSc, Point3f(-1.2f, 0.2f, -1.0f), Point3f(0.2f, 0.2f, -1.0f),
                Point3f(0.2f, 1.4f, -1.2f), Point3f(-1.2f, 1.4f, -1.2f), idMir);
        sSc.spherePrims.push_back(
            GpuSpherePrim{Point3f(0.35f, 0.45f, -0.10f), 0.35f, idDispGlass, 0u, 0u, 0u});

        GpuPunctualLight pt{};
        pt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        pt.position = Point3f(0.15f, 2.0f, -0.15f);
        pt.colorIntensity = Vec3f(18.0f, 18.0f, 18.0f);
        sSc.punctualLights.push_back(pt);

        CameraParams sCam;
        sCam.position = Point3f(0.0f, 1.35f, 2.25f);
        sCam.lookAt = Point3f(0.0f, 0.35f, -0.20f);
        sCam.up = Vec3f(0.0f, 1.0f, 0.0f);
        sCam.vfovDeg = 46.0f;

        SceneResource sRes;
        sRes.Build(sSc, 0u, "", RayTraceBackend::kCWBVH8);

        RenderSettings ptRgbSet{};
        ptRgbSet.maxDepth = 5;
        ptRgbSet.enableSmsCaustics = false;
        RenderSettings smsRgbSet = ptRgbSet;
        smsRgbSet.enableSmsCaustics = true;

        RenderSettings ptSpecSet = ptRgbSet;
        ptSpecSet.enableSpectral = true;
        RenderSettings smsSpecSet = smsRgbSet;
        smsSpecSet.enableSpectral = true;

        float lumPtRgb = 0.0f;
        float lumSmsRgb = 0.0f;
        float lumPtSpec = 0.0f;
        float lumSmsSpec = 0.0f;
        std::vector<float> imgPtRgb =
            RenderResourceLinear(sRes, sCam, ptRgbSet, w, h, spp, &lumPtRgb);
        std::vector<float> imgSmsRgb =
            RenderResourceLinear(sRes, sCam, smsRgbSet, w, h, spp, &lumSmsRgb);
        std::vector<float> imgPtSpec =
            RenderResourceLinear(sRes, sCam, ptSpecSet, w, h, spp, &lumPtSpec);
        std::vector<float> imgSmsSpec =
            RenderResourceLinear(sRes, sCam, smsSpecSet, w, h, spp, &lumSmsSpec);

        smsGainRgb = lumSmsRgb - lumPtRgb;
        smsGainSpec = lumSmsSpec - lumPtSpec;
        if (smsGainRgb <= 0.02f || smsGainSpec <= 0.02f) {
            std::printf("  [DIAG 5-sms] rgb=%.4f->%.4f (+%.4f) spec=%.4f->%.4f (+%.4f)\n", lumPtRgb,
                        lumSmsRgb, smsGainRgb, lumPtSpec, lumSmsSpec, smsGainSpec);
        }
        TEST_ASSERT(!imgPtRgb.empty() && !imgSmsRgb.empty() && !imgPtSpec.empty() &&
                        !imgSmsSpec.empty(),
                    "SMS textured glossy closure receiver renders non-finite");
        TEST_ASSERT(smsGainRgb > 0.02f && smsGainSpec > 0.02f,
                    "SMS must deliver clear caustic energy gain on textured glossy closure "
                    "receiver in both RGB and spectral");
    }

    std::printf("[PASS] TestWaveA3ClosurePathAndSidecarsGpuOracle "
                "(oxRmse=%.4f/%.4f specRel=%.4f/%.4f lpeAll=%.5f regVar=%.4f->%.4f "
                "guide=%.4f->%.4f smsGain=+%.3f/+%.3f)\n",
                oxColorRmse, oxAovRmse, specRelLum, specRmse, lpeAllRmse, regVarUnreg, regVarReg,
                guideRmseOff, guideRmseOn, smsGainRgb, smsGainSpec);
    return true;
}

bool TestWaveA5SppmClosureGpuOracle() {
    using namespace pbrt;

    TEST_ASSERT(OptixBackend::IsAvailable(),
                "OptiX runtime must be available for Wave A.5 SPPM closure parity");

    struct SppmParitySuite {
        SceneResource resCw;
        SceneResource resOx;
        WavefrontIntegrator integ;
        RenderSettings sppmRgb{};
        std::vector<float> ptRgb;
        std::vector<float> sppmCw;
        std::vector<float> sppmOx;
        std::vector<float> ptSpec;
        std::vector<float> sppmSpecCw;
        std::vector<float> sppmSpecOx;
        std::vector<float> sppmCwInd;
        std::vector<float> sppmSpecCwInd;
        std::vector<uint32_t> objectId;
        float ptMeanLum = 0.0f;
        float sppmCwMeanLum = 0.0f;
        float sppmOxMeanLum = 0.0f;
        float sppmSpecCwMeanLum = 0.0f;
        float sppmSpecOxMeanLum = 0.0f;
    };

    auto runSppmSuite = [](const SceneData& sc, const CameraParams& cam, uint32_t w, uint32_t h,
                           uint32_t ptSpp, uint32_t sppmSpp, uint32_t photonsPerIter,
                           float initRadius, bool wantIndirect, SppmParitySuite* out) -> bool {
        out->resCw.Build(sc, 0u, "", RayTraceBackend::kCWBVH8);
        out->resOx.Build(sc, 0u, "", RayTraceBackend::kOptiX);
        if (!out->resOx.UsingOptix()) return false;
        out->integ.Initialize(w, h);

        RenderSettings ptRgbSet{};
        ptRgbSet.integrator = IntegratorType::kPath;
        ptRgbSet.maxDepth = 8;
        ptRgbSet.pixelFilter = PixelFilterType::kBox;
        ptRgbSet.filterRadius = 0.5f;

        out->sppmRgb = ptRgbSet;
        out->sppmRgb.integrator = IntegratorType::kSppm;
        out->sppmRgb.sppmPhotonsPerIter = photonsPerIter;
        out->sppmRgb.sppmInitialRadius = initRadius;

        RenderSettings ptSpecSet = ptRgbSet;
        ptSpecSet.enableSpectral = true;
        RenderSettings sppmSpecSet = out->sppmRgb;
        sppmSpecSet.enableSpectral = true;

        GpuRenderExtras ptExtras{};
        ptExtras.objectId = &out->objectId;
        out->ptRgb = RenderResourceLinear(out->integ, out->resCw, cam, ptRgbSet, ptSpp,
                                          &out->ptMeanLum, &ptExtras);

        GpuRenderExtras indExtras{};
        indExtras.indirect = &out->sppmCwInd;
        out->sppmCw =
            RenderResourceLinear(out->integ, out->resCw, cam, out->sppmRgb, sppmSpp,
                                 &out->sppmCwMeanLum, wantIndirect ? &indExtras : nullptr);

        out->sppmOx = RenderResourceLinear(out->integ, out->resOx, cam, out->sppmRgb, sppmSpp,
                                           &out->sppmOxMeanLum);
        out->ptSpec = RenderResourceLinear(out->integ, out->resCw, cam, ptSpecSet, ptSpp);

        GpuRenderExtras specIndExtras{};
        specIndExtras.indirect = &out->sppmSpecCwInd;
        out->sppmSpecCw =
            RenderResourceLinear(out->integ, out->resCw, cam, sppmSpecSet, sppmSpp,
                                 &out->sppmSpecCwMeanLum, wantIndirect ? &specIndExtras : nullptr);

        out->sppmSpecOx = RenderResourceLinear(out->integ, out->resOx, cam, sppmSpecSet, sppmSpp,
                                               &out->sppmSpecOxMeanLum);

        return !out->ptRgb.empty() && !out->sppmCw.empty() && !out->sppmOx.empty() &&
               !out->ptSpec.empty() && !out->sppmSpecCw.empty() && !out->sppmSpecOx.empty();
    };

    auto addClosedRoom = [](SceneData& sc, float xHalf, float yTop, float zNear, float zFar,
                            uint32_t floorMat, uint32_t floorObj, uint32_t wallMat,
                            uint32_t wallObj) {
        AddQuadWithObjectId(sc, Point3f(-xHalf, 0.0f, zNear), Point3f(xHalf, 0.0f, zNear),
                            Point3f(xHalf, 0.0f, zFar), Point3f(-xHalf, 0.0f, zFar), floorMat,
                            floorObj);
        AddQuadWithObjectId(sc, Point3f(-xHalf, yTop, zFar), Point3f(xHalf, yTop, zFar),
                            Point3f(xHalf, yTop, zNear), Point3f(-xHalf, yTop, zNear), wallMat,
                            wallObj);
        AddQuadWithObjectId(sc, Point3f(-xHalf, 0.0f, zFar), Point3f(xHalf, 0.0f, zFar),
                            Point3f(xHalf, yTop, zFar), Point3f(-xHalf, yTop, zFar), wallMat,
                            wallObj);
        AddQuadWithObjectId(sc, Point3f(xHalf, 0.0f, zNear), Point3f(-xHalf, 0.0f, zNear),
                            Point3f(-xHalf, yTop, zNear), Point3f(xHalf, yTop, zNear), wallMat,
                            wallObj);
        AddQuadWithObjectId(sc, Point3f(-xHalf, 0.0f, zNear), Point3f(-xHalf, 0.0f, zFar),
                            Point3f(-xHalf, yTop, zFar), Point3f(-xHalf, yTop, zNear), wallMat,
                            wallObj);
        AddQuadWithObjectId(sc, Point3f(xHalf, 0.0f, zFar), Point3f(xHalf, 0.0f, zNear),
                            Point3f(xHalf, yTop, zNear), Point3f(xHalf, yTop, zFar), wallMat,
                            wallObj);
    };

    auto relDiff = [](double a, double b) -> float {
        return static_cast<float>(std::fabs(a - b) / std::max(1e-4, std::fabs(b)));
    };

    ObjectMaskMetrics plSplitCw{};
    ObjectMaskMetrics plUnsplitCw{};
    float partAOxRel = 0.0f;
    float partASpecOxRel = 0.0f;
    {
        SceneData matSc = CreateBuiltinScene(BuiltinSceneId::kMaterials);
        const CameraParams& cam = matSc.ActiveCamera();
        uint32_t plasticObjId = 0u;
        for (size_t mi = 0u; mi < matSc.materials.size(); ++mi) {
            if (static_cast<MaterialType>(matSc.materials[mi].type) == MaterialType::kPlastic) {
                plasticObjId = static_cast<uint32_t>(mi) + 1u;
                break;
            }
        }
        TEST_ASSERT(plasticObjId != 0u, "kMaterials scene must contain a kPlastic sphere");

        const uint32_t wA = 64u;
        const uint32_t hA = 64u;
        SppmParitySuite suite;
        TEST_ASSERT(runSppmSuite(matSc, cam, wA, hA, 16u, 8u, 24576u, 0.12f, false, &suite),
                    "Part A kMaterials renders produced non-finite values or inactive OptiX");
        TEST_ASSERT(suite.ptMeanLum > 0.10f, "Part A kMaterials PT render unexpectedly dark");

        RenderSettings sppmUnsplit = suite.sppmRgb;
        sppmUnsplit.sppmGlossyThreshold = 0.05f;
        std::vector<float> unsplitCw =
            RenderResourceLinear(suite.integ, suite.resCw, cam, sppmUnsplit, 8u);
        TEST_ASSERT(!unsplitCw.empty(), "Part A unsplit SPPM produced non-finite values");

        plSplitCw =
            MeasureObjectMask(suite.sppmCw, suite.ptRgb, suite.objectId, plasticObjId, wA, hA);
        plUnsplitCw =
            MeasureObjectMask(unsplitCw, suite.ptRgb, suite.objectId, plasticObjId, wA, hA);
        ObjectMaskMetrics plSplitOx =
            MeasureObjectMask(suite.sppmOx, suite.ptRgb, suite.objectId, plasticObjId, wA, hA);
        ObjectMaskMetrics plSplitSpecCw =
            MeasureObjectMask(suite.sppmSpecCw, suite.ptSpec, suite.objectId, plasticObjId, wA, hA);
        ObjectMaskMetrics plSplitSpecOx =
            MeasureObjectMask(suite.sppmSpecOx, suite.ptSpec, suite.objectId, plasticObjId, wA, hA);

        TEST_ASSERT(plSplitCw.count >= 200u && plSplitCw.interior >= 150u,
                    "Part A blue kPlastic sphere mask unexpectedly small");
        TEST_ASSERT(relDiff(plSplitCw.meanLum, plSplitCw.refMeanLum) < 0.10f &&
                        relDiff(plSplitSpecCw.meanLum, plSplitSpecCw.refMeanLum) < 0.10f,
                    "Part A kPlastic SPPM mean luminance must match PT within < 10%");
        TEST_ASSERT(plSplitCw.lapRms < plUnsplitCw.lapRms * 0.72f &&
                        plSplitCw.rgbRmse < plUnsplitCw.rgbRmse * 0.90f,
                    "Part A roughness-split SPPM must reduce coat-speckle lapRms and RMSE vs "
                    "unsplit SPPM (momonga-7t9)");
        TEST_ASSERT(plSplitCw.lapRms < 0.09f && plSplitSpecCw.lapRms < 0.09f,
                    "Part A kPlastic SPPM spatial speckle exceeded bound");

        partAOxRel = relDiff(suite.sppmOxMeanLum, suite.sppmCwMeanLum);
        partASpecOxRel = relDiff(suite.sppmSpecOxMeanLum, suite.sppmSpecCwMeanLum);
        TEST_ASSERT(partAOxRel < 0.02f && partASpecOxRel < 0.02f &&
                        relDiff(plSplitOx.meanLum, plSplitCw.meanLum) < 0.02f &&
                        relDiff(plSplitSpecOx.meanLum, plSplitSpecCw.meanLum) < 0.02f,
                    "Part A kMaterials SPPM CWBVH8 vs OptiX parity failed");
        TEST_ASSERT(relDiff(plSplitSpecCw.meanLum, plSplitCw.meanLum) < 0.10f,
                    "Part A kPlastic SPPM RGB vs Spectral parity failed");
    }

    float partBPrinErr = 0.0f;
    float partBTransGain = 0.0f;
    float partBCtrGain = 0.0f;
    float partBOxRel = 0.0f;
    {
        SceneData sc{};
        sc.name = "wave_a5_sppm_mixed_std";
        sc.enableSky = false;

        uint32_t idWall = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.55f, 0.55f, 0.55f), 0.25f));
        GpuMaterial mPrin = MakePrincipledMaterial(Vec3f(0.45f, 0.52f, 0.62f), 0.0f, 0.55f);
        mPrin.clearcoat = 0.85f;
        mPrin.clearcoatRoughness = 0.08f;
        mPrin.sheenColor = Vec3f(0.85f, 0.35f, 0.65f);
        mPrin.sheenRoughness = 0.40f;
        mPrin.iridescence = 0.75f;
        mPrin.iridescenceIor = 1.35f;
        mPrin.iridescenceThicknessNm = 420.0f;
        GpuMaterialExt extPrin{};
        InitDefaultMaterialExt(&extPrin);
        extPrin.coatColor = Vec3f(0.95f, 0.90f, 1.0f);
        extPrin.coatDarkening = 0.50f;
        uint32_t idPrin = sc.AddMaterial(mPrin, &extPrin);

        uint32_t idGlass =
            sc.AddMaterial(MakeGlassMaterial(Vec3f(0.98f, 0.99f, 1.0f), 1.52f, 0.0f));
        uint32_t idTrans = sc.AddMaterial(
            MakeTranslucentMaterial(Vec3f(0.02f, 0.02f, 0.02f), Vec3f(0.90f, 0.80f, 0.55f)));
        uint32_t idEmit = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.0f)));

        constexpr uint32_t kObjPrinFloor = 10u;
        constexpr uint32_t kObjPrinBlock = 11u;
        constexpr uint32_t kObjGlass = 12u;
        constexpr uint32_t kObjTrans = 13u;
        constexpr uint32_t kObjWall = 14u;

        addClosedRoom(sc, 1.6f, 2.2f, 2.4f, -2.2f, idPrin, kObjPrinFloor, idWall, kObjWall);

        AddQuad(sc, Point3f(-0.75f, 2.18f, -0.35f), Point3f(0.75f, 2.18f, -0.35f),
                Point3f(0.75f, 2.18f, 0.85f), Point3f(-0.75f, 2.18f, 0.85f), idEmit,
                Vec3f(14.0f, 13.5f, 13.0f));

        {
            const size_t start = sc.mesh.shading.size();
            AddBox(sc, Point3f(-1.10f, 0.01f, -0.55f), Point3f(-0.30f, 0.45f, 0.15f),
                   Point3f(-0.70f, 0.01f, -0.20f), 15.0f, idPrin);
            for (size_t i = start; i < sc.mesh.shading.size(); ++i) {
                sc.mesh.shading[i].objectId = kObjPrinBlock;
            }
        }
        AddSphereWithObjectId(sc, Point3f(-0.70f, 0.78f, -0.20f), 0.32f, idGlass, kObjGlass, 28,
                              14);

        AddQuadWithObjectId(sc, Point3f(0.10f, 0.15f, -0.25f), Point3f(1.25f, 0.15f, -0.25f),
                            Point3f(1.25f, 1.35f, -0.25f), Point3f(0.10f, 1.35f, -0.25f), idTrans,
                            kObjTrans);
        AddSphereWithObjectId(sc, Point3f(0.68f, 0.75f, -0.95f), 0.34f, idGlass, kObjGlass, 28, 14);
        GpuPunctualLight backPt{};
        backPt.type = static_cast<uint32_t>(PunctualLightType::kPoint);
        backPt.position = Point3f(0.68f, 0.80f, -1.75f);
        backPt.colorIntensity = Vec3f(28.0f, 27.0f, 25.0f);
        sc.punctualLights.push_back(backPt);

        CameraParams cam{};
        cam.position = Point3f(0.0f, 1.05f, 2.05f);
        cam.lookAt = Point3f(0.0f, 0.65f, -0.25f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 46.0f;

        const uint32_t wB = 48u;
        const uint32_t hB = 48u;
        SppmParitySuite suite;
        TEST_ASSERT(runSppmSuite(sc, cam, wB, hB, 12u, 8u, 24576u, 0.06f, true, &suite),
                    "Part B renders produced non-finite values or inactive OptiX");

        for (uint32_t objId : {kObjPrinBlock, kObjPrinFloor}) {
            ObjectMaskMetrics cw =
                MeasureObjectMask(suite.sppmCw, suite.ptRgb, suite.objectId, objId, wB, hB);
            ObjectMaskMetrics ox =
                MeasureObjectMask(suite.sppmOx, suite.ptRgb, suite.objectId, objId, wB, hB);
            ObjectMaskMetrics scw =
                MeasureObjectMask(suite.sppmSpecCw, suite.ptSpec, suite.objectId, objId, wB, hB);
            ObjectMaskMetrics sox =
                MeasureObjectMask(suite.sppmSpecOx, suite.ptSpec, suite.objectId, objId, wB, hB);

            const uint32_t minPx = (objId == kObjPrinBlock) ? 150u : 250u;
            TEST_ASSERT(cw.count >= minPx, "Part B kPrincipled object mask unexpectedly small");
            if (objId == kObjPrinFloor) {
                ObjectMaskMetrics ind =
                    MeasureObjectMask(suite.sppmCwInd, {}, suite.objectId, objId, wB, hB);
                TEST_ASSERT(ind.meanLum > 0.10,
                            "Part B kPrincipled floor SPPM indirect photon contribution missing");
            }

            const float errRgb = relDiff(cw.meanLum, cw.refMeanLum);
            const float errSpec = relDiff(scw.meanLum, scw.refMeanLum);
            partBPrinErr = std::max(partBPrinErr, errRgb);
            TEST_ASSERT(
                errRgb < 0.15f && errSpec < 0.15f,
                "Part B kPrincipled (coat+sheen+iridescence) SPPM vs PT luminosity parity failed");
            TEST_ASSERT(relDiff(ox.meanLum, cw.meanLum) < 0.02f &&
                            relDiff(sox.meanLum, scw.meanLum) < 0.02f,
                        "Part B kPrincipled CWBVH8 vs OptiX parity failed");
            TEST_ASSERT(relDiff(scw.meanLum, cw.meanLum) < 0.10f,
                        "Part B kPrincipled RGB vs Spectral parity failed");
        }

        ObjectMaskMetrics transPt =
            MeasureObjectMask(suite.ptRgb, {}, suite.objectId, kObjTrans, wB, hB);
        ObjectMaskMetrics transCw =
            MeasureObjectMask(suite.sppmCw, suite.ptRgb, suite.objectId, kObjTrans, wB, hB);
        ObjectMaskMetrics transIndCw =
            MeasureObjectMask(suite.sppmCwInd, {}, suite.objectId, kObjTrans, wB, hB);
        ObjectMaskMetrics transOx =
            MeasureObjectMask(suite.sppmOx, suite.ptRgb, suite.objectId, kObjTrans, wB, hB);
        ObjectMaskMetrics transSpecCw =
            MeasureObjectMask(suite.sppmSpecCw, suite.ptSpec, suite.objectId, kObjTrans, wB, hB);
        ObjectMaskMetrics transSpecIndCw =
            MeasureObjectMask(suite.sppmSpecCwInd, {}, suite.objectId, kObjTrans, wB, hB);
        ObjectMaskMetrics transSpecOx =
            MeasureObjectMask(suite.sppmSpecOx, suite.ptSpec, suite.objectId, kObjTrans, wB, hB);

        TEST_ASSERT(transCw.count >= 250u, "Part B kTranslucent mask unexpectedly small");

        const Point3f backCausticPt(0.68f, 0.72f, -0.25f);
        const float ptCtrLum =
            Luminance(SampleProjectedWorldRgb(suite.ptRgb, wB, hB, cam, backCausticPt, 2));
        const float sppmCtrLum =
            Luminance(SampleProjectedWorldRgb(suite.sppmCw, wB, hB, cam, backCausticPt, 2));
        const float sppmIndCtrLum =
            Luminance(SampleProjectedWorldRgb(suite.sppmCwInd, wB, hB, cam, backCausticPt, 2));
        const float ptSpecCtrLum =
            Luminance(SampleProjectedWorldRgb(suite.ptSpec, wB, hB, cam, backCausticPt, 2));
        const float sppmSpecCtrLum =
            Luminance(SampleProjectedWorldRgb(suite.sppmSpecCw, wB, hB, cam, backCausticPt, 2));
        const float sppmSpecIndCtrLum =
            Luminance(SampleProjectedWorldRgb(suite.sppmSpecCwInd, wB, hB, cam, backCausticPt, 2));

        partBTransGain = static_cast<float>(transCw.meanLum / std::max(1e-4, transCw.refMeanLum));
        partBCtrGain = sppmCtrLum / std::max(1e-4f, ptCtrLum);
        TEST_ASSERT(transIndCw.meanLum > 3.5 && transSpecIndCw.meanLum > 3.5,
                    "Part B kTranslucent back-side SPPM indirect splats unexpectedly weak");
        TEST_ASSERT(
            partBTransGain > 1.5f && transCw.peakLum > transPt.peakLum * 10.0f &&
                partBCtrGain > 6.0f && sppmIndCtrLum > ptCtrLum * 6.0f &&
                sppmSpecCtrLum > ptSpecCtrLum * 6.0f && sppmSpecIndCtrLum > ptSpecCtrLum * 6.0f,
            "Part B kTranslucent failed to accumulate transmitted back-side caustic splats");

        partBOxRel = std::max(relDiff(suite.sppmOxMeanLum, suite.sppmCwMeanLum),
                              relDiff(suite.sppmSpecOxMeanLum, suite.sppmSpecCwMeanLum));
        TEST_ASSERT(partBOxRel < 0.02f && relDiff(transOx.meanLum, transCw.meanLum) < 0.02f &&
                        relDiff(transSpecOx.meanLum, transSpecCw.meanLum) < 0.02f,
                    "Part B CWBVH8 vs OptiX parity failed");
        TEST_ASSERT(relDiff(suite.sppmSpecCwMeanLum, suite.sppmCwMeanLum) < 0.08f &&
                        relDiff(transSpecCw.meanLum, transCw.meanLum) < 0.08f,
                    "Part B RGB vs Spectral parity failed");
    }

    float partCMaxPtRel = 0.0f;
    float partCMaxOxRel = 0.0f;
    float partCMaxSpecRel = 0.0f;
    {
        SceneData sc{};
        sc.name = "wave_a5_sppm_special";
        sc.enableSky = false;

        uint32_t idWall = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.55f, 0.55f, 0.55f), 0.25f));
        uint32_t idEmit = sc.AddMaterial(MakeMatteMaterial(Vec3f(0.0f)));
        uint32_t idSss = sc.AddMaterial(MakeSubsurfaceMaterial(
            Vec3f(0.85f, 0.42f, 0.32f), Vec3f(0.015f, 0.010f, 0.008f), 1.35f, 0.0f));
        uint32_t idHair = sc.AddMaterial(MakeHairMaterial(0.32f, 0.45f, 0.25f, 0.28f, 1.55f));
        uint32_t idLayBot =
            sc.AddMaterial(MakePlasticMaterial(Vec3f(0.22f, 0.65f, 0.42f), Vec3f(0.6f), 0.28f));
        uint32_t idLayered = sc.AddMaterial(MakeLayeredMaterial(idLayBot, 1.5f, 0.08f, 0.05f));

        const uint32_t kObjSss = idSss + 1u;
        const uint32_t kObjHair = idHair + 1u;
        const uint32_t kObjLayered = idLayered + 1u;
        constexpr uint32_t kObjWall = 100u;

        addClosedRoom(sc, 2.0f, 2.2f, 2.8f, -1.6f, idWall, kObjWall, idWall, kObjWall);

        AddQuad(sc, Point3f(-1.3f, 2.18f, -0.6f), Point3f(1.3f, 2.18f, -0.6f),
                Point3f(1.3f, 2.18f, 1.4f), Point3f(-1.3f, 2.18f, 1.4f), idEmit,
                Vec3f(9.0f, 8.8f, 8.5f));

        AddSphereWithObjectId(sc, Point3f(-0.85f, 0.42f, 0.0f), 0.38f, idSss, kObjSss, 32, 16);

        for (int k = 0; k < 12; ++k) {
            float t = static_cast<float>(k) / 11.0f;
            float x = -0.28f + t * 0.56f;
            float bend = (t - 0.5f) * 0.16f;
            GpuCurve c{};
            c.p0 = Point3f(x, 0.05f, 0.04f);
            c.w0 = 0.050f;
            c.p1 = Point3f(x + bend * 0.5f, 0.35f, 0.10f);
            c.w1 = 0.040f;
            c.p2 = Point3f(x + bend * 0.9f, 0.65f, -0.04f);
            c.matId = idHair;
            c.p3 = Point3f(x + bend * 1.1f, 0.95f, 0.04f);
            c.flags = PackCurveFlags(CurveBasis::kBezier, CurveType::kCylinder);
            sc.curves.push_back(c);
        }

        AddSphereWithObjectId(sc, Point3f(0.85f, 0.42f, 0.0f), 0.38f, idLayered, kObjLayered, 32,
                              16);

        CameraParams cam{};
        cam.position = Point3f(0.0f, 0.80f, 2.45f);
        cam.lookAt = Point3f(0.0f, 0.50f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);
        cam.vfovDeg = 46.0f;

        const uint32_t wC = 48u;
        const uint32_t hC = 48u;
        SppmParitySuite suite;
        TEST_ASSERT(runSppmSuite(sc, cam, wC, hC, 12u, 8u, 16384u, 0.06f, true, &suite),
                    "Part C special closure renders produced non-finite values or inactive OptiX");
        TEST_ASSERT(relDiff(suite.sppmOxMeanLum, suite.sppmCwMeanLum) < 0.02f &&
                        relDiff(suite.sppmSpecOxMeanLum, suite.sppmSpecCwMeanLum) < 0.02f,
                    "Part C whole-image CWBVH8 vs OptiX parity failed");

        const uint32_t specialObjs[3] = {kObjSss, kObjHair, kObjLayered};
        for (uint32_t objId : specialObjs) {
            ObjectMaskMetrics mCw =
                MeasureObjectMask(suite.sppmCw, suite.ptRgb, suite.objectId, objId, wC, hC);
            ObjectMaskMetrics mInd =
                MeasureObjectMask(suite.sppmCwInd, {}, suite.objectId, objId, wC, hC);
            ObjectMaskMetrics mOx =
                MeasureObjectMask(suite.sppmOx, suite.ptRgb, suite.objectId, objId, wC, hC);
            ObjectMaskMetrics mSpecCw =
                MeasureObjectMask(suite.sppmSpecCw, suite.ptSpec, suite.objectId, objId, wC, hC);
            ObjectMaskMetrics mSpecOx =
                MeasureObjectMask(suite.sppmSpecOx, suite.ptSpec, suite.objectId, objId, wC, hC);

            const float ptRelRgb = relDiff(mCw.meanLum, mCw.refMeanLum);
            const float ptRelSpec = relDiff(mSpecCw.meanLum, mSpecCw.refMeanLum);
            const float oxRelRgb = relDiff(mOx.meanLum, mCw.meanLum);
            const float oxRelSpec = relDiff(mSpecOx.meanLum, mSpecCw.meanLum);
            const float specRel = relDiff(mSpecCw.meanLum, mCw.meanLum);

            partCMaxPtRel = std::max({partCMaxPtRel, ptRelRgb, ptRelSpec});
            partCMaxOxRel = std::max({partCMaxOxRel, oxRelRgb, oxRelSpec});
            partCMaxSpecRel = std::max(partCMaxSpecRel, specRel);

            TEST_ASSERT(mCw.count >= 100u && mCw.meanLum > 0.25 && mSpecCw.meanLum > 0.25 &&
                            mInd.meanLum > 0.04,
                        "Part C special closure mask missing or dark");
            TEST_ASSERT(ptRelRgb < 0.12f && ptRelSpec < 0.12f,
                        "Part C special closure SPPM vs PT mean luminance parity failed");
            TEST_ASSERT(oxRelRgb < 0.03f && oxRelSpec < 0.03f,
                        "Part C special closure CWBVH8 vs OptiX parity failed");
            TEST_ASSERT(specRel < 0.08f, "Part C special closure RGB vs Spectral parity failed");
        }
    }

    std::printf("[PASS] TestWaveA5SppmClosureGpuOracle "
                "(partA[split=%.4f unsplit=%.4f lap=%.4f->%.4f ox=%.2f%%/%.2f%%] "
                "partB[prinErr=%.2f%% transGain=%.2fx ctrGain=%.1fx ox=%.2f%%] "
                "partC[maxPtErr=%.2f%% maxOx=%.2f%% maxSpec=%.2f%%])\n",
                plSplitCw.meanLum, plUnsplitCw.meanLum, plUnsplitCw.lapRms, plSplitCw.lapRms,
                partAOxRel * 100.0f, partASpecOxRel * 100.0f, partBPrinErr * 100.0f, partBTransGain,
                partBCtrGain, partBOxRel * 100.0f, partCMaxPtRel * 100.0f, partCMaxOxRel * 100.0f,
                partCMaxSpecRel * 100.0f);
    return true;
}

} // namespace pbrt_tests
