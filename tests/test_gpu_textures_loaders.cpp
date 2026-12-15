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
#include "denoise/optix_denoiser.hpp"
#include "display/image_io.hpp"
#include "gpu/caustics_sms.cuh"
#include "gpu/path_guiding.cuh"
#include "gpu/restir_gi.cuh"
#include "gpu/wavefront_integrator.hpp"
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

#include <lightusd-next.hh>
#include <writer/usdc-writer.hh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace pbrt_tests {

using namespace pbrt;

bool TestP32TextureFilteringToksvigUdimOracle() {
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "OptiX support is required for TestP32TextureFilteringToksvigUdimOracle");
#else
    TEST_ASSERT(OptixBackend::IsAvailable(),
                "OptiX runtime must be available for TestP32TextureFilteringToksvigUdimOracle");

    CameraParams camFront;
    camFront.position = Point3f(0.0f, 0.0f, 4.0f);
    camFront.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    camFront.up = Vec3f(0.0f, 1.0f, 0.0f);
    camFront.vfovDeg = 45.0f;

    {
        auto makeWrapTex = [](TextureWrap wu, TextureWrap wv) -> HostTexture {
            HostTexture t;
            t.width = 2u;
            t.height = 2u;
            t.wrap = wu;
            t.wrapV = wv;
            t.filter = TextureFilter::kPoint;
            t.isSRGB = false;
            t.rgba8 = {
                255u, 0u, 0u, 255u, 0u, 255u, 0u, 255u, 0u, 0u, 255u, 255u, 255u, 255u, 0u, 255u,
            };
            return t;
        };

        SceneData sdWrap;
        sdWrap.enableSky = true;
        sdWrap.skyIntensity = 1.0f;
        sdWrap.textures.push_back(makeWrapTex(TextureWrap::kMirror, TextureWrap::kRepeat));
        sdWrap.textures.push_back(makeWrapTex(TextureWrap::kRepeat, TextureWrap::kRepeat));
        sdWrap.textures.push_back(makeWrapTex(TextureWrap::kRepeat, TextureWrap::kMirror));
        sdWrap.textures.push_back(makeWrapTex(TextureWrap::kMirror, TextureWrap::kMirror));
        for (uint32_t m = 0u; m < 4u; ++m) {
            GpuMaterial mat = MakeMatteMaterial(Vec3f(1.0f, 1.0f, 1.0f));
            mat.albedoTexId = static_cast<int32_t>(m);
            sdWrap.materials.push_back(mat);
        }
        AddUvQuadZ(sdWrap, -4.8f, -0.5f, -2.8f, 0.5f, 0.0f, 1.1f, 1.1f, 1.4f, 1.4f, 0u);
        AddUvQuadZ(sdWrap, -2.2f, -0.5f, -0.2f, 0.5f, 0.0f, 1.1f, 1.1f, 1.4f, 1.4f, 1u);
        AddUvQuadZ(sdWrap, 0.2f, -0.5f, 2.2f, 0.5f, 0.0f, 1.1f, 1.1f, 1.4f, 1.4f, 2u);
        AddUvQuadZ(sdWrap, 2.8f, -0.5f, 4.8f, 0.5f, 0.0f, 1.1f, 1.1f, 1.4f, 1.4f, 3u);

        CameraParams camWide = camFront;
        camWide.position = Point3f(0.0f, 0.0f, 5.0f);
        GpuAovRenderResult outWrap;
        RenderSceneAovs(sdWrap, camWide, RayTraceBackend::kCWBVH8, 64u, 16u, 2u, &outWrap);

        const Vec3f c0 = PixelRgb(outWrap.albedo, 64u, 17u, 8u);
        const Vec3f c1 = PixelRgb(outWrap.albedo, 64u, 27u, 8u);
        const Vec3f c2 = PixelRgb(outWrap.albedo, 64u, 36u, 8u);
        const Vec3f c3 = PixelRgb(outWrap.albedo, 64u, 46u, 8u);
        TEST_ASSERT(c0.x < 0.02f && c0.y > 0.95f && c0.z < 0.02f,
                    "kMirror/kRepeat quad failed to select Green");
        TEST_ASSERT(c1.x > 0.95f && c1.y < 0.02f && c1.z < 0.02f,
                    "kRepeat/kRepeat quad failed to select Red");
        TEST_ASSERT(c2.x < 0.02f && c2.y < 0.02f && c2.z > 0.95f,
                    "kRepeat/kMirror quad failed to select Blue");
        TEST_ASSERT(c3.x > 0.95f && c3.y > 0.95f && c3.z < 0.02f,
                    "kMirror/kMirror quad failed to select Yellow");

        SceneData sdFilt;
        sdFilt.enableSky = true;
        sdFilt.skyIntensity = 1.0f;
        HostTexture tPoint;
        tPoint.width = 2u;
        tPoint.height = 1u;
        tPoint.wrap = TextureWrap::kClamp;
        tPoint.filter = TextureFilter::kPoint;
        tPoint.isSRGB = false;
        tPoint.rgba8 = {0u, 0u, 0u, 255u, 255u, 255u, 255u, 255u};
        HostTexture tLinear = tPoint;
        tLinear.filter = TextureFilter::kLinear;
        sdFilt.textures = {tPoint, tLinear};

        GpuMaterial mPt = MakeMatteMaterial(Vec3f(1.0f));
        mPt.albedoTexId = 0;
        GpuMaterial mLin = MakeMatteMaterial(Vec3f(1.0f));
        mLin.albedoTexId = 1;
        sdFilt.materials = {mPt, mLin};
        AddUvQuadZ(sdFilt, -3.2f, -0.6f, -0.4f, 0.6f, 0.0f, 0.1f, 0.0f, 0.9f, 1.0f, 0u);
        AddUvQuadZ(sdFilt, 0.4f, -0.6f, 3.2f, 0.6f, 0.0f, 0.1f, 0.0f, 0.9f, 1.0f, 1u);

        GpuAovRenderResult outFilt;
        RenderSceneAovs(sdFilt, camWide, RayTraceBackend::kCWBVH8, 64u, 16u, 1u, &outFilt);
        uint32_t ptBlack = 0u;
        uint32_t ptWhite = 0u;
        uint32_t ptMid = 0u;
        for (uint32_t px = 21u; px <= 29u; ++px) {
            float v = PixelRgb(outFilt.albedo, 64u, px, 8u).x;
            if (v < 0.02f) {
                ++ptBlack;
            } else if (v > 0.98f) {
                ++ptWhite;
            } else {
                ++ptMid;
            }
        }
        uint32_t linMid = 0u;
        float prevLin = -1.0f;
        bool monotonic = true;
        for (uint32_t px = 34u; px <= 42u; ++px) {
            float v = PixelRgb(outFilt.albedo, 64u, px, 8u).x;
            if (v > 0.10f && v < 0.90f) ++linMid;
            if (prevLin >= 0.0f && v + 1e-4f < prevLin) monotonic = false;
            prevLin = v;
        }
        TEST_ASSERT(ptBlack >= 3u && ptWhite >= 3u && ptMid == 0u,
                    "kPoint filtering produced blended texels or missed step transition");
        TEST_ASSERT(linMid >= 4u && monotonic,
                    "kLinear filtering did not produce monotonic linear gradient");
    }

    {
        HostTexture tAlphaBase;
        tAlphaBase.width = 64u;
        tAlphaBase.height = 64u;
        tAlphaBase.wrap = TextureWrap::kRepeat;
        tAlphaBase.filter = TextureFilter::kLinear;
        tAlphaBase.isSRGB = false;
        tAlphaBase.rgba8.resize(64u * 64u * 4u, 0u);
        for (uint32_t y = 0u; y < 64u; ++y) {
            for (uint32_t x = 0u; x < 64u; ++x) {
                size_t idx = (static_cast<size_t>(y) * 64u + x) * 4u;
                if ((x & 1u) == 0u) {
                    tAlphaBase.rgba8[idx + 0u] = 255u;
                    tAlphaBase.rgba8[idx + 1u] = 255u;
                    tAlphaBase.rgba8[idx + 2u] = 255u;
                    tAlphaBase.rgba8[idx + 3u] = 255u;
                }
            }
        }
        HostTexture tStd = tAlphaBase;
        tStd.mipMode = TextureMipMode::kStandard;
        HostTexture tPremult = tAlphaBase;
        tPremult.mipMode = TextureMipMode::kPremultipliedAlpha;

        SceneData sdPrem;
        sdPrem.enableSky = true;
        sdPrem.skyIntensity = 1.0f;
        sdPrem.textures = {tStd, tPremult};

        GpuMaterial mStd = MakeMatteMaterial(Vec3f(1.0f));
        mStd.albedoTexId = 0;
        mStd.flags |= kMatFlagAlphaMask;
        mStd.alphaCutoff = 0.25f;
        GpuMaterial mPre = mStd;
        mPre.albedoTexId = 1;
        sdPrem.materials = {mStd, mPre};

        AddUvQuadZ(sdPrem, -2.0f, -0.6f, -0.5f, 0.6f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0u);
        AddUvQuadZ(sdPrem, 0.5f, -0.6f, 2.0f, 0.6f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1u);

        CameraParams camDist = camFront;
        camDist.position = Point3f(0.0f, 0.0f, 5.0f);
        GpuAovRenderResult outPrem;
        RenderSceneAovs(sdPrem, camDist, RayTraceBackend::kCWBVH8, 32u, 16u, 2u, &outPrem);

        const float albStd = PixelRgb(outPrem.albedo, 32u, 11u, 8u).x;
        const float albPre = PixelRgb(outPrem.albedo, 32u, 20u, 8u).x;
        TEST_ASSERT(albStd > 0.38f && albStd < 0.62f,
                    "Standard alpha mip did not average down toward 0.5 as expected");
        TEST_ASSERT(albPre > 0.94f,
                    "Premultiplied-alpha mipmap suffered dark edge bleed from transparent black");
    }

    {
        HostTexture tNormBase;
        tNormBase.width = 64u;
        tNormBase.height = 64u;
        tNormBase.wrap = TextureWrap::kRepeat;
        tNormBase.filter = TextureFilter::kLinear;
        tNormBase.isSRGB = false;
        tNormBase.rgba8.resize(64u * 64u * 4u, 255u);
        const Vec3f nA = Normalize(Vec3f(0.5f, 0.0f, 0.8660254f));
        const Vec3f nB = Normalize(Vec3f(-0.5f, 0.0f, 0.8660254f));
        auto toU8 = [](float x) -> uint8_t {
            return static_cast<uint8_t>(std::lround(Clamp(x * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f));
        };
        for (uint32_t y = 0u; y < 64u; ++y) {
            for (uint32_t x = 0u; x < 64u; ++x) {
                size_t idx = (static_cast<size_t>(y) * 64u + x) * 4u;
                const Vec3f& n = ((x & 1u) == 0u) ? nA : nB;
                tNormBase.rgba8[idx + 0u] = toU8(n.x);
                tNormBase.rgba8[idx + 1u] = toU8(n.y);
                tNormBase.rgba8[idx + 2u] = toU8(n.z);
                tNormBase.rgba8[idx + 3u] = 64u;
            }
        }
        HostTexture tNormStd = tNormBase;
        tNormStd.mipMode = TextureMipMode::kStandard;
        HostTexture tNormTok = tNormBase;
        tNormTok.mipMode = TextureMipMode::kNormalToksvig;

        SceneData sdClose;
        sdClose.enableSky = true;
        sdClose.skyIntensity = 1.0f;
        sdClose.textures.push_back(tNormTok);
        GpuMaterial mTok = MakePrincipledMaterial(Vec3f(0.8f, 0.8f, 0.8f), 0.0f, 0.20f);
        mTok.normalTexId = 0;
        mTok.normalScale = 1.0f;
        sdClose.materials.push_back(mTok);
        AddUvQuadZ(sdClose, -1.6f, -1.6f, 1.6f, 1.6f, 0.0f, 0.48f, 0.48f, 0.52f, 0.52f, 0u);

        CameraParams camClose = camFront;
        camClose.position = Point3f(0.0f, 0.0f, 2.0f);
        GpuAovRenderResult outClose;
        RenderSceneAovs(sdClose, camClose, RayTraceBackend::kCWBVH8, 32u, 32u, 2u, &outClose);
        const float closeRough = outClose.roughness[16u * 32u + 16u];
        TEST_ASSERT(std::fabs(closeRough - 0.20f) < 0.03f,
                    "Toksvig mip 0 failed to preserve base roughness");

        SceneData sdDist;
        sdDist.enableSky = false;
        sdDist.textures = {tNormStd, tNormTok};
        GpuMaterial mStd = MakePrincipledMaterial(Vec3f(0.9f, 0.9f, 0.9f), 1.0f, 0.20f);
        mStd.normalTexId = 0;
        mStd.normalScale = 1.0f;
        GpuMaterial mTokD = mStd;
        mTokD.normalTexId = 1;
        GpuMaterial mLight = MakeMatteMaterial(Vec3f(0.0f));
        mLight.flags |= kMatFlagHasExt;
        GpuMaterialExt extDef{};
        InitDefaultMaterialExt(&extDef);
        GpuMaterialExt extLight = extDef;
        extLight.emissionColor = Vec3f(20.0f, 20.0f, 20.0f);
        extLight.emissionScale = 1.0f;
        sdDist.materials = {mStd, mTokD, mLight};
        sdDist.materialExt = {extDef, extDef, extLight};

        AddUvQuadZ(sdDist, -2.0f, -0.6f, -0.4f, 0.6f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0u);
        AddUvQuadZ(sdDist, 0.4f, -0.6f, 2.0f, 0.6f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1u);
        AddQuad(sdDist, Point3f(-2.5f, -0.35f, 6.5f), Point3f(-2.5f, 0.35f, 6.5f),
                Point3f(2.5f, 0.35f, 6.5f), Point3f(2.5f, -0.35f, 6.5f), 2u);
        RefreshSceneAreaLights(&sdDist);

        CameraParams camDist = camFront;
        camDist.position = Point3f(0.0f, 0.0f, 5.5f);
        GpuAovRenderResult outTok;
        RenderSceneAovs(sdDist, camDist, RayTraceBackend::kCWBVH8, 32u, 16u, 8u, &outTok);

        const float rStd = outTok.roughness[8u * 32u + 11u];
        const float rTok = outTok.roughness[8u * 32u + 20u];
        const float lumStd = Luminance(PixelRgb(outTok.color, 32u, 11u, 8u));
        const float lumTok = Luminance(PixelRgb(outTok.color, 32u, 20u, 8u));
        TEST_ASSERT(std::fabs(rStd - 0.20f) < 0.03f,
                    "Non-Toksvig normal map unexpectedly altered roughness");
        TEST_ASSERT(rTok > 0.55f && rTok > rStd + 0.30f,
                    "Toksvig normal map mip failed to increase linearRoughness AOV");
        TEST_ASSERT(std::fabs(lumTok - lumStd) > 0.05f,
                    "Toksvig roughness increase did not alter specular reflection radiance");
    }

    {
        auto writeU32 = [](std::vector<uint8_t>* dst, uint32_t v) {
            for (int i = 0; i < 4; ++i)
                dst->push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
        };
        auto makeDx10Dds = [&](uint32_t dxgiFmt, uint32_t w, uint32_t h, uint32_t mipCount,
                               const std::vector<uint8_t>& payload) -> std::vector<uint8_t> {
            std::vector<uint8_t> dds;
            dds.reserve(148u + payload.size());
            writeU32(&dds, 0x20534444u);
            writeU32(&dds, 124u);
            writeU32(&dds, 0x00021007u);
            writeU32(&dds, h);
            writeU32(&dds, w);
            writeU32(&dds, 0u);
            writeU32(&dds, 0u);
            writeU32(&dds, mipCount);
            for (int i = 0; i < 11; ++i)
                writeU32(&dds, 0u);
            writeU32(&dds, 32u);
            writeU32(&dds, 0x00000004u);
            writeU32(&dds, 0x30315844u);
            for (int i = 0; i < 5; ++i)
                writeU32(&dds, 0u);
            writeU32(&dds, 0x00401008u);
            for (int i = 0; i < 4; ++i)
                writeU32(&dds, 0u);
            writeU32(&dds, dxgiFmt);
            writeU32(&dds, 3u);
            writeU32(&dds, 0u);
            writeU32(&dds, 1u);
            writeU32(&dds, 0u);
            dds.insert(dds.end(), payload.begin(), payload.end());
            return dds;
        };
        auto writeBlkBits = [](uint8_t* blk, uint32_t bitPos, uint32_t count, uint32_t val) {
            for (uint32_t i = 0u; i < count; ++i) {
                if (((val >> i) & 1u) != 0u) {
                    const uint32_t pos = bitPos + i;
                    blk[pos >> 3u] = static_cast<uint8_t>(blk[pos >> 3u] | (1u << (pos & 7u)));
                }
            }
        };

        uint8_t bc7Blk[16]{};
        writeBlkBits(bc7Blk, 0u, 7u, 0x40u);
        writeBlkBits(bc7Blk, 7u, 7u, 100u);
        writeBlkBits(bc7Blk, 14u, 7u, 100u);
        writeBlkBits(bc7Blk, 21u, 7u, 25u);
        writeBlkBits(bc7Blk, 28u, 7u, 25u);
        writeBlkBits(bc7Blk, 35u, 7u, 64u);
        writeBlkBits(bc7Blk, 42u, 7u, 64u);
        writeBlkBits(bc7Blk, 49u, 7u, 127u);
        writeBlkBits(bc7Blk, 56u, 7u, 127u);
        std::vector<uint8_t> bc7Pay;
        for (int b = 0; b < 23; ++b)
            bc7Pay.insert(bc7Pay.end(), bc7Blk, bc7Blk + 16);
        std::vector<uint8_t> bc7Dds = makeDx10Dds(98u, 16u, 16u, 5u, bc7Pay);
        HostTexture bc7Tex;
        TEST_ASSERT(LoadDdsFromMemory(bc7Dds.data(), bc7Dds.size(), false, &bc7Tex) &&
                        bc7Tex.bcMips.size() == 5u && bc7Tex.bcMips[4].width == 1u &&
                        bc7Tex.bcMips[4].height == 1u,
                    "BC7 16x16 full 5-mip chain DDS decode failed");
        bc7Tex.filter = TextureFilter::kPoint;

        SceneData sdBc7;
        sdBc7.enableSky = true;
        sdBc7.skyIntensity = 1.0f;
        sdBc7.textures.push_back(bc7Tex);
        GpuMaterial mBc7 = MakeMatteMaterial(Vec3f(1.0f));
        mBc7.albedoTexId = 0;
        sdBc7.materials.push_back(mBc7);
        AddUvQuadZ(sdBc7, -1.5f, -1.5f, 1.5f, 1.5f, 0.0f, 0.1f, 0.1f, 0.9f, 0.9f, 0u);

        CameraParams camNear = camFront;
        camNear.position = Point3f(0.0f, 0.0f, 2.0f);
        GpuAovRenderResult outBc7;
        RenderSceneAovs(sdBc7, camNear, RayTraceBackend::kCWBVH8, 16u, 16u, 1u, &outBc7);
        TEST_ASSERT(outBc7.texVramBytes == 368u, "BC7 16x16->1x1 mipmap TextureVramBytes mismatch");
        const Vec3f albBc7 = PixelRgb(outBc7.albedo, 16u, 8u, 8u);
        TEST_ASSERT(std::fabs(albBc7.x - 200.0f / 255.0f) < 0.02f &&
                        std::fabs(albBc7.y - 50.0f / 255.0f) < 0.02f &&
                        std::fabs(albBc7.z - 128.0f / 255.0f) < 0.02f,
                    "BC7 GPU albedo mismatch vs decoded block");

        std::vector<uint8_t> bc5sPay(16u, 0u);
        bc5sPay[0] = static_cast<uint8_t>(static_cast<int8_t>(-64));
        bc5sPay[1] = static_cast<uint8_t>(static_cast<int8_t>(-64));
        bc5sPay[8] = static_cast<uint8_t>(static_cast<int8_t>(63));
        bc5sPay[9] = static_cast<uint8_t>(static_cast<int8_t>(63));
        std::vector<uint8_t> bc5sDds = makeDx10Dds(84u, 4u, 4u, 1u, bc5sPay);
        HostTexture bc5sTex;
        TEST_ASSERT(LoadDdsFromMemory(bc5sDds.data(), bc5sDds.size(), false, &bc5sTex) &&
                        bc5sTex.bcFormat == CompressedTexFormat::kBC5S,
                    "BC5S DDS decode failed");
        std::vector<HostTexture> cpuBc5Vec = {bc5sTex};
        const Vec4f cpuSigned = SampleSceneTextureBilinear(cpuBc5Vec, 0, Vec2f(0.5f, 0.5f));
        const float expectedZ =
            std::sqrt(std::max(0.0f, 1.0f - cpuSigned.x * cpuSigned.x - cpuSigned.y * cpuSigned.y));
        const Vec3f expectedN = Normalize(Vec3f(cpuSigned.x, cpuSigned.y, expectedZ));

        SceneData sdBc5s;
        sdBc5s.enableSky = true;
        sdBc5s.skyIntensity = 1.0f;
        sdBc5s.textures.push_back(bc5sTex);
        GpuMaterial mBc5s = MakeMatteMaterial(Vec3f(0.75f, 0.75f, 0.75f));
        mBc5s.normalTexId = 0;
        mBc5s.normalScale = 1.0f;
        mBc5s.flags |= kMatFlagNormalTwoChannel;
        sdBc5s.materials.push_back(mBc5s);
        AddUvQuadZ(sdBc5s, -1.5f, -1.5f, 1.5f, 1.5f, 0.0f, 0.1f, 0.9f, 0.9f, 0.1f, 0u);

        GpuAovRenderResult outBc5s;
        RenderSceneAovs(sdBc5s, camNear, RayTraceBackend::kCWBVH8, 16u, 16u, 1u, &outBc5s);
        const Vec3f gpuN = PixelRgb(outBc5s.normal, 16u, 8u, 8u);
        TEST_ASSERT(std::fabs(gpuN.x - expectedN.x) < 0.03f &&
                        std::fabs(gpuN.y - expectedN.y) < 0.03f &&
                        std::fabs(gpuN.z - expectedN.z) < 0.03f,
                    "BC5S signed normal GPU decoding mismatch vs CPU");

        std::vector<uint8_t> bc6NegPay(16u, 0u);
        writeBlkBits(bc6NegPay.data(), 0u, 5u, 0x03u);
        const uint32_t negEnc = static_cast<uint32_t>(-240) & 0x3FFu;
        writeBlkBits(bc6NegPay.data(), 5u, 10u, negEnc);
        writeBlkBits(bc6NegPay.data(), 35u, 10u, negEnc);
        std::vector<uint8_t> bc6NegDds = makeDx10Dds(96u, 4u, 4u, 1u, bc6NegPay);
        HostTexture bc6NegTex;
        TEST_ASSERT(LoadDdsFromMemory(bc6NegDds.data(), bc6NegDds.size(), false, &bc6NegTex) &&
                        bc6NegTex.bcFormat == CompressedTexFormat::kBC6H_SF16 && bc6NegTex.isHDR,
                    "BC6H_SF16 negative channel DDS load failed");
        bc6NegTex.EnsureRgbaLinear();
        TEST_ASSERT(!bc6NegTex.rgbaLinear.empty() && bc6NegTex.rgbaLinear[0] < -0.5f,
                    "BC6H_SF16 negative channel CPU decode failed");

        std::vector<uint8_t> bc6HdrPay(16u, 0u);
        writeBlkBits(bc6HdrPay.data(), 0u, 5u, 0x03u);
        writeBlkBits(bc6HdrPay.data(), 5u, 10u, 264u);
        writeBlkBits(bc6HdrPay.data(), 15u, 10u, 0u);
        writeBlkBits(bc6HdrPay.data(), 25u, 10u, 240u);
        writeBlkBits(bc6HdrPay.data(), 35u, 10u, 264u);
        writeBlkBits(bc6HdrPay.data(), 45u, 10u, 0u);
        writeBlkBits(bc6HdrPay.data(), 55u, 10u, 240u);
        std::vector<uint8_t> bc6HdrDds = makeDx10Dds(96u, 4u, 4u, 1u, bc6HdrPay);
        HostTexture bc6HdrTex;
        TEST_ASSERT(LoadDdsFromMemory(bc6HdrDds.data(), bc6HdrDds.size(), false, &bc6HdrTex) &&
                        bc6HdrTex.bcFormat == CompressedTexFormat::kBC6H_SF16 && bc6HdrTex.isHDR,
                    "BC6H_SF16 HDR DDS load failed");
        HostTexture bc6Cpu = bc6HdrTex;
        bc6Cpu.EnsureRgbaLinear();
        TEST_ASSERT(bc6Cpu.rgbaLinear.size() >= 4u, "BC6H_SF16 EnsureRgbaLinear failed");
        const Vec3f cpuHdr(bc6Cpu.rgbaLinear[0], bc6Cpu.rgbaLinear[1], bc6Cpu.rgbaLinear[2]);
        TEST_ASSERT(cpuHdr.x > 1.8f && cpuHdr.z > 0.5f,
                    "BC6H_SF16 CPU decode did not produce HDR values");

        SceneData sdBc6;
        sdBc6.enableSky = false;
        sdBc6.textures.push_back(bc6HdrTex);
        GpuMaterial mBc6 = MakeMatteMaterial(Vec3f(0.0f));
        mBc6.emissiveTexId = 0;
        mBc6.flags |= kMatFlagHasExt;
        GpuMaterialExt extDef{};
        InitDefaultMaterialExt(&extDef);
        GpuMaterialExt extEm = extDef;
        extEm.emissionColor = Vec3f(1.0f, 1.0f, 1.0f);
        extEm.emissionScale = 1.0f;
        sdBc6.materials.push_back(mBc6);
        sdBc6.materialExt.push_back(extEm);
        AddUvQuadZ(sdBc6, -1.5f, -1.5f, 1.5f, 1.5f, 0.0f, 0.1f, 0.1f, 0.9f, 0.9f, 0u,
                   Vec3f(1.0f, 1.0f, 1.0f));
        RefreshSceneAreaLights(&sdBc6);

        GpuAovRenderResult outBc6;
        RenderSceneAovs(sdBc6, camNear, RayTraceBackend::kCWBVH8, 16u, 16u, 1u, &outBc6);
        const Vec3f gpuHdr = PixelRgb(outBc6.color, 16u, 8u, 8u);
        TEST_ASSERT(std::fabs(gpuHdr.x - cpuHdr.x) < 0.05f &&
                        std::fabs(gpuHdr.y - cpuHdr.y) < 0.05f &&
                        std::fabs(gpuHdr.z - cpuHdr.z) < 0.05f,
                    "BC6H_SF16 HDR GPU emission mismatch vs CPU");
    }

    {
        const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
        const std::string tile1001 = (tmpDir / "p32_udim_1001.png").string();
        const std::string tile1002 = (tmpDir / "p32_udim_1002.png").string();
        const std::string tile1011 = (tmpDir / "p32_udim_1011.png").string();
        const std::string tile1012 = (tmpDir / "p32_udim_1012.png").string();
        const std::string udimPattern = (tmpDir / "p32_udim_<UDIM>.png").string();
        TempFileGuard g1001(tile1001);
        TempFileGuard g1002(tile1002);
        TempFileGuard g1011(tile1011);
        TempFileGuard g1012(tile1012);

        auto writeSolidTile = [](const std::string& p, uint8_t r, uint8_t g, uint8_t b,
                                 bool topHalfCutout) {
            std::vector<uint8_t> px(8u * 8u * 4u, 255u);
            for (uint32_t y = 0u; y < 8u; ++y) {
                for (uint32_t x = 0u; x < 8u; ++x) {
                    size_t i = (static_cast<size_t>(y) * 8u + x) * 4u;
                    px[i + 0u] = r;
                    px[i + 1u] = g;
                    px[i + 2u] = b;
                    px[i + 3u] = (topHalfCutout && y >= 4u) ? 0u : 255u;
                }
            }
            return SavePNG(p, 8u, 8u, px.data());
        };
        TEST_ASSERT(writeSolidTile(tile1001, 230u, 30u, 30u, false) &&
                        writeSolidTile(tile1002, 30u, 230u, 30u, false) &&
                        writeSolidTile(tile1011, 30u, 30u, 230u, false) &&
                        writeSolidTile(tile1012, 230u, 230u, 30u, true),
                    "Failed to write synthetic UDIM tile PNGs");

        SceneData sdUdim;
        sdUdim.enableSky = true;
        sdUdim.skyIntensity = 1.0f;
        const int32_t udimTexId = LoadUdimTextureFromPattern(
            udimPattern, false, &sdUdim.textures, TextureWrap::kClamp, TextureWrap::kSameAsU,
            TextureFilter::kPoint, TextureMipMode::kStandard);
        TEST_ASSERT(udimTexId >= 0 && sdUdim.textures[udimTexId].udim.Active() &&
                        sdUdim.textures[udimTexId].udim.uCount == 2u &&
                        sdUdim.textures[udimTexId].udim.vCount == 2u,
                    "LoadUdimTextureFromPattern failed for 2x2 tiles");

        const Vec4f s1001 =
            SampleSceneTextureBilinear(sdUdim.textures, udimTexId, Vec2f(0.5f, 0.5f));
        const Vec4f s1002 =
            SampleSceneTextureBilinear(sdUdim.textures, udimTexId, Vec2f(1.5f, 0.5f));
        const Vec4f s1011 =
            SampleSceneTextureBilinear(sdUdim.textures, udimTexId, Vec2f(0.5f, 1.5f));
        const Vec4f s1012Cut =
            SampleSceneTextureBilinear(sdUdim.textures, udimTexId, Vec2f(1.5f, 1.85f));
        TEST_ASSERT(s1001.x > 0.8f && s1002.y > 0.8f && s1011.z > 0.8f && s1012Cut.w < 0.1f,
                    "SampleSceneTextureBilinear UDIM lookup mismatch");

        GpuMaterial mUdim = MakeMatteMaterial(Vec3f(1.0f));
        mUdim.albedoTexId = udimTexId;
        mUdim.flags |= kMatFlagAlphaMask;
        mUdim.alphaCutoff = 0.5f;
        GpuMaterial mBack = MakeMatteMaterial(Vec3f(0.15f, 0.85f, 0.85f));
        sdUdim.materials = {mUdim, mBack};
        AddUvQuadZ(sdUdim, -1.2f, -1.2f, 1.2f, 1.2f, 0.0f, 0.1f, 0.1f, 1.9f, 1.9f, 0u);
        AddUvQuadZ(sdUdim, -2.5f, -2.5f, 2.5f, 2.5f, -0.5f, 0.0f, 0.0f, 1.0f, 1.0f, 1u);

        CameraParams camUdim = camFront;
        camUdim.position = Point3f(0.0f, 0.0f, 3.6f);
        GpuAovRenderResult outCw;
        GpuAovRenderResult outOx;
        RenderSceneAovs(sdUdim, camUdim, RayTraceBackend::kCWBVH8, 32u, 32u, 2u, &outCw);
        RenderSceneAovs(sdUdim, camUdim, RayTraceBackend::kOptiX, 32u, 32u, 2u, &outOx);

        const float udimRmse = ComputeImageRmse(outCw.color, outOx.color);
        const float udimSsim = ComputeImageSsim(outCw.color, outOx.color);
        TEST_ASSERT(udimRmse < 0.005f && udimSsim > 0.999f,
                    "UDIM + UDIM alpha cutout CWBVH8 vs OptiX parity failed");

        bool sawRed = false;
        bool sawGreen = false;
        bool sawBlue = false;
        bool sawCyanCutout = false;
        for (uint32_t py = 6u; py < 26u; ++py) {
            for (uint32_t px = 6u; px < 26u; ++px) {
                const Vec3f a = PixelRgb(outCw.albedo, 32u, px, py);
                if (a.x > 0.8f && a.y < 0.2f && a.z < 0.2f) sawRed = true;
                if (a.y > 0.8f && a.x < 0.2f && a.z < 0.2f) sawGreen = true;
                if (a.z > 0.8f && a.x < 0.2f && a.y < 0.2f) sawBlue = true;
                if (a.x < 0.25f && a.y > 0.75f && a.z > 0.75f) sawCyanCutout = true;
            }
        }
        TEST_ASSERT(sawRed && sawGreen && sawBlue && sawCyanCutout,
                    "UDIM render missed expected tile colors or alpha cutout backdrop");

        const std::string disp1001 = (tmpDir / "p32_disp_1001.png").string();
        const std::string disp1002 = (tmpDir / "p32_disp_1002.png").string();
        const std::string disp1011 = (tmpDir / "p32_disp_1011.png").string();
        const std::string disp1012 = (tmpDir / "p32_disp_1012.png").string();
        const std::string dispPat = (tmpDir / "p32_disp_<UDIM>.png").string();
        TempFileGuard d1(disp1001);
        TempFileGuard d2(disp1002);
        TempFileGuard d3(disp1011);
        TempFileGuard d4(disp1012);
        TEST_ASSERT(writeSolidTile(disp1001, 26u, 26u, 26u, false) &&
                        writeSolidTile(disp1002, 77u, 77u, 77u, false) &&
                        writeSolidTile(disp1011, 153u, 153u, 153u, false) &&
                        writeSolidTile(disp1012, 230u, 230u, 230u, false),
                    "Failed to write UDIM displacement tiles");
        std::vector<HostTexture> dispTexs;
        const int32_t dispId = LoadUdimTextureFromPattern(dispPat, false, &dispTexs);
        TEST_ASSERT(dispId >= 0, "Failed to load UDIM displacement pattern");
        SceneData dispSd;
        dispSd.materials.push_back(MakeMatteMaterial(Vec3f(0.5f)));
        auto pushDispTri = [&](const Vec2f& uvCenter) {
            const Normal3f ny(0.0f, 1.0f, 0.0f);
            AddTriangle(dispSd, Point3f(uvCenter.x, 0.0f, uvCenter.y),
                        Point3f(uvCenter.x + 0.1f, 0.0f, uvCenter.y),
                        Point3f(uvCenter.x, 0.0f, uvCenter.y + 0.1f), ny, ny, ny, uvCenter,
                        uvCenter, uvCenter, 0u);
        };
        pushDispTri(Vec2f(0.5f, 0.5f));
        pushDispTri(Vec2f(1.5f, 0.5f));
        pushDispTri(Vec2f(0.5f, 1.5f));
        pushDispTri(Vec2f(1.5f, 1.5f));
        DisplacementOptions dopts{};
        dopts.scale = 1.0f;
        dopts.midlevel = 0.0f;
        dopts.recomputeNormals = false;
        DisplaceMesh(&dispSd.mesh, dispTexs[dispId], dopts, &dispTexs);
        TEST_ASSERT(dispSd.mesh.geom[0].v0.y < dispSd.mesh.geom[1].v0.y &&
                        dispSd.mesh.geom[1].v0.y < dispSd.mesh.geom[2].v0.y &&
                        dispSd.mesh.geom[2].v0.y < dispSd.mesh.geom[3].v0.y,
                    "DisplaceMesh UDIM tile heights out of expected monotonic order");

        const std::string gltfBin = (tmpDir / "p32_test.bin").string();
        const std::string gltfPath = (tmpDir / "p32_test.gltf").string();
        TempFileGuard gBin(gltfBin);
        TempFileGuard gGltf(gltfPath);
        {
            std::vector<uint8_t> binBytes(68u, 0u);
            const float pos[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
            const float uv[6] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
            const uint16_t idx[3] = {0u, 1u, 2u};
            std::memcpy(binBytes.data(), pos, sizeof(pos));
            std::memcpy(binBytes.data() + 36u, uv, sizeof(uv));
            std::memcpy(binBytes.data() + 60u, idx, sizeof(idx));
            std::ofstream bf(gltfBin, std::ios::binary);
            bf.write(reinterpret_cast<const char*>(binBytes.data()),
                     static_cast<std::streamsize>(binBytes.size()));

            std::string json;
            json += "{\n";
            json += "  \"asset\": {\"version\": \"2.0\"},\n";
            json += "  \"buffers\": [{\"uri\": \"p32_test.bin\", \"byteLength\": 68}],\n";
            json += "  \"bufferViews\": [\n";
            json += "    {\"buffer\": 0, \"byteOffset\": 0, \"byteLength\": 36},\n";
            json += "    {\"buffer\": 0, \"byteOffset\": 36, \"byteLength\": 24},\n";
            json += "    {\"buffer\": 0, \"byteOffset\": 60, \"byteLength\": 6}\n";
            json += "  ],\n";
            json += "  \"accessors\": [\n";
            json += "    {\"bufferView\": 0, \"componentType\": 5126, \"count\": 3, \"type\": "
                    "\"VEC3\", \"min\": [0,0,0], \"max\": [1,1,0]},\n";
            json += "    {\"bufferView\": 1, \"componentType\": 5126, \"count\": 3, \"type\": "
                    "\"VEC2\"},\n";
            json += "    {\"bufferView\": 2, \"componentType\": 5123, \"count\": 3, \"type\": "
                    "\"SCALAR\"}\n";
            json += "  ],\n";
            json += "  \"samplers\": [\n";
            json += "    {\"magFilter\": 9728, \"minFilter\": 9728, \"wrapS\": 33648, \"wrapT\": "
                    "10497},\n";
            json += "    {\"magFilter\": 9729, \"minFilter\": 9987, \"wrapS\": 33071, \"wrapT\": "
                    "33648}\n";
            json += "  ],\n";
            json += "  \"images\": [\n";
            json += "    {\"uri\": \"p32_udim_1001.png\"},\n";
            json += "    {\"uri\": \"p32_udim_1002.png\"}\n";
            json += "  ],\n";
            json += "  \"textures\": [{\"sampler\": 0, \"source\": 0}, {\"sampler\": 1, "
                    "\"source\": 1}],\n";
            json += "  \"materials\": [{\n";
            json += "    \"alphaMode\": \"MASK\", \"alphaCutoff\": 0.4,\n";
            json += "    \"pbrMetallicRoughness\": {\"baseColorTexture\": {\"index\": 0}},\n";
            json += "    \"normalTexture\": {\"index\": 1}\n";
            json += "  }],\n";
            json += "  \"meshes\": [{\"primitives\": [{\"attributes\": {\"POSITION\": 0, "
                    "\"TEXCOORD_0\": 1}, \"indices\": 2, \"material\": 0}]}],\n";
            json += "  \"nodes\": [{\"mesh\": 0}],\n";
            json += "  \"scenes\": [{\"nodes\": [0]}],\n";
            json += "  \"scene\": 0\n";
            json += "}\n";
            std::ofstream gf(gltfPath, std::ios::binary);
            gf.write(json.data(), static_cast<std::streamsize>(json.size()));
        }
        SceneData gltfScene;
        TEST_ASSERT(LoadGltfScene(gltfPath, &gltfScene) && gltfScene.textures.size() == 2u,
                    "LoadGltfScene sampler/mipMode test failed to load");
        TEST_ASSERT(gltfScene.textures[0].wrap == TextureWrap::kMirror &&
                        gltfScene.textures[0].wrapV == TextureWrap::kRepeat &&
                        gltfScene.textures[0].filter == TextureFilter::kPoint &&
                        gltfScene.textures[0].mipMode == TextureMipMode::kPremultipliedAlpha,
                    "glTF baseColor alphaMode MASK sampler/mipMode mismatch");
        TEST_ASSERT(gltfScene.textures[1].wrap == TextureWrap::kClamp &&
                        gltfScene.textures[1].wrapV == TextureWrap::kMirror &&
                        gltfScene.textures[1].filter == TextureFilter::kLinear &&
                        gltfScene.textures[1].mipMode == TextureMipMode::kNormalToksvig,
                    "glTF normalTexture sampler/mipMode mismatch");

        const std::string pbrtPath = (tmpDir / "p32_udim_merge.pbrt").string();
        TempFileGuard gPbrt(pbrtPath);
        {
            std::string udimFwd = udimPattern;
            std::replace(udimFwd.begin(), udimFwd.end(), '\\', '/');
            std::string pbrtTxt;
            pbrtTxt += "WorldBegin\n";
            pbrtTxt += "Texture \"u\" \"spectrum\" \"imagemap\" \"string filename\" [\"";
            pbrtTxt += udimFwd;
            pbrtTxt += "\"]\n";
            pbrtTxt += "Material \"matte\" \"texture Kd\" \"u\"\n";
            pbrtTxt += "Shape \"trianglemesh\" \"integer indices\" [0 1 2] ";
            pbrtTxt += "\"point P\" [0 0 0 1 0 0 0 1 0] \"float st\" [0 0 2 0 0 2]\n";
            std::ofstream pf(pbrtPath, std::ios::binary);
            pf.write(pbrtTxt.data(), static_cast<std::streamsize>(pbrtTxt.size()));
        }
        SceneData targetScene;
        HostTexture dummyTex;
        dummyTex.width = 1u;
        dummyTex.height = 1u;
        dummyTex.rgba8 = {10u, 10u, 10u, 255u};
        targetScene.textures.push_back(dummyTex);
        targetScene.textures.push_back(dummyTex);
        TEST_ASSERT(AppendSceneFromFile(pbrtPath, &targetScene),
                    "AppendSceneFromFile failed on UDIM PBRT scene");
        int32_t mergedCtrlId = -1;
        for (size_t i = 2u; i < targetScene.textures.size(); ++i) {
            if (targetScene.textures[i].udim.Active()) {
                mergedCtrlId = static_cast<int32_t>(i);
                break;
            }
        }
        TEST_ASSERT(mergedCtrlId >= 2, "Merged scene did not preserve UDIM controller texture");
        for (int32_t tid : targetScene.textures[mergedCtrlId].udim.tileTexIds) {
            TEST_ASSERT(tid >= 2 && tid < static_cast<int32_t>(targetScene.textures.size()),
                        "AppendSceneFromFile did not remap udim.tileTexIds by texOffset");
        }
        const Vec4f mergedSample =
            SampleSceneTextureBilinear(targetScene.textures, mergedCtrlId, Vec2f(1.5f, 0.5f));
        TEST_ASSERT(mergedSample.y > 0.75f && mergedSample.x < 0.05f && mergedSample.z < 0.05f,
                    "Merged UDIM tile sample after texOffset remapping returned wrong tile");
    }

    std::printf("[PASS] TestP32TextureFilteringToksvigUdimOracle\n");
    return true;
#endif
}

bool TestP32ProceduralGraphGpuOracle() {
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "OptiX support is required for TestP32ProceduralGraphGpuOracle");
#else
    TEST_ASSERT(OptixBackend::IsAvailable(),
                "OptiX runtime must be available for TestP32ProceduralGraphGpuOracle");

    auto pushNode = [](SceneData& sd, const GpuProceduralNode& n) -> int32_t {
        const int32_t idx = static_cast<int32_t>(sd.proceduralNodes.size());
        sd.proceduralNodes.push_back(n);
        return idx;
    };

    CameraParams camFront;
    camFront.position = Point3f(0.0f, 0.0f, 3.6f);
    camFront.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    camFront.up = Vec3f(0.0f, 1.0f, 0.0f);
    camFront.vfovDeg = 45.0f;

    {
        SceneData sd;
        sd.enableSky = true;
        sd.skyIntensity = 1.0f;

        HostTexture nTex;
        nTex.width = 4u;
        nTex.height = 4u;
        nTex.isSRGB = false;
        nTex.wrap = TextureWrap::kRepeat;
        nTex.wrapV = TextureWrap::kRepeat;
        nTex.rgbaLinear.resize(4u * 4u * 4u);
        for (uint32_t y = 0u; y < 4u; ++y) {
            for (uint32_t x = 0u; x < 4u; ++x) {
                float sx = (x < 2u) ? 0.85f : 0.15f;
                float sy = (y < 2u) ? 0.78f : 0.22f;
                size_t idx = (static_cast<size_t>(y) * 4u + x) * 4u;
                nTex.rgbaLinear[idx + 0u] = sx;
                nTex.rgbaLinear[idx + 1u] = sy;
                nTex.rgbaLinear[idx + 2u] = 0.92f;
                nTex.rgbaLinear[idx + 3u] = 1.0f;
            }
        }
        sd.textures.push_back(nTex);

        GpuMaterial mLight = MakeMatteMaterial(Vec3f(0.0f));
        mLight.flags |= kMatFlagHasExt;
        GpuMaterialExt extLight{};
        InitDefaultMaterialExt(&extLight);
        extLight.emissionColor = Vec3f(8.0f, 8.0f, 8.0f);
        extLight.emissionScale = 1.0f;
        uint32_t lightMatId = sd.AddMaterial(mLight, &extLight);

        uint32_t backMatId = sd.AddMaterial(MakeMatteMaterial(Vec3f(0.10f, 0.85f, 0.85f)));

        GpuMaterial mHero = MakePrincipledMaterial(Vec3f(1.0f), 0.5f, 0.4f);
        mHero.flags |= kMatFlagProcedural | kMatFlagAlphaMask;
        mHero.alphaCutoff = 0.5f;
        mHero.normalScale = 0.7f;
        mHero.iridescence = 0.5f;
        mHero.iridescenceThicknessNm = 350.0f;
        uint32_t heroMatId = sd.AddMaterial(mHero);

        GpuProceduralNode coord{};
        coord.type = static_cast<uint32_t>(ProceduralNodeType::kCoord);
        int32_t nCoord = pushNode(sd, coord);

        GpuProceduralNode dw{};
        dw.type = static_cast<uint32_t>(ProceduralNodeType::kDomainWarp);
        dw.inputA = nCoord;
        dw.scale = 1.8f;
        dw.param0 = 0.35f;
        int32_t nWarp = pushNode(sd, dw);

        GpuProceduralNode fbm{};
        fbm.type = static_cast<uint32_t>(ProceduralNodeType::kFbm3D);
        fbm.inputA = nWarp;
        fbm.scale = 2.0f;
        fbm.octaves = 4u;
        int32_t nFbm = pushNode(sd, fbm);

        GpuProceduralNode vor{};
        vor.type = static_cast<uint32_t>(ProceduralNodeType::kVoronoi3D);
        vor.inputA = nWarp;
        vor.scale = 2.2f;
        vor.mode = 2u;
        vor.param1 = 1.0f;
        int32_t nVor = pushNode(sd, vor);

        GpuProceduralNode mixFV{};
        mixFV.type = static_cast<uint32_t>(ProceduralNodeType::kMix);
        mixFV.inputA = nFbm;
        mixFV.inputB = nVor;
        mixFV.param0 = 0.4f;
        int32_t nMixFV = pushNode(sd, mixFV);

        sd.proceduralRampStops = {
            GpuColorRampStop{0.0f, 0.15f, 0.25f, 0.85f},
            GpuColorRampStop{0.35f, 0.20f, 0.75f, 0.45f},
            GpuColorRampStop{0.70f, 0.90f, 0.65f, 0.15f},
            GpuColorRampStop{1.0f, 0.92f, 0.20f, 0.25f},
        };
        GpuProceduralNode ramp{};
        ramp.type = static_cast<uint32_t>(ProceduralNodeType::kColorRamp);
        ramp.inputA = nMixFV;
        ramp.rampStart = 0u;
        ramp.rampCount = 4u;
        ramp.mode = 2u;
        int32_t nRamp = pushNode(sd, ramp);

        GpuProceduralNode hsv{};
        hsv.type = static_cast<uint32_t>(ProceduralNodeType::kHsv);
        hsv.inputA = nRamp;
        hsv.offset = Vec3f(0.05f, 1.05f, 1.0f);
        hsv.param0 = 1.0f;
        int32_t nAlbedo = pushNode(sd, hsv);

        GpuProceduralNode chkR{};
        chkR.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
        chkR.scale = 2.0f;
        chkR.colorA = Vec3f(0.10f);
        chkR.colorB = Vec3f(0.85f);
        int32_t nRough = pushNode(sd, chkR);

        GpuProceduralNode chkM{};
        chkM.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
        chkM.scale = 1.5f;
        chkM.offset = Vec3f(0.4f, 0.4f, 0.0f);
        chkM.colorA = Vec3f(0.05f);
        chkM.colorB = Vec3f(0.95f);
        int32_t nMetal = pushNode(sd, chkM);

        GpuProceduralNode triN{};
        triN.type = static_cast<uint32_t>(ProceduralNodeType::kTriplanar);
        triN.mode = 2u;
        triN.texId = 0;
        triN.scale = 2.0f;
        triN.param0 = 4.0f;
        int32_t nNormal = pushNode(sd, triN);

        GpuProceduralNode gab{};
        gab.type = static_cast<uint32_t>(ProceduralNodeType::kGabor3D);
        gab.scale = 4.0f;
        gab.param0 = 2.0f;
        int32_t nBump = pushNode(sd, gab);

        GpuProceduralNode emit{};
        emit.type = static_cast<uint32_t>(ProceduralNodeType::kMix);
        emit.inputA = nMixFV;
        emit.colorA = Vec3f(0.0f);
        emit.colorB = Vec3f(0.4f, 0.25f, 0.05f);
        emit.param0 = 0.5f;
        int32_t nEmit = pushNode(sd, emit);

        GpuProceduralNode cut{};
        cut.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
        cut.mode = 1u;
        cut.scale = 1.0f;
        cut.colorA = Vec3f(0.0f);
        cut.colorB = Vec3f(1.0f);
        int32_t nOpacity = pushNode(sd, cut);

        GpuProceduralNode coat{};
        coat.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        coat.colorA = Vec3f(0.75f);
        int32_t nCoat = pushNode(sd, coat);

        GpuProceduralNode cRough{};
        cRough.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        cRough.colorA = Vec3f(0.15f);
        int32_t nCRough = pushNode(sd, cRough);

        GpuProceduralNode iridThick{};
        iridThick.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        iridThick.colorA = Vec3f(420.0f);
        int32_t nIridThick = pushNode(sd, iridThick);

        HostProceduralMaterialBinding heroBind;
        heroBind.matId = heroMatId;
        heroBind.albedoReplace = true;
        heroBind.normalIsWorldSpace = true;
        heroBind.bumpStrength = 0.35f;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] = nAlbedo;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kRoughness)] = nRough;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kMetallic)] = nMetal;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kNormal)] = nNormal;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kBump)] = nBump;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kEmission)] = nEmit;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kOpacity)] = nOpacity;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kClearcoat)] = nCoat;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kClearcoatRough)] = nCRough;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kSheen)] = nCoat;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kSheenRough)] = nCRough;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kIridescence)] = nCoat;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kIridescenceThick)] =
            nIridThick;
        heroBind.channelNode[static_cast<size_t>(ProceduralChannel::kSss)] = nCRough;
        sd.proceduralBindings.push_back(heroBind);

        AddUvQuadZ(sd, -1.2f, -1.2f, 1.2f, 1.2f, 0.0f, 0.0f, 0.0f, 2.0f, 2.0f, heroMatId);
        AddUvQuadZ(sd, -2.5f, -2.5f, 2.5f, 2.5f, -0.4f, 0.0f, 0.0f, 1.0f, 1.0f, backMatId);
        AddQuad(sd, Point3f(-1.2f, 1.8f, 1.5f), Point3f(-1.2f, 1.8f, 2.5f),
                Point3f(1.2f, 1.8f, 2.5f), Point3f(1.2f, 1.8f, 1.5f), lightMatId);
        RefreshSceneAreaLights(&sd);

        GpuAovRenderResult outCw;
        GpuAovRenderResult outOx;
        RenderSceneAovs(sd, camFront, RayTraceBackend::kCWBVH8, 32u, 32u, 4u, &outCw, false, 3);
        RenderSceneAovs(sd, camFront, RayTraceBackend::kOptiX, 32u, 32u, 4u, &outOx, false, 3);
        TEST_ASSERT(AllFiniteBuffer(outCw.color) && AllFiniteBuffer(outOx.color) &&
                        AllFiniteBuffer(outCw.albedo) && AllFiniteBuffer(outCw.normal),
                    "Multi-channel DAG produced NaN/Inf in render/AOVs");

        const float cwOxRmse = ComputeImageRmse(outCw.color, outOx.color);
        const float cwOxSsim = ComputeImageSsim(outCw.color, outOx.color);
        TEST_ASSERT(cwOxRmse < 0.005f && cwOxSsim > 0.998f,
                    "Multi-channel procedural DAG CWBVH8 vs OptiX parity failed");

        float minR = 1e9f;
        float maxR = -1e9f;
        float minM = 1e9f;
        float maxM = -1e9f;
        float maxNx = 0.0f;
        bool sawCutoutCyan = false;
        bool sawHeroAlbedo = false;
        for (uint32_t py = 6u; py < 26u; ++py) {
            for (uint32_t px = 6u; px < 26u; ++px) {
                size_t pix = static_cast<size_t>(py) * 32u + px;
                minR = std::min(minR, outCw.roughness[pix]);
                maxR = std::max(maxR, outCw.roughness[pix]);
                minM = std::min(minM, outCw.metallic[pix]);
                maxM = std::max(maxM, outCw.metallic[pix]);
                Vec3f nAov = PixelRgb(outCw.normal, 32u, px, py);
                maxNx = std::max(maxNx, std::fabs(nAov.x));
                Vec3f alb = PixelRgb(outCw.albedo, 32u, px, py);
                if (alb.x < 0.2f && alb.y > 0.7f && alb.z > 0.7f) {
                    sawCutoutCyan = true;
                } else if (alb.x > 0.25f || alb.z > 0.35f) {
                    sawHeroAlbedo = true;
                }
            }
        }
        TEST_ASSERT((maxR - minR) > 0.35f && (maxM - minM) > 0.35f && maxNx > 0.05f &&
                        sawCutoutCyan && sawHeroAlbedo,
                    "AOVs did not reflect procedural roughness/metallic/normal/albedo/cutout");

        GpuAovRenderResult outHeroSpecCw, outHeroSpecOx;
        RenderSceneAovs(sd, camFront, RayTraceBackend::kCWBVH8, 24u, 24u, 4u, &outHeroSpecCw, true,
                        3);
        RenderSceneAovs(sd, camFront, RayTraceBackend::kOptiX, 24u, 24u, 4u, &outHeroSpecOx, true,
                        3);
        TEST_ASSERT(AllFiniteBuffer(outHeroSpecCw.color) && AllFiniteBuffer(outHeroSpecOx.color),
                    "Hero DAG spectral render produced NaN/Inf");
        TEST_ASSERT(ComputeImageRmse(outHeroSpecCw.color, outHeroSpecOx.color) < 0.005f &&
                        ComputeImageSsim(outHeroSpecCw.color, outHeroSpecOx.color) > 0.998f,
                    "Hero DAG Spectral CWBVH8 vs OptiX parity failed");

        SceneData sdSpec = sd;
        sdSpec.materials[heroMatId].flags &= ~kMatFlagAlphaMask;
        sdSpec.materials[heroMatId].iridescence = 0.0f;
        sdSpec.proceduralBindings[0]
            .channelNode[static_cast<size_t>(ProceduralChannel::kClearcoat)] = -1;
        sdSpec.proceduralBindings[0]
            .channelNode[static_cast<size_t>(ProceduralChannel::kIridescence)] = -1;
        GpuAovRenderResult outRgb, outSpecCw;
        RenderSceneAovs(sdSpec, camFront, RayTraceBackend::kCWBVH8, 24u, 24u, 16u, &outRgb, false,
                        2);
        RenderSceneAovs(sdSpec, camFront, RayTraceBackend::kCWBVH8, 24u, 24u, 16u, &outSpecCw, true,
                        2);
        TEST_ASSERT(AllFiniteBuffer(outSpecCw.color),
                    "Spectral procedural render produced NaN/Inf");
        const float rgbSpecRmse = ComputeImageRmse(outRgb.color, outSpecCw.color);
        const float rgbSpecSsim = ComputeImageSsim(outRgb.color, outSpecCw.color);
        TEST_ASSERT(rgbSpecRmse < 0.06f && rgbSpecSsim > 0.98f,
                    "RGB vs Spectral procedural render parity failed");
    }

    {
        auto buildInstancedScene = [](const Mat4f& xf) -> SceneData {
            SceneData sd;
            sd.enableSky = true;
            sd.skyIntensity = 1.0f;
            GpuMaterial mat = MakeMatteMaterial(Vec3f(1.0f));
            mat.flags |= kMatFlagProcedural;
            uint32_t matId = sd.AddMaterial(mat);
            GpuProceduralNode chk{};
            chk.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
            chk.coordSpace = 0u;
            chk.scale = 2.5f;
            chk.colorA = Vec3f(0.15f, 0.25f, 0.85f);
            chk.colorB = Vec3f(0.90f, 0.70f, 0.15f);
            sd.proceduralNodes.push_back(chk);
            HostProceduralMaterialBinding b;
            b.matId = matId;
            b.albedoReplace = true;
            b.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] = 0;
            sd.proceduralBindings.push_back(b);

            SceneData tmp;
            tmp.materials = sd.materials;
            AddUvQuadZ(tmp, -1.0f, -1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, matId);
            sd.blasMeshes.push_back(std::move(tmp.mesh));
            sd.instances.push_back(HostInstanceDesc{0u, xf});
            return sd;
        };

        SceneData sdA = buildInstancedScene(Mat4f::Identity());
        CameraParams camA = camFront;
        camA.position = Point3f(0.0f, 0.0f, 3.0f);
        camA.lookAt = Point3f(0.0f, 0.0f, 0.0f);

        Mat4f xfB = Mat4f::Translate(Vec3f(5.0f, -2.5f, 4.0f)) *
                    Mat4f::Rotate(90.0f, Vec3f(0.0f, 1.0f, 0.0f));
        SceneData sdB = buildInstancedScene(xfB);
        CameraParams camB = camFront;
        camB.position = Point3f(8.0f, -2.5f, 4.0f);
        camB.lookAt = Point3f(5.0f, -2.5f, 4.0f);

        GpuAovRenderResult outA_cw, outB_cw, outB_ox;
        RenderSceneAovs(sdA, camA, RayTraceBackend::kCWBVH8, 24u, 24u, 2u, &outA_cw);
        RenderSceneAovs(sdB, camB, RayTraceBackend::kCWBVH8, 24u, 24u, 2u, &outB_cw);
        RenderSceneAovs(sdB, camB, RayTraceBackend::kOptiX, 24u, 24u, 2u, &outB_ox);

        const float prefDiff = ComputeImageRmse(outA_cw.albedo, outB_cw.albedo);
        const float prefOxDiff = ComputeImageRmse(outB_cw.albedo, outB_ox.albedo);
        TEST_ASSERT(prefDiff < 1e-4f && prefOxDiff < 1e-4f,
                    "Instanced object-space Pref procedural albedo drifted under transform");
    }

    {
        SceneData aoSd;
        aoSd.enableSky = true;
        aoSd.skyIntensity = 1.0f;
        GpuMaterial mAo = MakeMatteMaterial(Vec3f(1.0f));
        mAo.flags |= kMatFlagProcedural;
        uint32_t mId = aoSd.AddMaterial(mAo);
        GpuProceduralNode aoNode{};
        aoNode.type = static_cast<uint32_t>(ProceduralNodeType::kAmbientOcclusion);
        aoNode.param0 = 2.5f;
        aoNode.param1 = 1.2f;
        aoNode.colorA = Vec3f(0.05f);
        aoNode.colorB = Vec3f(0.95f);
        aoSd.proceduralNodes.push_back(aoNode);
        HostProceduralMaterialBinding b;
        b.matId = mId;
        b.albedoReplace = true;
        b.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] = 0;
        aoSd.proceduralBindings.push_back(b);

        AddQuad(aoSd, Point3f(-2.0f, 0.0f, -1.5f), Point3f(-2.0f, 0.0f, 1.5f),
                Point3f(-1.2f, 0.0f, 1.5f), Point3f(-1.2f, 0.0f, -1.5f), mId);
        AddQuad(aoSd, Point3f(-1.2f, 0.0f, -1.5f), Point3f(-1.2f, 0.0f, 1.5f),
                Point3f(3.0f, 0.0f, 1.5f), Point3f(3.0f, 0.0f, -1.5f), mId);
        AddQuad(aoSd, Point3f(-2.0f, 0.0f, -4.0f), Point3f(-2.0f, 4.0f, -4.0f),
                Point3f(-2.0f, 4.0f, 4.0f), Point3f(-2.0f, 0.0f, 4.0f), mId);

        CameraParams camAo;
        camAo.position = Point3f(0.2f, 2.8f, 3.2f);
        camAo.lookAt = Point3f(-0.2f, 0.2f, 0.0f);
        camAo.up = Vec3f(0.0f, 1.0f, 0.0f);
        camAo.vfovDeg = 50.0f;

        GpuAovRenderResult aoCw, aoOx;
        RenderSceneAovs(aoSd, camAo, RayTraceBackend::kCWBVH8, 32u, 24u, 2u, &aoCw);
        RenderSceneAovs(aoSd, camAo, RayTraceBackend::kOptiX, 32u, 24u, 2u, &aoOx);

        const float aoRmse = ComputeImageRmse(aoCw.color, aoOx.color);
        const float aoSsim = ComputeImageSsim(aoCw.color, aoOx.color);
        TEST_ASSERT(aoRmse < 0.005f && aoSsim > 0.998f,
                    "Embree-baked kAmbientOcclusion CWBVH8 vs OptiX parity failed");
        float cornerLum = PixelRgb(aoCw.albedo, 32u, 8u, 15u).x;
        float openLum = PixelRgb(aoCw.albedo, 32u, 26u, 15u).x;
        TEST_ASSERT(
            cornerLum < 0.75f && openLum > cornerLum + 0.12f,
            "kAmbientOcclusion AOV failed to darken interior corner relative to open floor");
    }

    {
        SceneData wideSd;
        wideSd.enableSky = true;
        wideSd.skyIntensity = 1.0f;
        GpuMaterial wMat = MakeMatteMaterial(Vec3f(1.0f));
        wMat.flags |= kMatFlagProcedural;
        uint32_t matId = wideSd.AddMaterial(wMat);

        std::vector<int32_t> chain(10);
        const Vec3f stepC(0.01f, 0.008f, 0.006f);
        GpuProceduralNode s0{};
        s0.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        s0.colorA = stepC;
        chain[0] = pushNode(wideSd, s0);
        for (size_t k = 1u; k < 10u; ++k) {
            GpuProceduralNode sk{};
            sk.type = static_cast<uint32_t>(ProceduralNodeType::kMath);
            sk.inputA = chain[k - 1u];
            sk.colorB = stepC;
            sk.mode = 0u;
            chain[k] = pushNode(wideSd, sk);
        }
        int32_t cur = chain[9];
        for (size_t k = 0u; k < 10u; ++k) {
            GpuProceduralNode rk{};
            rk.type = static_cast<uint32_t>(ProceduralNodeType::kMath);
            rk.inputA = cur;
            rk.inputB = chain[k];
            rk.mode = 0u;
            cur = pushNode(wideSd, rk);
        }
        HostProceduralMaterialBinding wb;
        wb.matId = matId;
        wb.albedoReplace = true;
        wb.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] = cur;
        wideSd.proceduralBindings.push_back(wb);
        AddUvQuadZ(wideSd, -2.0f, -2.0f, 2.0f, 2.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, matId);

        GpuAovRenderResult wCw, wOx;
        RenderSceneAovs(wideSd, camFront, RayTraceBackend::kCWBVH8, 16u, 16u, 2u, &wCw);
        RenderSceneAovs(wideSd, camFront, RayTraceBackend::kOptiX, 16u, 16u, 2u, &wOx);
        TEST_ASSERT(AllFiniteBuffer(wCw.color) && AllFiniteBuffer(wOx.color),
                    "Wide-DAG (>8 live regs) GPU render produced NaN/Inf");
        const Vec3f cPix = PixelRgb(wCw.albedo, 16u, 8u, 8u);
        const Vec3f expected = stepC * 65.0f;
        TEST_ASSERT(std::fabs(cPix.x - expected.x) < 2e-3f &&
                        std::fabs(cPix.y - expected.y) < 2e-3f &&
                        std::fabs(cPix.z - expected.z) < 2e-3f,
                    "Wide-DAG (>8 live regs) GPU scratchSlots albedo value mismatch");
        TEST_ASSERT(ComputeImageRmse(wCw.color, wOx.color) < 0.005f,
                    "Wide-DAG CWBVH8 vs OptiX parity failed");
    }

    {
        SceneData ifcSd;
        ifcSd.enableSky = false;
        GpuMaterial mLight = MakeMatteMaterial(Vec3f(0.0f));
        mLight.flags |= kMatFlagHasExt;
        GpuMaterialExt extL{};
        InitDefaultMaterialExt(&extL);
        extL.emissionColor = Vec3f(12.0f, 11.0f, 10.0f);
        extL.emissionScale = 1.0f;
        uint32_t lightId = ifcSd.AddMaterial(mLight, &extL);

        uint32_t floorId = ifcSd.AddMaterial(MakeMatteMaterial(Vec3f(0.85f)));
        uint32_t glassId =
            ifcSd.AddMaterial(MakeGlassMaterial(Vec3f(1.0f), Vec3f(1.0f), 1.0f, 0.0f, 0.0f));

        GpuMaterial mCut = MakeMatteMaterial(Vec3f(0.8f, 0.2f, 0.2f));
        mCut.flags |= kMatFlagProcedural | kMatFlagAlphaMask;
        mCut.alphaCutoff = 0.5f;
        uint32_t cutId = ifcSd.AddMaterial(mCut);
        GpuProceduralNode cutNode{};
        cutNode.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
        cutNode.mode = 1u;
        cutNode.scale = 2.0f;
        cutNode.colorA = Vec3f(0.0f);
        cutNode.colorB = Vec3f(1.0f);
        ifcSd.proceduralNodes.push_back(cutNode);
        HostProceduralMaterialBinding cb;
        cb.matId = cutId;
        cb.channelNode[static_cast<size_t>(ProceduralChannel::kOpacity)] = 0;
        ifcSd.proceduralBindings.push_back(cb);

        AddUvQuadZ(ifcSd, -2.0f, -2.0f, 2.0f, 2.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f, floorId);
        AddUvQuadZ(ifcSd, -1.2f, -1.2f, 1.2f, 1.2f, 0.5f, 0.0f, 0.0f, 1.0f, 1.0f, cutId);
        AddUvQuadZ(ifcSd, -1.8f, -1.8f, 1.8f, 1.8f, 1.2f, 0.0f, 0.0f, 1.0f, 1.0f, glassId);
        AddQuad(ifcSd, Point3f(-0.4f, -0.4f, 2.5f), Point3f(0.4f, -0.4f, 2.5f),
                Point3f(0.4f, 0.4f, 2.5f), Point3f(-0.4f, 0.4f, 2.5f), lightId);
        RefreshSceneAreaLights(&ifcSd);

        CameraParams camIfc = camFront;
        camIfc.position = Point3f(0.0f, 0.0f, 1.0f);
        camIfc.lookAt = Point3f(0.0f, 0.0f, -1.0f);
        GpuAovRenderResult ifcCw, ifcOx;
        RenderSceneAovs(ifcSd, camIfc, RayTraceBackend::kCWBVH8, 24u, 24u, 4u, &ifcCw, false, 4);
        RenderSceneAovs(ifcSd, camIfc, RayTraceBackend::kOptiX, 24u, 24u, 4u, &ifcOx, false, 4);
        const float ifcRmse = ComputeImageRmse(ifcCw.color, ifcOx.color);
        const float ifcSsim = ComputeImageSsim(ifcCw.color, ifcOx.color);
        TEST_ASSERT(AllFiniteBuffer(ifcCw.color) && ifcRmse < 0.005f && ifcSsim > 0.998f,
                    "Interface + Procedural Opacity shadow CWBVH8 vs OptiX parity failed");
    }

    {
        SceneData emZeroSd;
        emZeroSd.enableSky = false;
        GpuMaterial emMat = MakeMatteMaterial(Vec3f(0.1f));
        emMat.flags |= kMatFlagProcedural | kMatFlagHasExt;
        GpuMaterialExt emExt{};
        InitDefaultMaterialExt(&emExt);
        emExt.emissionColor = Vec3f(1.0f);
        emExt.emissionScale = 0.0f;
        uint32_t emMatId = emZeroSd.AddMaterial(emMat, &emExt);
        GpuProceduralNode emConst{};
        emConst.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        emConst.colorA = Vec3f(10.0f, 6.0f, 2.0f);
        int32_t emNode = pushNode(emZeroSd, emConst);
        HostProceduralMaterialBinding emBind;
        emBind.matId = emMatId;
        emBind.channelNode[static_cast<size_t>(ProceduralChannel::kEmission)] = emNode;
        emZeroSd.proceduralBindings.push_back(emBind);
        AddUvQuadZ(emZeroSd, -2.0f, -2.0f, 2.0f, 2.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, emMatId);

        GpuAovRenderResult emOutCw, emOutOx;
        RenderSceneAovs(emZeroSd, camFront, RayTraceBackend::kCWBVH8, 16u, 16u, 2u, &emOutCw);
        RenderSceneAovs(emZeroSd, camFront, RayTraceBackend::kOptiX, 16u, 16u, 2u, &emOutOx);
        const Vec3f emPixCw = PixelRgb(emOutCw.color, 16u, 8u, 8u);
        const Vec3f emPixOx = PixelRgb(emOutOx.color, 16u, 8u, 8u);
        TEST_ASSERT(Luminance(emPixCw) < 1e-5f && Luminance(emPixOx) < 1e-5f,
                    "emissionScale == 0.0f failed to keep procedural emission zeroed");

        SceneData mirSd;
        mirSd.enableSky = true;
        mirSd.skyIntensity = 1.0f;
        GpuMaterial mirMat = MakeMirrorMaterial(Vec3f(1.0f));
        mirMat.flags |= kMatFlagProcedural;
        uint32_t mirMatId = mirSd.AddMaterial(mirMat);
        GpuProceduralNode mirCol{};
        mirCol.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        mirCol.colorA = Vec3f(0.10f, 0.85f, 0.20f);
        int32_t mirNode = pushNode(mirSd, mirCol);
        HostProceduralMaterialBinding mirBind;
        mirBind.matId = mirMatId;
        mirBind.albedoReplace = true;
        mirBind.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] = mirNode;
        mirSd.proceduralBindings.push_back(mirBind);
        AddUvQuadZ(mirSd, -2.0f, -2.0f, 2.0f, 2.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, mirMatId);

        GpuAovRenderResult mirOutCw, mirOutOx;
        RenderSceneAovs(mirSd, camFront, RayTraceBackend::kCWBVH8, 16u, 16u, 2u, &mirOutCw);
        RenderSceneAovs(mirSd, camFront, RayTraceBackend::kOptiX, 16u, 16u, 2u, &mirOutOx);
        const Vec3f mirAlbCw = PixelRgb(mirOutCw.albedo, 16u, 8u, 8u);
        const Vec3f mirColCw = PixelRgb(mirOutCw.color, 16u, 8u, 8u);
        const Vec3f mirAlbOx = PixelRgb(mirOutOx.albedo, 16u, 8u, 8u);
        const Vec3f mirColOx = PixelRgb(mirOutOx.color, 16u, 8u, 8u);
        TEST_ASSERT(mirAlbCw.y > 0.75f && mirAlbCw.x < 0.20f && mirColCw.y > mirColCw.x * 2.5f &&
                        mirAlbOx.y > 0.75f && mirColOx.y > mirColOx.x * 2.5f,
                    "kMirror procedural albedo failed to drive reflectance and primary AOV");

        SceneData mixSd;
        mixSd.enableSky = true;
        mixSd.skyIntensity = 1.0f;

        uint32_t childRedId = mixSd.AddMaterial(MakeMatteMaterial(Vec3f(0.9f, 0.05f, 0.05f)));
        GpuMaterial childProc = MakeMatteMaterial(Vec3f(1.0f));
        childProc.flags |= kMatFlagProcedural;
        uint32_t childProcId = mixSd.AddMaterial(childProc);

        GpuMaterial mixMat = MakeMixMaterial(Vec3f(0.5f));
        GpuMaterialExt mixExt{};
        InitDefaultMaterialExt(&mixExt);
        mixExt.mixAmount = 1.0f;
        mixExt.mixMatId0 = childRedId;
        mixExt.mixMatId1 = childProcId;
        uint32_t mixMatId = mixSd.AddMaterial(mixMat, &mixExt);

        GpuProceduralNode mixAlb{};
        mixAlb.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
        mixAlb.coordSpace = 0u;
        mixAlb.scale = 1.0f;
        mixAlb.offset = Vec3f(0.0f, 0.0f, 0.5f);
        mixAlb.colorA = Vec3f(0.10f, 0.85f, 0.25f);
        mixAlb.colorB = Vec3f(0.12f, 0.35f, 0.88f);
        int32_t nMixAlb = pushNode(mixSd, mixAlb);
        GpuProceduralNode mixNorm{};
        mixNorm.type = static_cast<uint32_t>(ProceduralNodeType::kConstant);
        mixNorm.colorA = Vec3f(0.45f, 0.0f, 0.893f);
        int32_t nMixNorm = pushNode(mixSd, mixNorm);

        HostProceduralMaterialBinding mixChildBind;
        mixChildBind.matId = childProcId;
        mixChildBind.albedoReplace = true;
        mixChildBind.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] = nMixAlb;
        mixChildBind.channelNode[static_cast<size_t>(ProceduralChannel::kNormal)] = nMixNorm;
        mixSd.proceduralBindings.push_back(mixChildBind);

        SceneData mixBlasTmp;
        mixBlasTmp.materials = mixSd.materials;
        AddUvQuadZ(mixBlasTmp, -2.0f, -2.0f, 2.0f, 2.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, mixMatId);
        mixSd.blasMeshes.push_back(std::move(mixBlasTmp.mesh));
        mixSd.instances.push_back(HostInstanceDesc{0u, Mat4f::Translate(Vec3f(0.5f, 0.0f, 0.0f))});

        CameraParams camMix = camFront;
        camMix.position = Point3f(0.5f, 0.0f, 3.6f);
        camMix.lookAt = Point3f(0.5f, 0.0f, 0.0f);

        GpuAovRenderResult mixOutCw, mixOutOx;
        RenderSceneAovs(mixSd, camMix, RayTraceBackend::kCWBVH8, 16u, 16u, 2u, &mixOutCw);
        RenderSceneAovs(mixSd, camMix, RayTraceBackend::kOptiX, 16u, 16u, 2u, &mixOutOx);
        const Vec3f mixAlbLeft = PixelRgb(mixOutCw.albedo, 16u, 5u, 6u);
        const Vec3f mixAlbRight = PixelRgb(mixOutCw.albedo, 16u, 10u, 6u);
        const Vec3f mixNormCw = PixelRgb(mixOutCw.normal, 16u, 10u, 6u);
        const Vec3f mixAlbLeftOx = PixelRgb(mixOutOx.albedo, 16u, 5u, 6u);
        const Vec3f mixAlbRightOx = PixelRgb(mixOutOx.albedo, 16u, 10u, 6u);
        const Vec3f mixNormOx = PixelRgb(mixOutOx.normal, 16u, 10u, 6u);
        const float mixRmse = ComputeImageRmse(mixOutCw.color, mixOutOx.color);
        const bool mixOk =
            (mixAlbLeft.y > 0.70f && mixAlbLeft.x < 0.25f && mixAlbRight.z > 0.75f &&
             mixAlbRight.x < 0.25f && std::fabs(mixNormCw.x) > 0.25f && mixAlbLeftOx.y > 0.70f &&
             mixAlbRightOx.z > 0.75f && std::fabs(mixNormOx.x) > 0.25f && mixRmse < 0.005f);
        if (!mixOk) {
            std::printf("  [6c diag] albL=(%.3f,%.3f,%.3f) albR=(%.3f,%.3f,%.3f) "
                        "nCw=(%.3f,%.3f,%.3f) nOx=(%.3f,%.3f,%.3f) rmse=%.5f\n",
                        mixAlbLeft.x, mixAlbLeft.y, mixAlbLeft.z, mixAlbRight.x, mixAlbRight.y,
                        mixAlbRight.z, mixNormCw.x, mixNormCw.y, mixNormCw.z, mixNormOx.x,
                        mixNormOx.y, mixNormOx.z, mixRmse);
        }
        TEST_ASSERT(mixOk, "kMix -> procedural child failed to resolve procResolved/nsOct/parity");
    }

    std::printf("[PASS] TestP32ProceduralGraphGpuOracle\n");
    return true;
#endif
}

bool TestP32LoaderProceduralRenderGpuOracle() {
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "P3.2 loader procedural GPU oracle requires PBRT_HAS_OPTIX");
    return false;
#else
    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
    const std::string udim1001 = (tmpDir / "p32_gpu_l4_udim.1001.png").string();
    const std::string udim1002 = (tmpDir / "p32_gpu_l4_udim.1002.png").string();
    const std::string normPng = (tmpDir / "p32_gpu_l4_norm.png").string();
    TempFileGuard gU1(udim1001);
    TempFileGuard gU2(udim1002);
    TempFileGuard gNorm(normPng);

    TEST_ASSERT(WriteSolidRgbaPng(udim1001, 4u, 4u, 235u, 65u, 15u, 255u) &&
                    WriteSolidRgbaPng(udim1002, 4u, 4u, 15u, 70u, 235u, 255u) &&
                    WriteSolidRgbaPng(normPng, 4u, 4u, 215u, 145u, 210u, 255u),
                "SavePNG failed for P32 GPU loader test textures");

    CameraParams cam{};
    cam.position = Point3f(0.0f, 0.0f, 2.2f);
    cam.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    cam.up = Vec3f(0.0f, 1.0f, 0.0f);
    cam.vfovDeg = 55.0f;

    constexpr uint32_t kW = 48u;
    constexpr uint32_t kH = 24u;
    constexpr uint32_t kSpp = 4u;

    const std::string pbrtPath = (tmpDir / "p32_gpu_l4_pbrt.pbrt").string();
    TempFileGuard gPbrt(pbrtPath);
    {
        std::ofstream pf(pbrtPath);
        pf << "WorldBegin\n"
           << "Texture \"udim_tex\" \"spectrum\" \"imagemap\" \"string filename\" [ "
              "\"p32_gpu_l4_udim.<UDIM>.png\" ] \"string wrap\" [ \"mirror\" ] "
              "\"string filter\" [ \"point\" ]\n"
           << "Texture \"fbm_tex\" \"spectrum\" \"fbm\" \"integer octaves\" [ 3 ] "
              "\"float roughness\" [ 0.5 ]\n"
           << "Texture \"mix_alb\" \"spectrum\" \"mix\" \"texture tex1\" \"udim_tex\" "
              "\"texture tex2\" \"fbm_tex\" \"float amount\" [ 0.15 ]\n"
           << "Texture \"dots_r\" \"float\" \"dots\" \"float inside\" [ 0.1 ] "
              "\"float outside\" [ 0.85 ] \"float uscale\" [ 4.0 ] \"float vscale\" [ 2.0 ]\n"
           << "Texture \"norm_t\" \"spectrum\" \"imagemap\" \"string filename\" [ "
              "\"p32_gpu_l4_norm.png\" ]\n"
           << "Texture \"alpha_c\" \"float\" \"checkerboard\" \"integer dimension\" [ 2 ] "
              "\"float tex1\" [ 0.0 ] \"float tex2\" [ 1.0 ] \"float uscale\" [ 2.0 ] "
              "\"float vscale\" [ 1.0 ]\n"
           << "Material \"disney\" \"texture color\" \"mix_alb\" \"texture roughness\" \"dots_r\" "
              "\"float metallic\" [ 0.1 ] \"texture normalmap\" \"norm_t\" "
              "\"texture alpha\" \"alpha_c\"\n"
           << "Shape \"trianglemesh\" \"point P\" [ -1.5 -0.75 0  1.5 -0.75 0  1.5 0.75 0  -1.5 "
              "0.75 0 ] \"float st\" [ 0 0  2 0  2 1  0 1 ] \"integer indices\" [ 0 1 2  0 2 3 ]\n"
           << "Material \"matte\" \"rgb Kd\" [ 0.1 0.85 0.15 ]\n"
           << "Shape \"trianglemesh\" \"point P\" [ -3 -2 -1  3 -2 -1  3 2 -1  -3 2 -1 ] "
              "\"float st\" [ 0 0  1 0  1 1  0 1 ] \"integer indices\" [ 0 1 2  0 2 3 ]\n"
           << "AttributeBegin\n"
           << "AreaLightSource \"diffuse\" \"rgb L\" [ 18 18 18 ]\n"
           << "Material \"matte\" \"rgb Kd\" [ 0 0 0 ]\n"
           << "Shape \"trianglemesh\" \"point P\" [ -1 -1 2.6  1 -1 2.6  1 1 2.6  -1 1 2.6 ] "
              "\"integer indices\" [ 0 1 2  0 2 3 ]\n"
           << "AttributeEnd\n"
           << "WorldEnd\n";
    }

    {
        SceneData pbrtSc;
        TEST_ASSERT(LoadSceneFromFile(pbrtPath, &pbrtSc),
                    "Failed to load P32 GPU PBRT procedural scene");
        GpuAovRenderResult cw, ox;
        RenderSceneAovs(pbrtSc, cam, RayTraceBackend::kCWBVH8, kW, kH, kSpp, &cw);
        RenderSceneAovs(pbrtSc, cam, RayTraceBackend::kOptiX, kW, kH, kSpp, &ox);

        const float rmse = ComputeImageRmse(cw.color, ox.color);
        const float ssim = ComputeImageSsim(cw.color, ox.color);
        const float albRmse = ComputeImageRmse(cw.albedo, ox.albedo);
        TEST_ASSERT(AllFiniteBuffer(cw.color) && AllFiniteBuffer(cw.albedo) &&
                        AllFiniteBuffer(cw.normal) && rmse < 0.005f && ssim > 0.998f &&
                        albRmse < 0.005f,
                    "PBRT procedural/UDIM/cutout CWBVH8 vs OptiX parity failed");

        const Vec3f leftAlb = PixelRgb(cw.albedo, kW, 14u, 12u);
        const Vec3f holeAlb = PixelRgb(cw.albedo, kW, 20u, 12u);
        const Vec3f rightAlb = PixelRgb(cw.albedo, kW, 27u, 12u);
        const Vec3f solidNorm = PixelRgb(cw.normal, kW, 14u, 12u);
        TEST_ASSERT(holeAlb.y > 0.55f && holeAlb.x < 0.25f,
                    "PBRT alpha cutout hole did not reveal green backdrop");
        TEST_ASSERT(leftAlb.x > rightAlb.x + 0.25f && rightAlb.z > leftAlb.z + 0.25f,
                    "PBRT UDIM 1001 vs 1002 albedo contrast missing");
        TEST_ASSERT(std::fabs(solidNorm.x) > 0.1f,
                    "PBRT Toksvig normalmap did not perturb primary AOV normal");
    }

    const std::string mtlxPath = (tmpDir / "p32_gpu_l4_mat.mtlx").string();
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
           << "      <input name=\"octaves\" type=\"integer\" value=\"3\" />\n"
           << "    </fractal3d>\n"
           << "    <ramplr name=\"ramp\" type=\"color3\">\n"
           << "      <input name=\"texcoord\" type=\"vector2\" nodename=\"uv\" />\n"
           << "      <input name=\"valuel\" type=\"color3\" value=\"0.15, 0.2, 0.9\" />\n"
           << "      <input name=\"valuer\" type=\"color3\" value=\"0.9, 0.2, 0.15\" />\n"
           << "    </ramplr>\n"
           << "    <image name=\"udimImg\" type=\"color3\">\n"
           << "      <input name=\"file\" type=\"filename\" "
              "value=\"p32_gpu_l4_udim.&lt;UDIM&gt;.png\" />\n"
           << "      <input name=\"uaddressmode\" type=\"string\" value=\"mirror\" />\n"
           << "      <input name=\"vaddressmode\" type=\"string\" value=\"clamp\" />\n"
           << "      <input name=\"filtertype\" type=\"string\" value=\"closest\" />\n"
           << "    </image>\n"
           << "    <mix name=\"albMix\" type=\"color3\">\n"
           << "      <input name=\"fg\" type=\"color3\" nodename=\"udimImg\" />\n"
           << "      <input name=\"bg\" type=\"color3\" nodename=\"ramp\" />\n"
           << "      <input name=\"mix\" type=\"float\" value=\"0.75\" />\n"
           << "    </mix>\n"
           << "    <normalmap name=\"nrm\">\n"
           << "      <input name=\"in\" type=\"vector3\" nodename=\"nrmImg\" />\n"
           << "    </normalmap>\n"
           << "    <image name=\"nrmImg\" type=\"vector3\">\n"
           << "      <input name=\"file\" type=\"filename\" value=\"p32_gpu_l4_norm.png\" />\n"
           << "    </image>\n"
           << "    <output name=\"outAlb\" type=\"color3\" nodename=\"albMix\" />\n"
           << "    <output name=\"outRough\" type=\"float\" nodename=\"f3d\" />\n"
           << "    <output name=\"outNrm\" type=\"vector3\" nodename=\"nrm\" />\n"
           << "  </nodegraph>\n"
           << "  <open_pbr_surface name=\"Surf\" type=\"surfaceshader\">\n"
           << "    <input name=\"base_color\" type=\"color3\" nodegraph=\"NG\" output=\"outAlb\" "
              "/>\n"
           << "    <input name=\"specular_roughness\" type=\"float\" nodegraph=\"NG\" "
              "output=\"outRough\" />\n"
           << "    <input name=\"normal\" type=\"vector3\" nodegraph=\"NG\" output=\"outNrm\" />\n"
           << "  </open_pbr_surface>\n"
           << "  <displacement name=\"Disp\" type=\"displacementshader\">\n"
           << "    <input name=\"displacement\" type=\"float\" nodegraph=\"NG\" "
              "output=\"outRough\" />\n"
           << "    <input name=\"scale\" type=\"float\" value=\"0.12\" />\n"
           << "  </displacement>\n"
           << "  <surfacematerial name=\"Mat\" type=\"material\">\n"
           << "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"Surf\" />\n"
           << "    <input name=\"displacementshader\" type=\"displacementshader\" "
              "nodename=\"Disp\" />\n"
           << "  </surfacematerial>\n"
           << "</materialx>\n";
    }

    {
        SceneData mtlxSc;
        MaterialXResult mres;
        TEST_ASSERT(LoadMaterialXFile(mtlxPath, &mres), "LoadMaterialXFile failed for GPU oracle");
        const uint32_t mId = AppendMaterialXResult(&mtlxSc, mres);
        const uint32_t lightId =
            mtlxSc.AddMaterial(MakePrincipledMaterial(Vec3f(0.0f), 0.0f, 0.5f));
        AddUvQuadZ(mtlxSc, -1.5f, -0.75f, 1.5f, 0.75f, 0.0f, 0.0f, 0.0f, 2.0f, 1.0f, mId);
        DisplacementOptions dispOpts;
        dispOpts.scale = mres.displacement.scale;
        dispOpts.midlevel = mres.displacement.midlevel;
        dispOpts.recomputeNormals = true;
        DisplaceMeshProcedural(&mtlxSc.mesh, mtlxSc, dispOpts, mId);
        AddUvQuadZ(mtlxSc, -1.0f, -1.0f, 1.0f, 1.0f, 2.6f, 0.0f, 0.0f, 1.0f, 1.0f, lightId,
                   Vec3f(18.0f));
        RefreshSceneAreaLights(&mtlxSc);

        GpuAovRenderResult cw, ox;
        RenderSceneAovs(mtlxSc, cam, RayTraceBackend::kCWBVH8, kW, kH, kSpp, &cw);
        RenderSceneAovs(mtlxSc, cam, RayTraceBackend::kOptiX, kW, kH, kSpp, &ox);

        const float rmse = ComputeImageRmse(cw.color, ox.color);
        const float ssim = ComputeImageSsim(cw.color, ox.color);
        TEST_ASSERT(AllFiniteBuffer(cw.color) && rmse < 0.005f && ssim > 0.998f,
                    "MaterialX procedural/UDIM/displacement CWBVH8 vs OptiX parity failed");
        const Vec3f leftAlb = PixelRgb(cw.albedo, kW, 14u, 12u);
        const Vec3f rightAlb = PixelRgb(cw.albedo, kW, 34u, 12u);
        TEST_ASSERT(leftAlb.x > rightAlb.x + 0.15f && rightAlb.z > leftAlb.z + 0.15f,
                    "MaterialX GPU UDIM/ramp albedo contrast missing");
    }

    const std::string usdPath = (tmpDir / "p32_gpu_l4_scene.usda").string();
    TempFileGuard gUsd(usdPath);
    {
        std::ofstream uf(usdPath);
        uf << "#usda 1.0\n"
           << "def Material \"UsdMat\" {\n"
           << "    token outputs:surface.connect = </UsdMat/Surf.outputs:surface>\n"
           << "    def Shader \"Surf\" {\n"
           << "        uniform token info:id = \"UsdPreviewSurface\"\n"
           << "        color3f inputs:diffuseColor.connect = </UsdMat/MixAlb.outputs:out>\n"
           << "        float inputs:roughness.connect = </UsdMat/Fbm.outputs:out>\n"
           << "        float inputs:metallic = 0.0\n"
           << "        normal3f inputs:normal.connect = </UsdMat/NormTex.outputs:rgb>\n"
           << "        float inputs:opacity.connect = </UsdMat/CutRamp.outputs:out>\n"
           << "        float inputs:opacityThreshold = 0.5\n"
           << "    }\n"
           << "    def Shader \"PrimUV\" {\n"
           << "        uniform token info:id = \"UsdPrimvarReader_float2\"\n"
           << "    }\n"
           << "    def Shader \"XformUV\" {\n"
           << "        uniform token info:id = \"UsdTransform2d\"\n"
           << "        float2 inputs:in.connect = </UsdMat/PrimUV.outputs:result>\n"
           << "        float2 inputs:scale = (1.0, 1.0)\n"
           << "        float inputs:rotation = 0.0\n"
           << "        float2 inputs:translation = (0.0, 0.0)\n"
           << "    }\n"
           << "    def Shader \"UdimTex\" {\n"
           << "        uniform token info:id = \"UsdUVTexture\"\n"
           << "        asset inputs:file = @p32_gpu_l4_udim.<UDIM>.png@\n"
           << "        token inputs:wrapS = \"mirror\"\n"
           << "        token inputs:wrapT = \"clamp\"\n"
           << "        token inputs:filtertype = \"closest\"\n"
           << "        float2 inputs:st.connect = </UsdMat/XformUV.outputs:result>\n"
           << "    }\n"
           << "    def Shader \"NormTex\" {\n"
           << "        uniform token info:id = \"UsdUVTexture\"\n"
           << "        asset inputs:file = @p32_gpu_l4_norm.png@\n"
           << "        token inputs:sourceColorSpace = \"raw\"\n"
           << "        float4 inputs:scale = (2, 2, 2, 1)\n"
           << "        float4 inputs:bias = (-1, -1, -1, 0)\n"
           << "    }\n"
           << "    def Shader \"Fbm\" {\n"
           << "        uniform token info:id = \"ND_fractal3d_float\"\n"
           << "        int inputs:octaves = 3\n"
           << "    }\n"
           << "    def Shader \"CutRamp\" {\n"
           << "        uniform token info:id = \"ND_ramplr_float\"\n"
           << "        float inputs:valuel = 0.0\n"
           << "        float inputs:valuer = 1.0\n"
           << "    }\n"
           << "    def Shader \"MixAlb\" {\n"
           << "        uniform token info:id = \"ND_mix_color3\"\n"
           << "        color3f inputs:fg.connect = </UsdMat/UdimTex.outputs:rgb>\n"
           << "        color3f inputs:bg = (0.1, 0.1, 0.1)\n"
           << "        float inputs:mix = 0.9\n"
           << "    }\n"
           << "}\n"
           << "def Material \"BackMat\" {\n"
           << "    token outputs:surface.connect = </BackMat/S.outputs:surface>\n"
           << "    def Shader \"S\" {\n"
           << "        uniform token info:id = \"UsdPreviewSurface\"\n"
           << "        color3f inputs:diffuseColor = (0.1, 0.85, 0.15)\n"
           << "        float inputs:roughness = 0.8\n"
           << "    }\n"
           << "}\n"
           << "def Material \"MtlxMat\" {\n"
           << "    asset mtlx:sourceAsset = @p32_gpu_l4_mat.mtlx@\n"
           << "}\n"
           << "def Mesh \"FrontQuad\" {\n"
           << "    rel material:binding = </UsdMat>\n"
           << "    point3f[] points = [(-1.5, -0.75, 0), (0.6, -0.75, 0), (0.6, 0.75, 0), (-1.5, "
              "0.75, 0)]\n"
           << "    int[] faceVertexCounts = [4]\n"
           << "    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           << "    float2[] primvars:st = [(0, 0), (2, 0), (2, 1), (0, 1)]\n"
           << "}\n"
           << "def Mesh \"RightMtlxQuad\" {\n"
           << "    rel material:binding = </MtlxMat>\n"
           << "    point3f[] points = [(0.7, -0.75, 0), (1.6, -0.75, 0), (1.6, 0.75, 0), (0.7, "
              "0.75, 0)]\n"
           << "    int[] faceVertexCounts = [4]\n"
           << "    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           << "    float2[] primvars:st = [(0, 0), (2, 0), (2, 1), (0, 1)]\n"
           << "}\n"
           << "def Mesh \"BackdropQuad\" {\n"
           << "    rel material:binding = </BackMat>\n"
           << "    point3f[] points = [(-3, -2, -1), (3, -2, -1), (3, 2, -1), (-3, 2, -1)]\n"
           << "    int[] faceVertexCounts = [4]\n"
           << "    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           << "}\n"
           << "def RectLight \"KeyLight\" {\n"
           << "    float inputs:intensity = 18.0\n"
           << "    float inputs:width = 2.0\n"
           << "    float inputs:height = 2.0\n"
           << "    double3 xformOp:translate = (0, 0, 2.6)\n"
           << "    uniform token[] xformOpOrder = [\"xformOp:translate\"]\n"
           << "}\n";
    }

    {
        SceneData usdSc;
        TEST_ASSERT(LoadSceneFromFile(usdPath, &usdSc), "Failed to load P32 GPU USDA scene");
        GpuAovRenderResult cw, ox;
        RenderSceneAovs(usdSc, cam, RayTraceBackend::kCWBVH8, kW, kH, kSpp, &cw);
        RenderSceneAovs(usdSc, cam, RayTraceBackend::kOptiX, kW, kH, kSpp, &ox);

        const float rmse = ComputeImageRmse(cw.color, ox.color);
        const float ssim = ComputeImageSsim(cw.color, ox.color);
        TEST_ASSERT(AllFiniteBuffer(cw.color) && AllFiniteBuffer(cw.albedo) &&
                        AllFiniteBuffer(cw.normal) && rmse < 0.005f && ssim > 0.998f,
                    "USD procedural/UDIM/mtlx-ref CWBVH8 vs OptiX parity failed");

        const Vec3f holeAlb = PixelRgb(cw.albedo, kW, 12u, 12u);
        const Vec3f u1001Alb = PixelRgb(cw.albedo, kW, 18u, 12u);
        const Vec3f u1002Alb = PixelRgb(cw.albedo, kW, 26u, 12u);
        const Vec3f mtlxAlb = PixelRgb(cw.albedo, kW, 37u, 12u);
        const Vec3f usdNorm = PixelRgb(cw.normal, kW, 20u, 12u);
        TEST_ASSERT(holeAlb.y > 0.55f && holeAlb.x < 0.25f,
                    "USD ND_ramplr opacity cutout did not reveal green backdrop");
        TEST_ASSERT(u1001Alb.x > u1002Alb.x + 0.2f && u1002Alb.z > u1001Alb.z + 0.2f,
                    "USD UDIM 1001 vs 1002 contrast missing");
        TEST_ASSERT(Luminance(mtlxAlb) > 0.05f && std::fabs(usdNorm.x) > 0.1f,
                    "USD .mtlx quad or Toksvig normal output invalid");
    }

    std::printf("[PASS] TestP32LoaderProceduralRenderGpuOracle\n");
    return true;
#endif
}

bool TestP33SceneLoadersRenderGpuOracle() {
#if !defined(PBRT_HAS_OPTIX)
    TEST_ASSERT(false, "P3.3 scene loaders GPU render oracle requires PBRT_HAS_OPTIX");
    return false;
#else
    TEST_ASSERT(OptixBackend::IsAvailable(),
                "OptiX runtime must be available for TestP33SceneLoadersRenderGpuOracle");

    const TempDirGuard tmp(std::filesystem::temp_directory_path() / "momonga_p33_gpu_oracle");
    const TempFileGuard rootGuardMarker((tmp.dir / "marker.tmp").string());
    const std::filesystem::path& workDir = tmp.dir;

    auto writeTga = [](const std::filesystem::path& p, uint16_t w, uint16_t h,
                       const std::vector<uint8_t>& rgba) -> bool {
        uint8_t hdr[18]{};
        hdr[2] = 2u;
        hdr[12] = static_cast<uint8_t>(w & 0xFFu);
        hdr[13] = static_cast<uint8_t>((w >> 8u) & 0xFFu);
        hdr[14] = static_cast<uint8_t>(h & 0xFFu);
        hdr[15] = static_cast<uint8_t>((h >> 8u) & 0xFFu);
        hdr[16] = 32u;
        hdr[17] = 0x28u;
        std::ofstream ofs(p, std::ios::binary);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        for (size_t i = 0u; i + 3u < rgba.size(); i += 4u) {
            const uint8_t bgra[4] = {rgba[i + 2u], rgba[i + 1u], rgba[i], rgba[i + 3u]};
            ofs.write(reinterpret_cast<const char*>(bgra), 4);
        }
        return static_cast<bool>(ofs);
    };

    constexpr uint32_t kW = 48u;
    constexpr uint32_t kH = 24u;
    WavefrontIntegrator integ;
    integ.Initialize(kW, kH);

    auto renderParityPair = [&](const SceneData& sd, const CameraParams& cam, uint32_t spp,
                                int maxDepth, const char* label, GpuAovRenderResult* outCw,
                                GpuAovRenderResult* outOx, float* outRmse, float* outSsim,
                                float* outLum) -> bool {
        RenderSceneAovsWithIntegrator(integ, sd, cam, RayTraceBackend::kCWBVH8, spp, outCw, false,
                                      maxDepth);
        RenderSceneAovsWithIntegrator(integ, sd, cam, RayTraceBackend::kOptiX, spp, outOx, false,
                                      maxDepth);
        TEST_ASSERT(AllFiniteBuffer(outCw->color) && AllFiniteBuffer(outCw->albedo) &&
                        AllFiniteBuffer(outCw->normal) && AllFiniteBuffer(outOx->color),
                    "Non-finite pixel in P3.3 GPU render oracle");
        *outRmse = ComputeImageRmse(outCw->color, outOx->color);
        *outSsim = ComputeImageSsim(outCw->color, outOx->color);
        *outLum = MeanImageLuminance(outCw->color);
        if (*outRmse >= 0.015f || *outSsim <= 0.995f) {
            std::fprintf(stderr, "FAIL [%s] CWBVH8 vs OptiX parity rmse=%.5f ssim=%.5f\n", label,
                         *outRmse, *outSsim);
            return false;
        }
        return true;
    };

    CameraParams camFront{};
    camFront.position = Point3f(0.0f, 0.0f, 3.0f);
    camFront.lookAt = Point3f(0.0f, 0.0f, 0.0f);
    camFront.up = Vec3f(0.0f, 1.0f, 0.0f);
    camFront.vfovDeg = 50.0f;

    float gltfUnlitRmse = 0.0f, gltfVarARmse = 0.0f, gltfDtRmse = 0.0f;
    float gltfVarASsim = 0.0f, gltfVariantSsim = 0.0f, gltfDtRatio = 0.0f;
    {
        const std::filesystem::path quadTexPath = workDir / "gltf_quad.png";
        const std::filesystem::path occTexPath = workDir / "gltf_occ.png";
        const std::filesystem::path binPath = workDir / "gltf_geom.bin";
        const std::filesystem::path gltfPath = workDir / "p33_features.gltf";
        const TempFileGuard gQ(quadTexPath.string()), gO(occTexPath.string()), gB(binPath.string()),
            gG(gltfPath.string());

        TEST_ASSERT(WriteRgbaPng(quadTexPath, 2u, 2u,
                                 {
                                     255u,
                                     0u,
                                     0u,
                                     255u,
                                     0u,
                                     255u,
                                     0u,
                                     255u,
                                     0u,
                                     0u,
                                     255u,
                                     255u,
                                     255u,
                                     255u,
                                     0u,
                                     255u,
                                 }),
                    "write gltf_quad.png");
        TEST_ASSERT(WriteRgbaPng(occTexPath, 2u, 2u,
                                 {
                                     51u,
                                     51u,
                                     51u,
                                     255u,
                                     51u,
                                     51u,
                                     51u,
                                     255u,
                                     51u,
                                     51u,
                                     51u,
                                     255u,
                                     51u,
                                     51u,
                                     51u,
                                     255u,
                                 }),
                    "write gltf_occ.png");

        struct GltfVert {
            float p[3];
            float uv0[2];
            float uv1[2];
            float col[4];
        };
        std::vector<GltfVert> verts;
        std::vector<uint16_t> idx;
        auto pushQuad = [&](float x0, float y0, float x1, float y1, const float uv0[2],
                            const float uv1[2], const float col[4]) {
            const uint16_t base = static_cast<uint16_t>(verts.size());
            const float xs[4] = {x0, x1, x1, x0};
            const float ys[4] = {y0, y0, y1, y1};
            for (int k = 0; k < 4; ++k) {
                GltfVert v{};
                v.p[0] = xs[k];
                v.p[1] = ys[k];
                v.p[2] = 0.0f;
                v.uv0[0] = uv0[0];
                v.uv0[1] = uv0[1];
                v.uv1[0] = uv1[0];
                v.uv1[1] = uv1[1];
                std::memcpy(v.col, col, sizeof(v.col));
                verts.push_back(v);
            }
            const uint16_t qidx[6] = {
                base, static_cast<uint16_t>(base + 1u), static_cast<uint16_t>(base + 2u),
                base, static_cast<uint16_t>(base + 2u), static_cast<uint16_t>(base + 3u)};
            idx.insert(idx.end(), qidx, qidx + 6);
        };
        const float uvZero[2] = {0.1f, 0.1f};
        const float uvOne[2] = {0.1f, 0.8f};
        const float colWhite[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        const float colGreen[4] = {0.15f, 0.95f, 0.2f, 1.0f};

        pushQuad(-2.2f, -1.0f, -0.2f, 1.0f, uvZero, uvZero, colWhite);
        pushQuad(0.2f, -1.0f, 2.2f, 1.0f, uvZero, uvZero, colWhite);
        pushQuad(-2.5f, -1.1f, -0.1f, 1.1f, uvZero, uvZero, colWhite);
        pushQuad(0.05f, -1.0f, 0.75f, 1.0f, uvZero, uvZero, colGreen);
        pushQuad(0.90f, -1.0f, 1.60f, 1.0f, uvZero, uvZero, colWhite);
        pushQuad(1.75f, -1.0f, 2.45f, 1.0f, uvZero, uvOne, colWhite);

        const size_t vertsBytes = verts.size() * sizeof(GltfVert);
        const size_t idxBytes = idx.size() * sizeof(uint16_t);
        std::vector<uint8_t> binBuf(vertsBytes + idxBytes);
        std::memcpy(binBuf.data(), verts.data(), vertsBytes);
        std::memcpy(binBuf.data() + vertsBytes, idx.data(), idxBytes);
        TEST_ASSERT(WriteBinaryFile(binPath, binBuf.data(), binBuf.size()), "write gltf_geom.bin");

        auto makeAcc = [&](int count, const char* type, int compType, size_t byteOff,
                           size_t bv) -> std::string {
            std::ostringstream oss;
            oss << "{ \"bufferView\": " << bv << ", \"byteOffset\": " << byteOff
                << ", \"componentType\": " << compType << ", \"count\": " << count
                << ", \"type\": \"" << type << "\" }";
            return oss.str();
        };
        const int vCount = static_cast<int>(verts.size());
        std::ostringstream json;
        json << "{\n"
             << "  \"asset\": { \"version\": \"2.0\" },\n"
             << "  \"extensionsUsed\": [\n"
             << "    \"KHR_materials_unlit\", \"KHR_materials_diffuse_transmission\",\n"
             << "    \"KHR_materials_variants\", \"KHR_texture_transform\", "
                "\"KHR_lights_punctual\"\n"
             << "  ],\n"
             << "  \"extensions\": {\n"
             << "    \"KHR_materials_variants\": { \"variants\": [ { \"name\": \"VariantA\" }, { "
                "\"name\": \"VariantB\" } ] },\n"
             << "    \"KHR_lights_punctual\": { \"lights\": [\n"
             << "      { \"type\": \"directional\", \"color\": [1, 1, 1], \"intensity\": 5.0 },\n"
             << "      { \"type\": \"directional\", \"color\": [1, 1, 1], \"intensity\": 8.0 }\n"
             << "    ] }\n"
             << "  },\n"
             << "  \"buffers\": [{ \"uri\": \"gltf_geom.bin\", \"byteLength\": " << binBuf.size()
             << " }],\n"
             << "  \"bufferViews\": [\n"
             << "    { \"buffer\": 0, \"byteOffset\": 0, \"byteLength\": " << vertsBytes
             << ", \"byteStride\": " << sizeof(GltfVert) << " },\n"
             << "    { \"buffer\": 0, \"byteOffset\": " << vertsBytes
             << ", \"byteLength\": " << idxBytes << " }\n"
             << "  ],\n"
             << "  \"accessors\": [\n"
             << "    " << makeAcc(vCount, "VEC3", 5126, 0u, 0u) << ",\n"
             << "    " << makeAcc(vCount, "VEC2", 5126, 12u, 0u) << ",\n"
             << "    " << makeAcc(vCount, "VEC2", 5126, 20u, 0u) << ",\n"
             << "    " << makeAcc(vCount, "VEC4", 5126, 28u, 0u) << ",\n"
             << "    { \"bufferView\": 1, \"byteOffset\": 0, \"componentType\": 5123, \"count\": "
             << 6 << ", \"type\": \"SCALAR\" },\n"
             << "    { \"bufferView\": 1, \"byteOffset\": " << (1 * 12)
             << ", \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" },\n"
             << "    { \"bufferView\": 1, \"byteOffset\": " << (2 * 12)
             << ", \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" },\n"
             << "    { \"bufferView\": 1, \"byteOffset\": " << (3 * 12)
             << ", \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" },\n"
             << "    { \"bufferView\": 1, \"byteOffset\": " << (4 * 12)
             << ", \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" },\n"
             << "    { \"bufferView\": 1, \"byteOffset\": " << (5 * 12)
             << ", \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" }\n"
             << "  ],\n"
             << "  \"samplers\": [{ \"magFilter\": 9728, \"minFilter\": 9728, \"wrapS\": 33071, "
                "\"wrapT\": 33071 }],\n"
             << "  \"images\": [ { \"uri\": \"gltf_quad.png\" }, { \"uri\": \"gltf_occ.png\" } "
                "],\n"
             << "  \"textures\": [ { \"sampler\": 0, \"source\": 0 }, { \"sampler\": 0, "
                "\"source\": 1 } ],\n"
             << "  \"materials\": [\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.9, 0.2, 0.1, 1] }, "
                "\"extensions\": { \"KHR_materials_unlit\": {} } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.9, 0.2, 0.1, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.8 } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.35, 0.03, 0.03, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.85 } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.1, 0.95, 0.9, 1] }, "
                "\"extensions\": { \"KHR_materials_unlit\": {} } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [1, 1, 1, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.85 } },\n"
             << "    { \"occlusionTexture\": { \"index\": 1, \"strength\": 1.0 }, "
                "\"pbrMetallicRoughness\": { \"baseColorFactor\": [1, 1, 1, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.85 } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [1, 1, 1, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.85, \"baseColorTexture\": { "
                "\"index\": 0, \"texCoord\": "
                "1, \"extensions\": { \"KHR_texture_transform\": { \"offset\": [0.6, 0.0], "
                "\"scale\": [1.0, 1.0] } } } } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.05, 0.05, 0.05, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.8 }, \"extensions\": { "
                "\"KHR_materials_diffuse_transmission\": { \"diffuseTransmissionFactor\": 0.85, "
                "\"diffuseTransmissionColorFactor\": [0.2, 0.95, 0.3] } } },\n"
             << "    { \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.05, 0.05, 0.05, 1], "
                "\"metallicFactor\": 0.0, \"roughnessFactor\": 0.8 } }\n"
             << "  ],\n"
             << "  \"meshes\": [\n"
             << "    { \"primitives\": [\n"
             << "      { \"attributes\": { \"POSITION\": 0 }, \"indices\": 4, \"material\": 0 },\n"
             << "      { \"attributes\": { \"POSITION\": 0 }, \"indices\": 5, \"material\": 1 }\n"
             << "    ] },\n"
             << "    { \"primitives\": [\n"
             << "      { \"attributes\": { \"POSITION\": 0 }, \"indices\": 6, \"material\": 2, "
                "\"extensions\": { \"KHR_materials_variants\": { \"mappings\": [ { "
                "\"variants\": [0], \"material\": 2 }, { \"variants\": [1], \"material\": 3 } ] "
                "} } },\n"
             << "      { \"attributes\": { \"POSITION\": 0, \"COLOR_0\": 3 }, \"indices\": 7, "
                "\"material\": 4 },\n"
             << "      { \"attributes\": { \"POSITION\": 0, \"TEXCOORD_0\": 1 }, \"indices\": 8, "
                "\"material\": 5 },\n"
             << "      { \"attributes\": { \"POSITION\": 0, \"TEXCOORD_0\": 1, \"TEXCOORD_1\": "
                "2 }, \"indices\": 9, \"material\": 6 }\n"
             << "    ] },\n"
             << "    { \"primitives\": [\n"
             << "      { \"attributes\": { \"POSITION\": 0 }, \"indices\": 4, \"material\": 7 },\n"
             << "      { \"attributes\": { \"POSITION\": 0 }, \"indices\": 5, \"material\": 8 }\n"
             << "    ] }\n"
             << "  ],\n"
             << "  \"nodes\": [\n"
             << "    { \"mesh\": 0 },\n"
             << "    { \"mesh\": 1 },\n"
             << "    { \"extensions\": { \"KHR_lights_punctual\": { \"light\": 0 } } },\n"
             << "    { \"mesh\": 2 },\n"
             << "    { \"rotation\": [0, 1, 0, 0], \"extensions\": { \"KHR_lights_punctual\": { "
                "\"light\": 1 } } }\n"
             << "  ],\n"
             << "  \"scenes\": [\n"
             << "    { \"nodes\": [0] },\n"
             << "    { \"nodes\": [1, 2] },\n"
             << "    { \"nodes\": [3, 4] }\n"
             << "  ],\n"
             << "  \"scene\": 0\n"
             << "}\n";
        TEST_ASSERT(WriteTextFile(gltfPath, json.str()), "write p33_features.gltf");

        {
            SceneData scDark;
            SceneLoaderOptions opts0{};
            opts0.gltfSceneIndex = 0;
            TEST_ASSERT(LoadSceneFromFile(gltfPath.string(), &scDark, opts0),
                        "LoadSceneFromFile glTF scene 0 failed");
            scDark.enableSky = false;
            GpuAovRenderResult cw, ox;
            float ssim = 0.0f, lum = 0.0f;
            if (!renderParityPair(scDark, camFront, 2u, 2, "glTF_unlit", &cw, &ox, &gltfUnlitRmse,
                                  &ssim, &lum)) {
                return false;
            }
            const Vec3f unlitPx = PixelRgb(cw.color, kW, 14u, 12u);
            const Vec3f mattePx = PixelRgb(cw.color, kW, 34u, 12u);
            TEST_ASSERT(std::fabs(unlitPx.x - 0.9f) < 0.01f &&
                            std::fabs(unlitPx.y - 0.2f) < 0.01f &&
                            std::fabs(unlitPx.z - 0.1f) < 0.01f,
                        "glTF KHR_materials_unlit failed exact emissive albedo in dark scene");
            TEST_ASSERT(Luminance(mattePx) < 1e-4f,
                        "glTF dark matte control panel must be dark without lights");
        }

        {
            SceneData scVarA, scVarB;
            SceneLoaderOptions optsA{}, optsB{};
            optsA.gltfSceneIndex = 1;
            optsA.gltfVariant = "VariantA";
            optsB.gltfSceneIndex = 1;
            optsB.gltfVariant = "VariantB";
            TEST_ASSERT(LoadSceneFromFile(gltfPath.string(), &scVarA, optsA) &&
                            LoadSceneFromFile(gltfPath.string(), &scVarB, optsB),
                        "LoadSceneFromFile glTF scene 1 variants failed");
            GpuAovRenderResult cwA, oxA, cwB;
            float lumA = 0.0f;
            if (!renderParityPair(scVarA, camFront, 4u, 2, "glTF_varA", &cwA, &oxA, &gltfVarARmse,
                                  &gltfVarASsim, &lumA)) {
                return false;
            }
            RenderSceneAovsWithIntegrator(integ, scVarB, camFront, RayTraceBackend::kCWBVH8, 4u,
                                          &cwB, false, 2);
            TEST_ASSERT(AllFiniteBuffer(cwB.color), "Non-finite pixel in glTF VariantB render");
            gltfVariantSsim = ComputeImageSsim(cwA.color, cwB.color);
            const Vec3f varACol = PixelRgb(cwA.color, kW, 13u, 12u);
            const Vec3f varBCol = PixelRgb(cwB.color, kW, 13u, 12u);
            TEST_ASSERT(gltfVariantSsim < 0.90f && varACol.x > varACol.y * 2.0f &&
                            varBCol.y > varBCol.x * 2.0f,
                        "glTF KHR_materials_variants A vs B visual shift failed");

            const Vec3f vcolAlb = PixelRgb(cwA.albedo, kW, 27u, 12u);
            const Vec3f occAlb = PixelRgb(cwA.albedo, kW, 34u, 12u);
            const Vec3f uv1Alb = PixelRgb(cwA.albedo, kW, 42u, 12u);
            TEST_ASSERT(vcolAlb.y > 0.75f && vcolAlb.x < 0.25f,
                        "glTF COLOR_0 vertex color did not modulate green panel albedo");
            TEST_ASSERT(occAlb.x > 0.10f && occAlb.x < 0.30f,
                        "glTF occlusionTexture did not darken panel albedo");
            TEST_ASSERT(uv1Alb.x > 0.75f && uv1Alb.y > 0.75f && uv1Alb.z < 0.15f,
                        "glTF TEXCOORD_1 + KHR_texture_transform sampled wrong texel");
        }

        {
            SceneData scDt;
            SceneLoaderOptions opts2{};
            opts2.gltfSceneIndex = 2;
            TEST_ASSERT(LoadSceneFromFile(gltfPath.string(), &scDt, opts2),
                        "LoadSceneFromFile glTF scene 2 failed");
            GpuAovRenderResult cw, ox;
            float ssim = 0.0f, lum = 0.0f;
            if (!renderParityPair(scDt, camFront, 4u, 2, "glTF_diffTrans", &cw, &ox, &gltfDtRmse,
                                  &ssim, &lum)) {
                return false;
            }
            const Vec3f dtCol = PixelRgb(cw.color, kW, 14u, 12u);
            const Vec3f refCol = PixelRgb(cw.color, kW, 34u, 12u);
            const float dtLum = Luminance(dtCol);
            const float refLum = std::max(1e-4f, Luminance(refCol));
            gltfDtRatio = dtLum / refLum;
            TEST_ASSERT(gltfDtRatio > 5.0f && dtCol.y > dtCol.x * 2.0f,
                        "glTF KHR_materials_diffuse_transmission back-lit ratio/tint failed");
        }
    }

    float pbrtRmse = 0.0f, pbrtSsim = 0.0f, pbrtLum = 0.0f;
    {
        const std::filesystem::path pbrtPath = workDir / "p33_scene.pbrt";
        const TempFileGuard gPbrt(pbrtPath.string());
        const std::string pbrtTxt =
            "LookAt 0 0 4.2  0 0 0  0 1 0\n"
            "Camera \"perspective\" \"float fov\" [50] \"float shutteropen\" [0.0] "
            "\"float shutterclose\" [1.0]\n"
            "WorldBegin\n"
            "  MakeNamedMaterial \"matteBlue\" \"string type\" \"diffuse\" \"rgb reflectance\" "
            "[0.15 0.35 0.90]\n"
            "  MakeNamedMaterial \"goldMirror\" \"string type\" \"conductor\" "
            "\"rgb eta\" [0.20 0.50 1.40] \"rgb k\" [3.50 2.50 1.80] \"float roughness\" [0.04]\n"
            "  MakeNamedMaterial \"mixMat\" \"string type\" \"mix\" "
            "\"string namedmaterial1\" \"matteBlue\" \"string namedmaterial2\" \"goldMirror\" "
            "\"float amount\" [0.5]\n"
            "  MakeNamedMaterial \"greenWall\" \"string type\" \"diffuse\" \"rgb reflectance\" "
            "[0.15 0.85 0.25]\n"
            "  MakeNamedMaterial \"warmBack\" \"string type\" \"diffuse\" \"rgb reflectance\" "
            "[0.70 0.50 0.35]\n"
            "  ObjectBegin \"MixCard\"\n"
            "    NamedMaterial \"mixMat\"\n"
            "    Shape \"trianglemesh\" \"point P\" [-0.65 -0.8 0  0.65 -0.8 0  0.65 0.8 0  "
            "-0.65 0.8 0] \"integer indices\" [0 1 2  0 2 3]\n"
            "  ObjectEnd\n"
            "  AttributeBegin\n"
            "    ActiveTransform StartTime\n"
            "    Translate -1.75 -0.1 0\n"
            "    ActiveTransform EndTime\n"
            "    Translate -1.15 0.1 0\n"
            "    ActiveTransform All\n"
            "    ObjectInstance \"MixCard\"\n"
            "  AttributeEnd\n"
            "  AttributeBegin\n"
            "    Translate 0.0 0.0 0.0\n"
            "    CoordinateSystem \"CenterSlot\"\n"
            "    Translate 40.0 -25.0 0.0\n"
            "    CoordSysTransform \"CenterFrameMissingFallback\"\n"
            "    CoordSysTransform \"CenterSlot\"\n"
            "    ObjectInstance \"MixCard\"\n"
            "  AttributeEnd\n"
            "  AttributeBegin\n"
            "    CoordSysTransform \"CenterSlot\"\n"
            "    Translate 1.65 0.0 0.0\n"
            "    NamedMaterial \"greenWall\"\n"
            "    Shape \"trianglemesh\" \"point P\" [-0.65 -0.8 0  0.65 -0.8 0  0.65 0.8 0  "
            "-0.65 0.8 0] \"integer indices\" [0 1 2  0 2 3]\n"
            "  AttributeEnd\n"
            "  AttributeBegin\n"
            "    NamedMaterial \"warmBack\"\n"
            "    Shape \"trianglemesh\" \"point P\" [-5 -3 -1.2  5 -3 -1.2  5 3 -1.2  -5 3 -1.2] "
            "\"integer indices\" [0 1 2  0 2 3]\n"
            "  AttributeEnd\n"
            "  AttributeBegin\n"
            "    AreaLightSource \"diffuse\" \"rgb L\" [20 19 17]\n"
            "    Material \"matte\" \"rgb Kd\" [0 0 0]\n"
            "    Shape \"trianglemesh\" \"point P\" [-2.5 1.0 3.2  2.5 1.0 3.2  2.5 3.0 3.2  "
            "-2.5 3.0 3.2] \"integer indices\" [0 2 1  0 3 2]\n"
            "  AttributeEnd\n"
            "WorldEnd\n";
        TEST_ASSERT(WriteTextFile(pbrtPath, pbrtTxt), "write p33_scene.pbrt");

        SceneData pbrtSc;
        TEST_ASSERT(LoadSceneFromFile(pbrtPath.string(), &pbrtSc),
                    "LoadSceneFromFile p33_scene.pbrt failed");
        TEST_ASSERT(pbrtSc.instances.size() == 2u && !pbrtSc.instanceKeyTransforms.empty(),
                    "PBRT ObjectInstance + ActiveTransform did not emit motion TLAS instances");
        bool hasMixMat = false;
        for (const GpuMaterial& gm : pbrtSc.materials) {
            if (static_cast<MaterialType>(gm.type) == MaterialType::kMix) hasMixMat = true;
        }
        TEST_ASSERT(hasMixMat, "PBRT Material \"mix\" did not compile to MaterialType::kMix");

        GpuAovRenderResult cw, ox;
        if (!renderParityPair(pbrtSc, pbrtSc.ActiveCamera(), 8u, 4, "PBRT_v4", &cw, &ox, &pbrtRmse,
                              &pbrtSsim, &pbrtLum)) {
            return false;
        }
        const Vec3f leftInstPx = PixelRgb(cw.color, kW, 15u, 12u);
        const Vec3f centerMixPx = PixelRgb(cw.color, kW, 24u, 12u);
        const Vec3f rightGreenPx = PixelRgb(cw.color, kW, 34u, 12u);
        TEST_ASSERT(Luminance(leftInstPx) > 0.05f && Luminance(centerMixPx) > 0.05f &&
                        rightGreenPx.y > rightGreenPx.x * 2.0f,
                    "PBRT v4 rendered instances/mix/CoordSysTransform output invalid");
    }

    float usdRmse = 0.0f, usdSsim = 0.0f, usdRecvLum = 0.0f;
    {
        const std::string usdaTxt = R"(#usda 1.0
(
    upAxis = "Z"
)
def Material "RedMat" {
    token outputs:surface.connect = </RedMat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.90, 0.15, 0.10)
        float inputs:roughness = 0.85
    }
}
def Material "BlueMat" {
    token outputs:surface.connect = </BlueMat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.10, 0.25, 0.90)
        float inputs:roughness = 0.85
    }
}
def Material "RecvMat" {
    token outputs:surface.connect = </RecvMat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.85, 0.85, 0.85)
        float inputs:roughness = 0.90
    }
}
def Material "GreenMat" {
    token outputs:surface.connect = </GreenMat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.15, 0.85, 0.25)
        float inputs:roughness = 0.85
    }
}
def Material "EmitMat" {
    token outputs:surface.connect = </EmitMat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.0, 0.0, 0.0)
        color3f inputs:emissiveColor = (24.0, 22.0, 20.0)
    }
}
def Mesh "SplitQuad" {
    point3f[] points = [(-1.8, 0, -0.7), (-1.0, 0, -0.7), (-1.0, 0, 0.7), (-1.8, 0, 0.7), (-0.2, 0, -0.7), (-0.2, 0, 0.7)]
    int[] faceVertexCounts = [4, 4]
    int[] faceVertexIndices = [0, 1, 2, 3, 1, 4, 5, 2]
    def GeomSubset "LeftSub" {
        uniform token elementType = "face"
        int[] indices = [0]
        rel material:binding = </RedMat>
    }
    def GeomSubset "RightSub" {
        uniform token elementType = "face"
        int[] indices = [1]
        rel material:binding = </BlueMat>
    }
}
def Mesh "ReceiverQuad" {
    point3f[] points = [(-0.05, 0.2, -0.7), (0.95, 0.2, -0.7), (0.95, 0.2, 0.7), (-0.05, 0.2, 0.7)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    rel material:binding = </RecvMat>
}
def PointInstancer "InstScatter" {
    rel prototypes = [</InstScatter/Protos/CubeProto>]
    int[] protoIndices = [0, 0]
    point3f[] positions = [(1.45, 0.0, -0.35), (1.45, 0.0, 0.35)]
    def Scope "Protos" {
        def Cube "CubeProto" {
            double size = 0.5
            rel material:binding = </GreenMat>
        }
    }
}
def Mesh "AreaEmitter" {
    bool doubleSided = true
    point3f[] points = [(-2.5, -2.5, 1.2), (-2.5, -1.5, 2.2), (2.5, -1.5, 2.2), (2.5, -2.5, 1.2)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    rel material:binding = </EmitMat>
}
def Camera "OrthoCam" {
    token projection = "orthographic"
    float horizontalAperture = 40.0
    float verticalAperture = 20.0
    float2 clippingRange = (0.1, 100.0)
    double3 xformOp:translate = (0, -5, 0)
    float xformOp:rotateX = 90
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
}
)";
        namespace lusd = lightusd::next;
        lusd::Stage stage;
        std::string warn, err;
        TEST_ASSERT(lusd::LoadUSDFromMemory(reinterpret_cast<const uint8_t*>(usdaTxt.data()),
                                            usdaTxt.size(), &stage, lusd::LoadUSDOptions{}, &warn,
                                            &err),
                    "LoadUSDFromMemory failed before WriteUSDCToFile");
        const std::filesystem::path usdcPath = workDir / "p33_scene.usdc";
        const TempFileGuard gUsdc(usdcPath.string());
        auto usdcRes = lusd::WriteUSDCToFile(usdcPath.string(), stage);
        TEST_ASSERT(usdcRes.success, "WriteUSDCToFile failed for P3.3 GPU test");

        SceneData usdSc;
        TEST_ASSERT(LoadSceneFromFile(usdcPath.string(), &usdSc),
                    "LoadSceneFromFile p33_scene.usdc failed");
        TEST_ASSERT(usdSc.ActiveCamera().type == CameraType::kOrthographic &&
                        usdSc.instances.size() == 2u && !usdSc.areaLights.empty(),
                    "USD .usdc missing ortho camera, PointInstancer instances, or emissiveColor "
                    "areaLight");

        GpuAovRenderResult cw, ox;
        float lum = 0.0f;
        if (!renderParityPair(usdSc, usdSc.ActiveCamera(), 8u, 3, "USD_usdc", &cw, &ox, &usdRmse,
                              &usdSsim, &lum)) {
            return false;
        }
        const Vec3f leftSubCol = PixelRgb(cw.color, kW, 7u, 12u);
        const Vec3f rightSubCol = PixelRgb(cw.color, kW, 17u, 12u);
        const Vec3f recvCol = PixelRgb(cw.color, kW, 29u, 12u);
        const Vec3f instCol = PixelRgb(cw.color, kW, 41u, 16u);
        usdRecvLum = Luminance(recvCol);
        TEST_ASSERT(usdRecvLum > 0.05f,
                    "USD emissiveColor area light failed to illuminate matte receiver");
        TEST_ASSERT(leftSubCol.x > leftSubCol.z + 0.15f && rightSubCol.z > rightSubCol.x + 0.15f,
                    "USD GeomSubset left/right distinct colors missing");
        TEST_ASSERT(instCol.y > instCol.x * 1.5f,
                    "USD PointInstancer prototype cube not visible in ortho render");
    }

    float mtlxRmse = 0.0f, mtlxSsim = 0.0f, mtlxSpecRelDiff = 0.0f, mtlxSpecSsim = 0.0f;
    {
        const std::filesystem::path mtlxPath = workDir / "p33_multi.mtlx";
        const TempFileGuard gMtlx(mtlxPath.string());
        const std::string mtlxXml =
            "<?xml version=\"1.0\"?>\n"
            "<materialx version=\"1.38\">\n"
            "  <open_pbr_surface name=\"OpbrSurf\" type=\"surfaceshader\">\n"
            "    <input name=\"base_color\" type=\"color3\" value=\"0.25, 0.55, 0.85\" />\n"
            "    <input name=\"base_metalness\" type=\"float\" value=\"0.2\" />\n"
            "    <input name=\"specular_roughness\" type=\"float\" value=\"0.16\" />\n"
            "    <input name=\"thin_film_weight\" type=\"float\" value=\"1.0\" />\n"
            "    <input name=\"thin_film_thickness\" type=\"float\" value=\"0.45\" />\n"
            "    <input name=\"thin_film_ior\" type=\"float\" value=\"1.42\" />\n"
            "  </open_pbr_surface>\n"
            "  <surfacematerial name=\"Mat_OpbrThinFilm\" type=\"material\">\n"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"OpbrSurf\" />\n"
            "  </surfacematerial>\n"
            "  <conductor_bsdf name=\"CondBase\" type=\"BSDF\">\n"
            "    <input name=\"ior\" type=\"color3\" value=\"0.25, 0.65, 1.35\" />\n"
            "    <input name=\"extinction\" type=\"color3\" value=\"3.2, 2.4, 1.8\" />\n"
            "    <input name=\"roughness\" type=\"float\" value=\"0.12\" />\n"
            "  </conductor_bsdf>\n"
            "  <dielectric_bsdf name=\"CoatTop\" type=\"BSDF\">\n"
            "    <input name=\"ior\" type=\"float\" value=\"1.52\" />\n"
            "    <input name=\"roughness\" type=\"float\" value=\"0.06\" />\n"
            "  </dielectric_bsdf>\n"
            "  <layer name=\"LayerCoat\" type=\"BSDF\">\n"
            "    <input name=\"top\" type=\"BSDF\" nodename=\"CoatTop\" />\n"
            "    <input name=\"base\" type=\"BSDF\" nodename=\"CondBase\" />\n"
            "  </layer>\n"
            "  <surfacematerial name=\"Mat_LayerCond\" type=\"material\">\n"
            "    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"LayerCoat\" />\n"
            "  </surfacematerial>\n"
            "</materialx>\n";
        TEST_ASSERT(WriteTextFile(mtlxPath, mtlxXml), "write p33_multi.mtlx");

        SceneData mtlxSc;
        TEST_ASSERT(LoadSceneFromFile(mtlxPath.string(), &mtlxSc),
                    "LoadSceneFromFile p33_multi.mtlx failed");
        bool hasThinFilm450 = false;
        bool hasLayeredMetal = false;
        for (const GpuMaterial& gm : mtlxSc.materials) {
            if (gm.iridescence > 0.5f && std::fabs(gm.iridescenceThicknessNm - 450.0f) < 1.0f) {
                hasThinFilm450 = true;
            }
            if (static_cast<MaterialType>(gm.type) == MaterialType::kLayered &&
                gm.layerBottomMatId < mtlxSc.materials.size() &&
                static_cast<MaterialType>(mtlxSc.materials[gm.layerBottomMatId].type) ==
                    MaterialType::kMetal) {
                hasLayeredMetal = true;
            }
        }
        TEST_ASSERT(hasThinFilm450 && hasLayeredMetal,
                    "Standalone multi-material .mtlx missing OpenPBR 450nm thin_film or "
                    "layered conductor");

        GpuAovRenderResult cw, ox, spec;
        float rgbLum = 0.0f;
        if (!renderParityPair(mtlxSc, mtlxSc.ActiveCamera(), 8u, 4, "MTLX_multi", &cw, &ox,
                              &mtlxRmse, &mtlxSsim, &rgbLum)) {
            return false;
        }
        RenderSceneAovsWithIntegrator(integ, mtlxSc, mtlxSc.ActiveCamera(),
                                      RayTraceBackend::kCWBVH8, 8u, &spec, true, 4);
        TEST_ASSERT(AllFiniteBuffer(spec.color), "Non-finite pixel in MaterialX spectral render");
        const float specLum = MeanImageLuminance(spec.color);
        mtlxSpecRelDiff = std::fabs(rgbLum - specLum) / std::max(1e-4f, rgbLum);
        mtlxSpecSsim = ComputeImageSsim(cw.color, spec.color);
        const Vec3f leftSpherePx = PixelRgb(cw.color, kW, 18u, 11u);
        const Vec3f rightSpherePx = PixelRgb(cw.color, kW, 30u, 11u);
        TEST_ASSERT(rgbLum > 0.05f && Luminance(leftSpherePx) > 0.05f &&
                        Luminance(rightSpherePx) > 0.05f,
                    "MaterialX multi-material spheres rendered black");
        TEST_ASSERT(mtlxSpecRelDiff < 0.10f && mtlxSpecSsim > 0.95f,
                    "MaterialX RGB vs --spectral parity exceeded tolerance");
    }

    float objRmse = 0.0f, plyRmse = 0.0f, fbxRmse = 0.0f, stlRmse = 0.0f;
    {
        const std::filesystem::path cutTgaPath = workDir / "obj_cut.tga";
        const std::filesystem::path mtlPath = workDir / "p33_obj.mtl";
        const std::filesystem::path objPath = workDir / "p33_obj.obj";
        const TempFileGuard gTga(cutTgaPath.string()), gMtl(mtlPath.string()),
            gObj(objPath.string());
        TEST_ASSERT(writeTga(cutTgaPath, 2u, 2u,
                             {
                                 255u,
                                 255u,
                                 255u,
                                 0u,
                                 255u,
                                 255u,
                                 255u,
                                 255u,
                                 255u,
                                 255u,
                                 255u,
                                 0u,
                                 255u,
                                 255u,
                                 255u,
                                 255u,
                             }),
                    "write obj_cut.tga");
        const std::string mtlTxt = "newmtl CutoutMat\n"
                                   "Kd 0.90 0.15 0.10\n"
                                   "map_d obj_cut.tga\n"
                                   "\n"
                                   "newmtl BlendMat\n"
                                   "Kd 0.10 0.25 0.95\n"
                                   "d 0.5\n"
                                   "\n"
                                   "newmtl VcolBack\n"
                                   "Kd 1.0 1.0 1.0\n";
        const std::string objTxt = "mtllib p33_obj.mtl\n"
                                   "v -2.4 -1.2 -0.5 0.10 0.90 0.20\n"
                                   "v  2.4 -1.2 -0.5 0.10 0.90 0.20\n"
                                   "v  2.4  1.2 -0.5 0.10 0.90 0.20\n"
                                   "v -2.4  1.2 -0.5 0.10 0.90 0.20\n"
                                   "v -2.0 -0.9  0.0 1.0 1.0 1.0\n"
                                   "v -0.2 -0.9  0.0 1.0 1.0 1.0\n"
                                   "v -0.2  0.9  0.0 1.0 1.0 1.0\n"
                                   "v -2.0  0.9  0.0 1.0 1.0 1.0\n"
                                   "v  0.2 -0.9  0.0 1.0 1.0 1.0\n"
                                   "v  2.0 -0.9  0.0 1.0 1.0 1.0\n"
                                   "v  2.0  0.9  0.0 1.0 1.0 1.0\n"
                                   "v  0.2  0.9  0.0 1.0 1.0 1.0\n"
                                   "vt 0.0 0.0\n"
                                   "vt 1.0 0.0\n"
                                   "vt 1.0 1.0\n"
                                   "vt 0.0 1.0\n"
                                   "vn 0.0 0.0 1.0\n"
                                   "usemtl VcolBack\n"
                                   "f 1/1/1 2/2/1 3/3/1\n"
                                   "f 1/1/1 3/3/1 4/4/1\n"
                                   "usemtl CutoutMat\n"
                                   "f 5/1/1 6/2/1 7/3/1\n"
                                   "f 5/1/1 7/3/1 8/4/1\n"
                                   "usemtl BlendMat\n"
                                   "f 9/1/1 10/2/1 11/3/1\n"
                                   "f 9/1/1 11/3/1 12/4/1\n";
        TEST_ASSERT(WriteTextFile(mtlPath, mtlTxt) && WriteTextFile(objPath, objTxt),
                    "write p33_obj.mtl/obj");

        SceneData objSc;
        TEST_ASSERT(LoadSceneFromFile(objPath.string(), &objSc),
                    "LoadSceneFromFile p33_obj.obj failed");
        GpuAovRenderResult cwObj, oxObj;
        float objSsim = 0.0f, objLum = 0.0f;
        if (!renderParityPair(objSc, camFront, 4u, 3, "OBJ", &cwObj, &oxObj, &objRmse, &objSsim,
                              &objLum)) {
            return false;
        }
        const Vec3f holePx = PixelRgb(cwObj.color, kW, 11u, 12u);
        const Vec3f cutSolidPx = PixelRgb(cwObj.color, kW, 19u, 12u);
        const Vec3f blendPx = PixelRgb(cwObj.color, kW, 33u, 12u);
        TEST_ASSERT(objLum > 0.05f && holePx.y > holePx.x + 0.15f &&
                        cutSolidPx.x > cutSolidPx.y + 0.15f && blendPx.y > 0.10f &&
                        blendPx.z > 0.10f,
                    "OBJ cutout/alpha-blend/vertex-color render mismatch");

        const std::filesystem::path plyPath = workDir / "p33_pts.ply";
        const TempFileGuard gPly(plyPath.string());
        const std::string plyTxt = "ply\n"
                                   "format ascii 1.0\n"
                                   "element vertex 2\n"
                                   "property float x\n"
                                   "property float y\n"
                                   "property float z\n"
                                   "property uchar red\n"
                                   "property uchar green\n"
                                   "property uchar blue\n"
                                   "end_header\n"
                                   "-0.9 0.0 0.0 245 35 20\n"
                                   "0.9 0.0 0.0 20 55 245\n";
        TEST_ASSERT(WriteTextFile(plyPath, plyTxt), "write p33_pts.ply");
        SceneData plySc;
        SceneLoaderOptions plyOpts{};
        plyOpts.pointRadius = 0.55f;
        TEST_ASSERT(LoadSceneFromFile(plyPath.string(), &plySc, plyOpts),
                    "LoadSceneFromFile p33_pts.ply failed");
        TEST_ASSERT(plySc.analyticPrims.size() == 2u &&
                        plySc.analyticPrims[0].type ==
                            static_cast<uint32_t>(AnalyticPrimType::kPoint),
                    "PLY point cloud must emit AnalyticPrimType::kPoint");
        GpuAovRenderResult cwPly, oxPly;
        float plySsim = 0.0f, plyLum = 0.0f;
        if (!renderParityPair(plySc, camFront, 4u, 2, "PLY_pts", &cwPly, &oxPly, &plyRmse, &plySsim,
                              &plyLum)) {
            return false;
        }
        const Vec3f leftPtAlb = PixelRgb(cwPly.albedo, kW, 16u, 12u);
        const Vec3f rightPtAlb = PixelRgb(cwPly.albedo, kW, 31u, 12u);
        TEST_ASSERT(plyLum > 0.05f && leftPtAlb.x > leftPtAlb.z + 0.4f &&
                        rightPtAlb.z > rightPtAlb.x + 0.4f,
                    "PLY point cloud left/right colors did not render");

        const std::filesystem::path fbxPath = workDir / "p33_scene.fbx";
        const TempFileGuard gFbx(fbxPath.string());
        const std::string fbxTxt =
            "; FBX 7.4.0 project file\n"
            "FBXHeaderExtension:  {\n"
            "  FBXHeaderVersion: 1003\n"
            "  FBXVersion: 7400\n"
            "}\n"
            "GlobalSettings:  {\n"
            "  Version: 1000\n"
            "  Properties70:  {\n"
            "    P: \"UpAxis\", \"int\", \"Integer\", \"\",1\n"
            "    P: \"UpAxisSign\", \"int\", \"Integer\", \"\",1\n"
            "    P: \"FrontAxis\", \"int\", \"Integer\", \"\",2\n"
            "    P: \"FrontAxisSign\", \"int\", \"Integer\", \"\",1\n"
            "    P: \"CoordAxis\", \"int\", \"Integer\", \"\",0\n"
            "    P: \"CoordAxisSign\", \"int\", \"Integer\", \"\",1\n"
            "    P: \"UnitScaleFactor\", \"double\", \"Number\", \"\",1\n"
            "  }\n"
            "}\n"
            "Objects:  {\n"
            "  Geometry: 100, \"Geometry::QuadGeo\", \"Mesh\" {\n"
            "    Vertices: *12 {\n"
            "      a: -220,-150,0, 220,-150,0, 220,150,0, -220,150,0\n"
            "    }\n"
            "    PolygonVertexIndex: *4 {\n"
            "      a: 0,1,2,-4\n"
            "    }\n"
            "    LayerElementNormal: 0 {\n"
            "      Version: 101\n"
            "      MappingInformationType: \"ByPolygonVertex\"\n"
            "      ReferenceInformationType: \"Direct\"\n"
            "      Normals: *12 {\n"
            "        a: 0,0,1, 0,0,1, 0,0,1, 0,0,1\n"
            "      }\n"
            "    }\n"
            "    LayerElementMaterial: 0 {\n"
            "      Version: 101\n"
            "      MappingInformationType: \"AllSame\"\n"
            "      ReferenceInformationType: \"IndexToDirect\"\n"
            "      Materials: *1 {\n"
            "        a: 0\n"
            "      }\n"
            "    }\n"
            "    Layer: 0 {\n"
            "      Version: 100\n"
            "      LayerElement: {\n"
            "        Type: \"LayerElementNormal\"\n"
            "        TypedIndex: 0\n"
            "      }\n"
            "      LayerElement: {\n"
            "        Type: \"LayerElementMaterial\"\n"
            "        TypedIndex: 0\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "  Model: 200, \"Model::QuadMesh\", \"Mesh\" {\n"
            "    Version: 232\n"
            "  }\n"
            "  Material: 300, \"Material::GreenPhong\", \"\" {\n"
            "    Version: 102\n"
            "    ShadingModel: \"phong\"\n"
            "    Properties70:  {\n"
            "      P: \"DiffuseColor\", \"ColorRGB\", \"Color\", \"\",0.2,0.8,0.25\n"
            "    }\n"
            "  }\n"
            "  NodeAttribute: 400, \"NodeAttribute::KeyLight\", \"Light\" {\n"
            "    TypeFlags: \"Light\"\n"
            "    Properties70:  {\n"
            "      P: \"LightType\", \"enum\", \"\", \"\",0\n"
            "      P: \"Color\", \"Color\", \"\", \"A\",1.0,0.95,0.9\n"
            "      P: \"Intensity\", \"Number\", \"\", \"A\",2400.0\n"
            "    }\n"
            "  }\n"
            "  Model: 401, \"Model::LightNode\", \"Light\" {\n"
            "    Version: 232\n"
            "    Properties70:  {\n"
            "      P: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",0,120,300\n"
            "    }\n"
            "  }\n"
            "  NodeAttribute: 500, \"NodeAttribute::HeroCam\", \"Camera\" {\n"
            "    TypeFlags: \"Camera\"\n"
            "    Properties70:  {\n"
            "      P: \"FieldOfView\", \"FieldOfView\", \"\", \"A\",45.0\n"
            "    }\n"
            "  }\n"
            "  Model: 501, \"Model::CamNode\", \"Camera\" {\n"
            "    Version: 232\n"
            "    Properties70:  {\n"
            "      P: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",0,0,400\n"
            "      P: \"Lcl Rotation\", \"Lcl Rotation\", \"\", \"A\",0,90,0\n"
            "    }\n"
            "  }\n"
            "}\n"
            "Connections:  {\n"
            "  C: \"OO\",200,0\n"
            "  C: \"OO\",100,200\n"
            "  C: \"OO\",300,200\n"
            "  C: \"OO\",401,0\n"
            "  C: \"OO\",400,401\n"
            "  C: \"OO\",501,0\n"
            "  C: \"OO\",500,501\n"
            "}\n";
        TEST_ASSERT(WriteTextFile(fbxPath, fbxTxt), "write p33_scene.fbx");
        SceneData fbxSc;
        TEST_ASSERT(LoadSceneFromFile(fbxPath.string(), &fbxSc),
                    "LoadSceneFromFile p33_scene.fbx failed");
        GpuAovRenderResult cwFbx, oxFbx;
        float fbxSsim = 0.0f, fbxLum = 0.0f;
        if (!renderParityPair(fbxSc, fbxSc.ActiveCamera(), 4u, 2, "FBX", &cwFbx, &oxFbx, &fbxRmse,
                              &fbxSsim, &fbxLum)) {
            return false;
        }
        const Vec3f fbxCenterPx = PixelRgb(cwFbx.color, kW, 24u, 12u);
        TEST_ASSERT(fbxLum > 0.05f && fbxCenterPx.y > fbxCenterPx.x * 1.5f,
                    "FBX ASCII scene did not render green lit quad");

        const std::filesystem::path stlPath = workDir / "p33_bin.stl";
        const TempFileGuard gStl(stlPath.string());
        std::vector<uint8_t> stlBytes(84u, 0u);
        const char* hdrTxt = "solid p33_binary_stl_oracle";
        std::memcpy(stlBytes.data(), hdrTxt, std::strlen(hdrTxt));
        const uint32_t stlTriCount = 2u;
        std::memcpy(stlBytes.data() + 80u, &stlTriCount, 4u);
        auto appendF32 = [&](float v) {
            uint8_t b[4]{};
            std::memcpy(b, &v, 4u);
            stlBytes.insert(stlBytes.end(), b, b + 4u);
        };
        auto appendTri = [&](float x0, float y0, float z0, float x1, float y1, float z1, float x2,
                             float y2, float z2) {
            appendF32(0.0f);
            appendF32(0.0f);
            appendF32(1.0f);
            appendF32(x0);
            appendF32(y0);
            appendF32(z0);
            appendF32(x1);
            appendF32(y1);
            appendF32(z1);
            appendF32(x2);
            appendF32(y2);
            appendF32(z2);
            stlBytes.push_back(0u);
            stlBytes.push_back(0u);
        };
        appendTri(-1.5f, -1.0f, 0.0f, 1.5f, -1.0f, 0.0f, 1.5f, 1.0f, 0.0f);
        appendTri(-1.5f, -1.0f, 0.0f, 1.5f, 1.0f, 0.0f, -1.5f, 1.0f, 0.0f);
        TEST_ASSERT(WriteBinaryFile(stlPath, stlBytes.data(), stlBytes.size()),
                    "write p33_bin.stl");
        SceneData stlSc;
        TEST_ASSERT(LoadSceneFromFile(stlPath.string(), &stlSc),
                    "LoadSceneFromFile p33_bin.stl failed");
        GpuAovRenderResult cwStl, oxStl;
        float stlSsim = 0.0f, stlLum = 0.0f;
        if (!renderParityPair(stlSc, stlSc.ActiveCamera(), 4u, 2, "STL", &cwStl, &oxStl, &stlRmse,
                              &stlSsim, &stlLum)) {
            return false;
        }
        TEST_ASSERT(stlLum > 0.05f, "Binary STL rendered black");
    }

    std::printf("[PASS] TestP33SceneLoadersRenderGpuOracle "
                "(glTF_unlit_rmse=%.5f glTF_varA_rmse=%.5f varAB_ssim=%.4f glTF_dt_ratio=%.2fx "
                "pbrt_rmse=%.5f pbrt_ssim=%.5f usd_rmse=%.5f usd_recvLum=%.3f "
                "mtlx_rmse=%.5f mtlx_specDiff=%.3f mtlx_specSsim=%.4f "
                "obj_rmse=%.5f ply_rmse=%.5f fbx_rmse=%.5f stl_rmse=%.5f)\n",
                gltfUnlitRmse, gltfVarARmse, gltfVariantSsim, gltfDtRatio, pbrtRmse, pbrtSsim,
                usdRmse, usdRecvLum, mtlxRmse, mtlxSpecRelDiff, mtlxSpecSsim, objRmse, plyRmse,
                fbxRmse, stlRmse);
    return true;
#endif
}

} // namespace pbrt_tests
