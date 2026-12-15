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

bool TestP31MergeAutoFrameAndMicroTriOracle() {
    using namespace pbrt;
    std::printf("Running TestP31MergeAutoFrameAndMicroTriOracle...\n");

    const std::string tmpDir = std::filesystem::temp_directory_path().string();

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

        if (!WriteBinaryFile(binPath, bin)) return false;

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
        return WriteTextFile(gltfPath, buf);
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
        TEST_ASSERT(WriteTextFile(iesPath, iesData), "Failed writing test IES profile");
        const std::string pbrtSrc =
            "WorldBegin\n"
            "LightSource \"goniometric\" \"string filename\" \"test_p31_profile.ies\" "
            "\"rgb I\" [5 5 5]\n"
            "Material \"coateddiffuse\" \"rgb reflectance\" [0.2 0.7 0.3] \"float roughness\" 0.1\n"
            "Shape \"curve\" \"point3 P\" [0 0 0 0 1 0 0 2 0 0 3 0] \"float width0\" 0.2 \"float "
            "width1\" 0.1\n"
            "WorldEnd\n";
        TEST_ASSERT(WriteTextFile(pbrtMerge, pbrtSrc), "Failed writing test PBRT merge scene");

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
        for (const auto& tri : microScene.mesh.shading) {
            const Normal3f& gn = tri.geomNormal;
            TEST_ASSERT(IsFinite(gn) && fabsf(Length(gn) - 1.0f) < 1e-5f && gn.z > 0.9999f,
                        "AddTriangle micro-triangle produced invalid geometric normal");
        }

        const std::string objPath = tmpDir + "/test_p31_micro.obj";
        const std::string plyPath = tmpDir + "/test_p31_micro.ply";
        const std::string pbrtPath = tmpDir + "/test_p31_micro.pbrt";
        const std::string usdPath = tmpDir + "/test_p31_micro.usda";
        TempFileGuard gObj(objPath), gPly(plyPath), gPbrt(pbrtPath), gUsd(usdPath);

        TEST_ASSERT(WriteTextFile(objPath, "v 0 0 0\n"
                                           "v 0.00005 0 0\n"
                                           "v 0 0.00005 0\n"
                                           "v 1 0 0\n"
                                           "v 2 0 0\n"
                                           "f 1 2 3\n"
                                           "f 1 4 5\n"),
                    "Failed writing micro OBJ");
        TEST_ASSERT(WriteTextFile(plyPath, "ply\n"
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
        TEST_ASSERT(WriteTextFile(pbrtPath, "WorldBegin\n"
                                            "Material \"matte\" \"rgb Kd\" [0.7 0.7 0.7]\n"
                                            "Shape \"trianglemesh\" \"point P\" "
                                            "[0 0 0 0.00005 0 0 0 0.00005 0 1 0 0 2 0 0] "
                                            "\"integer indices\" [0 1 2 0 3 4]\n"
                                            "WorldEnd\n"),
                    "Failed writing micro PBRT");
        TEST_ASSERT(
            WriteTextFile(
                usdPath,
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
        TEST_ASSERT(WriteTextFile(pA, srcA) && WriteTextFile(pB, srcB),
                    "Failed writing test PBRT files");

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
        cyc.groupInstances.push_back(HostGroupInstance{
            0u, Mat4f::Identity(), kNoMaterialOverride, kVisAll, 0xFFFFFFFFu, {}});
        cyc.groupInstances.push_back(HostGroupInstance{
            2u, Mat4f::Identity(), kNoMaterialOverride, kVisAll, 0xFFFFFFFFu, {}});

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
        dst.groupInstances.push_back(HostGroupInstance{0u,
                                                       Mat4f::Translate(Vec3f(-2.0f, 0.0f, 0.0f)),
                                                       kNoMaterialOverride,
                                                       kVisAll,
                                                       0xFFFFFFFFu,
                                                       {}});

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

} // namespace pbrt_tests
