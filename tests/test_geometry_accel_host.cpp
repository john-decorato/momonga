#include "test_harness.hpp"

#include "accel/bvh_cache.hpp"
#include "accel/bvh_common.cuh"
#include "accel/cwbvh_traversal.cuh"
#include "core/math.cuh"
#include "materials/material.cuh"
#include "sampling/sampler.cuh"
#include "scene/builtin_scenes.hpp"
#include "scene/loaders/obj_loader.hpp"
#include "scene/loaders/pbrt_loader.hpp"
#include "scene/loaders/ply_loader.hpp"
#include "scene/loaders/usd_loader.hpp"
#include "scene/scene_geometry.hpp"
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

} // namespace pbrt_tests
