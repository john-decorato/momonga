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

} // namespace pbrt_tests
