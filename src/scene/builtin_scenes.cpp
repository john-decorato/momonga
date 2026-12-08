#include "scene/builtin_scenes.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace pbrt {

namespace {

SceneData BuildCornellScene() {
    SceneData s;
    s.name = "cornell";
    s.enableSky = false;
    s.defaultCamera.position = Point3f(0.0f, 1.0f, 3.45f);
    s.defaultCamera.lookAt = Point3f(0.0f, 1.0f, 0.0f);
    s.defaultCamera.up = Vec3f(0.0f, 1.0f, 0.0f);
    s.defaultCamera.vfovDeg = 40.0f;

    uint32_t mWhite = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeMatteMaterial(Vec3f(0.73f, 0.73f, 0.73f)));
    uint32_t mRed = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeMatteMaterial(Vec3f(0.65f, 0.05f, 0.05f)));
    uint32_t mGreen = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeMatteMaterial(Vec3f(0.12f, 0.45f, 0.15f)));
    uint32_t mLight = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));
    uint32_t mGlass = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeGlassMaterial(Vec3f(0.96f, 0.99f, 0.99f), 1.5f, 0.0f));
    uint32_t mGold = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(
        MakeMetalMaterial(Vec3f(0.18f, 0.42f, 1.37f), Vec3f(3.42f, 2.35f, 1.77f), 0.12f));
    uint32_t mMirror = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeMirrorMaterial(Vec3f(0.95f, 0.95f, 0.95f)));

    // Cornell Box: [-1, 1] x [0, 2] x [-1, 1]
    // Floor (+Y)
    AddQuad(s, {-1.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 1.0f}, {1.0f, 0.0f, -1.0f}, {-1.0f, 0.0f, -1.0f},
            mWhite);
    // Ceiling (-Y)
    AddQuad(s, {-1.0f, 2.0f, -1.0f}, {1.0f, 2.0f, -1.0f}, {1.0f, 2.0f, 1.0f}, {-1.0f, 2.0f, 1.0f},
            mWhite);
    // Back wall (+Z)
    AddQuad(s, {-1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, -1.0f}, {1.0f, 2.0f, -1.0f}, {-1.0f, 2.0f, -1.0f},
            mWhite);
    // Left wall (+X, red)
    AddQuad(s, {-1.0f, 0.0f, 1.0f}, {-1.0f, 0.0f, -1.0f}, {-1.0f, 2.0f, -1.0f}, {-1.0f, 2.0f, 1.0f},
            mRed);
    // Right wall (-X, green)
    AddQuad(s, {1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 1.0f}, {1.0f, 2.0f, 1.0f}, {1.0f, 2.0f, -1.0f},
            mGreen);

    // Ceiling Area Light facing -Y
    AddQuad(s, {-0.32f, 1.995f, -0.32f}, {0.32f, 1.995f, -0.32f}, {0.32f, 1.995f, 0.32f},
            {-0.32f, 1.995f, 0.32f}, mLight, Vec3f(18.0f, 16.5f, 14.0f));

    // Tall rotated diffuse box + mirror sphere on top? Keep tall box + short pedestal + glass/gold
    // spheres
    AddBox(s, {-0.68f, 0.0f, -0.62f}, {-0.08f, 1.22f, -0.02f}, {-0.38f, 0.0f, -0.32f}, 20.0f,
           mWhite);
    AddBox(s, {0.06f, 0.0f, 0.02f}, {0.66f, 0.56f, 0.62f}, {0.36f, 0.0f, 0.32f}, -18.0f, mWhite);

    // Glass sphere on short box
    AddSphere(s, {0.36f, 0.84f, 0.32f}, 0.28f, mGlass, 48, 24);
    // Gold GGX metal sphere on floor in front left
    AddSphere(s, {-0.38f, 0.26f, 0.42f}, 0.26f, mGold, 48, 24);
    // Small mirror sphere on tall box
    AddSphere(s, {-0.38f, 1.44f, -0.32f}, 0.22f, mMirror, 40, 20);

    return s;
}

SceneData BuildMaterialsScene() {
    SceneData s;
    s.name = "materials";
    s.enableSky = true;
    s.skyIntensity = 0.85f;
    s.defaultCamera.position = Point3f(0.0f, 2.3f, 6.2f);
    s.defaultCamera.lookAt = Point3f(0.0f, 0.85f, 0.0f);
    s.defaultCamera.up = Vec3f(0.0f, 1.0f, 0.0f);
    s.defaultCamera.vfovDeg = 38.0f;

    uint32_t mFloorA = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeMatteMaterial(Vec3f(0.28f, 0.30f, 0.33f), 0.35f));
    uint32_t mFloorB = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeMatteMaterial(Vec3f(0.58f, 0.58f, 0.58f), 0.25f));
    uint32_t mLight = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));

    // 6 showcase materials
    uint32_t mOren = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeMatteMaterial(Vec3f(0.75f, 0.24f, 0.18f), 0.65f));
    uint32_t mPlastic = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(
        MakePlasticMaterial(Vec3f(0.14f, 0.38f, 0.78f), Vec3f(0.6f, 0.6f, 0.6f), 0.16f, 1.5f));
    uint32_t mCopper = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(
        MakeMetalMaterial(Vec3f(0.27f, 0.68f, 1.22f), Vec3f(3.60f, 2.63f, 2.29f), 0.10f));
    uint32_t mRoughAl = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(
        MakeMetalMaterial(Vec3f(1.35f, 0.96f, 0.52f), Vec3f(7.47f, 6.40f, 5.30f), 0.28f));
    uint32_t mSmoothGlass = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeGlassMaterial(Vec3f(0.92f, 0.99f, 0.96f), 1.52f, 0.0f));
    uint32_t mRoughGlass = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeGlassMaterial(Vec3f(0.95f, 0.85f, 0.72f), 1.52f, 0.16f));

    // Checkered ground plane (12 x 12 tiles)
    for (int iz = -6; iz < 6; ++iz) {
        for (int ix = -6; ix < 6; ++ix) {
            float x0 = static_cast<float>(ix);
            float z0 = static_cast<float>(iz);
            uint32_t mat = ((ix + iz) & 1) ? mFloorA : mFloorB;
            AddQuad(s, {x0, 0.0f, z0 + 1.0f}, {x0 + 1.0f, 0.0f, z0 + 1.0f}, {x0 + 1.0f, 0.0f, z0},
                    {x0, 0.0f, z0}, mat);
        }
    }

    // 6 spheres in 2 rows
    uint32_t mats[6] = {mOren, mPlastic, mCopper, mRoughAl, mSmoothGlass, mRoughGlass};
    for (int i = 0; i < 6; ++i) {
        int col = i % 3;
        int row = i / 3;
        float x = (static_cast<float>(col) - 1.0f) * 1.65f;
        float z = (row == 0) ? 0.85f : -0.95f;
        AddSphere(s, {x, 0.65f, z}, 0.65f, mats[i], 56, 28);
    }

    // Warm key light (right-top) & cool fill light (left-top)
    AddQuad(s, {2.8f, 3.6f, 1.5f}, {4.2f, 3.6f, 1.5f}, {4.2f, 3.6f, -0.5f}, {2.8f, 3.6f, -0.5f},
            mLight, Vec3f(14.0f, 11.5f, 8.5f));
    AddQuad(s, {-4.0f, 3.2f, -0.5f}, {-2.6f, 3.2f, -0.5f}, {-2.6f, 3.2f, 1.5f}, {-4.0f, 3.2f, 1.5f},
            mLight, Vec3f(6.0f, 8.0f, 12.0f));

    return s;
}

SceneData BuildManyLightsScene() {
    SceneData s;
    s.name = "many_lights";
    s.enableSky = false;
    s.defaultCamera.position = Point3f(0.0f, 4.5f, 10.5f);
    s.defaultCamera.lookAt = Point3f(0.0f, 0.9f, 0.0f);
    s.defaultCamera.up = Vec3f(0.0f, 1.0f, 0.0f);
    s.defaultCamera.vfovDeg = 44.0f;

    uint32_t mFloor = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeMatteMaterial(Vec3f(0.45f, 0.45f, 0.47f), 0.35f));
    uint32_t mWall = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeMatteMaterial(Vec3f(0.62f, 0.60f, 0.58f), 0.25f));
    uint32_t mPrincipled = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakePrincipledMaterial(Vec3f(0.72f, 0.78f, 0.85f), 0.75f, 0.18f));
    uint32_t mGlass = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeGlassMaterial(Vec3f(0.95f, 0.98f, 1.0f), 1.5f, 0.0f));
    uint32_t mLight = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));

    // Gallery floor & back wall
    AddQuad(s, {-8.0f, 0.0f, 8.0f}, {8.0f, 0.0f, 8.0f}, {8.0f, 0.0f, -8.0f}, {-8.0f, 0.0f, -8.0f},
            mFloor);
    AddQuad(s, {-8.0f, 0.0f, -8.0f}, {8.0f, 0.0f, -8.0f}, {8.0f, 6.0f, -8.0f}, {-8.0f, 6.0f, -8.0f},
            mWall);

    // Geometric pillars & spheres across a 4x4 grid
    for (int gz = 0; gz < 4; ++gz) {
        for (int gx = 0; gx < 4; ++gx) {
            float x = (static_cast<float>(gx) - 1.5f) * 3.0f;
            float z = (static_cast<float>(gz) - 1.5f) * 3.0f;
            float h = 0.6f + 0.35f * static_cast<float>((gx + gz) % 3);
            AddBox(s, {x - 0.55f, 0.0f, z - 0.55f}, {x + 0.55f, h, z + 0.55f}, {x, 0.0f, z},
                   static_cast<float>((gx * 17 + gz * 29) % 45), mWall);
            uint32_t sphereMat = ((gx + gz) % 2 == 0) ? mPrincipled : mGlass;
            AddSphere(s, {x, h + 0.45f, z}, 0.45f, sphereMat, 36, 18);
        }
    }

    // 64 emissive area light panels (8 x 8 ceiling array -> 128 emissive triangles)
    for (int lz = 0; lz < 8; ++lz) {
        for (int lx = 0; lx < 8; ++lx) {
            float x = (static_cast<float>(lx) - 3.5f) * 1.75f;
            float z = (static_cast<float>(lz) - 3.5f) * 1.75f;
            float y = 4.6f + 0.4f * sinf(static_cast<float>(lx + lz));
            float r = 0.25f;
            // Varied color temperature across lights + one bright hero cluster
            float warm = static_cast<float>(lx) / 7.0f;
            float cool = static_cast<float>(lz) / 7.0f;
            float boost = (lx == 4 && lz == 4) ? 4.5f : 1.0f;
            Vec3f rad = boost * Vec3f(3.0f + 5.0f * warm, 3.5f, 3.0f + 5.0f * cool);
            AddQuad(s, {x - r, y, z - r}, {x + r, y, z - r}, {x + r, y, z + r}, {x - r, y, z + r},
                    mLight, rad);
        }
    }

    return s;
}

SceneData BuildVolumesScene() {
    SceneData s;
    s.name = "volumes";
    s.enableSky = true;
    s.skyIntensity = 0.25f;
    s.usePhysicalSky = true;
    s.physicalSky.sunElevationDeg = 22.0f;
    s.physicalSky.sunAzimuthDeg = 40.0f;
    s.defaultCamera.position = Point3f(0.0f, 1.55f, 4.8f);
    s.defaultCamera.lookAt = Point3f(0.0f, 1.0f, 0.0f);
    s.defaultCamera.up = Vec3f(0.0f, 1.0f, 0.0f);
    s.defaultCamera.vfovDeg = 42.0f;

    uint32_t mFloor = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeMatteMaterial(Vec3f(0.45f, 0.44f, 0.42f)));
    uint32_t mWall = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeMatteMaterial(Vec3f(0.28f, 0.30f, 0.34f)));

    AddQuad(s, {-4.5f, 0.0f, 4.5f}, {4.5f, 0.0f, 4.5f}, {4.5f, 0.0f, -4.5f}, {-4.5f, 0.0f, -4.5f},
            mFloor);
    AddQuad(s, {-4.5f, 0.0f, -2.5f}, {4.5f, 0.0f, -2.5f}, {4.5f, 3.5f, -2.5f}, {-4.5f, 3.5f, -2.5f},
            mWall);

    // Directional sun spotlight & warm spotlight for volumetric god-rays
    GpuPunctualLight spot{};
    spot.type = static_cast<uint32_t>(PunctualLightType::kSpot);
    spot.position = Point3f(-2.6f, 3.4f, 1.8f);
    spot.direction = Normalize(Point3f(0.2f, 0.4f, 0.0f) - spot.position);
    spot.colorIntensity = Vec3f(1.0f, 0.94f, 0.84f) * 35.0f;
    spot.cosOuter = std::cos(Radians(32.0f));
    spot.cosInner = std::cos(Radians(18.0f));
    s.punctualLights.push_back(spot);

    // Light atmospheric forward-scattering haze (bounded box around hero region)
    s.media.push_back(MakeBoundedHomogeneousMedium(Point3f(-4.5f, 0.0f, -2.5f),
                                                   Point3f(4.5f, 3.5f, 4.5f), Vec3f(0.003f),
                                                   Vec3f(0.022f), 0.55f));

    // Heterogeneous FBM Cloud (left hero)
    HostVolumeGrid cloudVol = MakeProceduralCloudVolume(48u, 48u, 48u, Point3f(-1.9f, 0.35f, -0.7f),
                                                        Point3f(-0.1f, 2.15f, 1.1f), 1337u);
    GpuMedium cloudMed{};
    cloudMed.type = static_cast<uint32_t>(MediumType::kHeterogeneousGrid);
    cloudMed.sigmaA = Vec3f(0.04f);
    cloudMed.sigmaS = Vec3f(3.2f);
    cloudMed.g = 0.55f;
    cloudMed.densityScale = 1.0f;
    cloudMed.densityTexId = static_cast<int32_t>(s.volumes.size());
    s.volumes.push_back(std::move(cloudVol));
    s.media.push_back(cloudMed);

    // Heterogeneous Blackbody Fire & Soot Plume (right hero)
    HostVolumeGrid fireVol = MakeProceduralFireVolume(48u, 64u, 48u, Point3f(0.3f, 0.0f, -0.6f),
                                                      Point3f(1.8f, 2.2f, 0.9f), 4242u);
    GpuMedium fireMed{};
    fireMed.type = static_cast<uint32_t>(MediumType::kHeterogeneousGrid);
    fireMed.sigmaA = Vec3f(1.4f);
    fireMed.sigmaS = Vec3f(1.2f);
    fireMed.g = 0.25f;
    fireMed.densityScale = 1.0f;
    fireMed.blackbodyTempScale = 3400.0f;
    fireMed.blackbodyIntensity = 7.5f;
    fireMed.densityTexId = static_cast<int32_t>(s.volumes.size());
    s.volumes.push_back(std::move(fireVol));
    s.media.push_back(fireMed);

    return s;
}

SceneData BuildShowcaseScene() {
    SceneData s;
    s.name = "showcase";
    s.defaultCamera.position = Point3f(0.0f, 1.35f, 4.4f);
    s.defaultCamera.lookAt = Point3f(0.0f, 0.72f, 0.0f);
    s.defaultCamera.up = Vec3f(0.0f, 1.0f, 0.0f);
    s.defaultCamera.vfovDeg = 42.0f;
    s.hasCamera = true;

    s.enableSky = true;
    s.usePhysicalSky = true;
    s.skyIntensity = 1.15f;
    s.physicalSky.sunElevationDeg = 28.0f;
    s.physicalSky.sunAzimuthDeg = 35.0f;
    s.physicalSky.turbidity = 2.2f;

    // 0: Procedural 3D FBM marble floor
    GpuProceduralNode marbleNode{};
    marbleNode.type = static_cast<uint32_t>(ProceduralNodeType::kFbm3D);
    marbleNode.mode = 1u;
    marbleNode.octaves = 4u;
    marbleNode.scale = 1.8f;
    marbleNode.colorA = Vec3f(0.18f, 0.19f, 0.22f);
    marbleNode.colorB = Vec3f(0.86f, 0.83f, 0.77f);
    uint32_t marbleIdx = static_cast<uint32_t>(s.proceduralNodes.size());
    s.proceduralNodes.push_back(marbleNode);

    uint32_t mFloor = static_cast<uint32_t>(s.materials.size());
    GpuMaterial matFloor = MakePrincipledMaterial(Vec3f(1.0f), 0.0f, 0.25f);
    matFloor.flags |= kMatFlagProcedural;
    matFloor.proceduralNodeIdx = static_cast<int32_t>(marbleIdx);
    s.materials.push_back(matFloor);

    // 1: Dispersive crystal glass sphere (Center)
    uint32_t mDispGlass = static_cast<uint32_t>(s.materials.size());
    GpuMaterial matDisp = MakeGlassMaterial(Vec3f(0.96f, 0.99f, 1.0f), 1.62f, 0.0f);
    matDisp.dispersionAbbe = 26.0f;
    s.materials.push_back(matDisp);

    // 2: Iridescent clearcoat metal sphere (Left)
    uint32_t mIridescent = static_cast<uint32_t>(s.materials.size());
    GpuMaterial matIrid = MakePrincipledMaterial(Vec3f(0.24f, 0.48f, 0.88f), 0.92f, 0.14f);
    matIrid.clearcoat = 0.9f;
    matIrid.clearcoatRoughness = 0.05f;
    matIrid.iridescence = 0.85f;
    matIrid.iridescenceIor = 1.45f;
    matIrid.iridescenceThicknessNm = 420.0f;
    s.materials.push_back(matIrid);

    // 3: Random-walk SSS jade sphere (Right)
    uint32_t mJadeSss = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(
        MakeSubsurfaceMaterial(Vec3f(0.22f, 0.76f, 0.48f), Vec3f(0.06f, 0.14f, 0.09f), 1.45f));

    // 4: Sheen velvet plinth + curves hair material
    uint32_t mVelvet = static_cast<uint32_t>(s.materials.size());
    GpuMaterial matVelvet = MakeMatteMaterial(Vec3f(0.45f, 0.08f, 0.14f), 0.2f);
    matVelvet.sheenColor = Vec3f(0.95f, 0.55f, 0.65f);
    matVelvet.sheenRoughness = 0.35f;
    s.materials.push_back(matVelvet);

    uint32_t mHair = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeHairMaterial(0.35f, 0.6f, 0.25f, 0.25f));

    uint32_t mLight = static_cast<uint32_t>(s.materials.size());
    s.materials.push_back(MakeMatteMaterial(Vec3f(0.0f)));

    // Ground plane
    AddQuad(s, Point3f(-6.0f, 0.0f, 6.0f), Point3f(6.0f, 0.0f, 6.0f), Point3f(6.0f, 0.0f, -6.0f),
            Point3f(-6.0f, 0.0f, -6.0f), mFloor);
    // Hero trio
    AddSphere(s, Point3f(0.0f, 0.58f, 0.25f), 0.58f, mDispGlass, 48, 24);
    AddSphere(s, Point3f(-1.45f, 0.52f, -0.25f), 0.52f, mIridescent, 48, 24);
    AddSphere(s, Point3f(1.45f, 0.52f, -0.25f), 0.52f, mJadeSss, 48, 24);
    // Sheen pedestal + analytic gold spheres + cubic Bezier curves
    AddBox(s, Point3f(-0.55f, 0.0f, -1.65f), Point3f(0.55f, 0.45f, -0.95f), Point3f(0.0f), 15.0f,
           mVelvet);

    GpuSpherePrim analyticGold{};
    analyticGold.center = Point3f(0.0f, 0.72f, -1.30f);
    analyticGold.radius = 0.27f;
    analyticGold.matId = mIridescent;
    s.spherePrims.push_back(analyticGold);

    for (int i = 0; i < 6; ++i) {
        float xOff = -0.35f + 0.14f * static_cast<float>(i);
        GpuCurve strand{};
        strand.p0 = Point3f(xOff, 0.45f, -1.30f);
        strand.p1 = Point3f(xOff + 0.06f, 0.78f, -1.25f);
        strand.p2 = Point3f(xOff - 0.05f, 1.05f, -1.18f);
        strand.p3 = Point3f(xOff + 0.02f, 1.25f, -1.12f);
        strand.w0 = 0.018f;
        strand.w1 = 0.004f;
        strand.matId = mHair;
        s.curves.push_back(strand);
    }

    // Overhead studio fill light + bright bloom accent quad
    AddQuad(s, Point3f(-1.2f, 3.6f, -0.6f), Point3f(1.2f, 3.6f, -0.6f), Point3f(1.2f, 3.6f, 1.2f),
            Point3f(-1.2f, 3.6f, 1.2f), mLight, Vec3f(7.5f, 7.2f, 6.8f));
    AddQuad(s, Point3f(-2.5f, 1.8f, -2.8f), Point3f(-1.7f, 1.8f, -2.8f),
            Point3f(-1.7f, 2.5f, -2.8f), Point3f(-2.5f, 2.5f, -2.8f), mLight,
            Vec3f(14.0f, 10.5f, 6.0f));

    // Subtle atmospheric forward-scattering haze
    s.media.push_back(MakeBoundedHomogeneousMedium(Point3f(-5.0f, 0.0f, -5.0f),
                                                   Point3f(5.0f, 4.0f, 5.0f), Vec3f(0.002f),
                                                   Vec3f(0.018f), 0.55f));
    return s;
}

} // namespace

SceneData CreateBuiltinScene(BuiltinSceneId id) {
    switch (id) {
    case BuiltinSceneId::kCornell:
        return BuildCornellScene();
    case BuiltinSceneId::kMaterials:
        return BuildMaterialsScene();
    case BuiltinSceneId::kManyLights:
        return BuildManyLightsScene();
    case BuiltinSceneId::kVolumes:
        return BuildVolumesScene();
    case BuiltinSceneId::kShowcase:
        return BuildShowcaseScene();
    }
    return BuildCornellScene();
}

BuiltinSceneId ParseSceneName(const std::string& name) {
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "materials" || lower == "material") return BuiltinSceneId::kMaterials;
    if (lower == "many_lights" || lower == "manylights") return BuiltinSceneId::kManyLights;
    if (lower == "volumes" || lower == "volume") return BuiltinSceneId::kVolumes;
    if (lower == "showcase") return BuiltinSceneId::kShowcase;
    return BuiltinSceneId::kCornell;
}

const char* SceneIdToName(BuiltinSceneId id) {
    switch (id) {
    case BuiltinSceneId::kCornell:
        return "cornell";
    case BuiltinSceneId::kMaterials:
        return "materials";
    case BuiltinSceneId::kManyLights:
        return "many_lights";
    case BuiltinSceneId::kVolumes:
        return "volumes";
    case BuiltinSceneId::kShowcase:
        return "showcase";
    }
    return "cornell";
}

} // namespace pbrt
