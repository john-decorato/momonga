#include "scene/loaders/pbrt_loader_internal.hpp"

namespace pbrt {
namespace pbrt_detail {

namespace {

bool ResolvePbrtDisplacementTexture(const PbrtMatDisplacement& d, PbrtTexMap& texMap,
                                    SceneTextureCache& texCache, SceneData* sc, const fs::path& dir,
                                    HostTexture* outTex) {
    if (!d.desc.valid || !sc || !outTex) return false;
    auto copyId = [&](int32_t id) {
        if (id >= 0 && static_cast<size_t>(id) < sc->textures.size()) {
            *outTex = sc->textures[static_cast<size_t>(id)];
            return true;
        }
        return false;
    };
    if (!d.texRef.empty()) {
        if (auto it = texMap.find(d.texRef);
            it != texMap.end() && copyId(EnsurePbrtImageUploaded(it->second, dir, texCache, sc)))
            return true;
    }
    const std::string& raw = !d.desc.mapPath.empty() ? d.desc.mapPath : d.texRef;
    if (IsUdimTexturePattern(raw))
        return copyId(LoadSceneTextureRelativeOrRaw(texCache, raw, dir, false, &sc->textures,
                                                    TextureWrap::kClamp));
    return LoadTextureRelativeOrRaw(raw, dir, false, outTex);
}

uint32_t PushExtraPrimTransform(SceneData* out, const Mat4f& o2w) {
    GpuExtraPrimTransform xf{};
    const Mat4f inv = o2w.Inverse();
    for (int k = 0; k < 12; ++k) {
        xf.objToWorld[k] = o2w.m[k];
        xf.worldToObj[k] = inv.m[k];
    }
    out->extraPrimTransforms.push_back(xf);
    return static_cast<uint32_t>(out->extraPrimTransforms.size() - 1u);
}

uint32_t PushExtraPrimMotion(SceneData* out, const Mat4f& s, const Mat4f& e, float t0, float t1) {
    out->extraPrimMotion.push_back(
        {DecomposeAffine3x4ToSRT(s.Data(), t0), DecomposeAffine3x4ToSRT(e.Data(), t1)});
    return static_cast<uint32_t>(out->extraPrimMotion.size() - 1u);
}

void EmitTriIntoMesh(HostTriangleMesh* mesh, const Point3f& v0, const Point3f& v1,
                     const Point3f& v2, const Normal3f& n0, const Normal3f& n1, const Normal3f& n2,
                     const Vec2f& uv0, const Vec2f& uv1, const Vec2f& uv2, uint32_t matId,
                     int32_t lightId, bool alphaTested) {
    Normal3f gn(0.0f);
    if (ComputeTriangleGeomNormal(v0, v1, v2, &gn))
        AppendMeshTriangle(mesh, v0, v1, v2, n0, n1, n2, uv0, uv1, uv2, matId, lightId, alphaTested,
                           gn);
}

uint32_t GetOrCloneEmissiveMaterial(SceneData* out, std::map<EmissiveMatKey, uint32_t>& cache,
                                    uint32_t baseMatId, const Vec3f& emission, int32_t spdId,
                                    bool doubleSided) {
    const EmissiveMatKey key{baseMatId, emission, spdId, doubleSided};
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    const uint32_t cid = CloneMaterialWithProcedural(out, baseMatId);
    GpuMaterialExt& ext = out->EnsureMaterialExt(cid);
    ext.emissionColor = emission;
    ext.emissionScale = 1.0f;
    if (cid < out->materials.size())
        out->materials[cid].flags |= kMatFlagHasExt | (doubleSided ? kMatFlagDoubleSided : 0u);
    return cache[key] = cid;
}

void EmitTriTarget(SceneData* out, PbrtObjectTemplate* activeObj, uint32_t emitObjMat,
                   const Point3f& v0, const Point3f& v1, const Point3f& v2, const Normal3f& n0,
                   const Normal3f& n1, const Normal3f& n2, const Vec2f& uv0, const Vec2f& uv1,
                   const Vec2f& uv2, uint32_t matId, const Vec3f& emission, bool doubleSided,
                   bool alphaTested, const TriVertexExtra* extra = nullptr) {
    HostTriangleMesh* dst = activeObj ? &activeObj->mesh : &out->mesh;
    const size_t prev = dst->geom.size();
    if (activeObj) {
        const uint32_t em = (emitObjMat != kNoMaterialOverride) ? emitObjMat : matId;
        const bool isE = (Luminance(emission) > 0.0f) ||
                         ResolveMaterialEmission(*out, em, nullptr, nullptr, nullptr);
        EmitTriIntoMesh(&activeObj->mesh, v0, v1, v2, n0, n1, n2, uv0, uv1, uv2, em,
                        isE ? activeObj->nextAreaLightId : -1, alphaTested);
        if (isE && activeObj->mesh.geom.size() > prev) ++activeObj->nextAreaLightId;
    } else {
        const size_t prevL = out->areaLights.size();
        AddTriangle(*out, v0, v1, v2, n0, n1, n2, uv0, uv1, uv2, matId, emission);
        if (doubleSided)
            for (size_t li = prevL; li < out->areaLights.size(); ++li)
                out->areaLights[li].SetDoubleSided(true);
    }
    if (dst->geom.size() > prev) ForwardTriangleVertexExtra(dst, extra);
}

void PushTriMotionSample(SceneData* out, PbrtObjectTemplate* activeObj, size_t beforeTri,
                         const Vec3f& dv0, const Vec3f& dv1, const Vec3f& dv2, const Normal3f& dn0,
                         const Normal3f& dn1, const Normal3f& dn2) {
    auto& gMot = activeObj ? activeObj->triMotion : out->triMotion;
    auto& nMot = activeObj ? activeObj->triNormalMotion : out->triNormalMotion;
    if (gMot.size() < beforeTri) gMot.resize(beforeTri, TriGeomMotion{});
    if (nMot.size() < beforeTri) nMot.resize(beforeTri, TriNormalMotion{});
    gMot.push_back(TriGeomMotion{dv0, 0u, dv1, 0u, dv2, 0u});
    nMot.push_back(TriNormalMotion{dn0, 0u, dn1, 0u, dn2, 0u});
    if (activeObj) activeObj->hasTriMotion = true;
}

void AppendTriMotionRange(SceneData* out, PbrtObjectTemplate* activeObj, size_t sT, size_t eT,
                          const Mat4f& s2e) {
    if (eT <= sT) return;
    const Mat4f dInv = s2e.Inverse();
    const HostTriangleMesh* dst = activeObj ? &activeObj->mesh : &out->mesh;
    for (size_t ti = sT; ti < eT; ++ti) {
        const TriGeom& tg = dst->geom[ti];
        const TriShading& ts = dst->shading[ti];
        PushTriMotionSample(out, activeObj, ti, s2e.TransformPoint(tg.v0) - tg.v0,
                            s2e.TransformPoint(tg.v1) - tg.v1, s2e.TransformPoint(tg.v2) - tg.v2,
                            s2e.TransformNormal(ts.n0, dInv) - ts.n0,
                            s2e.TransformNormal(ts.n1, dInv) - ts.n1,
                            s2e.TransformNormal(ts.n2, dInv) - ts.n2);
    }
}

void TessellatePbrtSurface(const Mat4f& xf, bool flipW, bool revO, AnalyticPrimType type, float rad,
                           float pA, float pB, float phiDeg, uint32_t matId, const Vec3f& em,
                           bool dblSided, bool alphaT, SceneData* out, PbrtObjectTemplate* obj,
                           uint32_t emObjMat) {
    const float r = fmaxf(1e-6f, rad);
    const float phiMax = Radians(Clamp(phiDeg, 1e-3f, 360.0f));
    const Mat4f inv = xf.Inverse();
    auto emitOrd = [&](bool flip, const Point3f& a, const Point3f& b, const Point3f& c,
                       const Normal3f& na, const Normal3f& nb, const Normal3f& nc, const Vec2f& ta,
                       const Vec2f& tb, const Vec2f& tc) {
        EmitTriTarget(out, obj, emObjMat, a, flip ? c : b, flip ? b : c, na, flip ? nc : nb,
                      flip ? nb : nc, ta, flip ? tc : tb, flip ? tb : tc, matId, em, dblSided,
                      alphaT);
    };

    if (type == AnalyticPrimType::kDisk) {
        constexpr int kSeg = 32;
        const float h = pA;
        const float rIn = Clamp(pB, 0.0f, r);
        const Normal3f n = Normalize(xf.TransformNormal({0, 0, revO ? -1.0f : 1.0f}, inv));
        const Point3f ctr = xf.TransformPoint({0, 0, h});
        for (int i = 0; i < kSeg; ++i) {
            const float u0 = static_cast<float>(i) / kSeg;
            const float u1 = static_cast<float>(i + 1) / kSeg;
            const float a0 = u0 * phiMax;
            const float a1 = u1 * phiMax;
            const Point3f po0 = xf.TransformPoint({r * std::cos(a0), r * std::sin(a0), h});
            const Point3f po1 = xf.TransformPoint({r * std::cos(a1), r * std::sin(a1), h});
            if (rIn <= 1e-5f) {
                emitOrd(flipW, ctr, po0, po1, n, n, n, {u0, 1}, {u0, 0}, {u1, 0});
            } else {
                const Point3f pi0 = xf.TransformPoint({rIn * std::cos(a0), rIn * std::sin(a0), h});
                const Point3f pi1 = xf.TransformPoint({rIn * std::cos(a1), rIn * std::sin(a1), h});
                emitOrd(flipW, pi0, po0, po1, n, n, n, {u0, 1}, {u0, 0}, {u1, 0});
                emitOrd(flipW, pi0, po1, pi1, n, n, n, {u0, 1}, {u1, 0}, {u1, 1});
            }
        }
        return;
    }

    const bool isSph = (type == AnalyticPrimType::kPartialSphere);
    const int segU = isSph ? 48 : 36;
    const int segV = isSph ? 24 : 16;
    const float z0 = isSph ? Clamp(std::min(pA, pB), -r, r) : pA;
    const float z1 = isSph ? Clamp(std::max(pA, pB), z0, r) : pB;
    const float thMax = isSph ? std::acos(Clamp(z0 / r, -1.0f, 1.0f)) : 0.0f;
    const float thMin = isSph ? std::acos(Clamp(z1 / r, -1.0f, 1.0f)) : 0.0f;
    const bool fullSph = isSph && z0 <= -r + 1e-5f && z1 >= r - 1e-5f && phiDeg >= 360.0f - 1e-3f;

    auto eval = [&](float u, float v) -> std::pair<Point3f, Normal3f> {
        const float phi = u * phiMax;
        const float cp = std::cos(phi);
        const float sp = std::sin(phi);
        Point3f pL(0.0f);
        Normal3f nL(0, 0, 1);
        if (isSph) {
            const float th = Lerp(v, thMin, thMax);
            const float st = std::sin(th);
            nL = {st * cp, st * sp, std::cos(th)};
            pL = Point3f(Vec3f(nL) * r);
        } else if (type == AnalyticPrimType::kCylinder) {
            pL = {r * cp, r * sp, Lerp(v, z0, z1)};
            nL = {cp, sp, 0.0f};
        } else if (type == AnalyticPrimType::kCone) {
            const float rv = r * (1.0f - v);
            const float rvT = fmaxf(rv, r * 1e-3f);
            pL = {rv * cp, rv * sp, v * z0};
            nL = Normal3f(SafeNormalize(Cross(Vec3f(-phiMax * rvT * sp, phiMax * rvT * cp, 0.0f),
                                              Vec3f(-r * cp, -r * sp, z0)),
                                        Vec3f(cp, sp, 0.0f)));
        } else {
            const float z = Lerp(v, z0, z1);
            const float zM = (std::fabs(z1) > 1e-6f) ? z1 : 1.0f;
            const float rv = r * std::sqrt(fmaxf(0.0f, z / zM));
            pL = {rv * cp, rv * sp, z};
            nL = SafeNormalize(Normal3f(cp, sp, -rv / (2.0f * zM)), Normal3f(0, 0, 1));
        }
        Normal3f nW = SafeNormalize(xf.TransformNormal(nL, inv), Normal3f(0, 0, 1));
        return {xf.TransformPoint(pL), revO ? -nW : nW};
    };

    for (int iv = 0; iv < segV; ++iv) {
        const float v0 = static_cast<float>(iv) / segV;
        const float v1 = static_cast<float>(iv + 1) / segV;
        for (int iu = 0; iu < segU; ++iu) {
            const float u0 = static_cast<float>(iu) / segU;
            const float u1 = static_cast<float>(iu + 1) / segU;
            auto [p00, n00] = eval(u0, v0);
            auto [p10, n10] = eval(u1, v0);
            auto [p11, n11] = eval(u1, v1);
            auto [p01, n01] = eval(u0, v1);
            if (isSph) {
                auto emitSph = [&](const Point3f& a, const Point3f& b, const Point3f& c,
                                   const Normal3f& na, const Normal3f& nb, const Normal3f& nc,
                                   const Vec2f& ta, const Vec2f& tb, const Vec2f& tc) {
                    Normal3f gn(0.0f);
                    if (ComputeTriangleGeomNormal(a, b, c, &gn))
                        emitOrd(Dot(gn, na + nb + nc) < 0.0f, a, b, c, na, nb, nc, ta, tb, tc);
                };
                if (!fullSph || iv > 0)
                    emitSph(p00, p11, p10, n00, n11, n10, {u0, v0}, {u1, v1}, {u1, v0});
                if (!fullSph || iv < segV - 1)
                    emitSph(p00, p01, p11, n00, n01, n11, {u0, v0}, {u0, v1}, {u1, v1});
            } else {
                emitOrd(flipW, p00, p10, p11, n00, n10, n11, {u0, v0}, {u1, v0}, {u1, v1});
                emitOrd(flipW, p00, p11, p01, n00, n11, n01, {u0, v0}, {u1, v1}, {u0, v1});
            }
        }
    }
}

void HandlePbrtInfiniteLight(PbrtLoaderState& st, const PbrtParams& p, const fs::path& curDir,
                             const Mat4f& l2w) {
    const std::string mn = p.Str({"filename", "mapname"});
    Vec3f tint = p.Spec("l", Vec3f(1.0f)) * p.Spec("scale", Vec3f(1.0f));
    HostEnvMap env;
    std::string envPath;
    bool haveEnv = false;
    if (!mn.empty()) {
        envPath = ResolveAssetOrRaw(mn, curDir);
        haveEnv = LoadEnvMapFromFile(envPath, &env);
        if (!haveEnv && envPath != mn && LoadEnvMapFromFile(mn, &env)) {
            envPath = mn;
            haveEnv = true;
        }
        if (!haveEnv)
            std::fprintf(stderr, "[PBRT] Warning: failed to load infinite map '%s'\n", mn.c_str());
    } else {
        env = MakeConstantWhiteEnvMap();
        haveEnv = true;
    }
    if (!haveEnv) return;
    if (p.Has("illuminance")) {
        const Vec3f ill = p.Spec("illuminance", Vec3f(1.0f));
        double sumL = 0.0;
        double sumW = 0.0;
        const uint32_t w = std::max(1u, env.width);
        const uint32_t h = std::max(1u, env.height);
        for (uint32_t y = 0u; y < h; ++y) {
            const double wt = std::sin(kPi * (static_cast<float>(y) + 0.5f) / h);
            for (uint32_t x = 0u; x < w; ++x) {
                const size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
                if (idx + 2u < env.rgbaFloat.size()) {
                    sumL += Luminance({env.rgbaFloat[idx], env.rgbaFloat[idx + 1u],
                                       env.rgbaFloat[idx + 2u]}) *
                            wt;
                    sumW += wt;
                }
            }
        }
        const float avg = sumW > 0.0 ? std::max(1e-6f, static_cast<float>(sumL / sumW)) : 1.0f;
        const Vec3f nt = Luminance(tint) > 1e-8f ? (tint / (std::max(1e-6f, Luminance(tint)) * avg))
                                                 : Vec3f(1.0f);
        tint = (nt * ill) / kPi;
    }
    st.out->infiniteLights.push_back(
        {std::move(env), envPath, 1.0f, 0.0f, tint, Vec3f(0.0f), l2w, true});
}

void EmitHostMeshIntoPbrtTarget(PbrtLoaderState& st, const HostTriangleMesh& tm,
                                const HostTriangleMesh* endTm, bool flipW, uint32_t matOverride,
                                uint32_t emitObjMat, const Vec3f& emission, bool doubleSided,
                                bool forceAlpha) {
    HostTriangleMesh* dst = st.activeObj ? &st.activeObj->mesh : &st.out->mesh;
    const bool hasEx = (tm.vertexExtra.size() >= tm.geom.size());
    const bool hasMot = (endTm != nullptr && endTm->geom.size() == tm.geom.size());
    for (size_t k = 0u; k < tm.geom.size(); ++k) {
        const TriGeom& tg = tm.geom[k];
        const TriShading& ts = tm.shading[k];
        const size_t prev = dst->geom.size();
        TriVertexExtra ex{};
        if (hasEx) {
            ex = tm.vertexExtra[k];
            if (flipW) {
                std::swap(ex.tangent1, ex.tangent2);
                std::swap(ex.uv1_1, ex.uv1_2);
                std::swap(ex.vcol1, ex.vcol2);
            }
        }
        const uint32_t effMat = (matOverride != kNoMaterialOverride) ? matOverride : ts.matId;
        EmitTriTarget(st.out, st.activeObj, emitObjMat, tg.v0, flipW ? tg.v2 : tg.v1,
                      flipW ? tg.v1 : tg.v2, ts.n0, flipW ? ts.n2 : ts.n1, flipW ? ts.n1 : ts.n2,
                      ts.uv0, flipW ? ts.uv2 : ts.uv1, flipW ? ts.uv1 : ts.uv2, effMat, emission,
                      doubleSided, forceAlpha || ((tg.flags & kTriFlagAlphaMask) != 0u),
                      hasEx ? &ex : nullptr);
        if (hasMot && dst->geom.size() > prev) {
            const TriGeom& eg = endTm->geom[k];
            const TriShading& es = endTm->shading[k];
            PushTriMotionSample(st.out, st.activeObj, prev, eg.v0 - tg.v0,
                                flipW ? (eg.v2 - tg.v2) : (eg.v1 - tg.v1),
                                flipW ? (eg.v1 - tg.v1) : (eg.v2 - tg.v2), es.n0 - ts.n0,
                                flipW ? (es.n2 - ts.n2) : (es.n1 - ts.n1),
                                flipW ? (es.n1 - ts.n1) : (es.n2 - ts.n2));
        }
    }
}

uint32_t ApplyShapeMaterialOverrides(PbrtLoaderState& st, const PbrtParams& p, uint32_t matId) {
    int32_t inId = -1;
    int32_t outId = -1;
    st.ResolveMediumIds(&inId, &outId);
    matId = st.ApplyMediumPairToMat(matId, inId, outId);

    if (p.Has("alpha") && matId < st.out->materials.size()) {
        const uint32_t nid = CloneMaterialWithProcedural(st.out, matId);
        int32_t procOp = -1;
        ApplyPbrtAlphaParam(p, st.texMap, st.texCache, st.out, &st.out->materials[nid], &procOp);
        if (procOp >= 0) {
            BindProceduralChannel(
                &EnsureProceduralMaterialBinding(&st.out->proceduralBindings, nid),
                ProceduralChannel::kOpacity, procOp);
            st.out->materials[nid].flags |= kMatFlagProcedural;
        }
        matId = nid;
    }

    if (p.First({"normalmap", "bumpmap", "normalscale", "bumpscale"}) &&
        matId < st.out->materials.size()) {
        int32_t sB = -1;
        int32_t sN = -1;
        int32_t sPB = -1;
        int32_t sPN = -1;
        ApplyPbrtNormalAndBump(p, st.texMap, st.texCache, st.out, &sB, &sN, &sPB, &sPN);
        const float nSc = p.Flt({"normalscale", "bumpscale"}, 1.0f);
        const bool twoCh = (sN >= 0 && IsTwoChannelNormalTexture(st.out->textures, sN));
        const auto nk = std::make_tuple(matId, sB, sPB, sN, sPN, nSc, twoCh);
        if (auto it = st.shapeNormalCache.find(nk); it != st.shapeNormalCache.end())
            return it->second;

        const uint32_t nid = CloneMaterialWithProcedural(st.out, matId);
        GpuMaterial& nm = st.out->materials[nid];
        auto findB = [&](uint32_t m) -> HostProceduralMaterialBinding* {
            for (auto& b : st.out->proceduralBindings)
                if (b.matId == m) return &b;
            return nullptr;
        };
        if (sB >= 0) {
            nm.bumpTexId = sB;
            if (auto* pb = findB(nid))
                pb->channelNode[static_cast<size_t>(ProceduralChannel::kBump)] = -1;
        }
        if (sN >= 0) {
            BindNormalTextureWithFlags(&nm, st.out->textures, sN);
            if (auto* pb = findB(nid))
                pb->channelNode[static_cast<size_t>(ProceduralChannel::kNormal)] = -1;
        }
        if (p.First({"normalscale", "bumpscale"})) nm.normalScale = nSc;
        if (sPB >= 0 || sPN >= 0) {
            auto& pb = EnsureProceduralMaterialBinding(&st.out->proceduralBindings, nid);
            if (BindProceduralChannel(&pb, ProceduralChannel::kBump, sPB)) {
                pb.bumpStrength = p.Flt("bumpscale", pb.bumpStrength);
                nm.bumpTexId = -1;
            }
            if (BindProceduralChannel(&pb, ProceduralChannel::kNormal, sPN)) {
                BindNormalTextureWithFlags(&nm, st.out->textures, -1);
            }
            nm.flags |= kMatFlagProcedural;
        } else if (auto* pb = findB(nid)) {
            if (!HasAnyProceduralChannel(*pb)) nm.flags &= ~kMatFlagProcedural;
        }
        if (auto dit = st.matDisplacements.find(matId); dit != st.matDisplacements.end())
            st.matDisplacements[nid] = dit->second;
        return st.shapeNormalCache[nk] = nid;
    }
    return matId;
}

struct PbrtShapeCtx {
    PbrtLoaderState& st;
    const PbrtParams& p;
    const fs::path& curDir;
    const Mat4f& ctmS;
    const Mat4f& ctmE;
    bool hasMot = false;
    bool flipW = false;
    bool alphaT = false;
    bool isEmit = false;
    uint32_t matId = 0u;
    uint32_t emitObjMat = kNoMaterialOverride;
    HostTriangleMesh* dstMesh = nullptr;
};

void HandlePbrtPlyShape(const PbrtShapeCtx& sc, size_t prevArea, size_t prevTri,
                        size_t prevObjTri) {
    const std::string fname = sc.p.Str("filename");
    if (fname.empty()) return;
    auto& st = sc.st;
    const std::string res = ResolveAssetOrRaw(fname, sc.curDir);
    if (!st.activeObj) {
        LoadPlyMesh(res, sc.ctmS, sc.matId, st.state.areaLightEmission, st.out,
                    st.state.reverseOrientation, st.state.reverseOrientation);
        if (st.state.areaLightDoubleSided)
            for (size_t li = prevArea; li < st.out->areaLights.size(); ++li)
                st.out->areaLights[li].SetDoubleSided(true);
    } else {
        SceneData tmp;
        tmp.materials = st.out->materials;
        tmp.materialExt = st.out->materialExt;
        if (LoadPlyMesh(res, sc.ctmS, sc.matId, Vec3f(0.0f), &tmp, st.state.reverseOrientation,
                        st.state.reverseOrientation)) {
            EmitHostMeshIntoPbrtTarget(st, tmp.mesh, nullptr, false, sc.matId, sc.emitObjMat,
                                       st.state.areaLightEmission, st.state.areaLightDoubleSided,
                                       sc.alphaT);
        }
    }
    if (!sc.hasMot) return;
    const size_t sT = st.activeObj ? prevObjTri : prevTri;
    const size_t eT = sc.dstMesh->geom.size();
    if (eT <= sT) return;
    if (std::fabs(sc.ctmS.Determinant3x3()) > 1e-12f) {
        AppendTriMotionRange(st.out, st.activeObj, sT, eT, sc.ctmE * sc.ctmS.Inverse());
        return;
    }
    SceneData endTmp;
    endTmp.materials = st.out->materials;
    if (LoadPlyMesh(res, sc.ctmE, sc.matId, Vec3f(0.0f), &endTmp, st.state.reverseOrientation,
                    st.state.reverseOrientation) &&
        endTmp.mesh.geom.size() == (eT - sT)) {
        for (size_t k = 0u; k < endTmp.mesh.geom.size(); ++k) {
            const auto& sG = sc.dstMesh->geom[sT + k];
            const auto& eG = endTmp.mesh.geom[k];
            const auto& sS = sc.dstMesh->shading[sT + k];
            const auto& eS = endTmp.mesh.shading[k];
            PushTriMotionSample(st.out, st.activeObj, sT + k, eG.v0 - sG.v0, eG.v1 - sG.v1,
                                eG.v2 - sG.v2, eS.n0 - sS.n0, eS.n1 - sS.n1, eS.n2 - sS.n2);
        }
    }
}

void HandlePbrtTriangleMeshShape(const PbrtShapeCtx& sc) {
    const ParamValue* pPv = sc.p.Find("p");
    const ParamValue* iPv = sc.p.Find("indices");
    if (!pPv || !iPv) return;
    auto& st = sc.st;
    const auto& P = pPv->floats;
    const auto& Idx = iPv->ints;
    const size_t numV = P.size() / 3u;
    const ParamValue* nPv = sc.p.Find("n");
    const bool hasN = nPv && nPv->floats.size() >= numV * 3u;
    auto xfP = [&](const Mat4f& m) {
        std::vector<Point3f> v(numV);
        for (size_t i = 0u; i < numV; ++i)
            v[i] = m.TransformPoint({P[i * 3u], P[i * 3u + 1u], P[i * 3u + 2u]});
        return v;
    };
    auto xfN = [&](const Mat4f& m) {
        std::vector<Normal3f> v(hasN ? numV : 0u);
        if (!hasN) return v;
        const Mat4f inv = m.Inverse();
        for (size_t i = 0u; i < numV; ++i) {
            v[i] = m.TransformNormal(
                {nPv->floats[i * 3u], nPv->floats[i * 3u + 1u], nPv->floats[i * 3u + 2u]}, inv);
            if (st.state.reverseOrientation) v[i] = -v[i];
        }
        return v;
    };
    const auto xPos = xfP(sc.ctmS);
    const auto xPosE = sc.hasMot ? xfP(sc.ctmE) : std::vector<Point3f>{};
    const auto xNorm = xfN(sc.ctmS);
    const auto xNormE = sc.hasMot ? xfN(sc.ctmE) : std::vector<Normal3f>{};
    std::vector<Vec2f> uvs(numV, Vec2f(0.0f));
    if (const ParamValue* uv = sc.p.First({"uv", "st"}); uv && uv->floats.size() >= numV * 2u)
        for (size_t v = 0u; v < numV; ++v)
            uvs[v] = {uv->floats[v * 2u], uv->floats[v * 2u + 1u]};
    std::vector<Vec4f> xTang;
    if (const ParamValue* sPv = sc.p.Find("s"); sPv && sPv->floats.size() >= numV * 3u) {
        xTang.resize(numV);
        for (size_t v = 0u; v < numV; ++v) {
            const Vec3f tv = SafeNormalize(
                sc.ctmS.TransformVector(
                    {sPv->floats[v * 3u], sPv->floats[v * 3u + 1u], sPv->floats[v * 3u + 2u]}),
                {1, 0, 0});
            xTang[v] = {tv.x, tv.y, tv.z, 1.0f};
        }
    }
    for (size_t t = 0u; t + 2u < Idx.size(); t += 3u) {
        int i0 = Idx[t];
        int i1 = Idx[t + 1u];
        int i2 = Idx[t + 2u];
        if (i0 < 0 || i1 < 0 || i2 < 0 || static_cast<size_t>(i0) >= numV ||
            static_cast<size_t>(i1) >= numV || static_cast<size_t>(i2) >= numV)
            continue;
        if (sc.flipW) std::swap(i1, i2);
        const Point3f& v0 = xPos[i0];
        const Point3f& v1 = xPos[i1];
        const Point3f& v2 = xPos[i2];
        Normal3f flatN(0.0f);
        if (!ComputeTriangleGeomNormal(v0, v1, v2, &flatN)) continue;
        const Normal3f n0 = hasN ? xNorm[i0] : flatN;
        const Normal3f n1 = hasN ? xNorm[i1] : flatN;
        const Normal3f n2 = hasN ? xNorm[i2] : flatN;
        const size_t prev = sc.dstMesh->geom.size();
        TriVertexExtra ve{};
        if (!xTang.empty()) {
            ve.tangent0 = xTang[i0];
            ve.tangent1 = xTang[i1];
            ve.tangent2 = xTang[i2];
            ve.extraFlags = kTriExtraTangents;
        }
        EmitTriTarget(st.out, st.activeObj, sc.emitObjMat, v0, v1, v2, n0, n1, n2, uvs[i0], uvs[i1],
                      uvs[i2], sc.matId, st.state.areaLightEmission, st.state.areaLightDoubleSided,
                      sc.alphaT, !xTang.empty() ? &ve : nullptr);
        if (sc.hasMot && sc.dstMesh->geom.size() > prev) {
            const Point3f& e0 = xPosE[i0];
            const Point3f& e1 = xPosE[i1];
            const Point3f& e2 = xPosE[i2];
            Normal3f fE = flatN;
            ComputeTriangleGeomNormal(e0, e1, e2, &fE);
            PushTriMotionSample(st.out, st.activeObj, prev, e0 - v0, e1 - v1, e2 - v2,
                                (hasN ? xNormE[i0] : fE) - n0, (hasN ? xNormE[i1] : fE) - n1,
                                (hasN ? xNormE[i2] : fE) - n2);
        }
    }
}

void HandlePbrtLoopSubdivShape(const PbrtShapeCtx& sc) {
    const ParamValue* pPv = sc.p.Find("p");
    const ParamValue* iPv = sc.p.Find("indices");
    if (!pPv || !iPv) return;
    auto& st = sc.st;
    const auto& P = pPv->floats;
    const auto& Idx = iPv->ints;
    const size_t numV = P.size() / 3u;
    HostPolyMesh poly;
    poly.positions.resize(numV);
    for (size_t v = 0u; v < numV; ++v)
        poly.positions[v] = {P[v * 3u], P[v * 3u + 1u], P[v * 3u + 2u]};
    const ParamValue* nPv = sc.p.Find("n");
    const ParamValue* uvPv = sc.p.First({"uv", "st"});
    const bool hasN = nPv && nPv->floats.size() >= numV * 3u;
    const bool hasUv = uvPv && uvPv->floats.size() >= numV * 2u;
    for (size_t t = 0u; t + 2u < Idx.size(); t += 3u) {
        const int i0 = Idx[t];
        const int i1 = Idx[t + 1u];
        const int i2 = Idx[t + 2u];
        if (i0 < 0 || i1 < 0 || i2 < 0 || static_cast<size_t>(i0) >= numV ||
            static_cast<size_t>(i1) >= numV || static_cast<size_t>(i2) >= numV)
            continue;
        poly.faceVertexCounts.push_back(3u);
        poly.faceMatIds.push_back(sc.matId);
        for (int vi : {i0, i1, i2}) {
            const size_t vu = static_cast<size_t>(vi);
            poly.faceVertexIndices.push_back(static_cast<uint32_t>(vi));
            if (hasN)
                poly.fvNormals.push_back(
                    SafeNormalize(Normal3f(nPv->floats[vu * 3u], nPv->floats[vu * 3u + 1u],
                                           nPv->floats[vu * 3u + 2u]),
                                  Normal3f(0, 1, 0)));
            if (hasUv) poly.fvUvs.emplace_back(uvPv->floats[vu * 2u], uvPv->floats[vu * 2u + 1u]);
        }
    }
    if (const ParamValue* cr = sc.p.First({"creases", "creaseindices"});
        cr && cr->ints.size() >= 2u) {
        const ParamValue* cw = sc.p.First({"creaseweights", "creasessharpness", "sharpness"});
        for (size_t ei = 0u; ei < cr->ints.size() / 2u; ++ei) {
            const int a = cr->ints[ei * 2u];
            const int b = cr->ints[ei * 2u + 1u];
            if (a >= 0 && b >= 0 && static_cast<size_t>(a) < numV && static_cast<size_t>(b) < numV)
                poly.creases.push_back({static_cast<uint32_t>(a), static_cast<uint32_t>(b),
                                        (cw && ei < cw->floats.size()) ? cw->floats[ei] : 10.0f});
        }
    }
    if (const ParamValue* co = sc.p.First({"corners", "cornerindices"})) {
        const ParamValue* cow = sc.p.First({"cornerweights", "cornersharpness"});
        for (size_t ci = 0u; ci < co->ints.size(); ++ci)
            if (const int vi = co->ints[ci]; vi >= 0 && static_cast<size_t>(vi) < numV)
                poly.corners.push_back({static_cast<uint32_t>(vi), (cow && ci < cow->floats.size())
                                                                       ? cow->floats[ci]
                                                                       : 10.0f});
    }
    SubdivOptions opts;
    opts.scheme = SubdivScheme::kLoop;
    opts.levels = static_cast<uint32_t>(std::max(0, sc.p.Int({"levels", "nlevels"}, 3)));
    opts.preserveHardEdges = hasN;
    if (const std::string bnd = sc.p.Str("boundary"); !bnd.empty())
        opts.boundaryRule = ParseSubdivBoundaryRule(bnd);
    if (const std::string fv = sc.p.Str({"fvarlinear", "fvarbound"}); !fv.empty())
        opts.fvRule = ParseFaceVaryingRule(fv);

    HostTriangleMesh tm =
        TriangulatePolyMesh(SubdivideLoopPolyMesh(poly, opts), opts.preserveHardEdges);
    HostTriangleMesh em;
    if (sc.hasMot) {
        em = tm;
        TransformTriangleMeshInPlace(&em, sc.ctmE, st.state.reverseOrientation);
    }
    TransformTriangleMeshInPlace(&tm, sc.ctmS, st.state.reverseOrientation);
    EmitHostMeshIntoPbrtTarget(st, tm, sc.hasMot ? &em : nullptr, sc.flipW, sc.matId, sc.emitObjMat,
                               st.state.areaLightEmission, st.state.areaLightDoubleSided,
                               sc.alphaT);
}

void HandlePbrtCurveShape(const PbrtShapeCtx& sc) {
    const ParamValue* pPv = sc.p.Find("p");
    const ParamValue* wPv = sc.p.Find("width");
    const ParamValue* nPv = sc.p.Find("n");
    if (!pPv || pPv->floats.size() < 12u) return;
    const float w0 = sc.p.Flt({"width0", "width"}, 0.02f);
    const float w1 = sc.p.Flt({"width1", "width"}, 0.005f);
    const std::string bs = ToLower(sc.p.Str("basis", "bezier"));
    const std::string ts = ToLower(sc.p.Str("type", "cylinder"));
    const CurveBasis basis =
        (bs == "bspline") ? CurveBasis::kBSpline
                          : ((bs == "catmullrom" || bs == "catmull-rom") ? CurveBasis::kCatmullRom
                                                                         : CurveBasis::kBezier);
    const CurveType ctype = (ts == "flat")
                                ? CurveType::kFlat
                                : ((ts == "ribbon") ? CurveType::kRibbon : CurveType::kCylinder);
    const bool hasRN = (ctype == CurveType::kRibbon && nPv && nPv->floats.size() >= 6u);
    const auto& P = pPv->floats;
    const size_t numPts = P.size() / 3u;
    const size_t stride = (basis == CurveBasis::kBezier) ? 9u : 3u;
    const size_t nSegs = (P.size() - 12u) / stride + 1u;
    for (size_t seg = 0u; seg < nSegs; ++seg) {
        const size_t k = seg * stride;
        if (k + 11u >= P.size()) break;
        GpuCurve cv{};
        cv.p0 = {P[k], P[k + 1u], P[k + 2u]};
        cv.p1 = {P[k + 3u], P[k + 4u], P[k + 5u]};
        cv.p2 = {P[k + 6u], P[k + 7u], P[k + 8u]};
        cv.p3 = {P[k + 9u], P[k + 10u], P[k + 11u]};
        if (wPv && wPv->floats.size() >= nSegs + 1u && !sc.p.Has("width0") && !sc.p.Has("width1")) {
            cv.w0 = wPv->floats[seg];
            cv.w1 = wPv->floats[seg + 1u];
        } else {
            cv.w0 = Lerp(static_cast<float>(seg) / nSegs, w0, w1);
            cv.w1 = Lerp(static_cast<float>(seg + 1u) / nSegs, w0, w1);
        }
        cv.matId = sc.matId;
        cv.flags = PackCurveFlags(basis, ctype, false, true);
        GpuCurveExt ext{};
        ext.n0 = ext.n1 = {0, 1, 0};
        if (hasRN) {
            const auto& N = nPv->floats;
            const size_t nc = N.size() / 3u;
            size_t i0 = std::min(seg, nc - 1u);
            size_t i1 = std::min(seg + 1u, nc - 1u);
            if (nc == numPts && numPts > nSegs + 1u) {
                i0 = std::min(basis == CurveBasis::kBezier ? seg * 3u : seg + 1u, nc - 1u);
                i1 = std::min(basis == CurveBasis::kBezier ? seg * 3u + 3u : seg + 2u, nc - 1u);
            } else if (nc == 2u * nSegs && nSegs > 1u) {
                i0 = seg * 2u;
                i1 = seg * 2u + 1u;
            }
            ext.n0 = SafeNormalize(Normal3f(N[i0 * 3u], N[i0 * 3u + 1u], N[i0 * 3u + 2u]));
            ext.n1 = SafeNormalize(Normal3f(N[i1 * 3u], N[i1 * 3u + 1u], N[i1 * 3u + 2u]));
        }
        sc.st.EmitExtraCurve(cv, ext, sc.ctmS, sc.ctmE, sc.hasMot);
    }
}

void HandlePbrtQuadricShape(const PbrtShapeCtx& sc, const std::string& stype, bool hasDisp,
                            size_t prevTri, size_t prevObjTri) {
    auto& st = sc.st;
    const float r = sc.p.Flt("radius", 1.0f);
    const float phiDeg = sc.p.Flt("phimax", 360.0f);
    AnalyticPrimType apT = AnalyticPrimType::kPartialSphere;
    float p0 = r;
    float p1 = 0.0f;
    float p2 = 0.0f;
    float p3 = Radians(phiDeg);
    float tA = 0.0f;
    float tB = 0.0f;
    if (stype == "sphere") {
        p1 = tA = sc.p.Flt("zmin", -r);
        p2 = tB = sc.p.Flt("zmax", r);
    } else if (stype == "cylinder") {
        apT = AnalyticPrimType::kCylinder;
        p1 = tA = sc.p.Flt("zmin", -1.0f);
        p2 = tB = sc.p.Flt("zmax", 1.0f);
    } else if (stype == "cone") {
        apT = AnalyticPrimType::kCone;
        p1 = tA = sc.p.Flt("height", 1.0f);
        p2 = Radians(phiDeg);
        p3 = 0.0f;
    } else if (stype == "paraboloid") {
        apT = AnalyticPrimType::kParaboloid;
        p1 = tA = sc.p.Flt("zmin", 0.0f);
        p2 = tB = sc.p.Flt("zmax", 1.0f);
    } else {
        apT = AnalyticPrimType::kDisk;
        p0 = tA = sc.p.Flt("height", 0.0f);
        p1 = r;
        p2 = tB = sc.p.Flt("innerradius", 0.0f);
    }
    if (!sc.isEmit && !hasDisp) {
        float uni = 1.0f;
        const bool partial =
            (stype == "sphere") && (p1 > -r + 1e-5f || p2 < r - 1e-5f || phiDeg < 360.0f - 1e-3f);
        if (stype == "sphere" && !partial && !st.state.reverseOrientation && !sc.hasMot &&
            TryExtractUniformPositiveSphereScale(sc.ctmS, &uni)) {
            GpuSpherePrim sp{};
            sp.radius = r;
            sp.matId = sc.matId;
            st.EmitExtraSphereOrAnalytic(true, sp, GpuAnalyticPrim{}, sc.ctmS, sc.ctmE, false,
                                         false);
        } else {
            GpuAnalyticPrim ap{};
            ap.type = static_cast<uint32_t>(apT);
            ap.matId = sc.matId;
            ap.flags = st.state.reverseOrientation ? kAnalyticFlagReverseOrientation : 0u;
            ap.p0 = p0;
            ap.p1 = p1;
            ap.p2 = p2;
            ap.p3 = p3;
            st.EmitExtraSphereOrAnalytic(false, GpuSpherePrim{}, ap, sc.ctmS, sc.ctmE,
                                         st.state.reverseOrientation, sc.hasMot);
        }
    } else {
        TessellatePbrtSurface(sc.ctmS, sc.flipW, st.state.reverseOrientation, apT, r, tA, tB,
                              phiDeg, sc.matId, st.state.areaLightEmission,
                              st.state.areaLightDoubleSided, sc.alphaT, st.out, st.activeObj,
                              sc.emitObjMat);
        if (sc.hasMot && std::fabs(sc.ctmS.Determinant3x3()) > 1e-12f)
            AppendTriMotionRange(st.out, st.activeObj, st.activeObj ? prevObjTri : prevTri,
                                 sc.dstMesh->geom.size(), sc.ctmE * sc.ctmS.Inverse());
    }
}

void ApplyPbrtShapeDisplacement(PbrtLoaderState& st, const PbrtMatDisplacement& sDisp,
                                uint32_t matId, const fs::path& curDir, size_t prevTri,
                                size_t prevObjTri) {
    if (!sDisp.desc.valid) return;
    HostTriangleMesh* dst = st.activeObj ? &st.activeObj->mesh : &st.out->mesh;
    const size_t startTri = st.activeObj ? prevObjTri : prevTri;
    SceneData* syncScene = st.activeObj ? nullptr : st.out;
    const DisplacementOptions dOpts = ToDisplacementOptions(sDisp.desc, true);
    HostTexture dTex;
    if (!sDisp.texRef.empty() && st.texMap.count(sDisp.texRef) &&
        st.texMap.at(sDisp.texRef).NeedsProcNode()) {
        auto& pb = EnsureProceduralMaterialBinding(&st.out->proceduralBindings, matId);
        BindProceduralChannel(
            &pb, ProceduralChannel::kDisplacement,
            EnsurePbrtProcNode(st.texMap.at(sDisp.texRef), curDir, st.texCache, st.out));
        if (matId < st.out->materials.size()) st.out->materials[matId].flags |= kMatFlagProcedural;
        DisplaceMeshSlice(
            dst, startTri,
            [&](HostTriangleMesh* sl) { DisplaceMeshProcedural(sl, *st.out, dOpts, matId); },
            syncScene);
        MarkProceduralDisplacementApplied(st.out, matId);
    } else if (ResolvePbrtDisplacementTexture(sDisp, st.texMap, st.texCache, st.out, curDir,
                                              &dTex)) {
        DisplaceMeshSlice(
            dst, startTri,
            [&](HostTriangleMesh* sl) { DisplaceMesh(sl, dTex, dOpts, &st.out->textures); },
            syncScene);
    }
}

void FinalizePbrtShapeAreaLights(PbrtLoaderState& st, size_t prevArea) {
    if (st.activeObj || st.out->areaLights.size() <= prevArea) return;
    if (st.state.hasAreaLightPower) {
        double totA = 0.0;
        for (size_t li = prevArea; li < st.out->areaLights.size(); ++li)
            totA += static_cast<double>(st.out->areaLights[li].area);
        if (totA > 1e-12) {
            const float side = st.state.areaLightDoubleSided ? 2.0f : 1.0f;
            const float sRad = st.state.areaLightPower / (kPi * side * static_cast<float>(totA));
            const float lum = Luminance(st.state.areaLightEmission);
            const Vec3f rad =
                (lum > 1e-8f) ? (st.state.areaLightEmission * (sRad / lum)) : Vec3f(sRad);
            for (size_t li = prevArea; li < st.out->areaLights.size(); ++li) {
                st.out->areaLights[li].radiance = rad;
                st.out->areaLights[li].power =
                    side * kPi * st.out->areaLights[li].area * Luminance(rad);
            }
        }
    }
    if (st.state.areaLightSpdId >= 0)
        for (size_t li = prevArea; li < st.out->areaLights.size(); ++li)
            st.out->areaLights[li].spdId = st.state.areaLightSpdId;
}

} // namespace

PbrtMatDisplacement ExtractPbrtDisplacement(const PbrtParams& p, bool isMaterial) {
    PbrtMatDisplacement d{};
    if (isMaterial && !p.Has("displacementscale") && !p.Has("displacementmidlevel")) return d;
    d.texRef = p.Tex("displacement");
    if (d.texRef.empty()) d.desc.mapPath = p.Str("displacement");
    if (!d.texRef.empty() || !d.desc.mapPath.empty()) {
        d.desc.scale = p.Flt("displacementscale", 1.0f);
        d.desc.midlevel = p.Flt("displacementmidlevel", 0.5f);
        d.desc.valid = true;
    }
    return d;
}

void PbrtLoaderState::ApplyTransform(const Mat4f& m, bool replace) {
    if (!inWorld) preWorldTransformDirty = true;
    if (activeTransformMode == ActiveTransformMode::kEndTime) {
        state.xf.ctmEnd = replace ? m : (state.xf.ctmEnd * m);
        state.xf.endCtmTouched = state.xf.hasSplitMotion = true;
        if (!inWorld) preWorldEndDirty = true;
    } else if (activeTransformMode == ActiveTransformMode::kStartTime) {
        state.xf.ctm = replace ? m : (state.xf.ctm * m);
        state.xf.hasSplitMotion = true;
    } else {
        state.xf.ctm = replace ? m : (state.xf.ctm * m);
        state.xf.ctmEnd = replace ? m : (state.xf.ctmEnd * m);
        if (!inWorld) preWorldEndDirty = true;
        if (replace) state.xf.hasSplitMotion = state.xf.endCtmTouched = false;
    }
}

void PbrtLoaderState::SyncPreWorldCamera() {
    CameraParams& cam = out->ActiveCamera();
    ExtractCameraFromWorldToCam(state.xf.ctm, &cam);
    if (state.xf.hasSplitMotion &&
        (preWorldEndDirty || HasSplitMotionDifference(state.xf.ctm, state.xf.ctmEnd))) {
        CameraParams endCam = cam;
        ExtractCameraFromWorldToCam(state.xf.ctmEnd, &endCam);
        if (cam.shutterClose <= cam.shutterOpen) cam.shutterClose = cam.shutterOpen + 1.0f;
        cam.motionKeyframes = {
            CameraKeyframe{cam.shutterOpen, cam.position, cam.lookAt, cam.up},
            CameraKeyframe{cam.shutterClose, endCam.position, endCam.lookAt, endCam.up},
        };
    } else {
        cam.motionKeyframes.clear();
    }
}

void PbrtLoaderState::ResolveMediumIds(int32_t* inId, int32_t* outId) const {
    auto fm = [&](const std::string& n) -> int32_t {
        auto it = n.empty() ? namedMedia.end() : namedMedia.find(n);
        return (it != namedMedia.end()) ? static_cast<int32_t>(it->second) : -1;
    };
    *inId = fm(state.insideMedium);
    *outId = fm(state.outsideMedium);
}

uint32_t PbrtLoaderState::ApplyMediumPairToMat(uint32_t baseMatId, int32_t inId, int32_t outId) {
    if (inId < 0 && outId < 0) return baseMatId;
    for (int32_t id : {inId, outId})
        if (id >= 0 && static_cast<size_t>(id) < out->media.size())
            out->media[static_cast<size_t>(id)].isMeshBounded = 1u;
    const auto key = std::make_tuple(baseMatId, inId, outId);
    if (auto it = mediumMatCache.find(key); it != mediumMatCache.end()) return it->second;
    if (baseMatId >= out->materials.size()) return baseMatId;
    const uint32_t nid = CloneMaterialWithProcedural(out, baseMatId);
    GpuMaterialExt& ext = out->EnsureMaterialExt(nid);
    ext.insideMediumId = inId;
    ext.outsideMediumId = outId;
    if (auto dit = matDisplacements.find(baseMatId); dit != matDisplacements.end())
        matDisplacements[nid] = dit->second;
    return mediumMatCache[key] = nid;
}

uint32_t PbrtLoaderState::PushMotionIf(bool hasMot, const Mat4f& s, const Mat4f& e) {
    if (!hasMot) return kInvalidExtraIndex;
    const auto [t0, t1] = ResolveMotionBounds();
    return PushExtraPrimMotion(out, s, e, t0, t1);
}

void PbrtLoaderState::EmitExtraCurve(GpuCurve cv, GpuCurveExt ext, const Mat4f& s, const Mat4f& e,
                                     bool hasMot) {
    if (activeObj) {
        activeObj->curves.push_back({{cv, ext}, s, e, hasMot, false});
        return;
    }
    const bool needXf = !IsIdentityAffine3x4(s.Data()) || hasMot;
    if (needXf) cv.flags |= kCurveFlagHasTransform;
    ext.transformIdx = needXf ? PushExtraPrimTransform(out, s) : kInvalidExtraIndex;
    ext.motionIdx = PushMotionIf(hasMot, s, e);
    out->AddCurve(cv, &ext);
}

void PbrtLoaderState::EmitExtraSphereOrAnalytic(bool isSph, GpuSpherePrim sp, GpuAnalyticPrim ap,
                                                const Mat4f& s, const Mat4f& e, bool rev,
                                                bool hasMot) {
    if (activeObj) {
        if (isSph)
            activeObj->spheres.push_back({sp, s, e, hasMot, rev});
        else
            activeObj->analytics.push_back({ap, s, e, hasMot, false});
        return;
    }
    if (isSph) {
        float uni = 1.0f;
        if (!hasMot && !rev && TryExtractUniformPositiveSphereScale(s, &uni)) {
            sp.center = s.TransformPoint(Point3f(0.0f));
            sp.radius *= uni;
            out->spherePrims.push_back(sp);
            return;
        }
        ap = GpuAnalyticPrim{};
        ap.type = static_cast<uint32_t>(AnalyticPrimType::kPartialSphere);
        ap.matId = sp.matId;
        ap.flags = rev ? kAnalyticFlagReverseOrientation : 0u;
        ap.p0 = sp.radius;
        ap.p1 = -sp.radius;
        ap.p2 = sp.radius;
        ap.p3 = 2.0f * kPi;
    }
    ap.transformIdx = PushExtraPrimTransform(out, s);
    ap.motionIdx = PushMotionIf(hasMot, s, e);
    out->analyticPrims.push_back(ap);
}

bool HandlePbrtLight(PbrtLoaderState& st, const std::string& cmd, const fs::path& curDir,
                     const std::vector<Token>& tokens, size_t& pos) {
    if (cmd == "AreaLightSource") {
        (void)ReadOptStr(tokens, pos);
        const PbrtParams p = ParseParams(tokens, pos, curDir);
        const Vec3f L = p.Spec("l", Vec3f(1.0f));
        const Vec3f sc = p.Spec("scale", Vec3f(1.0f));
        st.state.areaLightEmission = L * sc;
        st.state.areaLightSpdId = p.Spd("l", st.out, (sc.x + sc.y + sc.z) / 3.0f);
        st.state.areaLightDoubleSided = p.Bool("twosided");
        st.state.hasAreaLightPower = p.Has("power");
        st.state.areaLightPower = st.state.hasAreaLightPower ? fmaxf(0.0f, p.Flt("power")) : 0.0f;
        return true;
    }
    if (cmd != "LightSource") return false;

    const std::string ltype = ToLower((pos < tokens.size()) ? tokens[pos++].text : "");
    const PbrtParams p = ParseParams(tokens, pos, curDir);
    const Mat4f& l2w = st.state.CtmStart();
    auto emitPortal = [&](const ParamValue* pv) {
        if (!pv || pv->floats.size() < 12u) return;
        const auto& pf = pv->floats;
        const GpuPortalLight pl = MakePortalLight(
            l2w.TransformPoint({pf[0], pf[1], pf[2]}), l2w.TransformPoint({pf[3], pf[4], pf[5]}),
            l2w.TransformPoint({pf[6], pf[7], pf[8]}), l2w.TransformPoint({pf[9], pf[10], pf[11]}));
        if (pl.area > 1e-8f) st.out->portals.push_back(pl);
    };

    if (ltype == "infinite") {
        emitPortal(p.Find("portal"));
        HandlePbrtInfiniteLight(st, p, curDir, l2w);
        return true;
    }
    if (ltype == "portal") {
        const ParamValue* pv = p.Find("p");
        emitPortal((pv && pv->floats.size() >= 12u) ? pv : p.Find("portal"));
        return true;
    }

    const Vec3f scale = p.Spec("scale", Vec3f(1.0f));
    const float avgScale = (scale.x + scale.y + scale.z) * (1.0f / 3.0f);
    auto finishLight = [&](GpuPunctualLight& pl, const char* bk, bool hasB, const char* nk,
                           bool allowN, float denom) {
        const Vec3f bv = p.Spec(bk, Vec3f(1.0f));
        Vec3f eff = bv * scale;
        float spdMul = avgScale;
        if (allowN && p.Has(nk)) {
            const Vec3f nv = p.Spec(nk, Vec3f(1.0f)) / denom;
            if (hasB && Luminance(bv) > 1e-8f) {
                const float nf = 1.0f / Luminance(bv);
                eff = (bv * nf) * nv * scale;
                spdMul *= nf * Luminance(nv);
            } else {
                eff = nv * scale;
            }
        }
        pl.colorIntensity = eff;
        pl.spdId = p.Spd(bk, st.out, spdMul);
        if (pl.spdId < 0 && !hasB && allowN && p.Has(nk))
            pl.spdId = p.Spd(nk, st.out, avgScale / denom);
        st.out->punctualLights.push_back(pl);
    };

    if (ltype == "distant") {
        const Vec3f raw = l2w.TransformPoint(p.Pt3("to", {0, 0, 1})) -
                          l2w.TransformPoint(p.Pt3("from", {0, 0, 0}));
        GpuPunctualLight pl{};
        pl.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
        pl.direction = SafeNormalize(raw, {0, -1, 0});
        finishLight(pl, "l", p.Has("l"), "illuminance", true, 1.0f);
        return true;
    }
    if (ltype == "point" || ltype == "spot" || ltype == "goniometric" || ltype == "projection") {
        GpuPunctualLight pl{};
        if (ltype == "point") {
            pl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
            pl.position = l2w.TransformPoint(p.Pt3("from", Point3f(0.0f)));
        } else if (ltype == "spot") {
            const Point3f wf = l2w.TransformPoint(p.Pt3("from", Point3f(0.0f)));
            const float ca = Clamp(p.Flt("coneangle", 30.0f), 0.0f, 180.0f);
            pl.type = static_cast<uint32_t>(PunctualLightType::kSpot);
            pl.position = wf;
            pl.direction =
                SafeNormalize(l2w.TransformPoint(p.Pt3("to", {0, 0, 1})) - wf, {0, 0, 1});
            pl.cosOuter = std::cos(Radians(ca));
            pl.cosInner = std::cos(
                Radians(std::max(0.0f, ca - std::max(0.0f, p.Flt("conedeltaangle", 5.0f)))));
        } else {
            pl.position = l2w.TransformPoint(Point3f(0.0f));
            pl.direction = SafeNormalize(l2w.TransformVector({0, 0, 1}), {0, 0, 1});
            pl.edgeU = SafeNormalize(l2w.TransformVector({1, 0, 0}), {1, 0, 0});
            const std::string mn = p.Str({"filename", "mapname"});
            if (ltype == "goniometric") {
                pl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
                if (!mn.empty()) {
                    const std::string res = ResolveAssetOrRaw(mn, curDir);
                    if (ToLower(fs::path(res).extension().string()) == ".ies")
                        (void)AttachIESProfileToLight(st.out, &pl, res, curDir.string());
                    else if (const int32_t tid = LoadSceneTextureRelativeOrRaw(
                                 st.texCache, mn, curDir, false, &st.out->textures,
                                 TextureWrap::kRepeat, TextureWrap::kClamp);
                             tid >= 0)
                        pl.SetProfileTexId(tid);
                }
            } else {
                const float fov = Clamp(p.Flt("fov", 45.0f), 0.1f, 179.0f);
                const float roll = p.Flt("roll");
                const float asp = p.Flt("aspect", 1.0f);
                pl.type = static_cast<uint32_t>(PunctualLightType::kSpot);
                pl.flags |= kPunctualFlagGobo;
                pl.cosOuter = pl.cosInner = std::cos(Radians(0.5f * fov));
                pl.goboRollRad = Radians(roll);
                pl.goboAspect = std::max(1e-4f, asp);
                if (!mn.empty())
                    (void)AttachGoboTextureToLight(st.out, &pl, ResolveAssetOrRaw(mn, curDir),
                                                   p.Has("aspect") ? std::optional<float>(asp)
                                                                   : std::nullopt,
                                                   roll, false, fov);
            }
        }
        const float omega =
            (ltype == "spot")
                ? (2.0f * kPi * std::max(1e-6f, 1.0f - 0.5f * (pl.cosOuter + pl.cosInner)))
                : (4.0f * kPi);
        finishLight(pl, p.Has("i") ? "i" : "l", p.First({"i", "l"}) != nullptr, "power",
                    ltype != "projection", omega);
    }
    return true;
}

bool HandlePbrtObjectInstance(PbrtLoaderState& st, const std::string& cmd,
                              const std::vector<Token>& tokens, size_t& pos) {
    if (cmd == "ObjectBegin") {
        if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kString) {
            st.activeObjectName = tokens[pos++].text;
            st.activeObj = &(st.objectTemplates[st.activeObjectName] = PbrtObjectTemplate{});
            st.attrStack.push_back(st.state);
            st.state.xf = TransformState{};
        }
        return true;
    }
    if (cmd == "ObjectEnd") {
        if (st.activeObj) {
            if (!st.activeObj->mesh.geom.empty()) {
                const uint32_t bi = static_cast<uint32_t>(st.out->blasMeshes.size());
                st.activeObj->blasIdx = static_cast<int32_t>(bi);
                if (st.activeObj->hasTriMotion) {
                    const size_t n = st.activeObj->mesh.geom.size();
                    st.activeObj->triMotion.resize(n, TriGeomMotion{});
                    st.activeObj->triNormalMotion.resize(n, TriNormalMotion{});
                    if (st.out->blasTriMotion.size() <= bi) st.out->blasTriMotion.resize(bi + 1u);
                    if (st.out->blasTriNormalMotion.size() <= bi)
                        st.out->blasTriNormalMotion.resize(bi + 1u);
                    st.out->blasTriMotion[bi] = std::move(st.activeObj->triMotion);
                    st.out->blasTriNormalMotion[bi] = std::move(st.activeObj->triNormalMotion);
                }
                st.out->blasMeshes.push_back(std::move(st.activeObj->mesh));
            }
            st.activeObj = nullptr;
            st.activeObjectName.clear();
        }
        if (!st.attrStack.empty()) {
            st.state = st.attrStack.back();
            st.attrStack.pop_back();
        }
        return true;
    }
    if (cmd != "ObjectInstance") return false;

    const std::string name = ReadOptStr(tokens, pos);
    auto oit = name.empty() ? st.objectTemplates.end() : st.objectTemplates.find(name);
    if (oit == st.objectTemplates.end()) return true;
    const PbrtObjectTemplate& tpl = oit->second;

    int32_t inId = -1;
    int32_t outId = -1;
    st.ResolveMediumIds(&inId, &outId);
    const bool hasMed = (inId >= 0 || outId >= 0);
    const bool hasEm =
        (Luminance(st.state.areaLightEmission) > 0.0f || st.state.areaLightSpdId >= 0);
    auto ovMat = [&](uint32_t baseId) {
        uint32_t eff = st.ApplyMediumPairToMat(baseId, inId, outId);
        return hasEm
                   ? GetOrCloneEmissiveMaterial(st.out, st.emissiveMatCache, eff,
                                                st.state.areaLightEmission, st.state.areaLightSpdId,
                                                st.state.areaLightDoubleSided)
                   : eff;
    };

    if (tpl.blasIdx >= 0 && static_cast<size_t>(tpl.blasIdx) < st.out->blasMeshes.size()) {
        uint32_t effBlas = static_cast<uint32_t>(tpl.blasIdx);
        uint32_t matOv = kNoMaterialOverride;
        if (hasMed || hasEm) {
            const HostTriangleMesh& bm = st.out->blasMeshes[effBlas];
            const uint32_t fMat = bm.shading.empty() ? 0u : bm.shading[0].matId;
            if (!bm.shading.empty() &&
                std::all_of(bm.shading.begin(), bm.shading.end(),
                            [fMat](const TriShading& s) { return s.matId == fMat; })) {
                matOv = ovMat(fMat);
            } else if (!bm.shading.empty()) {
                const auto ck =
                    std::make_tuple(effBlas, inId, outId, st.state.areaLightEmission.x,
                                    st.state.areaLightEmission.y, st.state.areaLightEmission.z,
                                    st.state.areaLightSpdId, st.state.areaLightDoubleSided);
                if (auto bit = st.multiMatBlasCache.find(ck); bit != st.multiMatBlasCache.end()) {
                    effBlas = bit->second;
                } else {
                    HostTriangleMesh cloned = bm;
                    int32_t lid = 0;
                    for (auto& ts : cloned.shading) {
                        ts.matId = ovMat(ts.matId);
                        if (hasEm ||
                            ResolveMaterialEmission(*st.out, ts.matId, nullptr, nullptr, nullptr))
                            ts.lightId = lid++;
                    }
                    effBlas = static_cast<uint32_t>(st.out->blasMeshes.size());
                    auto copyMot = [&](auto& v) {
                        const size_t src = static_cast<size_t>(tpl.blasIdx);
                        if (src < v.size() && !v[src].empty()) {
                            if (v.size() <= effBlas) v.resize(static_cast<size_t>(effBlas) + 1u);
                            v[effBlas] = v[src];
                        }
                    };
                    copyMot(st.out->blasTriMotion);
                    copyMot(st.out->blasTriNormalMotion);
                    st.out->blasMeshes.push_back(std::move(cloned));
                    st.multiMatBlasCache[ck] = effBlas;
                }
            }
        }
        if (st.activeObj) {
            HostTriangleMesh xfMesh = st.out->blasMeshes[effBlas];
            const Mat4f xf = st.state.CtmStart();
            TransformTriangleMeshInPlace(&xfMesh, xf, false);
            const bool flip = (xf.Determinant3x3() < 0.0f) ^ st.state.reverseOrientation;
            EmitHostMeshIntoPbrtTarget(st, xfMesh, nullptr, flip, matOv, kNoMaterialOverride,
                                       Vec3f(0.0f), false, false);
        } else {
            st.out->instances.push_back({effBlas, st.state.CtmStart(), matOv});
            st.instMotionPairs.emplace_back(st.state.CtmStart(), st.state.CtmEnd());
            if (st.state.HasMotion()) st.anyInstanceHasMotion = true;
        }
    }

    const bool instMot = st.state.HasMotion();
    for (const auto& ec : tpl.curves) {
        GpuCurve cv = ec.prim.first;
        if (hasMed || hasEm) cv.matId = ovMat(cv.matId);
        st.EmitExtraCurve(cv, ec.prim.second, st.state.CtmStart() * ec.s, st.state.CtmEnd() * ec.e,
                          instMot || ec.hasMotion);
    }
    for (const auto& es : tpl.spheres) {
        GpuSpherePrim sp = es.prim;
        if (hasMed || hasEm) sp.matId = ovMat(sp.matId);
        st.EmitExtraSphereOrAnalytic(true, sp, GpuAnalyticPrim{}, st.state.CtmStart() * es.s,
                                     st.state.CtmEnd() * es.e, es.rev ^ st.state.reverseOrientation,
                                     instMot || es.hasMotion);
    }
    for (const auto& ea : tpl.analytics) {
        GpuAnalyticPrim ap = ea.prim;
        if (hasMed || hasEm) ap.matId = ovMat(ap.matId);
        if (st.state.reverseOrientation) ap.flags ^= kAnalyticFlagReverseOrientation;
        st.EmitExtraSphereOrAnalytic(false, GpuSpherePrim{}, ap, st.state.CtmStart() * ea.s,
                                     st.state.CtmEnd() * ea.e, false, instMot || ea.hasMotion);
    }
    return true;
}

void HandlePbrtShape(PbrtLoaderState& st, const fs::path& curDir, const std::vector<Token>& tokens,
                     size_t& pos) {
    const std::string stype = ToLower((pos < tokens.size()) ? tokens[pos++].text : "");
    const PbrtParams p = ParseParams(tokens, pos, curDir);
    const Mat4f& ctmS = st.state.CtmStart();
    const Mat4f& ctmE = st.state.CtmEnd();
    const bool hasMot = st.state.HasMotion();
    const bool flipW = (ctmS.Determinant3x3() < 0.0f) ^ st.state.reverseOrientation;
    const uint32_t matId = ApplyShapeMaterialOverrides(st, p, st.state.currentMatId);
    const bool alphaT =
        matId < st.out->materials.size() &&
        ((st.out->materials[matId].flags & (kMatFlagAlphaMask | kMatFlagAlphaBlend)) != 0u);
    const bool isEmit = (Luminance(st.state.areaLightEmission) > 0.0f);
    const uint32_t emitObjMat =
        (st.activeObj && (isEmit || st.state.areaLightSpdId >= 0))
            ? GetOrCloneEmissiveMaterial(st.out, st.emissiveMatCache, matId,
                                         st.state.areaLightEmission, st.state.areaLightSpdId,
                                         st.state.areaLightDoubleSided)
            : kNoMaterialOverride;

    PbrtMatDisplacement sDisp = ExtractPbrtDisplacement(p);
    if (!sDisp.desc.valid) {
        if (auto dit = st.matDisplacements.find(matId); dit != st.matDisplacements.end()) {
            sDisp = dit->second;
            if (p.Has("displacementscale"))
                sDisp.desc.scale = p.Flt("displacementscale", sDisp.desc.scale);
        }
    }

    const size_t prevArea = st.out->areaLights.size();
    const size_t prevTri = st.out->mesh.geom.size();
    const size_t prevObjTri = st.activeObj ? st.activeObj->mesh.geom.size() : 0u;
    const PbrtShapeCtx sc{st,    p,          curDir,
                          ctmS,  ctmE,       hasMot,
                          flipW, alphaT,     isEmit,
                          matId, emitObjMat, st.activeObj ? &st.activeObj->mesh : &st.out->mesh};

    if (stype == "plymesh")
        HandlePbrtPlyShape(sc, prevArea, prevTri, prevObjTri);
    else if (stype == "trianglemesh")
        HandlePbrtTriangleMeshShape(sc);
    else if (stype == "loopsubdiv")
        HandlePbrtLoopSubdivShape(sc);
    else if (stype == "curve")
        HandlePbrtCurveShape(sc);
    else if (stype == "sphere" || stype == "cylinder" || stype == "cone" || stype == "paraboloid" ||
             stype == "disk")
        HandlePbrtQuadricShape(sc, stype, sDisp.desc.valid, prevTri, prevObjTri);

    ApplyPbrtShapeDisplacement(st, sDisp, matId, curDir, prevTri, prevObjTri);
    FinalizePbrtShapeAreaLights(st, prevArea);
}

} // namespace pbrt_detail
} // namespace pbrt
