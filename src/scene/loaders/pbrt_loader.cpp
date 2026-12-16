#include "scene/loaders/pbrt_loader_internal.hpp"

namespace pbrt {
namespace {

using namespace pbrt_detail;

void ParsePbrtMediumPhase(const PbrtParams& p, GpuMedium* med) {
    if (!med) return;
    if (const std::string ps = p.Str({"phasetype", "phasefunction", "phase"}); !ps.empty())
        med->phaseType = static_cast<uint32_t>(ParseEnumDescriptor(
            kPhaseFunctionTypeDescriptors, ps, PhaseFunctionType::kHenyeyGreenstein));
    med->phaseG2 = Clamp(p.Flt({"g2", "phaseg2"}, -0.3f), -0.99f, 0.99f);
    med->phaseBlend = Clamp(p.Flt({"phaseblend", "blend"}, 0.5f), 0.0f, 1.0f);
    const float defA = (med->phaseType == static_cast<uint32_t>(PhaseFunctionType::kHgDraine) ||
                        med->phaseType == static_cast<uint32_t>(PhaseFunctionType::kMie))
                           ? 10.0f
                           : 0.0f;
    med->phaseAlpha = fmaxf(0.0f, p.Flt({"phasealpha", "alpha"}, defA));
}

bool HandlePbrtCameraAndFilm(PbrtLoaderState& st, const std::string& cmd, const fs::path& curDir,
                             const std::vector<Token>& tokens, size_t& pos) {
    if (cmd == "LookAt") {
        float v[9]{};
        for (float& x : v)
            x = ReadTokenFloat(tokens, pos);
        st.ApplyTransform(
            MakeLookAtWorldToCam({v[0], v[1], v[2]}, {v[3], v[4], v[5]}, {v[6], v[7], v[8]}),
            false);
        if (!st.inWorld) st.SyncPreWorldCamera();
        return true;
    }
    if (cmd == "Camera") {
        const std::string ct = ToLower(ReadOptStr(tokens, pos, "perspective"));
        const PbrtParams p = ParseParams(tokens, pos, curDir);
        CameraParams& cam = st.out->ActiveCamera();
        if (ct == "orthographic")
            cam.type = CameraType::kOrthographic;
        else if (ct == "environment")
            cam.type = CameraType::kEnvironment;
        else if (ct == "fisheye") {
            cam.type = CameraType::kFisheye;
            cam.fisheyeFovDeg = p.Flt("fov", 180.0f);
        } else if (ct == "spherical" || ct == "ods" || ct == "sphericalstereo") {
            cam.type = CameraType::kSphericalStereo;
            cam.interocularDist = p.Flt({"interoculardistance", "ipd"}, 0.065f);
        } else if (ct == "realistic") {
            cam.type = CameraType::kRealistic;
            const std::string lf = p.Str("lensfile");
            const uint32_t lid = ParseLensPresetName(lf);
            cam.lensFile = (!lf.empty() && lid == 0u) ? ResolveAssetOrRaw(lf, curDir) : lf;
            cam.lensPresetId = (!lf.empty() && lid == 0u) ? 0u : (lid > 0u ? lid : 1u);
            if (const float ap = p.Flt("aperturediameter"); ap > 0.0f)
                cam.lensRadius = 0.5f * ap * 0.001f;
            if (const float sw = p.Flt("sensorwidth"); sw > 0.0f) {
                cam.sensorWidthMm = sw;
            } else if (const float d = p.Flt({"sensordiagonal", "filmdiagonal"}); d > 0.0f) {
                const float asp =
                    (st.out->hasFilmResolution && st.out->filmWidth > 0u && st.out->filmHeight > 0u)
                        ? (static_cast<float>(st.out->filmWidth) /
                           static_cast<float>(st.out->filmHeight))
                        : 1.5f;
                cam.sensorWidthMm = d / std::sqrt(1.0f + 1.0f / (asp * asp));
            }
        } else {
            cam.type = CameraType::kPerspective;
        }
        cam.vfovDeg = p.Flt("fov", 90.0f);
        cam.focalDistance = p.Flt({"focusdistance", "focaldistance"}, 1e6f);
        cam.lensRadius = p.Flt("lensradius", cam.lensRadius);
        cam.shiftX = p.Flt("shiftx", cam.shiftX);
        cam.shiftY = p.Flt("shifty", cam.shiftY);
        cam.tiltXDeg = p.Flt("tiltx", cam.tiltXDeg);
        cam.tiltYDeg = p.Flt("tilty", cam.tiltYDeg);
        cam.radialK1 = p.Flt("k1", cam.radialK1);
        cam.radialK2 = p.Flt("k2", cam.radialK2);
        cam.catsEyeStrength = p.Flt("catseye", cam.catsEyeStrength);
        cam.apertureRotation = p.Flt("aperturerotation", cam.apertureRotation);
        cam.vignetteStrength = p.Flt("vignette", cam.vignetteStrength);
        cam.shutterOpen = p.Flt("shutteropen", cam.shutterOpen);
        cam.shutterClose = p.Flt("shutterclose", cam.shutterClose);
        if (const std::string apMap = p.Str("aperturemap"); !apMap.empty())
            cam.apertureMapPath = ResolveAssetOrRaw(apMap, curDir);
        cam.apertureBlades =
            static_cast<int>(p.Flt("apertureblades", static_cast<float>(cam.apertureBlades)));
        cam.fovShorterAxis = true;
        if (const ParamValue* sw = p.Find("screenwindow"); sw && sw->floats.size() >= 4u) {
            std::copy_n(sw->floats.begin(), 4, cam.screenWindow);
            cam.hasScreenWindow = true;
        }
        if (const std::string med = p.Str("medium"); !med.empty()) {
            if (auto mit = st.namedMedia.find(med); mit != st.namedMedia.end())
                st.out->cameraMediumId = static_cast<int32_t>(mit->second);
        }
        if (st.preWorldTransformDirty) st.SyncPreWorldCamera();
        return true;
    }
    if (cmd == "Film") {
        (void)ReadOptStr(tokens, pos);
        const PbrtParams p = ParseParams(tokens, pos, curDir);
        if (const int xr = p.Int("xresolution"), yr = p.Int("yresolution"); xr > 0 && yr > 0) {
            st.out->filmWidth = static_cast<uint32_t>(xr);
            st.out->filmHeight = static_cast<uint32_t>(yr);
            st.out->hasFilmResolution = true;
        }
        if (const std::string fn = p.Str("filename"); !fn.empty())
            st.out->renderDirectives.filmFilename = fn;
        if (const ParamValue* cw = p.Find("cropwindow"); cw && cw->floats.size() >= 4u)
            st.out->renderDirectives.cropWindow =
                std::array<float, 4>{cw->floats[0], cw->floats[1], cw->floats[2], cw->floats[3]};
        if (p.First({"scale", "iso"})) {
            float sc = p.Has("scale") ? p.Flt("scale", 1.0f) : 1.0f;
            if (p.Has("iso")) sc *= (p.Flt("iso", 100.0f) / 100.0f);
            st.out->renderDirectives.filmScale = sc;
        }
        return true;
    }
    if (cmd == "Sampler" || cmd == "Integrator" || cmd == "PixelFilter" || cmd == "Accelerator") {
        const std::string tn = ToLower(ReadOptStr(tokens, pos));
        const PbrtParams p = ParseParams(tokens, pos, curDir);
        auto& rd = st.out->renderDirectives;
        if (cmd == "Sampler") {
            if (!tn.empty()) rd.samplerName = tn;
            if (const int spp = p.Int("pixelsamples"); spp > 0) rd.spp = static_cast<uint32_t>(spp);
        } else if (cmd == "Integrator") {
            if (!tn.empty()) rd.integratorName = tn;
            if (p.Has("maxdepth")) rd.maxDepth = std::max(1, p.Int("maxdepth", 5));
            if (p.Has("regularize")) rd.regularize = p.Bool("regularize", false);
        } else if (cmd == "PixelFilter") {
            if (!tn.empty()) rd.pixelFilterName = tn;
            if (p.Has("radius"))
                rd.filterRadius = std::max(0.0f, p.Flt("radius", 1.0f));
            else if (p.First({"xradius", "yradius", "xwidth", "ywidth"})) {
                const float xw = p.Flt({"xradius", "xwidth"}, 2.0f);
                rd.filterRadius = std::max(0.0f, 0.5f * (xw + p.Flt({"yradius", "ywidth"}, xw)));
            }
            if (p.Has("sigma"))
                rd.filterSigma = std::max(1e-4f, p.Flt("sigma", 0.5f));
            else if (p.Has("alpha"))
                rd.filterSigma = 1.0f / std::sqrt(2.0f * std::max(1e-4f, p.Flt("alpha", 2.0f)));
            if (p.Has("b")) rd.filterB = p.Flt("b", 1.0f / 3.0f);
            if (p.Has("c")) rd.filterC = p.Flt("c", 1.0f / 3.0f);
        }
        return true;
    }
    return false;
}

bool HandlePbrtMedium(PbrtLoaderState& st, const std::string& cmd, const fs::path& curDir,
                      const std::vector<Token>& tokens, size_t& pos) {
    if (cmd == "MakeNamedMedium") {
        const std::string medName = ReadOptStr(tokens, pos);
        const PbrtParams p = ParseParams(tokens, pos, curDir);
        const std::string mt = ToLower(p.Str("type", "homogeneous"));
        const PbrtMeasuredMediumPreset* pr = LookupMediumPreset(p.Str({"preset", "name"}));
        const float g = Clamp(p.Flt("g", pr ? pr->g : 0.0f), -0.99f, 0.99f);
        const float scale = std::max(0.0f, p.Flt("scale", 1.0f));
        Vec3f sa = pr ? pr->sigmaA : Vec3f(0.05f);
        Vec3f ss = pr ? pr->sigmaS : Vec3f(0.25f);
        if (p.Has("sigma_t") ||
            (!pr && p.Has("albedo") && !p.Has("sigma_a") && !p.Has("sigma_s"))) {
            const Vec3f stot = Max(p.Spec("sigma_t", Vec3f(1.0f)), Vec3f(0.0f));
            const Vec3f alb = ClampVec(p.Spec("albedo", Vec3f(0.5f)), 0.0f, 1.0f);
            ss = stot * alb;
            sa = Max(stot * (Vec3f(1.0f) - alb), Vec3f(0.0f));
        }
        if (p.Has("sigma_a")) sa = Max(p.Spec("sigma_a", sa), Vec3f(0.0f));
        if (p.Has("sigma_s")) ss = Max(p.Spec("sigma_s", ss), Vec3f(0.0f));
        const Vec3f le = p.Spec("le");
        const ParamValue* p0Pv = p.Find("p0");
        const ParamValue* p1Pv = p.Find("p1");
        const bool hasB = p0Pv && p0Pv->floats.size() >= 3u && p1Pv && p1Pv->floats.size() >= 3u;
        const Point3f p0 =
            hasB ? Point3f(p0Pv->floats[0], p0Pv->floats[1], p0Pv->floats[2]) : Point3f(-10.0f);
        const Point3f p1 =
            hasB ? Point3f(p1Pv->floats[0], p1Pv->floats[1], p1Pv->floats[2]) : Point3f(10.0f);
        const std::string fname = p.Str({"filename", "densityfile"});
        const ParamValue* densPv = p.Find("density");
        const bool hasIn = densPv && !densPv->floats.empty();
        const bool isHet = (mt == "heterogeneous" || mt == "nanovdb" || mt == "cloud" ||
                            mt == "uniformgrid" || !fname.empty() || hasIn);
        const uint32_t prio = static_cast<uint32_t>(std::max(0, p.Int("priority", 10)));
        auto slice = [&](const char* k, size_t cnt, std::vector<float>* dst) {
            if (const ParamValue* pv = p.Find(k); pv && cnt > 0u && pv->floats.size() >= cnt) {
                dst->assign(pv->floats.begin(),
                            pv->floats.begin() + static_cast<std::ptrdiff_t>(cnt));
                return true;
            }
            return false;
        };

        uint32_t medIdx = 0u;
        bool regHet = false;
        if (isHet) {
            HostVolumeGrid vol;
            bool ok = false;
            if (!fname.empty()) {
                ok = LoadVolumeGridRelativeOrRaw(fname, curDir, &vol);
            } else if (hasIn) {
                const int nx = std::max(1, p.Int("nx", 1));
                const int ny = std::max(1, p.Int("ny", 1));
                const int nz = std::max(1, p.Int("nz", 1));
                const size_t expN = static_cast<size_t>(nx) * ny * nz;
                if (slice("density", expN, &vol.density)) {
                    vol.nx = static_cast<uint32_t>(nx);
                    vol.ny = static_cast<uint32_t>(ny);
                    vol.nz = static_cast<uint32_t>(nz);
                    vol.bMin = hasB ? p0 : Point3f(0.0f);
                    vol.bMax = hasB ? p1 : Point3f(1.0f);
                    (void)slice("temperature", expN, &vol.temperature);
                    ok = true;
                }
            } else if (mt == "cloud") {
                vol = MakeProceduralCloudVolume(32u, 32u, 32u, hasB ? p0 : Point3f(-1.0f),
                                                hasB ? p1 : Point3f(1.0f), 1337u);
                ok = true;
            }
            if (ok) {
                if (vol.velocity.empty())
                    (void)slice("velocity", static_cast<size_t>(vol.nx) * vol.ny * vol.nz * 3u,
                                &vol.velocity);
                if (hasB) {
                    vol.bMin = p0;
                    vol.bMax = p1;
                }
                if (const float tOff = p.Flt("temperatureoffset");
                    !vol.temperature.empty() && tOff != 0.0f)
                    for (float& tv : vol.temperature)
                        tv = std::max(0.0f, tv + tOff);
                GpuMedium med{};
                med.sigmaA = sa;
                med.sigmaS = ss;
                med.g = g;
                med.densityScale = scale;
                med.blackbodyTempScale = std::max(1.0f, p.Flt("temperaturescale", 2800.0f));
                const float leS = p.Flt("lescale");
                if (!vol.temperature.empty() && (leS > 0.0f || Luminance(le) > 0.0f))
                    med.blackbodyIntensity = (leS > 0.0f) ? leS : Luminance(le);
                else
                    med.emission = le;
                med.sigmaASpdId = p.Spd("sigma_a", st.out, 1.0f);
                med.priority = prio;
                med.velocityScale = p.Flt("velocityscale", !vol.velocity.empty() ? 1.0f : 0.0f);
                ParsePbrtMediumPhase(p, &med);
                medIdx = RegisterHeterogeneousVolumeMedium(st.out, std::move(vol), med,
                                                           st.state.CtmStart());
                regHet = true;
            }
        }
        if (!regHet) {
            GpuMedium med =
                hasB ? MakeBoundedHomogeneousMedium(p0, p1, sa * scale, ss * scale, g, le)
                     : MakeHomogeneousMedium(sa * scale, ss * scale, g, kInfinity, le);
            med.sigmaASpdId = p.Spd("sigma_a", st.out, scale);
            med.priority = prio;
            med.velocityScale = p.Flt("velocityscale");
            ParsePbrtMediumPhase(p, &med);
            AttachMediumTransformIfNonIdentity(st.out, &med, st.state.CtmStart());
            medIdx = static_cast<uint32_t>(st.out->media.size());
            st.out->media.push_back(med);
        }
        if (!medName.empty()) st.namedMedia[medName] = medIdx;
        return true;
    }
    if (cmd == "MediumInterface") {
        const std::string inN = ReadOptStr(tokens, pos);
        const std::string outN = ReadOptStr(tokens, pos);
        if (!st.inWorld) {
            const std::string& cm = !outN.empty() ? outN : inN;
            if (auto mit = st.namedMedia.find(cm); !cm.empty() && mit != st.namedMedia.end())
                st.out->cameraMediumId = static_cast<int32_t>(mit->second);
        } else {
            st.state.insideMedium = inN;
            st.state.outsideMedium = outN;
        }
        return true;
    }
    return false;
}

void HandlePbrtTexture(PbrtLoaderState& st, const fs::path& curDir,
                       const std::vector<Token>& tokens, size_t& pos) {
    const std::string texName = (pos < tokens.size()) ? tokens[pos++].text : "";
    const std::string specType = ToLower((pos < tokens.size()) ? tokens[pos++].text : "spectrum");
    const std::string texType = ToLower((pos < tokens.size()) ? tokens[pos++].text : "");
    const PbrtParams p = ParseParams(tokens, pos, curDir);

    PbrtTexture pt;
    pt.isFloat = (specType == "float");
    pt.sourceDir = curDir;
    ProceduralGraphBuilder b(&st.out->proceduralNodes, &st.out->proceduralRampStops);
    const float us = p.Flt("uscale", 1.0f);
    const float vs = p.Flt("vscale", 1.0f);
    const float ud = p.Flt("udelta");
    const float vd = p.Flt("vdelta");
    auto arg = [&](const std::string& k, const Vec3f& dc, float df, bool flt, int32_t* nid,
                   Vec3f* cv) {
        if (const std::string tref = p.Tex(k); !tref.empty()) {
            if (auto it = st.texMap.find(tref); it != st.texMap.end()) {
                *cv = it->second.constColor;
                *nid = EnsurePbrtProcNode(it->second, curDir, st.texCache, st.out);
                return true;
            }
        }
        *nid = -1;
        *cv = flt ? Vec3f(p.Flt(k, df)) : p.Spec(k, dc);
        return false;
    };

    if (texType == "imagemap") {
        if (const std::string fname = p.Str("filename"); !fname.empty()) {
            pt.hasImageSpec = true;
            pt.imagePath = fname;
            pt.imageGamma = p.Bool("gamma", !pt.isFloat);
            pt.wrap = ParseWrapModeString(p.Str("wrap", "repeat"));
            pt.filter = ParseFilterModeString(p.Str("filter", "linear"));
            pt.scaleVal = p.Flt("scale", 1.0f);
            pt.uscale = us;
            pt.vscale = vs;
            pt.udelta = ud;
            pt.vdelta = vd;
        }
    } else if (texType == "constant") {
        pt.constColor = pt.isFloat ? Vec3f(p.Flt("value", 1.0f)) : p.Spec("value", Vec3f(1.0f));
        pt.constFloat = pt.isFloat ? pt.constColor.x : Luminance(pt.constColor);
        pt.procNodeId = b.EmitConstant(pt.constColor, pt.constFloat);
        pt.isConstNode = true;
    } else if (texType == "uv") {
        const int32_t uvBase = b.EmitCoord(2u);
        pt.procNodeId = IsNonIdentityUvTransform({us, vs}, {ud, vd})
                            ? b.EmitUvTransform(uvBase, {us, vs}, 0.0f, {ud, vd})
                            : uvBase;
    } else if (texType == "checkerboard") {
        const int dim = p.Int("dimension", 2);
        int32_t n1 = -1;
        int32_t n2 = -1;
        Vec3f c1(1.0f);
        Vec3f c2(0.0f);
        const bool h1 = arg("tex1", Vec3f(1.0f), 1.0f, pt.isFloat, &n1, &c1);
        const bool h2 = arg("tex2", Vec3f(0.0f), 0.0f, pt.isFloat, &n2, &c2);
        GpuProceduralNode chk{};
        chk.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
        chk.mode = (dim == 3) ? 0u : 1u;
        chk.coordSpace = static_cast<uint32_t>((dim == 3) ? ProceduralCoordSpace::kObjectPref
                                                          : ProceduralCoordSpace::kUv);
        if (dim != 3 &&
            (std::fabs(us - vs) > 1e-5f || std::fabs(ud) > 1e-5f || std::fabs(vd) > 1e-5f)) {
            chk.inputA = b.EmitUvTransform(b.EmitCoord(2u), {us, vs}, 0.0f, {ud, vd});
            chk.scale = 1.0f;
        } else {
            chk.scale = us;
            chk.offset = {ud, vd, 0.0f};
        }
        chk.colorA = (h1 || h2) ? Vec3f(0.0f) : c1;
        chk.colorB = (h1 || h2) ? Vec3f(1.0f) : c2;
        const int32_t cid = b.PushNode(chk);
        pt.procNodeId = (h1 || h2) ? b.EmitMix(n1, n2, cid, c1, c2, 0.5f, 0u) : cid;
    } else if (texType == "dots") {
        int32_t nIn = -1;
        int32_t nOut = -1;
        Vec3f cIn(1.0f);
        Vec3f cOut(0.0f);
        arg(p.Has("inside") ? "inside" : "tex1", Vec3f(1.0f), 1.0f, pt.isFloat, &nIn, &cIn);
        arg(p.Has("outside") ? "outside" : "tex2", Vec3f(0.0f), 0.0f, pt.isFloat, &nOut, &cOut);
        pt.procNodeId = b.EmitDotPattern(-1, {us, vs}, {ud, vd}, nIn, cIn, nOut, cOut);
    } else if (texType == "bilerp") {
        const Vec3f v00 = p.Spec("v00");
        const Vec3f v01 = p.Spec("v01", Vec3f(1.0f));
        const Vec3f v10 = p.Spec("v10");
        const Vec3f v11 = p.Spec("v11", Vec3f(1.0f));
        pt.image = BakeLinearHostTexture(64u, 64u, TextureWrap::kRepeat, TextureWrap::kSameAsU,
                                         TextureFilter::kLinear, [&](uint32_t x, uint32_t y) {
                                             const float u = (static_cast<float>(x) + 0.5f) / 64.0f;
                                             const float v = (static_cast<float>(y) + 0.5f) / 64.0f;
                                             float tu = u * us + ud;
                                             float tv = v * vs + vd;
                                             tu -= std::floor(tu);
                                             tv -= std::floor(tv);
                                             const Vec3f c =
                                                 Lerp(tv, Lerp(tu, v00, v10), Lerp(tu, v01, v11));
                                             return Vec4f(c.x, c.y, c.z, 1.0f);
                                         });
        pt.hasImage = true;
    } else if (texType == "scale") {
        int32_t n1 = -1;
        int32_t n2 = -1;
        Vec3f c1(1.0f);
        Vec3f c2(1.0f);
        const bool h1 = arg(p.Has("tex") ? "tex" : "tex1", Vec3f(1.0f), 1.0f, pt.isFloat, &n1, &c1);
        const bool h2 =
            arg(p.Has("scale") ? "scale" : "tex2", Vec3f(1.0f), 1.0f, pt.isFloat, &n2, &c2);
        pt.constColor = c1 * c2;
        pt.constFloat = pt.isFloat ? (c1.x * c2.x) : Luminance(pt.constColor);
        pt.procNodeId = b.EmitMath(1u, n1, n2, -1, c1, c2, c1.x, c2.x);
        pt.isConstNode = !(h1 || h2);
    } else if (texType == "mix") {
        int32_t n1 = -1;
        int32_t n2 = -1;
        int32_t nA = -1;
        Vec3f c1(0.0f);
        Vec3f c2(1.0f);
        Vec3f cA(0.5f);
        const bool h1 = arg("tex1", Vec3f(0.0f), 0.0f, pt.isFloat, &n1, &c1);
        const bool h2 = arg("tex2", Vec3f(1.0f), 1.0f, pt.isFloat, &n2, &c2);
        const bool hA = arg("amount", Vec3f(0.5f), 0.5f, true, &nA, &cA);
        const float a = Clamp(cA.x, 0.0f, 1.0f);
        pt.constColor = Lerp(a, c1, c2);
        pt.constFloat = Luminance(pt.constColor);
        pt.procNodeId = b.EmitMix(n1, n2, nA, c1, c2, a, 0u);
        pt.isConstNode = !(h1 || h2 || hA);
    } else if (texType == "fbm" || texType == "wrinkled" || texType == "windy" ||
               texType == "marble") {
        GpuProceduralNode pn{};
        pn.type = static_cast<uint32_t>(ProceduralNodeType::kFbm3D);
        pn.mode = (texType == "marble") ? 1u : ((texType == "wrinkled") ? 2u : 0u);
        if (ToLower(p.Str("mapping")) == "uv")
            pn.coordSpace = static_cast<uint32_t>(ProceduralCoordSpace::kUv);
        pn.octaves = static_cast<uint32_t>(std::clamp(p.Int("octaves", 8), 1, 8));
        pn.gain = Clamp(p.Flt("roughness", 0.5f), 0.0f, 1.0f);
        pn.lacunarity = fmaxf(1.0f, p.Flt("omega", 2.0f));
        pn.scale = fmaxf(1e-3f, p.Flt("scale", 1.0f) *
                                    ((texType == "marble") ? 1.0f : p.Flt("variation", 1.0f)));
        pn.colorB = Vec3f(1.0f);
        const int32_t fbmIdx = b.PushNode(pn);
        pt.procNodeId = (texType == "marble")
                            ? b.EmitColorRamp(fbmIdx,
                                              {GpuColorRampStop{0.0f, 0.14f, 0.12f, 0.11f},
                                               GpuColorRampStop{0.45f, 0.52f, 0.46f, 0.41f},
                                               GpuColorRampStop{1.0f, 0.90f, 0.87f, 0.82f}},
                                              3u)
                            : fbmIdx;
    }
    if (!texName.empty()) st.texMap[texName] = std::move(pt);
}

void FinalizePbrtSceneMotion(PbrtLoaderState& st) {
    SceneData* out = st.out;
    if (!out->triMotion.empty() || !out->triNormalMotion.empty()) {
        out->triMotion.resize(out->mesh.geom.size(), TriGeomMotion{});
        out->triNormalMotion.resize(out->mesh.geom.size(), TriNormalMotion{});
    }
    if (!out->blasTriMotion.empty() || !out->blasTriNormalMotion.empty()) {
        out->blasTriMotion.resize(out->blasMeshes.size());
        out->blasTriNormalMotion.resize(out->blasMeshes.size());
        for (size_t bi = 0u; bi < out->blasMeshes.size(); ++bi) {
            if (!out->blasTriMotion[bi].empty())
                out->blasTriMotion[bi].resize(out->blasMeshes[bi].geom.size(), TriGeomMotion{});
            if (!out->blasTriNormalMotion[bi].empty())
                out->blasTriNormalMotion[bi].resize(out->blasMeshes[bi].geom.size(),
                                                    TriNormalMotion{});
        }
    }
    if (st.anyInstanceHasMotion && !out->instances.empty() &&
        st.instMotionPairs.size() == out->instances.size()) {
        const auto [t0, t1] = st.ResolveMotionBounds();
        out->motionTimeStart = t0;
        out->motionTimeEnd = t1;
        out->instanceKeyTransforms.resize(2u);
        out->instanceKeyTransforms[0].resize(out->instances.size());
        out->instanceKeyTransforms[1].resize(out->instances.size());
        for (size_t ii = 0u; ii < out->instances.size(); ++ii) {
            out->instanceKeyTransforms[0][ii] = st.instMotionPairs[ii].first;
            out->instanceKeyTransforms[1][ii] = st.instMotionPairs[ii].second;
        }
    }
    if (!out->extraPrimMotion.empty()) {
        const auto [t0, t1] = st.ResolveMotionBounds();
        out->motionTimeStart = t0;
        out->motionTimeEnd = t1;
    }
}

} // namespace

bool LoadPbrtScene(const std::string& path, SceneData* out) {
    if (!out) return false;
    std::vector<fs::path> sourceDirs;
    std::unordered_set<std::string> activeIncludes;
    std::vector<Token> tokens;
    bool cycleDetected = false;
    if (!ExpandPbrtIncludesRecursive(fs::path(path), sourceDirs, activeIncludes, tokens,
                                     &cycleDetected) ||
        cycleDetected)
        return false;

    PbrtLoaderState st;
    st.out = out;
    st.defaultMatId = out->AddMaterial(MakeMatteMaterial(Vec3f(0.5f)));
    st.state.currentMatId = st.defaultMatId;
    st.namedCoordSystems["world"] = {Mat4f::Identity(), Mat4f::Identity()};

    for (size_t pos = 0u; pos < tokens.size();) {
        if (!IsDirective(tokens[pos])) {
            ++pos;
            continue;
        }
        const fs::path& curDir = sourceDirs[tokens[pos].dirIdx];
        const std::string cmd = tokens[pos++].text;
        if (HandlePbrtCameraAndFilm(st, cmd, curDir, tokens, pos) ||
            HandlePbrtMedium(st, cmd, curDir, tokens, pos) ||
            HandlePbrtLight(st, cmd, curDir, tokens, pos) ||
            HandlePbrtObjectInstance(st, cmd, tokens, pos))
            continue;

        if (cmd == "WorldBegin") {
            if (st.preWorldTransformDirty) st.SyncPreWorldCamera();
            st.namedCoordSystems["camera"] = {st.state.xf.ctm.Inverse(),
                                              st.state.xf.ctmEnd.Inverse()};
            st.activeTransformMode = ActiveTransformMode::kAll;
            st.preWorldEndDirty = false;
            st.inWorld = true;
            st.state = GraphicsState{};
            st.state.currentMatId = st.defaultMatId;
        } else if (cmd == "WorldEnd") {
            break;
        } else if (cmd == "ActiveTransform") {
            const std::string m = ToLower(pos < tokens.size() ? tokens[pos++].text : "all");
            st.activeTransformMode = (m == "starttime")
                                         ? ActiveTransformMode::kStartTime
                                         : ((m == "endtime") ? ActiveTransformMode::kEndTime
                                                             : ActiveTransformMode::kAll);
        } else if (cmd == "CoordinateSystem") {
            if (const std::string cn = ReadOptStr(tokens, pos); !cn.empty())
                st.namedCoordSystems[cn] = {st.state.CtmStart(), st.state.CtmEnd()};
        } else if (cmd == "CoordSysTransform") {
            if (const std::string cn = ReadOptStr(tokens, pos); !cn.empty()) {
                if (auto it = st.namedCoordSystems.find(cn); it != st.namedCoordSystems.end()) {
                    st.ApplyTransform(it->second.first, true);
                    if (st.activeTransformMode == ActiveTransformMode::kAll &&
                        HasSplitMotionDifference(it->second.first, it->second.second)) {
                        st.state.xf.ctmEnd = it->second.second;
                        st.state.xf.hasSplitMotion = st.state.xf.endCtmTouched = true;
                    }
                    if (!st.inWorld) st.SyncPreWorldCamera();
                }
            }
        } else if (cmd == "Identity") {
            st.ApplyTransform(Mat4f::Identity(), true);
        } else if (cmd == "Translate" || cmd == "Scale") {
            const float x = ReadTokenFloat(tokens, pos);
            const float y = ReadTokenFloat(tokens, pos);
            const float z = ReadTokenFloat(tokens, pos);
            st.ApplyTransform(
                cmd == "Translate" ? Mat4f::Translate({x, y, z}) : Mat4f::Scale({x, y, z}), false);
        } else if (cmd == "Rotate") {
            const float a = ReadTokenFloat(tokens, pos);
            const float x = ReadTokenFloat(tokens, pos);
            const float y = ReadTokenFloat(tokens, pos);
            const float z = ReadTokenFloat(tokens, pos);
            st.ApplyTransform(Mat4f::Rotate(a, {x, y, z}), false);
        } else if (cmd == "Transform" || cmd == "ConcatTransform") {
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kLBracket) ++pos;
            float m16[16]{};
            for (float& v : m16)
                v = ReadTokenFloat(tokens, pos);
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kRBracket) ++pos;
            st.ApplyTransform(Mat4f::FromColMajor(m16), cmd == "Transform");
        } else if (cmd == "AttributeBegin") {
            st.attrStack.push_back(st.state);
        } else if (cmd == "AttributeEnd") {
            if (!st.attrStack.empty()) {
                st.state = st.attrStack.back();
                st.attrStack.pop_back();
            }
        } else if (cmd == "TransformBegin") {
            st.xformStack.push_back(st.state.xf);
        } else if (cmd == "TransformEnd") {
            if (!st.xformStack.empty()) {
                st.state.xf = st.xformStack.back();
                st.xformStack.pop_back();
            }
        } else if (cmd == "ReverseOrientation") {
            st.state.reverseOrientation = !st.state.reverseOrientation;
        } else if (cmd == "Texture") {
            HandlePbrtTexture(st, curDir, tokens, pos);
        } else if (cmd == "MakeNamedMaterial" || cmd == "Material") {
            const std::string first = (pos < tokens.size()) ? tokens[pos++].text : "";
            const PbrtParams p = ParseParams(tokens, pos, curDir);
            const std::string type = (cmd == "MakeNamedMaterial")
                                         ? p.Str("type", "matte")
                                         : (first.empty() ? "matte" : first);
            const uint32_t mid =
                BuildPbrtMaterial(type, p, st.texMap, st.texCache, st.namedMaterials, out);
            if (cmd == "MakeNamedMaterial")
                st.namedMaterials[first] = mid;
            else
                st.state.currentMatId = mid;
            if (PbrtMatDisplacement md = ExtractPbrtDisplacement(p, true); md.desc.valid)
                st.matDisplacements[mid] = std::move(md);
        } else if (cmd == "NamedMaterial") {
            if (const std::string n = (pos < tokens.size()) ? tokens[pos++].text : ""; !n.empty()) {
                if (auto it = st.namedMaterials.find(n); it != st.namedMaterials.end())
                    st.state.currentMatId = it->second;
            }
        } else if (cmd == "Shape") {
            HandlePbrtShape(st, curDir, tokens, pos);
        }
    }

    FinalizePbrtSceneMotion(st);
    return out->HasRenderableContent();
}

} // namespace pbrt
