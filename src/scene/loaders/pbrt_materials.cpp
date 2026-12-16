#include "scene/loaders/pbrt_loader_internal.hpp"

namespace pbrt {
namespace pbrt_detail {

namespace {

float ConvertPbrtRoughness(float r, bool remap, bool allowZero) {
    if (allowZero && r <= 0.0f) return 0.0f;
    return Clamp(sqrtf(fmaxf(remap ? PbrtRoughnessToAlpha(r) : fmaxf(r, 1e-6f), 1e-6f)), 0.005f,
                 1.0f);
}

struct PbrtMatCtx {
    PbrtMatCtx(const PbrtParams& pIn, PbrtTexMap& texMapIn, SceneTextureCache& texCacheIn,
               const std::unordered_map<std::string, uint32_t>& namedMaterialsIn, SceneData* outIn)
        : p(pIn), texMap(texMapIn), texCache(texCacheIn), namedMaterials(namedMaterialsIn),
          out(outIn) {}
    const PbrtParams& p;
    PbrtTexMap& texMap;
    SceneTextureCache& texCache;
    const std::unordered_map<std::string, uint32_t>& namedMaterials;
    SceneData* out = nullptr;

    TextureMipMode albMip = TextureMipMode::kStandard;
    std::string albTexName;
    bool remapRough = true;
    bool hasMatExt = false;
    bool skipGenSheenCoat = false;
    int32_t albTex = -1;
    int32_t specTex = -1;
    int32_t roughTex = -1;
    GpuMaterial gm{};
    GpuMaterialSpectral spec{};
    GpuMaterialExt ext{};
    HostProceduralMaterialBinding procBind{};

    int32_t& Proc(ProceduralChannel ch) { return procBind.channelNode[static_cast<size_t>(ch)]; }

    const PbrtTexture* TryBind(const std::string& key, bool mainAlb, int32_t* texOut,
                               int32_t* procOut, bool imgToProc, bool* bound) {
        *bound = false;
        const std::string tref = p.Tex(key);
        auto tit = tref.empty() ? texMap.end() : texMap.find(tref);
        if (tit == texMap.end()) return nullptr;
        PbrtTexture& pt = tit->second;
        if (pt.NeedsProcNode()) {
            if (procOut) *procOut = EnsurePbrtProcNode(pt, p.dir, texCache, out);
            *bound = true;
        } else if (pt.HasImage()) {
            const TextureMipMode mm = mainAlb ? albMip : TextureMipMode::kStandard;
            if (texOut)
                *texOut = EnsurePbrtImageUploaded(pt, p.dir, texCache, out, mm);
            else if (imgToProc && procOut)
                *procOut = EnsurePbrtProcNode(pt, p.dir, texCache, out, mm);
            if (mainAlb) albTexName = tref;
            *bound = true;
        }
        return &pt;
    }

    Vec3f ColorSlot(const std::string& k, const Vec3f& def, int32_t* texOut, int32_t* procOut,
                    bool mainAlb, bool imgToProc = false) {
        bool bound = false;
        if (const PbrtTexture* pt = TryBind(k, mainAlb, texOut, procOut, imgToProc, &bound))
            return bound ? Vec3f(1.0f) : pt->constColor;
        return p.Spec(k, def);
    }

    Vec3f Color(const std::string& k, const Vec3f& def, int32_t* texOut, bool isAlb = true) {
        return ColorSlot(k, def, texOut, isAlb ? &Proc(ProceduralChannel::kAlbedo) : nullptr,
                         isAlb);
    }

    Vec3f FirstColor(std::initializer_list<const char*> ks, const Vec3f& def, int32_t* texOut,
                     int32_t* procOut, bool mainAlb, const char** outKey = nullptr) {
        if (const char* k = p.FirstKey(ks)) {
            if (outKey) *outKey = k;
            return ColorSlot(k, def, texOut, procOut, mainAlb);
        }
        return def;
    }

    float Scalar(const std::string& k, float def, int32_t* procOut, int32_t* texOut) {
        bool bound = false;
        if (const PbrtTexture* pt = TryBind(k, false, texOut, procOut, true, &bound))
            return bound ? 1.0f : pt->constFloat;
        return p.Flt(k, def);
    }

    void RoughPair(const std::string& prefix, bool fallbackUnpref, float defU, float defV,
                   bool remap, bool allowZero, float* outU, float* outV, int32_t* rTexOut,
                   int32_t* procOut) {
        std::string kU = prefix + "uroughness";
        std::string kV = prefix + "vroughness";
        std::string kR = prefix + "roughness";
        if (!prefix.empty() && fallbackUnpref && !p.Has(kU) && !p.Has(kV) && !p.Has(kR)) {
            kU = "uroughness";
            kV = "vroughness";
            kR = "roughness";
        }
        auto findT = [&](const std::string& ref) -> PbrtTexture* {
            auto it = ref.empty() ? texMap.end() : texMap.find(ref);
            return (it != texMap.end()) ? &it->second : nullptr;
        };
        const std::string rRef = p.Tex(kR);
        PbrtTexture* rP = findT(rRef);
        PbrtTexture* uP = findT(p.Tex(kU).empty() ? rRef : p.Tex(kU));
        PbrtTexture* vP = findT(p.Tex(kV).empty() ? rRef : p.Tex(kV));
        if (procOut && ((rP && rP->NeedsProcOrUdim()) || (uP && uP->NeedsProcOrUdim()))) {
            *procOut =
                EnsurePbrtProcNode((rP && rP->NeedsProcOrUdim()) ? *rP : *uP, p.dir, texCache, out);
            *outU = *outV = 0.5f;
            return;
        }
        auto makeT = [&](const std::string& k, PbrtTexture* tp, float d) {
            if (tp) return *tp;
            PbrtTexture t;
            t.isFloat = true;
            t.constFloat = p.Flt(k, p.Flt(kR, d));
            t.constColor = Vec3f(t.constFloat);
            return t;
        };
        PbrtTexture uT = makeT(kU, uP, defU);
        PbrtTexture vT = makeT(kV, vP, defV);
        if ((uP && uP->HasImage() && !uP->NeedsProcOrUdim()) ||
            (vP && vP->HasImage() && !vP->NeedsProcOrUdim())) {
            *outU = *outV = 1.0f;
            if (rTexOut) *rTexOut = BakeRoughnessTexture(uT, vT, remap, p.dir, texCache, out);
        } else {
            *outU = ConvertPbrtRoughness(uT.constFloat, remap, allowZero);
            *outV = ConvertPbrtRoughness(vT.constFloat, remap, allowZero);
        }
    }

    void Rough(float defU, float defV, bool allowZero, float* outU, float* outV) {
        RoughPair("", false, defU, defV, remapRough, allowZero, outU, outV, &roughTex,
                  &Proc(ProceduralChannel::kRoughness));
    }

    void BindScalarExt(const std::string& k, float* dst, float lo, float hi, ProceduralChannel ch,
                       int32_t* extTex) {
        int32_t tex = -1;
        *dst = Clamp(Scalar(k, *dst, &Proc(ch), &tex), lo, hi);
        if (tex >= 0) {
            *extTex = tex;
            hasMatExt = true;
        }
    }

    void BindColorExt(const std::string& k, Vec3f* dst, ProceduralChannel ch, int32_t* extTex) {
        int32_t tex = -1;
        *dst = ColorSlot(k, *dst, &tex, &Proc(ch), false, true);
        if (tex >= 0) {
            *extTex = tex;
            hasMatExt = true;
        }
    }
};

void BuildGlassPbrtMaterial(PbrtMatCtx& c) {
    const Vec3f kr = c.Color("kr", Vec3f(1.0f), &c.specTex);
    const Vec3f kt = c.Color("kt", Vec3f(1.0f), &c.albTex);
    float rU = 0.0f;
    float rV = 0.0f;
    c.Rough(0.0f, 0.0f, true, &rU, &rV);
    c.gm = MakeGlassMaterial(kr, kt, c.p.Flt({"eta", "index"}, 1.5f), rU, rV);
    c.gm.dispersionAbbe = fmaxf(0.0f, c.p.Flt({"abbe", "dispersion"}, 0.0f));
    if (const ParamValue* sm = c.p.Find("sellmeier"); sm && sm->floats.size() >= 6u) {
        c.spec.sellmeierSpdId = RegisterSellmeierSpd(c.out, sm->floats.data(), sm->floats.size());
        c.gm.eta = SellmeierIOR(sm->floats[0], sm->floats[1], sm->floats[2], sm->floats[3],
                                sm->floats[4], sm->floats[5], 587.56f);
    } else if (const std::string en = ToLower(c.p.Str("eta")); !en.empty()) {
        static constexpr std::pair<const char*, std::array<float, 7>> kSchott[] = {
            {"glass-bk7",
             {1.03961212f, 0.00600069867f, 0.231792344f, 0.0200179144f, 1.01046945f, 103.560653f,
              64.17f}},
            {"glass-baf10",
             {1.5851495f, 0.00926681282f, 0.143559385f, 0.0424489805f, 1.08521269f, 105.613573f,
              47.11f}},
            {"glass-fk51a",
             {0.971247817f, 0.00472301995f, 0.216901417f, 0.0153575612f, 0.904651666f, 168.68133f,
              84.47f}},
            {"glass-lasf9",
             {2.00029547f, 0.0121426017f, 0.298926886f, 0.0538736236f, 1.80691843f, 156.530829f,
              32.17f}},
            {"glass-f5",
             {1.3104463f, 0.00958633048f, 0.19603426f, 0.0457627627f, 0.96612977f, 115.011883f,
              38.03f}},
            {"glass-sf11",
             {1.73759695f, 0.013188707f, 0.313747346f, 0.0623068142f, 1.89878101f, 155.23629f,
              25.76f}},
        };
        const std::string key = (en == "glass-f10" || en == "glass-f11") ? "glass-sf11" : en;
        for (const auto& [name, bc] : kSchott) {
            if (key == name) {
                c.spec.sellmeierSpdId = RegisterSellmeierSpd(c.out, bc.data(), 6u);
                c.gm.eta = SellmeierIOR(bc[0], bc[1], bc[2], bc[3], bc[4], bc[5], 587.56f);
                if (c.gm.dispersionAbbe <= 0.0f) c.gm.dispersionAbbe = bc[6];
                break;
            }
        }
    }
    if (c.albTex < 0) c.spec.albedoSpdId = c.p.Spd("kt", c.out);
}

void BuildCoatedPbrtMaterial(PbrtMatCtx& c, bool isDiffuse) {
    GpuMaterial bot{};
    GpuMaterialSpectral botSpec{};
    int32_t botPAlb = -1;
    int32_t botPRough = -1;
    if (isDiffuse) {
        int32_t botATex = -1;
        const char* dk = "reflectance";
        const Vec3f kd = c.FirstColor({"diffuse.reflectance", "reflectance", "kd"}, Vec3f(0.5f),
                                      &botATex, &botPAlb, true, &dk);
        const float dR =
            c.p.Has("diffuse.roughness")
                ? ConvertPbrtRoughness(c.p.Flt("diffuse.roughness"),
                                       c.p.Bool("diffuse.remaproughness", c.remapRough), true)
                : Clamp(c.p.Flt({"diffuse.sigma", "sigma"}) / 90.0f, 0.0f, 1.0f);
        bot = MakeMatteMaterial(kd, dR);
        bot.albedoTexId = botATex;
        if (botPAlb >= 0) bot.flags |= kMatFlagProcedural;
        if (botATex < 0 && botPAlb < 0) botSpec.albedoSpdId = c.p.Spd(dk, c.out);
    } else {
        int32_t cRTex = -1;
        int32_t cRoughTex = -1;
        const char* rk = c.p.Has("conductor.reflectance") ? "conductor.reflectance" : "reflectance";
        const Vec3f cr = c.ColorSlot(rk, Vec3f(-1.0f), &cRTex, &botPAlb, true);
        float cRU = 0.01f;
        float cRV = 0.01f;
        c.RoughPair("conductor.", false, 0.01f, 0.01f,
                    c.p.Bool("conductor.remaproughness", c.remapRough), false, &cRU, &cRV,
                    &cRoughTex, &botPRough);
        if (cr.x >= 0.0f && (cRTex >= 0 || botPAlb >= 0)) {
            bot = MakePrincipledMaterial(cr, 1.0f, cRU, 1.5f, cRV);
            bot.albedoTexId = cRTex;
            if (botPAlb >= 0) bot.flags |= kMatFlagProcedural;
        } else if (cr.x >= 0.0f) {
            const Vec3f r = ClampVec(cr, 1e-4f, 0.9999f);
            const Vec3f one(1.0f);
            bot = MakeMetalMaterial((one - r) / (one + r),
                                    {2.0f * sqrtf(r.x) / (1.0f + r.x),
                                     2.0f * sqrtf(r.y) / (1.0f + r.y),
                                     2.0f * sqrtf(r.z) / (1.0f + r.z)},
                                    cRU, cRV);
            bot.albedo = cr;
            botSpec.albedoSpdId = c.p.Spd(rk, c.out);
        } else {
            bot = MakeMetalMaterial(c.p.Spec("conductor.eta", {0.27f, 0.68f, 1.22f}),
                                    c.p.Spec("conductor.k", {3.60f, 2.63f, 2.29f}), cRU, cRV);
            botSpec.etaSpdId = c.p.Spd("conductor.eta", c.out);
            botSpec.kSpdId = c.p.Spd("conductor.k", c.out);
        }
        bot.roughMetalTexId = cRoughTex;
        if (cRoughTex >= 0) bot.flags |= kMatFlagAnisoRoughTex;
        if (botPRough >= 0) bot.flags |= kMatFlagProcedural;
    }

    HostProceduralMaterialBinding cpb;
    cpb.albedoReplace = true;
    BindProceduralChannel(&cpb, ProceduralChannel::kAlbedo, botPAlb);
    BindProceduralChannel(&cpb, ProceduralChannel::kRoughness, botPRough);
    const uint32_t childId = FinalizeSceneMaterial(c.out, bot, nullptr, &cpb, &botSpec);
    if (botPAlb >= 0) c.Proc(ProceduralChannel::kAlbedo) = botPAlb;

    float cRU = 0.02f;
    float cRV = 0.02f;
    c.RoughPair("interface.", true, 0.02f, 0.02f,
                c.p.Bool("interface.remaproughness", c.remapRough), true, &cRU, &cRV, &c.roughTex,
                &c.Proc(ProceduralChannel::kRoughness));
    Vec3f sigA(0.0f);
    if (c.p.Has("sigma_a"))
        sigA = Max(c.p.Spec("sigma_a"), Vec3f(0.0f));
    else if (c.p.Has("albedo"))
        sigA = ComputeBeerLambertSigma(c.p.Spec("albedo", Vec3f(1.0f)));
    c.gm = MakeLayeredMaterial(childId, fmaxf(1.0f, c.p.Flt({"interface.eta", "eta"}, 1.5f)), cRU,
                               fmaxf(0.0f, c.p.Flt("thickness", 0.01f)), sigA);
    c.gm.roughnessV = cRV;
    c.gm.albedo = bot.albedo;
    int32_t coatNorm = -1;
    ResolveNormalOrBumpSlot(c.p, "interface.normalmap", c.texMap, c.texCache, c.out, true,
                            &coatNorm, nullptr);
    if (coatNorm >= 0) {
        c.ext.coatNormalTexId = coatNorm;
        c.ext.coatNormalScale = c.p.Flt("interface.normalscale", 1.0f);
        c.gm.clearcoat = 1.0f;
        c.gm.clearcoatRoughness = Clamp(cRU, 0.01f, 1.0f);
        c.hasMatExt = c.skipGenSheenCoat = true;
    }
}

void BuildSubsurfacePbrtMaterial(PbrtMatCtx& c) {
    const PbrtMeasuredMediumPreset* pr = LookupMediumPreset(c.p.Str({"preset", "name"}));
    const float g = Clamp(c.p.Flt("g", pr ? pr->g : 0.0f), -0.99f, 0.99f);
    Vec3f alb(0.75f);
    Vec3f mfp(0.05f);
    Vec3f sa(0.0f);
    Vec3f ss(0.0f);
    int32_t mfpTex = -1;
    if (c.p.First({"sigma_a", "sigma_s"}) || pr) {
        sa = Max(c.p.Spec("sigma_a", pr ? pr->sigmaA : Vec3f(0.01f)), Vec3f(0.0f));
        ss = Max(c.p.Spec("sigma_s", pr ? pr->sigmaS : Vec3f(1.0f)), Vec3f(0.0f));
        const Vec3f sp = ss * fmaxf(0.01f, 1.0f - g);
        const Vec3f st = Max(sa + sp, Vec3f(1e-5f));
        alb = {InvertSingleScatterToSurfaceAlbedo(Clamp(sp.x / st.x, 0.0f, 1.0f)),
               InvertSingleScatterToSurfaceAlbedo(Clamp(sp.y / st.y, 0.0f, 1.0f)),
               InvertSingleScatterToSurfaceAlbedo(Clamp(sp.z / st.z, 0.0f, 1.0f))};
        mfp = {1.0f / st.x, 1.0f / st.y, 1.0f / st.z};
    }
    if (const char* rk = c.p.FirstKey({"reflectance", "kd"})) {
        alb = c.Color(rk, alb, &c.albTex);
        if (c.albTex < 0 && c.Proc(ProceduralChannel::kAlbedo) < 0)
            c.spec.albedoSpdId = c.p.Spd(rk, c.out);
    }
    if (c.p.Has("mfp"))
        mfp = Max(c.ColorSlot("mfp", mfp, &mfpTex, &c.Proc(ProceduralChannel::kSss), false, true),
                  Vec3f(1e-5f));
    float rU = 0.0f;
    float rV = 0.0f;
    c.Rough(0.0f, 0.0f, true, &rU, &rV);
    c.gm = MakeSubsurfaceMaterial(alb, mfp, fmaxf(1.001f, c.p.Flt("eta", 1.4f)), g);
    c.gm.roughness = rU;
    c.gm.roughnessV = rV;
    c.ext.sssScale = fmaxf(1e-4f, c.p.Flt("scale", 1.0f));
    c.ext.sssMfpTexId = mfpTex;
    c.ext.sssMode = ParseSssModeString(c.p.Str({"mode", "method"}, "randomwalk"));
    c.hasMatExt = true;
}

void BuildUberPbrtMaterial(PbrtMatCtx& c) {
    int32_t opProc = -1;
    bool hasOpTex = false;
    float opSc = 1.0f;
    Vec3f opVec(1.0f);
    if (const std::string ref = c.p.Tex("opacity"); !ref.empty() && c.texMap.count(ref)) {
        PbrtTexture& ot = c.texMap.at(ref);
        if (ot.IsProceduralGraph() || ot.HasImage()) {
            opProc = EnsurePbrtProcNode(ot, c.p.dir, c.texCache, c.out,
                                        ot.isFloat ? TextureMipMode::kStandard
                                                   : TextureMipMode::kPremultipliedAlpha);
            hasOpTex = (opProc >= 0);
        } else {
            opSc = Clamp(ot.constFloat, 0.0f, 1.0f);
            opVec = ClampVec(ot.constColor, 0.0f, 1.0f);
        }
    } else if (c.p.Has("opacity")) {
        opVec = ClampVec(c.p.Spec("opacity", Vec3f(1.0f)), 0.0f, 1.0f);
        opSc = Clamp(Luminance(opVec), 0.0f, 1.0f);
    }

    int32_t kdT = -1;
    int32_t ksT = -1;
    int32_t krT = -1;
    int32_t ktT = -1;
    int32_t pKd = -1;
    int32_t pKr = -1;
    int32_t pKt = -1;
    const Vec3f kd = c.ColorSlot("kd", Vec3f(0.25f), &kdT, &pKd, true);
    const Vec3f ks = c.ColorSlot("ks", Vec3f(0.25f), &ksT, nullptr, false);
    const Vec3f kr = c.ColorSlot("kr", Vec3f(0.0f), &krT, &pKr, false);
    const Vec3f kt = c.ColorSlot("kt", Vec3f(0.0f), &ktT, &pKt, false);
    const float eta = c.p.Flt({"eta", "index"}, 1.5f);
    float rU = 0.1f;
    float rV = 0.1f;
    c.Rough(0.1f, 0.1f, false, &rU, &rV);

    if (!hasOpTex && MaxComponent(opVec) < 0.5f && MaxComponent(kd) < 0.05f &&
        MaxComponent(ks) < 0.05f && MaxComponent(kt) < 0.05f && kdT < 0 && ksT < 0) {
        c.gm = MakeGlassMaterial(Vec3f(0.0f), Vec3f(1.0f) - opVec, 1.0f, 0.0f);
    } else if (MaxComponent(kt) > 1e-4f || ktT >= 0 || pKt >= 0) {
        c.gm = MakeGlassMaterial(kr + ks * 0.5f, kt, eta, rU, rV);
        c.specTex = (krT >= 0) ? krT : ksT;
        if (ktT >= 0) {
            c.ext.transmissionTexId = ktT;
            c.hasMatExt = true;
        }
        if (pKt >= 0) c.Proc(ProceduralChannel::kAlbedo) = pKt;
    } else if ((MaxComponent(kr) > 0.05f || krT >= 0 || pKr >= 0) && MaxComponent(kd) < 0.05f &&
               MaxComponent(ks) < 0.05f && kdT < 0 && pKd < 0) {
        c.gm = MakeMirrorMaterial(kr);
        c.albTex = c.specTex = (krT >= 0) ? krT : ksT;
        c.Proc(ProceduralChannel::kAlbedo) = pKr;
    } else if (MaxComponent(ks) > 1e-4f || MaxComponent(kr) > 1e-4f || ksT >= 0 || krT >= 0) {
        c.gm = MakePlasticMaterial(kd, ks + kr, rU, eta, rV);
        c.albTex = kdT;
        c.specTex = (ksT >= 0) ? ksT : krT;
        c.Proc(ProceduralChannel::kAlbedo) = pKd;
    } else {
        c.gm = MakeMatteMaterial(kd);
        c.albTex = kdT;
        c.Proc(ProceduralChannel::kAlbedo) = pKd;
    }

    if (hasOpTex) {
        c.Proc(ProceduralChannel::kOpacity) = opProc;
        c.gm.flags |=
            c.p.Has("alphacutoff") ? kMatFlagAlphaMask : (kMatFlagAlphaMask | kMatFlagAlphaBlend);
    } else if (c.p.Has("opacity") && opSc < 0.999f &&
               static_cast<MaterialType>(c.gm.type) != MaterialType::kGlass) {
        c.gm.opacity = opSc;
        c.gm.flags |= kMatFlagAlphaBlend;
    }
}

void BuildDisneyPbrtMaterial(PbrtMatCtx& c) {
    const Vec3f color = c.FirstColor({"basecolor", "color", "reflectance", "kd"}, Vec3f(0.5f),
                                     &c.albTex, &c.Proc(ProceduralChannel::kAlbedo), true);
    const float met = Clamp(
        c.Scalar("metallic", 0.0f, &c.Proc(ProceduralChannel::kMetallic), nullptr), 0.0f, 1.0f);
    const float rough = Clamp(c.p.Flt("roughness", 0.5f), 0.005f, 1.0f);
    const float aniso = Clamp(c.p.Flt("anisotropic"), 0.0f, 0.99f);
    float rU = rough;
    float rV = rough;
    if (c.p.First({"uroughness", "vroughness"})) {
        c.Rough(rough, rough, false, &rU, &rV);
    } else {
        const float aspect = std::sqrt(fmaxf(0.05f, 1.0f - 0.9f * aniso));
        const float sU = 1.0f / std::sqrt(aspect);
        const float sV = std::sqrt(aspect);
        float baseR = rough;
        if (const std::string ref = c.p.Tex("roughness"); !ref.empty() && c.texMap.count(ref)) {
            PbrtTexture& rt = c.texMap.at(ref);
            if (rt.NeedsProcOrUdim()) {
                c.Proc(ProceduralChannel::kRoughness) =
                    EnsurePbrtProcNode(rt, c.p.dir, c.texCache, c.out);
                baseR = 0.5f;
            } else if (rt.HasImage()) {
                c.roughTex = BakeRoughnessTexture(rt, rt, false, c.p.dir, c.texCache, c.out);
                rU = 1.0f;
                rV = Clamp(aspect, 0.05f, 1.0f);
                baseR = -1.0f;
            } else {
                baseR = Clamp(rt.constFloat, 0.005f, 1.0f);
            }
        }
        if (baseR >= 0.0f) {
            rU = Clamp(baseR * sU, 0.005f, 1.0f);
            rV = Clamp(baseR * sV, 0.005f, 1.0f);
        }
    }

    c.gm = MakePrincipledMaterial(color, met, rU, fmaxf(1.01f, c.p.Flt({"eta", "ior"}, 1.5f)), rV);
    int32_t stTex = -1;
    const float stW = Clamp(c.Scalar("spectrans", 0.0f, nullptr, &stTex), 0.0f, 1.0f);
    if (stW > 0.0f || c.p.Has("spectrans") || stTex >= 0) {
        c.ext.transmissionWeight = (stTex >= 0) ? 1.0f : stW;
        if (stTex >= 0) {
            c.ext.transmissionTexId = stTex;
        }
        c.hasMatExt = true;
    }
    if (c.p.Has("speculartint")) {
        c.ext.specularTintFactor = Clamp(c.p.Flt("speculartint"), 0.0f, 1.0f);
        c.hasMatExt = true;
    }
    if (c.p.Bool("thin")) c.gm.flags |= kMatFlagThinWalled;
    if (const float dt = Clamp(c.p.Flt("difftrans"), 0.0f, 1.0f);
        dt > 0.0f || c.p.Has("difftrans")) {
        c.ext.diffuseTransmissionWeight = dt;
        c.ext.diffuseTransmissionColor = color;
        c.hasMatExt = true;
    }
    if (c.p.First({"subsurface", "scatterdistance"})) {
        c.ext.subsurfaceWeight =
            Clamp(c.p.Flt("subsurface", c.p.Has("scatterdistance") ? 1.0f : 0.0f), 0.0f, 1.0f);
        if (c.p.Has("scatterdistance"))
            c.gm.sssMeanFreePath = Max(c.p.Spec("scatterdistance", Vec3f(1.0f)), Vec3f(1e-4f));
        c.hasMatExt = true;
    }
    if (c.p.First({"sheen", "sheencolor", "sheentint"})) {
        if (c.p.Has("sheencolor"))
            c.BindColorExt("sheencolor", &c.gm.sheenColor, ProceduralChannel::kSheen,
                           &c.ext.sheenColorTexId);
        else
            c.gm.sheenColor =
                Lerp(Clamp(c.p.Flt("sheentint", 0.5f), 0.0f, 1.0f), Vec3f(1.0f),
                     ClampVec(color / std::max(1e-4f, Luminance(color)), 0.0f, 1.0f)) *
                Clamp(c.p.Flt("sheen"), 0.0f, 1.0f);
        c.skipGenSheenCoat = true;
    }
    if (const char* ck = c.p.FirstKey({"clearcoat", "coat"})) {
        c.BindScalarExt(ck, &c.gm.clearcoat, 0.0f, 1.0f, ProceduralChannel::kClearcoat,
                        &c.ext.coatTexId);
        if (c.p.Has("clearcoatgloss")) {
            const float g = Clamp(c.p.Flt("clearcoatgloss", 1.0f), 0.0f, 1.0f);
            c.gm.clearcoatRoughness = Clamp(std::sqrt(Lerp(g, 0.1f, 0.001f)), 0.01f, 1.0f);
        } else if (const char* crk = c.p.FirstKey({"clearcoatroughness", "coatroughness"})) {
            c.gm.clearcoatRoughness = 0.1f;
            c.BindScalarExt(crk, &c.gm.clearcoatRoughness, 0.01f, 1.0f,
                            ProceduralChannel::kClearcoatRough, &c.ext.coatRoughTexId);
        }
        c.skipGenSheenCoat = true;
    }
}

void BuildMixPbrtMaterial(PbrtMatCtx& c) {
    std::string n1 = c.p.Str("namedmaterial1");
    std::string n2 = c.p.Str("namedmaterial2");
    if (n1.empty() && n2.empty()) {
        if (const ParamValue* ml = c.p.Find("materials"); ml && ml->strings.size() >= 2u) {
            n1 = ml->strings[0];
            n2 = ml->strings[1];
        }
    }
    auto i1 = c.namedMaterials.find(n1);
    auto i2 = c.namedMaterials.find(n2);
    if (i1 == c.namedMaterials.end() || i2 == c.namedMaterials.end()) {
        c.gm = (i1 != c.namedMaterials.end())   ? c.out->materials[i1->second]
               : (i2 != c.namedMaterials.end()) ? c.out->materials[i2->second]
                                                : MakeMatteMaterial(Vec3f(0.5f));
        return;
    }
    float amt = Clamp(c.p.Flt("amount", 0.5f), 0.0f, 1.0f);
    int32_t amtTex = -1;
    if (const std::string ref = c.p.Tex("amount"); !ref.empty() && c.texMap.count(ref)) {
        PbrtTexture& at = c.texMap.at(ref);
        if (at.NeedsProcNode() || at.HasImage()) {
            amtTex = at.NeedsProcNode() ? BakeProcScalarTexture(at, c.p.dir, c.texCache, c.out)
                                        : EnsurePbrtImageUploaded(at, c.p.dir, c.texCache, c.out);
            amt = 1.0f;
        } else {
            amt = Clamp(at.constFloat, 0.0f, 1.0f);
        }
    }
    c.gm = MakeMixMaterial(Lerp(amtTex >= 0 ? 0.5f : amt, c.out->materials[i1->second].albedo,
                                c.out->materials[i2->second].albedo));
    c.ext.mixMatId0 = i1->second;
    c.ext.mixMatId1 = i2->second;
    c.ext.mixAmount = amt;
    c.ext.mixAmountTexId = amtTex;
    c.hasMatExt = true;
}

void BuildHairPbrtMaterial(PbrtMatCtx& c) {
    const float bm = c.p.Flt("beta_m", 0.3f);
    const float bn = c.p.Flt("beta_n", 0.3f);
    const float eta = c.p.Flt("eta", 1.55f);
    c.ext.hairCuticleAngle = c.p.Flt("alpha", 2.0f);
    c.ext.hairMedullaWeight = Clamp(c.p.Flt("medulla"), 0.0f, 1.0f);
    c.ext.hairMedullaRadius = Clamp(c.p.Flt("medulla_radius", 0.5f), 0.05f, 0.95f);
    c.ext.hairDualScatter = Clamp(c.p.Flt("dual_scatter"), 0.0f, 1.0f);
    if (c.p.Has("sigma_a")) {
        const Vec3f s = Max(c.p.Spec("sigma_a"), Vec3f(0.0f));
        c.gm = MakeHairMaterial(0.0f, 0.0f, bm, bn, eta);
        c.ext.hairSigmaA = s;
        c.ext.hairColorMode = 1u;
        c.gm.albedo = {expf(-s.x * 2.0f), expf(-s.y * 2.0f), expf(-s.z * 2.0f)};
    } else if (c.p.Has("color")) {
        c.gm = MakeHairMaterial(0.0f, 0.0f, bm, bn, eta);
        c.ext.hairSigmaA = c.gm.albedo = ClampVec(c.p.Spec("color", Vec3f(0.3f)), 1e-4f, 0.9999f);
        c.ext.hairColorMode = 2u;
    } else {
        const bool hm = c.p.First({"eumelanin", "pheomelanin"}) != nullptr;
        const float eu = hm ? fmaxf(0.0f, c.p.Flt("eumelanin")) : 1.3f;
        const float ph = hm ? fmaxf(0.0f, c.p.Flt("pheomelanin")) : 0.0f;
        c.gm = MakeHairMaterial(eu, ph, bm, bn, eta);
        c.ext.hairColorMode = 3u;
        const Vec3f s = eu * Vec3f(0.419f, 0.697f, 1.37f) + ph * Vec3f(0.187f, 0.400f, 1.05f);
        c.gm.albedo = {expf(-s.x), expf(-s.y), expf(-s.z)};
    }
    c.hasMatExt = true;
}

void BuildPbrtMaterialCore(const std::string& lower, PbrtMatCtx& c) {
    const PbrtParams& p = c.p;
    SceneData* out = c.out;
    if (lower == "none" || lower == "interface" || lower.empty()) {
        c.gm = MakeInterfaceMaterial(static_cast<uint32_t>(std::max(0, p.Int("priority", 10))));
    } else if (lower == "mirror") {
        c.gm = MakeMirrorMaterial(c.Color("kr", Vec3f(0.9f), &c.specTex));
        c.albTex = c.specTex;
        if (c.specTex < 0) c.spec.albedoSpdId = p.Spd("kr", out);
    } else if (lower == "glass" || lower == "dielectric" || lower == "thindielectric") {
        BuildGlassPbrtMaterial(c);
        if (lower == "thindielectric") c.gm.flags |= kMatFlagThinWalled;
    } else if (lower == "metal" || lower == "conductor") {
        const Vec3f refl = c.Color("reflectance", Vec3f(-1.0f), &c.albTex);
        float rU = 0.01f;
        float rV = 0.01f;
        c.Rough(0.01f, 0.01f, false, &rU, &rV);
        if (refl.x >= 0.0f) {
            c.gm = MakePrincipledMaterial(refl, 1.0f, rU, 1.5f, rV);
            if (c.albTex < 0) c.spec.albedoSpdId = p.Spd("reflectance", out);
        } else {
            c.gm = MakeMetalMaterial(p.Spec("eta", {0.27f, 0.68f, 1.22f}),
                                     p.Spec("k", {3.60f, 2.63f, 2.29f}), rU, rV);
            c.spec.etaSpdId = p.Spd("eta", out);
            c.spec.kSpdId = p.Spd("k", out);
        }
    } else if (lower == "coateddiffuse" || lower == "coatedconductor") {
        BuildCoatedPbrtMaterial(c, lower == "coateddiffuse");
    } else if (lower == "hair") {
        BuildHairPbrtMaterial(c);
    } else if (lower == "subsurface") {
        BuildSubsurfacePbrtMaterial(c);
    } else if (lower == "plastic" || lower == "substrate") {
        const float dk = (lower == "plastic") ? 0.25f : 0.5f;
        const Vec3f kd = c.Color("kd", Vec3f(dk), &c.albTex);
        const Vec3f ks = c.Color("ks", Vec3f(dk), &c.specTex, false);
        float rU = 0.1f;
        float rV = 0.1f;
        c.Rough(0.1f, 0.1f, false, &rU, &rV);
        c.gm = (lower == "plastic") ? MakePlasticMaterial(kd, ks, rU, 1.5f, rV)
                                    : MakeSubstrateMaterial(kd, ks, rU, rV);
    } else if (lower == "translucent") {
        const Vec3f kd = c.Color("kd", Vec3f(0.25f), &c.albTex);
        c.gm = MakeTranslucentMaterial(kd * p.Spec("reflect", Vec3f(0.5f)),
                                       kd * p.Spec("transmit", Vec3f(0.5f)));
    } else if (lower == "diffusetransmission") {
        int32_t transTex = -1;
        const Vec3f refl = c.Color("reflectance", Vec3f(0.25f), &c.albTex);
        const Vec3f trans = c.Color("transmittance", Vec3f(0.25f), &transTex);
        if (c.albTex < 0 && transTex >= 0) c.albTex = transTex;
        const float sc = fmaxf(0.0f, p.Flt("scale", 1.0f));
        c.gm = MakeTranslucentMaterial(refl * sc, trans * sc);
    } else if (lower == "uber") {
        BuildUberPbrtMaterial(c);
    } else if (lower == "disney" || lower == "principled") {
        BuildDisneyPbrtMaterial(c);
    } else if (lower == "mix") {
        BuildMixPbrtMaterial(c);
    } else {
        const Vec3f kd = c.FirstColor({"reflectance", "basecolor", "color", "kd"}, Vec3f(0.5f),
                                      &c.albTex, &c.Proc(ProceduralChannel::kAlbedo), true);
        if (c.albTex < 0 && c.Proc(ProceduralChannel::kAlbedo) < 0) {
            c.spec.albedoSpdId = p.Spd("reflectance", out);
            if (c.spec.albedoSpdId < 0) c.spec.albedoSpdId = p.Spd("kd", out);
        }
        c.gm = MakeMatteMaterial(kd, Clamp(p.Flt("sigma") / 90.0f, 0.0f, 1.0f));
    }
}

void ApplyPbrtMaterialCommonOverrides(const std::string& lower, PbrtMatCtx& c, int32_t bumpTex,
                                      int32_t normTex) {
    const PbrtParams& p = c.p;
    if (c.Proc(ProceduralChannel::kMetallic) < 0 && p.Has("metallic") && lower != "disney" &&
        lower != "principled" && lower != "mix")
        c.gm.metallic = Clamp(
            c.Scalar("metallic", c.gm.metallic, &c.Proc(ProceduralChannel::kMetallic), nullptr),
            0.0f, 1.0f);
    if (!c.skipGenSheenCoat && lower != "mix") {
        if (const char* k = p.FirstKey({"clearcoat", "coat"}))
            c.BindScalarExt(k, &c.gm.clearcoat, 0.0f, 1.0f, ProceduralChannel::kClearcoat,
                            &c.ext.coatTexId);
        if (const char* k = p.FirstKey({"clearcoatroughness", "coatroughness"}))
            c.BindScalarExt(k, &c.gm.clearcoatRoughness, 0.01f, 1.0f,
                            ProceduralChannel::kClearcoatRough, &c.ext.coatRoughTexId);
        if (const char* k = p.FirstKey({"sheencolor", "sheen"}))
            c.BindColorExt(k, &c.gm.sheenColor, ProceduralChannel::kSheen, &c.ext.sheenColorTexId);
        if (p.Has("sheenroughness"))
            c.BindScalarExt("sheenroughness", &c.gm.sheenRoughness, 0.02f, 1.0f,
                            ProceduralChannel::kSheenRough, &c.ext.sheenRoughTexId);
    }
    if (const char* ek = p.FirstKey({"emission", "emit"})) {
        int32_t emTex = -1;
        const Vec3f em = c.ColorSlot(ek, Vec3f(0.0f), &emTex, &c.Proc(ProceduralChannel::kEmission),
                                     false, true);
        if (emTex >= 0 || c.Proc(ProceduralChannel::kEmission) >= 0 || Luminance(em) > 0.0f) {
            ApplyMaterialEmissionExt(
                &c.gm, &c.ext,
                (emTex >= 0 || c.Proc(ProceduralChannel::kEmission) >= 0) ? Vec3f(1.0f) : em,
                p.Flt("emissionscale", 1.0f), emTex);
            c.hasMatExt = true;
        }
    }
    if (lower != "hair" && p.Has("alpha")) {
        ApplyPbrtAlphaParam(p, c.texMap, c.texCache, c.out, &c.gm,
                            &c.Proc(ProceduralChannel::kOpacity), c.albMip, c.albTexName, c.albTex);
        if (p.Has("alphacutoff")) c.gm.alphaCutoff = Clamp(p.Flt("alphacutoff", 0.5f), 0.0f, 1.0f);
    }
    if (const float tfT = p.Flt({"thinfilm_thickness", "iridescence_thickness"}),
        tfI = p.Flt("iridescence", tfT > 1.0f ? 1.0f : 0.0f);
        tfI > 1e-4f && tfT > 1e-3f) {
        c.gm.iridescence = Clamp(tfI, 0.0f, 1.0f);
        c.gm.iridescenceIor = fmaxf(1.01f, p.Flt({"thinfilm_ior", "iridescence_ior"}, 1.38f));
        c.gm.iridescenceThicknessNm = tfT;
    }

    if (lower != "mix") {
        if (c.albTex >= 0) c.gm.albedoTexId = c.albTex;
        if (c.specTex >= 0) c.gm.specularTexId = c.specTex;
        if (c.roughTex >= 0) {
            c.gm.roughMetalTexId = c.roughTex;
            c.gm.flags |= kMatFlagAnisoRoughTex;
        }
    }
    if (bumpTex >= 0) c.gm.bumpTexId = bumpTex;
    if (normTex >= 0) BindNormalTextureWithFlags(&c.gm, c.out->textures, normTex);
    if (p.First({"normalscale", "bumpscale"}))
        c.gm.normalScale = p.Flt({"normalscale", "bumpscale"}, 1.0f);
}

} // namespace

void ResolveNormalOrBumpSlot(const PbrtParams& p, const std::string& key, PbrtTexMap& texMap,
                             SceneTextureCache& texCache, SceneData* out, bool isNormal,
                             int32_t* ioTex, int32_t* ioProc) {
    const TextureMipMode mm = isNormal ? TextureMipMode::kNormalToksvig : TextureMipMode::kStandard;
    if (const std::string ref = p.Tex(key); !ref.empty() && texMap.count(ref)) {
        PbrtTexture& t = texMap.at(ref);
        if (ioProc && t.NeedsProcNode()) {
            *ioProc = EnsurePbrtProcNode(t, p.dir, texCache, out, mm);
        } else if (t.HasImage()) {
            if (isNormal) t.imageGamma = false;
            *ioTex = EnsurePbrtImageUploaded(t, p.dir, texCache, out, mm);
        }
    } else if (const std::string file = p.Str(key); !file.empty()) {
        *ioTex = LoadSceneTextureRelativeOrRaw(texCache, file, p.dir, false, &out->textures,
                                               TextureWrap::kRepeat, TextureWrap::kSameAsU,
                                               TextureFilter::kLinear, mm);
    }
}

void ApplyPbrtNormalAndBump(const PbrtParams& p, PbrtTexMap& texMap, SceneTextureCache& texCache,
                            SceneData* out, int32_t* bumpTex, int32_t* normTex, int32_t* procBump,
                            int32_t* procNorm) {
    ResolveNormalOrBumpSlot(p, "bumpmap", texMap, texCache, out, false, bumpTex, procBump);
    if ((!bumpTex || *bumpTex < 0) && (!procBump || *procBump < 0) && !p.Has("displacementscale") &&
        !p.Has("displacementmidlevel")) {
        ResolveNormalOrBumpSlot(p, "displacement", texMap, texCache, out, false, bumpTex, procBump);
    }
    ResolveNormalOrBumpSlot(p, "normalmap", texMap, texCache, out, true, normTex, procNorm);
}

void ApplyPbrtAlphaParam(const PbrtParams& p, PbrtTexMap& texMap, SceneTextureCache& texCache,
                         SceneData* out, GpuMaterial* gm, int32_t* outProcOp, TextureMipMode albMip,
                         const std::string& albName, int32_t albTex) {
    float op = p.Flt("alpha", 1.0f);
    if (const std::string ref = p.Tex("alpha"); !ref.empty() && texMap.count(ref)) {
        PbrtTexture& at = texMap.at(ref);
        if (at.NeedsProcNode() || at.HasImage()) {
            const bool reuseAlb = !at.NeedsProcNode() &&
                                  albMip == TextureMipMode::kPremultipliedAlpha && ref == albName &&
                                  albTex >= 0;
            if (!reuseAlb) {
                const TextureMipMode mm = (at.NeedsProcNode() || at.isFloat)
                                              ? TextureMipMode::kStandard
                                              : TextureMipMode::kPremultipliedAlpha;
                *outProcOp = EnsurePbrtProcNode(at, p.dir, texCache, out, mm);
            }
            gm->flags |= kMatFlagAlphaMask;
            return;
        }
        op = at.constFloat;
    }
    gm->opacity = Clamp(op, 0.0f, 1.0f);
    if (gm->opacity < 0.999f) gm->flags |= kMatFlagAlphaMask;
}

uint32_t BuildPbrtMaterial(const std::string& matType, const PbrtParams& p, PbrtTexMap& texMap,
                           SceneTextureCache& texCache,
                           const std::unordered_map<std::string, uint32_t>& namedMaterials,
                           SceneData* out) {
    const std::string lower = ToLower(matType);
    PbrtMatCtx c{p, texMap, texCache, namedMaterials, out};
    InitDefaultMaterialExt(&c.ext);
    c.remapRough = p.Bool("remaproughness", true);
    c.procBind.albedoReplace = true;

    if (lower != "hair") {
        if (const std::string aRef = p.Tex("alpha"); !aRef.empty() && texMap.count(aRef)) {
            const PbrtTexture& at = texMap.at(aRef);
            for (const char* k : {"reflectance", "kd", "color", "basecolor", "diffuse"}) {
                if (const std::string kRef = p.Tex(k); !kRef.empty()) {
                    if (kRef == aRef && !at.isFloat && !at.NeedsProcNode() && at.HasImage())
                        c.albMip = TextureMipMode::kPremultipliedAlpha;
                    break;
                }
            }
        }
    }

    int32_t bumpTex = -1;
    int32_t normTex = -1;
    ApplyPbrtNormalAndBump(p, texMap, texCache, out, &bumpTex, &normTex,
                           &c.Proc(ProceduralChannel::kBump), &c.Proc(ProceduralChannel::kNormal));

    BuildPbrtMaterialCore(lower, c);
    ApplyPbrtMaterialCommonOverrides(lower, c, bumpTex, normTex);

    c.procBind.bumpStrength = p.Flt("bumpscale", 1.0f);
    return FinalizeSceneMaterial(out, c.gm, &c.ext, &c.procBind, &c.spec, c.hasMatExt);
}

} // namespace pbrt_detail
} // namespace pbrt
