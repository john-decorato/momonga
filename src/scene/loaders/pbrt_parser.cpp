#include "scene/loaders/pbrt_loader_internal.hpp"

namespace pbrt {
namespace pbrt_detail {

namespace {

constexpr size_t kCieSamples = 41u;
constexpr float kCieLambdaMin = 380.0f;
constexpr float kCieLambdaStep = 10.0f;

constexpr std::array<float, kCieSamples> kCieX = {
    0.001368f, 0.004243f, 0.014310f, 0.043510f, 0.134380f, 0.283900f, 0.348280f,
    0.336200f, 0.290800f, 0.195360f, 0.095640f, 0.032010f, 0.004900f, 0.009300f,
    0.063270f, 0.165500f, 0.290400f, 0.433450f, 0.594500f, 0.762100f, 0.916300f,
    1.026300f, 1.062200f, 1.002600f, 0.854450f, 0.642400f, 0.447900f, 0.283500f,
    0.164900f, 0.087400f, 0.046770f, 0.022700f, 0.011359f, 0.005790f, 0.002899f,
    0.001440f, 0.000690f, 0.000332f, 0.000166f, 0.000083f, 0.000042f,
};
constexpr std::array<float, kCieSamples> kCieY = {
    0.000039f, 0.000120f, 0.000396f, 0.001210f, 0.004000f, 0.011600f, 0.023000f,
    0.038000f, 0.060000f, 0.090980f, 0.139020f, 0.208020f, 0.323000f, 0.503000f,
    0.710000f, 0.862000f, 0.954000f, 0.994950f, 0.995000f, 0.952000f, 0.870000f,
    0.757000f, 0.631000f, 0.503000f, 0.381000f, 0.265000f, 0.175000f, 0.107000f,
    0.061000f, 0.032000f, 0.017000f, 0.008210f, 0.004102f, 0.002091f, 0.001047f,
    0.000520f, 0.000249f, 0.000120f, 0.000060f, 0.000030f, 0.000015f,
};
constexpr std::array<float, kCieSamples> kCieZ = {
    0.006450f, 0.020050f, 0.067850f, 0.207400f, 0.645600f, 1.385600f, 1.747060f,
    1.772110f, 1.669200f, 1.287640f, 0.812950f, 0.465180f, 0.272000f, 0.158200f,
    0.078250f, 0.042160f, 0.020300f, 0.008750f, 0.003900f, 0.002100f, 0.001650f,
    0.001100f, 0.000800f, 0.000340f, 0.000190f, 0.000050f, 0.000020f, 0.000000f,
    0.000000f, 0.000000f, 0.000000f, 0.000000f, 0.000000f, 0.000000f, 0.000000f,
    0.000000f, 0.000000f, 0.000000f, 0.000000f, 0.000000f, 0.000000f,
};
constexpr std::array<float, kCieSamples> kD65 = {
    49.9755f,  54.6482f,  82.7549f,  91.4860f,  93.4318f,  86.6823f,  104.8650f,
    117.0080f, 117.8120f, 114.8610f, 115.9230f, 108.8110f, 109.3540f, 107.8020f,
    104.7900f, 107.6890f, 104.4050f, 104.0460f, 100.0000f, 96.3342f,  95.7880f,
    88.6856f,  90.0062f,  89.5991f,  87.6987f,  83.2886f,  83.6992f,  80.0268f,
    80.2146f,  82.2778f,  78.2842f,  69.7213f,  71.6091f,  74.3490f,  61.6040f,
    69.8856f,  75.0870f,  63.5927f,  46.4182f,  66.8054f,  63.3828f,
};

constexpr PbrtMeasuredMediumPreset kPbrtMediumPresets[] = {
    {"apple", {0.0030f, 0.0034f, 0.0460f}, {2.290f, 2.390f, 1.970f}, 0.0f},
    {"chicken1", {0.0150f, 0.0770f, 0.1900f}, {0.150f, 0.210f, 0.380f}, 0.0f},
    {"chicken2", {0.0180f, 0.0880f, 0.2000f}, {0.190f, 0.250f, 0.320f}, 0.0f},
    {"cream", {0.0002f, 0.0028f, 0.0163f}, {7.380f, 5.470f, 3.150f}, 0.0f},
    {"ketchup", {0.0610f, 0.9700f, 1.4500f}, {0.180f, 0.070f, 0.030f}, 0.0f},
    {"marble", {0.0021f, 0.0041f, 0.0071f}, {2.190f, 2.620f, 3.000f}, 0.0f},
    {"potato", {0.0024f, 0.0090f, 0.1200f}, {0.680f, 0.700f, 0.550f}, 0.0f},
    {"skimmilk", {0.0014f, 0.0025f, 0.0142f}, {0.700f, 1.220f, 1.900f}, 0.0f},
    {"skin1", {0.0320f, 0.1700f, 0.4800f}, {0.740f, 0.880f, 1.010f}, 0.0f},
    {"skin2", {0.0130f, 0.0700f, 0.1450f}, {1.090f, 1.590f, 1.790f}, 0.0f},
    {"skin", {0.0320f, 0.1700f, 0.4800f}, {0.740f, 0.880f, 1.010f}, 0.0f},
    {"wholemilk", {0.0011f, 0.0024f, 0.0140f}, {2.550f, 3.210f, 3.770f}, 0.0f},
    {"milk", {0.0011f, 0.0024f, 0.0140f}, {2.550f, 3.210f, 3.770f}, 0.0f},
    {"spectralon", {0.0001f, 0.0001f, 0.0001f}, {1.900f, 1.900f, 1.900f}, 0.0f},
    {"smoke", {0.1000f, 0.1000f, 0.1000f}, {0.900f, 0.900f, 0.900f}, 0.4f},
    {"fog", {0.0010f, 0.0010f, 0.0010f}, {0.050f, 0.050f, 0.050f}, 0.6f},
};

bool TokenizeFileTokens(const fs::path& filePath, uint32_t dirIdx, std::vector<Token>& out) {
    std::string src;
    if (!ReadTextFile(filePath.string(), &src)) {
        std::fprintf(stderr, "[PBRT] Failed to open %s\n", filePath.string().c_str());
        return false;
    }
    const size_t n = src.size();
    for (size_t i = 0u; i < n;) {
        const char c = src[i];
        if (std::isspace(static_cast<unsigned char>(c)) != 0) {
            ++i;
        } else if (c == '#') {
            while (i < n && src[i] != '\n')
                ++i;
        } else if (c == '[' || c == ']') {
            out.push_back({c == '[' ? Token::Kind::kLBracket : Token::Kind::kRBracket,
                           std::string(1u, c), dirIdx});
            ++i;
        } else if (c == '"') {
            std::string val;
            for (++i; i < n && src[i] != '"'; ++i) {
                if (src[i] == '\\' && i + 1u < n) ++i;
                val.push_back(src[i]);
            }
            if (i < n && src[i] == '"') ++i;
            out.push_back({Token::Kind::kString, std::move(val), dirIdx});
        } else {
            std::string word;
            while (i < n && std::isspace(static_cast<unsigned char>(src[i])) == 0 &&
                   src[i] != '[' && src[i] != ']' && src[i] != '"' && src[i] != '#')
                word.push_back(src[i++]);
            out.push_back({Token::Kind::kWord, std::move(word), dirIdx});
        }
    }
    return true;
}

Vec3f BlackbodyToLinearRGB(float tempK, float scale) {
    if (tempK <= 1.0f) return Vec3f(0.0f);
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double sumY = 0.0;
    for (size_t i = 0u; i < kCieSamples; ++i) {
        const double nr =
            EvalBlackbodyNormalized(tempK, kCieLambdaMin + static_cast<float>(i) * kCieLambdaStep);
        x += nr * kCieX[i];
        y += nr * kCieY[i];
        z += nr * kCieZ[i];
        sumY += kCieY[i];
    }
    return Max(Vec3f(0.0f),
               XYZToLinearRGB({static_cast<float>(x / sumY), static_cast<float>(y / sumY),
                               static_cast<float>(z / sumY)})) *
           scale;
}

std::vector<std::pair<float, float>> SortSpectrumPairs(const std::vector<float>& pairs, float sc,
                                                       bool clampZero) {
    std::vector<std::pair<float, float>> pts;
    pts.reserve(pairs.size() / 2u);
    for (size_t i = 0u; i + 1u < pairs.size(); i += 2u)
        pts.emplace_back(pairs[i], (clampZero ? fmaxf(0.0f, pairs[i + 1u]) : pairs[i + 1u]) * sc);
    std::sort(pts.begin(), pts.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    return pts;
}

Vec3f SampledSpectrumToLinearRGB(const std::vector<float>& pairs) {
    if (pairs.size() < 2u) return Vec3f(0.0f);
    const auto pts = SortSpectrumPairs(pairs, 1.0f, false);
    auto eval = [&](float lam) {
        if (lam <= pts.front().first) return pts.front().second;
        if (lam >= pts.back().first) return pts.back().second;
        auto it = std::upper_bound(pts.begin(), pts.end(), lam,
                                   [](float v, const auto& p) { return v < p.first; });
        const size_t hi = static_cast<size_t>(it - pts.begin());
        const size_t lo = hi - 1u;
        const float d = pts[hi].first - pts[lo].first;
        return Lerp(d > 1e-6f ? (lam - pts[lo].first) / d : 0.0f, pts[lo].second, pts[hi].second);
    };
    double sX = 0.0;
    double sY = 0.0;
    double sZ = 0.0;
    double rX = 0.0;
    double rY = 0.0;
    double rZ = 0.0;
    for (size_t i = 0u; i < kCieSamples; ++i) {
        const double v = eval(kCieLambdaMin + static_cast<float>(i) * kCieLambdaStep);
        const double wX = static_cast<double>(kCieX[i]) * kD65[i];
        const double wY = static_cast<double>(kCieY[i]) * kD65[i];
        const double wZ = static_cast<double>(kCieZ[i]) * kD65[i];
        sX += v * wX;
        sY += v * wY;
        sZ += v * wZ;
        rX += wX;
        rY += wY;
        rZ += wZ;
    }
    return Max(Vec3f(0.0f),
               XYZToLinearRGB({static_cast<float>((sX / rX) * 0.95047), static_cast<float>(sY / rY),
                               static_cast<float>((sZ / rZ) * 1.08883)}));
}

const HostTexture* GetPbrtTexImage(const PbrtTexture& t, const SceneData& sc) {
    if (t.uploadedId >= 0 && static_cast<size_t>(t.uploadedId) < sc.textures.size())
        return &sc.textures[static_cast<size_t>(t.uploadedId)];
    return (t.hasImage && t.image.Valid()) ? &t.image : nullptr;
}

float EvalPbrtTexFloat(const PbrtTexture& t, const SceneData& sc, float u, float v) {
    const HostTexture* img = GetPbrtTexImage(t, sc);
    if (!img) return t.constFloat;
    const Vec4f c = (t.uploadedId >= 0)
                        ? SampleSceneTextureBilinear(sc.textures, t.uploadedId, {u, v})
                        : img->SampleBilinear({u, v});
    return t.isFloat ? c.x : Luminance({c.x, c.y, c.z});
}

} // namespace

std::string ToLower(std::string s) {
    return ToLowerAscii(std::move(s));
}

std::string ResolveAssetOrRaw(const std::string& raw, const fs::path& dir) {
    const std::string resolved = ResolveRelativeAssetPath(raw, dir);
    std::error_code ec;
    return fs::exists(resolved, ec) ? resolved : raw;
}

bool ExpandPbrtIncludesRecursive(const fs::path& filePath, std::vector<fs::path>& dirTable,
                                 std::unordered_set<std::string>& activeIncludes,
                                 std::vector<Token>& outTokens, bool* outCycle) {
    const std::string key = CanonicalAssetKey(filePath);
    if (activeIncludes.count(key) > 0u) {
        std::fprintf(stderr, "[PBRT] Cyclic Include detected: %s\n", filePath.string().c_str());
        if (outCycle) *outCycle = true;
        return false;
    }
    const uint32_t myDirIdx = static_cast<uint32_t>(dirTable.size());
    const fs::path myDir = filePath.parent_path();
    dirTable.push_back(myDir);
    std::vector<Token> rawTokens;
    if (!TokenizeFileTokens(filePath, myDirIdx, rawTokens)) return false;

    activeIncludes.insert(key);
    for (size_t i = 0u; i < rawTokens.size(); ++i) {
        if (rawTokens[i].kind == Token::Kind::kWord && rawTokens[i].text == "Include" &&
            i + 1u < rawTokens.size() && rawTokens[i + 1u].kind == Token::Kind::kString) {
            bool subCycle = false;
            (void)ExpandPbrtIncludesRecursive(
                fs::path(ResolveRelativeAssetPath(rawTokens[++i].text, myDir)), dirTable,
                activeIncludes, outTokens, &subCycle);
            if (subCycle) {
                activeIncludes.erase(key);
                if (outCycle) *outCycle = true;
                return false;
            }
            continue;
        }
        outTokens.push_back(std::move(rawTokens[i]));
    }
    activeIncludes.erase(key);
    return true;
}

const PbrtMeasuredMediumPreset* LookupMediumPreset(const std::string& raw) {
    if (raw.empty()) return nullptr;
    const std::string key = ToLower(raw);
    for (const auto& e : kPbrtMediumPresets)
        if (key == e.name) return &e;
    return nullptr;
}

float InvertSingleScatterToSurfaceAlbedo(float alpha) {
    const float target = Clamp(alpha, 0.0f, 1.0f);
    if (target <= 0.0f) return 0.0f;
    if (target >= 0.9999f) return 1.0f;
    float lo = 0.0f;
    float hi = 1.0f;
    for (int iter = 0; iter < 20; ++iter) {
        const float mid = 0.5f * (lo + hi);
        (InvertSssAlbedoChiang(mid) < target ? lo : hi) = mid;
    }
    return Clamp(0.5f * (lo + hi), 0.0f, 1.0f);
}

int32_t PushSpectralCurve(SceneData* out, SpectralCurveType type, uint32_t off, uint32_t cnt,
                          float p0) {
    GpuSpectralCurve c{};
    c.type = static_cast<uint32_t>(type);
    c.offset = off;
    c.count = cnt;
    c.param0 = p0;
    out->spectralCurves.push_back(c);
    return static_cast<int32_t>(out->spectralCurves.size() - 1u);
}

int32_t RegisterSellmeierSpd(SceneData* out, const float* bc, size_t n) {
    if (!out || !bc || n < 6u) return -1;
    const uint32_t off = static_cast<uint32_t>(out->spdSamples.size());
    for (size_t i = 0u; i < 6u; i += 2u)
        out->spdSamples.push_back(make_float2(bc[i], bc[i + 1u]));
    return PushSpectralCurve(out, SpectralCurveType::kSellmeier, off, 3u);
}

bool PbrtParams::ExtractSpdPairs(const ParamValue& pv, std::vector<float>* out) const {
    out->clear();
    if (pv.type != "spectrum") return false;
    if (!pv.strings.empty()) {
        auto push = [&](const std::string& s) {
            std::istringstream iss(s);
            float v = 0.0f;
            while (iss >> v)
                out->push_back(v);
        };
        const std::string& raw = pv.strings[0];
        std::ifstream ifs(ResolveRelativeAssetPath(raw, dir));
        if (!ifs) ifs.open(raw);
        if (ifs) {
            std::string line;
            while (std::getline(ifs, line)) {
                if (const size_t hp = line.find('#'); hp != std::string::npos) line.resize(hp);
                push(line);
            }
        } else {
            push(raw);
        }
        return out->size() >= 2u && (out->size() % 2u == 0u);
    }
    if (pv.floats.size() >= 2u && (pv.floats.size() % 2u == 0u) && pv.floats.size() != 3u &&
        pv.floats[0] > 100.0f) {
        *out = pv.floats;
        return true;
    }
    return false;
}

Vec3f PbrtParams::Spec(const std::string& k, const Vec3f& def) const {
    const ParamValue* pv = Find(k);
    if (!pv) return def;
    if (pv->type == "xyz" && pv->floats.size() >= 3u)
        return Max(Vec3f(0.0f), XYZToLinearRGB({pv->floats[0], pv->floats[1], pv->floats[2]}));
    if (pv->type == "blackbody" && !pv->floats.empty())
        return BlackbodyToLinearRGB(pv->floats[0], pv->floats.size() >= 2u ? pv->floats[1] : 1.0f);
    std::vector<float> vals;
    if (ExtractSpdPairs(*pv, &vals)) return SampledSpectrumToLinearRGB(vals);
    if (pv->floats.size() >= 3u) return {pv->floats[0], pv->floats[1], pv->floats[2]};
    return (pv->floats.size() == 1u) ? Vec3f(pv->floats[0]) : def;
}

int32_t PbrtParams::Spd(const std::string& k, SceneData* out, float scale) const {
    const ParamValue* pv = out ? Find(k) : nullptr;
    if (!pv) return -1;
    if (pv->type == "blackbody" && !pv->floats.empty() && pv->floats[0] > 1.0f) {
        const uint32_t off = static_cast<uint32_t>(out->spdSamples.size());
        out->spdSamples.push_back(
            make_float2((pv->floats.size() >= 2u ? pv->floats[1] : 1.0f) * scale, 0.0f));
        return PushSpectralCurve(out, SpectralCurveType::kBlackbody, off, 1u, pv->floats[0]);
    }
    std::vector<float> pairs;
    if (!ExtractSpdPairs(*pv, &pairs)) return -1;
    const auto pts = SortSpectrumPairs(pairs, scale, true);
    const uint32_t off = static_cast<uint32_t>(out->spdSamples.size());
    for (const auto& pt : pts)
        out->spdSamples.push_back(make_float2(pt.first, pt.second));
    return PushSpectralCurve(out, SpectralCurveType::kTabulated, off,
                             static_cast<uint32_t>(pts.size()));
}

bool IsDirective(const Token& t) {
    return t.kind == Token::Kind::kWord && !t.text.empty() &&
           std::isalpha(static_cast<unsigned char>(t.text[0])) != 0;
}

PbrtParams ParseParams(const std::vector<Token>& tokens, size_t& pos, const fs::path& dir) {
    PbrtParams params;
    params.dir = dir;
    auto parseNum = [](const std::string& raw, auto fn, auto* outVal) {
        const std::string t = TrimAscii(raw);
        if (t.empty()) return false;
        try {
            size_t c = 0u;
            const auto val = fn(t, &c);
            if (c != t.size()) return false;
            *outVal = val;
            return true;
        } catch (...) {
            return false;
        }
    };
    while (pos < tokens.size() && tokens[pos].kind == Token::Kind::kString) {
        std::istringstream kss(tokens[pos++].text);
        std::string pType;
        std::string pName;
        kss >> pType >> pName;
        if (pName.empty()) {
            pName = pType;
            pType = "string";
        }
        pType = ToLower(std::move(pType));
        pName = ToLower(std::move(pName));
        ParamValue pv;
        pv.type = pType;
        std::vector<Token> rawVals;
        if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kLBracket) {
            for (++pos; pos < tokens.size() && tokens[pos].kind != Token::Kind::kRBracket;)
                rawVals.push_back(tokens[pos++]);
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kRBracket) ++pos;
        } else if (pos < tokens.size()) {
            rawVals.push_back(tokens[pos++]);
        }
        for (const Token& rv : rawVals) {
            if (pType == "string" || pType == "texture" || pType == "bool" ||
                (rv.kind == Token::Kind::kString && pType == "spectrum")) {
                pv.strings.push_back(rv.text);
            } else if (pType == "integer") {
                int iv = 0;
                (void)parseNum(
                    rv.text, [](const std::string& s, size_t* c) { return std::stoi(s, c); }, &iv);
                pv.ints.push_back(iv);
            } else {
                float fv = 0.0f;
                if (parseNum(
                        rv.text, [](const std::string& s, size_t* c) { return std::stof(s, c); },
                        &fv))
                    pv.floats.push_back(fv);
                else
                    pv.strings.push_back(rv.text);
            }
        }
        params.m[pName] = std::move(pv);
    }
    return params;
}

Mat4f MakeLookAtWorldToCam(const Point3f& eye, const Point3f& look, const Vec3f& upIn) {
    Vec3f fwd = SafeNormalize(look - eye, {0, 0, -1});
    const Vec3f upRef = SafeNormalize(upIn, {0, 1, 0});
    Vec3f r = Cross(fwd, upRef);
    if (LengthSquared(r) < 1e-8f)
        r = Cross(fwd, std::fabs(fwd.y) > 0.9f ? Vec3f(0, 0, -1) : Vec3f(0, 1, 0));
    const Vec3f right = Normalize(r);
    const Vec3f up = Normalize(Cross(right, fwd));
    Mat4f c2w;
    const Vec3f cols[4] = {right, up, fwd, Vec3f(eye.x, eye.y, eye.z)};
    for (int c = 0; c < 4; ++c) {
        c2w(0, c) = cols[c].x;
        c2w(1, c) = cols[c].y;
        c2w(2, c) = cols[c].z;
    }
    return c2w.Inverse();
}

void ExtractCameraFromWorldToCam(const Mat4f& worldToCam, CameraParams* cam) {
    const Mat4f c2w = worldToCam.Inverse();
    const Point3f pos = c2w.TransformPoint(Point3f(0.0f));
    const Vec3f right = Normalize(c2w.TransformVector({1, 0, 0}));
    const Vec3f up = Normalize(c2w.TransformVector({0, 1, 0}));
    const Vec3f fwd = Normalize(c2w.TransformVector({0, 0, 1}));
    cam->position = pos;
    cam->lookAt = pos + fwd;
    cam->up = up;
    cam->flipX = (Dot(Cross(fwd, up), right) < 0.0f);
}

bool HasSplitMotionDifference(const Mat4f& a, const Mat4f& b) {
    for (int i = 0; i < 16; ++i)
        if (std::fabs(a.m[i] - b.m[i]) > 1e-6f) return true;
    return false;
}

bool TryExtractUniformPositiveSphereScale(const Mat4f& m, float* outScale) {
    const Vec3f c0(m.m[0], m.m[4], m.m[8]);
    const Vec3f c1(m.m[1], m.m[5], m.m[9]);
    const Vec3f c2(m.m[2], m.m[6], m.m[10]);
    const float l0 = Length(c0);
    const float l1 = Length(c1);
    const float l2 = Length(c2);
    if (l0 < 1e-6f || l1 < 1e-6f || l2 < 1e-6f) return false;
    const float relTol = 1e-4f * std::max({l0, l1, l2, 1.0f});
    const float orthoTol = 1e-4f * l0 * l0;
    if (std::fabs(l0 - l1) > relTol || std::fabs(l1 - l2) > relTol ||
        std::fabs(Dot(c0, c1)) > orthoTol || std::fabs(Dot(c1, c2)) > orthoTol ||
        std::fabs(Dot(c2, c0)) > orthoTol || m.Determinant3x3() <= 0.0f)
        return false;
    if (outScale) *outScale = (l0 + l1 + l2) * (1.0f / 3.0f);
    return true;
}

float ReadTokenFloat(const std::vector<Token>& tokens, size_t& pos) {
    if (pos >= tokens.size()) return 0.0f;
    const std::string& raw = tokens[pos++].text;
    try {
        return std::stof(raw);
    } catch (...) {
        return 0.0f;
    }
}

std::string ReadOptStr(const std::vector<Token>& tokens, size_t& pos, const std::string& def) {
    return (pos < tokens.size() && tokens[pos].kind == Token::Kind::kString) ? tokens[pos++].text
                                                                             : def;
}

int32_t EnsurePbrtImageUploaded(PbrtTexture& t, const fs::path& fallbackDir,
                                SceneTextureCache& texCache, SceneData* out, TextureMipMode mm) {
    if (!out) return -1;
    if (t.hasImageSpec) {
        if (mm == TextureMipMode::kStandard && t.uploadedId >= 0) return t.uploadedId;
        const int32_t id = LoadSceneTextureRelativeOrRaw(
            texCache, t.imagePath, !t.sourceDir.empty() ? t.sourceDir : fallbackDir, t.imageGamma,
            &out->textures, t.wrap, TextureWrap::kSameAsU, t.filter, mm);
        if (mm == TextureMipMode::kStandard && id >= 0) t.uploadedId = id;
        return id;
    }
    if (!t.hasImage) return -1;
    if (t.uploadedId >= 0 && static_cast<size_t>(t.uploadedId) < out->textures.size()) {
        if (mm != TextureMipMode::kStandard)
            out->textures[static_cast<size_t>(t.uploadedId)].mipMode = mm;
        return t.uploadedId;
    }
    HostTexture copy = t.image;
    copy.mipMode = mm;
    t.uploadedId = static_cast<int32_t>(out->textures.size());
    out->textures.push_back(std::move(copy));
    return t.uploadedId;
}

int32_t EnsurePbrtProcNode(PbrtTexture& t, const fs::path& dir, SceneTextureCache& texCache,
                           SceneData* out, TextureMipMode mm) {
    if (!out) return -1;
    if (t.procNodeId >= 0 && mm == TextureMipMode::kStandard) return t.procNodeId;
    ProceduralGraphBuilder b(&out->proceduralNodes, &out->proceduralRampStops);
    if (t.HasImage()) {
        const int32_t texId = EnsurePbrtImageUploaded(t, dir, texCache, out, mm);
        if (texId < 0) return b.EmitConstant(t.constColor, t.constFloat);
        const int32_t uvNode = t.HasUvTransform() ? b.EmitUvTransform(-1, {t.uscale, t.vscale},
                                                                      0.0f, {t.udelta, t.vdelta})
                                                  : -1;
        int32_t nid = b.EmitImage(
            texId, uvNode, (mm == TextureMipMode::kNormalToksvig) ? 5u : (t.isFloat ? 1u : 0u),
            Vec3f(1.0f), 1.0f);
        if (std::fabs(t.scaleVal - 1.0f) > 1e-5f)
            nid = b.EmitMath(1u, nid, -1, -1, Vec3f(0.0f), Vec3f(t.scaleVal));
        if (mm == TextureMipMode::kStandard) {
            t.procNodeId = nid;
            t.isConstNode = false;
        }
        return nid;
    }
    if (t.procNodeId >= 0) return t.procNodeId;
    t.procNodeId = b.EmitConstant(t.constColor, t.constFloat);
    t.isConstNode = true;
    return t.procNodeId;
}

int32_t BakeRoughnessTexture(PbrtTexture& uTex, PbrtTexture& vTex, bool remap, const fs::path& dir,
                             SceneTextureCache& texCache, SceneData* out) {
    EnsurePbrtImageUploaded(uTex, dir, texCache, out);
    EnsurePbrtImageUploaded(vTex, dir, texCache, out);
    const HostTexture* uImg = GetPbrtTexImage(uTex, *out);
    const HostTexture* vImg = GetPbrtTexImage(vTex, *out);
    auto toLin = [&](float r) {
        return Clamp(sqrtf(fmaxf(remap ? PbrtRoughnessToAlpha(r) : fmaxf(r, 1e-6f), 1e-6f)), 0.02f,
                     1.0f);
    };
    const uint32_t w = std::max(uImg ? uImg->width : 1u, vImg ? vImg->width : 1u);
    const uint32_t h = std::max(uImg ? uImg->height : 1u, vImg ? vImg->height : 1u);
    const TextureWrap wrap = uImg ? uImg->wrap : (vImg ? vImg->wrap : TextureWrap::kRepeat);
    return AppendBakedLinearTexture(
        &out->textures, w, h, wrap, TextureWrap::kSameAsU, TextureFilter::kLinear,
        [&](uint32_t x, uint32_t y) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
            return Vec4f(toLin(EvalPbrtTexFloat(vTex, *out, u, v)),
                         toLin(EvalPbrtTexFloat(uTex, *out, u, v)), 1.0f, 1.0f);
        });
}

int32_t BakeProcScalarTexture(PbrtTexture& pt, const fs::path& dir, SceneTextureCache& texCache,
                              SceneData* out, uint32_t res) {
    const int32_t nodeId = out ? EnsurePbrtProcNode(pt, dir, texCache, out) : -1;
    if (nodeId < 0) return -1;
    SceneData tmp;
    tmp.materials.resize(1u);
    tmp.materials[0].flags |= kMatFlagProcedural;
    tmp.proceduralNodes = out->proceduralNodes;
    tmp.proceduralRampStops = out->proceduralRampStops;
    HostProceduralMaterialBinding pb;
    pb.matId = 0u;
    BindProceduralChannel(&pb, ProceduralChannel::kRoughness, nodeId);
    tmp.proceduralBindings.push_back(pb);
    CompiledProceduralGraphs compiled;
    if (!CompileProceduralSceneGraphs(tmp, &compiled)) return -1;
    return AppendBakedLinearTexture(
        &out->textures, res, res, pt.wrap, TextureWrap::kSameAsU, pt.filter,
        [&](uint32_t x, uint32_t y) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(res);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(res);
            ProceduralEvalHostContext ctx{};
            ctx.uv = {u, v};
            ctx.pref = ctx.worldPos = {u, v, 0.0f};
            Vec4f val(0.5f, 0.5f, 0.5f, 1.0f);
            (void)EvalHostProceduralChannel(compiled, out->textures, 0u,
                                            ProceduralChannel::kRoughness, ctx, &val);
            const float s =
                Clamp(pt.isFloat ? val.x : Luminance({val.x, val.y, val.z}), 0.0f, 1.0f);
            return Vec4f(s, s, s, 1.0f);
        });
}

} // namespace pbrt_detail
} // namespace pbrt
