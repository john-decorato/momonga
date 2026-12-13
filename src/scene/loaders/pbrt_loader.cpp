#include "scene/loaders/pbrt_loader.hpp"

#include "camera/lens_presets.hpp"
#include "core/enum_descriptors.hpp"
#include "core/io_utils.hpp"
#include "core/quaternion.cuh"
#include "core/transform.hpp"
#include "lights/ies_loader.hpp"
#include "materials/microfacet.cuh"
#include "materials/sss.cuh"
#include "media/volume_grid.hpp"
#include "scene/loaders/loader_utils.hpp"
#include "scene/loaders/ply_loader.hpp"
#include "scene/procedural_graph.hpp"
#include "scene/scene_geometry.hpp"
#include "scene/scene_loader.hpp"
#include "scene/subdiv_displace.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace pbrt {
namespace {

namespace fs = std::filesystem;

struct Token {
    enum class Kind : uint8_t { kWord, kString, kLBracket, kRBracket };
    Kind kind = Kind::kWord;
    std::string text;
    uint32_t dirIdx = 0u;
};

std::string ToLower(std::string s) {
    return ToLowerAscii(std::move(s));
}

std::string ResolveAssetOrRaw(const std::string& raw, const fs::path& dir) {
    const std::string resolved = ResolveRelativeAssetPath(raw, dir);
    std::error_code ec;
    return fs::exists(resolved, ec) ? resolved : raw;
}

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

bool ExpandPbrtIncludesRecursive(const fs::path& filePath, std::vector<fs::path>& dirTable,
                                 std::unordered_set<std::string>& activeIncludes,
                                 std::vector<Token>& outTokens, bool* outCycle) {
    std::error_code ec;
    fs::path canon = fs::weakly_canonical(filePath, ec);
    if (ec || canon.empty()) canon = filePath.lexically_normal();
    const std::string key = canon.generic_string();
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

Vec3f BlackbodyToLinearRGB(float tempK, float scale) {
    if (tempK <= 1.0f) return Vec3f(0.0f);
    double x = 0.0, y = 0.0, z = 0.0, sumY = 0.0;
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
        const size_t hi = static_cast<size_t>(it - pts.begin()), lo = hi - 1u;
        const float d = pts[hi].first - pts[lo].first;
        return Lerp(d > 1e-6f ? (lam - pts[lo].first) / d : 0.0f, pts[lo].second, pts[hi].second);
    };
    double sX = 0.0, sY = 0.0, sZ = 0.0, rX = 0.0, rY = 0.0, rZ = 0.0;
    for (size_t i = 0u; i < kCieSamples; ++i) {
        const double v = eval(kCieLambdaMin + static_cast<float>(i) * kCieLambdaStep);
        const double wX = static_cast<double>(kCieX[i]) * kD65[i],
                     wY = static_cast<double>(kCieY[i]) * kD65[i],
                     wZ = static_cast<double>(kCieZ[i]) * kD65[i];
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

struct PbrtMeasuredMediumPreset {
    const char* name = nullptr;
    Vec3f sigmaA, sigmaS;
    float g = 0.0f;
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
    float lo = 0.0f, hi = 1.0f;
    for (int iter = 0; iter < 20; ++iter) {
        const float mid = 0.5f * (lo + hi);
        (InvertSssAlbedoChiang(mid) < target ? lo : hi) = mid;
    }
    return Clamp(0.5f * (lo + hi), 0.0f, 1.0f);
}

struct ParamValue {
    std::string type;
    std::vector<float> floats;
    std::vector<int> ints;
    std::vector<std::string> strings;
};

int32_t PushSpectralCurve(SceneData* out, SpectralCurveType type, uint32_t off, uint32_t cnt,
                          float p0 = 0.0f) {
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

struct PbrtParams {
    std::unordered_map<std::string, ParamValue> m;
    fs::path dir;
    PbrtParams() = default;
    PbrtParams(const PbrtParams&) = default;
    PbrtParams& operator=(const PbrtParams&) = default;
    PbrtParams(PbrtParams&&) noexcept(false) = default;
    PbrtParams& operator=(PbrtParams&&) noexcept(false) = default;
    ~PbrtParams() = default;

    const ParamValue* Find(const std::string& k) const {
        auto it = m.find(ToLower(k));
        return (it != m.end()) ? &it->second : nullptr;
    }
    bool Has(const std::string& k) const { return Find(k) != nullptr; }
    const ParamValue* First(std::initializer_list<const char*> ks) const {
        for (const char* k : ks)
            if (const ParamValue* pv = Find(k)) return pv;
        return nullptr;
    }
    const char* FirstKey(std::initializer_list<const char*> ks) const {
        for (const char* k : ks)
            if (Has(k)) return k;
        return nullptr;
    }
    float Flt(std::initializer_list<const char*> ks, float def = 0.0f) const {
        for (const char* k : ks) {
            if (const ParamValue* pv = Find(k)) {
                if (!pv->floats.empty()) return pv->floats[0];
                if (!pv->ints.empty()) return static_cast<float>(pv->ints[0]);
            }
        }
        return def;
    }
    float Flt(const std::string& k, float def = 0.0f) const { return Flt({k.c_str()}, def); }
    int Int(std::initializer_list<const char*> ks, int def = 0) const {
        for (const char* k : ks) {
            if (const ParamValue* pv = Find(k)) {
                if (!pv->ints.empty()) return pv->ints[0];
                if (!pv->floats.empty()) return static_cast<int>(pv->floats[0]);
            }
        }
        return def;
    }
    int Int(const std::string& k, int def = 0) const { return Int({k.c_str()}, def); }
    bool Bool(const std::string& k, bool def = false) const {
        const ParamValue* pv = Find(k);
        if (!pv) return def;
        if (!pv->strings.empty()) {
            const std::string s = ToLower(pv->strings[0]);
            if (s == "true" || s == "1" || s == "yes") return true;
            if (s == "false" || s == "0" || s == "no") return false;
        }
        return !pv->ints.empty() ? (pv->ints[0] != 0)
                                 : (!pv->floats.empty() ? (pv->floats[0] != 0.0f) : def);
    }
    std::string Str(std::initializer_list<const char*> ks, const std::string& def = "") const {
        for (const char* k : ks)
            if (const ParamValue* pv = Find(k); pv && !pv->strings.empty()) return pv->strings[0];
        return def;
    }
    std::string Str(const std::string& k, const std::string& def = "") const {
        return Str({k.c_str()}, def);
    }
    std::string Tex(const std::string& k) const {
        const ParamValue* pv = Find(k);
        return (pv && pv->type == "texture" && !pv->strings.empty()) ? pv->strings[0] : "";
    }
    Point3f Pt3(const std::string& k, const Point3f& def) const {
        const ParamValue* pv = Find(k);
        return (pv && pv->floats.size() >= 3u)
                   ? Point3f(pv->floats[0], pv->floats[1], pv->floats[2])
                   : def;
    }
    bool ExtractSpdPairs(const ParamValue& pv, std::vector<float>* out) const {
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
    Vec3f Spec(const std::string& k, const Vec3f& def = Vec3f(0.0f)) const {
        const ParamValue* pv = Find(k);
        if (!pv) return def;
        if (pv->type == "xyz" && pv->floats.size() >= 3u)
            return Max(Vec3f(0.0f), XYZToLinearRGB({pv->floats[0], pv->floats[1], pv->floats[2]}));
        if (pv->type == "blackbody" && !pv->floats.empty())
            return BlackbodyToLinearRGB(pv->floats[0],
                                        pv->floats.size() >= 2u ? pv->floats[1] : 1.0f);
        std::vector<float> vals;
        if (ExtractSpdPairs(*pv, &vals)) return SampledSpectrumToLinearRGB(vals);
        if (pv->floats.size() >= 3u) return {pv->floats[0], pv->floats[1], pv->floats[2]};
        return (pv->floats.size() == 1u) ? Vec3f(pv->floats[0]) : def;
    }
    int32_t Spd(const std::string& k, SceneData* out, float scale = 1.0f) const {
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
};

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
        std::string pType, pName;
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
    const Vec3f right = Normalize(r), up = Normalize(Cross(right, fwd));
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
    const Vec3f c0(m.m[0], m.m[4], m.m[8]), c1(m.m[1], m.m[5], m.m[9]), c2(m.m[2], m.m[6], m.m[10]);
    const float l0 = Length(c0), l1 = Length(c1), l2 = Length(c2);
    if (l0 < 1e-6f || l1 < 1e-6f || l2 < 1e-6f) return false;
    const float relTol = 1e-4f * std::max({l0, l1, l2, 1.0f}), orthoTol = 1e-4f * l0 * l0;
    if (std::fabs(l0 - l1) > relTol || std::fabs(l1 - l2) > relTol ||
        std::fabs(Dot(c0, c1)) > orthoTol || std::fabs(Dot(c1, c2)) > orthoTol ||
        std::fabs(Dot(c2, c0)) > orthoTol || m.Determinant3x3() <= 0.0f)
        return false;
    if (outScale) *outScale = (l0 + l1 + l2) * (1.0f / 3.0f);
    return true;
}

template <typename PixelFn>
HostTexture BakeTexturePixels(uint32_t w, uint32_t h, TextureWrap wrap, TextureFilter filter,
                              PixelFn&& fn) {
    HostTexture tex;
    tex.width = w;
    tex.height = h;
    tex.wrap = wrap;
    tex.filter = filter;
    tex.rgbaLinear.resize(static_cast<size_t>(w) * h * 4u);
    for (uint32_t y = 0u; y < h; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
        for (uint32_t x = 0u; x < w; ++x) {
            const Vec4f px = fn((static_cast<float>(x) + 0.5f) / static_cast<float>(w), v);
            float* dst = &tex.rgbaLinear[(static_cast<size_t>(y) * w + x) * 4u];
            dst[0] = px.x;
            dst[1] = px.y;
            dst[2] = px.z;
            dst[3] = px.w;
        }
    }
    return tex;
}

struct PbrtTexture {
    bool isFloat = false, hasImageSpec = false, imageGamma = true, hasImage = false,
         isConstNode = false;
    std::string imagePath;
    fs::path sourceDir;
    TextureWrap wrap = TextureWrap::kRepeat;
    TextureFilter filter = TextureFilter::kLinear;
    float scaleVal = 1.0f, uscale = 1.0f, vscale = 1.0f, udelta = 0.0f, vdelta = 0.0f,
          constFloat = 1.0f;
    HostTexture image;
    Vec3f constColor{1.0f};
    int32_t uploadedId = -1, procNodeId = -1;

    bool HasImage() const { return hasImageSpec || hasImage; }
    bool HasUvTransform() const {
        return std::fabs(uscale - 1.0f) > 1e-5f || std::fabs(vscale - 1.0f) > 1e-5f ||
               std::fabs(udelta) > 1e-5f || std::fabs(vdelta) > 1e-5f;
    }
    bool HasImageTransform() const {
        return std::fabs(scaleVal - 1.0f) > 1e-5f || HasUvTransform();
    }
    bool IsProceduralGraph() const { return procNodeId >= 0 && !isConstNode && !HasImage(); }
    bool NeedsProcNode() const {
        return IsProceduralGraph() || (HasImage() && HasImageTransform());
    }
    bool NeedsProcOrUdim() const {
        return NeedsProcNode() || (HasImage() && IsUdimTexturePattern(imagePath));
    }
};
using PbrtTexMap = std::unordered_map<std::string, PbrtTexture>;

int32_t EnsurePbrtImageUploaded(PbrtTexture& t, const fs::path& fallbackDir,
                                SceneTextureCache& texCache, SceneData* out,
                                TextureMipMode mm = TextureMipMode::kStandard) {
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

int32_t EnsurePbrtProcNode(PbrtTexture& t, const fs::path& dir, SceneTextureCache& texCache,
                           SceneData* out, TextureMipMode mm = TextureMipMode::kStandard) {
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
    const HostTexture *uImg = GetPbrtTexImage(uTex, *out), *vImg = GetPbrtTexImage(vTex, *out);
    auto toLin = [&](float r) {
        return Clamp(sqrtf(fmaxf(remap ? PbrtRoughnessToAlpha(r) : fmaxf(r, 1e-6f), 1e-6f)), 0.02f,
                     1.0f);
    };
    out->textures.push_back(
        BakeTexturePixels(std::max(uImg ? uImg->width : 1u, vImg ? vImg->width : 1u),
                          std::max(uImg ? uImg->height : 1u, vImg ? vImg->height : 1u),
                          uImg ? uImg->wrap : (vImg ? vImg->wrap : TextureWrap::kRepeat),
                          TextureFilter::kLinear, [&](float u, float v) {
                              return Vec4f(toLin(EvalPbrtTexFloat(vTex, *out, u, v)),
                                           toLin(EvalPbrtTexFloat(uTex, *out, u, v)), 1.0f, 1.0f);
                          }));
    return static_cast<int32_t>(out->textures.size() - 1u);
}

int32_t BakeProcScalarTexture(PbrtTexture& pt, const fs::path& dir, SceneTextureCache& texCache,
                              SceneData* out, uint32_t res = 128u) {
    const int32_t nodeId = out ? EnsurePbrtProcNode(pt, dir, texCache, out) : -1;
    if (nodeId < 0) return -1;
    SceneData tmp;
    tmp.materials.resize(1u);
    tmp.materials[0].flags |= kMatFlagProcedural;
    tmp.proceduralNodes = out->proceduralNodes;
    tmp.proceduralRampStops = out->proceduralRampStops;
    HostProceduralMaterialBinding pb;
    pb.matId = 0u;
    pb.channelNode[static_cast<size_t>(ProceduralChannel::kRoughness)] = nodeId;
    tmp.proceduralBindings.push_back(pb);
    CompiledProceduralGraphs compiled;
    if (!CompileProceduralSceneGraphs(tmp, &compiled)) return -1;
    out->textures.push_back(BakeTexturePixels(res, res, pt.wrap, pt.filter, [&](float u, float v) {
        ProceduralEvalHostContext ctx{};
        ctx.uv = {u, v};
        ctx.pref = ctx.worldPos = {u, v, 0.0f};
        Vec4f val(0.5f, 0.5f, 0.5f, 1.0f);
        (void)EvalHostProceduralChannel(compiled, out->textures, 0u, ProceduralChannel::kRoughness,
                                        ctx, &val);
        const float s = Clamp(pt.isFloat ? val.x : Luminance({val.x, val.y, val.z}), 0.0f, 1.0f);
        return Vec4f(s, s, s, 1.0f);
    }));
    return static_cast<int32_t>(out->textures.size() - 1u);
}

float ConvertPbrtRoughness(float r, bool remap, bool allowZero) {
    if (allowZero && r <= 0.0f) return 0.0f;
    return Clamp(sqrtf(fmaxf(remap ? PbrtRoughnessToAlpha(r) : fmaxf(r, 1e-6f), 1e-6f)), 0.005f,
                 1.0f);
}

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
                         SceneData* out, GpuMaterial* gm, int32_t* outProcOp,
                         TextureMipMode albMip = TextureMipMode::kStandard,
                         const std::string& albName = "", int32_t albTex = -1) {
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
    bool remapRough = true, hasMatExt = false, skipGenSheenCoat = false;
    int32_t albTex = -1, specTex = -1, roughTex = -1;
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
        std::string kU = prefix + "uroughness", kV = prefix + "vroughness",
                    kR = prefix + "roughness";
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
        PbrtTexture *rP = findT(rRef), *uP = findT(p.Tex(kU).empty() ? rRef : p.Tex(kU)),
                    *vP = findT(p.Tex(kV).empty() ? rRef : p.Tex(kV));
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
        PbrtTexture uT = makeT(kU, uP, defU), vT = makeT(kV, vP, defV);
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
                       int32_t* extTex, uint32_t flags = 0u) {
        int32_t tex = -1;
        *dst = Clamp(Scalar(k, *dst, &Proc(ch), &tex), lo, hi);
        if (tex >= 0) {
            *extTex = tex;
            gm.flags |= flags;
            hasMatExt = true;
        }
    }

    void BindColorExt(const std::string& k, Vec3f* dst, ProceduralChannel ch, int32_t* extTex,
                      uint32_t flags) {
        int32_t tex = -1;
        *dst = ColorSlot(k, *dst, &tex, &Proc(ch), false, true);
        if (tex >= 0) {
            *extTex = tex;
            gm.flags |= flags;
            hasMatExt = true;
        }
    }
};

void BuildGlassPbrtMaterial(PbrtMatCtx& c) {
    const Vec3f kr = c.Color("kr", Vec3f(1.0f), &c.specTex);
    const Vec3f kt = c.Color("kt", Vec3f(1.0f), &c.albTex);
    float rU = 0.0f, rV = 0.0f;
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
    int32_t botPAlb = -1, botPRough = -1;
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
        int32_t cRTex = -1, cRoughTex = -1;
        const char* rk = c.p.Has("conductor.reflectance") ? "conductor.reflectance" : "reflectance";
        const Vec3f cr = c.ColorSlot(rk, Vec3f(-1.0f), &cRTex, &botPAlb, true);
        float cRU = 0.01f, cRV = 0.01f;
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

    const uint32_t childId = c.out->AddMaterial(bot, nullptr, &botSpec);
    if (botPAlb >= 0 || botPRough >= 0) {
        HostProceduralMaterialBinding cpb;
        cpb.matId = childId;
        cpb.albedoReplace = true;
        cpb.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] = botPAlb;
        cpb.channelNode[static_cast<size_t>(ProceduralChannel::kRoughness)] = botPRough;
        c.out->proceduralBindings.push_back(cpb);
    }
    if (botPAlb >= 0) c.Proc(ProceduralChannel::kAlbedo) = botPAlb;

    float cRU = 0.02f, cRV = 0.02f;
    c.RoughPair("interface.", true, 0.02f, 0.02f,
                c.p.Bool("interface.remaproughness", c.remapRough), true, &cRU, &cRV, &c.roughTex,
                &c.Proc(ProceduralChannel::kRoughness));
    Vec3f sigA(0.0f);
    if (c.p.Has("sigma_a"))
        sigA = Max(c.p.Spec("sigma_a"), Vec3f(0.0f));
    else if (c.p.Has("albedo")) {
        const Vec3f la = ClampVec(c.p.Spec("albedo", Vec3f(1.0f)), 1e-4f, 1.0f);
        sigA = {-logf(la.x), -logf(la.y), -logf(la.z)};
    }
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
    Vec3f alb(0.75f), mfp(0.05f), sa(0.0f), ss(0.0f);
    int32_t mfpTex = -1;
    if (c.p.First({"sigma_a", "sigma_s"}) || pr) {
        sa = Max(c.p.Spec("sigma_a", pr ? pr->sigmaA : Vec3f(0.01f)), Vec3f(0.0f));
        ss = Max(c.p.Spec("sigma_s", pr ? pr->sigmaS : Vec3f(1.0f)), Vec3f(0.0f));
        const Vec3f sp = ss * fmaxf(0.01f, 1.0f - g), st = Max(sa + sp, Vec3f(1e-5f));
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
    float rU = 0.0f, rV = 0.0f;
    c.Rough(0.0f, 0.0f, true, &rU, &rV);
    c.gm = MakeSubsurfaceMaterial(alb, mfp, fmaxf(1.001f, c.p.Flt("eta", 1.4f)), g);
    c.gm.roughness = rU;
    c.gm.roughnessV = rV;
    c.ext.sssScale = fmaxf(1e-4f, c.p.Flt("scale", 1.0f));
    c.ext.sssMfpTexId = mfpTex;
    const std::string mode = ToLower(c.p.Str({"mode", "method"}, "randomwalk"));
    c.ext.sssMode = (mode == "diffusion" || mode == "burley")
                        ? 2u
                        : ((mode == "standard" || mode == "classical") ? 1u : 0u);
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

    int32_t kdT = -1, ksT = -1, krT = -1, ktT = -1, pKd = -1, pKr = -1, pKt = -1;
    const Vec3f kd = c.ColorSlot("kd", Vec3f(0.25f), &kdT, &pKd, true);
    const Vec3f ks = c.ColorSlot("ks", Vec3f(0.25f), &ksT, nullptr, false);
    const Vec3f kr = c.ColorSlot("kr", Vec3f(0.0f), &krT, &pKr, false);
    const Vec3f kt = c.ColorSlot("kt", Vec3f(0.0f), &ktT, &pKt, false);
    const float eta = c.p.Flt({"eta", "index"}, 1.5f);
    float rU = 0.1f, rV = 0.1f;
    c.Rough(0.1f, 0.1f, false, &rU, &rV);

    if (!hasOpTex && MaxComponent(opVec) < 0.5f && MaxComponent(kd) < 0.05f &&
        MaxComponent(ks) < 0.05f && MaxComponent(kt) < 0.05f && kdT < 0 && ksT < 0) {
        c.gm = MakeGlassMaterial(Vec3f(0.0f), Vec3f(1.0f) - opVec, 1.0f, 0.0f);
    } else if (MaxComponent(kt) > 1e-4f || ktT >= 0 || pKt >= 0) {
        c.gm = MakeGlassMaterial(kr + ks * 0.5f, kt, eta, rU, rV);
        c.specTex = (krT >= 0) ? krT : ksT;
        if (ktT >= 0) {
            c.ext.transmissionTexId = ktT;
            c.gm.flags |= kMatFlagTransmissionTex;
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
    float rU = rough, rV = rough;
    if (c.p.First({"uroughness", "vroughness"})) {
        c.Rough(rough, rough, false, &rU, &rV);
    } else {
        const float aspect = std::sqrt(fmaxf(0.05f, 1.0f - 0.9f * aniso));
        const float sU = 1.0f / std::sqrt(aspect), sV = std::sqrt(aspect);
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
            c.gm.flags |= kMatFlagTransmissionTex;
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
                           &c.ext.sheenColorTexId, kMatFlagSheenTex);
        else
            c.gm.sheenColor =
                Lerp(Clamp(c.p.Flt("sheentint", 0.5f), 0.0f, 1.0f), Vec3f(1.0f),
                     ClampVec(color / std::max(1e-4f, Luminance(color)), 0.0f, 1.0f)) *
                Clamp(c.p.Flt("sheen"), 0.0f, 1.0f);
        c.skipGenSheenCoat = true;
    }
    if (const char* ck = c.p.FirstKey({"clearcoat", "coat"})) {
        c.BindScalarExt(ck, &c.gm.clearcoat, 0.0f, 1.0f, ProceduralChannel::kClearcoat,
                        &c.ext.coatTexId, kMatFlagClearcoatTex);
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
    std::string n1 = c.p.Str("namedmaterial1"), n2 = c.p.Str("namedmaterial2");
    if (n1.empty() && n2.empty()) {
        if (const ParamValue* ml = c.p.Find("materials"); ml && ml->strings.size() >= 2u) {
            n1 = ml->strings[0];
            n2 = ml->strings[1];
        }
    }
    auto i1 = c.namedMaterials.find(n1), i2 = c.namedMaterials.find(n2);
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

    int32_t bumpTex = -1, normTex = -1;
    ApplyPbrtNormalAndBump(p, texMap, texCache, out, &bumpTex, &normTex,
                           &c.Proc(ProceduralChannel::kBump), &c.Proc(ProceduralChannel::kNormal));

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
        float rU = 0.01f, rV = 0.01f;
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
        const float bm = p.Flt("beta_m", 0.3f), bn = p.Flt("beta_n", 0.3f),
                    eta = p.Flt("eta", 1.55f);
        c.ext.hairCuticleAngle = p.Flt("alpha", 2.0f);
        c.ext.hairMedullaWeight = Clamp(p.Flt("medulla"), 0.0f, 1.0f);
        c.ext.hairMedullaRadius = Clamp(p.Flt("medulla_radius", 0.5f), 0.05f, 0.95f);
        c.ext.hairDualScatter = Clamp(p.Flt("dual_scatter"), 0.0f, 1.0f);
        if (p.Has("sigma_a")) {
            const Vec3f s = Max(p.Spec("sigma_a"), Vec3f(0.0f));
            c.gm = MakeHairMaterial(0.0f, 0.0f, bm, bn, eta);
            c.ext.hairSigmaA = s;
            c.ext.hairColorMode = 1u;
            c.gm.albedo = {expf(-s.x * 2.0f), expf(-s.y * 2.0f), expf(-s.z * 2.0f)};
        } else if (p.Has("color")) {
            c.gm = MakeHairMaterial(0.0f, 0.0f, bm, bn, eta);
            c.ext.hairSigmaA = c.gm.albedo = ClampVec(p.Spec("color", Vec3f(0.3f)), 1e-4f, 0.9999f);
            c.ext.hairColorMode = 2u;
        } else {
            const bool hm = p.First({"eumelanin", "pheomelanin"}) != nullptr;
            const float eu = hm ? fmaxf(0.0f, p.Flt("eumelanin")) : 1.3f,
                        ph = hm ? fmaxf(0.0f, p.Flt("pheomelanin")) : 0.0f;
            c.gm = MakeHairMaterial(eu, ph, bm, bn, eta);
            c.ext.hairColorMode = 3u;
            const Vec3f s = eu * Vec3f(0.419f, 0.697f, 1.37f) + ph * Vec3f(0.187f, 0.400f, 1.05f);
            c.gm.albedo = {expf(-s.x), expf(-s.y), expf(-s.z)};
        }
        c.hasMatExt = true;
    } else if (lower == "subsurface") {
        BuildSubsurfacePbrtMaterial(c);
    } else if (lower == "plastic" || lower == "substrate") {
        const float dk = (lower == "plastic") ? 0.25f : 0.5f;
        const Vec3f kd = c.Color("kd", Vec3f(dk), &c.albTex),
                    ks = c.Color("ks", Vec3f(dk), &c.specTex, false);
        float rU = 0.1f, rV = 0.1f;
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

    if (c.Proc(ProceduralChannel::kMetallic) < 0 && p.Has("metallic") && lower != "disney" &&
        lower != "principled" && lower != "mix")
        c.gm.metallic = Clamp(
            c.Scalar("metallic", c.gm.metallic, &c.Proc(ProceduralChannel::kMetallic), nullptr),
            0.0f, 1.0f);
    if (!c.skipGenSheenCoat && lower != "mix") {
        if (const char* k = p.FirstKey({"clearcoat", "coat"}))
            c.BindScalarExt(k, &c.gm.clearcoat, 0.0f, 1.0f, ProceduralChannel::kClearcoat,
                            &c.ext.coatTexId, kMatFlagClearcoatTex);
        if (const char* k = p.FirstKey({"clearcoatroughness", "coatroughness"}))
            c.BindScalarExt(k, &c.gm.clearcoatRoughness, 0.01f, 1.0f,
                            ProceduralChannel::kClearcoatRough, &c.ext.coatRoughTexId);
        if (const char* k = p.FirstKey({"sheencolor", "sheen"}))
            c.BindColorExt(k, &c.gm.sheenColor, ProceduralChannel::kSheen, &c.ext.sheenColorTexId,
                           kMatFlagSheenTex);
        if (p.Has("sheenroughness"))
            c.BindScalarExt("sheenroughness", &c.gm.sheenRoughness, 0.02f, 1.0f,
                            ProceduralChannel::kSheenRough, &c.ext.sheenRoughTexId);
    }
    if (const char* ek = p.FirstKey({"emission", "emit"})) {
        int32_t emTex = -1;
        const Vec3f em = c.ColorSlot(ek, Vec3f(0.0f), &emTex, &c.Proc(ProceduralChannel::kEmission),
                                     false, true);
        if (emTex >= 0 || c.Proc(ProceduralChannel::kEmission) >= 0 || Luminance(em) > 0.0f) {
            if (emTex >= 0) c.gm.emissiveTexId = emTex;
            c.ext.emissionColor =
                (emTex >= 0 || c.Proc(ProceduralChannel::kEmission) >= 0) ? Vec3f(1.0f) : em;
            c.ext.emissionScale = p.Flt("emissionscale", 1.0f);
            c.hasMatExt = true;
        }
    }
    if (lower != "hair" && p.Has("alpha")) {
        ApplyPbrtAlphaParam(p, texMap, texCache, out, &c.gm, &c.Proc(ProceduralChannel::kOpacity),
                            c.albMip, c.albTexName, c.albTex);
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
    if (normTex >= 0) {
        c.gm.normalTexId = normTex;
        if (IsTwoChannelNormalTexture(out->textures, normTex))
            c.gm.flags |= kMatFlagNormalTwoChannel;
    }
    if (p.First({"normalscale", "bumpscale"}))
        c.gm.normalScale = p.Flt({"normalscale", "bumpscale"}, 1.0f);

    const bool hasProc =
        std::any_of(std::begin(c.procBind.channelNode), std::end(c.procBind.channelNode),
                    [](int32_t id) { return id >= 0; });
    if (hasProc) c.gm.flags |= kMatFlagProcedural;
    if (c.hasMatExt) c.gm.flags |= kMatFlagHasExt;
    const uint32_t mid = out->AddMaterial(c.gm, c.hasMatExt ? &c.ext : nullptr, &c.spec);
    if (hasProc) {
        c.procBind.matId = mid;
        c.procBind.bumpStrength = p.Flt("bumpscale", 1.0f);
        out->proceduralBindings.push_back(c.procBind);
    }
    return mid;
}
enum class ActiveTransformMode : uint8_t { kAll = 0, kStartTime = 1, kEndTime = 2 };

struct TransformState {
    Mat4f ctm = Mat4f::Identity(), ctmEnd = Mat4f::Identity();
    bool hasSplitMotion = false, endCtmTouched = false;
};

struct GraphicsState {
    TransformState xf;
    uint32_t currentMatId = 0u;
    Vec3f areaLightEmission{0.0f};
    int32_t areaLightSpdId = -1;
    bool areaLightDoubleSided = false, hasAreaLightPower = false, reverseOrientation = false;
    float areaLightPower = 0.0f;
    std::string insideMedium, outsideMedium;

    const Mat4f& CtmStart() const { return xf.ctm; }
    const Mat4f& CtmEnd() const { return xf.hasSplitMotion ? xf.ctmEnd : xf.ctm; }
    bool HasMotion() const {
        return xf.hasSplitMotion && HasSplitMotionDifference(CtmStart(), CtmEnd());
    }
};

struct PbrtMatDisplacement {
    std::string texRef;
    MaterialDisplacementDesc desc{};
};

PbrtMatDisplacement ExtractPbrtDisplacement(const PbrtParams& p, bool isMaterial = false) {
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

template <typename T> struct CapturedPrim {
    T prim{};
    Mat4f s = Mat4f::Identity(), e = Mat4f::Identity();
    bool hasMotion = false, rev = false;
};

struct PbrtObjectTemplate {
    HostTriangleMesh mesh;
    std::vector<TriGeomMotion> triMotion;
    std::vector<TriNormalMotion> triNormalMotion;
    bool hasTriMotion = false;
    int32_t blasIdx = -1, nextAreaLightId = 0;
    std::vector<CapturedPrim<std::pair<GpuCurve, GpuCurveExt>>> curves;
    std::vector<CapturedPrim<GpuSpherePrim>> spheres;
    std::vector<CapturedPrim<GpuAnalyticPrim>> analytics;
};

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

struct EmissiveMatKey {
    uint32_t baseMatId = 0u;
    Vec3f emission{0.0f};
    int32_t spdId = -1;
    bool doubleSided = false;
    bool operator<(const EmissiveMatKey& r) const {
        return std::tie(baseMatId, emission.x, emission.y, emission.z, spdId, doubleSided) <
               std::tie(r.baseMatId, r.emission.x, r.emission.y, r.emission.z, r.spdId,
                        r.doubleSided);
    }
};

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

void SwapTriVertexExtraWinding(TriVertexExtra* ve) {
    std::swap(ve->tangent1, ve->tangent2);
    std::swap(ve->uv1_1, ve->uv1_2);
    std::swap(ve->vcol1, ve->vcol2);
}

void ForwardTriangleVertexExtra(HostTriangleMesh* dst, const TriVertexExtra* e) {
    if (e) {
        AppendTriangleVertexExtra(
            dst, (e->extraFlags & kTriExtraTangents) != 0u, e->tangent0, e->tangent1, e->tangent2,
            (e->extraFlags & kTriExtraUv1) != 0u, e->uv1_0, e->uv1_1, e->uv1_2,
            (e->extraFlags & kTriExtraVcol) != 0u, e->vcol0, e->vcol1, e->vcol2);
    } else {
        AppendTriangleVertexExtra(dst, false, Vec4f{}, Vec4f{}, Vec4f{}, false, Vec2f(0.0f),
                                  Vec2f(0.0f), Vec2f(0.0f), false, 0xFFFFFFFFu, 0xFFFFFFFFu,
                                  0xFFFFFFFFu);
    }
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

void TessellatePbrtSurface(const Mat4f& xf, bool flipW, bool revO, AnalyticPrimType type, float rad,
                           float pA, float pB, float phiDeg, uint32_t matId, const Vec3f& em,
                           bool dblSided, bool alphaT, SceneData* out, PbrtObjectTemplate* obj,
                           uint32_t emObjMat) {
    const float r = fmaxf(1e-6f, rad), phiMax = Radians(Clamp(phiDeg, 1e-3f, 360.0f));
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
        const float h = pA, rIn = Clamp(pB, 0.0f, r);
        const Normal3f n = Normalize(xf.TransformNormal({0, 0, revO ? -1.0f : 1.0f}, inv));
        const Point3f ctr = xf.TransformPoint({0, 0, h});
        for (int i = 0; i < kSeg; ++i) {
            const float u0 = static_cast<float>(i) / kSeg, u1 = static_cast<float>(i + 1) / kSeg;
            const float a0 = u0 * phiMax, a1 = u1 * phiMax;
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
    const int segU = isSph ? 48 : 36, segV = isSph ? 24 : 16;
    const float z0 = isSph ? Clamp(std::min(pA, pB), -r, r) : pA,
                z1 = isSph ? Clamp(std::max(pA, pB), z0, r) : pB;
    const float thMax = isSph ? std::acos(Clamp(z0 / r, -1.0f, 1.0f)) : 0.0f,
                thMin = isSph ? std::acos(Clamp(z1 / r, -1.0f, 1.0f)) : 0.0f;
    const bool fullSph = isSph && z0 <= -r + 1e-5f && z1 >= r - 1e-5f && phiDeg >= 360.0f - 1e-3f;

    auto eval = [&](float u, float v) -> std::pair<Point3f, Normal3f> {
        const float phi = u * phiMax, cp = std::cos(phi), sp = std::sin(phi);
        Point3f pL(0.0f);
        Normal3f nL(0, 0, 1);
        if (isSph) {
            const float th = Lerp(v, thMin, thMax), st = std::sin(th);
            nL = {st * cp, st * sp, std::cos(th)};
            pL = Point3f(Vec3f(nL) * r);
        } else if (type == AnalyticPrimType::kCylinder) {
            pL = {r * cp, r * sp, Lerp(v, z0, z1)};
            nL = {cp, sp, 0.0f};
        } else if (type == AnalyticPrimType::kCone) {
            const float rv = r * (1.0f - v), rvT = fmaxf(rv, r * 1e-3f);
            pL = {rv * cp, rv * sp, v * z0};
            nL = Normal3f(SafeNormalize(Cross(Vec3f(-phiMax * rvT * sp, phiMax * rvT * cp, 0.0f),
                                              Vec3f(-r * cp, -r * sp, z0)),
                                        Vec3f(cp, sp, 0.0f)));
        } else {
            const float z = Lerp(v, z0, z1), zM = (std::fabs(z1) > 1e-6f) ? z1 : 1.0f;
            const float rv = r * std::sqrt(fmaxf(0.0f, z / zM));
            pL = {rv * cp, rv * sp, z};
            nL = SafeNormalize(Normal3f(cp, sp, -rv / (2.0f * zM)), Normal3f(0, 0, 1));
        }
        Normal3f nW = SafeNormalize(xf.TransformNormal(nL, inv), Normal3f(0, 0, 1));
        return {xf.TransformPoint(pL), revO ? -nW : nW};
    };

    for (int iv = 0; iv < segV; ++iv) {
        const float v0 = static_cast<float>(iv) / segV, v1 = static_cast<float>(iv + 1) / segV;
        for (int iu = 0; iu < segU; ++iu) {
            const float u0 = static_cast<float>(iu) / segU, u1 = static_cast<float>(iu + 1) / segU;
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

struct PbrtLoaderState {
    SceneData* out = nullptr;
    uint32_t defaultMatId = 0u;
    GraphicsState state;
    std::vector<GraphicsState> attrStack;
    std::vector<TransformState> xformStack;
    std::unordered_map<std::string, std::pair<Mat4f, Mat4f>> namedCoordSystems;
    std::unordered_map<std::string, uint32_t> namedMaterials, namedMedia;
    std::unordered_map<uint32_t, PbrtMatDisplacement> matDisplacements;
    std::map<std::tuple<uint32_t, int32_t, int32_t>, uint32_t> mediumMatCache;
    std::map<EmissiveMatKey, uint32_t> emissiveMatCache;
    std::map<std::tuple<uint32_t, int32_t, int32_t, int32_t, int32_t, float, bool>, uint32_t>
        shapeNormalCache;
    std::map<std::tuple<uint32_t, int32_t, int32_t, float, float, float, int32_t, bool>, uint32_t>
        multiMatBlasCache;
    PbrtTexMap texMap;
    SceneTextureCache texCache;
    std::unordered_map<std::string, PbrtObjectTemplate> objectTemplates;
    std::vector<std::pair<Mat4f, Mat4f>> instMotionPairs;
    bool anyInstanceHasMotion = false, inWorld = false, preWorldTransformDirty = false,
         preWorldEndDirty = false;
    std::string activeObjectName;
    PbrtObjectTemplate* activeObj = nullptr;
    ActiveTransformMode activeTransformMode = ActiveTransformMode::kAll;

    std::pair<float, float> ResolveMotionBounds() const {
        const CameraParams& c = out->ActiveCamera();
        return (c.shutterClose > c.shutterOpen)
                   ? std::pair<float, float>{c.shutterOpen, c.shutterClose}
                   : std::pair<float, float>{0.0f, 1.0f};
    }

    void ApplyTransform(const Mat4f& m, bool replace) {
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

    void SyncPreWorldCamera() {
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

    void ResolveMediumIds(int32_t* inId, int32_t* outId) const {
        auto fm = [&](const std::string& n) -> int32_t {
            auto it = n.empty() ? namedMedia.end() : namedMedia.find(n);
            return (it != namedMedia.end()) ? static_cast<int32_t>(it->second) : -1;
        };
        *inId = fm(state.insideMedium);
        *outId = fm(state.outsideMedium);
    }

    uint32_t ApplyMediumPairToMat(uint32_t baseMatId, int32_t inId, int32_t outId) {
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

    uint32_t PushMotionIf(bool hasMot, const Mat4f& s, const Mat4f& e) {
        if (!hasMot) return kInvalidExtraIndex;
        const auto [t0, t1] = ResolveMotionBounds();
        return PushExtraPrimMotion(out, s, e, t0, t1);
    }

    void EmitExtraCurve(GpuCurve cv, GpuCurveExt ext, const Mat4f& s, const Mat4f& e, bool hasMot) {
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

    void EmitExtraSphereOrAnalytic(bool isSph, GpuSpherePrim sp, GpuAnalyticPrim ap, const Mat4f& s,
                                   const Mat4f& e, bool rev, bool hasMot) {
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
};

float ReadTokenFloat(const std::vector<Token>& tokens, size_t& pos) {
    if (pos >= tokens.size()) return 0.0f;
    const std::string& raw = tokens[pos++].text;
    try {
        return std::stof(raw);
    } catch (...) {
        return 0.0f;
    }
}

std::string ReadOptStr(const std::vector<Token>& tokens, size_t& pos, const std::string& def = "") {
    return (pos < tokens.size() && tokens[pos].kind == Token::Kind::kString) ? tokens[pos++].text
                                                                             : def;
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
        Vec3f sa = pr ? pr->sigmaA : Vec3f(0.05f), ss = pr ? pr->sigmaS : Vec3f(0.25f);
        if (p.Has("sigma_t") ||
            (!pr && p.Has("albedo") && !p.Has("sigma_a") && !p.Has("sigma_s"))) {
            const Vec3f stot = Max(p.Spec("sigma_t", Vec3f(1.0f)), Vec3f(0.0f)),
                        alb = ClampVec(p.Spec("albedo", Vec3f(0.5f)), 0.0f, 1.0f);
            ss = stot * alb;
            sa = Max(stot * (Vec3f(1.0f) - alb), Vec3f(0.0f));
        }
        if (p.Has("sigma_a")) sa = Max(p.Spec("sigma_a", sa), Vec3f(0.0f));
        if (p.Has("sigma_s")) ss = Max(p.Spec("sigma_s", ss), Vec3f(0.0f));
        const Vec3f le = p.Spec("le");
        const ParamValue *p0Pv = p.Find("p0"), *p1Pv = p.Find("p1");
        const bool hasB = p0Pv && p0Pv->floats.size() >= 3u && p1Pv && p1Pv->floats.size() >= 3u;
        const Point3f p0 = hasB ? Point3f(p0Pv->floats[0], p0Pv->floats[1], p0Pv->floats[2])
                                : Point3f(-10.0f),
                      p1 = hasB ? Point3f(p1Pv->floats[0], p1Pv->floats[1], p1Pv->floats[2])
                                : Point3f(10.0f);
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
                const int nx = std::max(1, p.Int("nx", 1)), ny = std::max(1, p.Int("ny", 1)),
                          nz = std::max(1, p.Int("nz", 1));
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
        const std::string inN = ReadOptStr(tokens, pos), outN = ReadOptStr(tokens, pos);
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
    const float us = p.Flt("uscale", 1.0f), vs = p.Flt("vscale", 1.0f), ud = p.Flt("udelta"),
                vd = p.Flt("vdelta");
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
        pt.procNodeId = (std::fabs(us - 1.0f) > 1e-5f || std::fabs(vs - 1.0f) > 1e-5f ||
                         std::fabs(ud) > 1e-5f || std::fabs(vd) > 1e-5f)
                            ? b.EmitUvTransform(uvBase, {us, vs}, 0.0f, {ud, vd})
                            : uvBase;
    } else if (texType == "checkerboard") {
        const int dim = p.Int("dimension", 2);
        int32_t n1 = -1, n2 = -1;
        Vec3f c1(1.0f), c2(0.0f);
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
        int32_t nIn = -1, nOut = -1;
        Vec3f cIn(1.0f), cOut(0.0f);
        arg(p.Has("inside") ? "inside" : "tex1", Vec3f(1.0f), 1.0f, pt.isFloat, &nIn, &cIn);
        arg(p.Has("outside") ? "outside" : "tex2", Vec3f(0.0f), 0.0f, pt.isFloat, &nOut, &cOut);
        pt.procNodeId = b.EmitDotPattern(-1, {us, vs}, {ud, vd}, nIn, cIn, nOut, cOut);
    } else if (texType == "bilerp") {
        const Vec3f v00 = p.Spec("v00"), v01 = p.Spec("v01", Vec3f(1.0f)), v10 = p.Spec("v10"),
                    v11 = p.Spec("v11", Vec3f(1.0f));
        pt.image = BakeTexturePixels(
            64u, 64u, TextureWrap::kRepeat, TextureFilter::kLinear, [&](float u, float v) {
                float tu = u * us + ud, tv = v * vs + vd;
                tu -= std::floor(tu);
                tv -= std::floor(tv);
                const Vec3f c = Lerp(tv, Lerp(tu, v00, v10), Lerp(tu, v01, v11));
                return Vec4f(c.x, c.y, c.z, 1.0f);
            });
        pt.hasImage = true;
    } else if (texType == "scale") {
        int32_t n1 = -1, n2 = -1;
        Vec3f c1(1.0f), c2(1.0f);
        const bool h1 = arg(p.Has("tex") ? "tex" : "tex1", Vec3f(1.0f), 1.0f, pt.isFloat, &n1, &c1);
        const bool h2 =
            arg(p.Has("scale") ? "scale" : "tex2", Vec3f(1.0f), 1.0f, pt.isFloat, &n2, &c2);
        pt.constColor = c1 * c2;
        pt.constFloat = pt.isFloat ? (c1.x * c2.x) : Luminance(pt.constColor);
        pt.procNodeId = b.EmitMath(1u, n1, n2, -1, c1, c2, c1.x, c2.x);
        pt.isConstNode = !(h1 || h2);
    } else if (texType == "mix") {
        int32_t n1 = -1, n2 = -1, nA = -1;
        Vec3f c1(0.0f), c2(1.0f), cA(0.5f);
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

bool HandlePbrtLight(PbrtLoaderState& st, const std::string& cmd, const fs::path& curDir,
                     const std::vector<Token>& tokens, size_t& pos) {
    if (cmd == "AreaLightSource") {
        (void)ReadOptStr(tokens, pos);
        const PbrtParams p = ParseParams(tokens, pos, curDir);
        const Vec3f L = p.Spec("l", Vec3f(1.0f)), sc = p.Spec("scale", Vec3f(1.0f));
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
        const std::string mn = p.Str({"filename", "mapname"});
        Vec3f tint = p.Spec("l", Vec3f(1.0f)) * p.Spec("scale", Vec3f(1.0f));
        emitPortal(p.Find("portal"));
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
                std::fprintf(stderr, "[PBRT] Warning: failed to load infinite map '%s'\n",
                             mn.c_str());
        } else {
            env.width = 4u;
            env.height = 2u;
            env.rgbaFloat.assign(32ull, 1.0f);
            haveEnv = true;
        }
        if (haveEnv && p.Has("illuminance")) {
            const Vec3f ill = p.Spec("illuminance", Vec3f(1.0f));
            double sumL = 0.0, sumW = 0.0;
            const uint32_t w = std::max(1u, env.width), h = std::max(1u, env.height);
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
            const Vec3f nt = Luminance(tint) > 1e-8f
                                 ? (tint / (std::max(1e-6f, Luminance(tint)) * avg))
                                 : Vec3f(1.0f);
            tint = (nt * ill) / kPi;
        }
        if (haveEnv)
            st.out->infiniteLights.push_back(
                {std::move(env), envPath, 1.0f, 0.0f, tint, Vec3f(0.0f), l2w, true});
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
                const float fov = Clamp(p.Flt("fov", 45.0f), 0.1f, 179.0f), roll = p.Flt("roll"),
                            asp = p.Flt("aspect", 1.0f);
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

    int32_t inId = -1, outId = -1;
    st.ResolveMediumIds(&inId, &outId);
    const bool hasMed = (inId >= 0 || outId >= 0),
               hasEm =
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
        uint32_t effBlas = static_cast<uint32_t>(tpl.blasIdx), matOv = kNoMaterialOverride;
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
            const HostTriangleMesh& bm = st.out->blasMeshes[effBlas];
            const Mat4f xf = st.state.CtmStart(), inv = xf.Inverse();
            const bool flip = (xf.Determinant3x3() < 0.0f) ^ st.state.reverseOrientation;
            const bool hasEx = (bm.vertexExtra.size() >= bm.geom.size());
            for (size_t ti = 0u; ti < bm.geom.size(); ++ti) {
                const TriGeom& tg = bm.geom[ti];
                const TriShading& ts = bm.shading[ti];
                const uint32_t em = (matOv != kNoMaterialOverride) ? matOv : ts.matId;
                TriVertexExtra ve{};
                if (hasEx) {
                    ve = bm.vertexExtra[ti];
                    if ((ve.extraFlags & kTriExtraTangents) != 0u) {
                        for (Vec4f* tp : {&ve.tangent0, &ve.tangent1, &ve.tangent2}) {
                            const Vec3f tv = SafeNormalize(
                                xf.TransformVector({tp->x, tp->y, tp->z}), {tp->x, tp->y, tp->z});
                            tp->x = tv.x;
                            tp->y = tv.y;
                            tp->z = tv.z;
                        }
                    }
                    if (flip) SwapTriVertexExtraWinding(&ve);
                }
                const Point3f v0 = xf.TransformPoint(tg.v0), v1 = xf.TransformPoint(tg.v1),
                              v2 = xf.TransformPoint(tg.v2);
                const Normal3f n0 = xf.TransformNormal(ts.n0, inv),
                               n1 = xf.TransformNormal(ts.n1, inv),
                               n2 = xf.TransformNormal(ts.n2, inv);
                EmitTriTarget(st.out, st.activeObj, kNoMaterialOverride, v0, flip ? v2 : v1,
                              flip ? v1 : v2, n0, flip ? n2 : n1, flip ? n1 : n2, ts.uv0,
                              flip ? ts.uv2 : ts.uv1, flip ? ts.uv1 : ts.uv2, em, Vec3f(0.0f),
                              false, (tg.flags & kTriFlagAlphaMask) != 0u, hasEx ? &ve : nullptr);
            }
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

uint32_t ApplyShapeMaterialOverrides(PbrtLoaderState& st, const PbrtParams& p, uint32_t matId) {
    int32_t inId = -1, outId = -1;
    st.ResolveMediumIds(&inId, &outId);
    matId = st.ApplyMediumPairToMat(matId, inId, outId);

    if (p.Has("alpha") && matId < st.out->materials.size()) {
        const uint32_t nid = CloneMaterialWithProcedural(st.out, matId);
        int32_t procOp = -1;
        ApplyPbrtAlphaParam(p, st.texMap, st.texCache, st.out, &st.out->materials[nid], &procOp);
        if (procOp >= 0) {
            EnsureProceduralMaterialBinding(&st.out->proceduralBindings, nid)
                .channelNode[static_cast<size_t>(ProceduralChannel::kOpacity)] = procOp;
            st.out->materials[nid].flags |= kMatFlagProcedural;
        }
        matId = nid;
    }

    if (p.First({"normalmap", "bumpmap", "normalscale", "bumpscale"}) &&
        matId < st.out->materials.size()) {
        int32_t sB = -1, sN = -1, sPB = -1, sPN = -1;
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
            nm.normalTexId = sN;
            nm.flags = twoCh ? (nm.flags | kMatFlagNormalTwoChannel)
                             : (nm.flags & ~kMatFlagNormalTwoChannel);
            if (auto* pb = findB(nid))
                pb->channelNode[static_cast<size_t>(ProceduralChannel::kNormal)] = -1;
        }
        if (p.First({"normalscale", "bumpscale"})) nm.normalScale = nSc;
        if (sPB >= 0 || sPN >= 0) {
            auto& pb = EnsureProceduralMaterialBinding(&st.out->proceduralBindings, nid);
            if (sPB >= 0) {
                pb.channelNode[static_cast<size_t>(ProceduralChannel::kBump)] = sPB;
                pb.bumpStrength = p.Flt("bumpscale", pb.bumpStrength);
                nm.bumpTexId = -1;
            }
            if (sPN >= 0) {
                pb.channelNode[static_cast<size_t>(ProceduralChannel::kNormal)] = sPN;
                nm.normalTexId = -1;
                nm.flags &= ~kMatFlagNormalTwoChannel;
            }
            nm.flags |= kMatFlagProcedural;
        } else if (auto* pb = findB(nid)) {
            if (std::none_of(std::begin(pb->channelNode), std::end(pb->channelNode),
                             [](int32_t ch) { return ch >= 0; }))
                nm.flags &= ~kMatFlagProcedural;
        }
        if (auto dit = st.matDisplacements.find(matId); dit != st.matDisplacements.end())
            st.matDisplacements[nid] = dit->second;
        return st.shapeNormalCache[nk] = nid;
    }
    return matId;
}

void HandlePbrtShape(PbrtLoaderState& st, const fs::path& curDir, const std::vector<Token>& tokens,
                     size_t& pos) {
    const std::string stype = ToLower((pos < tokens.size()) ? tokens[pos++].text : "");
    const PbrtParams p = ParseParams(tokens, pos, curDir);
    const Mat4f &ctmS = st.state.CtmStart(), &ctmE = st.state.CtmEnd();
    const bool hasMot = st.state.HasMotion(),
               flipW = (ctmS.Determinant3x3() < 0.0f) ^ st.state.reverseOrientation;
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

    const size_t prevArea = st.out->areaLights.size(), prevTri = st.out->mesh.geom.size(),
                 prevObjTri = st.activeObj ? st.activeObj->mesh.geom.size() : 0u;
    HostTriangleMesh* dstMesh = st.activeObj ? &st.activeObj->mesh : &st.out->mesh;

    if (stype == "plymesh") {
        if (const std::string fname = p.Str("filename"); !fname.empty()) {
            const std::string res = ResolveAssetOrRaw(fname, curDir);
            if (!st.activeObj) {
                LoadPlyMesh(res, ctmS, matId, st.state.areaLightEmission, st.out,
                            st.state.reverseOrientation, st.state.reverseOrientation);
                if (st.state.areaLightDoubleSided)
                    for (size_t li = prevArea; li < st.out->areaLights.size(); ++li)
                        st.out->areaLights[li].SetDoubleSided(true);
            } else {
                SceneData tmp;
                tmp.materials = st.out->materials;
                tmp.materialExt = st.out->materialExt;
                if (LoadPlyMesh(res, ctmS, matId, Vec3f(0.0f), &tmp, st.state.reverseOrientation,
                                st.state.reverseOrientation)) {
                    const bool hasEx = (tmp.mesh.vertexExtra.size() >= tmp.mesh.geom.size());
                    for (size_t k = 0u; k < tmp.mesh.geom.size(); ++k) {
                        const TriGeom& tg = tmp.mesh.geom[k];
                        const TriShading& ts = tmp.mesh.shading[k];
                        EmitTriTarget(st.out, st.activeObj, emitObjMat, tg.v0, tg.v1, tg.v2, ts.n0,
                                      ts.n1, ts.n2, ts.uv0, ts.uv1, ts.uv2, matId,
                                      st.state.areaLightEmission, st.state.areaLightDoubleSided,
                                      alphaT || ((tg.flags & kTriFlagAlphaMask) != 0u),
                                      hasEx ? &tmp.mesh.vertexExtra[k] : nullptr);
                    }
                }
            }
            if (hasMot) {
                const size_t sT = st.activeObj ? prevObjTri : prevTri, eT = dstMesh->geom.size();
                if (eT > sT && std::fabs(ctmS.Determinant3x3()) > 1e-12f) {
                    AppendTriMotionRange(st.out, st.activeObj, sT, eT, ctmE * ctmS.Inverse());
                } else if (eT > sT) {
                    SceneData endTmp;
                    endTmp.materials = st.out->materials;
                    if (LoadPlyMesh(res, ctmE, matId, Vec3f(0.0f), &endTmp,
                                    st.state.reverseOrientation, st.state.reverseOrientation) &&
                        endTmp.mesh.geom.size() == (eT - sT)) {
                        for (size_t k = 0u; k < endTmp.mesh.geom.size(); ++k) {
                            const auto &sG = dstMesh->geom[sT + k], &eG = endTmp.mesh.geom[k];
                            const auto &sS = dstMesh->shading[sT + k], &eS = endTmp.mesh.shading[k];
                            PushTriMotionSample(st.out, st.activeObj, sT + k, eG.v0 - sG.v0,
                                                eG.v1 - sG.v1, eG.v2 - sG.v2, eS.n0 - sS.n0,
                                                eS.n1 - sS.n1, eS.n2 - sS.n2);
                        }
                    }
                }
            }
        }
    } else if (stype == "trianglemesh") {
        const ParamValue *pPv = p.Find("p"), *iPv = p.Find("indices");
        if (pPv && iPv) {
            const auto& P = pPv->floats;
            const auto& Idx = iPv->ints;
            const size_t numV = P.size() / 3u;
            const ParamValue* nPv = p.Find("n");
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
                        {nPv->floats[i * 3u], nPv->floats[i * 3u + 1u], nPv->floats[i * 3u + 2u]},
                        inv);
                    if (st.state.reverseOrientation) v[i] = -v[i];
                }
                return v;
            };
            const auto xPos = xfP(ctmS), xPosE = hasMot ? xfP(ctmE) : std::vector<Point3f>{};
            const auto xNorm = xfN(ctmS), xNormE = hasMot ? xfN(ctmE) : std::vector<Normal3f>{};
            std::vector<Vec2f> uvs(numV, Vec2f(0.0f));
            if (const ParamValue* uv = p.First({"uv", "st"}); uv && uv->floats.size() >= numV * 2u)
                for (size_t v = 0u; v < numV; ++v)
                    uvs[v] = {uv->floats[v * 2u], uv->floats[v * 2u + 1u]};
            std::vector<Vec4f> xTang;
            if (const ParamValue* sPv = p.Find("s"); sPv && sPv->floats.size() >= numV * 3u) {
                xTang.resize(numV);
                for (size_t v = 0u; v < numV; ++v) {
                    const Vec3f tv = SafeNormalize(
                        ctmS.TransformVector({sPv->floats[v * 3u], sPv->floats[v * 3u + 1u],
                                              sPv->floats[v * 3u + 2u]}),
                        {1, 0, 0});
                    xTang[v] = {tv.x, tv.y, tv.z, 1.0f};
                }
            }
            for (size_t t = 0u; t + 2u < Idx.size(); t += 3u) {
                int i0 = Idx[t], i1 = Idx[t + 1u], i2 = Idx[t + 2u];
                if (i0 < 0 || i1 < 0 || i2 < 0 || static_cast<size_t>(i0) >= numV ||
                    static_cast<size_t>(i1) >= numV || static_cast<size_t>(i2) >= numV)
                    continue;
                if (flipW) std::swap(i1, i2);
                const Point3f &v0 = xPos[i0], &v1 = xPos[i1], &v2 = xPos[i2];
                Normal3f flatN(0.0f);
                if (!ComputeTriangleGeomNormal(v0, v1, v2, &flatN)) continue;
                const Normal3f n0 = hasN ? xNorm[i0] : flatN, n1 = hasN ? xNorm[i1] : flatN,
                               n2 = hasN ? xNorm[i2] : flatN;
                const size_t prev = dstMesh->geom.size();
                TriVertexExtra ve{};
                if (!xTang.empty()) {
                    ve.tangent0 = xTang[i0];
                    ve.tangent1 = xTang[i1];
                    ve.tangent2 = xTang[i2];
                    ve.extraFlags = kTriExtraTangents;
                }
                EmitTriTarget(st.out, st.activeObj, emitObjMat, v0, v1, v2, n0, n1, n2, uvs[i0],
                              uvs[i1], uvs[i2], matId, st.state.areaLightEmission,
                              st.state.areaLightDoubleSided, alphaT,
                              !xTang.empty() ? &ve : nullptr);
                if (hasMot && dstMesh->geom.size() > prev) {
                    const Point3f &e0 = xPosE[i0], &e1 = xPosE[i1], &e2 = xPosE[i2];
                    Normal3f fE = flatN;
                    ComputeTriangleGeomNormal(e0, e1, e2, &fE);
                    PushTriMotionSample(st.out, st.activeObj, prev, e0 - v0, e1 - v1, e2 - v2,
                                        (hasN ? xNormE[i0] : fE) - n0,
                                        (hasN ? xNormE[i1] : fE) - n1,
                                        (hasN ? xNormE[i2] : fE) - n2);
                }
            }
        }
    } else if (stype == "loopsubdiv") {
        const ParamValue *pPv = p.Find("p"), *iPv = p.Find("indices");
        if (pPv && iPv) {
            const auto& P = pPv->floats;
            const auto& Idx = iPv->ints;
            const size_t numV = P.size() / 3u;
            HostPolyMesh poly;
            poly.positions.resize(numV);
            for (size_t v = 0u; v < numV; ++v)
                poly.positions[v] = {P[v * 3u], P[v * 3u + 1u], P[v * 3u + 2u]};
            const ParamValue *nPv = p.Find("n"), *uvPv = p.First({"uv", "st"});
            const bool hasN = nPv && nPv->floats.size() >= numV * 3u,
                       hasUv = uvPv && uvPv->floats.size() >= numV * 2u;
            for (size_t t = 0u; t + 2u < Idx.size(); t += 3u) {
                const int i0 = Idx[t], i1 = Idx[t + 1u], i2 = Idx[t + 2u];
                if (i0 < 0 || i1 < 0 || i2 < 0 || static_cast<size_t>(i0) >= numV ||
                    static_cast<size_t>(i1) >= numV || static_cast<size_t>(i2) >= numV)
                    continue;
                poly.faceVertexCounts.push_back(3u);
                poly.faceMatIds.push_back(matId);
                for (int vi : {i0, i1, i2}) {
                    const size_t vu = static_cast<size_t>(vi);
                    poly.faceVertexIndices.push_back(static_cast<uint32_t>(vi));
                    if (hasN)
                        poly.fvNormals.push_back(
                            SafeNormalize(Normal3f(nPv->floats[vu * 3u], nPv->floats[vu * 3u + 1u],
                                                   nPv->floats[vu * 3u + 2u]),
                                          Normal3f(0, 1, 0)));
                    if (hasUv)
                        poly.fvUvs.emplace_back(uvPv->floats[vu * 2u], uvPv->floats[vu * 2u + 1u]);
                }
            }
            if (const ParamValue* cr = p.First({"creases", "creaseindices"});
                cr && cr->ints.size() >= 2u) {
                const ParamValue* cw = p.First({"creaseweights", "creasessharpness", "sharpness"});
                for (size_t ei = 0u; ei < cr->ints.size() / 2u; ++ei) {
                    const int a = cr->ints[ei * 2u], b = cr->ints[ei * 2u + 1u];
                    if (a >= 0 && b >= 0 && static_cast<size_t>(a) < numV &&
                        static_cast<size_t>(b) < numV)
                        poly.creases.push_back(
                            {static_cast<uint32_t>(a), static_cast<uint32_t>(b),
                             (cw && ei < cw->floats.size()) ? cw->floats[ei] : 10.0f});
                }
            }
            if (const ParamValue* co = p.First({"corners", "cornerindices"})) {
                const ParamValue* cow = p.First({"cornerweights", "cornersharpness"});
                for (size_t ci = 0u; ci < co->ints.size(); ++ci)
                    if (const int vi = co->ints[ci]; vi >= 0 && static_cast<size_t>(vi) < numV)
                        poly.corners.push_back(
                            {static_cast<uint32_t>(vi),
                             (cow && ci < cow->floats.size()) ? cow->floats[ci] : 10.0f});
            }
            SubdivOptions opts;
            opts.scheme = SubdivScheme::kLoop;
            opts.levels = static_cast<uint32_t>(std::max(0, p.Int({"levels", "nlevels"}, 3)));
            opts.preserveHardEdges = hasN;
            const std::string bnd = ToLower(p.Str("boundary")),
                              fv = ToLower(p.Str({"fvarlinear", "fvarbound"}));
            for (const auto& [k, r] :
                 std::initializer_list<std::pair<const char*, SubdivBoundaryRule>>{
                     {"none", SubdivBoundaryRule::kNone},
                     {"edgeonly", SubdivBoundaryRule::kEdgeOnly},
                     {"edgeandcorner", SubdivBoundaryRule::kEdgeAndCorner}})
                if (bnd == k) opts.boundaryRule = r;
            for (const auto& [k, r] :
                 std::initializer_list<std::pair<const char*, FaceVaryingRule>>{
                     {"all", FaceVaryingRule::kAll},
                     {"corners", FaceVaryingRule::kCornersOnly},
                     {"cornersonly", FaceVaryingRule::kCornersOnly},
                     {"boundaries", FaceVaryingRule::kBoundaries},
                     {"none", FaceVaryingRule::kNone},
                     {"cornersplus1", FaceVaryingRule::kCornersPlus1}})
                if (fv == k) opts.fvRule = r;

            HostTriangleMesh tm =
                TriangulatePolyMesh(SubdivideLoopPolyMesh(poly, opts), opts.preserveHardEdges);
            HostTriangleMesh em;
            if (hasMot) {
                em = tm;
                TransformTriangleMeshInPlace(&em, ctmE, st.state.reverseOrientation);
            }
            TransformTriangleMeshInPlace(&tm, ctmS, st.state.reverseOrientation);
            const bool hasEx = (tm.vertexExtra.size() >= tm.geom.size());
            for (size_t k = 0u; k < tm.geom.size(); ++k) {
                const TriGeom& tg = tm.geom[k];
                const TriShading& ts = tm.shading[k];
                const size_t prev = dstMesh->geom.size();
                TriVertexExtra ex{};
                if (hasEx) {
                    ex = tm.vertexExtra[k];
                    if (flipW) SwapTriVertexExtraWinding(&ex);
                }
                EmitTriTarget(st.out, st.activeObj, emitObjMat, tg.v0, flipW ? tg.v2 : tg.v1,
                              flipW ? tg.v1 : tg.v2, ts.n0, flipW ? ts.n2 : ts.n1,
                              flipW ? ts.n1 : ts.n2, ts.uv0, flipW ? ts.uv2 : ts.uv1,
                              flipW ? ts.uv1 : ts.uv2, matId, st.state.areaLightEmission,
                              st.state.areaLightDoubleSided, alphaT, hasEx ? &ex : nullptr);
                if (hasMot && dstMesh->geom.size() > prev) {
                    const TriGeom& eg = em.geom[k];
                    const TriShading& es = em.shading[k];
                    PushTriMotionSample(st.out, st.activeObj, prev, eg.v0 - tg.v0,
                                        flipW ? (eg.v2 - tg.v2) : (eg.v1 - tg.v1),
                                        flipW ? (eg.v1 - tg.v1) : (eg.v2 - tg.v2), es.n0 - ts.n0,
                                        flipW ? (es.n2 - ts.n2) : (es.n1 - ts.n1),
                                        flipW ? (es.n1 - ts.n1) : (es.n2 - ts.n2));
                }
            }
        }
    } else if (stype == "curve") {
        const ParamValue *pPv = p.Find("p"), *wPv = p.Find("width"), *nPv = p.Find("n");
        const float w0 = p.Flt({"width0", "width"}, 0.02f), w1 = p.Flt({"width1", "width"}, 0.005f);
        const std::string bs = ToLower(p.Str("basis", "bezier")),
                          ts = ToLower(p.Str("type", "cylinder"));
        const CurveBasis basis = (bs == "bspline") ? CurveBasis::kBSpline
                                                   : ((bs == "catmullrom" || bs == "catmull-rom")
                                                          ? CurveBasis::kCatmullRom
                                                          : CurveBasis::kBezier);
        const CurveType ctype =
            (ts == "flat") ? CurveType::kFlat
                           : ((ts == "ribbon") ? CurveType::kRibbon : CurveType::kCylinder);
        const bool hasRN = (ctype == CurveType::kRibbon && nPv && nPv->floats.size() >= 6u);
        if (pPv && pPv->floats.size() >= 12u) {
            const auto& P = pPv->floats;
            const size_t numPts = P.size() / 3u, stride = (basis == CurveBasis::kBezier) ? 9u : 3u,
                         nSegs = (P.size() - 12u) / stride + 1u;
            for (size_t seg = 0u; seg < nSegs; ++seg) {
                const size_t k = seg * stride;
                if (k + 11u >= P.size()) break;
                GpuCurve cv{};
                cv.p0 = {P[k], P[k + 1u], P[k + 2u]};
                cv.p1 = {P[k + 3u], P[k + 4u], P[k + 5u]};
                cv.p2 = {P[k + 6u], P[k + 7u], P[k + 8u]};
                cv.p3 = {P[k + 9u], P[k + 10u], P[k + 11u]};
                if (wPv && wPv->floats.size() >= nSegs + 1u && !p.Has("width0") &&
                    !p.Has("width1")) {
                    cv.w0 = wPv->floats[seg];
                    cv.w1 = wPv->floats[seg + 1u];
                } else {
                    cv.w0 = Lerp(static_cast<float>(seg) / nSegs, w0, w1);
                    cv.w1 = Lerp(static_cast<float>(seg + 1u) / nSegs, w0, w1);
                }
                cv.matId = matId;
                cv.flags = PackCurveFlags(basis, ctype, false, true);
                GpuCurveExt ext{};
                ext.n0 = ext.n1 = {0, 1, 0};
                if (hasRN) {
                    const auto& N = nPv->floats;
                    const size_t nc = N.size() / 3u;
                    size_t i0 = std::min(seg, nc - 1u), i1 = std::min(seg + 1u, nc - 1u);
                    if (nc == numPts && numPts > nSegs + 1u) {
                        i0 = std::min(basis == CurveBasis::kBezier ? seg * 3u : seg + 1u, nc - 1u);
                        i1 = std::min(basis == CurveBasis::kBezier ? seg * 3u + 3u : seg + 2u,
                                      nc - 1u);
                    } else if (nc == 2u * nSegs && nSegs > 1u) {
                        i0 = seg * 2u;
                        i1 = seg * 2u + 1u;
                    }
                    ext.n0 = SafeNormalize(Normal3f(N[i0 * 3u], N[i0 * 3u + 1u], N[i0 * 3u + 2u]));
                    ext.n1 = SafeNormalize(Normal3f(N[i1 * 3u], N[i1 * 3u + 1u], N[i1 * 3u + 2u]));
                }
                st.EmitExtraCurve(cv, ext, ctmS, ctmE, hasMot);
            }
        }
    } else if (stype == "sphere" || stype == "cylinder" || stype == "cone" ||
               stype == "paraboloid" || stype == "disk") {
        const float r = p.Flt("radius", 1.0f), phiDeg = p.Flt("phimax", 360.0f);
        AnalyticPrimType apT = AnalyticPrimType::kPartialSphere;
        float p0 = r, p1 = 0.0f, p2 = 0.0f, p3 = Radians(phiDeg), tA = 0.0f, tB = 0.0f;
        if (stype == "sphere") {
            p1 = tA = p.Flt("zmin", -r);
            p2 = tB = p.Flt("zmax", r);
        } else if (stype == "cylinder") {
            apT = AnalyticPrimType::kCylinder;
            p1 = tA = p.Flt("zmin", -1.0f);
            p2 = tB = p.Flt("zmax", 1.0f);
        } else if (stype == "cone") {
            apT = AnalyticPrimType::kCone;
            p1 = tA = p.Flt("height", 1.0f);
            p2 = Radians(phiDeg);
            p3 = 0.0f;
        } else if (stype == "paraboloid") {
            apT = AnalyticPrimType::kParaboloid;
            p1 = tA = p.Flt("zmin", 0.0f);
            p2 = tB = p.Flt("zmax", 1.0f);
        } else {
            apT = AnalyticPrimType::kDisk;
            p0 = tA = p.Flt("height", 0.0f);
            p1 = r;
            p2 = tB = p.Flt("innerradius", 0.0f);
        }
        if (!isEmit && !sDisp.desc.valid) {
            float uni = 1.0f;
            const bool partial = (stype == "sphere") &&
                                 (p1 > -r + 1e-5f || p2 < r - 1e-5f || phiDeg < 360.0f - 1e-3f);
            if (stype == "sphere" && !partial && !st.state.reverseOrientation && !hasMot &&
                TryExtractUniformPositiveSphereScale(ctmS, &uni)) {
                GpuSpherePrim sp{};
                sp.radius = r;
                sp.matId = matId;
                st.EmitExtraSphereOrAnalytic(true, sp, GpuAnalyticPrim{}, ctmS, ctmE, false, false);
            } else {
                GpuAnalyticPrim ap{};
                ap.type = static_cast<uint32_t>(apT);
                ap.matId = matId;
                ap.flags = st.state.reverseOrientation ? kAnalyticFlagReverseOrientation : 0u;
                ap.p0 = p0;
                ap.p1 = p1;
                ap.p2 = p2;
                ap.p3 = p3;
                st.EmitExtraSphereOrAnalytic(false, GpuSpherePrim{}, ap, ctmS, ctmE,
                                             st.state.reverseOrientation, hasMot);
            }
        } else {
            TessellatePbrtSurface(ctmS, flipW, st.state.reverseOrientation, apT, r, tA, tB, phiDeg,
                                  matId, st.state.areaLightEmission, st.state.areaLightDoubleSided,
                                  alphaT, st.out, st.activeObj, emitObjMat);
            if (hasMot && std::fabs(ctmS.Determinant3x3()) > 1e-12f)
                AppendTriMotionRange(st.out, st.activeObj, st.activeObj ? prevObjTri : prevTri,
                                     dstMesh->geom.size(), ctmE * ctmS.Inverse());
        }
    }

    if (sDisp.desc.valid) {
        auto runDisp = [&](auto&& sceneFn, auto&& sliceFn) {
            if (!st.activeObj && st.out->mesh.geom.size() > prevTri) {
                sceneFn();
            } else if (st.activeObj && st.activeObj->mesh.geom.size() > prevObjTri) {
                HostTriangleMesh& om = st.activeObj->mesh;
                const size_t n = om.geom.size() - prevObjTri;
                HostTriangleMesh sl;
                sl.geom.assign(om.geom.begin() + static_cast<std::ptrdiff_t>(prevObjTri),
                               om.geom.end());
                sl.shading.assign(om.shading.begin() + static_cast<std::ptrdiff_t>(prevObjTri),
                                  om.shading.end());
                sliceFn(&sl);
                for (size_t k = 0u; k < n; ++k) {
                    om.geom[prevObjTri + k] = sl.geom[k];
                    om.shading[prevObjTri + k] = sl.shading[k];
                }
            }
        };
        const DisplacementOptions dOpts = ToDisplacementOptions(sDisp.desc, true);
        HostTexture dTex;
        if (!sDisp.texRef.empty() && st.texMap.count(sDisp.texRef) &&
            st.texMap.at(sDisp.texRef).NeedsProcNode()) {
            auto& pb = EnsureProceduralMaterialBinding(&st.out->proceduralBindings, matId);
            pb.channelNode[static_cast<size_t>(ProceduralChannel::kDisplacement)] =
                EnsurePbrtProcNode(st.texMap.at(sDisp.texRef), curDir, st.texCache, st.out);
            if (matId < st.out->materials.size())
                st.out->materials[matId].flags |= kMatFlagProcedural;
            runDisp(
                [&]() { DisplaceSceneMeshSliceProcedural(st.out, prevTri, matId, dOpts); },
                [&](HostTriangleMesh* sl) { DisplaceMeshProcedural(sl, *st.out, dOpts, matId); });
            pb.displacementApplied = true;
        } else if (ResolvePbrtDisplacementTexture(sDisp, st.texMap, st.texCache, st.out, curDir,
                                                  &dTex)) {
            runDisp(
                [&]() { DisplaceSceneMeshSlice(st.out, prevTri, dTex, dOpts); },
                [&](HostTriangleMesh* sl) { DisplaceMesh(sl, dTex, dOpts, &st.out->textures); });
        }
    }

    if (!st.activeObj && st.out->areaLights.size() > prevArea) {
        if (st.state.hasAreaLightPower) {
            double totA = 0.0;
            for (size_t li = prevArea; li < st.out->areaLights.size(); ++li)
                totA += static_cast<double>(st.out->areaLights[li].area);
            if (totA > 1e-12) {
                const float side = st.state.areaLightDoubleSided ? 2.0f : 1.0f;
                const float sRad =
                    st.state.areaLightPower / (kPi * side * static_cast<float>(totA));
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
            const float x = ReadTokenFloat(tokens, pos), y = ReadTokenFloat(tokens, pos),
                        z = ReadTokenFloat(tokens, pos);
            st.ApplyTransform(
                cmd == "Translate" ? Mat4f::Translate({x, y, z}) : Mat4f::Scale({x, y, z}), false);
        } else if (cmd == "Rotate") {
            const float a = ReadTokenFloat(tokens, pos), x = ReadTokenFloat(tokens, pos),
                        y = ReadTokenFloat(tokens, pos), z = ReadTokenFloat(tokens, pos);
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
    return out->HasRenderableContent();
}

} // namespace pbrt
