#include "scene/loaders/pbrt_loader.hpp"

#include "camera/lens_presets.hpp"
#include "core/transform.hpp"
#include "lights/ies_loader.hpp"
#include "materials/microfacet.cuh"
#include "media/volume_grid.hpp"
#include "scene/loaders/ply_loader.hpp"
#include "scene/scene_geometry.hpp"
#include "scene/subdiv_displace.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pbrt {

namespace {

struct Token {
    enum class Kind : uint8_t { kWord, kString, kLBracket, kRBracket };
    Kind kind = Kind::kWord;
    std::string text;
};

std::string ToLower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool TokenizeFile(const std::filesystem::path& filePath, std::vector<Token>& outTokens) {
    std::ifstream ifs(filePath);
    if (!ifs) {
        std::fprintf(stderr, "[PBRT] Failed to open %s\n", filePath.string().c_str());
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string src = ss.str();

    size_t i = 0;
    const size_t n = src.size();
    while (i < n) {
        char c = src[i];
        if (std::isspace(static_cast<unsigned char>(c)) != 0) {
            ++i;
            continue;
        }
        if (c == '#') {
            while (i < n && src[i] != '\n')
                ++i;
            continue;
        }
        if (c == '[') {
            outTokens.push_back({Token::Kind::kLBracket, "["});
            ++i;
            continue;
        }
        if (c == ']') {
            outTokens.push_back({Token::Kind::kRBracket, "]"});
            ++i;
            continue;
        }
        if (c == '"') {
            ++i;
            std::string val;
            while (i < n && src[i] != '"') {
                if (src[i] == '\\' && i + 1 < n) {
                    ++i;
                }
                val.push_back(src[i++]);
            }
            if (i < n && src[i] == '"') ++i;
            outTokens.push_back({Token::Kind::kString, val});
            continue;
        }
        std::string word;
        while (i < n && std::isspace(static_cast<unsigned char>(src[i])) == 0 && src[i] != '[' &&
               src[i] != ']' && src[i] != '"' && src[i] != '#') {
            word.push_back(src[i++]);
        }
        outTokens.push_back({Token::Kind::kWord, word});
    }
    return true;
}

// ---------------------------------------------------------------------------
// CIE 1931 2-deg Color Matching + D65 Illuminant + Blackbody / SPD Conversion
// ---------------------------------------------------------------------------
constexpr size_t kCieSamples = 41; // 380 nm .. 780 nm, 10 nm step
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
    constexpr double kH = 6.62606957e-34;
    constexpr double kC = 299792458.0;
    constexpr double kB = 1.3806488e-23;
    const double c1 = 2.0 * kH * kC * kC;
    const double c2 = (kH * kC) / kB;
    const double lambdaMax = 2.8977721e-3 / static_cast<double>(tempK);
    const double peakRadiance =
        c1 / (std::pow(lambdaMax, 5.0) * (std::exp(c2 / (lambdaMax * tempK)) - 1.0));

    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double sumY = 0.0;
    for (size_t i = 0; i < kCieSamples; ++i) {
        double lambdaM =
            static_cast<double>(kCieLambdaMin + static_cast<float>(i) * kCieLambdaStep) * 1e-9;
        double rad = c1 / (std::pow(lambdaM, 5.0) * (std::exp(c2 / (lambdaM * tempK)) - 1.0));
        double normRad = (peakRadiance > 0.0) ? (rad / peakRadiance) : 0.0;
        x += normRad * static_cast<double>(kCieX[i]);
        y += normRad * static_cast<double>(kCieY[i]);
        z += normRad * static_cast<double>(kCieZ[i]);
        sumY += static_cast<double>(kCieY[i]);
    }
    Vec3f xyz(static_cast<float>(x / sumY), static_cast<float>(y / sumY),
              static_cast<float>(z / sumY));
    return Max(Vec3f(0.0f), XYZToLinearRGB(xyz)) * scale;
}

float EvalPiecewiseSPD(const std::vector<std::pair<float, float>>& samples, float lambda) {
    if (samples.empty()) return 0.0f;
    if (lambda <= samples.front().first) return samples.front().second;
    if (lambda >= samples.back().first) return samples.back().second;
    auto it =
        std::upper_bound(samples.begin(), samples.end(), lambda,
                         [](float val, const std::pair<float, float>& p) { return val < p.first; });
    size_t hi = static_cast<size_t>(it - samples.begin());
    size_t lo = hi - 1;
    float denom = samples[hi].first - samples[lo].first;
    float t = (denom > 1e-6f) ? ((lambda - samples[lo].first) / denom) : 0.0f;
    return Lerp(t, samples[lo].second, samples[hi].second);
}

Vec3f SampledSpectrumToLinearRGB(const std::vector<float>& pairs) {
    if (pairs.size() < 2) return Vec3f(0.0f);
    std::vector<std::pair<float, float>> pts;
    pts.reserve(pairs.size() / 2);
    for (size_t i = 0; i + 1 < pairs.size(); i += 2) {
        pts.emplace_back(pairs[i], pairs[i + 1]);
    }
    std::sort(pts.begin(), pts.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    double sumX = 0.0;
    double sumY = 0.0;
    double sumZ = 0.0;
    double refX = 0.0;
    double refY = 0.0;
    double refZ = 0.0;
    for (size_t i = 0; i < kCieSamples; ++i) {
        float lam = kCieLambdaMin + static_cast<float>(i) * kCieLambdaStep;
        double val = static_cast<double>(EvalPiecewiseSPD(pts, lam));
        double wX = static_cast<double>(kCieX[i]) * static_cast<double>(kD65[i]);
        double wY = static_cast<double>(kCieY[i]) * static_cast<double>(kD65[i]);
        double wZ = static_cast<double>(kCieZ[i]) * static_cast<double>(kD65[i]);
        sumX += val * wX;
        sumY += val * wY;
        sumZ += val * wZ;
        refX += wX;
        refY += wY;
        refZ += wZ;
    }
    // Normalize so a flat 1.0 SPD maps to D65 white (X=0.95047, Y=1.0, Z=1.08883) -> (1, 1, 1)
    Vec3f xyz(static_cast<float>((sumX / refX) * 0.95047), static_cast<float>(sumY / refY),
              static_cast<float>((sumZ / refZ) * 1.08883));
    return Max(Vec3f(0.0f), XYZToLinearRGB(xyz));
}

bool LoadSpdFileToLinearRGB(const std::filesystem::path& path, Vec3f* outRgb) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::vector<float> pairs;
    std::string line;
    while (std::getline(ifs, line)) {
        size_t hashPos = line.find('#');
        if (hashPos != std::string::npos) line.resize(hashPos);
        std::istringstream iss(line);
        float v = 0.0f;
        while (iss >> v) {
            pairs.push_back(v);
        }
    }
    if (pairs.size() < 2) return false;
    *outRgb = SampledSpectrumToLinearRGB(pairs);
    return true;
}

// ---------------------------------------------------------------------------
// Parameter Parsing
// ---------------------------------------------------------------------------
struct ParamValue {
    std::string type;
    std::vector<float> floats;
    std::vector<int> ints;
    std::vector<std::string> strings;
};

using ParamMap = std::unordered_map<std::string, ParamValue>;

bool IsDirective(const Token& t) {
    if (t.kind != Token::Kind::kWord) return false;
    if (t.text.empty()) return false;
    return std::isalpha(static_cast<unsigned char>(t.text[0])) != 0;
}

ParamMap ParseParams(const std::vector<Token>& tokens, size_t& pos) {
    ParamMap params;
    while (pos < tokens.size() && tokens[pos].kind == Token::Kind::kString) {
        std::string fullKey = tokens[pos++].text;
        std::istringstream kss(fullKey);
        std::string pType;
        std::string pName;
        kss >> pType >> pName;
        if (pName.empty()) {
            pName = pType;
            pType = "string";
        }
        pType = ToLower(pType);

        ParamValue pv;
        pv.type = pType;

        auto readSingleOrList = [&](std::vector<Token>& vals) {
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kLBracket) {
                ++pos;
                while (pos < tokens.size() && tokens[pos].kind != Token::Kind::kRBracket) {
                    vals.push_back(tokens[pos++]);
                }
                if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kRBracket) ++pos;
            } else if (pos < tokens.size()) {
                vals.push_back(tokens[pos++]);
            }
        };

        std::vector<Token> rawVals;
        readSingleOrList(rawVals);

        for (const Token& rv : rawVals) {
            if (pType == "string" || pType == "texture" || pType == "bool") {
                pv.strings.push_back(rv.text);
            } else if (pType == "integer") {
                try {
                    pv.ints.push_back(std::stoi(rv.text));
                } catch (...) {
                    pv.ints.push_back(0);
                }
            } else {
                try {
                    pv.floats.push_back(std::stof(rv.text));
                } catch (...) {
                    pv.strings.push_back(rv.text);
                }
            }
        }
        params[pName] = std::move(pv);
    }
    return params;
}

float GetFloat(const ParamMap& p, const std::string& k, float def = 0.0f) {
    auto it = p.find(k);
    if (it != p.end() && !it->second.floats.empty()) return it->second.floats[0];
    if (it != p.end() && !it->second.ints.empty()) return static_cast<float>(it->second.ints[0]);
    return def;
}

int GetInt(const ParamMap& p, const std::string& k, int def = 0) {
    auto it = p.find(k);
    if (it != p.end() && !it->second.ints.empty()) return it->second.ints[0];
    if (it != p.end() && !it->second.floats.empty()) return static_cast<int>(it->second.floats[0]);
    return def;
}

bool GetBool(const ParamMap& p, const std::string& k, bool def = false) {
    auto it = p.find(k);
    if (it == p.end()) return def;
    if (!it->second.strings.empty()) {
        std::string s = ToLower(it->second.strings[0]);
        if (s == "true" || s == "1" || s == "yes") return true;
        if (s == "false" || s == "0" || s == "no") return false;
    }
    if (!it->second.ints.empty()) return it->second.ints[0] != 0;
    if (!it->second.floats.empty()) return it->second.floats[0] != 0.0f;
    return def;
}

int32_t RegisterSpectralCurvePairs(SceneData* out, const std::vector<float>& pairs, float scale) {
    if (out == nullptr || pairs.size() < 2u) return -1;
    std::vector<std::pair<float, float>> pts;
    pts.reserve(pairs.size() / 2u);
    for (size_t i = 0u; i + 1u < pairs.size(); i += 2u) {
        pts.emplace_back(pairs[i], fmaxf(0.0f, pairs[i + 1u]) * scale);
    }
    std::sort(pts.begin(), pts.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    GpuSpectralCurve curve{};
    curve.type = static_cast<uint32_t>(SpectralCurveType::kTabulated);
    curve.offset = static_cast<uint32_t>(out->spdSamples.size());
    curve.count = static_cast<uint32_t>(pts.size());
    for (const auto& pt : pts) {
        out->spdSamples.push_back(make_float2(pt.first, pt.second));
    }
    int32_t id = static_cast<int32_t>(out->spectralCurves.size());
    out->spectralCurves.push_back(curve);
    return id;
}

int32_t RegisterBlackbodySpd(SceneData* out, float tempK, float scale) {
    if (out == nullptr || tempK <= 1.0f) return -1;
    GpuSpectralCurve curve{};
    curve.type = static_cast<uint32_t>(SpectralCurveType::kBlackbody);
    curve.offset = static_cast<uint32_t>(out->spdSamples.size());
    curve.count = 1u;
    curve.param0 = tempK;
    out->spdSamples.push_back(make_float2(scale, 0.0f));
    int32_t id = static_cast<int32_t>(out->spectralCurves.size());
    out->spectralCurves.push_back(curve);
    return id;
}

int32_t RegisterSellmeierSpd(SceneData* out, const std::vector<float>& bc) {
    if (out == nullptr || bc.size() < 6u) return -1;
    GpuSpectralCurve curve{};
    curve.type = static_cast<uint32_t>(SpectralCurveType::kSellmeier);
    curve.offset = static_cast<uint32_t>(out->spdSamples.size());
    curve.count = 3u;
    out->spdSamples.push_back(make_float2(bc[0], bc[1]));
    out->spdSamples.push_back(make_float2(bc[2], bc[3]));
    out->spdSamples.push_back(make_float2(bc[4], bc[5]));
    int32_t id = static_cast<int32_t>(out->spectralCurves.size());
    out->spectralCurves.push_back(curve);
    return id;
}

int32_t TryRegisterParamSpd(const ParamMap& p, const std::string& k,
                            const std::filesystem::path& baseDir, SceneData* out,
                            float extraScale = 1.0f) {
    if (out == nullptr) return -1;
    auto it = p.find(k);
    if (it == p.end()) return -1;
    const ParamValue& pv = it->second;
    if (pv.type == "blackbody" && !pv.floats.empty()) {
        float sc = (pv.floats.size() >= 2u ? pv.floats[1] : 1.0f) * extraScale;
        return RegisterBlackbodySpd(out, pv.floats[0], sc);
    }
    if (pv.type == "spectrum") {
        if (!pv.strings.empty()) {
            std::ifstream ifs(baseDir / pv.strings[0]);
            std::vector<float> vals;
            if (ifs) {
                std::string line;
                while (std::getline(ifs, line)) {
                    size_t hp = line.find('#');
                    if (hp != std::string::npos) line.resize(hp);
                    std::istringstream iss(line);
                    float v = 0.0f;
                    while (iss >> v)
                        vals.push_back(v);
                }
            } else {
                std::istringstream iss(pv.strings[0]);
                float v = 0.0f;
                while (iss >> v)
                    vals.push_back(v);
            }
            if (vals.size() >= 2u && (vals.size() % 2u == 0u)) {
                return RegisterSpectralCurvePairs(out, vals, extraScale);
            }
        }
        if (pv.floats.size() >= 2u && (pv.floats.size() % 2u == 0u) && (pv.floats.size() != 3u) &&
            pv.floats[0] > 100.0f) {
            return RegisterSpectralCurvePairs(out, pv.floats, extraScale);
        }
    }
    return -1;
}

Vec3f GetSpectrum(const ParamMap& p, const std::string& k, const std::filesystem::path& baseDir,
                  const Vec3f& def = Vec3f(0.0f)) {
    auto it = p.find(k);
    if (it == p.end()) return def;
    const ParamValue& pv = it->second;

    if (pv.type == "xyz" && pv.floats.size() >= 3) {
        return Max(Vec3f(0.0f), XYZToLinearRGB({pv.floats[0], pv.floats[1], pv.floats[2]}));
    }
    if (pv.type == "blackbody" && !pv.floats.empty()) {
        float tempK = pv.floats[0];
        float scale = (pv.floats.size() >= 2) ? pv.floats[1] : 1.0f;
        return BlackbodyToLinearRGB(tempK, scale);
    }
    if (pv.type == "spectrum") {
        if (!pv.strings.empty()) {
            Vec3f rgb(0.0f);
            if (LoadSpdFileToLinearRGB(baseDir / pv.strings[0], &rgb)) {
                return rgb;
            }
            // Fallback: inline space-separated wavelength/value string
            std::istringstream iss(pv.strings[0]);
            std::vector<float> inlineVals;
            float v = 0.0f;
            while (iss >> v)
                inlineVals.push_back(v);
            if (inlineVals.size() >= 2 && (inlineVals.size() % 2 == 0)) {
                return SampledSpectrumToLinearRGB(inlineVals);
            }
        }
        if (pv.floats.size() >= 2 && (pv.floats.size() % 2 == 0) && (pv.floats.size() != 3) &&
            pv.floats[0] > 100.0f) {
            return SampledSpectrumToLinearRGB(pv.floats);
        }
    }
    if (pv.floats.size() >= 3) {
        return {pv.floats[0], pv.floats[1], pv.floats[2]};
    }
    if (pv.floats.size() == 1) {
        return Vec3f(pv.floats[0]);
    }
    return def;
}

std::string GetString(const ParamMap& p, const std::string& k, const std::string& def = "") {
    auto it = p.find(k);
    if (it != p.end() && !it->second.strings.empty()) return it->second.strings[0];
    return def;
}

std::string GetTextureRef(const ParamMap& p, const std::string& k) {
    auto it = p.find(k);
    if (it != p.end() && it->second.type == "texture" && !it->second.strings.empty()) {
        return it->second.strings[0];
    }
    return "";
}

// ---------------------------------------------------------------------------
// Camera & Transform Helpers
// ---------------------------------------------------------------------------
float Determinant3x3(const Mat4f& m) {
    return m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1)) -
           m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0)) +
           m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0));
}

Mat4f MakeLookAtWorldToCam(const Point3f& eye, const Point3f& look, const Vec3f& upIn) {
    Vec3f fwd = Normalize(look - eye);
    if (LengthSquared(fwd) < 1e-12f) fwd = Vec3f(0.0f, 0.0f, -1.0f);
    Vec3f upRef = (LengthSquared(upIn) > 1e-12f) ? Normalize(upIn) : Vec3f(0.0f, 1.0f, 0.0f);
    Vec3f r = Cross(fwd, upRef);
    if (LengthSquared(r) < 1e-8f) {
        Vec3f fallback =
            (std::fabs(fwd.y) > 0.9f) ? Vec3f(0.0f, 0.0f, -1.0f) : Vec3f(0.0f, 1.0f, 0.0f);
        r = Cross(fwd, fallback);
    }
    Vec3f right = Normalize(r);
    Vec3f up = Normalize(Cross(right, fwd));

    Mat4f camToWorld;
    camToWorld(0, 0) = right.x;
    camToWorld(1, 0) = right.y;
    camToWorld(2, 0) = right.z;
    camToWorld(0, 1) = up.x;
    camToWorld(1, 1) = up.y;
    camToWorld(2, 1) = up.z;
    camToWorld(0, 2) = fwd.x;
    camToWorld(1, 2) = fwd.y;
    camToWorld(2, 2) = fwd.z;
    camToWorld(0, 3) = eye.x;
    camToWorld(1, 3) = eye.y;
    camToWorld(2, 3) = eye.z;
    return camToWorld.Inverse();
}

void ExtractCameraFromWorldToCam(const Mat4f& worldToCam, CameraParams* cam) {
    Mat4f camToWorld = worldToCam.Inverse();
    Point3f pos = camToWorld.TransformPoint(Point3f(0.0f, 0.0f, 0.0f));
    Vec3f right = Normalize(camToWorld.TransformVector(Vec3f(1.0f, 0.0f, 0.0f)));
    Vec3f up = Normalize(camToWorld.TransformVector(Vec3f(0.0f, 1.0f, 0.0f)));
    Vec3f fwd = Normalize(camToWorld.TransformVector(Vec3f(0.0f, 0.0f, 1.0f)));
    cam->position = pos;
    cam->lookAt = pos + fwd;
    cam->up = up;
    cam->flipX = (Dot(Cross(fwd, up), right) < 0.0f);
}

// ---------------------------------------------------------------------------
// Host Texture Graph
// ---------------------------------------------------------------------------
struct PbrtTexture {
    bool isFloat = false;
    bool hasImage = false;
    HostTexture image;
    Vec3f constColor{1.0f};
    float constFloat = 1.0f;
    int32_t uploadedId = -1;
};

using PbrtTexMap = std::unordered_map<std::string, PbrtTexture>;

Vec4f SampleHostTexture(const HostTexture& tex, float u, float v) {
    if (!tex.Valid()) {
        return {1.0f, 1.0f, 1.0f, 1.0f};
    }
    auto applyWrap = [&](float coord, bool* outBorder) -> float {
        if (tex.wrap == TextureWrap::kClamp) {
            return Clamp(coord, 0.0f, 0.999999f);
        }
        if (tex.wrap == TextureWrap::kBlack) {
            if (coord < 0.0f || coord >= 1.0f) {
                *outBorder = true;
                return 0.0f;
            }
            return coord;
        }
        float frac = coord - std::floor(coord);
        return (frac < 0.0f) ? (frac + 1.0f) : frac;
    };

    bool border = false;
    float uu = applyWrap(u, &border);
    float vv = applyWrap(v, &border);
    if (border) return {0.0f, 0.0f, 0.0f, 0.0f};

    float fx = uu * static_cast<float>(tex.width) - 0.5f;
    float fy = vv * static_cast<float>(tex.height) - 0.5f;
    int x0 = static_cast<int>(std::floor(fx));
    int y0 = static_cast<int>(std::floor(fy));
    float tx = fx - static_cast<float>(x0);
    float ty = fy - static_cast<float>(y0);

    auto fetch = [&](int ix, int iy) -> Vec4f {
        if (tex.wrap == TextureWrap::kBlack) {
            if (ix < 0 || ix >= static_cast<int>(tex.width) || iy < 0 ||
                iy >= static_cast<int>(tex.height)) {
                return {0.0f, 0.0f, 0.0f, 0.0f};
            }
        } else if (tex.wrap == TextureWrap::kClamp) {
            ix = std::clamp(ix, 0, static_cast<int>(tex.width) - 1);
            iy = std::clamp(iy, 0, static_cast<int>(tex.height) - 1);
        } else {
            int w = static_cast<int>(tex.width);
            int h = static_cast<int>(tex.height);
            ix = ((ix % w) + w) % w;
            iy = ((iy % h) + h) % h;
        }
        return tex.FetchLinearTexel(static_cast<uint32_t>(ix), static_cast<uint32_t>(iy));
    };

    Vec4f c00 = fetch(x0, y0);
    Vec4f c10 = fetch(x0 + 1, y0);
    Vec4f c01 = fetch(x0, y0 + 1);
    Vec4f c11 = fetch(x0 + 1, y0 + 1);

    auto lerp4 = [](float t, const Vec4f& a, const Vec4f& b) -> Vec4f {
        return {Lerp(t, a.x, b.x), Lerp(t, a.y, b.y), Lerp(t, a.z, b.z), Lerp(t, a.w, b.w)};
    };
    return lerp4(ty, lerp4(tx, c00, c10), lerp4(tx, c01, c11));
}

Vec3f EvalPbrtTexColor(const PbrtTexture& t, float u, float v) {
    if (!t.hasImage) return t.constColor;
    Vec4f c = SampleHostTexture(t.image, u, v);
    return {c.x, c.y, c.z};
}

float EvalPbrtTexFloat(const PbrtTexture& t, float u, float v) {
    if (!t.hasImage) return t.constFloat;
    Vec4f c = SampleHostTexture(t.image, u, v);
    return t.isFloat ? c.x : Luminance({c.x, c.y, c.z});
}

PbrtTexture MakeConstColorTex(const Vec3f& c) {
    PbrtTexture t;
    t.constColor = c;
    t.constFloat = Luminance(c);
    return t;
}

PbrtTexture MakeConstFloatTex(float f) {
    PbrtTexture t;
    t.isFloat = true;
    t.constColor = Vec3f(f);
    t.constFloat = f;
    return t;
}

int32_t UploadPbrtTexture(const std::string& texName, PbrtTexMap& texMap, SceneData* out) {
    if (texName.empty()) return -1;
    auto it = texMap.find(texName);
    if (it == texMap.end() || !it->second.hasImage) return -1;
    if (it->second.uploadedId >= 0) return it->second.uploadedId;
    int32_t id = static_cast<int32_t>(out->textures.size());
    out->textures.push_back(it->second.image);
    it->second.uploadedId = id;
    return id;
}

PbrtTexture ResolveTexOrColor(const ParamMap& params, const std::string& key,
                              const PbrtTexMap& texMap, const std::filesystem::path& baseDir,
                              const Vec3f& def) {
    std::string tref = GetTextureRef(params, key);
    if (!tref.empty()) {
        auto it = texMap.find(tref);
        if (it != texMap.end()) return it->second;
    }
    return MakeConstColorTex(GetSpectrum(params, key, baseDir, def));
}

PbrtTexture ResolveTexOrFloat(const ParamMap& params, const std::string& key,
                              const PbrtTexMap& texMap, float def) {
    std::string tref = GetTextureRef(params, key);
    if (!tref.empty()) {
        auto it = texMap.find(tref);
        if (it != texMap.end()) return it->second;
    }
    return MakeConstFloatTex(GetFloat(params, key, def));
}

int32_t BakeRoughnessTexture(const PbrtTexture& uTex, const PbrtTexture& vTex, bool remap,
                             SceneData* out) {
    uint32_t w =
        std::max(uTex.hasImage ? uTex.image.width : 1u, vTex.hasImage ? vTex.image.width : 1u);
    uint32_t h =
        std::max(uTex.hasImage ? uTex.image.height : 1u, vTex.hasImage ? vTex.image.height : 1u);
    HostTexture baked;
    baked.width = w;
    baked.height = h;
    baked.wrap = uTex.hasImage ? uTex.image.wrap : vTex.image.wrap;
    baked.rgbaLinear.resize(static_cast<size_t>(w) * h * 4);

    auto toLinRough = [&](float r) -> float {
        float alpha = remap ? PbrtRoughnessToAlpha(r) : fmaxf(r, 1e-6f);
        return Clamp(sqrtf(fmaxf(alpha, 1e-6f)), 0.02f, 1.0f);
    };

    for (uint32_t y = 0; y < h; ++y) {
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
        for (uint32_t x = 0; x < w; ++x) {
            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            float ru = toLinRough(EvalPbrtTexFloat(uTex, u, v));
            float rv = toLinRough(EvalPbrtTexFloat(vTex, u, v));
            size_t idx = (static_cast<size_t>(y) * w + x) * 4;
            baked.rgbaLinear[idx + 0] = rv;
            baked.rgbaLinear[idx + 1] = ru;
            baked.rgbaLinear[idx + 2] = 1.0f;
            baked.rgbaLinear[idx + 3] = 1.0f;
        }
    }
    int32_t id = static_cast<int32_t>(out->textures.size());
    out->textures.push_back(std::move(baked));
    return id;
}

// ---------------------------------------------------------------------------
// Material Builder
// ---------------------------------------------------------------------------
float ConvertPbrtRoughness(float r, bool remap, bool allowZero) {
    if (allowZero && r <= 0.0f) return 0.0f;
    float alpha = remap ? PbrtRoughnessToAlpha(r) : fmaxf(r, 1e-6f);
    return Clamp(sqrtf(fmaxf(alpha, 1e-6f)), 0.005f, 1.0f);
}

uint32_t BuildPbrtMaterial(const std::string& matType, const ParamMap& params,
                           const std::filesystem::path& baseDir, PbrtTexMap& texMap,
                           const std::unordered_map<std::string, uint32_t>& namedMaterials,
                           SceneData* out) {
    std::string lower = ToLower(matType);

    auto resolveColor = [&](const std::string& key, const Vec3f& def, int32_t* texOut) -> Vec3f {
        std::string tref = GetTextureRef(params, key);
        if (!tref.empty()) {
            auto tit = texMap.find(tref);
            if (tit != texMap.end()) {
                if (tit->second.hasImage) {
                    if (texOut != nullptr) *texOut = UploadPbrtTexture(tref, texMap, out);
                    return Vec3f(1.0f);
                }
                return tit->second.constColor;
            }
        }
        return GetSpectrum(params, key, baseDir, def);
    };

    auto resolveRoughPair = [&](float defU, float defV, bool remap, bool allowZero, float* outU,
                                float* outV, int32_t* roughTexOut) {
        std::string uRef = GetTextureRef(params, "uroughness");
        std::string vRef = GetTextureRef(params, "vroughness");
        std::string rRef = GetTextureRef(params, "roughness");
        if (uRef.empty()) uRef = rRef;
        if (vRef.empty()) vRef = rRef;

        bool uHasImg = !uRef.empty() && texMap.count(uRef) > 0 && texMap.at(uRef).hasImage;
        bool vHasImg = !vRef.empty() && texMap.count(vRef) > 0 && texMap.at(vRef).hasImage;

        float uDef = GetFloat(params, "roughness", defU);
        float vDef = GetFloat(params, "roughness", defV);
        PbrtTexture uTex =
            ResolveTexOrFloat(params, "uroughness", texMap, GetFloat(params, "uroughness", uDef));
        PbrtTexture vTex =
            ResolveTexOrFloat(params, "vroughness", texMap, GetFloat(params, "vroughness", vDef));
        if (uRef == rRef && !rRef.empty()) {
            auto it = texMap.find(rRef);
            if (it != texMap.end()) uTex = it->second;
        }
        if (vRef == rRef && !rRef.empty()) {
            auto it = texMap.find(rRef);
            if (it != texMap.end()) vTex = it->second;
        }

        if (uHasImg || vHasImg) {
            *outU = 1.0f;
            *outV = 1.0f;
            if (roughTexOut != nullptr) {
                *roughTexOut = BakeRoughnessTexture(uTex, vTex, remap, out);
            }
        } else {
            *outU = ConvertPbrtRoughness(uTex.constFloat, remap, allowZero);
            *outV = ConvertPbrtRoughness(vTex.constFloat, remap, allowZero);
        }
    };

    int32_t albedoTex = -1;
    int32_t specTex = -1;
    int32_t roughTex = -1;
    int32_t bumpTex = -1;
    std::string bumpRef = GetTextureRef(params, "bumpmap");
    if (!bumpRef.empty()) {
        bumpTex = UploadPbrtTexture(bumpRef, texMap, out);
    }

    bool remapRoughness = GetBool(params, "remaproughness", true);
    GpuMaterial gm{};
    GpuMaterialSpectral matSpec{};
    GpuMaterialExt matExt{};
    InitDefaultMaterialExt(&matExt);
    bool hasMatExt = false;

    if (lower == "none" || lower == "interface" || lower.empty()) {
        uint32_t prio = static_cast<uint32_t>(std::max(0, GetInt(params, "priority", 10)));
        gm = MakeInterfaceMaterial(prio);
    } else if (lower == "mirror") {
        Vec3f kr = resolveColor("Kr", Vec3f(0.9f), &specTex);
        gm = MakeMirrorMaterial(kr);
        albedoTex = specTex;
        if (specTex < 0) matSpec.albedoSpdId = TryRegisterParamSpd(params, "Kr", baseDir, out);
    } else if (lower == "glass" || lower == "dielectric") {
        Vec3f kr = resolveColor("Kr", Vec3f(1.0f), &specTex);
        Vec3f kt = resolveColor("Kt", Vec3f(1.0f), &albedoTex);
        float eta = GetFloat(params, "eta", GetFloat(params, "index", 1.5f));
        float rU = 0.0f;
        float rV = 0.0f;
        resolveRoughPair(0.0f, 0.0f, remapRoughness, true, &rU, &rV, &roughTex);
        gm = MakeGlassMaterial(kr, kt, eta, rU, rV);
        gm.dispersionAbbe =
            fmaxf(0.0f, GetFloat(params, "abbe", GetFloat(params, "dispersion", 0.0f)));
        auto smIt = params.find("sellmeier");
        if (smIt != params.end() && smIt->second.floats.size() >= 6u) {
            matSpec.sellmeierSpdId = RegisterSellmeierSpd(out, smIt->second.floats);
            gm.eta = SellmeierIOR(smIt->second.floats[0], smIt->second.floats[1],
                                  smIt->second.floats[2], smIt->second.floats[3],
                                  smIt->second.floats[4], smIt->second.floats[5], 587.56f);
        } else {
            std::string etaName = ToLower(GetString(params, "eta"));
            struct SchottGlassSpec {
                const char* name;
                float bc[6];
                float abbeVd;
            };
            static constexpr SchottGlassSpec kSchottGlasses[] = {
                {"glass-bk7",
                 {1.03961212f, 0.00600069867f, 0.231792344f, 0.0200179144f, 1.01046945f,
                  103.560653f},
                 64.17f},
                {"glass-baf10",
                 {1.5851495f, 0.00926681282f, 0.143559385f, 0.0424489805f, 1.08521269f,
                  105.613573f},
                 47.11f},
                {"glass-fk51a",
                 {0.971247817f, 0.00472301995f, 0.216901417f, 0.0153575612f, 0.904651666f,
                  168.68133f},
                 84.47f},
                {"glass-lasf9",
                 {2.00029547f, 0.0121426017f, 0.298926886f, 0.0538736236f, 1.80691843f,
                  156.530829f},
                 32.17f},
                {"glass-f5",
                 {1.3104463f, 0.00958633048f, 0.19603426f, 0.0457627627f, 0.96612977f, 115.011883f},
                 38.03f},
                {"glass-f10",
                 {1.73759695f, 0.013188707f, 0.313747346f, 0.0623068142f, 1.89878101f, 155.23629f},
                 25.76f},
                {"glass-f11",
                 {1.73759695f, 0.013188707f, 0.313747346f, 0.0623068142f, 1.89878101f, 155.23629f},
                 25.76f},
                {"glass-sf11",
                 {1.73759695f, 0.013188707f, 0.313747346f, 0.0623068142f, 1.89878101f, 155.23629f},
                 25.76f},
            };
            for (const auto& g : kSchottGlasses) {
                if (etaName == g.name) {
                    std::vector<float> bc(std::begin(g.bc), std::end(g.bc));
                    matSpec.sellmeierSpdId = RegisterSellmeierSpd(out, bc);
                    gm.eta =
                        SellmeierIOR(g.bc[0], g.bc[1], g.bc[2], g.bc[3], g.bc[4], g.bc[5], 587.56f);
                    if (gm.dispersionAbbe <= 0.0f) gm.dispersionAbbe = g.abbeVd;
                    break;
                }
            }
        }
        if (albedoTex < 0) matSpec.albedoSpdId = TryRegisterParamSpd(params, "Kt", baseDir, out);
        if (roughTex >= 0) gm.flags |= kMatFlagAnisoRoughTex;
    } else if (lower == "metal" || lower == "conductor") {
        Vec3f eta = GetSpectrum(params, "eta", baseDir, Vec3f(0.27f, 0.68f, 1.22f));
        Vec3f k = GetSpectrum(params, "k", baseDir, Vec3f(3.60f, 2.63f, 2.29f));
        Vec3f refl = resolveColor("reflectance", Vec3f(-1.0f), &albedoTex);
        float rU = 0.01f;
        float rV = 0.01f;
        resolveRoughPair(0.01f, 0.01f, remapRoughness, false, &rU, &rV, &roughTex);
        gm = (refl.x >= 0.0f) ? MakePrincipledMaterial(refl, 1.0f, rU, 1.5f, rV)
                              : MakeMetalMaterial(eta, k, rU, rV);
        if (refl.x < 0.0f) {
            matSpec.etaSpdId = TryRegisterParamSpd(params, "eta", baseDir, out);
            matSpec.kSpdId = TryRegisterParamSpd(params, "k", baseDir, out);
        } else if (albedoTex < 0) {
            matSpec.albedoSpdId = TryRegisterParamSpd(params, "reflectance", baseDir, out);
        }
        if (roughTex >= 0) gm.flags |= kMatFlagAnisoRoughTex;
    } else if (lower == "coateddiffuse" || lower == "coatedconductor") {
        auto resolvePrefixedRoughPair = [&](const std::string& prefix, bool fallbackUnprefixed,
                                            float defU, float defV, bool remap, bool allowZero,
                                            float* outU, float* outV, int32_t* roughTexOut) {
            std::string kU = prefix + "uroughness";
            std::string kV = prefix + "vroughness";
            std::string kR = prefix + "roughness";
            bool hasPref = (params.find(kU) != params.end()) || (params.find(kV) != params.end()) ||
                           (params.find(kR) != params.end());
            if (!hasPref && fallbackUnprefixed) {
                resolveRoughPair(defU, defV, remap, allowZero, outU, outV, roughTexOut);
                return;
            }
            std::string uRef = GetTextureRef(params, kU);
            std::string vRef = GetTextureRef(params, kV);
            std::string rRef = GetTextureRef(params, kR);
            if (uRef.empty()) uRef = rRef;
            if (vRef.empty()) vRef = rRef;

            bool uHasImg = !uRef.empty() && texMap.count(uRef) > 0 && texMap.at(uRef).hasImage;
            bool vHasImg = !vRef.empty() && texMap.count(vRef) > 0 && texMap.at(vRef).hasImage;

            float uDef = GetFloat(params, kR, defU);
            float vDef = GetFloat(params, kR, defV);
            PbrtTexture uTex = ResolveTexOrFloat(params, kU, texMap, GetFloat(params, kU, uDef));
            PbrtTexture vTex = ResolveTexOrFloat(params, kV, texMap, GetFloat(params, kV, vDef));
            if (uRef == rRef && !rRef.empty()) {
                auto it = texMap.find(rRef);
                if (it != texMap.end()) uTex = it->second;
            }
            if (vRef == rRef && !rRef.empty()) {
                auto it = texMap.find(rRef);
                if (it != texMap.end()) vTex = it->second;
            }

            if (uHasImg || vHasImg) {
                *outU = 1.0f;
                *outV = 1.0f;
                if (roughTexOut != nullptr) {
                    *roughTexOut = BakeRoughnessTexture(uTex, vTex, remap, out);
                }
            } else {
                *outU = ConvertPbrtRoughness(uTex.constFloat, remap, allowZero);
                *outV = ConvertPbrtRoughness(vTex.constFloat, remap, allowZero);
            }
        };

        auto pushChildMaterial = [&](const GpuMaterial& childMat,
                                     const GpuMaterialSpectral& childSpec) -> uint32_t {
            uint32_t childId = static_cast<uint32_t>(out->materials.size());
            out->materials.push_back(childMat);
            if (out->materialSpectral.size() < out->materials.size()) {
                out->materialSpectral.resize(out->materials.size());
            }
            out->materialSpectral[childId] = childSpec;
            if (!out->materialExt.empty()) {
                GpuMaterialExt defExt{};
                InitDefaultMaterialExt(&defExt);
                if (out->materialExt.size() < out->materials.size()) {
                    out->materialExt.resize(out->materials.size(), defExt);
                }
            }
            return childId;
        };

        GpuMaterial botMat{};
        GpuMaterialSpectral botSpec{};
        if (lower == "coateddiffuse") {
            int32_t botAlbedoTex = -1;
            Vec3f kd = resolveColor("reflectance", GetSpectrum(params, "Kd", baseDir, Vec3f(0.5f)),
                                    &botAlbedoTex);
            if (botAlbedoTex < 0) kd = resolveColor("Kd", kd, &botAlbedoTex);
            float diffRough = Clamp(GetFloat(params, "sigma", 0.0f) / 90.0f, 0.0f, 1.0f);
            if (params.find("diffuse.roughness") != params.end()) {
                diffRough = Clamp(GetFloat(params, "diffuse.roughness", diffRough), 0.0f, 1.0f);
            }
            botMat = MakeMatteMaterial(kd, diffRough);
            botMat.albedoTexId = botAlbedoTex;
            if (botAlbedoTex < 0) {
                botSpec.albedoSpdId = TryRegisterParamSpd(params, "reflectance", baseDir, out);
                if (botSpec.albedoSpdId < 0) {
                    botSpec.albedoSpdId = TryRegisterParamSpd(params, "Kd", baseDir, out);
                }
            }
        } else {
            // coatedconductor
            Vec3f cEta = GetSpectrum(params, "conductor.eta", baseDir, Vec3f(0.27f, 0.68f, 1.22f));
            Vec3f cK = GetSpectrum(params, "conductor.k", baseDir, Vec3f(3.60f, 2.63f, 2.29f));
            int32_t cReflTex = -1;
            Vec3f cRefl = resolveColor("conductor.reflectance", Vec3f(-1.0f), &cReflTex);
            float cRU = 0.01f;
            float cRV = 0.01f;
            int32_t cRoughTex = -1;
            resolvePrefixedRoughPair("conductor.", false, 0.01f, 0.01f, remapRoughness, true, &cRU,
                                     &cRV, &cRoughTex);
            if (cRefl.x >= 0.0f) {
                Vec3f r = ClampVec(cRefl, 1e-4f, 0.9999f);
                Vec3f nMet((1.0f - r.x) / (1.0f + r.x), (1.0f - r.y) / (1.0f + r.y),
                           (1.0f - r.z) / (1.0f + r.z));
                Vec3f kMet(2.0f * sqrtf(r.x) / (1.0f + r.x), 2.0f * sqrtf(r.y) / (1.0f + r.y),
                           2.0f * sqrtf(r.z) / (1.0f + r.z));
                botMat = MakeMetalMaterial(nMet, kMet, cRU, cRV);
                botMat.albedo = cRefl;
                botMat.albedoTexId = cReflTex;
            } else {
                botMat = MakeMetalMaterial(cEta, cK, cRU, cRV);
                botSpec.etaSpdId = TryRegisterParamSpd(params, "conductor.eta", baseDir, out);
                botSpec.kSpdId = TryRegisterParamSpd(params, "conductor.k", baseDir, out);
            }
            botMat.roughMetalTexId = cRoughTex;
            if (cRoughTex >= 0) botMat.flags |= kMatFlagAnisoRoughTex;
        }

        uint32_t childId = pushChildMaterial(botMat, botSpec);
        float coatEta =
            fmaxf(1.0f, GetFloat(params, "interface.eta", GetFloat(params, "eta", 1.5f)));
        float coatRU = 0.02f;
        float coatRV = 0.02f;
        resolvePrefixedRoughPair("interface.", true, 0.02f, 0.02f, remapRoughness, true, &coatRU,
                                 &coatRV, &roughTex);
        float thickness = fmaxf(0.0f, GetFloat(params, "thickness", 0.01f));
        Vec3f sigmaA(0.0f);
        if (params.find("sigma_a") != params.end()) {
            sigmaA = Max(GetSpectrum(params, "sigma_a", baseDir, Vec3f(0.0f)), Vec3f(0.0f));
        } else if (params.find("albedo") != params.end()) {
            Vec3f lAlb = ClampVec(GetSpectrum(params, "albedo", baseDir, Vec3f(1.0f)), 1e-4f, 1.0f);
            sigmaA = Vec3f(-logf(lAlb.x), -logf(lAlb.y), -logf(lAlb.z));
        }
        gm = MakeLayeredMaterial(childId, coatEta, coatRU, thickness, sigmaA);
        gm.roughnessV = coatRV;
        gm.albedo = botMat.albedo;
        if (roughTex >= 0) gm.flags |= kMatFlagAnisoRoughTex;
    } else if (lower == "hair") {
        float betaM = GetFloat(params, "beta_m", 0.3f);
        float betaN = GetFloat(params, "beta_n", 0.3f);
        float eta = GetFloat(params, "eta", 1.55f);
        float alpha = GetFloat(params, "alpha", 2.0f);
        matExt.hairCuticleAngle = alpha;
        matExt.hairMedullaWeight = Clamp(GetFloat(params, "medulla", 0.0f), 0.0f, 1.0f);
        matExt.hairMedullaRadius = Clamp(GetFloat(params, "medulla_radius", 0.5f), 0.05f, 0.95f);
        matExt.hairDualScatter = Clamp(GetFloat(params, "dual_scatter", 0.0f), 0.0f, 1.0f);
        if (params.find("sigma_a") != params.end()) {
            Vec3f sig = Max(GetSpectrum(params, "sigma_a", baseDir, Vec3f(0.0f)), Vec3f(0.0f));
            gm = MakeHairMaterial(0.0f, 0.0f, betaM, betaN, eta);
            matExt.hairSigmaA = sig;
            matExt.hairColorMode = 1u;
            gm.albedo = Vec3f(expf(-sig.x * 2.0f), expf(-sig.y * 2.0f), expf(-sig.z * 2.0f));
        } else if (params.find("color") != params.end()) {
            Vec3f col =
                ClampVec(GetSpectrum(params, "color", baseDir, Vec3f(0.3f)), 1e-4f, 0.9999f);
            gm = MakeHairMaterial(0.0f, 0.0f, betaM, betaN, eta);
            matExt.hairSigmaA = col;
            matExt.hairColorMode = 2u;
            gm.albedo = col;
        } else if (params.find("eumelanin") != params.end() ||
                   params.find("pheomelanin") != params.end()) {
            float eu = (params.find("eumelanin") != params.end())
                           ? fmaxf(0.0f, GetFloat(params, "eumelanin", 0.0f))
                           : 0.0f;
            float ph = (params.find("pheomelanin") != params.end())
                           ? fmaxf(0.0f, GetFloat(params, "pheomelanin", 0.0f))
                           : 0.0f;
            gm = MakeHairMaterial(eu, ph, betaM, betaN, eta);
            matExt.hairColorMode = 3u;
            Vec3f approxSig = eu * Vec3f(0.419f, 0.697f, 1.37f) + ph * Vec3f(0.187f, 0.400f, 1.05f);
            gm.albedo = Vec3f(expf(-approxSig.x), expf(-approxSig.y), expf(-approxSig.z));
        } else {
            float eu = 1.3f;
            float ph = 0.0f;
            gm = MakeHairMaterial(eu, ph, betaM, betaN, eta);
            matExt.hairColorMode = 3u;
            Vec3f approxSig = eu * Vec3f(0.419f, 0.697f, 1.37f);
            gm.albedo = Vec3f(expf(-approxSig.x), expf(-approxSig.y), expf(-approxSig.z));
        }
        gm.flags |= kMatFlagHasExt;
        hasMatExt = true;
    } else if (lower == "subsurface") {
        Vec3f alb = resolveColor("reflectance", GetSpectrum(params, "Kd", baseDir, Vec3f(0.75f)),
                                 &albedoTex);
        int32_t mfpTex = -1;
        Vec3f mfp = resolveColor("mfp", Vec3f(0.05f), &mfpTex);
        float eta = fmaxf(1.001f, GetFloat(params, "eta", 1.4f));
        float g = Clamp(GetFloat(params, "g", 0.0f), -0.99f, 0.99f);
        float rU = 0.0f;
        float rV = 0.0f;
        resolveRoughPair(0.0f, 0.0f, remapRoughness, true, &rU, &rV, &roughTex);
        gm = MakeSubsurfaceMaterial(alb, mfp, eta, g);
        gm.roughness = rU;
        gm.roughnessV = rV;
        if (roughTex >= 0) gm.flags |= kMatFlagAnisoRoughTex;
        matExt.sssScale = fmaxf(1e-4f, GetFloat(params, "scale", 1.0f));
        matExt.sssMfpTexId = mfpTex;
        std::string modeStr =
            ToLower(GetString(params, "mode", GetString(params, "method", "randomwalk")));
        if (modeStr == "diffusion" || modeStr == "burley") {
            matExt.sssMode = 2u;
        } else if (modeStr == "standard" || modeStr == "classical") {
            matExt.sssMode = 1u;
        } else {
            matExt.sssMode = 0u;
        }
        gm.flags |= kMatFlagHasExt;
        hasMatExt = true;
    } else if (lower == "plastic") {
        Vec3f kd = resolveColor("Kd", Vec3f(0.25f), &albedoTex);
        Vec3f ks = resolveColor("Ks", Vec3f(0.25f), &specTex);
        float rU = 0.1f;
        float rV = 0.1f;
        resolveRoughPair(0.1f, 0.1f, remapRoughness, false, &rU, &rV, &roughTex);
        gm = MakePlasticMaterial(kd, ks, rU, 1.5f, rV);
        if (roughTex >= 0) gm.flags |= kMatFlagAnisoRoughTex;
    } else if (lower == "substrate") {
        Vec3f kd = resolveColor("Kd", Vec3f(0.5f), &albedoTex);
        Vec3f ks = resolveColor("Ks", Vec3f(0.5f), &specTex);
        float rU = 0.1f;
        float rV = 0.1f;
        resolveRoughPair(0.1f, 0.1f, remapRoughness, false, &rU, &rV, &roughTex);
        gm = MakeSubstrateMaterial(kd, ks, rU, rV);
        if (roughTex >= 0) gm.flags |= kMatFlagAnisoRoughTex;
    } else if (lower == "translucent") {
        Vec3f kd = resolveColor("Kd", Vec3f(0.25f), &albedoTex);
        Vec3f refl = GetSpectrum(params, "reflect", baseDir, Vec3f(0.5f));
        Vec3f trans = GetSpectrum(params, "transmit", baseDir, Vec3f(0.5f));
        gm = MakeTranslucentMaterial(kd * refl, kd * trans);
    } else if (lower == "uber") {
        Vec3f opacity = GetSpectrum(params, "opacity", baseDir, Vec3f(1.0f));
        Vec3f kd = resolveColor("Kd", Vec3f(0.25f), &albedoTex) * opacity;
        Vec3f ks = resolveColor("Ks", Vec3f(0.25f), &specTex) * opacity;
        int32_t krTex = -1;
        Vec3f kr = resolveColor("Kr", Vec3f(0.0f), &krTex) * opacity;
        Vec3f kt = GetSpectrum(params, "Kt", baseDir, Vec3f(0.0f)) * opacity;
        float eta = GetFloat(params, "eta", GetFloat(params, "index", 1.5f));
        float rU = 0.1f;
        float rV = 0.1f;
        resolveRoughPair(0.1f, 0.1f, remapRoughness, false, &rU, &rV, &roughTex);

        if (MaxComponent(opacity) < 0.5f && MaxComponent(kd) < 0.05f && MaxComponent(ks) < 0.05f) {
            gm = MakeGlassMaterial(Vec3f(0.0f), Vec3f(1.0f) - opacity, 1.0f, 0.0f);
            albedoTex = -1;
            specTex = -1;
        } else if (MaxComponent(kt) > 0.05f) {
            gm = MakeGlassMaterial(kr + ks * 0.5f, kt, eta, rU, rV);
            if (roughTex >= 0) gm.flags |= kMatFlagAnisoRoughTex;
        } else if (MaxComponent(kr) > 0.05f && MaxComponent(kd) < 0.05f &&
                   MaxComponent(ks) < 0.05f) {
            gm = MakeMirrorMaterial(kr);
            if (specTex < 0) specTex = krTex;
            albedoTex = specTex;
        } else if (MaxComponent(ks) > 1e-4f || MaxComponent(kr) > 1e-4f) {
            gm = MakePlasticMaterial(kd, ks + kr, rU, eta, rV);
            if (specTex < 0) specTex = krTex;
            if (roughTex >= 0) gm.flags |= kMatFlagAnisoRoughTex;
        } else {
            gm = MakeMatteMaterial(kd);
        }
    } else if (lower == "disney") {
        Vec3f color = resolveColor("color", Vec3f(0.5f), &albedoTex);
        float metallic = Clamp(GetFloat(params, "metallic", 0.0f), 0.0f, 1.0f);
        float eta = GetFloat(params, "eta", 1.5f);
        float rough = Clamp(GetFloat(params, "roughness", 0.5f), 0.01f, 1.0f);
        float aniso = Clamp(GetFloat(params, "anisotropic", 0.0f), 0.0f, 1.0f);
        float specTrans = Clamp(GetFloat(params, "specTrans", 0.0f), 0.0f, 1.0f);

        float aspect = std::sqrt(1.0f - 0.9f * aniso);
        float rU = Clamp(rough / std::sqrt(aspect), 0.005f, 1.0f);
        float rV = Clamp(rough * std::sqrt(aspect), 0.005f, 1.0f);

        std::string rRef = GetTextureRef(params, "roughness");
        if (!rRef.empty() && texMap.count(rRef) > 0 && texMap.at(rRef).hasImage) {
            roughTex = BakeRoughnessTexture(texMap.at(rRef), texMap.at(rRef), false, out);
            rU = 1.0f;
            rV = 1.0f;
        }
        if (specTrans > 0.5f) {
            gm = MakeGlassMaterial(color, eta, rough < 0.02f ? 0.0f : rough);
        } else {
            gm = MakePrincipledMaterial(color, metallic, rU, eta, rV);
            if (roughTex >= 0) gm.flags |= kMatFlagAnisoRoughTex;
        }
    } else if (lower == "mix") {
        std::string n1 = GetString(params, "namedmaterial1");
        std::string n2 = GetString(params, "namedmaterial2");
        float t =
            Clamp(EvalPbrtTexFloat(ResolveTexOrFloat(params, "amount", texMap, 0.5f), 0.5f, 0.5f),
                  0.0f, 1.0f);
        auto it1 = namedMaterials.find(n1);
        auto it2 = namedMaterials.find(n2);
        if (it1 != namedMaterials.end() && it2 != namedMaterials.end()) {
            const GpuMaterial& m1 = out->materials[it1->second];
            const GpuMaterial& m2 = out->materials[it2->second];
            if (m1.type == m2.type) {
                gm = (t >= 0.5f) ? m2 : m1;
                gm.albedo = Lerp(t, m1.albedo, m2.albedo);
                gm.specular = Lerp(t, m1.specular, m2.specular);
                gm.k = Lerp(t, m1.k, m2.k);
                gm.roughness = Lerp(t, m1.roughness, m2.roughness);
                gm.roughnessV = Lerp(t, m1.roughnessV, m2.roughnessV);
                gm.eta = Lerp(t, m1.eta, m2.eta);
                gm.metallic = Lerp(t, m1.metallic, m2.metallic);
                albedoTex = gm.albedoTexId;
                specTex = gm.specularTexId;
                roughTex = gm.roughMetalTexId;
                bumpTex = gm.bumpTexId;
            } else {
                bool m1Glass = (m1.type == static_cast<uint32_t>(MaterialType::kGlass)) ||
                               (m1.type == static_cast<uint32_t>(MaterialType::kMirror));
                bool m2Glass = (m2.type == static_cast<uint32_t>(MaterialType::kGlass)) ||
                               (m2.type == static_cast<uint32_t>(MaterialType::kMirror));
                if (m1Glass || m2Glass) {
                    gm = (t >= 0.5f) ? m2 : m1;
                    albedoTex = gm.albedoTexId;
                    specTex = gm.specularTexId;
                    roughTex = gm.roughMetalTexId;
                    bumpTex = gm.bumpTexId;
                } else {
                    float met1 = (m1.type == static_cast<uint32_t>(MaterialType::kMetal))
                                     ? 1.0f
                                     : m1.metallic;
                    float met2 = (m2.type == static_cast<uint32_t>(MaterialType::kMetal))
                                     ? 1.0f
                                     : m2.metallic;
                    Vec3f alb = Lerp(t, m1.albedo, m2.albedo);
                    float met = Clamp(Lerp(t, met1, met2), 0.0f, 1.0f);
                    float rU = Clamp(Lerp(t, m1.roughness, m2.roughness), 0.02f, 1.0f);
                    float rV = Clamp(Lerp(t, m1.roughnessV, m2.roughnessV), 0.02f, 1.0f);
                    gm = MakePrincipledMaterial(alb, met, rU, Lerp(t, m1.eta, m2.eta), rV);
                    const GpuMaterial& dom = (t >= 0.5f) ? m2 : m1;
                    albedoTex = dom.albedoTexId;
                    bumpTex = dom.bumpTexId;
                }
            }
        } else if (it1 != namedMaterials.end()) {
            gm = out->materials[it1->second];
        } else if (it2 != namedMaterials.end()) {
            gm = out->materials[it2->second];
        } else {
            gm = MakeMatteMaterial(Vec3f(0.5f));
        }
    } else {
        // matte / diffuse / unknown fallback
        Vec3f kd = resolveColor("reflectance", GetSpectrum(params, "Kd", baseDir, Vec3f(0.5f)),
                                &albedoTex);
        if (albedoTex < 0) kd = resolveColor("Kd", kd, &albedoTex);
        if (albedoTex < 0) {
            matSpec.albedoSpdId = TryRegisterParamSpd(params, "reflectance", baseDir, out);
            if (matSpec.albedoSpdId < 0) {
                matSpec.albedoSpdId = TryRegisterParamSpd(params, "Kd", baseDir, out);
            }
        }
        float sigma = GetFloat(params, "sigma", 0.0f);
        gm = MakeMatteMaterial(kd, Clamp(sigma / 90.0f, 0.0f, 1.0f));
    }

    float tfThick =
        GetFloat(params, "thinfilm_thickness", GetFloat(params, "iridescence_thickness", 0.0f));
    float tfIrid = GetFloat(params, "iridescence", (tfThick > 1.0f) ? 1.0f : 0.0f);
    if (tfIrid > 1e-4f && tfThick > 1e-3f) {
        gm.iridescence = Clamp(tfIrid, 0.0f, 1.0f);
        gm.iridescenceIor = fmaxf(
            1.01f, GetFloat(params, "thinfilm_ior", GetFloat(params, "iridescence_ior", 1.38f)));
        gm.iridescenceThicknessNm = tfThick;
    }

    gm.albedoTexId = albedoTex;
    gm.specularTexId = specTex;
    gm.roughMetalTexId = roughTex;
    gm.bumpTexId = bumpTex;

    uint32_t id = static_cast<uint32_t>(out->materials.size());
    out->materials.push_back(gm);
    if (out->materialSpectral.size() < out->materials.size()) {
        out->materialSpectral.resize(out->materials.size());
    }
    out->materialSpectral[id] = matSpec;
    if (hasMatExt || !out->materialExt.empty()) {
        GpuMaterialExt defExt{};
        InitDefaultMaterialExt(&defExt);
        if (out->materialExt.size() < out->materials.size()) {
            out->materialExt.resize(out->materials.size(), defExt);
        }
        out->materialExt[id] = matExt;
    }
    return id;
}

// ---------------------------------------------------------------------------
// Object Capture & Graphics State
// ---------------------------------------------------------------------------
struct ObjectTri {
    Point3f v0, v1, v2;
    Normal3f n0, n1, n2;
    Vec2f uv0, uv1, uv2;
    uint32_t matId = 0;
    Vec3f emission;
};

struct GraphicsState {
    Mat4f ctm = Mat4f::Identity();
    uint32_t currentMatId = 0;
    Vec3f areaLightEmission{0.0f};
    int32_t areaLightSpdId = -1;
    bool reverseOrientation = false;
    std::string insideMedium;
    std::string outsideMedium;
};

struct PbrtMatDisplacement {
    std::string texRef;
    std::string filePath;
    float scale = 1.0f;
    float midlevel = 0.5f;
    bool valid = false;
};

PbrtMatDisplacement ExtractPbrtDisplacement(const ParamMap& params) {
    PbrtMatDisplacement d{};
    d.texRef = GetTextureRef(params, "displacement");
    if (d.texRef.empty()) {
        d.filePath = GetString(params, "displacement");
    }
    if (!d.texRef.empty() || !d.filePath.empty()) {
        d.scale = GetFloat(params, "displacementscale", 1.0f);
        d.midlevel = GetFloat(params, "displacementmidlevel", 0.5f);
        d.valid = true;
    }
    return d;
}

bool ResolvePbrtDisplacementTexture(const PbrtMatDisplacement& d, const PbrtTexMap& texMap,
                                    const std::filesystem::path& baseDir, HostTexture* outTex) {
    if (!d.valid || outTex == nullptr) return false;
    if (!d.texRef.empty()) {
        auto it = texMap.find(d.texRef);
        if (it != texMap.end() && it->second.hasImage && it->second.image.Valid()) {
            *outTex = it->second.image;
            return true;
        }
    }
    const std::string& raw = !d.filePath.empty() ? d.filePath : d.texRef;
    if (raw.empty()) return false;
    std::filesystem::path p(raw);
    if (p.is_relative() && !baseDir.empty()) {
        std::filesystem::path resolved = baseDir / p;
        if (LoadTextureFromFile(resolved.string(), false, outTex)) return true;
    }
    return LoadTextureFromFile(raw, false, outTex);
}

void EmitTriTarget(SceneData* out, std::vector<ObjectTri>* objCapture, const Point3f& v0,
                   const Point3f& v1, const Point3f& v2, const Normal3f& n0, const Normal3f& n1,
                   const Normal3f& n2, const Vec2f& uv0, const Vec2f& uv1, const Vec2f& uv2,
                   uint32_t matId, const Vec3f& emission) {
    if (objCapture != nullptr) {
        objCapture->push_back({v0, v1, v2, n0, n1, n2, uv0, uv1, uv2, matId, emission});
    } else {
        AddTriangle(*out, v0, v1, v2, n0, n1, n2, uv0, uv1, uv2, matId, emission);
    }
}

} // namespace

bool LoadPbrtScene(const std::string& path, SceneData* out) {
    if (out == nullptr) return false;
    std::filesystem::path rootPath(path);
    std::filesystem::path baseDir = rootPath.parent_path();

    std::vector<Token> tokens;
    if (!TokenizeFile(rootPath, tokens)) {
        return false;
    }

    uint32_t defaultMatId = static_cast<uint32_t>(out->materials.size());
    out->materials.push_back(MakeMatteMaterial(Vec3f(0.5f)));

    GraphicsState state;
    state.currentMatId = defaultMatId;
    std::vector<GraphicsState> attrStack;
    std::vector<Mat4f> xformStack;

    std::unordered_map<std::string, uint32_t> namedMaterials;
    std::unordered_map<uint32_t, PbrtMatDisplacement> matDisplacements;
    std::unordered_map<std::string, uint32_t> namedMedia;
    std::map<std::tuple<uint32_t, int32_t, int32_t>, uint32_t> mediumMatCache;
    PbrtTexMap texMap;
    std::unordered_map<std::string, std::vector<ObjectTri>> objects;

    std::string activeObjectName;
    std::vector<ObjectTri>* objCapture = nullptr;

    enum class ActiveTransformMode : uint8_t { kAll = 0, kStartTime = 1, kEndTime = 2 };
    bool inWorld = false;
    bool preWorldTransformDirty = false;
    bool preWorldEndDirty = false;
    bool preWorldSplitMotion = false;
    ActiveTransformMode activeTransformMode = ActiveTransformMode::kAll;
    Mat4f preWorldEndCtm = Mat4f::Identity();

    auto applyTransform = [&](const Mat4f& m, bool replace) {
        if (inWorld) {
            state.ctm = replace ? m : (state.ctm * m);
            return;
        }
        preWorldTransformDirty = true;
        if (activeTransformMode == ActiveTransformMode::kEndTime) {
            preWorldEndCtm = replace ? m : (preWorldEndCtm * m);
            preWorldEndDirty = true;
            preWorldSplitMotion = true;
        } else if (activeTransformMode == ActiveTransformMode::kStartTime) {
            state.ctm = replace ? m : (state.ctm * m);
            if (preWorldEndDirty) {
                preWorldSplitMotion = true;
            }
        } else {
            state.ctm = replace ? m : (state.ctm * m);
            preWorldEndCtm = replace ? m : (preWorldEndCtm * m);
            preWorldEndDirty = true;
        }
    };

    auto syncPreWorldCamera = [&]() {
        ExtractCameraFromWorldToCam(state.ctm, &out->defaultCamera);
        if (preWorldSplitMotion) {
            CameraParams endCam = out->defaultCamera;
            ExtractCameraFromWorldToCam(preWorldEndCtm, &endCam);
            out->defaultCamera.hasEndPose = true;
            out->defaultCamera.endPosition = endCam.position;
            out->defaultCamera.endLookAt = endCam.lookAt;
            out->defaultCamera.endUp = endCam.up;
            if (out->defaultCamera.shutterClose <= out->defaultCamera.shutterOpen) {
                out->defaultCamera.shutterClose = out->defaultCamera.shutterOpen + 1.0f;
            }
        }
    };

    auto readFloat = [&](size_t& p) -> float {
        if (p >= tokens.size()) return 0.0f;
        try {
            return std::stof(tokens[p++].text);
        } catch (...) {
            ++p;
            return 0.0f;
        }
    };

    size_t pos = 0;
    while (pos < tokens.size()) {
        if (!IsDirective(tokens[pos])) {
            ++pos;
            continue;
        }
        const std::string cmd = tokens[pos++].text;

        if (cmd == "Include") {
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kString) {
                std::filesystem::path incPath = baseDir / tokens[pos++].text;
                std::vector<Token> incTokens;
                if (TokenizeFile(incPath, incTokens)) {
                    tokens.insert(tokens.begin() + static_cast<ptrdiff_t>(pos), incTokens.begin(),
                                  incTokens.end());
                }
            }
        } else if (cmd == "LookAt") {
            float ex = readFloat(pos);
            float ey = readFloat(pos);
            float ez = readFloat(pos);
            float lx = readFloat(pos);
            float ly = readFloat(pos);
            float lz = readFloat(pos);
            float ux = readFloat(pos);
            float uy = readFloat(pos);
            float uz = readFloat(pos);
            Mat4f lookMat =
                MakeLookAtWorldToCam(Point3f(ex, ey, ez), Point3f(lx, ly, lz), Vec3f(ux, uy, uz));
            applyTransform(lookMat, false);
            if (!inWorld) {
                syncPreWorldCamera();
                out->hasCamera = true;
            }
        } else if (cmd == "Camera") {
            std::string camTypeStr = "perspective";
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kString) {
                camTypeStr = ToLower(tokens[pos++].text);
            }
            ParamMap params = ParseParams(tokens, pos);
            if (camTypeStr == "orthographic") {
                out->defaultCamera.type = CameraType::kOrthographic;
            } else if (camTypeStr == "environment") {
                out->defaultCamera.type = CameraType::kEnvironment;
            } else if (camTypeStr == "fisheye") {
                out->defaultCamera.type = CameraType::kFisheye;
                out->defaultCamera.fisheyeFovDeg = GetFloat(params, "fov", 180.0f);
            } else if (camTypeStr == "spherical" || camTypeStr == "ods" ||
                       camTypeStr == "sphericalstereo") {
                out->defaultCamera.type = CameraType::kSphericalStereo;
                out->defaultCamera.interocularDist =
                    GetFloat(params, "interoculardistance", GetFloat(params, "ipd", 0.065f));
            } else if (camTypeStr == "realistic") {
                out->defaultCamera.type = CameraType::kRealistic;
                std::string lensFile = GetString(params, "lensfile");
                uint32_t lid = ParseLensPresetName(lensFile);
                if (!lensFile.empty() && lid == 0u) {
                    std::filesystem::path resolved = baseDir / lensFile;
                    std::error_code ec;
                    out->defaultCamera.lensFile =
                        std::filesystem::exists(resolved, ec) ? resolved.string() : lensFile;
                    out->defaultCamera.lensPresetId = 0u;
                } else {
                    out->defaultCamera.lensFile = lensFile;
                    out->defaultCamera.lensPresetId = (lid > 0u) ? lid : 1u;
                }
                float apDiamMm = GetFloat(params, "aperturediameter", 0.0f);
                if (apDiamMm > 0.0f) {
                    out->defaultCamera.lensRadius = 0.5f * apDiamMm * 0.001f;
                }
                float sensorW = GetFloat(params, "sensorwidth", 0.0f);
                if (sensorW > 0.0f) {
                    out->defaultCamera.sensorWidthMm = sensorW;
                } else {
                    float diagMm =
                        GetFloat(params, "sensordiagonal", GetFloat(params, "filmdiagonal", 0.0f));
                    if (diagMm > 0.0f) {
                        float aspect =
                            (out->hasFilmResolution && out->filmWidth > 0u && out->filmHeight > 0u)
                                ? (static_cast<float>(out->filmWidth) /
                                   static_cast<float>(out->filmHeight))
                                : 1.5f;
                        out->defaultCamera.sensorWidthMm =
                            diagMm / std::sqrt(1.0f + 1.0f / (aspect * aspect));
                    }
                }
            } else {
                out->defaultCamera.type = CameraType::kPerspective;
            }
            out->defaultCamera.vfovDeg = GetFloat(params, "fov", 90.0f);
            out->defaultCamera.lensRadius =
                GetFloat(params, "lensradius", out->defaultCamera.lensRadius);
            out->defaultCamera.focalDistance =
                GetFloat(params, "focusdistance", GetFloat(params, "focaldistance", 1e6f));
            out->defaultCamera.shiftX = GetFloat(params, "shiftx", out->defaultCamera.shiftX);
            out->defaultCamera.shiftY = GetFloat(params, "shifty", out->defaultCamera.shiftY);
            out->defaultCamera.tiltXDeg = GetFloat(params, "tiltx", out->defaultCamera.tiltXDeg);
            out->defaultCamera.tiltYDeg = GetFloat(params, "tilty", out->defaultCamera.tiltYDeg);
            out->defaultCamera.radialK1 = GetFloat(params, "k1", out->defaultCamera.radialK1);
            out->defaultCamera.radialK2 = GetFloat(params, "k2", out->defaultCamera.radialK2);
            out->defaultCamera.catsEyeStrength =
                GetFloat(params, "catseye", out->defaultCamera.catsEyeStrength);
            std::string apMap = GetString(params, "aperturemap");
            if (!apMap.empty()) {
                std::filesystem::path resolved = baseDir / apMap;
                std::error_code ec;
                out->defaultCamera.apertureMapPath =
                    std::filesystem::exists(resolved, ec) ? resolved.string() : apMap;
            }
            out->defaultCamera.apertureBlades = static_cast<int>(GetFloat(
                params, "apertureblades", static_cast<float>(out->defaultCamera.apertureBlades)));
            out->defaultCamera.apertureRotation =
                GetFloat(params, "aperturerotation", out->defaultCamera.apertureRotation);
            out->defaultCamera.vignetteStrength =
                GetFloat(params, "vignette", out->defaultCamera.vignetteStrength);
            out->defaultCamera.shutterOpen =
                GetFloat(params, "shutteropen", out->defaultCamera.shutterOpen);
            out->defaultCamera.shutterClose =
                GetFloat(params, "shutterclose", out->defaultCamera.shutterClose);
            out->defaultCamera.fovShorterAxis = true;
            auto swIt = params.find("screenwindow");
            if (swIt != params.end() && swIt->second.floats.size() >= 4) {
                for (int k = 0; k < 4; ++k) {
                    out->defaultCamera.screenWindow[k] = swIt->second.floats[k];
                }
                out->defaultCamera.hasScreenWindow = true;
            }
            if (preWorldTransformDirty) {
                syncPreWorldCamera();
            }
            out->hasCamera = true;
        } else if (cmd == "ActiveTransform") {
            std::string mode = ToLower((pos < tokens.size()) ? tokens[pos++].text : "all");
            if (mode == "starttime") {
                activeTransformMode = ActiveTransformMode::kStartTime;
            } else if (mode == "endtime") {
                activeTransformMode = ActiveTransformMode::kEndTime;
            } else {
                activeTransformMode = ActiveTransformMode::kAll;
            }
        } else if (cmd == "MakeNamedMedium") {
            std::string medName;
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kString) {
                medName = tokens[pos++].text;
            }
            ParamMap params = ParseParams(tokens, pos);
            std::string mtype = ToLower(GetString(params, "type", "homogeneous"));
            float g = Clamp(GetFloat(params, "g", 0.0f), -0.99f, 0.99f);
            float scale = std::max(0.0f, GetFloat(params, "scale", 1.0f));
            Vec3f sa = GetSpectrum(params, "sigma_a", baseDir, Vec3f(0.05f));
            Vec3f ss = GetSpectrum(params, "sigma_s", baseDir, Vec3f(0.25f));
            Vec3f le = GetSpectrum(params, "Le", baseDir, Vec3f(0.0f));
            float tempScale = GetFloat(params, "temperaturescale", 2800.0f);
            float tempOffset = GetFloat(params, "temperatureoffset", 0.0f);
            float leScale = GetFloat(params, "Lescale", GetFloat(params, "lescale", 0.0f));

            Point3f p0(-10.0f, -10.0f, -10.0f);
            Point3f p1(10.0f, 10.0f, 10.0f);
            bool hasBounds = false;
            auto p0It = params.find("p0");
            auto p1It = params.find("p1");
            if (p0It != params.end() && p0It->second.floats.size() >= 3 && p1It != params.end() &&
                p1It->second.floats.size() >= 3) {
                p0 =
                    Point3f(p0It->second.floats[0], p0It->second.floats[1], p0It->second.floats[2]);
                p1 =
                    Point3f(p1It->second.floats[0], p1It->second.floats[1], p1It->second.floats[2]);
                hasBounds = true;
            }

            std::string filename = GetString(params, "filename", "");
            if (filename.empty()) filename = GetString(params, "densityfile", "");
            auto densIt = params.find("density");
            const bool hasInlineDensity =
                (densIt != params.end() && !densIt->second.floats.empty());
            const bool isHetero =
                (mtype == "heterogeneous" || mtype == "nanovdb" || mtype == "cloud" ||
                 mtype == "uniformgrid" || !filename.empty() || hasInlineDensity);

            auto attachCtmIfNonIdentity = [&](GpuMedium* mPtr) {
                bool nonId = false;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        float expected = (r == c) ? 1.0f : 0.0f;
                        if (std::fabs(state.ctm(r, c) - expected) > 1e-6f) nonId = true;
                    }
                }
                if (nonId) {
                    float m3x4[12];
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 4; ++c) {
                            m3x4[r * 4 + c] = state.ctm(r, c);
                        }
                    }
                    mPtr->transformIdx = static_cast<int32_t>(out->mediumTransforms.size());
                    out->mediumTransforms.push_back(MakeGpuMediumTransformFrom3x4(m3x4));
                }
            };

            GpuMedium med{};
            if (isHetero) {
                HostVolumeGrid vol;
                bool loaded = false;
                if (!filename.empty()) {
                    std::filesystem::path fPath(filename);
                    std::string resolved =
                        fPath.is_relative() ? (baseDir / fPath).string() : fPath.string();
                    loaded = LoadVolumeFile(resolved, &vol);
                    if (!loaded && fPath.is_relative()) {
                        loaded = LoadVolumeFile(filename, &vol);
                    }
                } else if (hasInlineDensity) {
                    int nx = std::max(1, GetInt(params, "nx", 1));
                    int ny = std::max(1, GetInt(params, "ny", 1));
                    int nz = std::max(1, GetInt(params, "nz", 1));
                    const size_t expected =
                        static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
                    if (densIt->second.floats.size() >= expected) {
                        vol.nx = static_cast<uint32_t>(nx);
                        vol.ny = static_cast<uint32_t>(ny);
                        vol.nz = static_cast<uint32_t>(nz);
                        vol.bMin = hasBounds ? p0 : Point3f(0.0f, 0.0f, 0.0f);
                        vol.bMax = hasBounds ? p1 : Point3f(1.0f, 1.0f, 1.0f);
                        vol.density.assign(densIt->second.floats.begin(),
                                           densIt->second.floats.begin() +
                                               static_cast<std::ptrdiff_t>(expected));
                        auto tempIt = params.find("temperature");
                        if (tempIt != params.end() && tempIt->second.floats.size() >= expected) {
                            vol.temperature.assign(tempIt->second.floats.begin(),
                                                   tempIt->second.floats.begin() +
                                                       static_cast<std::ptrdiff_t>(expected));
                        }
                        loaded = true;
                    }
                } else if (mtype == "cloud") {
                    Point3f cMin = hasBounds ? p0 : Point3f(-1.0f, -1.0f, -1.0f);
                    Point3f cMax = hasBounds ? p1 : Point3f(1.0f, 1.0f, 1.0f);
                    vol = MakeProceduralCloudVolume(32u, 32u, 32u, cMin, cMax, 1337u);
                    loaded = true;
                }

                if (loaded) {
                    if (hasBounds) {
                        vol.bMin = p0;
                        vol.bMax = p1;
                    }
                    if (!vol.temperature.empty() && tempOffset != 0.0f) {
                        for (float& tv : vol.temperature) {
                            tv = std::max(0.0f, tv + tempOffset);
                        }
                    }
                    const bool hasTemperature = !vol.temperature.empty();
                    med.type = static_cast<uint32_t>(MediumType::kHeterogeneousGrid);
                    med.sigmaA = sa;
                    med.sigmaS = ss;
                    med.g = g;
                    med.densityScale = scale;
                    med.bMin = vol.bMin;
                    med.bMax = vol.bMax;
                    med.isBounded = 1u;
                    med.blackbodyTempScale = std::max(1.0f, tempScale);
                    if (hasTemperature && leScale > 0.0f) {
                        med.blackbodyIntensity = leScale;
                        med.emission = Vec3f(0.0f);
                    } else if (hasTemperature && Luminance(le) > 0.0f) {
                        med.blackbodyIntensity = Luminance(le);
                        med.emission = Vec3f(0.0f);
                    } else {
                        med.blackbodyIntensity = 0.0f;
                        med.emission = le;
                    }
                    med.sigmaASpdId = TryRegisterParamSpd(params, "sigma_a", baseDir, out, 1.0f);
                    med.volumeIdx = static_cast<int32_t>(out->volumes.size());
                    attachCtmIfNonIdentity(&med);
                    out->volumes.push_back(std::move(vol));
                } else {
                    med = MakeBoundedHomogeneousMedium(p0, p1, sa * scale, ss * scale, g, le);
                    med.sigmaASpdId = TryRegisterParamSpd(params, "sigma_a", baseDir, out, scale);
                    attachCtmIfNonIdentity(&med);
                }
            } else {
                med = MakeBoundedHomogeneousMedium(p0, p1, sa * scale, ss * scale, g, le);
                med.sigmaASpdId = TryRegisterParamSpd(params, "sigma_a", baseDir, out, scale);
                attachCtmIfNonIdentity(&med);
            }
            med.priority = static_cast<uint32_t>(std::max(0, GetInt(params, "priority", 10)));
            if (!medName.empty()) {
                namedMedia[medName] = static_cast<uint32_t>(out->media.size());
            }
            out->media.push_back(med);
        } else if (cmd == "MediumInterface") {
            std::string insideName;
            std::string outsideName;
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kString) {
                insideName = tokens[pos++].text;
            }
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kString) {
                outsideName = tokens[pos++].text;
            }
            if (!inWorld) {
                const std::string& camMedName = !outsideName.empty() ? outsideName : insideName;
                if (!camMedName.empty()) {
                    auto mit = namedMedia.find(camMedName);
                    if (mit != namedMedia.end()) {
                        out->cameraMediumId = static_cast<int32_t>(mit->second);
                        if (mit->second < out->media.size()) {
                            out->media[mit->second].isMeshBounded = 1u;
                        }
                    }
                }
            } else {
                state.insideMedium = insideName;
                state.outsideMedium = outsideName;
            }
        } else if (cmd == "Film") {
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kString) ++pos;
            ParamMap params = ParseParams(tokens, pos);
            int xres = GetInt(params, "xresolution", 0);
            int yres = GetInt(params, "yresolution", 0);
            if (xres > 0 && yres > 0) {
                out->filmWidth = static_cast<uint32_t>(xres);
                out->filmHeight = static_cast<uint32_t>(yres);
                out->hasFilmResolution = true;
            }
        } else if (cmd == "Sampler" || cmd == "Integrator" || cmd == "PixelFilter" ||
                   cmd == "Accelerator") {
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kString) ++pos;
            ParseParams(tokens, pos);
        } else if (cmd == "WorldBegin") {
            if (preWorldTransformDirty) {
                syncPreWorldCamera();
                out->hasCamera = true;
            }
            activeTransformMode = ActiveTransformMode::kAll;
            preWorldEndDirty = false;
            preWorldSplitMotion = false;
            preWorldEndCtm = Mat4f::Identity();
            inWorld = true;
            state.ctm = Mat4f::Identity();
            state.currentMatId = defaultMatId;
            state.areaLightEmission = Vec3f(0.0f);
            state.reverseOrientation = false;
            state.insideMedium.clear();
            state.outsideMedium.clear();
        } else if (cmd == "WorldEnd") {
            break;
        } else if (cmd == "Identity") {
            applyTransform(Mat4f::Identity(), true);
        } else if (cmd == "Translate") {
            float x = readFloat(pos);
            float y = readFloat(pos);
            float z = readFloat(pos);
            applyTransform(Mat4f::Translate({x, y, z}), false);
        } else if (cmd == "Scale") {
            float x = readFloat(pos);
            float y = readFloat(pos);
            float z = readFloat(pos);
            applyTransform(Mat4f::Scale({x, y, z}), false);
        } else if (cmd == "Rotate") {
            float ang = readFloat(pos);
            float ax = readFloat(pos);
            float ay = readFloat(pos);
            float az = readFloat(pos);
            applyTransform(Mat4f::Rotate(ang, {ax, ay, az}), false);
        } else if (cmd == "Transform" || cmd == "ConcatTransform") {
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kLBracket) ++pos;
            float m16[16]{};
            for (float& val : m16) {
                val = readFloat(pos);
            }
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kRBracket) ++pos;
            Mat4f m = Mat4f::FromColMajor(m16);
            applyTransform(m, cmd == "Transform");
        } else if (cmd == "AttributeBegin") {
            attrStack.push_back(state);
        } else if (cmd == "AttributeEnd") {
            if (!attrStack.empty()) {
                state = attrStack.back();
                attrStack.pop_back();
            }
        } else if (cmd == "TransformBegin") {
            xformStack.push_back(state.ctm);
        } else if (cmd == "TransformEnd") {
            if (!xformStack.empty()) {
                state.ctm = xformStack.back();
                xformStack.pop_back();
            }
        } else if (cmd == "ReverseOrientation") {
            state.reverseOrientation = !state.reverseOrientation;
        } else if (cmd == "ObjectBegin") {
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kString) {
                activeObjectName = tokens[pos++].text;
                objects[activeObjectName].clear();
                objCapture = &objects[activeObjectName];
                attrStack.push_back(state);
                state.ctm = Mat4f::Identity();
            }
        } else if (cmd == "ObjectEnd") {
            objCapture = nullptr;
            activeObjectName.clear();
            if (!attrStack.empty()) {
                state = attrStack.back();
                attrStack.pop_back();
            }
        } else if (cmd == "ObjectInstance") {
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kString) {
                std::string name = tokens[pos++].text;
                auto oit = objects.find(name);
                if (oit != objects.end()) {
                    Mat4f inv = state.ctm.Inverse();
                    bool flipWinding =
                        (Determinant3x3(state.ctm) < 0.0f) ^ state.reverseOrientation;
                    for (const ObjectTri& ot : oit->second) {
                        Point3f v0 = state.ctm.TransformPoint(ot.v0);
                        Point3f v1 = state.ctm.TransformPoint(ot.v1);
                        Point3f v2 = state.ctm.TransformPoint(ot.v2);
                        Normal3f n0 = state.ctm.TransformNormal(ot.n0, inv);
                        Normal3f n1 = state.ctm.TransformNormal(ot.n1, inv);
                        Normal3f n2 = state.ctm.TransformNormal(ot.n2, inv);
                        Vec3f em = (Luminance(state.areaLightEmission) > 0.0f)
                                       ? state.areaLightEmission
                                       : ot.emission;
                        if (flipWinding) {
                            AddTriangle(*out, v0, v2, v1, n0, n2, n1, ot.uv0, ot.uv2, ot.uv1,
                                        ot.matId, em);
                        } else {
                            AddTriangle(*out, v0, v1, v2, n0, n1, n2, ot.uv0, ot.uv1, ot.uv2,
                                        ot.matId, em);
                        }
                    }
                }
            }
        } else if (cmd == "Texture") {
            std::string texName = (pos < tokens.size()) ? tokens[pos++].text : "";
            std::string spectrumType =
                ToLower((pos < tokens.size()) ? tokens[pos++].text : "spectrum");
            std::string texType = ToLower((pos < tokens.size()) ? tokens[pos++].text : "");
            ParamMap params = ParseParams(tokens, pos);

            PbrtTexture pt;
            pt.isFloat = (spectrumType == "float");

            if (texType == "imagemap") {
                std::string fname = GetString(params, "filename");
                if (!fname.empty()) {
                    bool gamma = GetBool(params, "gamma", !pt.isFloat);
                    HostTexture img;
                    if (LoadTextureFromFile((baseDir / fname).string(), gamma, &img)) {
                        std::string wrapStr = ToLower(GetString(params, "wrap", "repeat"));
                        if (wrapStr == "clamp") {
                            img.wrap = TextureWrap::kClamp;
                        } else if (wrapStr == "black") {
                            img.wrap = TextureWrap::kBlack;
                        } else {
                            img.wrap = TextureWrap::kRepeat;
                        }

                        float scale = GetFloat(params, "scale", 1.0f);
                        float us = GetFloat(params, "uscale", 1.0f);
                        float vs = GetFloat(params, "vscale", 1.0f);
                        float ud = GetFloat(params, "udelta", 0.0f);
                        float vd = GetFloat(params, "vdelta", 0.0f);

                        if (scale != 1.0f) {
                            img.EnsureRgbaLinear();
                            for (size_t k = 0; k + 3 < img.rgbaLinear.size(); k += 4) {
                                img.rgbaLinear[k + 0] *= scale;
                                img.rgbaLinear[k + 1] *= scale;
                                img.rgbaLinear[k + 2] *= scale;
                            }
                        }

                        if (std::fabs(us - 1.0f) > 1e-5f || std::fabs(vs - 1.0f) > 1e-5f ||
                            std::fabs(ud) > 1e-5f || std::fabs(vd) > 1e-5f) {
                            HostTexture remapped;
                            remapped.width = img.width;
                            remapped.height = img.height;
                            remapped.wrap = img.wrap;
                            remapped.rgbaLinear.resize(static_cast<size_t>(img.width) * img.height *
                                                       4);
                            for (uint32_t y = 0; y < img.height; ++y) {
                                float v = ((static_cast<float>(y) + 0.5f) /
                                           static_cast<float>(img.height)) *
                                              vs +
                                          vd;
                                for (uint32_t x = 0; x < img.width; ++x) {
                                    float u = ((static_cast<float>(x) + 0.5f) /
                                               static_cast<float>(img.width)) *
                                                  us +
                                              ud;
                                    Vec4f c = SampleHostTexture(img, u, v);
                                    size_t idx = (static_cast<size_t>(y) * img.width + x) * 4;
                                    remapped.rgbaLinear[idx + 0] = c.x;
                                    remapped.rgbaLinear[idx + 1] = c.y;
                                    remapped.rgbaLinear[idx + 2] = c.z;
                                    remapped.rgbaLinear[idx + 3] = c.w;
                                }
                            }
                            img = std::move(remapped);
                        }

                        pt.hasImage = true;
                        pt.image = std::move(img);
                    }
                }
            } else if (texType == "checkerboard") {
                PbrtTexture t1 = ResolveTexOrColor(params, "tex1", texMap, baseDir, Vec3f(0.15f));
                PbrtTexture t2 = ResolveTexOrColor(params, "tex2", texMap, baseDir, Vec3f(0.85f));
                float us = GetFloat(params, "uscale", 2.0f);
                float vs = GetFloat(params, "vscale", 2.0f);
                float ud = GetFloat(params, "udelta", 0.0f);
                float vd = GetFloat(params, "vdelta", 0.0f);
                HostTexture img;
                img.width = 256;
                img.height = 256;
                img.rgbaLinear.resize(static_cast<size_t>(256u) * 256u * 4u);
                for (uint32_t y = 0; y < 256; ++y) {
                    float v = (static_cast<float>(y) + 0.5f) / 256.0f;
                    int cy = static_cast<int>(std::floor(v * vs + vd));
                    for (uint32_t x = 0; x < 256; ++x) {
                        float u = (static_cast<float>(x) + 0.5f) / 256.0f;
                        int cx = static_cast<int>(std::floor(u * us + ud));
                        Vec3f col = ((cx + cy) & 1) ? EvalPbrtTexColor(t2, u, v)
                                                    : EvalPbrtTexColor(t1, u, v);
                        size_t idx = (static_cast<size_t>(y) * 256 + x) * 4;
                        img.rgbaLinear[idx + 0] = col.x;
                        img.rgbaLinear[idx + 1] = col.y;
                        img.rgbaLinear[idx + 2] = col.z;
                        img.rgbaLinear[idx + 3] = 1.0f;
                    }
                }
                pt.hasImage = true;
                pt.image = std::move(img);
            } else if (texType == "bilerp") {
                Vec3f v00 = GetSpectrum(params, "v00", baseDir, Vec3f(0.0f));
                Vec3f v01 = GetSpectrum(params, "v01", baseDir, Vec3f(1.0f));
                Vec3f v10 = GetSpectrum(params, "v10", baseDir, Vec3f(0.0f));
                Vec3f v11 = GetSpectrum(params, "v11", baseDir, Vec3f(1.0f));
                float us = GetFloat(params, "uscale", 1.0f);
                float vs = GetFloat(params, "vscale", 1.0f);
                float ud = GetFloat(params, "udelta", 0.0f);
                float vd = GetFloat(params, "vdelta", 0.0f);
                HostTexture img;
                img.width = 64;
                img.height = 64;
                img.rgbaLinear.resize(static_cast<size_t>(64u) * 64u * 4u);
                for (uint32_t y = 0; y < 64; ++y) {
                    float tv = ((static_cast<float>(y) + 0.5f) / 64.0f) * vs + vd;
                    tv = tv - std::floor(tv);
                    for (uint32_t x = 0; x < 64; ++x) {
                        float tu = ((static_cast<float>(x) + 0.5f) / 64.0f) * us + ud;
                        tu = tu - std::floor(tu);
                        Vec3f c = Lerp(tv, Lerp(tu, v00, v10), Lerp(tu, v01, v11));
                        size_t idx = (static_cast<size_t>(y) * 64 + x) * 4;
                        img.rgbaLinear[idx + 0] = c.x;
                        img.rgbaLinear[idx + 1] = c.y;
                        img.rgbaLinear[idx + 2] = c.z;
                        img.rgbaLinear[idx + 3] = 1.0f;
                    }
                }
                pt.hasImage = true;
                pt.image = std::move(img);
            } else if (texType == "scale") {
                PbrtTexture t1 = ResolveTexOrColor(params, "tex1", texMap, baseDir, Vec3f(1.0f));
                PbrtTexture t2 = ResolveTexOrColor(params, "tex2", texMap, baseDir, Vec3f(1.0f));
                if (!t1.hasImage && !t2.hasImage) {
                    pt.constColor = t1.constColor * t2.constColor;
                    pt.constFloat = t1.constFloat * t2.constFloat;
                } else {
                    uint32_t w = std::max(t1.hasImage ? t1.image.width : 1u,
                                          t2.hasImage ? t2.image.width : 1u);
                    uint32_t h = std::max(t1.hasImage ? t1.image.height : 1u,
                                          t2.hasImage ? t2.image.height : 1u);
                    HostTexture img;
                    img.width = w;
                    img.height = h;
                    img.wrap = t1.hasImage ? t1.image.wrap : t2.image.wrap;
                    img.rgbaLinear.resize(static_cast<size_t>(w) * h * 4);
                    for (uint32_t y = 0; y < h; ++y) {
                        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
                        for (uint32_t x = 0; x < w; ++x) {
                            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
                            Vec3f c = EvalPbrtTexColor(t1, u, v) * EvalPbrtTexColor(t2, u, v);
                            size_t idx = (static_cast<size_t>(y) * w + x) * 4;
                            img.rgbaLinear[idx + 0] = c.x;
                            img.rgbaLinear[idx + 1] = c.y;
                            img.rgbaLinear[idx + 2] = c.z;
                            img.rgbaLinear[idx + 3] = 1.0f;
                        }
                    }
                    pt.hasImage = true;
                    pt.image = std::move(img);
                }
            } else if (texType == "mix") {
                PbrtTexture t1 = ResolveTexOrColor(params, "tex1", texMap, baseDir, Vec3f(0.0f));
                PbrtTexture t2 = ResolveTexOrColor(params, "tex2", texMap, baseDir, Vec3f(1.0f));
                PbrtTexture amt = ResolveTexOrFloat(params, "amount", texMap, 0.5f);
                if (!t1.hasImage && !t2.hasImage && !amt.hasImage) {
                    float a = Clamp(amt.constFloat, 0.0f, 1.0f);
                    pt.constColor = Lerp(a, t1.constColor, t2.constColor);
                    pt.constFloat = Lerp(a, t1.constFloat, t2.constFloat);
                } else {
                    uint32_t w = std::max({t1.hasImage ? t1.image.width : 1u,
                                           t2.hasImage ? t2.image.width : 1u,
                                           amt.hasImage ? amt.image.width : 1u});
                    uint32_t h = std::max({t1.hasImage ? t1.image.height : 1u,
                                           t2.hasImage ? t2.image.height : 1u,
                                           amt.hasImage ? amt.image.height : 1u});
                    HostTexture img;
                    img.width = w;
                    img.height = h;
                    img.wrap = t1.hasImage ? t1.image.wrap
                                           : (t2.hasImage ? t2.image.wrap : amt.image.wrap);
                    img.rgbaLinear.resize(static_cast<size_t>(w) * h * 4);
                    for (uint32_t y = 0; y < h; ++y) {
                        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
                        for (uint32_t x = 0; x < w; ++x) {
                            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
                            float a = Clamp(EvalPbrtTexFloat(amt, u, v), 0.0f, 1.0f);
                            Vec3f c =
                                Lerp(a, EvalPbrtTexColor(t1, u, v), EvalPbrtTexColor(t2, u, v));
                            size_t idx = (static_cast<size_t>(y) * w + x) * 4;
                            img.rgbaLinear[idx + 0] = c.x;
                            img.rgbaLinear[idx + 1] = c.y;
                            img.rgbaLinear[idx + 2] = c.z;
                            img.rgbaLinear[idx + 3] = 1.0f;
                        }
                    }
                    pt.hasImage = true;
                    pt.image = std::move(img);
                }
            } else if (texType == "constant") {
                if (pt.isFloat) {
                    float val = GetFloat(params, "value", 1.0f);
                    pt.constColor = Vec3f(val);
                    pt.constFloat = val;
                } else {
                    pt.constColor = GetSpectrum(params, "value", baseDir, Vec3f(1.0f));
                    pt.constFloat = Luminance(pt.constColor);
                }
            }

            if (!texName.empty()) {
                texMap[texName] = std::move(pt);
            }
        } else if (cmd == "MakeNamedMaterial") {
            std::string name = (pos < tokens.size()) ? tokens[pos++].text : "";
            ParamMap params = ParseParams(tokens, pos);
            std::string type = GetString(params, "type", "matte");
            uint32_t mid = BuildPbrtMaterial(type, params, baseDir, texMap, namedMaterials, out);
            namedMaterials[name] = mid;
            PbrtMatDisplacement md = ExtractPbrtDisplacement(params);
            if (md.valid) matDisplacements[mid] = std::move(md);
        } else if (cmd == "NamedMaterial") {
            std::string name = (pos < tokens.size()) ? tokens[pos++].text : "";
            auto mit = namedMaterials.find(name);
            if (mit != namedMaterials.end()) {
                state.currentMatId = mit->second;
            }
        } else if (cmd == "Material") {
            std::string type = (pos < tokens.size()) ? tokens[pos++].text : "matte";
            ParamMap params = ParseParams(tokens, pos);
            state.currentMatId =
                BuildPbrtMaterial(type, params, baseDir, texMap, namedMaterials, out);
            PbrtMatDisplacement md = ExtractPbrtDisplacement(params);
            if (md.valid) matDisplacements[state.currentMatId] = std::move(md);
        } else if (cmd == "AreaLightSource") {
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kString) ++pos;
            ParamMap params = ParseParams(tokens, pos);
            Vec3f L = GetSpectrum(params, "L", baseDir, Vec3f(1.0f));
            Vec3f scale = GetSpectrum(params, "scale", baseDir, Vec3f(1.0f));
            state.areaLightEmission = L * scale;
            float avgScale = (scale.x + scale.y + scale.z) * (1.0f / 3.0f);
            state.areaLightSpdId = TryRegisterParamSpd(params, "L", baseDir, out, avgScale);
        } else if (cmd == "LightSource") {
            std::string ltype = ToLower((pos < tokens.size()) ? tokens[pos++].text : "");
            ParamMap params = ParseParams(tokens, pos);
            if (ltype == "infinite") {
                std::string mapName = GetString(params, "filename");
                if (mapName.empty()) mapName = GetString(params, "mapname");
                Vec3f L = GetSpectrum(params, "L", baseDir, Vec3f(1.0f));
                Vec3f scale = GetSpectrum(params, "scale", baseDir, Vec3f(1.0f));
                Vec3f tint = L * scale;

                auto pit = params.find("portal");
                if (pit != params.end() && pit->second.floats.size() >= 12u) {
                    const auto& pf = pit->second.floats;
                    Point3f p0 = state.ctm.TransformPoint(Point3f(pf[0], pf[1], pf[2]));
                    Point3f p1 = state.ctm.TransformPoint(Point3f(pf[3], pf[4], pf[5]));
                    Point3f p2 = state.ctm.TransformPoint(Point3f(pf[6], pf[7], pf[8]));
                    Point3f p3 = state.ctm.TransformPoint(Point3f(pf[9], pf[10], pf[11]));
                    GpuPortalLight portal = MakePortalLight(p0, p1, p2, p3);
                    if (portal.area > 1e-8f) {
                        out->portals.push_back(portal);
                    }
                }

                HostEnvMap loadedEnv;
                std::string envPath;
                bool haveEnv = false;
                if (!mapName.empty()) {
                    envPath = (baseDir / mapName).string();
                    haveEnv = LoadEnvMapFromFile(envPath, &loadedEnv);
                } else {
                    loadedEnv.width = 4u;
                    loadedEnv.height = 2u;
                    loadedEnv.rgbaFloat.assign(32ull, 1.0f);
                    haveEnv = true;
                }

                if (haveEnv) {
                    if (out->envMap.rgbaFloat.empty() && !out->usePhysicalSky) {
                        out->envMap = std::move(loadedEnv);
                        out->envMapPath = envPath;
                        out->envIntensity = 1.0f;
                        out->envTint = tint;
                        out->envLightToWorld = state.ctm;
                        out->hasEnvLightToWorld = true;
                    } else {
                        HostInfiniteLight il;
                        il.envMap = std::move(loadedEnv);
                        il.envMapPath = envPath;
                        il.intensity = 1.0f;
                        il.tint = tint;
                        il.lightToWorld = state.ctm;
                        il.hasMatrix = true;
                        out->infiniteLights.push_back(std::move(il));
                    }
                } else {
                    out->enableSky = true;
                    out->skyIntensity = std::max(0.01f, Luminance(tint));
                }
            } else if (ltype == "distant") {
                auto getPt = [&](const std::string& key, const Point3f& defPt) -> Point3f {
                    auto it = params.find(key);
                    if (it != params.end() && it->second.floats.size() >= 3u) {
                        return Point3f(it->second.floats[0], it->second.floats[1],
                                       it->second.floats[2]);
                    }
                    return defPt;
                };
                Point3f wFrom = state.ctm.TransformPoint(getPt("from", Point3f(0.0f, 0.0f, 0.0f)));
                Point3f wTo = state.ctm.TransformPoint(getPt("to", Point3f(0.0f, 0.0f, 1.0f)));
                Vec3f dir = wTo - wFrom;
                float lenSq = LengthSquared(dir);
                dir = (lenSq > 1e-12f) ? (dir / std::sqrt(lenSq)) : Vec3f(0.0f, -1.0f, 0.0f);
                Vec3f L = GetSpectrum(params, "L", baseDir, Vec3f(1.0f));
                Vec3f scale = GetSpectrum(params, "scale", baseDir, Vec3f(1.0f));
                GpuPunctualLight pl{};
                pl.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
                pl.direction = dir;
                pl.colorIntensity = L * scale;
                float avgScale = (scale.x + scale.y + scale.z) * (1.0f / 3.0f);
                pl.spdId = TryRegisterParamSpd(params, "L", baseDir, out, avgScale);
                out->punctualLights.push_back(pl);
            } else if (ltype == "point") {
                auto itF = params.find("from");
                Point3f pLocal = (itF != params.end() && itF->second.floats.size() >= 3u)
                                     ? Point3f(itF->second.floats[0], itF->second.floats[1],
                                               itF->second.floats[2])
                                     : Point3f(0.0f);
                Vec3f I = GetSpectrum(params, "I", baseDir,
                                      GetSpectrum(params, "L", baseDir, Vec3f(1.0f)));
                Vec3f scale = GetSpectrum(params, "scale", baseDir, Vec3f(1.0f));
                GpuPunctualLight pl{};
                pl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
                pl.position = state.ctm.TransformPoint(pLocal);
                pl.colorIntensity = I * scale;
                float avgScale = (scale.x + scale.y + scale.z) * (1.0f / 3.0f);
                pl.spdId = TryRegisterParamSpd(params, "I", baseDir, out, avgScale);
                if (pl.spdId < 0) {
                    pl.spdId = TryRegisterParamSpd(params, "L", baseDir, out, avgScale);
                }
                out->punctualLights.push_back(pl);
            } else if (ltype == "spot") {
                auto getPt = [&](const std::string& key, const Point3f& defPt) -> Point3f {
                    auto it = params.find(key);
                    if (it != params.end() && it->second.floats.size() >= 3u) {
                        return Point3f(it->second.floats[0], it->second.floats[1],
                                       it->second.floats[2]);
                    }
                    return defPt;
                };
                Point3f wFrom = state.ctm.TransformPoint(getPt("from", Point3f(0.0f, 0.0f, 0.0f)));
                Point3f wTo = state.ctm.TransformPoint(getPt("to", Point3f(0.0f, 0.0f, 1.0f)));
                Vec3f dir = wTo - wFrom;
                float lenSq = LengthSquared(dir);
                dir = (lenSq > 1e-12f) ? (dir / std::sqrt(lenSq)) : Vec3f(0.0f, 0.0f, 1.0f);
                float coneAngle = Clamp(GetFloat(params, "coneangle", 30.0f), 0.0f, 180.0f);
                float coneDelta = std::max(0.0f, GetFloat(params, "conedeltaangle", 5.0f));
                Vec3f I = GetSpectrum(params, "I", baseDir,
                                      GetSpectrum(params, "L", baseDir, Vec3f(1.0f)));
                Vec3f scale = GetSpectrum(params, "scale", baseDir, Vec3f(1.0f));
                GpuPunctualLight pl{};
                pl.type = static_cast<uint32_t>(PunctualLightType::kSpot);
                pl.position = wFrom;
                pl.direction = dir;
                pl.cosOuter = std::cos(Radians(coneAngle));
                pl.cosInner = std::cos(Radians(std::max(0.0f, coneAngle - coneDelta)));
                pl.colorIntensity = I * scale;
                float avgScale = (scale.x + scale.y + scale.z) * (1.0f / 3.0f);
                pl.spdId = TryRegisterParamSpd(params, "I", baseDir, out, avgScale);
                if (pl.spdId < 0) {
                    pl.spdId = TryRegisterParamSpd(params, "L", baseDir, out, avgScale);
                }
                out->punctualLights.push_back(pl);
            } else if (ltype == "goniometric") {
                std::string mapName = GetString(params, "filename");
                if (mapName.empty()) mapName = GetString(params, "mapname");
                Vec3f I = GetSpectrum(params, "I", baseDir,
                                      GetSpectrum(params, "L", baseDir, Vec3f(1.0f)));
                Vec3f scale = GetSpectrum(params, "scale", baseDir, Vec3f(1.0f));
                GpuPunctualLight pl{};
                pl.type = static_cast<uint32_t>(PunctualLightType::kPoint);
                pl.position = state.ctm.TransformPoint(Point3f(0.0f));
                Vec3f dir = state.ctm.TransformVector(Vec3f(0.0f, 0.0f, 1.0f));
                pl.direction =
                    (LengthSquared(dir) > 1e-12f) ? Normalize(dir) : Vec3f(0.0f, 0.0f, 1.0f);
                Vec3f eu = state.ctm.TransformVector(Vec3f(1.0f, 0.0f, 0.0f));
                pl.edgeU = (LengthSquared(eu) > 1e-12f) ? Normalize(eu) : Vec3f(1.0f, 0.0f, 0.0f);
                pl.colorIntensity = I * scale;
                float avgScale = (scale.x + scale.y + scale.z) * (1.0f / 3.0f);
                pl.spdId = TryRegisterParamSpd(params, "I", baseDir, out, avgScale);
                if (pl.spdId < 0) {
                    pl.spdId = TryRegisterParamSpd(params, "L", baseDir, out, avgScale);
                }
                if (!mapName.empty()) {
                    std::filesystem::path resolved = baseDir / mapName;
                    std::string ext = ToLower(resolved.extension().string());
                    HostTexture tex;
                    if (ext == ".ies") {
                        IESProfileInfo info{};
                        if (LoadIESProfileFromFile(resolved.string(), &tex, nullptr, &info, 0.0f,
                                                   baseDir.string())) {
                            int32_t texId = static_cast<int32_t>(out->textures.size());
                            out->textures.push_back(std::move(tex));
                            pl.SetProfileTexId(texId);
                            pl.flags |= kPunctualFlagScalarProfile;
                            pl.colorIntensity *= info.tiltMultiplier;
                        }
                    } else if (LoadTextureFromFile(resolved.string(), false, &tex)) {
                        tex.wrap = TextureWrap::kRepeat;
                        tex.wrapV = TextureWrap::kClamp;
                        int32_t texId = static_cast<int32_t>(out->textures.size());
                        out->textures.push_back(std::move(tex));
                        pl.SetProfileTexId(texId);
                    }
                }
                out->punctualLights.push_back(pl);
            } else if (ltype == "projection") {
                std::string mapName = GetString(params, "filename");
                if (mapName.empty()) mapName = GetString(params, "mapname");
                float fovDeg = Clamp(GetFloat(params, "fov", 45.0f), 0.1f, 179.0f);
                Vec3f I = GetSpectrum(params, "I", baseDir,
                                      GetSpectrum(params, "L", baseDir, Vec3f(1.0f)));
                Vec3f scale = GetSpectrum(params, "scale", baseDir, Vec3f(1.0f));
                GpuPunctualLight pl{};
                pl.type = static_cast<uint32_t>(PunctualLightType::kSpot);
                pl.flags |= kPunctualFlagGobo;
                pl.position = state.ctm.TransformPoint(Point3f(0.0f));
                Vec3f dir = state.ctm.TransformVector(Vec3f(0.0f, 0.0f, 1.0f));
                pl.direction =
                    (LengthSquared(dir) > 1e-12f) ? Normalize(dir) : Vec3f(0.0f, 0.0f, 1.0f);
                Vec3f eu = state.ctm.TransformVector(Vec3f(1.0f, 0.0f, 0.0f));
                pl.edgeU = (LengthSquared(eu) > 1e-12f) ? Normalize(eu) : Vec3f(1.0f, 0.0f, 0.0f);
                pl.cosOuter = std::cos(Radians(0.5f * fovDeg));
                pl.cosInner = pl.cosOuter;
                pl.goboRollRad = Radians(GetFloat(params, "roll", 0.0f));
                pl.colorIntensity = I * scale;
                float avgScale = (scale.x + scale.y + scale.z) * (1.0f / 3.0f);
                pl.spdId = TryRegisterParamSpd(params, "I", baseDir, out, avgScale);
                if (pl.spdId < 0) {
                    pl.spdId = TryRegisterParamSpd(params, "L", baseDir, out, avgScale);
                }
                float texAspect = 1.0f;
                if (!mapName.empty()) {
                    HostTexture tex;
                    if (LoadTextureFromFile((baseDir / mapName).string(), true, &tex)) {
                        tex.wrap = TextureWrap::kBlack;
                        tex.wrapV = TextureWrap::kBlack;
                        if (tex.height > 0u) {
                            texAspect =
                                static_cast<float>(tex.width) / static_cast<float>(tex.height);
                        }
                        int32_t texId = static_cast<int32_t>(out->textures.size());
                        out->textures.push_back(std::move(tex));
                        pl.SetProfileTexId(texId);
                    }
                }
                pl.goboAspect = std::max(1e-4f, GetFloat(params, "aspect", texAspect));
                out->punctualLights.push_back(pl);
            }
        } else if (cmd == "Shape") {
            std::string stype = ToLower((pos < tokens.size()) ? tokens[pos++].text : "");
            ParamMap params = ParseParams(tokens, pos);
            bool flipWinding = (Determinant3x3(state.ctm) < 0.0f) ^ state.reverseOrientation;

            uint32_t shapeMatId = state.currentMatId;
            if (!state.insideMedium.empty() || !state.outsideMedium.empty()) {
                int32_t inId = -1;
                int32_t outId = -1;
                if (!state.insideMedium.empty()) {
                    auto it = namedMedia.find(state.insideMedium);
                    if (it != namedMedia.end()) inId = static_cast<int32_t>(it->second);
                }
                if (!state.outsideMedium.empty()) {
                    auto it = namedMedia.find(state.outsideMedium);
                    if (it != namedMedia.end()) outId = static_cast<int32_t>(it->second);
                }
                if (inId >= 0 || outId >= 0) {
                    if (inId >= 0 && static_cast<size_t>(inId) < out->media.size()) {
                        out->media[static_cast<size_t>(inId)].isMeshBounded = 1u;
                    }
                    if (outId >= 0 && static_cast<size_t>(outId) < out->media.size()) {
                        out->media[static_cast<size_t>(outId)].isMeshBounded = 1u;
                    }
                    auto key = std::make_tuple(shapeMatId, inId, outId);
                    auto cit = mediumMatCache.find(key);
                    if (cit != mediumMatCache.end()) {
                        shapeMatId = cit->second;
                    } else if (shapeMatId < out->materials.size()) {
                        GpuMaterial clonedMat = out->materials[shapeMatId];
                        clonedMat.flags |= kMatFlagHasExt;
                        GpuMaterialExt defExt{};
                        InitDefaultMaterialExt(&defExt);
                        GpuMaterialExt clonedExt = (shapeMatId < out->materialExt.size())
                                                       ? out->materialExt[shapeMatId]
                                                       : defExt;
                        clonedExt.insideMediumId = inId;
                        clonedExt.outsideMediumId = outId;
                        if (out->materialExt.size() < out->materials.size()) {
                            out->materialExt.resize(out->materials.size(), defExt);
                        }
                        uint32_t newMatId = static_cast<uint32_t>(out->materials.size());
                        out->materials.push_back(clonedMat);
                        out->materialExt.push_back(clonedExt);
                        if (!out->materialSpectral.empty()) {
                            GpuMaterialSpectral clonedSpec =
                                (shapeMatId < out->materialSpectral.size())
                                    ? out->materialSpectral[shapeMatId]
                                    : GpuMaterialSpectral{};
                            if (out->materialSpectral.size() < newMatId) {
                                out->materialSpectral.resize(newMatId, GpuMaterialSpectral{});
                            }
                            out->materialSpectral.push_back(clonedSpec);
                        }
                        mediumMatCache[key] = newMatId;
                        shapeMatId = newMatId;
                    }
                }
            }

            size_t prevAreaCount = out->areaLights.size();
            size_t prevTriCount = out->mesh.geom.size();
            size_t prevObjTriCount = (objCapture != nullptr) ? objCapture->size() : 0u;
            if (stype == "plymesh") {
                std::string fname = GetString(params, "filename");
                if (!fname.empty()) {
                    if (objCapture == nullptr) {
                        LoadPlyMesh((baseDir / fname).string(), state.ctm, shapeMatId,
                                    state.areaLightEmission, out, flipWinding,
                                    state.reverseOrientation);
                    } else {
                        SceneData tmp;
                        tmp.materials = out->materials;
                        if (LoadPlyMesh((baseDir / fname).string(), state.ctm, shapeMatId,
                                        state.areaLightEmission, &tmp, flipWinding,
                                        state.reverseOrientation)) {
                            for (size_t k = 0; k < tmp.mesh.geom.size(); ++k) {
                                const auto& tg = tmp.mesh.geom[k];
                                const auto& ts = tmp.mesh.shading[k];
                                Vec3f em = (ts.lightId >= 0) ? tmp.areaLights[ts.lightId].radiance
                                                             : Vec3f(0.0f);
                                objCapture->push_back({tg.v0, tg.v1, tg.v2, ts.n0, ts.n1, ts.n2,
                                                       ts.uv0, ts.uv1, ts.uv2, ts.matId, em});
                            }
                        }
                    }
                }
            } else if (stype == "trianglemesh") {
                auto pit = params.find("P");
                auto iit = params.find("indices");
                if (pit != params.end() && iit != params.end()) {
                    const auto& P = pit->second.floats;
                    const auto& Idx = iit->second.ints;
                    size_t numVerts = P.size() / 3;
                    Mat4f inv = state.ctm.Inverse();

                    std::vector<Point3f> xPos(numVerts);
                    for (size_t v = 0; v < numVerts; ++v) {
                        xPos[v] = state.ctm.TransformPoint(
                            Point3f(P[v * 3 + 0], P[v * 3 + 1], P[v * 3 + 2]));
                    }

                    std::vector<Normal3f> xNorm;
                    auto nit = params.find("N");
                    if (nit != params.end() && nit->second.floats.size() >= numVerts * 3) {
                        xNorm.resize(numVerts);
                        for (size_t v = 0; v < numVerts; ++v) {
                            xNorm[v] =
                                state.ctm.TransformNormal(Normal3f(nit->second.floats[v * 3 + 0],
                                                                   nit->second.floats[v * 3 + 1],
                                                                   nit->second.floats[v * 3 + 2]),
                                                          inv);
                        }
                    }

                    std::vector<Vec2f> uvs(numVerts, Vec2f(0.0f));
                    auto uvit = params.find("uv");
                    if (uvit == params.end()) uvit = params.find("st");
                    if (uvit != params.end() && uvit->second.floats.size() >= numVerts * 2) {
                        for (size_t v = 0; v < numVerts; ++v) {
                            uvs[v] = Vec2f(uvit->second.floats[v * 2 + 0],
                                           uvit->second.floats[v * 2 + 1]);
                        }
                    }

                    for (size_t t = 0; t + 2 < Idx.size(); t += 3) {
                        int i0 = Idx[t + 0];
                        int i1 = Idx[t + 1];
                        int i2 = Idx[t + 2];
                        if (i0 < 0 || i1 < 0 || i2 < 0) continue;
                        if (static_cast<size_t>(i0) >= numVerts ||
                            static_cast<size_t>(i1) >= numVerts ||
                            static_cast<size_t>(i2) >= numVerts) {
                            continue;
                        }
                        if (flipWinding) std::swap(i1, i2);
                        const Point3f& v0 = xPos[i0];
                        const Point3f& v1 = xPos[i1];
                        const Point3f& v2 = xPos[i2];
                        Normal3f flatN;
                        if (!ComputeTriangleGeomNormal(v0, v1, v2, &flatN)) continue;
                        Normal3f n0 = xNorm.empty() ? flatN : xNorm[i0];
                        Normal3f n1 = xNorm.empty() ? flatN : xNorm[i1];
                        Normal3f n2 = xNorm.empty() ? flatN : xNorm[i2];
                        EmitTriTarget(out, objCapture, v0, v1, v2, n0, n1, n2, uvs[i0], uvs[i1],
                                      uvs[i2], shapeMatId, state.areaLightEmission);
                    }
                }
            } else if (stype == "loopsubdiv") {
                auto pit = params.find("P");
                auto iit = params.find("indices");
                if (pit != params.end() && iit != params.end()) {
                    const auto& P = pit->second.floats;
                    const auto& Idx = iit->second.ints;
                    const size_t numVerts = P.size() / 3u;
                    int levels = GetInt(params, "levels", GetInt(params, "nlevels", 3));
                    levels = std::max(0, levels);

                    HostPolyMesh poly;
                    poly.positions.resize(numVerts);
                    for (size_t v = 0u; v < numVerts; ++v) {
                        poly.positions[v] = Point3f(P[v * 3u + 0u], P[v * 3u + 1u], P[v * 3u + 2u]);
                    }

                    const auto nit = params.find("N");
                    const bool hasN =
                        (nit != params.end() && nit->second.floats.size() >= numVerts * 3u);
                    auto uvit = params.find("uv");
                    if (uvit == params.end()) uvit = params.find("st");
                    const bool hasUv =
                        (uvit != params.end() && uvit->second.floats.size() >= numVerts * 2u);

                    for (size_t t = 0u; t + 2u < Idx.size(); t += 3u) {
                        int i0 = Idx[t + 0u];
                        int i1 = Idx[t + 1u];
                        int i2 = Idx[t + 2u];
                        if (i0 < 0 || i1 < 0 || i2 < 0) continue;
                        if (static_cast<size_t>(i0) >= numVerts ||
                            static_cast<size_t>(i1) >= numVerts ||
                            static_cast<size_t>(i2) >= numVerts) {
                            continue;
                        }
                        if (flipWinding) std::swap(i1, i2);
                        poly.faceVertexCounts.push_back(3u);
                        poly.faceVertexIndices.push_back(static_cast<uint32_t>(i0));
                        poly.faceVertexIndices.push_back(static_cast<uint32_t>(i1));
                        poly.faceVertexIndices.push_back(static_cast<uint32_t>(i2));
                        poly.faceMatIds.push_back(shapeMatId);
                        if (hasN) {
                            for (int vi : {i0, i1, i2}) {
                                size_t vu = static_cast<size_t>(vi);
                                poly.fvNormals.push_back(
                                    Normalize(Normal3f(nit->second.floats[vu * 3u + 0u],
                                                       nit->second.floats[vu * 3u + 1u],
                                                       nit->second.floats[vu * 3u + 2u])));
                            }
                        }
                        if (hasUv) {
                            for (int vi : {i0, i1, i2}) {
                                size_t vu = static_cast<size_t>(vi);
                                poly.fvUvs.emplace_back(uvit->second.floats[vu * 2u + 0u],
                                                        uvit->second.floats[vu * 2u + 1u]);
                            }
                        }
                    }

                    SubdivOptions sOpts;
                    sOpts.scheme = SubdivScheme::kLoop;
                    sOpts.levels = static_cast<uint32_t>(levels);
                    sOpts.preserveHardEdges = hasN;
                    HostPolyMesh subPoly = SubdivideLoopPolyMesh(poly, sOpts);
                    HostTriangleMesh triMesh =
                        TriangulatePolyMesh(subPoly, sOpts.preserveHardEdges);

                    Mat4f inv = state.ctm.Inverse();
                    for (size_t k = 0u; k < triMesh.geom.size(); ++k) {
                        const TriGeom& tg = triMesh.geom[k];
                        const TriShading& ts = triMesh.shading[k];
                        Point3f v0 = state.ctm.TransformPoint(tg.v0);
                        Point3f v1 = state.ctm.TransformPoint(tg.v1);
                        Point3f v2 = state.ctm.TransformPoint(tg.v2);
                        Normal3f n0 = state.ctm.TransformNormal(ts.n0, inv);
                        Normal3f n1 = state.ctm.TransformNormal(ts.n1, inv);
                        Normal3f n2 = state.ctm.TransformNormal(ts.n2, inv);
                        if (state.reverseOrientation) {
                            n0 = -n0;
                            n1 = -n1;
                            n2 = -n2;
                        }
                        EmitTriTarget(out, objCapture, v0, v1, v2, n0, n1, n2, ts.uv0, ts.uv1,
                                      ts.uv2, shapeMatId, state.areaLightEmission);
                    }
                }
            } else {
                auto pushExtraTransform = [&](const Mat4f& o2w) -> uint32_t {
                    uint32_t idx = static_cast<uint32_t>(out->extraPrimTransforms.size());
                    GpuExtraPrimTransform xf{};
                    Mat4f inv = o2w.Inverse();
                    for (int k = 0; k < 12; ++k) {
                        xf.objToWorld[k] = o2w.m[k];
                        xf.worldToObj[k] = inv.m[k];
                    }
                    out->extraPrimTransforms.push_back(xf);
                    return idx;
                };
                if (stype == "sphere") {
                    float radius = GetFloat(params, "radius", 1.0f);
                    float zmin = GetFloat(params, "zmin", -radius);
                    float zmax = GetFloat(params, "zmax", radius);
                    float phimaxDeg = GetFloat(params, "phimax", 360.0f);
                    const bool isPartial = (zmin > -radius + 1e-5f || zmax < radius - 1e-5f ||
                                            phimaxDeg < 360.0f - 1e-3f);
                    if (isPartial && objCapture == nullptr &&
                        Luminance(state.areaLightEmission) <= 0.0f) {
                        GpuAnalyticPrim ap{};
                        ap.type = static_cast<uint32_t>(AnalyticPrimType::kPartialSphere);
                        ap.matId = shapeMatId;
                        ap.flags = state.reverseOrientation ? kAnalyticFlagReverseOrientation : 0u;
                        ap.objectId = 0u;
                        ap.p0 = radius;
                        ap.p1 = zmin;
                        ap.p2 = zmax;
                        ap.p3 = Radians(phimaxDeg);
                        ap.transformIdx = pushExtraTransform(state.ctm);
                        ap.motionIdx = 0xFFFFFFFFu;
                        out->analyticPrims.push_back(ap);
                    } else {
                        constexpr int kSegU = 48;
                        constexpr int kSegV = 24;
                        Mat4f inv = state.ctm.Inverse();
                        for (int iv = 0; iv < kSegV; ++iv) {
                            float v0 = static_cast<float>(iv) / static_cast<float>(kSegV);
                            float v1 = static_cast<float>(iv + 1) / static_cast<float>(kSegV);
                            for (int iu = 0; iu < kSegU; ++iu) {
                                float u0 = static_cast<float>(iu) / static_cast<float>(kSegU);
                                float u1 = static_cast<float>(iu + 1) / static_cast<float>(kSegU);
                                auto pt = [&](float u, float v) {
                                    float phi = 2.0f * kPi * u;
                                    float theta = kPi * v;
                                    float st = sinf(theta);
                                    Vec3f d(st * cosf(phi), cosf(theta), st * sinf(phi));
                                    Normal3f n = state.ctm.TransformNormal(d, inv);
                                    if (state.reverseOrientation) n = -n;
                                    return std::pair<Point3f, Normal3f>{
                                        state.ctm.TransformPoint(d * radius), n};
                                };
                                auto [p00, n00] = pt(u0, v0);
                                auto [p10, n10] = pt(u1, v0);
                                auto [p11, n11] = pt(u1, v1);
                                auto [p01, n01] = pt(u0, v1);
                                auto emit = [&](const Point3f& a, const Point3f& b,
                                                const Point3f& c, const Normal3f& na,
                                                const Normal3f& nb, const Normal3f& nc,
                                                const Vec2f& ta, const Vec2f& tb, const Vec2f& tc) {
                                    Normal3f gn;
                                    if (!ComputeTriangleGeomNormal(a, b, c, &gn)) return;
                                    if (Dot(gn, na + nb + nc) < 0.0f) {
                                        EmitTriTarget(out, objCapture, a, c, b, na, nc, nb, ta, tc,
                                                      tb, shapeMatId, state.areaLightEmission);
                                    } else {
                                        EmitTriTarget(out, objCapture, a, b, c, na, nb, nc, ta, tb,
                                                      tc, shapeMatId, state.areaLightEmission);
                                    }
                                };
                                if (iv > 0)
                                    emit(p00, p11, p10, n00, n11, n10, {u0, v0}, {u1, v1},
                                         {u1, v0});
                                if (iv < kSegV - 1)
                                    emit(p00, p01, p11, n00, n01, n11, {u0, v0}, {u0, v1},
                                         {u1, v1});
                            }
                        }
                    }
                } else if (stype == "curve") {
                    auto pit = params.find("P");
                    float w0 = GetFloat(params, "width0", GetFloat(params, "width", 0.02f));
                    float w1 = GetFloat(params, "width1", GetFloat(params, "width", 0.005f));
                    std::string basisStr = ToLower(GetString(params, "basis", "bezier"));
                    std::string typeStr = ToLower(GetString(params, "type", "cylinder"));
                    CurveBasis basis = CurveBasis::kBezier;
                    if (basisStr == "bspline") {
                        basis = CurveBasis::kBSpline;
                    } else if (basisStr == "catmullrom" || basisStr == "catmull-rom") {
                        basis = CurveBasis::kCatmullRom;
                    }
                    CurveType ctype = CurveType::kCylinder;
                    if (typeStr == "flat") {
                        ctype = CurveType::kFlat;
                    } else if (typeStr == "ribbon") {
                        ctype = CurveType::kRibbon;
                    }
                    auto nit = params.find("N");
                    const bool hasRibbonN = (ctype == CurveType::kRibbon && nit != params.end() &&
                                             nit->second.floats.size() >= 6);
                    Mat4f inv = state.ctm.Inverse();
                    if (pit != params.end() && pit->second.floats.size() >= 12) {
                        const auto& P = pit->second.floats;
                        const size_t stride = (basis == CurveBasis::kBezier) ? 9u : 3u;
                        const size_t nSegs = (P.size() - 12u) / stride + 1u;
                        for (size_t seg = 0; seg < nSegs; ++seg) {
                            size_t k = seg * stride;
                            if (k + 11 >= P.size()) break;
                            float u0 = static_cast<float>(seg) / static_cast<float>(nSegs);
                            float u1 = static_cast<float>(seg + 1u) / static_cast<float>(nSegs);
                            GpuCurve cv{};
                            cv.p0 = state.ctm.TransformPoint(Point3f(P[k + 0], P[k + 1], P[k + 2]));
                            cv.p1 = state.ctm.TransformPoint(Point3f(P[k + 3], P[k + 4], P[k + 5]));
                            cv.p2 = state.ctm.TransformPoint(Point3f(P[k + 6], P[k + 7], P[k + 8]));
                            cv.p3 =
                                state.ctm.TransformPoint(Point3f(P[k + 9], P[k + 10], P[k + 11]));
                            cv.w0 = Lerp(u0, w0, w1);
                            cv.w1 = Lerp(u1, w0, w1);
                            cv.matId = shapeMatId;
                            cv.flags = PackCurveFlags(basis, ctype);
                            if (hasRibbonN || !out->curveExts.empty()) {
                                GpuCurveExt defExt{};
                                defExt.n0 = Normal3f(0.0f, 1.0f, 0.0f);
                                defExt.transformIdx = 0xFFFFFFFFu;
                                defExt.n1 = Normal3f(0.0f, 1.0f, 0.0f);
                                defExt.motionIdx = 0xFFFFFFFFu;
                                if (out->curveExts.size() < out->curves.size()) {
                                    out->curveExts.resize(out->curves.size(), defExt);
                                }
                                GpuCurveExt ext = defExt;
                                if (hasRibbonN) {
                                    const auto& N = nit->second.floats;
                                    size_t nCount = N.size() / 3u;
                                    size_t idx0 = std::min(seg, nCount - 1u);
                                    size_t idx1 = std::min(seg + 1u, nCount - 1u);
                                    ext.n0 = state.ctm.TransformNormal(
                                        Normal3f(N[idx0 * 3 + 0], N[idx0 * 3 + 1], N[idx0 * 3 + 2]),
                                        inv);
                                    ext.n1 = state.ctm.TransformNormal(
                                        Normal3f(N[idx1 * 3 + 0], N[idx1 * 3 + 1], N[idx1 * 3 + 2]),
                                        inv);
                                }
                                out->curveExts.push_back(ext);
                            }
                            out->curves.push_back(cv);
                        }
                    }
                } else if (stype == "cylinder") {
                    float radius = GetFloat(params, "radius", 1.0f);
                    float zmin = GetFloat(params, "zmin", -1.0f);
                    float zmax = GetFloat(params, "zmax", 1.0f);
                    float phimaxDeg = GetFloat(params, "phimax", 360.0f);
                    GpuAnalyticPrim ap{};
                    ap.type = static_cast<uint32_t>(AnalyticPrimType::kCylinder);
                    ap.matId = shapeMatId;
                    ap.flags = state.reverseOrientation ? kAnalyticFlagReverseOrientation : 0u;
                    ap.objectId = 0u;
                    ap.p0 = radius;
                    ap.p1 = zmin;
                    ap.p2 = zmax;
                    ap.p3 = Radians(phimaxDeg);
                    ap.transformIdx = pushExtraTransform(state.ctm);
                    ap.motionIdx = 0xFFFFFFFFu;
                    out->analyticPrims.push_back(ap);
                } else if (stype == "cone") {
                    float radius = GetFloat(params, "radius", 1.0f);
                    float height = GetFloat(params, "height", 1.0f);
                    float phimaxDeg = GetFloat(params, "phimax", 360.0f);
                    GpuAnalyticPrim ap{};
                    ap.type = static_cast<uint32_t>(AnalyticPrimType::kCone);
                    ap.matId = shapeMatId;
                    ap.flags = state.reverseOrientation ? kAnalyticFlagReverseOrientation : 0u;
                    ap.objectId = 0u;
                    ap.p0 = radius;
                    ap.p1 = height;
                    ap.p2 = Radians(phimaxDeg);
                    ap.p3 = 0.0f;
                    ap.transformIdx = pushExtraTransform(state.ctm);
                    ap.motionIdx = 0xFFFFFFFFu;
                    out->analyticPrims.push_back(ap);
                } else if (stype == "paraboloid") {
                    float radius = GetFloat(params, "radius", 1.0f);
                    float zmin = GetFloat(params, "zmin", 0.0f);
                    float zmax = GetFloat(params, "zmax", 1.0f);
                    float phimaxDeg = GetFloat(params, "phimax", 360.0f);
                    GpuAnalyticPrim ap{};
                    ap.type = static_cast<uint32_t>(AnalyticPrimType::kParaboloid);
                    ap.matId = shapeMatId;
                    ap.flags = state.reverseOrientation ? kAnalyticFlagReverseOrientation : 0u;
                    ap.objectId = 0u;
                    ap.p0 = radius;
                    ap.p1 = zmin;
                    ap.p2 = zmax;
                    ap.p3 = Radians(phimaxDeg);
                    ap.transformIdx = pushExtraTransform(state.ctm);
                    ap.motionIdx = 0xFFFFFFFFu;
                    out->analyticPrims.push_back(ap);
                } else if (stype == "disk") {
                    float radius = GetFloat(params, "radius", 1.0f);
                    float height = GetFloat(params, "height", 0.0f);
                    float innerRadius = GetFloat(params, "innerradius", 0.0f);
                    float phimaxDeg = GetFloat(params, "phimax", 360.0f);
                    const bool isPartialDisk = (innerRadius > 1e-5f || phimaxDeg < 360.0f - 1e-3f);
                    if (isPartialDisk && objCapture == nullptr &&
                        Luminance(state.areaLightEmission) <= 0.0f) {
                        GpuAnalyticPrim ap{};
                        ap.type = static_cast<uint32_t>(AnalyticPrimType::kDisk);
                        ap.matId = shapeMatId;
                        ap.flags = state.reverseOrientation ? kAnalyticFlagReverseOrientation : 0u;
                        ap.objectId = 0u;
                        ap.p0 = height;
                        ap.p1 = radius;
                        ap.p2 = innerRadius;
                        ap.p3 = Radians(phimaxDeg);
                        ap.transformIdx = pushExtraTransform(state.ctm);
                        ap.motionIdx = 0xFFFFFFFFu;
                        out->analyticPrims.push_back(ap);
                    } else {
                        constexpr int kSeg = 32;
                        Mat4f inv = state.ctm.Inverse();
                        Point3f center = state.ctm.TransformPoint(Point3f(0.0f, 0.0f, height));
                        Normal3f n = state.ctm.TransformNormal(
                            Normal3f(0.0f, 0.0f, state.reverseOrientation ? -1.0f : 1.0f), inv);
                        for (int i = 0; i < kSeg; ++i) {
                            float a0 =
                                2.0f * kPi * static_cast<float>(i) / static_cast<float>(kSeg);
                            float a1 =
                                2.0f * kPi * static_cast<float>(i + 1) / static_cast<float>(kSeg);
                            Point3f p0 = state.ctm.TransformPoint(
                                Point3f(radius * cosf(a0), radius * sinf(a0), height));
                            Point3f p1 = state.ctm.TransformPoint(
                                Point3f(radius * cosf(a1), radius * sinf(a1), height));
                            if (flipWinding) {
                                EmitTriTarget(out, objCapture, center, p1, p0, n, n, n,
                                              {0.5f, 0.5f},
                                              {0.5f + 0.5f * cosf(a1), 0.5f + 0.5f * sinf(a1)},
                                              {0.5f + 0.5f * cosf(a0), 0.5f + 0.5f * sinf(a0)},
                                              shapeMatId, state.areaLightEmission);
                            } else {
                                EmitTriTarget(out, objCapture, center, p0, p1, n, n, n,
                                              {0.5f, 0.5f},
                                              {0.5f + 0.5f * cosf(a0), 0.5f + 0.5f * sinf(a0)},
                                              {0.5f + 0.5f * cosf(a1), 0.5f + 0.5f * sinf(a1)},
                                              shapeMatId, state.areaLightEmission);
                            }
                        }
                    }
                }
            }
            PbrtMatDisplacement shapeDisp = ExtractPbrtDisplacement(params);
            if (!shapeDisp.valid) {
                auto mdit = matDisplacements.find(shapeMatId);
                if (mdit != matDisplacements.end()) {
                    shapeDisp = mdit->second;
                    if (params.find("displacementscale") != params.end()) {
                        shapeDisp.scale = GetFloat(params, "displacementscale", shapeDisp.scale);
                    }
                }
            }
            if (shapeDisp.valid) {
                HostTexture dispTex;
                if (ResolvePbrtDisplacementTexture(shapeDisp, texMap, baseDir, &dispTex)) {
                    DisplacementOptions dOpts;
                    dOpts.scale = shapeDisp.scale;
                    dOpts.midlevel = shapeDisp.midlevel;
                    dOpts.recomputeNormals = true;
                    if (objCapture == nullptr && out->mesh.geom.size() > prevTriCount) {
                        size_t sliceN = out->mesh.geom.size() - prevTriCount;
                        HostTriangleMesh slice;
                        slice.geom.assign(out->mesh.geom.begin() +
                                              static_cast<std::ptrdiff_t>(prevTriCount),
                                          out->mesh.geom.end());
                        slice.shading.assign(out->mesh.shading.begin() +
                                                 static_cast<std::ptrdiff_t>(prevTriCount),
                                             out->mesh.shading.end());
                        DisplaceMesh(&slice, dispTex, dOpts);
                        for (size_t k = 0u; k < sliceN; ++k) {
                            out->mesh.geom[prevTriCount + k] = slice.geom[k];
                            out->mesh.shading[prevTriCount + k] = slice.shading[k];
                            int32_t lid = slice.shading[k].lightId;
                            if (lid >= 0 && static_cast<size_t>(lid) < out->areaLights.size()) {
                                GpuAreaLight& al = out->areaLights[static_cast<size_t>(lid)];
                                al.v0 = slice.geom[k].v0;
                                al.v1 = slice.geom[k].v1;
                                al.v2 = slice.geom[k].v2;
                                Vec3f gn;
                                float a2 = 0.0f;
                                if (ComputeTriangleGeomNormal(al.v0, al.v1, al.v2, &gn, &a2)) {
                                    al.normal = gn;
                                    al.area = 0.5f * a2;
                                    al.power = (al.IsDoubleSided() ? 2.0f : 1.0f) * kPi * al.area *
                                               Luminance(al.radiance);
                                }
                            }
                        }
                    } else if (objCapture != nullptr && objCapture->size() > prevObjTriCount) {
                        size_t sliceN = objCapture->size() - prevObjTriCount;
                        HostTriangleMesh slice;
                        slice.geom.resize(sliceN);
                        slice.shading.resize(sliceN);
                        for (size_t k = 0u; k < sliceN; ++k) {
                            const ObjectTri& ot = (*objCapture)[prevObjTriCount + k];
                            slice.geom[k].v0 = ot.v0;
                            slice.geom[k].v1 = ot.v1;
                            slice.geom[k].v2 = ot.v2;
                            slice.shading[k].n0 = ot.n0;
                            slice.shading[k].n1 = ot.n1;
                            slice.shading[k].n2 = ot.n2;
                            slice.shading[k].uv0 = ot.uv0;
                            slice.shading[k].uv1 = ot.uv1;
                            slice.shading[k].uv2 = ot.uv2;
                            slice.shading[k].matId = ot.matId;
                        }
                        DisplaceMesh(&slice, dispTex, dOpts);
                        for (size_t k = 0u; k < sliceN; ++k) {
                            ObjectTri& ot = (*objCapture)[prevObjTriCount + k];
                            ot.v0 = slice.geom[k].v0;
                            ot.v1 = slice.geom[k].v1;
                            ot.v2 = slice.geom[k].v2;
                            ot.n0 = slice.shading[k].n0;
                            ot.n1 = slice.shading[k].n1;
                            ot.n2 = slice.shading[k].n2;
                        }
                    }
                }
            }

            if (state.areaLightSpdId >= 0 && objCapture == nullptr) {
                for (size_t li = prevAreaCount; li < out->areaLights.size(); ++li) {
                    out->areaLights[li].spdId = state.areaLightSpdId;
                }
            }
        }
    }

    return !out->mesh.geom.empty() || !out->curves.empty() || !out->spherePrims.empty() ||
           !out->analyticPrims.empty() || !out->media.empty();
}

} // namespace pbrt
