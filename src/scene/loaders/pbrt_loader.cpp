#include "scene/loaders/pbrt_loader.hpp"

#include "camera/lens_presets.hpp"
#include "core/io_utils.hpp"
#include "core/transform.hpp"
#include "lights/ies_loader.hpp"
#include "materials/microfacet.cuh"
#include "media/volume_grid.hpp"
#include "scene/loaders/loader_utils.hpp"
#include "scene/loaders/ply_loader.hpp"
#include "scene/scene_geometry.hpp"
#include "scene/scene_loader.hpp"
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
    return ToLowerAscii(std::move(s));
}

bool TokenizeFile(const std::filesystem::path& filePath, std::vector<Token>& outTokens) {
    std::string src;
    if (!ReadTextFile(filePath.string(), &src)) {
        std::fprintf(stderr, "[PBRT] Failed to open %s\n", filePath.string().c_str());
        return false;
    }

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
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double sumY = 0.0;
    for (size_t i = 0; i < kCieSamples; ++i) {
        const float lambdaNm = kCieLambdaMin + static_cast<float>(i) * kCieLambdaStep;
        const double normRad = static_cast<double>(EvalBlackbodyNormalized(tempK, lambdaNm));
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

Point3f GetPoint3(const ParamMap& p, const std::string& k, const Point3f& defPt) {
    auto it = p.find(k);
    if (it != p.end() && it->second.floats.size() >= 3u) {
        return Point3f(it->second.floats[0], it->second.floats[1], it->second.floats[2]);
    }
    return defPt;
}

// ---------------------------------------------------------------------------
// Camera & Transform Helpers
// ---------------------------------------------------------------------------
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
    bool hasImageSpec = false;
    std::string imagePath;
    bool imageGamma = true;
    TextureWrap wrap = TextureWrap::kRepeat;
    TextureFilter filter = TextureFilter::kLinear;
    float scaleVal = 1.0f;
    float uscale = 1.0f;
    float vscale = 1.0f;
    float udelta = 0.0f;
    float vdelta = 0.0f;

    bool hasImage = false;
    HostTexture image;
    Vec3f constColor{1.0f};
    float constFloat = 1.0f;
    int32_t uploadedId = -1;
    int32_t procNodeId = -1;
    bool isConstNode = false;

    bool HasImageTransform() const {
        return std::fabs(scaleVal - 1.0f) > 1e-5f || std::fabs(uscale - 1.0f) > 1e-5f ||
               std::fabs(vscale - 1.0f) > 1e-5f || std::fabs(udelta) > 1e-5f ||
               std::fabs(vdelta) > 1e-5f;
    }
    bool IsProceduralGraph() const {
        return procNodeId >= 0 && !isConstNode && !hasImageSpec && !hasImage;
    }
};

using PbrtTexMap = std::unordered_map<std::string, PbrtTexture>;

int32_t EnsurePbrtImageUploaded(PbrtTexture& t, const std::filesystem::path& baseDir,
                                SceneTextureCache& texCache, SceneData* out,
                                TextureMipMode mipMode = TextureMipMode::kStandard) {
    if (out == nullptr) return -1;
    if (t.hasImageSpec) {
        if (mipMode == TextureMipMode::kStandard && t.uploadedId >= 0) {
            return t.uploadedId;
        }
        const int32_t id = LoadSceneTextureRelativeOrRaw(texCache, t.imagePath, baseDir,
                                                         t.imageGamma, &out->textures, t.wrap,
                                                         TextureWrap::kSameAsU, t.filter, mipMode);
        if (mipMode == TextureMipMode::kStandard && id >= 0) {
            t.uploadedId = id;
        }
        return id;
    }
    if (!t.hasImage) return -1;
    if (t.uploadedId >= 0 && static_cast<size_t>(t.uploadedId) < out->textures.size()) {
        if (mipMode != TextureMipMode::kStandard) {
            out->textures[static_cast<size_t>(t.uploadedId)].mipMode = mipMode;
        }
        return t.uploadedId;
    }
    HostTexture copy = t.image;
    copy.mipMode = mipMode;
    const int32_t id = static_cast<int32_t>(out->textures.size());
    out->textures.push_back(std::move(copy));
    t.uploadedId = id;
    return id;
}

const HostTexture* GetPbrtTexImage(const PbrtTexture& t, const SceneData& scene) {
    if (t.uploadedId >= 0 && static_cast<size_t>(t.uploadedId) < scene.textures.size()) {
        return &scene.textures[static_cast<size_t>(t.uploadedId)];
    }
    if (t.hasImage && t.image.Valid()) return &t.image;
    return nullptr;
}

float EvalPbrtTexFloat(const PbrtTexture& t, const SceneData& scene, float u, float v) {
    const HostTexture* img = GetPbrtTexImage(t, scene);
    if (img == nullptr) return t.constFloat;
    Vec4f c = (t.uploadedId >= 0)
                  ? SampleSceneTextureBilinear(scene.textures, t.uploadedId, Vec2f(u, v))
                  : img->SampleBilinear(Vec2f(u, v));
    return t.isFloat ? c.x : Luminance({c.x, c.y, c.z});
}

PbrtTexture MakeConstFloatTex(float f) {
    PbrtTexture t;
    t.isFloat = true;
    t.constColor = Vec3f(f);
    t.constFloat = f;
    return t;
}

int32_t EnsurePbrtProcNode(PbrtTexture& t, const std::filesystem::path& baseDir,
                           SceneTextureCache& texCache, SceneData* out,
                           TextureMipMode mipMode = TextureMipMode::kStandard) {
    if (out == nullptr) return -1;
    if (t.procNodeId >= 0 && mipMode == TextureMipMode::kStandard) {
        return t.procNodeId;
    }
    ProceduralGraphBuilder builder(&out->proceduralNodes, &out->proceduralRampStops);
    if (t.hasImageSpec || t.hasImage) {
        const int32_t texId = EnsurePbrtImageUploaded(t, baseDir, texCache, out, mipMode);
        if (texId < 0) {
            return builder.EmitConstant(t.constColor, t.constFloat);
        }
        int32_t uvNode = -1;
        if (std::fabs(t.uscale - 1.0f) > 1e-5f || std::fabs(t.vscale - 1.0f) > 1e-5f ||
            std::fabs(t.udelta) > 1e-5f || std::fabs(t.vdelta) > 1e-5f) {
            uvNode = builder.EmitUvTransform(-1, Vec2f(t.uscale, t.vscale), 0.0f,
                                             Vec2f(t.udelta, t.vdelta));
        }
        uint32_t imgMode = 0u;
        if (mipMode == TextureMipMode::kNormalToksvig) {
            imgMode = 5u;
        } else if (t.isFloat) {
            imgMode = 1u;
        }
        int32_t nodeId = builder.EmitImage(texId, uvNode, imgMode, Vec3f(1.0f), 1.0f);
        if (std::fabs(t.scaleVal - 1.0f) > 1e-5f) {
            nodeId = builder.EmitMath(1u, nodeId, -1, -1, Vec3f(0.0f), Vec3f(t.scaleVal));
        }
        if (mipMode == TextureMipMode::kStandard) {
            t.procNodeId = nodeId;
            t.isConstNode = false;
        }
        return nodeId;
    }
    if (t.procNodeId >= 0) return t.procNodeId;
    t.procNodeId = builder.EmitConstant(t.constColor, t.constFloat);
    t.isConstNode = true;
    return t.procNodeId;
}

bool ResolvePbrtProcArg(const ParamMap& params, const std::string& key, PbrtTexMap& texMap,
                        const std::filesystem::path& baseDir, const Vec3f& defColor, float defFloat,
                        bool isFloat, SceneTextureCache& texCache, SceneData* out,
                        int32_t* outNodeId, Vec3f* outConstVec) {
    const std::string tref = GetTextureRef(params, key);
    if (!tref.empty()) {
        auto it = texMap.find(tref);
        if (it != texMap.end()) {
            *outConstVec = it->second.constColor;
            *outNodeId = EnsurePbrtProcNode(it->second, baseDir, texCache, out);
            return true;
        }
    }
    *outNodeId = -1;
    *outConstVec = isFloat ? Vec3f(GetFloat(params, key, defFloat))
                           : GetSpectrum(params, key, baseDir, defColor);
    return false;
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

int32_t BakeRoughnessTexture(PbrtTexture& uTex, PbrtTexture& vTex, bool remap,
                             const std::filesystem::path& baseDir, SceneTextureCache& texCache,
                             SceneData* out) {
    EnsurePbrtImageUploaded(uTex, baseDir, texCache, out);
    EnsurePbrtImageUploaded(vTex, baseDir, texCache, out);
    const HostTexture* uImg = GetPbrtTexImage(uTex, *out);
    const HostTexture* vImg = GetPbrtTexImage(vTex, *out);
    uint32_t w = std::max(uImg != nullptr ? uImg->width : 1u, vImg != nullptr ? vImg->width : 1u);
    uint32_t h = std::max(uImg != nullptr ? uImg->height : 1u, vImg != nullptr ? vImg->height : 1u);
    HostTexture baked;
    baked.width = w;
    baked.height = h;
    baked.wrap =
        (uImg != nullptr) ? uImg->wrap : (vImg != nullptr ? vImg->wrap : TextureWrap::kRepeat);
    baked.rgbaLinear.resize(static_cast<size_t>(w) * h * 4);

    auto toLinRough = [&](float r) -> float {
        float alpha = remap ? PbrtRoughnessToAlpha(r) : fmaxf(r, 1e-6f);
        return Clamp(sqrtf(fmaxf(alpha, 1e-6f)), 0.02f, 1.0f);
    };

    for (uint32_t y = 0; y < h; ++y) {
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
        for (uint32_t x = 0; x < w; ++x) {
            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            float ru = toLinRough(EvalPbrtTexFloat(uTex, *out, u, v));
            float rv = toLinRough(EvalPbrtTexFloat(vTex, *out, u, v));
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
                           SceneTextureCache& texCache,
                           const std::unordered_map<std::string, uint32_t>& namedMaterials,
                           SceneData* out) {
    std::string lower = ToLower(matType);

    int32_t procAlbedoNode = -1;
    int32_t procRoughNode = -1;
    int32_t procMetallicNode = -1;
    int32_t procBumpNode = -1;
    int32_t procNormalNode = -1;
    int32_t procOpacityNode = -1;
    int32_t procEmitNode = -1;
    int32_t procClearcoatNode = -1;
    int32_t procClearcoatRoughNode = -1;
    int32_t procSheenNode = -1;
    int32_t procSheenRoughNode = -1;

    std::string albedoTexName;
    TextureMipMode albedoMipMode = TextureMipMode::kStandard;
    if (lower != "hair") {
        std::string aRef = GetTextureRef(params, "alpha");
        if (!aRef.empty() && texMap.count(aRef) > 0) {
            for (const char* k : {"reflectance", "Kd", "color", "basecolor", "diffuse"}) {
                std::string kRef = GetTextureRef(params, k);
                if (!kRef.empty()) {
                    if (kRef == aRef && !texMap.at(aRef).isFloat &&
                        !texMap.at(aRef).IsProceduralGraph() &&
                        !texMap.at(aRef).HasImageTransform() &&
                        (texMap.at(aRef).hasImageSpec || texMap.at(aRef).hasImage)) {
                        albedoMipMode = TextureMipMode::kPremultipliedAlpha;
                    }
                    break;
                }
            }
        }
    }

    auto resolveColor = [&](const std::string& key, const Vec3f& def, int32_t* texOut) -> Vec3f {
        std::string tref = GetTextureRef(params, key);
        if (!tref.empty()) {
            auto tit = texMap.find(tref);
            if (tit != texMap.end()) {
                PbrtTexture& pt = tit->second;
                const bool isAlbedoKey =
                    (key == "Kd" || key == "Kr" || key == "diffuse" || key == "reflectance" ||
                     key == "color" || key == "basecolor" || key == "Kt" ||
                     key == "conductor.reflectance");
                if (pt.IsProceduralGraph() ||
                    ((pt.hasImageSpec || pt.hasImage) && pt.HasImageTransform())) {
                    const int32_t nodeId = EnsurePbrtProcNode(pt, baseDir, texCache, out);
                    if (isAlbedoKey) procAlbedoNode = nodeId;
                    return Vec3f(1.0f);
                }
                if (pt.hasImageSpec || pt.hasImage) {
                    const TextureMipMode mm =
                        isAlbedoKey ? albedoMipMode : TextureMipMode::kStandard;
                    if (texOut != nullptr) {
                        *texOut = EnsurePbrtImageUploaded(pt, baseDir, texCache, out, mm);
                    }
                    if (isAlbedoKey) albedoTexName = tref;
                    return Vec3f(1.0f);
                }
                return pt.constColor;
            }
        }
        return GetSpectrum(params, key, baseDir, def);
    };

    auto resolveScalarOrProc = [&](const std::string& key, float def, int32_t* procOut,
                                   int32_t* plainTexOut,
                                   TextureMipMode mipMode = TextureMipMode::kStandard) -> float {
        std::string tref = GetTextureRef(params, key);
        if (!tref.empty()) {
            auto tit = texMap.find(tref);
            if (tit != texMap.end()) {
                PbrtTexture& pt = tit->second;
                if (pt.IsProceduralGraph() ||
                    ((pt.hasImageSpec || pt.hasImage) && pt.HasImageTransform())) {
                    if (procOut != nullptr) {
                        *procOut = EnsurePbrtProcNode(pt, baseDir, texCache, out, mipMode);
                    }
                    return 1.0f;
                }
                if (pt.hasImageSpec || pt.hasImage) {
                    if (plainTexOut != nullptr) {
                        *plainTexOut = EnsurePbrtImageUploaded(pt, baseDir, texCache, out, mipMode);
                    } else if (procOut != nullptr) {
                        *procOut = EnsurePbrtProcNode(pt, baseDir, texCache, out, mipMode);
                    }
                    return 1.0f;
                }
                return pt.constFloat;
            }
        }
        return GetFloat(params, key, def);
    };

    auto resolveColorOrProc = [&](const std::string& key, const Vec3f& def, int32_t* procOut,
                                  int32_t* plainTexOut,
                                  TextureMipMode mipMode = TextureMipMode::kStandard) -> Vec3f {
        std::string tref = GetTextureRef(params, key);
        if (!tref.empty()) {
            auto tit = texMap.find(tref);
            if (tit != texMap.end()) {
                PbrtTexture& pt = tit->second;
                if (pt.IsProceduralGraph() ||
                    ((pt.hasImageSpec || pt.hasImage) && pt.HasImageTransform())) {
                    if (procOut != nullptr) {
                        *procOut = EnsurePbrtProcNode(pt, baseDir, texCache, out, mipMode);
                    }
                    return Vec3f(1.0f);
                }
                if (pt.hasImageSpec || pt.hasImage) {
                    if (plainTexOut != nullptr) {
                        *plainTexOut = EnsurePbrtImageUploaded(pt, baseDir, texCache, out, mipMode);
                    } else if (procOut != nullptr) {
                        *procOut = EnsurePbrtProcNode(pt, baseDir, texCache, out, mipMode);
                    }
                    return Vec3f(1.0f);
                }
                return pt.constColor;
            }
        }
        return GetSpectrum(params, key, baseDir, def);
    };

    auto resolvePrefixedRoughPair = [&](const std::string& prefix, bool fallbackUnprefixed,
                                        float defU, float defV, bool remap, bool allowZero,
                                        float* outU, float* outV, int32_t* roughTexOut) {
        std::string kU = prefix + "uroughness";
        std::string kV = prefix + "vroughness";
        std::string kR = prefix + "roughness";
        if (!prefix.empty() && fallbackUnprefixed && params.find(kU) == params.end() &&
            params.find(kV) == params.end() && params.find(kR) == params.end()) {
            kU = "uroughness";
            kV = "vroughness";
            kR = "roughness";
        }
        std::string uRef = GetTextureRef(params, kU);
        std::string vRef = GetTextureRef(params, kV);
        std::string rRef = GetTextureRef(params, kR);
        if (uRef.empty()) uRef = rRef;
        if (vRef.empty()) vRef = rRef;

        auto isProcOrUdim = [&](const std::string& ref) -> bool {
            if (ref.empty() || texMap.count(ref) == 0) return false;
            const PbrtTexture& pt = texMap.at(ref);
            return pt.IsProceduralGraph() ||
                   ((pt.hasImageSpec || pt.hasImage) &&
                    (pt.HasImageTransform() || IsUdimTexturePattern(pt.imagePath)));
        };
        auto isPlainImg = [&](const std::string& ref) -> bool {
            if (ref.empty() || texMap.count(ref) == 0) return false;
            const PbrtTexture& pt = texMap.at(ref);
            return !pt.IsProceduralGraph() && !pt.HasImageTransform() &&
                   (pt.hasImageSpec || pt.hasImage) && !IsUdimTexturePattern(pt.imagePath);
        };

        if (prefix.empty() && (isProcOrUdim(rRef) || isProcOrUdim(uRef))) {
            const std::string& targetRef = isProcOrUdim(rRef) ? rRef : uRef;
            procRoughNode = EnsurePbrtProcNode(texMap.at(targetRef), baseDir, texCache, out);
            *outU = 0.5f;
            *outV = 0.5f;
            return;
        }

        const bool uHasImg = isPlainImg(uRef);
        const bool vHasImg = isPlainImg(vRef);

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
                *roughTexOut = BakeRoughnessTexture(uTex, vTex, remap, baseDir, texCache, out);
            }
        } else {
            *outU = ConvertPbrtRoughness(uTex.constFloat, remap, allowZero);
            *outV = ConvertPbrtRoughness(vTex.constFloat, remap, allowZero);
        }
    };

    auto resolveRoughPair = [&](float defU, float defV, bool remap, bool allowZero, float* outU,
                                float* outV, int32_t* roughTexOut) {
        resolvePrefixedRoughPair("", false, defU, defV, remap, allowZero, outU, outV, roughTexOut);
    };

    int32_t albedoTex = -1;
    int32_t specTex = -1;
    int32_t roughTex = -1;
    int32_t bumpTex = -1;
    int32_t normalTex = -1;
    std::string bumpRef = GetTextureRef(params, "bumpmap");
    if (!bumpRef.empty()) {
        auto bit = texMap.find(bumpRef);
        if (bit != texMap.end()) {
            PbrtTexture& bt = bit->second;
            if (bt.IsProceduralGraph() ||
                ((bt.hasImageSpec || bt.hasImage) && bt.HasImageTransform())) {
                procBumpNode = EnsurePbrtProcNode(bt, baseDir, texCache, out);
            } else if (bt.hasImageSpec || bt.hasImage) {
                bumpTex = EnsurePbrtImageUploaded(bt, baseDir, texCache, out);
            }
        }
    }

    std::string normalRef = GetTextureRef(params, "normalmap");
    if (!normalRef.empty()) {
        auto nit = texMap.find(normalRef);
        if (nit != texMap.end()) {
            PbrtTexture& nt = nit->second;
            if (nt.IsProceduralGraph() ||
                ((nt.hasImageSpec || nt.hasImage) && nt.HasImageTransform())) {
                procNormalNode =
                    EnsurePbrtProcNode(nt, baseDir, texCache, out, TextureMipMode::kNormalToksvig);
            } else if (nt.hasImageSpec || nt.hasImage) {
                nt.imageGamma = false;
                normalTex = EnsurePbrtImageUploaded(nt, baseDir, texCache, out,
                                                    TextureMipMode::kNormalToksvig);
            }
        }
    } else {
        std::string normalFile = GetString(params, "normalmap");
        if (!normalFile.empty()) {
            normalTex = LoadSceneTextureRelativeOrRaw(
                texCache, normalFile, baseDir, false, &out->textures, TextureWrap::kRepeat,
                TextureWrap::kSameAsU, TextureFilter::kLinear, TextureMipMode::kNormalToksvig);
        }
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
        auto pushChildMaterial = [&](const GpuMaterial& childMat,
                                     const GpuMaterialSpectral& childSpec) -> uint32_t {
            return out->AddMaterial(childMat, nullptr, &childSpec);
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
        if (procAlbedoNode >= 0 || procRoughNode >= 0) {
            const float effMet = (lower == "coatedconductor") ? 1.0f : 0.0f;
            gm = MakePrincipledMaterial(botMat.albedo, effMet, botMat.roughness, coatEta,
                                        botMat.roughnessV);
            gm.clearcoat = 1.0f;
            gm.clearcoatRoughness = Clamp(coatRU, 0.02f, 1.0f);
            albedoTex = botMat.albedoTexId;
            if (botMat.roughMetalTexId >= 0) {
                roughTex = botMat.roughMetalTexId;
                gm.flags |= kMatFlagAnisoRoughTex;
            }
        } else {
            gm = MakeLayeredMaterial(childId, coatEta, coatRU, thickness, sigmaA);
            gm.roughnessV = coatRV;
            gm.albedo = botMat.albedo;
            if (roughTex >= 0) gm.flags |= kMatFlagAnisoRoughTex;
        }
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
    } else if (lower == "disney" || lower == "principled") {
        Vec3f color = resolveColor("basecolor", Vec3f(-1.0f), &albedoTex);
        if (color.x < 0.0f && albedoTex < 0 && procAlbedoNode < 0) {
            color = resolveColor("color", Vec3f(-1.0f), &albedoTex);
        }
        if (color.x < 0.0f && albedoTex < 0 && procAlbedoNode < 0) {
            color = resolveColor("reflectance", Vec3f(-1.0f), &albedoTex);
        }
        if (color.x < 0.0f && albedoTex < 0 && procAlbedoNode < 0) {
            color = resolveColor("Kd", Vec3f(0.5f), &albedoTex);
        }
        if (color.x < 0.0f) color = Vec3f(1.0f);

        float metallic =
            Clamp(resolveScalarOrProc("metallic", 0.0f, &procMetallicNode, nullptr), 0.0f, 1.0f);
        float eta = GetFloat(params, "eta", GetFloat(params, "ior", 1.5f));
        float rough = Clamp(GetFloat(params, "roughness", 0.5f), 0.01f, 1.0f);
        float aniso = Clamp(GetFloat(params, "anisotropic", 0.0f), 0.0f, 1.0f);
        float specTrans = Clamp(GetFloat(params, "specTrans", 0.0f), 0.0f, 1.0f);

        float aspect = std::sqrt(1.0f - 0.9f * aniso);
        float rU = Clamp(rough / std::sqrt(aspect), 0.005f, 1.0f);
        float rV = Clamp(rough * std::sqrt(aspect), 0.005f, 1.0f);

        std::string rRef = GetTextureRef(params, "roughness");
        if (rRef.empty()) rRef = GetTextureRef(params, "uroughness");
        if (!rRef.empty() && texMap.count(rRef) > 0) {
            PbrtTexture& rt = texMap.at(rRef);
            if (rt.IsProceduralGraph() ||
                ((rt.hasImageSpec || rt.hasImage) &&
                 (rt.HasImageTransform() || IsUdimTexturePattern(rt.imagePath)))) {
                procRoughNode = EnsurePbrtProcNode(rt, baseDir, texCache, out);
            } else if (rt.hasImageSpec || rt.hasImage) {
                roughTex = BakeRoughnessTexture(rt, rt, false, baseDir, texCache, out);
                rU = 1.0f;
                rV = 1.0f;
            }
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
        float t = Clamp(
            EvalPbrtTexFloat(ResolveTexOrFloat(params, "amount", texMap, 0.5f), *out, 0.5f, 0.5f),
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
        Vec3f kd = resolveColor("reflectance", Vec3f(-1.0f), &albedoTex);
        if (kd.x < 0.0f && albedoTex < 0 && procAlbedoNode < 0) {
            kd = resolveColor("basecolor", Vec3f(-1.0f), &albedoTex);
        }
        if (kd.x < 0.0f && albedoTex < 0 && procAlbedoNode < 0) {
            kd = resolveColor("color", Vec3f(-1.0f), &albedoTex);
        }
        if (kd.x < 0.0f && albedoTex < 0 && procAlbedoNode < 0) {
            kd = resolveColor("Kd", Vec3f(0.5f), &albedoTex);
        }
        if (kd.x < 0.0f) kd = Vec3f(1.0f);
        if (albedoTex < 0 && procAlbedoNode < 0) {
            matSpec.albedoSpdId = TryRegisterParamSpd(params, "reflectance", baseDir, out);
            if (matSpec.albedoSpdId < 0) {
                matSpec.albedoSpdId = TryRegisterParamSpd(params, "Kd", baseDir, out);
            }
        }
        float sigma = GetFloat(params, "sigma", 0.0f);
        gm = MakeMatteMaterial(kd, Clamp(sigma / 90.0f, 0.0f, 1.0f));
    }

    if (procMetallicNode < 0 && params.find("metallic") != params.end() && lower != "disney" &&
        lower != "principled") {
        gm.metallic = Clamp(
            resolveScalarOrProc("metallic", gm.metallic, &procMetallicNode, nullptr), 0.0f, 1.0f);
    }

    int32_t coatPlainTex = -1;
    const std::string coatKey = (params.find("clearcoat") != params.end()) ? "clearcoat" : "coat";
    if (params.find(coatKey) != params.end()) {
        gm.clearcoat =
            Clamp(resolveScalarOrProc(coatKey, gm.clearcoat, &procClearcoatNode, &coatPlainTex),
                  0.0f, 1.0f);
        if (coatPlainTex >= 0) {
            matExt.coatTexId = coatPlainTex;
            gm.flags |= kMatFlagClearcoatTex;
            hasMatExt = true;
        }
    }
    int32_t coatRoughPlainTex = -1;
    const std::string coatRoughKey = (params.find("clearcoatroughness") != params.end())
                                         ? "clearcoatroughness"
                                         : "coatroughness";
    if (params.find(coatRoughKey) != params.end()) {
        gm.clearcoatRoughness =
            Clamp(resolveScalarOrProc(coatRoughKey, gm.clearcoatRoughness, &procClearcoatRoughNode,
                                      &coatRoughPlainTex),
                  0.01f, 1.0f);
        if (coatRoughPlainTex >= 0) {
            matExt.coatRoughTexId = coatRoughPlainTex;
            hasMatExt = true;
        }
    }

    int32_t sheenPlainTex = -1;
    const std::string sheenKey =
        (params.find("sheencolor") != params.end()) ? "sheencolor" : "sheen";
    if (params.find(sheenKey) != params.end()) {
        gm.sheenColor = resolveColorOrProc(sheenKey, gm.sheenColor, &procSheenNode, &sheenPlainTex);
        if (sheenPlainTex >= 0) {
            matExt.sheenColorTexId = sheenPlainTex;
            gm.flags |= kMatFlagSheenTex;
            hasMatExt = true;
        }
    }
    int32_t sheenRoughPlainTex = -1;
    if (params.find("sheenroughness") != params.end()) {
        gm.sheenRoughness = Clamp(resolveScalarOrProc("sheenroughness", gm.sheenRoughness,
                                                      &procSheenRoughNode, &sheenRoughPlainTex),
                                  0.02f, 1.0f);
        if (sheenRoughPlainTex >= 0) {
            matExt.sheenRoughTexId = sheenRoughPlainTex;
            hasMatExt = true;
        }
    }

    int32_t emitPlainTex = -1;
    const std::string emitKey = (params.find("emission") != params.end()) ? "emission" : "emit";
    if (params.find(emitKey) != params.end()) {
        Vec3f em = resolveColorOrProc(emitKey, Vec3f(0.0f), &procEmitNode, &emitPlainTex);
        float emScale = GetFloat(params, "emissionscale", 1.0f);
        if (emitPlainTex >= 0) {
            gm.emissiveTexId = emitPlainTex;
            matExt.emissionColor = Vec3f(1.0f);
            matExt.emissionScale = emScale;
            hasMatExt = true;
        } else if (procEmitNode >= 0 || Luminance(em) > 0.0f) {
            matExt.emissionColor = (procEmitNode >= 0) ? Vec3f(1.0f) : em;
            matExt.emissionScale = emScale;
            hasMatExt = true;
        }
    }

    if (lower != "hair" && params.find("alpha") != params.end()) {
        std::string aRef = GetTextureRef(params, "alpha");
        if (!aRef.empty() && texMap.count(aRef) > 0) {
            PbrtTexture& at = texMap.at(aRef);
            if (at.IsProceduralGraph() ||
                ((at.hasImageSpec || at.hasImage) && at.HasImageTransform())) {
                procOpacityNode = EnsurePbrtProcNode(at, baseDir, texCache, out);
                gm.flags |= kMatFlagAlphaMask;
            } else if (at.hasImageSpec || at.hasImage) {
                if (albedoMipMode == TextureMipMode::kPremultipliedAlpha && aRef == albedoTexName &&
                    albedoTex >= 0) {
                    gm.flags |= kMatFlagAlphaMask;
                } else {
                    const TextureMipMode mm = at.isFloat ? TextureMipMode::kStandard
                                                         : TextureMipMode::kPremultipliedAlpha;
                    procOpacityNode = EnsurePbrtProcNode(at, baseDir, texCache, out, mm);
                    gm.flags |= kMatFlagAlphaMask;
                }
            } else {
                gm.opacity = Clamp(at.constFloat, 0.0f, 1.0f);
                if (gm.opacity < 0.999f) gm.flags |= kMatFlagAlphaMask;
            }
        } else {
            gm.opacity = Clamp(GetFloat(params, "alpha", 1.0f), 0.0f, 1.0f);
            if (gm.opacity < 0.999f) gm.flags |= kMatFlagAlphaMask;
        }
        if (params.find("alphacutoff") != params.end()) {
            gm.alphaCutoff = Clamp(GetFloat(params, "alphacutoff", 0.5f), 0.0f, 1.0f);
        }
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
    gm.normalTexId = normalTex;
    if (normalTex >= 0 && IsTwoChannelNormalTexture(out->textures, normalTex)) {
        gm.flags |= kMatFlagNormalTwoChannel;
    }
    if (params.find("normalscale") != params.end() || params.find("bumpscale") != params.end()) {
        gm.normalScale = GetFloat(params, "normalscale", GetFloat(params, "bumpscale", 1.0f));
    }

    const bool hasAnyProc =
        (procAlbedoNode >= 0 || procRoughNode >= 0 || procMetallicNode >= 0 || procBumpNode >= 0 ||
         procNormalNode >= 0 || procOpacityNode >= 0 || procEmitNode >= 0 ||
         procClearcoatNode >= 0 || procClearcoatRoughNode >= 0 || procSheenNode >= 0 ||
         procSheenRoughNode >= 0);
    if (hasAnyProc) {
        gm.flags |= kMatFlagProcedural;
    }
    if (hasMatExt) {
        gm.flags |= kMatFlagHasExt;
    }

    const uint32_t addedMatId = out->AddMaterial(gm, hasMatExt ? &matExt : nullptr, &matSpec);
    if (hasAnyProc) {
        HostProceduralMaterialBinding pb;
        pb.matId = addedMatId;
        pb.albedoReplace = true;
        pb.bumpStrength = GetFloat(params, "bumpscale", 1.0f);
        pb.channelNode[static_cast<uint8_t>(ProceduralChannel::kAlbedo)] = procAlbedoNode;
        pb.channelNode[static_cast<uint8_t>(ProceduralChannel::kRoughness)] = procRoughNode;
        pb.channelNode[static_cast<uint8_t>(ProceduralChannel::kMetallic)] = procMetallicNode;
        pb.channelNode[static_cast<uint8_t>(ProceduralChannel::kBump)] = procBumpNode;
        pb.channelNode[static_cast<uint8_t>(ProceduralChannel::kNormal)] = procNormalNode;
        pb.channelNode[static_cast<uint8_t>(ProceduralChannel::kOpacity)] = procOpacityNode;
        pb.channelNode[static_cast<uint8_t>(ProceduralChannel::kEmission)] = procEmitNode;
        pb.channelNode[static_cast<uint8_t>(ProceduralChannel::kClearcoat)] = procClearcoatNode;
        pb.channelNode[static_cast<uint8_t>(ProceduralChannel::kClearcoatRough)] =
            procClearcoatRoughNode;
        pb.channelNode[static_cast<uint8_t>(ProceduralChannel::kSheen)] = procSheenNode;
        pb.channelNode[static_cast<uint8_t>(ProceduralChannel::kSheenRough)] = procSheenRoughNode;
        out->proceduralBindings.push_back(pb);
    }
    return addedMatId;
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
    MaterialDisplacementDesc desc{};
};

PbrtMatDisplacement ExtractPbrtDisplacement(const ParamMap& params) {
    PbrtMatDisplacement d{};
    d.texRef = GetTextureRef(params, "displacement");
    if (d.texRef.empty()) {
        d.desc.mapPath = GetString(params, "displacement");
    }
    if (!d.texRef.empty() || !d.desc.mapPath.empty()) {
        d.desc.scale = GetFloat(params, "displacementscale", 1.0f);
        d.desc.midlevel = GetFloat(params, "displacementmidlevel", 0.5f);
        d.desc.valid = true;
    }
    return d;
}

bool ResolvePbrtDisplacementTexture(const PbrtMatDisplacement& d, PbrtTexMap& texMap,
                                    SceneTextureCache& texCache, SceneData* scene,
                                    const std::filesystem::path& baseDir, HostTexture* outTex) {
    if (!d.desc.valid || scene == nullptr || outTex == nullptr) return false;
    if (!d.texRef.empty()) {
        auto it = texMap.find(d.texRef);
        if (it != texMap.end()) {
            const int32_t tid = EnsurePbrtImageUploaded(it->second, baseDir, texCache, scene);
            if (tid >= 0 && static_cast<size_t>(tid) < scene->textures.size()) {
                *outTex = scene->textures[static_cast<size_t>(tid)];
                return true;
            }
        }
    }
    const std::string& raw = !d.desc.mapPath.empty() ? d.desc.mapPath : d.texRef;
    if (IsUdimTexturePattern(raw)) {
        const int32_t uid = LoadSceneTextureRelativeOrRaw(texCache, raw, baseDir, false,
                                                          &scene->textures, TextureWrap::kClamp);
        if (uid >= 0 && static_cast<size_t>(uid) < scene->textures.size()) {
            *outTex = scene->textures[static_cast<size_t>(uid)];
            return true;
        }
        return false;
    }
    return LoadTextureRelativeOrRaw(raw, baseDir, false, outTex);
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

    uint32_t defaultMatId = out->AddMaterial(MakeMatteMaterial(Vec3f(0.5f)));

    GraphicsState state;
    state.currentMatId = defaultMatId;
    std::vector<GraphicsState> attrStack;
    std::vector<Mat4f> xformStack;

    std::unordered_map<std::string, uint32_t> namedMaterials;
    std::unordered_map<uint32_t, PbrtMatDisplacement> matDisplacements;
    std::unordered_map<std::string, uint32_t> namedMedia;
    std::map<std::tuple<uint32_t, int32_t, int32_t>, uint32_t> mediumMatCache;
    PbrtTexMap texMap;
    SceneTextureCache texCache;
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
        CameraParams& cam = out->ActiveCamera();
        ExtractCameraFromWorldToCam(state.ctm, &cam);
        if (preWorldSplitMotion) {
            CameraParams endCam = cam;
            ExtractCameraFromWorldToCam(preWorldEndCtm, &endCam);
            if (cam.shutterClose <= cam.shutterOpen) {
                cam.shutterClose = cam.shutterOpen + 1.0f;
            }
            cam.motionKeyframes = {
                CameraKeyframe{cam.shutterOpen, cam.position, cam.lookAt, cam.up},
                CameraKeyframe{cam.shutterClose, endCam.position, endCam.lookAt, endCam.up},
            };
        } else {
            cam.motionKeyframes.clear();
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
            }
        } else if (cmd == "Camera") {
            std::string camTypeStr = "perspective";
            if (pos < tokens.size() && tokens[pos].kind == Token::Kind::kString) {
                camTypeStr = ToLower(tokens[pos++].text);
            }
            ParamMap params = ParseParams(tokens, pos);
            CameraParams& cam = out->ActiveCamera();
            if (camTypeStr == "orthographic") {
                cam.type = CameraType::kOrthographic;
            } else if (camTypeStr == "environment") {
                cam.type = CameraType::kEnvironment;
            } else if (camTypeStr == "fisheye") {
                cam.type = CameraType::kFisheye;
                cam.fisheyeFovDeg = GetFloat(params, "fov", 180.0f);
            } else if (camTypeStr == "spherical" || camTypeStr == "ods" ||
                       camTypeStr == "sphericalstereo") {
                cam.type = CameraType::kSphericalStereo;
                cam.interocularDist =
                    GetFloat(params, "interoculardistance", GetFloat(params, "ipd", 0.065f));
            } else if (camTypeStr == "realistic") {
                cam.type = CameraType::kRealistic;
                std::string lensFile = GetString(params, "lensfile");
                uint32_t lid = ParseLensPresetName(lensFile);
                if (!lensFile.empty() && lid == 0u) {
                    std::filesystem::path resolved = baseDir / lensFile;
                    std::error_code ec;
                    cam.lensFile =
                        std::filesystem::exists(resolved, ec) ? resolved.string() : lensFile;
                    cam.lensPresetId = 0u;
                } else {
                    cam.lensFile = lensFile;
                    cam.lensPresetId = (lid > 0u) ? lid : 1u;
                }
                float apDiamMm = GetFloat(params, "aperturediameter", 0.0f);
                if (apDiamMm > 0.0f) {
                    cam.lensRadius = 0.5f * apDiamMm * 0.001f;
                }
                float sensorW = GetFloat(params, "sensorwidth", 0.0f);
                if (sensorW > 0.0f) {
                    cam.sensorWidthMm = sensorW;
                } else {
                    float diagMm =
                        GetFloat(params, "sensordiagonal", GetFloat(params, "filmdiagonal", 0.0f));
                    if (diagMm > 0.0f) {
                        float aspect =
                            (out->hasFilmResolution && out->filmWidth > 0u && out->filmHeight > 0u)
                                ? (static_cast<float>(out->filmWidth) /
                                   static_cast<float>(out->filmHeight))
                                : 1.5f;
                        cam.sensorWidthMm = diagMm / std::sqrt(1.0f + 1.0f / (aspect * aspect));
                    }
                }
            } else {
                cam.type = CameraType::kPerspective;
            }
            cam.vfovDeg = GetFloat(params, "fov", 90.0f);
            cam.lensRadius = GetFloat(params, "lensradius", cam.lensRadius);
            cam.focalDistance =
                GetFloat(params, "focusdistance", GetFloat(params, "focaldistance", 1e6f));
            cam.shiftX = GetFloat(params, "shiftx", cam.shiftX);
            cam.shiftY = GetFloat(params, "shifty", cam.shiftY);
            cam.tiltXDeg = GetFloat(params, "tiltx", cam.tiltXDeg);
            cam.tiltYDeg = GetFloat(params, "tilty", cam.tiltYDeg);
            cam.radialK1 = GetFloat(params, "k1", cam.radialK1);
            cam.radialK2 = GetFloat(params, "k2", cam.radialK2);
            cam.catsEyeStrength = GetFloat(params, "catseye", cam.catsEyeStrength);
            std::string apMap = GetString(params, "aperturemap");
            if (!apMap.empty()) {
                std::filesystem::path resolved = baseDir / apMap;
                std::error_code ec;
                cam.apertureMapPath =
                    std::filesystem::exists(resolved, ec) ? resolved.string() : apMap;
            }
            cam.apertureBlades = static_cast<int>(
                GetFloat(params, "apertureblades", static_cast<float>(cam.apertureBlades)));
            cam.apertureRotation = GetFloat(params, "aperturerotation", cam.apertureRotation);
            cam.vignetteStrength = GetFloat(params, "vignette", cam.vignetteStrength);
            cam.shutterOpen = GetFloat(params, "shutteropen", cam.shutterOpen);
            cam.shutterClose = GetFloat(params, "shutterclose", cam.shutterClose);
            cam.fovShorterAxis = true;
            auto swIt = params.find("screenwindow");
            if (swIt != params.end() && swIt->second.floats.size() >= 4) {
                for (int k = 0; k < 4; ++k) {
                    cam.screenWindow[k] = swIt->second.floats[k];
                }
                cam.hasScreenWindow = true;
            }
            if (preWorldTransformDirty) {
                syncPreWorldCamera();
            }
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

            const uint32_t priority =
                static_cast<uint32_t>(std::max(0, GetInt(params, "priority", 10)));
            uint32_t medIdx = 0u;
            bool registeredHetero = false;
            if (isHetero) {
                HostVolumeGrid vol;
                bool loaded = false;
                if (!filename.empty()) {
                    loaded = LoadVolumeGridRelativeOrRaw(filename, baseDir, &vol);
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
                    GpuMedium med{};
                    med.sigmaA = sa;
                    med.sigmaS = ss;
                    med.g = g;
                    med.densityScale = scale;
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
                    med.priority = priority;
                    medIdx = RegisterHeterogeneousVolumeMedium(out, std::move(vol), med, state.ctm);
                    registeredHetero = true;
                }
            }
            if (!registeredHetero) {
                GpuMedium med = MakeBoundedHomogeneousMedium(p0, p1, sa * scale, ss * scale, g, le);
                med.sigmaASpdId = TryRegisterParamSpd(params, "sigma_a", baseDir, out, scale);
                med.priority = priority;
                AttachMediumTransformIfNonIdentity(out, &med, state.ctm);
                medIdx = static_cast<uint32_t>(out->media.size());
                out->media.push_back(med);
            }
            if (!medName.empty()) {
                namedMedia[medName] = medIdx;
            }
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
                        (state.ctm.Determinant3x3() < 0.0f) ^ state.reverseOrientation;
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
            ProceduralGraphBuilder builder(&out->proceduralNodes, &out->proceduralRampStops);

            if (texType == "imagemap") {
                std::string fname = GetString(params, "filename");
                if (!fname.empty()) {
                    pt.hasImageSpec = true;
                    pt.imagePath = fname;
                    pt.imageGamma = GetBool(params, "gamma", !pt.isFloat);
                    pt.wrap = ParseWrapModeString(GetString(params, "wrap", "repeat"));
                    pt.filter = ParseFilterModeString(GetString(params, "filter", "linear"));
                    pt.scaleVal = GetFloat(params, "scale", 1.0f);
                    pt.uscale = GetFloat(params, "uscale", 1.0f);
                    pt.vscale = GetFloat(params, "vscale", 1.0f);
                    pt.udelta = GetFloat(params, "udelta", 0.0f);
                    pt.vdelta = GetFloat(params, "vdelta", 0.0f);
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
                pt.procNodeId = builder.EmitConstant(pt.constColor, pt.constFloat);
                pt.isConstNode = true;
            } else if (texType == "uv") {
                float us = GetFloat(params, "uscale", 1.0f);
                float vs = GetFloat(params, "vscale", 1.0f);
                float ud = GetFloat(params, "udelta", 0.0f);
                float vd = GetFloat(params, "vdelta", 0.0f);
                int32_t uvBase = builder.EmitCoord(2u);
                if (std::fabs(us - 1.0f) > 1e-5f || std::fabs(vs - 1.0f) > 1e-5f ||
                    std::fabs(ud) > 1e-5f || std::fabs(vd) > 1e-5f) {
                    pt.procNodeId =
                        builder.EmitUvTransform(uvBase, Vec2f(us, vs), 0.0f, Vec2f(ud, vd));
                } else {
                    pt.procNodeId = uvBase;
                }
                pt.isConstNode = false;
            } else if (texType == "checkerboard") {
                const int dim = GetInt(params, "dimension", 2);
                const float us = GetFloat(params, "uscale", 1.0f);
                const float vs = GetFloat(params, "vscale", 1.0f);
                const float ud = GetFloat(params, "udelta", 0.0f);
                const float vd = GetFloat(params, "vdelta", 0.0f);
                int32_t n1 = -1;
                int32_t n2 = -1;
                Vec3f c1(1.0f);
                Vec3f c2(0.0f);
                const bool hasT1 = ResolvePbrtProcArg(params, "tex1", texMap, baseDir, Vec3f(1.0f),
                                                      1.0f, pt.isFloat, texCache, out, &n1, &c1);
                const bool hasT2 = ResolvePbrtProcArg(params, "tex2", texMap, baseDir, Vec3f(0.0f),
                                                      0.0f, pt.isFloat, texCache, out, &n2, &c2);

                GpuProceduralNode chk{};
                chk.type = static_cast<uint32_t>(ProceduralNodeType::kChecker3D);
                chk.mode = (dim == 3) ? 0u : 1u;
                chk.coordSpace = static_cast<uint32_t>(
                    (dim == 3) ? ProceduralCoordSpace::kObjectPref : ProceduralCoordSpace::kUv);
                if (dim != 3 && (std::fabs(us - vs) > 1e-5f || std::fabs(ud) > 1e-5f ||
                                 std::fabs(vd) > 1e-5f)) {
                    chk.inputA = builder.EmitUvTransform(builder.EmitCoord(2u), Vec2f(us, vs), 0.0f,
                                                         Vec2f(ud, vd));
                    chk.scale = 1.0f;
                } else {
                    chk.scale = us;
                    chk.offset = Vec3f(ud, vd, 0.0f);
                }

                if (hasT1 || hasT2) {
                    chk.colorA = Vec3f(0.0f);
                    chk.colorB = Vec3f(1.0f);
                    int32_t chkId = builder.PushNode(chk);
                    pt.procNodeId = builder.EmitMix(n1, n2, chkId, c1, c2, 0.5f, 0u);
                } else {
                    chk.colorA = c1;
                    chk.colorB = c2;
                    pt.procNodeId = builder.PushNode(chk);
                }
                pt.isConstNode = false;
            } else if (texType == "dots") {
                const float us = GetFloat(params, "uscale", 1.0f);
                const float vs = GetFloat(params, "vscale", 1.0f);
                const float ud = GetFloat(params, "udelta", 0.0f);
                const float vd = GetFloat(params, "vdelta", 0.0f);
                const std::string inKey =
                    (params.find("inside") != params.end()) ? "inside" : "tex1";
                const std::string outKey =
                    (params.find("outside") != params.end()) ? "outside" : "tex2";
                int32_t nIn = -1;
                int32_t nOut = -1;
                Vec3f cIn(1.0f);
                Vec3f cOut(0.0f);
                ResolvePbrtProcArg(params, inKey, texMap, baseDir, Vec3f(1.0f), 1.0f, pt.isFloat,
                                   texCache, out, &nIn, &cIn);
                ResolvePbrtProcArg(params, outKey, texMap, baseDir, Vec3f(0.0f), 0.0f, pt.isFloat,
                                   texCache, out, &nOut, &cOut);
                pt.procNodeId =
                    builder.EmitDotPattern(-1, Vec2f(us, vs), Vec2f(ud, vd), nIn, cIn, nOut, cOut);
                pt.isConstNode = false;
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
                int32_t n1 = -1;
                int32_t n2 = -1;
                Vec3f c1(1.0f);
                Vec3f c2(1.0f);
                const bool hasT1 = ResolvePbrtProcArg(params, "tex1", texMap, baseDir, Vec3f(1.0f),
                                                      1.0f, pt.isFloat, texCache, out, &n1, &c1);
                const bool hasT2 = ResolvePbrtProcArg(params, "tex2", texMap, baseDir, Vec3f(1.0f),
                                                      1.0f, pt.isFloat, texCache, out, &n2, &c2);
                pt.constColor = c1 * c2;
                pt.constFloat = pt.isFloat ? (c1.x * c2.x) : Luminance(pt.constColor);
                pt.procNodeId = builder.EmitMath(1u, n1, n2, -1, c1, c2, c1.x, c2.x);
                pt.isConstNode = !(hasT1 || hasT2);
            } else if (texType == "mix") {
                int32_t n1 = -1;
                int32_t n2 = -1;
                int32_t nAmt = -1;
                Vec3f c1(0.0f);
                Vec3f c2(1.0f);
                Vec3f cAmt(0.5f);
                const bool hasT1 = ResolvePbrtProcArg(params, "tex1", texMap, baseDir, Vec3f(0.0f),
                                                      0.0f, pt.isFloat, texCache, out, &n1, &c1);
                const bool hasT2 = ResolvePbrtProcArg(params, "tex2", texMap, baseDir, Vec3f(1.0f),
                                                      1.0f, pt.isFloat, texCache, out, &n2, &c2);
                const bool hasAmt =
                    ResolvePbrtProcArg(params, "amount", texMap, baseDir, Vec3f(0.5f), 0.5f, true,
                                       texCache, out, &nAmt, &cAmt);
                float a = Clamp(cAmt.x, 0.0f, 1.0f);
                pt.constColor = Lerp(a, c1, c2);
                pt.constFloat = Luminance(pt.constColor);
                pt.procNodeId = builder.EmitMix(n1, n2, nAmt, c1, c2, a, 0u);
                pt.isConstNode = !(hasT1 || hasT2 || hasAmt);
            } else if ((texType == "fbm" || texType == "wrinkled" || texType == "windy" ||
                        texType == "marble") &&
                       out != nullptr) {
                GpuProceduralNode pn{};
                pn.type = static_cast<uint32_t>(ProceduralNodeType::kFbm3D);
                if (texType == "marble") {
                    pn.mode = 1u;
                } else if (texType == "wrinkled") {
                    pn.mode = 2u;
                } else {
                    pn.mode = 0u;
                }
                std::string mapStr = ToLower(GetString(params, "mapping", ""));
                if (mapStr == "uv")
                    pn.coordSpace = static_cast<uint32_t>(ProceduralCoordSpace::kUv);
                pn.octaves = static_cast<uint32_t>(std::clamp(GetInt(params, "octaves", 8), 1, 8));
                pn.gain = Clamp(GetFloat(params, "roughness", 0.5f), 0.0f, 1.0f);
                pn.lacunarity = fmaxf(1.0f, GetFloat(params, "omega", 2.0f));
                float variation = GetFloat(params, "variation", 1.0f);
                pn.scale = fmaxf(1e-3f, GetFloat(params, "scale", 1.0f) *
                                            ((texType == "marble") ? 1.0f : variation));
                pn.colorA = Vec3f(0.0f);
                pn.colorB = Vec3f(1.0f);
                const int32_t fbmIdx = builder.PushNode(pn);
                if (texType == "marble") {
                    pt.procNodeId =
                        builder.EmitColorRamp(fbmIdx,
                                              {GpuColorRampStop{0.0f, 0.14f, 0.12f, 0.11f},
                                               GpuColorRampStop{0.45f, 0.52f, 0.46f, 0.41f},
                                               GpuColorRampStop{1.0f, 0.90f, 0.87f, 0.82f}},
                                              3u);
                } else {
                    pt.procNodeId = fbmIdx;
                }
                pt.isConstNode = false;
            }

            if (!texName.empty()) {
                texMap[texName] = std::move(pt);
            }
        } else if (cmd == "MakeNamedMaterial") {
            std::string name = (pos < tokens.size()) ? tokens[pos++].text : "";
            ParamMap params = ParseParams(tokens, pos);
            std::string type = GetString(params, "type", "matte");
            uint32_t mid =
                BuildPbrtMaterial(type, params, baseDir, texMap, texCache, namedMaterials, out);
            namedMaterials[name] = mid;
            PbrtMatDisplacement md = ExtractPbrtDisplacement(params);
            if (md.desc.valid) matDisplacements[mid] = std::move(md);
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
                BuildPbrtMaterial(type, params, baseDir, texMap, texCache, namedMaterials, out);
            PbrtMatDisplacement md = ExtractPbrtDisplacement(params);
            if (md.desc.valid) matDisplacements[state.currentMatId] = std::move(md);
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
                    HostInfiniteLight il;
                    il.envMap = std::move(loadedEnv);
                    il.envMapPath = envPath;
                    il.intensity = 1.0f;
                    il.tint = tint;
                    il.lightToWorld = state.ctm;
                    il.hasMatrix = true;
                    out->infiniteLights.push_back(std::move(il));
                } else {
                    out->enableSky = true;
                    out->skyIntensity = std::max(0.01f, Luminance(tint));
                }
            } else if (ltype == "distant") {
                Point3f wFrom =
                    state.ctm.TransformPoint(GetPoint3(params, "from", Point3f(0.0f, 0.0f, 0.0f)));
                Point3f wTo =
                    state.ctm.TransformPoint(GetPoint3(params, "to", Point3f(0.0f, 0.0f, 1.0f)));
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
                Point3f pLocal = GetPoint3(params, "from", Point3f(0.0f));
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
                Point3f wFrom =
                    state.ctm.TransformPoint(GetPoint3(params, "from", Point3f(0.0f, 0.0f, 0.0f)));
                Point3f wTo =
                    state.ctm.TransformPoint(GetPoint3(params, "to", Point3f(0.0f, 0.0f, 1.0f)));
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
                    if (ext == ".ies") {
                        (void)AttachIESProfileToLight(out, &pl, resolved.string(),
                                                      baseDir.string());
                    } else {
                        int32_t texId =
                            texCache.LoadFromFile(resolved.string(), false, &out->textures,
                                                  TextureWrap::kRepeat, TextureWrap::kClamp);
                        if (texId >= 0) {
                            pl.SetProfileTexId(texId);
                        }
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
                const float rollDeg = GetFloat(params, "roll", 0.0f);
                pl.goboRollRad = Radians(rollDeg);
                pl.colorIntensity = I * scale;
                float avgScale = (scale.x + scale.y + scale.z) * (1.0f / 3.0f);
                pl.spdId = TryRegisterParamSpd(params, "I", baseDir, out, avgScale);
                if (pl.spdId < 0) {
                    pl.spdId = TryRegisterParamSpd(params, "L", baseDir, out, avgScale);
                }
                const bool hasCustomAspect = (params.find("aspect") != params.end());
                const float customAspect = GetFloat(params, "aspect", 1.0f);
                pl.goboAspect = std::max(1e-4f, customAspect);
                if (!mapName.empty()) {
                    const std::optional<float> optAspect =
                        hasCustomAspect ? std::optional<float>(customAspect) : std::nullopt;
                    (void)AttachGoboTextureToLight(out, &pl, (baseDir / mapName).string(),
                                                   optAspect, rollDeg, false, fovDeg);
                }
                out->punctualLights.push_back(pl);
            }
        } else if (cmd == "Shape") {
            std::string stype = ToLower((pos < tokens.size()) ? tokens[pos++].text : "");
            ParamMap params = ParseParams(tokens, pos);
            bool flipWinding = (state.ctm.Determinant3x3() < 0.0f) ^ state.reverseOrientation;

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
                        const uint32_t newMatId = CloneMaterialWithProcedural(out, shapeMatId);
                        GpuMaterialExt& clonedExt = out->EnsureMaterialExt(newMatId);
                        clonedExt.insideMediumId = inId;
                        clonedExt.outsideMediumId = outId;
                        auto dispIt = matDisplacements.find(shapeMatId);
                        if (dispIt != matDisplacements.end()) {
                            matDisplacements[newMatId] = dispIt->second;
                        }
                        mediumMatCache[key] = newMatId;
                        shapeMatId = newMatId;
                    }
                }
            }
            if (params.find("alpha") != params.end() && shapeMatId < out->materials.size()) {
                const uint32_t newMatId = CloneMaterialWithProcedural(out, shapeMatId);
                GpuMaterial& am = out->materials[newMatId];
                std::string aRef = GetTextureRef(params, "alpha");
                if (!aRef.empty() && texMap.count(aRef) > 0) {
                    PbrtTexture& at = texMap.at(aRef);
                    if (at.IsProceduralGraph() ||
                        ((at.hasImageSpec || at.hasImage) && at.HasImageTransform())) {
                        int32_t nodeId = EnsurePbrtProcNode(at, baseDir, texCache, out);
                        HostProceduralMaterialBinding& pb =
                            EnsureProceduralMaterialBinding(&out->proceduralBindings, newMatId);
                        pb.channelNode[static_cast<size_t>(ProceduralChannel::kOpacity)] = nodeId;
                        am.flags |= kMatFlagAlphaMask | kMatFlagProcedural;
                    } else if (at.hasImageSpec || at.hasImage) {
                        TextureMipMode mm = at.isFloat ? TextureMipMode::kStandard
                                                       : TextureMipMode::kPremultipliedAlpha;
                        int32_t nodeId = EnsurePbrtProcNode(at, baseDir, texCache, out, mm);
                        HostProceduralMaterialBinding& pb =
                            EnsureProceduralMaterialBinding(&out->proceduralBindings, newMatId);
                        pb.channelNode[static_cast<size_t>(ProceduralChannel::kOpacity)] = nodeId;
                        am.flags |= kMatFlagAlphaMask | kMatFlagProcedural;
                    } else {
                        am.opacity = Clamp(at.constFloat, 0.0f, 1.0f);
                        if (am.opacity < 0.999f) am.flags |= kMatFlagAlphaMask;
                    }
                } else {
                    am.opacity = Clamp(GetFloat(params, "alpha", 1.0f), 0.0f, 1.0f);
                    if (am.opacity < 0.999f) am.flags |= kMatFlagAlphaMask;
                }
                shapeMatId = newMatId;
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
                    TransformTriangleMeshInPlace(&triMesh, state.ctm, state.reverseOrientation);
                    for (size_t k = 0u; k < triMesh.geom.size(); ++k) {
                        const TriGeom& tg = triMesh.geom[k];
                        const TriShading& ts = triMesh.shading[k];
                        EmitTriTarget(out, objCapture, tg.v0, tg.v1, tg.v2, ts.n0, ts.n1, ts.n2,
                                      ts.uv0, ts.uv1, ts.uv2, shapeMatId, state.areaLightEmission);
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
                            if (hasRibbonN) {
                                GpuCurveExt ext{};
                                ext.n0 = Normal3f(0.0f, 1.0f, 0.0f);
                                ext.n1 = Normal3f(0.0f, 1.0f, 0.0f);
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
                                out->AddCurve(cv, &ext);
                            } else {
                                out->AddCurve(cv);
                            }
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
            if (!shapeDisp.desc.valid) {
                auto mdit = matDisplacements.find(shapeMatId);
                if (mdit != matDisplacements.end()) {
                    shapeDisp = mdit->second;
                    if (params.find("displacementscale") != params.end()) {
                        shapeDisp.desc.scale =
                            GetFloat(params, "displacementscale", shapeDisp.desc.scale);
                    }
                }
            }
            if (shapeDisp.desc.valid) {
                auto applyObjCaptureDisplace = [&](auto&& fn) {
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
                    fn(&slice);
                    for (size_t k = 0u; k < sliceN; ++k) {
                        ObjectTri& ot = (*objCapture)[prevObjTriCount + k];
                        ot.v0 = slice.geom[k].v0;
                        ot.v1 = slice.geom[k].v1;
                        ot.v2 = slice.geom[k].v2;
                        ot.n0 = slice.shading[k].n0;
                        ot.n1 = slice.shading[k].n1;
                        ot.n2 = slice.shading[k].n2;
                    }
                };
                const DisplacementOptions dOpts = ToDisplacementOptions(shapeDisp.desc, true);
                bool isProcDisp = false;
                if (!shapeDisp.texRef.empty() && texMap.count(shapeDisp.texRef) > 0) {
                    PbrtTexture& dt = texMap.at(shapeDisp.texRef);
                    if (dt.IsProceduralGraph() ||
                        ((dt.hasImageSpec || dt.hasImage) && dt.HasImageTransform())) {
                        isProcDisp = true;
                        const int32_t dispNodeId = EnsurePbrtProcNode(dt, baseDir, texCache, out);
                        HostProceduralMaterialBinding& pb =
                            EnsureProceduralMaterialBinding(&out->proceduralBindings, shapeMatId);
                        pb.channelNode[static_cast<size_t>(ProceduralChannel::kDisplacement)] =
                            dispNodeId;
                        if (shapeMatId < out->materials.size()) {
                            out->materials[shapeMatId].flags |= kMatFlagProcedural;
                        }
                        if (objCapture == nullptr && out->mesh.geom.size() > prevTriCount) {
                            DisplaceSceneMeshSliceProcedural(out, prevTriCount, shapeMatId, dOpts);
                        } else if (objCapture != nullptr && objCapture->size() > prevObjTriCount) {
                            applyObjCaptureDisplace([&](HostTriangleMesh* slice) {
                                DisplaceMeshProcedural(slice, *out, dOpts, shapeMatId);
                            });
                        }
                        pb.displacementApplied = true;
                    }
                }
                HostTexture dispTex;
                if (!isProcDisp && ResolvePbrtDisplacementTexture(shapeDisp, texMap, texCache, out,
                                                                  baseDir, &dispTex)) {
                    if (objCapture == nullptr && out->mesh.geom.size() > prevTriCount) {
                        DisplaceSceneMeshSlice(out, prevTriCount, dispTex, dOpts);
                    } else if (objCapture != nullptr && objCapture->size() > prevObjTriCount) {
                        applyObjCaptureDisplace([&](HostTriangleMesh* slice) {
                            DisplaceMesh(slice, dispTex, dOpts, &out->textures);
                        });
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

    return out->HasRenderableContent();
}

} // namespace pbrt
