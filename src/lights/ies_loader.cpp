#include "lights/ies_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

namespace pbrt {

namespace {

std::string TrimWhitespace(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b])) != 0)
        ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])) != 0)
        --e;
    return s.substr(b, e - b);
}

std::string ToUpperAscii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    }
    return s;
}

bool ParseTiltStream(std::istream& in, float tiltDeg, float* outMultiplier) {
    float lampToLuminaireGeom = 0.0f;
    float numTiltRaw = 0.0f;
    if (!(in >> lampToLuminaireGeom >> numTiltRaw)) return false;
    (void)lampToLuminaireGeom;
    int numTilt = static_cast<int>(std::lround(numTiltRaw));
    if (numTilt < 0 || numTilt > 10000) return false;
    if (numTilt == 0) {
        *outMultiplier = 1.0f;
        return true;
    }

    std::vector<float> angles(static_cast<size_t>(numTilt));
    std::vector<float> factors(static_cast<size_t>(numTilt));
    for (int i = 0; i < numTilt; ++i) {
        if (!(in >> angles[static_cast<size_t>(i)])) return false;
    }
    for (int i = 0; i < numTilt; ++i) {
        if (!(in >> factors[static_cast<size_t>(i)])) return false;
        factors[static_cast<size_t>(i)] = std::max(0.0f, factors[static_cast<size_t>(i)]);
    }

    if (numTilt == 1 || tiltDeg <= angles.front()) {
        *outMultiplier = factors.front();
        return true;
    }
    if (tiltDeg >= angles.back()) {
        *outMultiplier = factors.back();
        return true;
    }
    auto it = std::upper_bound(angles.begin(), angles.end(), tiltDeg);
    size_t i1 = static_cast<size_t>(it - angles.begin());
    size_t i0 = (i1 > 0u) ? (i1 - 1u) : 0u;
    float span = angles[i1] - angles[i0];
    float t = (span > 1e-6f) ? Clamp((tiltDeg - angles[i0]) / span, 0.0f, 1.0f) : 0.0f;
    *outMultiplier = factors[i0] + (factors[i1] - factors[i0]) * t;
    return true;
}

void FindBracket(const std::vector<float>& arr, float val, size_t& i0, size_t& i1, float& t) {
    if (arr.size() == 1 || val <= arr.front()) {
        i0 = i1 = 0;
        t = 0.0f;
        return;
    }
    if (val >= arr.back()) {
        i0 = i1 = arr.size() - 1;
        t = 0.0f;
        return;
    }
    auto it = std::upper_bound(arr.begin(), arr.end(), val);
    i1 = static_cast<size_t>(it - arr.begin());
    i0 = i1 - 1;
    float span = arr[i1] - arr[i0];
    t = (span > 1e-6f) ? Clamp((val - arr[i0]) / span, 0.0f, 1.0f) : 0.0f;
}

float SampleGridBilinear(const std::vector<float>& vals, const std::vector<float>& vAngles,
                         const std::vector<float>& hAngles, int photometricType, float thetaRad,
                         float phiRad) {
    size_t nV = vAngles.size();
    size_t nH = hAngles.size();
    if (nV == 0 || nH == 0 || vals.size() < nV * nH) return 0.0f;

    float sinTheta = std::sin(thetaRad);
    float cosTheta = std::cos(thetaRad);
    float lx = sinTheta * std::cos(phiRad);
    float ly = sinTheta * std::sin(phiRad);
    float lz = cosTheta;
    constexpr float kRadToDeg = 180.0f / kPi;

    float vQuery = 0.0f;
    float hQuery = 0.0f;
    size_t v0 = 0, v1 = 0, h0 = 0, h1 = 0;
    float tv = 0.0f, th = 0.0f;

    if (photometricType == 2) {
        // Type B: vDeg = asin(y) in [-90, 90], hDeg = atan2(x, z) in [-90, 90]
        if (lz <= 0.0f && hAngles.front() >= -90.001f && hAngles.back() <= 90.001f) {
            return 0.0f;
        }
        vQuery = std::asin(Clamp(ly, -1.0f, 1.0f)) * kRadToDeg;
        hQuery = std::atan2(lx, lz) * kRadToDeg;
        if (nH > 1u && hAngles.front() >= -1e-3f) {
            hQuery = std::fabs(hQuery);
        }
        if (vQuery < vAngles.front() - 1e-3f || vQuery > vAngles.back() + 1e-3f) return 0.0f;
        if (nH > 1u && (hQuery < hAngles.front() - 1e-3f || hQuery > hAngles.back() + 1e-3f)) {
            return 0.0f;
        }
        FindBracket(vAngles, vQuery, v0, v1, tv);
        FindBracket(hAngles, hQuery, h0, h1, th);
    } else if (photometricType == 3) {
        // Type A: hDeg = asin(x) in [-90, 90], vDeg = atan2(y, z) in [-90, 90]
        if (lz <= 0.0f && vAngles.front() >= -90.001f && vAngles.back() <= 90.001f) {
            return 0.0f;
        }
        hQuery = std::asin(Clamp(lx, -1.0f, 1.0f)) * kRadToDeg;
        vQuery = std::atan2(ly, lz) * kRadToDeg;
        if (nH > 1u && hAngles.front() >= -1e-3f) {
            hQuery = std::fabs(hQuery);
        }
        if (vQuery < vAngles.front() - 1e-3f || vQuery > vAngles.back() + 1e-3f) return 0.0f;
        if (nH > 1u && (hQuery < hAngles.front() - 1e-3f || hQuery > hAngles.back() + 1e-3f)) {
            return 0.0f;
        }
        FindBracket(vAngles, vQuery, v0, v1, tv);
        FindBracket(hAngles, hQuery, h0, h1, th);
    } else {
        // Type C: thetaDeg = acos(z) in [0, 180], phiDeg = atan2(y, x) in [0, 360)
        float thetaDeg = std::acos(Clamp(lz, -1.0f, 1.0f)) * kRadToDeg;
        if (thetaDeg < vAngles.front() - 1e-3f || thetaDeg > vAngles.back() + 1e-3f) {
            return 0.0f;
        }
        float phiDeg = std::atan2(ly, lx) * kRadToDeg;
        float p = std::fmod(phiDeg, 360.0f);
        if (p < 0.0f) p += 360.0f;
        float hMax = hAngles.back();
        if (nH == 1u || hMax <= 0.001f) {
            p = hAngles.front();
        } else if (hMax <= 90.001f) {
            p = std::fmod(p, 180.0f);
            if (p > 90.0f) p = 180.0f - p;
        } else if (hMax <= 180.001f) {
            if (p > 180.0f) p = 360.0f - p;
        }

        FindBracket(vAngles, thetaDeg, v0, v1, tv);
        if (nH > 1u && hMax > 180.001f && p > hMax && hAngles.front() <= 0.001f &&
            360.0f - hMax > 1e-3f) {
            h0 = nH - 1u;
            h1 = 0u;
            th = Clamp((p - hMax) / (360.0f - hMax), 0.0f, 1.0f);
        } else {
            FindBracket(hAngles, p, h0, h1, th);
        }
    }

    float c00 = vals[h0 * nV + v0];
    float c10 = vals[h0 * nV + v1];
    float c01 = vals[h1 * nV + v0];
    float c11 = vals[h1 * nV + v1];
    float cv0 = c00 + (c10 - c00) * tv;
    float cv1 = c01 + (c11 - c01) * tv;
    return cv0 + (cv1 - cv0) * th;
}

} // namespace

bool LoadIESProfileFromMemoryImpl(const std::string& text, HostTexture* outTex,
                                  float* outPeakCandela, IESProfileInfo* outInfo, float tiltDeg,
                                  const std::string& primaryBaseDir,
                                  const std::string& fallbackBaseDir) {
    if (outTex == nullptr || text.empty()) return false;

    std::istringstream iss(text);
    std::string line;
    bool foundTilt = false;
    std::string tiltVal;
    while (std::getline(iss, line)) {
        std::string trimmed = TrimWhitespace(line);
        if (trimmed.empty()) continue;
        std::string upper = ToUpperAscii(trimmed);
        if (upper.rfind("TILT=", 0) == 0) {
            foundTilt = true;
            tiltVal = TrimWhitespace(trimmed.substr(5));
            break;
        }
    }
    if (!foundTilt) return false;

    float tiltMultiplier = 1.0f;
    std::string tiltUpper = ToUpperAscii(tiltVal);
    if (tiltUpper == "NONE" || tiltUpper.empty()) {
        tiltMultiplier = 1.0f;
    } else if (tiltUpper == "INCLUDE") {
        if (!ParseTiltStream(iss, tiltDeg, &tiltMultiplier)) return false;
    } else {
        if (tiltVal.size() >= 2u && ((tiltVal.front() == '"' && tiltVal.back() == '"') ||
                                     (tiltVal.front() == '\'' && tiltVal.back() == '\''))) {
            tiltVal = tiltVal.substr(1, tiltVal.size() - 2);
        }
        std::filesystem::path tiltPath(tiltVal);
        std::ifstream tiltFile;
        std::filesystem::path triedPath = tiltPath;
        auto tryOpen = [&](const std::filesystem::path& p) -> bool {
            if (p.empty()) return false;
            triedPath = p;
            tiltFile.clear();
            tiltFile.open(p);
            return tiltFile.is_open();
        };
        if (tiltPath.is_relative()) {
            bool opened = false;
            if (!primaryBaseDir.empty()) {
                opened = tryOpen(std::filesystem::path(primaryBaseDir) / tiltPath);
            }
            if (!opened && !fallbackBaseDir.empty() && fallbackBaseDir != primaryBaseDir) {
                opened = tryOpen(std::filesystem::path(fallbackBaseDir) / tiltPath);
            }
            if (!opened) {
                opened = tryOpen(tiltPath);
            }
            (void)opened;
        } else {
            tryOpen(tiltPath);
        }
        if (!tiltFile.is_open() || !ParseTiltStream(tiltFile, tiltDeg, &tiltMultiplier)) {
            std::fprintf(stderr, "[IES] Failed to load external tilt file '%s'\n",
                         triedPath.string().c_str());
            return false;
        }
    }

    std::vector<float> nums;
    float val = 0.0f;
    while (iss >> val) {
        nums.push_back(val);
    }

    // Header has 13 numeric tokens before angles
    if (nums.size() < 15) return false;
    float candelaMult = nums[2] * tiltMultiplier;
    int nV = static_cast<int>(std::lround(nums[3]));
    int nH = static_cast<int>(std::lround(nums[4]));
    int photoType = static_cast<int>(std::lround(nums[5]));
    if (nV <= 0 || nH <= 0) return false;
    if (photoType < 1 || photoType > 3) photoType = 1;

    size_t needed = 13u + static_cast<size_t>(nV) + static_cast<size_t>(nH) +
                    static_cast<size_t>(nV) * static_cast<size_t>(nH);
    if (nums.size() < needed) return false;

    size_t cur = 13u;
    std::vector<float> vAngles(static_cast<size_t>(nV));
    for (int i = 0; i < nV; ++i) {
        vAngles[static_cast<size_t>(i)] = nums[cur++];
    }
    std::vector<float> hAngles(static_cast<size_t>(nH));
    for (int i = 0; i < nH; ++i) {
        hAngles[static_cast<size_t>(i)] = nums[cur++];
    }
    std::vector<float> candela(static_cast<size_t>(nV) * static_cast<size_t>(nH));
    float maxC = 0.0f;
    for (float& c : candela) {
        c = std::max(0.0f, nums[cur++] * candelaMult);
        maxC = std::max(maxC, c);
    }
    if (maxC <= 0.0f) return false;
    if (outPeakCandela != nullptr) *outPeakCandela = maxC;

    float invMax = 1.0f / maxC;
    for (float& c : candela) {
        c *= invMax;
    }

    constexpr uint32_t kTexW = 128u;
    constexpr uint32_t kTexH = 64u;
    *outTex = HostTexture{};
    outTex->width = kTexW;
    outTex->height = kTexH;
    outTex->wrap = TextureWrap::kRepeat;
    outTex->wrapV = TextureWrap::kClamp;
    outTex->isSRGB = false;
    outTex->isHDR = true;
    outTex->rLinear.resize(static_cast<size_t>(kTexW) * kTexH, 0.0f);

    constexpr float kDTheta = kPi / static_cast<float>(kTexH);
    constexpr float kDPhi = 2.0f * kPi / static_cast<float>(kTexW);
    double fluxIntegral = 0.0;
    float minCosThetaE = 1.0f;
    bool anyNonZero = false;

    for (uint32_t y = 0; y < kTexH; ++y) {
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kTexH);
        float theta = v * kPi;
        float sinTheta = std::sin(theta);
        float rowEdgeCos = std::cos(std::min(kPi, theta + kDTheta)) - 1e-3f;
        for (uint32_t x = 0; x < kTexW; ++x) {
            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kTexW);
            float phi = u * 2.0f * kPi;
            float intensity = std::max(
                0.0f, SampleGridBilinear(candela, vAngles, hAngles, photoType, theta, phi));
            outTex->rLinear[static_cast<size_t>(y) * kTexW + x] = intensity;
            fluxIntegral += static_cast<double>(intensity) * static_cast<double>(sinTheta) *
                            static_cast<double>(kDTheta) * static_cast<double>(kDPhi);
            if (intensity > 1e-6f) {
                anyNonZero = true;
                minCosThetaE = std::min(minCosThetaE, rowEdgeCos);
            }
        }
    }

    if (outInfo != nullptr) {
        outInfo->peakCandela = maxC;
        outInfo->fluxScale =
            std::max(0.0f, static_cast<float>(fluxIntegral / (4.0 * static_cast<double>(kPi))));
        outInfo->cosThetaE = anyNonZero ? Clamp(minCosThetaE, -1.0f, 1.0f) : -1.0f;
        outInfo->photometricType = photoType;
        outInfo->tiltMultiplier = tiltMultiplier;
    }
    return true;
}

bool LoadIESProfileFromMemory(const std::string& text, HostTexture* outTex, float* outPeakCandela,
                              IESProfileInfo* outInfo, float tiltDeg, const std::string& baseDir) {
    return LoadIESProfileFromMemoryImpl(text, outTex, outPeakCandela, outInfo, tiltDeg, baseDir,
                                        "");
}

bool LoadIESProfileFromFile(const std::string& path, HostTexture* outTex, float* outPeakCandela,
                            IESProfileInfo* outInfo, float tiltDeg, const std::string& baseDir) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::fprintf(stderr, "[IES] Failed to open %s\n", path.c_str());
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string iesDir = std::filesystem::path(path).parent_path().string();
    return LoadIESProfileFromMemoryImpl(oss.str(), outTex, outPeakCandela, outInfo, tiltDeg, iesDir,
                                        baseDir);
}

} // namespace pbrt
