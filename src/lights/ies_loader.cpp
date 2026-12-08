#include "lights/ies_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>

namespace pbrt {

namespace {

float SampleGridBilinear(const std::vector<float>& vals, const std::vector<float>& vAngles,
                         const std::vector<float>& hAngles, float thetaDeg, float phiDeg) {
    size_t nV = vAngles.size();
    size_t nH = hAngles.size();
    if (nV == 0 || nH == 0 || vals.size() < nV * nH) return 0.0f;

    // Fold phiDeg according to horizontal symmetry in the IES table
    float hMax = hAngles.back();
    float p = std::fmod(phiDeg, 360.0f);
    if (p < 0.0f) p += 360.0f;
    if (nH == 1 || hMax <= 0.001f) {
        p = hAngles.front();
    } else if (hMax <= 90.001f) {
        p = std::fmod(p, 180.0f);
        if (p > 90.0f) p = 180.0f - p;
    } else if (hMax <= 180.001f) {
        if (p > 180.0f) p = 360.0f - p;
    }

    auto findBracket = [](const std::vector<float>& arr, float val, size_t& i0, size_t& i1,
                          float& t) {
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
    };

    if (thetaDeg < vAngles.front() || thetaDeg > vAngles.back()) {
        // Beyond measured vertical angles (e.g. >90 deg for downlights) -> 0
        if (thetaDeg > vAngles.back() + 1e-3f || thetaDeg < vAngles.front() - 1e-3f) {
            return 0.0f;
        }
    }

    size_t v0 = 0, v1 = 0, h0 = 0, h1 = 0;
    float tv = 0.0f, th = 0.0f;
    findBracket(vAngles, thetaDeg, v0, v1, tv);
    findBracket(hAngles, p, h0, h1, th);

    float c00 = vals[h0 * nV + v0];
    float c10 = vals[h0 * nV + v1];
    float c01 = vals[h1 * nV + v0];
    float c11 = vals[h1 * nV + v1];
    float cv0 = c00 + (c10 - c00) * tv;
    float cv1 = c01 + (c11 - c01) * tv;
    return cv0 + (cv1 - cv0) * th;
}

} // namespace

bool LoadIESProfileFromMemory(const std::string& text, HostTexture* outTex, float* outPeakCandela) {
    if (outTex == nullptr || text.empty()) return false;

    std::istringstream iss(text);
    std::string line;
    bool foundTilt = false;
    std::string tiltVal;
    while (std::getline(iss, line)) {
        // Trim leading whitespace
        size_t pos = line.find_first_not_of(" \t\r\n");
        if (pos == std::string::npos) continue;
        std::string trimmed = line.substr(pos);
        if (trimmed.rfind("TILT=", 0) == 0) {
            foundTilt = true;
            tiltVal = trimmed.substr(5);
            break;
        }
    }
    if (!foundTilt) return false;

    if (tiltVal.rfind("INCLUDE", 0) == 0) {
        // Skip 4 lines of lamp-to-luminaire geometry & tilt factors
        for (int i = 0; i < 4; ++i) {
            if (!std::getline(iss, line)) return false;
        }
    }

    std::vector<float> nums;
    float val = 0.0f;
    while (iss >> val) {
        nums.push_back(val);
    }

    // Header has 13 numeric tokens before angles
    if (nums.size() < 15) return false;
    float candelaMult = nums[2];
    int nV = static_cast<int>(std::lround(nums[3]));
    int nH = static_cast<int>(std::lround(nums[4]));
    if (nV <= 0 || nH <= 0) return false;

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
    outTex->wrap = TextureWrap::kClamp;
    outTex->isSRGB = false;
    outTex->isHDR = true;
    outTex->rgbaLinear.resize(static_cast<size_t>(kTexW) * kTexH * 4u, 1.0f);

    for (uint32_t y = 0; y < kTexH; ++y) {
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kTexH);
        float thetaDeg = v * 180.0f;
        for (uint32_t x = 0; x < kTexW; ++x) {
            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kTexW);
            float phiDeg = u * 360.0f;
            float intensity = SampleGridBilinear(candela, vAngles, hAngles, thetaDeg, phiDeg);
            size_t idx = (static_cast<size_t>(y) * kTexW + x) * 4u;
            outTex->rgbaLinear[idx + 0u] = intensity;
            outTex->rgbaLinear[idx + 1u] = intensity;
            outTex->rgbaLinear[idx + 2u] = intensity;
            outTex->rgbaLinear[idx + 3u] = 1.0f;
        }
    }
    return true;
}

bool LoadIESProfileFromFile(const std::string& path, HostTexture* outTex, float* outPeakCandela) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::fprintf(stderr, "[IES] Failed to open %s\n", path.c_str());
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return LoadIESProfileFromMemory(oss.str(), outTex, outPeakCandela);
}

} // namespace pbrt
