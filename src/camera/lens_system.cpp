#include "camera/lens_system.hpp"
#include "lights/light_bvh_builder.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace pbrt {

namespace {

std::string ToLowerAscii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string TrimAscii(const std::string& s) {
    size_t start = 0u;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start])) != 0) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1u])) != 0) {
        --end;
    }
    return s.substr(start, end - start);
}

bool TryParseFloat(const std::string& tok, float* out) {
    if (tok.empty()) return false;
    char* endPtr = nullptr;
    float v = std::strtof(tok.c_str(), &endPtr);
    if (endPtr == tok.c_str() || *endPtr != '\0' || !std::isfinite(v)) return false;
    *out = v;
    return true;
}

bool IntersectInterfaceHost(const Point3f& ro, const Vec3f& rd, float zVertex,
                            const GpuLensElement& elem, float* tHit, Normal3f* nOut) {
    if (elem.IsFlat()) {
        if (std::fabs(rd.z) < 1e-7f) return false;
        float t = (zVertex - ro.z) / rd.z;
        if (t <= 1e-5f) return false;
        *tHit = t;
        *nOut = Normal3f(0.0f, 0.0f, (rd.z > 0.0f) ? -1.0f : 1.0f);
        return true;
    }
    float radius = elem.curvatureRadiusMm;
    Point3f center(0.0f, 0.0f, zVertex - radius);
    Vec3f oc = ro - center;
    float b = Dot(oc, rd);
    float c = Dot(oc, oc) - radius * radius;
    float disc = b * b - c;
    if (disc < 0.0f) return false;
    float sqrtD = std::sqrt(disc);
    bool useFar = (radius * rd.z > 0.0f);
    float t = useFar ? (-b + sqrtD) : (-b - sqrtD);
    if (t <= 1e-5f) return false;

    Point3f ph = ro + t * rd;
    Normal3f n = Normalize((ph - center) * (1.0f / radius));
    if (Dot(n, rd) > 0.0f) n = -n;
    *tHit = t;
    *nOut = n;
    return true;
}

bool RefractHost(const Vec3f& rd, const Normal3f& n, float curIor, float nextIor, Vec3f* outRd) {
    if (std::fabs(curIor - nextIor) <= 1e-4f) {
        *outRd = rd;
        return true;
    }
    float eta = curIor / std::fmax(1e-4f, nextIor);
    float cosI = Clamp(Dot(-rd, n), 0.0f, 1.0f);
    float sin2T = eta * eta * std::fmax(0.0f, 1.0f - cosI * cosI);
    if (sin2T >= 1.0f) return false;
    float cosT = std::sqrt(1.0f - sin2T);
    *outRd = Normalize(eta * rd + (eta * cosI - cosT) * Vec3f(n.x, n.y, n.z));
    return true;
}

bool TraceFrontToRear(const std::vector<GpuLensElement>& elements, Point3f ro, Vec3f rd,
                      float stopSemiDiamMm, bool enforceApertures, Point3f* outO, Vec3f* outD) {
    if (elements.empty()) return false;
    float zVertex = 0.0f;
    float curIor = 1.0f;
    for (size_t i = 0u; i < elements.size(); ++i) {
        const GpuLensElement& e = elements[i];
        float tHit = 0.0f;
        Normal3f n(0.0f, 0.0f, 1.0f);
        if (!IntersectInterfaceHost(ro, rd, zVertex, e, &tHit, &n)) {
            return false;
        }
        Point3f pHit = ro + tHit * rd;
        if (enforceApertures) {
            float maxR = ((e.flags & kLensElemFlagStop) != 0u && stopSemiDiamMm > 0.0f)
                             ? stopSemiDiamMm
                             : e.semiDiameterMm;
            if (pHit.x * pHit.x + pHit.y * pHit.y > maxR * maxR) {
                return false;
            }
        }
        float nextIor = (e.ior > 0.0f) ? e.ior : 1.0f;
        Vec3f refrRd = rd;
        if (!RefractHost(rd, n, curIor, nextIor, &refrRd)) {
            return false;
        }
        ro = pHit;
        rd = refrRd;
        curIor = nextIor;
        if (i + 1u < elements.size()) {
            zVertex -= e.thicknessMm;
        }
    }
    *outO = ro;
    *outD = rd;
    return true;
}

bool TraceRearToFront(const std::vector<GpuLensElement>& elements, float filmZMm, Point3f ro,
                      Vec3f rd, float stopSemiDiamMm, bool enforceApertures, Point3f* outO,
                      Vec3f* outD) {
    if (elements.empty()) return false;
    float zVertex = filmZMm;
    float curIor = (elements.back().ior > 0.0f) ? elements.back().ior : 1.0f;
    for (int idx = static_cast<int>(elements.size()) - 1; idx >= 0; --idx) {
        const GpuLensElement& e = elements[static_cast<size_t>(idx)];
        float tHit = 0.0f;
        Normal3f n(0.0f, 0.0f, -1.0f);
        if (!IntersectInterfaceHost(ro, rd, zVertex, e, &tHit, &n)) {
            return false;
        }
        Point3f pHit = ro + tHit * rd;
        if (enforceApertures) {
            float maxR = ((e.flags & kLensElemFlagStop) != 0u && stopSemiDiamMm > 0.0f)
                             ? stopSemiDiamMm
                             : e.semiDiameterMm;
            if (pHit.x * pHit.x + pHit.y * pHit.y > maxR * maxR) {
                return false;
            }
        }
        float nextIor = 1.0f;
        if (idx > 0) {
            float prevIor = elements[static_cast<size_t>(idx - 1)].ior;
            nextIor = (prevIor > 0.0f) ? prevIor : 1.0f;
        }
        Vec3f refrRd = rd;
        if (!RefractHost(rd, n, curIor, nextIor, &refrRd)) {
            return false;
        }
        ro = pHit;
        rd = refrRd;
        curIor = nextIor;
        if (idx > 0) {
            zVertex += elements[static_cast<size_t>(idx - 1)].thicknessMm;
        }
    }
    if (rd.z <= 1e-4f) return false;
    *outO = ro;
    *outD = rd;
    return true;
}

float ComputeLensInternalTrackMm(const std::vector<GpuLensElement>& elements) {
    float track = 0.0f;
    for (size_t i = 0u; i + 1u < elements.size(); ++i) {
        track += elements[i].thicknessMm;
    }
    return track;
}

} // namespace

GpuCameraResources CompiledLensSystem::MakeHostResources() const {
    GpuCameraResources r{};
    if (!valid || elements.empty()) return r;
    r.lensElements = elements.data();
    r.exitPupils = exitPupils.empty() ? nullptr : exitPupils.data();
    r.lensElementCount = static_cast<uint32_t>(elements.size());
    r.exitPupilZones = static_cast<uint32_t>(exitPupils.size());
    r.lensFilmZMm = filmZMm;
    r.lensTotalLenMm = totalLenMm;
    r.lensStopSemiDiamMm = effectiveStopSemiDiamMm;
    r.lensEffFocalMm = cardinal.valid ? cardinal.effFocalLengthMm : 50.0f;
    r.exitPupilDiagMm = halfDiagMm;
    r.exitPupilArea0 = exitPupilArea0;
    return r;
}

bool LoadLensPresetElements(LensPresetId presetId, std::vector<LensElement>* out) {
    if (out == nullptr) return false;
    uint32_t rawId = static_cast<uint32_t>(presetId);
    uint32_t count = GetLensElementCount(rawId);
    if (count == 0u) return false;
    out->clear();
    out->reserve(count);
    for (uint32_t i = 0u; i < count; ++i) {
        out->push_back(GetLensElement(rawId, i));
    }
    return true;
}

bool ParsePbrtLensString(const std::string& text, std::vector<LensElement>* out,
                         bool estimateAbbeIfMissing) {
    if (out == nullptr) return false;
    std::vector<LensElement> parsed;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        size_t hashPos = line.find('#');
        if (hashPos != std::string::npos) {
            line.erase(hashPos);
        }
        std::string trimmed = TrimAscii(line);
        if (trimmed.empty()) continue;

        std::istringstream ls(trimmed);
        std::vector<float> cols;
        std::string tok;
        while (ls >> tok) {
            float v = 0.0f;
            if (!TryParseFloat(tok, &v)) {
                cols.clear();
                break;
            }
            cols.push_back(v);
        }
        if (cols.size() < 4u) continue;

        float radius = cols[0];
        float thickness = cols[1];
        float ior = (cols[2] <= 0.0f) ? 1.0f : cols[2];
        float semiDiam = 0.5f * std::fabs(cols[3]);
        float abbeVd = 0.0f;
        if (cols.size() >= 5u && cols[4] > 0.0f) {
            abbeVd = cols[4];
        } else if (estimateAbbeIfMissing && ior > 1.01f) {
            abbeVd = Clamp(180.0f - 80.0f * ior, 20.0f, 70.0f);
        }
        if (semiDiam <= 0.0f) continue;
        parsed.push_back(LensElement{radius, thickness, ior, semiDiam, abbeVd});
    }
    if (parsed.empty()) return false;
    *out = std::move(parsed);
    return true;
}

bool ParsePbrtLensFile(const std::string& path, std::vector<LensElement>* out,
                       bool estimateAbbeIfMissing) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return ParsePbrtLensString(oss.str(), out, estimateAbbeIfMissing);
}

bool ParseZemaxLensString(const std::string& text, std::vector<LensElement>* out,
                          int* outStopIndex) {
    if (out == nullptr) return false;
    if (outStopIndex != nullptr) *outStopIndex = -1;

    struct ZmxSurf {
        int index = -1;
        float curv = 0.0f;
        float disz = 0.0f;
        bool diszInf = false;
        float ior = 1.0f;
        float abbeVd = 0.0f;
        float semiDiam = 0.0f;
        bool isStop = false;
    };

    float unitScaleToMm = 1.0f;
    std::vector<ZmxSurf> surfs;
    ZmxSurf* cur = nullptr;

    std::string cleanText = text;
    if (cleanText.size() >= 3u && static_cast<unsigned char>(cleanText[0]) == 0xEFu &&
        static_cast<unsigned char>(cleanText[1]) == 0xBBu &&
        static_cast<unsigned char>(cleanText[2]) == 0xBFu) {
        cleanText.erase(0u, 3u);
    }

    std::istringstream iss(cleanText);
    std::string line;
    while (std::getline(iss, line)) {
        std::string trimmed = TrimAscii(line);
        if (trimmed.empty() || trimmed[0] == '!' || trimmed[0] == '#') continue;

        std::istringstream ls(trimmed);
        std::string key;
        ls >> key;
        std::string keyUp = key;
        for (char& c : keyUp) {
            c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        }

        if (keyUp == "UNIT") {
            std::string unitTok;
            ls >> unitTok;
            std::string uLow = ToLowerAscii(unitTok);
            if (uLow == "cm") {
                unitScaleToMm = 10.0f;
            } else if (uLow == "m") {
                unitScaleToMm = 1000.0f;
            } else if (uLow == "in") {
                unitScaleToMm = 25.4f;
            } else {
                unitScaleToMm = 1.0f;
            }
        } else if (keyUp == "SURF") {
            int surfIdx = static_cast<int>(surfs.size());
            std::string idxTok;
            if (ls >> idxTok) {
                char* endPtr = nullptr;
                long parsedIdx = std::strtol(idxTok.c_str(), &endPtr, 10);
                if (endPtr != idxTok.c_str() && *endPtr == '\0') {
                    surfIdx = static_cast<int>(parsedIdx);
                }
            }
            surfs.push_back(ZmxSurf{});
            cur = &surfs.back();
            cur->index = surfIdx;
        } else if (cur != nullptr) {
            if (keyUp == "CURV") {
                std::string tok;
                if (ls >> tok) {
                    float cVal = 0.0f;
                    if (TryParseFloat(tok, &cVal)) cur->curv = cVal;
                }
            } else if (keyUp == "DISZ") {
                std::string tok;
                if (ls >> tok) {
                    std::string low = ToLowerAscii(tok);
                    if (low == "infinity" || low == "inf") {
                        cur->diszInf = true;
                        cur->disz = 0.0f;
                    } else {
                        float dVal = 0.0f;
                        if (TryParseFloat(tok, &dVal)) cur->disz = dVal;
                    }
                }
            } else if (keyUp == "DIAM") {
                std::string tok;
                if (ls >> tok) {
                    float rVal = 0.0f;
                    if (TryParseFloat(tok, &rVal)) cur->semiDiam = std::fabs(rVal);
                }
            } else if (keyUp == "STOP") {
                cur->isStop = true;
            } else if (keyUp == "GLAS") {
                std::string glassName;
                if (ls >> glassName) {
                    std::vector<float> nums;
                    std::string tok;
                    while (ls >> tok) {
                        float v = 0.0f;
                        if (TryParseFloat(tok, &v)) nums.push_back(v);
                    }
                    if (nums.size() >= 4u && nums[2] >= 1.0f) {
                        cur->ior = nums[2];
                        cur->abbeVd = std::fmax(0.0f, nums[3]);
                    } else if (nums.size() >= 2u && nums[0] >= 1.0f) {
                        cur->ior = nums[0];
                        cur->abbeVd = std::fmax(0.0f, nums[1]);
                    } else if (nums.size() == 1u && nums[0] >= 1.0f) {
                        cur->ior = nums[0];
                    }
                }
            }
        }
    }

    if (surfs.empty()) return false;

    size_t startIdx = 0u;
    if (surfs.size() > 1u && (surfs[0].index == 0 || surfs[0].diszInf)) {
        startIdx = 1u;
    }

    size_t endIdx = surfs.size();
    if (endIdx > startIdx + 1u) {
        const ZmxSurf& last = surfs[endIdx - 1u];
        if (!last.isStop && std::fabs(last.curv) < 1e-10f && std::fabs(last.disz) < 1e-6f &&
            last.ior <= 1.0001f) {
            --endIdx;
        }
    }

    std::vector<LensElement> parsed;
    parsed.reserve(endIdx - startIdx);
    int foundStop = -1;
    for (size_t i = startIdx; i < endIdx; ++i) {
        const ZmxSurf& s = surfs[i];
        if (s.diszInf) continue;
        float radiusMm = (std::fabs(s.curv) > 1e-10f) ? (unitScaleToMm / s.curv) : 0.0f;
        float thickMm = s.disz * unitScaleToMm;
        float semiDiamMm = (s.semiDiam > 0.0f) ? (s.semiDiam * unitScaleToMm) : 10.0f;
        if (s.isStop && foundStop < 0) {
            foundStop = static_cast<int>(parsed.size());
        }
        parsed.push_back(LensElement{radiusMm, thickMm, s.ior, semiDiamMm, s.abbeVd});
    }

    if (parsed.empty()) return false;
    *out = std::move(parsed);
    if (outStopIndex != nullptr) *outStopIndex = foundStop;
    return true;
}

bool ParseZemaxLensFile(const std::string& path, std::vector<LensElement>* out, int* outStopIndex) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return ParseZemaxLensString(oss.str(), out, outStopIndex);
}

bool LoadLensElementsAuto(const std::string& lensFileOrPreset, uint32_t fallbackPresetId,
                          std::vector<LensElement>* out, int* outExplicitStop) {
    if (out == nullptr) return false;
    if (outExplicitStop != nullptr) *outExplicitStop = -1;

    if (!lensFileOrPreset.empty()) {
        uint32_t presetFromName = ParseLensPresetName(lensFileOrPreset);
        if (presetFromName > 0u) {
            return LoadLensPresetElements(static_cast<LensPresetId>(presetFromName), out);
        }
        std::filesystem::path p(lensFileOrPreset);
        std::error_code ec;
        if (std::filesystem::exists(p, ec)) {
            std::string ext = ToLowerAscii(p.extension().string());
            if (ext == ".zmx") {
                if (ParseZemaxLensFile(lensFileOrPreset, out, outExplicitStop)) return true;
            } else {
                if (ParsePbrtLensFile(lensFileOrPreset, out, false)) return true;
                if (ParseZemaxLensFile(lensFileOrPreset, out, outExplicitStop)) return true;
            }
        }
    }

    uint32_t pid = (fallbackPresetId > 0u) ? fallbackPresetId : 1u;
    return LoadLensPresetElements(static_cast<LensPresetId>(pid), out);
}

uint32_t FindLensStopIndex(const std::vector<GpuLensElement>& elements) {
    if (elements.empty()) return 0u;

    for (uint32_t i = 0u; i < static_cast<uint32_t>(elements.size()); ++i) {
        if ((elements[i].flags & kLensElemFlagStop) != 0u) return i;
    }

    bool foundFlat = false;
    uint32_t bestFlatIdx = 0u;
    float bestFlatR = 1e30f;
    uint32_t bestOverallIdx = 0u;
    float bestOverallR = 1e30f;

    for (uint32_t i = 0u; i < static_cast<uint32_t>(elements.size()); ++i) {
        const GpuLensElement& e = elements[i];
        if (e.semiDiameterMm < bestOverallR) {
            bestOverallR = e.semiDiameterMm;
            bestOverallIdx = i;
        }
        if (e.IsFlat() && e.semiDiameterMm < bestFlatR) {
            foundFlat = true;
            bestFlatR = e.semiDiameterMm;
            bestFlatIdx = i;
        }
    }
    return foundFlat ? bestFlatIdx : bestOverallIdx;
}

LensCardinalPoints ComputeLensCardinalPoints(const std::vector<GpuLensElement>& elements) {
    LensCardinalPoints cp{};
    if (elements.empty()) return cp;

    float minSemiDiam = elements[0].semiDiameterMm;
    for (const auto& e : elements) {
        if (e.semiDiameterMm > 0.0f) {
            minSemiDiam = std::min(minSemiDiam, e.semiDiameterMm);
        }
    }
    float h = Clamp(0.05f * minSemiDiam, 0.05f, 0.5f);
    float internalTrack = ComputeLensInternalTrackMm(elements);
    float zRear = -internalTrack;

    Point3f outO1(0.0f);
    Vec3f outD1(0.0f);
    if (!TraceFrontToRear(elements, Point3f(h, 0.0f, 1.0f), Vec3f(0.0f, 0.0f, -1.0f), 0.0f, false,
                          &outO1, &outD1)) {
        return cp;
    }
    if (std::fabs(outD1.x) < 1e-7f || outD1.z >= -1e-4f) {
        return cp;
    }
    float tFImg = -outO1.x / outD1.x;
    float tPImg = (h - outO1.x) / outD1.x;
    cp.imageFocalZMm = outO1.z + tFImg * outD1.z;
    cp.imagePrincipalZMm = outO1.z + tPImg * outD1.z;
    cp.effFocalLengthMm = cp.imagePrincipalZMm - cp.imageFocalZMm;
    cp.infinityBackFocalMm = zRear - cp.imageFocalZMm;

    constexpr float kTempFilmZ = 10.0f;
    float frontZTemp = kTempFilmZ + internalTrack;
    Point3f outO2(0.0f);
    Vec3f outD2(0.0f);
    if (!TraceRearToFront(elements, kTempFilmZ, Point3f(h, 0.0f, kTempFilmZ - 1.0f),
                          Vec3f(0.0f, 0.0f, 1.0f), 0.0f, false, &outO2, &outD2)) {
        return cp;
    }
    if (std::fabs(outD2.x) < 1e-7f || outD2.z <= 1e-4f) {
        return cp;
    }
    float tFObj = -outO2.x / outD2.x;
    float tPObj = (h - outO2.x) / outD2.x;
    cp.objectFocalZMm = (outO2.z + tFObj * outD2.z) - frontZTemp;
    cp.objectPrincipalZMm = (outO2.z + tPObj * outD2.z) - frontZTemp;

    if (std::isfinite(cp.effFocalLengthMm) && cp.effFocalLengthMm > 1e-2f &&
        std::isfinite(cp.infinityBackFocalMm) && cp.infinityBackFocalMm > 0.1f) {
        cp.valid = true;
    }
    return cp;
}

float SolveLensFocusZMm(const std::vector<GpuLensElement>& elements, float focalDistanceM,
                        float stopSemiDiamMm, const LensCardinalPoints& cardinal) {
    if (elements.empty()) return 50.0f;
    float fallbackZ = (elements.back().thicknessMm > 0.5f) ? elements.back().thicknessMm : 50.0f;
    if (!cardinal.valid) return fallbackZ;

    float dInf = cardinal.infinityBackFocalMm;
    float efl = cardinal.effFocalLengthMm;
    float internalTrack = ComputeLensInternalTrackMm(elements);

    bool isInfinity = (!std::isfinite(focalDistanceM) || focalDistanceM >= 1e5f);
    float zObjMm = focalDistanceM * 1000.0f;
    float guessZ = dInf;
    if (!isInfinity) {
        float minObjOffset = std::fmax(1.0f, 0.05f * efl);
        float objFromF = std::fmax(minObjOffset, zObjMm - cardinal.objectFocalZMm);
        guessZ = dInf + (efl * efl) / objFromF;
    }

    float rearSemi = elements.back().semiDiameterMm;
    float refStop = (stopSemiDiamMm > 0.0f) ? stopSemiDiamMm : rearSemi;
    float rTest = Clamp(0.1f * std::min(refStop, rearSemi), 0.05f, 1.5f);

    auto evalSignedError = [&](float filmZ, float* outErr) -> bool {
        Vec3f rd = Normalize(Vec3f(rTest, 0.0f, filmZ));
        Point3f outO(0.0f);
        Vec3f outD(0.0f);
        if (!TraceRearToFront(elements, filmZ, Point3f(0.0f, 0.0f, 0.0f), rd, stopSemiDiamMm, false,
                              &outO, &outD)) {
            return false;
        }
        if (isInfinity) {
            *outErr = outD.x;
            return true;
        }
        float zFront = filmZ + internalTrack;
        float zTarget = zFront + zObjMm;
        float tObj = (zTarget - outO.z) / outD.z;
        *outErr = outO.x + tObj * outD.x;
        return true;
    };

    float errGuess = 0.0f;
    if (!evalSignedError(guessZ, &errGuess)) {
        return std::fmax(0.5f, guessZ);
    }
    if (std::fabs(errGuess) < 1e-4f) {
        return std::fmax(0.5f, guessZ);
    }

    float lo = guessZ;
    float hi = guessZ;
    float errLo = errGuess;
    float errHi = errGuess;

    float step = std::fmax(0.25f, 0.02f * guessZ);
    if (errGuess > 0.0f) {
        for (int iter = 0; iter < 20; ++iter) {
            hi += step;
            float e = 0.0f;
            if (!evalSignedError(hi, &e)) break;
            errHi = e;
            if (errHi <= 0.0f) break;
            lo = hi;
            errLo = errHi;
            step *= 1.8f;
        }
    } else {
        for (int iter = 0; iter < 20; ++iter) {
            float cand = std::fmax(0.25f, lo - step);
            float e = 0.0f;
            if (!evalSignedError(cand, &e)) break;
            lo = cand;
            errLo = e;
            if (errLo >= 0.0f || lo <= 0.25f) break;
            hi = lo;
            errHi = errLo;
            step *= 1.8f;
        }
    }

    if (errLo >= 0.0f && errHi <= 0.0f && hi > lo) {
        for (int iter = 0; iter < 28; ++iter) {
            float mid = 0.5f * (lo + hi);
            float errMid = 0.0f;
            if (!evalSignedError(mid, &errMid)) break;
            if (errMid > 0.0f) {
                lo = mid;
            } else {
                hi = mid;
            }
            if (std::fabs(hi - lo) < 1e-4f) break;
        }
        return std::fmax(0.5f, 0.5f * (lo + hi));
    }
    return std::fmax(0.5f, guessZ);
}

void ComputeExitPupilBounds(const std::vector<GpuLensElement>& elements, float filmZMm,
                            float stopSemiDiamMm, float halfDiagMm, uint32_t numZones,
                            std::vector<GpuExitPupilBound>* outBounds) {
    if (outBounds == nullptr) return;
    outBounds->clear();
    if (elements.empty() || numZones == 0u) return;

    outBounds->resize(numZones);
    float rearR = elements.back().semiDiameterMm;
    float maxDiag = std::fmax(1e-3f, halfDiagMm);

    constexpr int kGridX = 64;
    constexpr int kGridYHalf = 32;
    const float cellX = (2.0f * rearR) / static_cast<float>(kGridX);
    const float cellY = rearR / static_cast<float>(kGridYHalf);
    const float padX = 2.0f * cellX;
    const float padY = 2.0f * cellY;

    for (uint32_t z = 0u; z < numZones; ++z) {
        float r0 = (static_cast<float>(z) / static_cast<float>(numZones)) * maxDiag;
        float r1 = (static_cast<float>(z + 1u) / static_cast<float>(numZones)) * maxDiag;
        float rSamples[3] = {r0, 0.5f * (r0 + r1), r1};

        float minX = 1e30f;
        float maxX = -1e30f;
        float maxAbsY = -1e30f;
        bool anyPass = false;

        for (int ix = 0; ix < kGridX; ++ix) {
            float px = -rearR + (static_cast<float>(ix) + 0.5f) * cellX;
            for (int iy = 0; iy < kGridYHalf; ++iy) {
                float py = (static_cast<float>(iy) + 0.5f) * cellY;
                if (px * px + py * py > rearR * rearR) continue;

                bool passed = false;
                for (float rFilm : rSamples) {
                    Point3f pFilm(rFilm, 0.0f, 0.0f);
                    Vec3f rd = Normalize(Point3f(px, py, filmZMm) - pFilm);
                    Point3f outO(0.0f);
                    Vec3f outD(0.0f);
                    if (TraceRearToFront(elements, filmZMm, pFilm, rd, stopSemiDiamMm, true, &outO,
                                         &outD)) {
                        passed = true;
                        break;
                    }
                }
                if (passed) {
                    anyPass = true;
                    minX = std::min(minX, px);
                    maxX = std::max(maxX, px);
                    maxAbsY = std::max(maxAbsY, py);
                }
            }
        }

        if (anyPass) {
            float bx0 = std::fmax(-rearR, minX - padX);
            float bx1 = std::fmin(rearR, maxX + padX);
            float byMax = std::fmin(rearR, maxAbsY + padY);
            (*outBounds)[z] = GpuExitPupilBound{bx0, -byMax, bx1, byMax};
        } else {
            (*outBounds)[z] = GpuExitPupilBound{1.0f, 1.0f, -1.0f, -1.0f};
        }
    }
}

bool CompileLensSystem(const std::vector<LensElement>& rawElements, float focalDistanceM,
                       float apertureRadiusM, float sensorWidthMm, float aspect,
                       CompiledLensSystem* out, int explicitStopIndex, float explicitHalfDiagMm) {
    if (out == nullptr || rawElements.empty()) return false;
    *out = CompiledLensSystem{};

    out->elements.reserve(rawElements.size());
    for (size_t i = 0u; i < rawElements.size(); ++i) {
        const LensElement& e = rawElements[i];
        GpuLensElement ge{};
        ge.curvatureRadiusMm = e.curvatureRadiusMm;
        ge.thicknessMm = e.thicknessMm;
        ge.ior = (e.ior > 0.0f) ? e.ior : 1.0f;
        ge.semiDiameterMm = std::fmax(0.1f, e.semiDiameterMm);
        ge.abbeVd = std::fmax(0.0f, e.abbeVd);
        ge.flags = (explicitStopIndex >= 0 && static_cast<size_t>(explicitStopIndex) == i)
                       ? kLensElemFlagStop
                       : 0u;
        if (std::fabs(e.curvatureRadiusMm) < 1e-4f) {
            ge.flags |= kLensElemFlagFlat;
        }
        out->elements.push_back(ge);
    }

    out->stopIndex = FindLensStopIndex(out->elements);
    out->elements[out->stopIndex].flags |= kLensElemFlagStop;
    out->physicalStopSemiDiamMm = out->elements[out->stopIndex].semiDiameterMm;

    if (apertureRadiusM > 0.0f) {
        float reqStopMm = apertureRadiusM * 1000.0f;
        out->effectiveStopSemiDiamMm = Clamp(reqStopMm, 0.1f, out->physicalStopSemiDiamMm);
    } else {
        out->effectiveStopSemiDiamMm = out->physicalStopSemiDiamMm;
    }

    out->cardinal = ComputeLensCardinalPoints(out->elements);
    out->filmZMm = SolveLensFocusZMm(out->elements, focalDistanceM, out->effectiveStopSemiDiamMm,
                                     out->cardinal);
    out->totalLenMm = out->filmZMm + ComputeLensInternalTrackMm(out->elements);

    float safeSensorW = std::fmax(1.0f, sensorWidthMm);
    float safeAspect = std::fmax(0.05f, aspect);
    float halfW = 0.5f * safeSensorW;
    float halfH = halfW / safeAspect;
    out->halfDiagMm =
        (explicitHalfDiagMm > 0.0f) ? explicitHalfDiagMm : std::sqrt(halfW * halfW + halfH * halfH);

    ComputeExitPupilBounds(out->elements, out->filmZMm, out->effectiveStopSemiDiamMm,
                           out->halfDiagMm, kExitPupilZones, &out->exitPupils);

    out->exitPupilArea0 = 0.0f;
    if (!out->exitPupils.empty()) {
        const GpuExitPupilBound& b0 = out->exitPupils[0];
        if (b0.maxX > b0.minX && b0.maxY > b0.minY) {
            out->exitPupilArea0 = (b0.maxX - b0.minX) * (b0.maxY - b0.minY);
        }
    }
    if (out->exitPupilArea0 <= 1e-6f) {
        float r = out->elements.back().semiDiameterMm;
        out->exitPupilArea0 = 4.0f * r * r;
    }

    out->valid = true;
    return true;
}

bool BuildBokehApertureData(const HostTexture& tex, std::vector<AliasEntry>* outAlias,
                            std::vector<float>* outMask, uint32_t* outW, uint32_t* outH) {
    if (!tex.Valid() || outAlias == nullptr || outMask == nullptr || outW == nullptr ||
        outH == nullptr) {
        return false;
    }
    uint32_t w = tex.width;
    uint32_t h = tex.height;
    size_t n = static_cast<size_t>(w) * h;
    if (n == 0u) return false;

    std::vector<float> weights(n, 0.0f);
    float maxLum = 0.0f;
    double sumLum = 0.0;
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            Vec4f c = tex.FetchLinearTexel(x, y);
            float lum = std::fmax(0.0f, 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z);
            weights[static_cast<size_t>(y) * w + x] = lum;
            maxLum = std::fmax(maxLum, lum);
            sumLum += static_cast<double>(lum);
        }
    }
    if (maxLum <= 1e-8f || sumLum <= 1e-8) return false;

    outMask->resize(n);
    float invMax = 1.0f / maxLum;
    for (size_t i = 0u; i < n; ++i) {
        (*outMask)[i] = Clamp(weights[i] * invMax, 0.0f, 1.0f);
    }

    BuildAliasTable(weights, outAlias);
    *outW = w;
    *outH = h;
    return !outAlias->empty();
}

} // namespace pbrt
