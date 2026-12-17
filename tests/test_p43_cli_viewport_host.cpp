#include "core/enum_descriptors.hpp"
#include "core/io_utils.hpp"
#include "core/math.cuh"
#include "core/path_config.hpp"
#include "display/benchmark_harness.hpp"
#include "display/introspection.hpp"
#include "display/preview_window.hpp"
#include "display/viewport_ux.hpp"
#include "scene/scene_loader.hpp"
#include "test_harness.hpp"

#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace pbrt_tests {

namespace {

bool ParseCsvLines(const std::string& text, std::vector<std::vector<std::string>>* outRows) {
    if (outRows == nullptr) return false;
    outRows->clear();
    std::vector<std::string> row;
    std::string field;
    bool inQuotes = false;
    bool atFieldStart = true;

    for (size_t i = 0u; i < text.size(); ++i) {
        const char ch = text[i];
        if (inQuotes) {
            if (ch == '"') {
                if (i + 1u < text.size() && text[i + 1u] == '"') {
                    field.push_back('"');
                    ++i;
                } else {
                    inQuotes = false;
                }
            } else {
                field.push_back(ch);
            }
        } else {
            if (atFieldStart && ch == '"') {
                inQuotes = true;
                atFieldStart = false;
            } else if (ch == ',') {
                row.push_back(field);
                field.clear();
                atFieldStart = true;
            } else if (ch == '\n') {
                row.push_back(field);
                field.clear();
                outRows->push_back(row);
                row.clear();
                atFieldStart = true;
            } else if (ch != '\r') {
                field.push_back(ch);
                atFieldStart = false;
            }
        }
    }
    if (inQuotes) return false;
    if (!atFieldStart || !field.empty() || !row.empty()) {
        row.push_back(field);
        outRows->push_back(row);
    }
    return true;
}

struct JsonValue {
    enum class Kind : std::uint8_t { kNull, kBool, kNumber, kString, kArray, kObject };
    Kind kind = Kind::kNull;
    bool boolVal = false;
    double numVal = 0.0;
    std::string strVal;
    std::vector<JsonValue> arrVal;
    std::map<std::string, JsonValue> objVal;
};

class StrictJsonParser {
public:
    explicit StrictJsonParser(const std::string& src) : src_(src) {}

    bool ParseRoot(JsonValue* out) {
        SkipWs();
        if (!ParseValue(out)) return false;
        SkipWs();
        return pos_ == src_.size();
    }

private:
    const std::string& src_;
    size_t pos_ = 0u;

    void SkipWs() {
        while (pos_ < src_.size() && (src_[pos_] == ' ' || src_[pos_] == '\t' ||
                                      src_[pos_] == '\n' || src_[pos_] == '\r')) {
            ++pos_;
        }
    }

    bool ParseValue(JsonValue* out) {
        SkipWs();
        if (pos_ >= src_.size()) return false;
        const char c = src_[pos_];
        if (c == '{') return ParseObject(out);
        if (c == '[') return ParseArray(out);
        if (c == '"') {
            out->kind = JsonValue::Kind::kString;
            return ParseString(&out->strVal);
        }
        if (c == 't' && src_.compare(pos_, 4u, "true") == 0) {
            pos_ += 4u;
            out->kind = JsonValue::Kind::kBool;
            out->boolVal = true;
            return true;
        }
        if (c == 'f' && src_.compare(pos_, 5u, "false") == 0) {
            pos_ += 5u;
            out->kind = JsonValue::Kind::kBool;
            out->boolVal = false;
            return true;
        }
        if (c == 'n' && src_.compare(pos_, 4u, "null") == 0) {
            pos_ += 4u;
            out->kind = JsonValue::Kind::kNull;
            return true;
        }
        return ParseNumber(out);
    }

    bool ParseString(std::string* out) {
        if (pos_ >= src_.size() || src_[pos_] != '"') return false;
        ++pos_;
        out->clear();
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20u) return false;
            if (c == '\\') {
                if (pos_ >= src_.size()) return false;
                const char esc = src_[pos_++];
                switch (esc) {
                case '"':
                    out->push_back('"');
                    break;
                case '\\':
                    out->push_back('\\');
                    break;
                case '/':
                    out->push_back('/');
                    break;
                case 'b':
                    out->push_back('\b');
                    break;
                case 'f':
                    out->push_back('\f');
                    break;
                case 'n':
                    out->push_back('\n');
                    break;
                case 'r':
                    out->push_back('\r');
                    break;
                case 't':
                    out->push_back('\t');
                    break;
                case 'u': {
                    if (pos_ + 4u > src_.size()) return false;
                    unsigned int code = 0u;
                    for (int k = 0; k < 4; ++k) {
                        const char h = src_[pos_++];
                        if (!std::isxdigit(static_cast<unsigned char>(h))) return false;
                        code <<= 4u;
                        if (h >= '0' && h <= '9')
                            code |= static_cast<unsigned int>(h - '0');
                        else if (h >= 'a' && h <= 'f')
                            code |= static_cast<unsigned int>(h - 'a' + 10);
                        else
                            code |= static_cast<unsigned int>(h - 'A' + 10);
                    }
                    if (code < 0x80u) out->push_back(static_cast<char>(code));
                    break;
                }
                default:
                    return false;
                }
            } else {
                out->push_back(c);
            }
        }
        return false;
    }

    bool ParseNumber(JsonValue* out) {
        const char* start = src_.c_str() + pos_;
        char* endPtr = nullptr;
        const double val = std::strtod(start, &endPtr);
        if (endPtr == start || !std::isfinite(val)) return false;
        pos_ = static_cast<size_t>(endPtr - src_.c_str());
        out->kind = JsonValue::Kind::kNumber;
        out->numVal = val;
        return true;
    }

    bool ParseArray(JsonValue* out) {
        ++pos_;
        out->kind = JsonValue::Kind::kArray;
        out->arrVal.clear();
        SkipWs();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (pos_ < src_.size()) {
            JsonValue elem;
            if (!ParseValue(&elem)) return false;
            out->arrVal.push_back(std::move(elem));
            SkipWs();
            if (pos_ >= src_.size()) return false;
            if (src_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (src_[pos_] != ',') return false;
            ++pos_;
        }
        return false;
    }

    bool ParseObject(JsonValue* out) {
        ++pos_;
        out->kind = JsonValue::Kind::kObject;
        out->objVal.clear();
        SkipWs();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (pos_ < src_.size()) {
            SkipWs();
            std::string key;
            if (!ParseString(&key)) return false;
            SkipWs();
            if (pos_ >= src_.size() || src_[pos_] != ':') return false;
            ++pos_;
            JsonValue val;
            if (!ParseValue(&val)) return false;
            out->objVal[key] = std::move(val);
            SkipWs();
            if (pos_ >= src_.size()) return false;
            if (src_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (src_[pos_] != ',') return false;
            ++pos_;
        }
        return false;
    }
};

bool RunIntrospectionCliAndJsonHostChecks() {
    using namespace pbrt;

    {
        PixelCoord coord{};
        std::string err;
        TEST_ASSERT(ParsePixelCoordArg("0,0", &coord, &err) && coord.x == 0u && coord.y == 0u,
                    "ParsePixelCoordArg failed on 0,0");
        TEST_ASSERT(ParsePixelCoordArg("64,128", &coord, &err) && coord.x == 64u && coord.y == 128u,
                    "ParsePixelCoordArg failed on 64,128");
        TEST_ASSERT(ParsePixelCoordArg("  4294967295,12  ", &coord, &err) &&
                        coord.x == 4294967295u && coord.y == 12u,
                    "ParsePixelCoordArg failed on uint32 max");

        const char* kBadCoords[] = {"",     "64",           "64,",           ",64", "-1,5",
                                    "5,-1", "1.5,2",        "1,2,3",         "a,b", "64, 64",
                                    "+1,2", "4294967296,0", "0,999999999999"};
        for (const char* bad : kBadCoords) {
            err.clear();
            TEST_ASSERT(!ParsePixelCoordArg(bad, &coord, &err) && !err.empty(),
                        "ParsePixelCoordArg must reject invalid coordinate syntax");
        }

        TEST_ASSERT(ValidatePixelCoordBounds(PixelCoord{0u, 0u}, 128u, 64u, &err) &&
                        ValidatePixelCoordBounds(PixelCoord{127u, 63u}, 128u, 64u, &err),
                    "ValidatePixelCoordBounds failed on valid bounds");
        TEST_ASSERT(!ValidatePixelCoordBounds(PixelCoord{128u, 0u}, 128u, 64u, &err) &&
                        !ValidatePixelCoordBounds(PixelCoord{0u, 64u}, 128u, 64u, &err) &&
                        !ValidatePixelCoordBounds(PixelCoord{0u, 0u}, 0u, 64u, &err) &&
                        !ValidatePixelCoordBounds(PixelCoord{0u, 0u}, 128u, 0u, &err),
                    "ValidatePixelCoordBounds must reject out-of-bounds pixels and zero dims");

        std::string resolved;
        bool consumed = false;
        TEST_ASSERT(ResolveDumpSceneSummaryArg(std::nullopt, &resolved, &consumed, &err) &&
                        resolved == "-" && !consumed,
                    "ResolveDumpSceneSummaryArg omitted end-of-argv must default to '-'");
        TEST_ASSERT(ResolveDumpSceneSummaryArg(std::string("-"), &resolved, &consumed, &err) &&
                        resolved == "-" && consumed,
                    "ResolveDumpSceneSummaryArg '-' must consume token");
        TEST_ASSERT(
            ResolveDumpSceneSummaryArg(std::string("--scene"), &resolved, &consumed, &err) &&
                resolved == "-" && !consumed,
            "ResolveDumpSceneSummaryArg before next flag must default to '-' without "
            "consuming");
        TEST_ASSERT(ResolveDumpSceneSummaryArg(std::string("out/summary.json"), &resolved,
                                               &consumed, &err) &&
                        resolved == "out/summary.json" && consumed,
                    "ResolveDumpSceneSummaryArg file path must be consumed");
        TEST_ASSERT(!ResolveDumpSceneSummaryArg(std::string(""), &resolved, &consumed, &err),
                    "ResolveDumpSceneSummaryArg must reject empty path");

        TEST_ASSERT(ValidateIntrospectionOutputPath("-", "--probe-out", &err) &&
                        ValidateIntrospectionOutputPath("probe.json", "--probe-out", &err) &&
                        !ValidateIntrospectionOutputPath("", "--probe-out", &err),
                    "ValidateIntrospectionOutputPath check failed");
    }

    {
        const SceneData cornell = CreateBuiltinScene(BuiltinSceneId::kCornell);
        SceneSummaryOptions opts;
        opts.sourceLabel = "builtin:cornell";
        opts.renderWidth = 256u;
        opts.renderHeight = 192u;
        const std::string jsonText = BuildSceneSummaryJson(cornell, opts);

        JsonValue root;
        StrictJsonParser parser(jsonText);
        TEST_ASSERT(parser.ParseRoot(&root) && root.kind == JsonValue::Kind::kObject,
                    "Cornell BuildSceneSummaryJson failed strict JSON parse");

        const auto& jScene = root.objVal.at("scene").objVal;
        TEST_ASSERT(
            jScene.at("name").strVal == "cornell" &&
                jScene.at("source").strVal == "builtin:cornell" &&
                static_cast<uint32_t>(jScene.at("resolution").objVal.at("width").numVal) == 256u &&
                static_cast<uint32_t>(jScene.at("resolution").objVal.at("height").numVal) == 192u,
            "Cornell scene summary metadata mismatch");

        const auto& jGeom = root.objVal.at("geometry").objVal;
        const uint64_t expectedTris = static_cast<uint64_t>(cornell.mesh.geom.size());
        TEST_ASSERT(
            static_cast<uint64_t>(jGeom.at("triangleCount").numVal) == expectedTris &&
                static_cast<uint64_t>(jGeom.at("vertexCount").numVal) == expectedTris * 3ull &&
                static_cast<uint64_t>(jGeom.at("meshCount").numVal) == 1ull &&
                static_cast<uint64_t>(jGeom.at("instanceCount").numVal) == 0ull &&
                static_cast<uint64_t>(jGeom.at("extraPrimitives").objVal.at("total").numVal) ==
                    0ull,
            "Cornell geometry summary counts mismatch");

        const auto& jMats = root.objVal.at("materials").objVal;
        const auto& jCat = jMats.at("byCategory").objVal;
        const auto& jTable = jMats.at("table").arrVal;
        TEST_ASSERT(static_cast<size_t>(jMats.at("count").numVal) == cornell.materials.size() &&
                        jTable.size() == cornell.materials.size() &&
                        static_cast<uint32_t>(jCat.at("matte").numVal) == 4u &&
                        static_cast<uint32_t>(jCat.at("glossy").numVal) == 1u &&
                        static_cast<uint32_t>(jCat.at("glass_mirror").numVal) == 2u &&
                        static_cast<uint32_t>(jCat.at("special").numVal) == 0u,
                    "Cornell material category counts mismatch");
        TEST_ASSERT(jTable[3].objVal.at("isEmissive").boolVal &&
                        jTable[3].objVal.at("emissive").arrVal[0].numVal > 10.0 &&
                        jTable[4].objVal.at("type").strVal == "glass" &&
                        fabs(jTable[4].objVal.at("ior").numVal - 1.5) < 1e-4,
                    "Cornell material table emissive/glass entry mismatch");

        const auto& jLights = root.objVal.at("lights").objVal;
        TEST_ASSERT(static_cast<uint32_t>(jLights.at("areaLightCount").numVal) == 2u &&
                        static_cast<uint32_t>(jLights.at("punctualLightCount").numVal) == 0u &&
                        !jLights.at("hasEnvMap").boolVal && !jLights.at("enableSky").boolVal,
                    "Cornell light summary mismatch");

        const auto& jBounds = root.objVal.at("worldBounds").objVal;
        TEST_ASSERT(jBounds.at("valid").boolVal && jBounds.at("diagonalLength").numVal > 3.0 &&
                        fabs(jBounds.at("min").arrVal[0].numVal - (-1.0)) < 1e-4 &&
                        fabs(jBounds.at("max").arrVal[1].numVal - 2.0) < 1e-4,
                    "Cornell worldBounds summary mismatch");

        const auto& jCam = root.objVal.at("camera").objVal;
        TEST_ASSERT(jCam.at("type").strVal == "perspective" &&
                        fabs(jCam.at("fov").numVal - 40.0) < 1e-4 &&
                        fabs(jCam.at("position").arrVal[2].numVal - 3.45) < 1e-4 &&
                        jCam.at("lens").kind == JsonValue::Kind::kObject,
                    "Cornell camera summary mismatch");

        const auto& jTex = root.objVal.at("textures").objVal;
        TEST_ASSERT(static_cast<uint32_t>(jTex.at("count").numVal) == 0u &&
                        static_cast<uint32_t>(jTex.at("warningCount").numVal) == 0u &&
                        jTex.at("warnings").arrVal.empty(),
                    "Cornell texture summary mismatch");
    }

    {
        SceneData rich;
        rich.name = "synthetic_introspection";
        GpuMaterial mMatte = MakeMatteMaterial(Vec3f(0.4f, 0.5f, 0.6f));
        mMatte.albedoTexId = 99;
        mMatte.flags |= kMatFlagDoubleSided;
        const uint32_t idMatte = rich.AddMaterial(mMatte);
        rich.SetMaterialName(idMatte, "wall_matte");

        GpuMaterial mGloss = MakePlasticMaterial(Vec3f(0.2f, 0.3f, 0.8f), Vec3f(0.5f), 0.25f, 1.5f);
        const uint32_t idGloss = rich.AddMaterial(mGloss);
        rich.SetMaterialName(idGloss, "blue_plastic");

        GpuMaterial mGlass = MakeGlassMaterial(Vec3f(0.95f), 1.52f, 0.05f);
        rich.AddMaterial(mGlass);

        GpuMaterial mSpec = MakeBaseMaterial(MaterialType::kSubsurface);
        GpuMaterialExt ext{};
        InitDefaultMaterialExt(&ext);
        ext.emissionColor = Vec3f(0.2f, 0.3f, 0.4f);
        ext.emissionScale = 2.0f;
        mSpec.flags |= kMatFlagHasExt;
        rich.AddMaterial(mSpec, &ext);

        AddQuad(rich, {-1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 1.0f},
                {-1.0f, 0.0f, 1.0f}, idMatte);

        HostTriangleMesh blas;
        TriGeom tg{};
        tg.v0 = Point3f(0.0f, 0.0f, 0.0f);
        tg.v1 = Point3f(1.0f, 0.0f, 0.0f);
        tg.v2 = Point3f(0.0f, 1.0f, 0.0f);
        TriShading ts{};
        ts.matId = idGloss;
        ts.geomNormal = Normal3f(0.0f, 0.0f, 1.0f);
        ts.n0 = ts.n1 = ts.n2 = ts.geomNormal;
        blas.geom.push_back(tg);
        blas.shading.push_back(ts);
        rich.blasMeshes.push_back(blas);

        HostInstanceDesc i0{};
        i0.blasIdx = 0u;
        i0.objToWorld = Mat4f::Translate(Vec3f(2.0f, 0.0f, 0.0f));
        HostInstanceDesc i1{};
        i1.blasIdx = 0u;
        i1.objToWorld = Mat4f::Translate(Vec3f(-2.0f, 0.0f, 0.0f));
        rich.instances.push_back(i0);
        rich.instances.push_back(i1);

        GpuSpherePrim sp{};
        sp.center = Point3f(0.0f, 1.0f, 0.0f);
        sp.radius = 0.5f;
        sp.matId = idGloss;
        rich.spherePrims.push_back(sp);

        GpuCurve cv{};
        cv.p0 = Point3f(0.0f, 0.0f, 0.0f);
        cv.p1 = Point3f(0.0f, 0.3f, 0.0f);
        cv.p2 = Point3f(0.0f, 0.6f, 0.0f);
        cv.p3 = Point3f(0.0f, 1.0f, 0.0f);
        cv.w0 = 0.02f;
        cv.w1 = 0.01f;
        cv.matId = idGloss;
        rich.AddCurve(cv);

        GpuAnalyticPrim ap{};
        ap.type = static_cast<uint32_t>(AnalyticPrimType::kDisk);
        ap.matId = idMatte;
        ap.p0 = 0.0f;
        ap.p1 = 0.5f;
        ap.p2 = 0.0f;
        ap.p3 = 2.0f * kPi;
        rich.analyticPrims.push_back(ap);

        rich.media.push_back(MakeHomogeneousMedium(Vec3f(0.1f), Vec3f(0.2f), 0.0f, 10.0f));
        rich.textures.push_back(MakeCheckerTexture(4u, 4u, Vec3f(1.0f), Vec3f(0.0f), 1.0f, 1.0f));
        rich.textures.push_back(HostTexture{}); // invalid fallback texture
        HostTexture udimCtrl{};
        udimCtrl.udim.uMin = 0;
        udimCtrl.udim.vMin = 0;
        udimCtrl.udim.uCount = 2u;
        udimCtrl.udim.vCount = 1u;
        udimCtrl.udim.tileTexIds = {0, -1};
        rich.textures.push_back(udimCtrl);

        std::vector<std::string> capturedWarnings;
        {
            ScopedTextureWarningCollector collector(&capturedWarnings);
            HostTexture missingTex;
            TEST_ASSERT(!LoadTextureFromFile("nonexistent_momonga_probe_texture_404.png", true,
                                             &missingTex),
                        "Missing texture file load must return false");
        }
        TEST_ASSERT(!capturedWarnings.empty(),
                    "ScopedTextureWarningCollector must capture failed texture file load");

        SceneSummaryOptions sumOpts;
        sumOpts.sourceLabel = "test:synthetic";
        sumOpts.renderWidth = 64u;
        sumOpts.renderHeight = 64u;
        sumOpts.loadWarnings = capturedWarnings;
        const std::string richJson = BuildSceneSummaryJson(rich, sumOpts);

        JsonValue root;
        StrictJsonParser parser(richJson);
        TEST_ASSERT(parser.ParseRoot(&root) && root.kind == JsonValue::Kind::kObject,
                    "Synthetic BuildSceneSummaryJson failed strict JSON parse");

        const auto& jGeom = root.objVal.at("geometry").objVal;
        const auto& jExtra = jGeom.at("extraPrimitives").objVal;
        TEST_ASSERT(static_cast<uint64_t>(jGeom.at("triangleCount").numVal) == 4ull &&
                        static_cast<uint64_t>(jGeom.at("flatTriangleCount").numVal) == 2ull &&
                        static_cast<uint64_t>(jGeom.at("uniqueBlasTriangleCount").numVal) == 1ull &&
                        static_cast<uint64_t>(jGeom.at("meshCount").numVal) == 2ull &&
                        static_cast<uint64_t>(jGeom.at("instanceCount").numVal) == 2ull &&
                        static_cast<uint64_t>(jExtra.at("spheres").numVal) == 1ull &&
                        static_cast<uint64_t>(jExtra.at("curves").numVal) == 1ull &&
                        static_cast<uint64_t>(jExtra.at("analyticShapes").numVal) == 1ull &&
                        static_cast<uint64_t>(jExtra.at("total").numVal) == 3ull,
                    "Synthetic geometry/instancing/extraPrimitives summary mismatch");

        const auto& jMats = root.objVal.at("materials").objVal;
        const auto& jCat = jMats.at("byCategory").objVal;
        const auto& jTable = jMats.at("table").arrVal;
        TEST_ASSERT(static_cast<uint32_t>(jCat.at("matte").numVal) == 1u &&
                        static_cast<uint32_t>(jCat.at("glossy").numVal) == 1u &&
                        static_cast<uint32_t>(jCat.at("glass_mirror").numVal) == 1u &&
                        static_cast<uint32_t>(jCat.at("special").numVal) == 1u &&
                        jTable[0].objVal.at("name").strVal == "wall_matte" &&
                        static_cast<int32_t>(
                            jTable[0].objVal.at("textureIds").objVal.at("albedo").numVal) == 99 &&
                        jTable[3].objVal.at("isEmissive").boolVal,
                    "Synthetic material summary/flags/textureIds mismatch");

        const auto& jVols = root.objVal.at("volumes").objVal;
        const auto& jTex = root.objVal.at("textures").objVal;
        TEST_ASSERT(static_cast<uint32_t>(jVols.at("mediaCount").numVal) == 1u &&
                        static_cast<uint32_t>(jTex.at("count").numVal) == 3u &&
                        static_cast<uint32_t>(jTex.at("validCount").numVal) == 2u &&
                        static_cast<uint32_t>(jTex.at("invalidCount").numVal) == 1u &&
                        static_cast<uint32_t>(jTex.at("udimCount").numVal) == 1u &&
                        static_cast<uint32_t>(jTex.at("warningCount").numVal) >= 4u,
                    "Synthetic volumes/textures/warnings summary mismatch");
    }

    {
        PixelProbeResult film{};
        film.valid = true;
        film.hasHit = true;
        film.x = 32u;
        film.y = 16u;
        film.linearRgb = Vec3f(0.4f, 0.5f, 0.6f);
        film.luminance = Luminance(film.linearRgb);
        film.albedo = Vec3f(0.73f, 0.73f, 0.73f);
        film.normal = Vec3f(0.0f, 0.0f, 1.0f);
        film.depth = 4.45f;
        film.worldPos = Point3f(0.0f, 1.0f, -1.0f);
        film.roughness = 0.2f;
        film.metallic = 0.0f;
        film.objectId = 2u;
        film.hitCount = 4u;
        film.sampleCount = 4u;
        film.hasNonFinite = false;

        PixelPathTraceResult trace{};
        trace.valid = true;
        trace.x = 32u;
        trace.y = 16u;
        trace.sampleIndex = 0u;
        trace.maxDepth = 4u;
        PixelBounceTrace b0{};
        b0.bounce = 0u;
        b0.rayOrigin = Point3f(0.0f, 1.0f, 3.45f);
        b0.rayDir = Vec3f(0.0f, 0.0f, -1.0f);
        b0.hit = true;
        b0.tHit = 4.45f;
        b0.primId = 5;
        b0.instanceId = -1;
        b0.materialId = 0;
        b0.materialCategory = ProbeMaterialCategory::kMatte;
        b0.shadingNormal = Vec3f(0.0f, 0.0f, 1.0f);
        b0.geoNormal = Vec3f(0.0f, 0.0f, 1.0f);
        b0.throughputRGB = Vec3f(1.0f, 1.0f, 1.0f);
        b0.emissionRGB = Vec3f(0.0f, 0.0f, 0.0f);
        b0.bsdfPdf = 0.25f;
        b0.nextDir = Vec3f(0.0f, 1.0f, 0.0f);
        b0.terminatedReason = ProbeTerminatedReason::kNone;
        trace.bounces.push_back(b0);

        PixelBounceTrace b1{};
        b1.bounce = 1u;
        b1.rayOrigin = Point3f(0.0f, 1.0f, -1.0f);
        b1.rayDir = Vec3f(0.0f, 1.0f, 0.0f);
        b1.hit = false;
        b1.terminatedReason = ProbeTerminatedReason::kMiss;
        trace.bounces.push_back(b1);

        PixelProbeJsonMetadata meta{"cornell", "CWBVH8", 128u, 128u, 4u};
        const std::string probeJson = BuildPixelProbeJson(film, trace, meta);

        const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
        TempFileGuard probeGuard((tmpDir / "momonga_p43_probe_test.json").string());
        std::string ioErr;
        TEST_ASSERT(WriteJsonOutput(probeGuard.path, probeJson, &ioErr),
                    "WriteJsonOutput failed for pixel probe JSON");
        std::vector<uint8_t> rawBytes;
        TEST_ASSERT(ReadBinaryFile(probeGuard.path, &rawBytes) && rawBytes.size() >= 3u &&
                        !(rawBytes[0] == 0xEFu && rawBytes[1] == 0xBBu && rawBytes[2] == 0xBFu),
                    "Written pixel probe JSON must not have UTF-8 BOM");

        const std::string probeJsonRead(rawBytes.begin(), rawBytes.end());
        JsonValue root;
        StrictJsonParser parser(probeJsonRead);
        TEST_ASSERT(parser.ParseRoot(&root) && root.kind == JsonValue::Kind::kObject,
                    "BuildPixelProbeJson failed strict JSON parse");
        TEST_ASSERT(!root.objVal.at("hasNonFinite").boolVal &&
                        root.objVal.at("scene").strVal == "cornell" &&
                        root.objVal.at("backend").strVal == "CWBVH8",
                    "Pixel probe JSON top-level metadata mismatch");
        const auto& jFilm = root.objVal.at("film").objVal;
        const auto& jTrace = root.objVal.at("pathTrace").objVal;
        const auto& jBounces = jTrace.at("bounces").arrVal;
        TEST_ASSERT(jFilm.at("hasHit").boolVal && fabs(jFilm.at("roughness").numVal - 0.2) < 1e-4 &&
                        static_cast<uint32_t>(jFilm.at("pixelSamples").numVal) == 4u &&
                        jFilm.at("denoisedRGB").kind == JsonValue::Kind::kNull,
                    "Pixel probe film AOV fields mismatch");
        TEST_ASSERT(jBounces.size() == 2u && jBounces[0].objVal.at("hit").boolVal &&
                        static_cast<int32_t>(jBounces[0].objVal.at("primId").numVal) == 5 &&
                        jBounces[0].objVal.at("materialCategory").strVal == "matte" &&
                        jBounces[0].objVal.at("terminatedReason").strVal == "none" &&
                        !jBounces[1].objVal.at("hit").boolVal &&
                        jBounces[1].objVal.at("terminatedReason").strVal == "miss",
                    "Pixel probe bounce fields mismatch");

        // Non-finite values must sanitize to JSON null and flag hasNonFinite=true
        film.depth = std::numeric_limits<float>::quiet_NaN();
        trace.bounces[0].bsdfPdf = std::numeric_limits<float>::infinity();
        const std::string nonFiniteJson = BuildPixelProbeJson(film, trace, meta);
        JsonValue nfRoot;
        StrictJsonParser nfParser(nonFiniteJson);
        TEST_ASSERT(nfParser.ParseRoot(&nfRoot) && nfRoot.objVal.at("hasNonFinite").boolVal &&
                        nfRoot.objVal.at("film").objVal.at("hasNonFinite").boolVal &&
                        nfRoot.objVal.at("film").objVal.at("depth").kind ==
                            JsonValue::Kind::kNull &&
                        nfRoot.objVal.at("pathTrace").objVal.at("hasNonFinite").boolVal &&
                        nfRoot.objVal.at("pathTrace")
                                .objVal.at("bounces")
                                .arrVal[0]
                                .objVal.at("bsdfPdf")
                                .kind == JsonValue::Kind::kNull,
                    "BuildPixelProbeJson must sanitize non-finite floats to null and flag "
                    "hasNonFinite");
    }

    return true;
}

} // namespace

bool TestP43BenchmarkAndCliOverridesHost() {
    using namespace pbrt;

    {
        const BenchmarkSummary emptySum = ComputeBenchmarkSummary({}, 2u);
        TEST_ASSERT(emptySum.warmupTrials == 2u && emptySum.measureTrials == 0u &&
                        emptySum.meanMs == 0.0 && emptySum.medianMs == 0.0 &&
                        emptySum.p95Ms == 0.0 && emptySum.stddevMs == 0.0 &&
                        emptySum.medianTrialRays == 0ull && emptySum.medianTrialMs == 0.0,
                    "Empty ComputeBenchmarkSummary mismatch");

        const std::vector<BenchmarkTrial> oneTrial = {
            {0u, 25.0, 5000000ull, 200.0, 16u},
        };
        const BenchmarkSummary oneSum = ComputeBenchmarkSummary(oneTrial, 1u);
        TEST_ASSERT(
            oneSum.measureTrials == 1u && fabs(oneSum.minMs - 25.0) < 1e-9 &&
                fabs(oneSum.maxMs - 25.0) < 1e-9 && fabs(oneSum.meanMs - 25.0) < 1e-9 &&
                fabs(oneSum.medianMs - 25.0) < 1e-9 && fabs(oneSum.p95Ms - 25.0) < 1e-9 &&
                fabs(oneSum.stddevMs) < 1e-9 && fabs(oneSum.medianMraysPerSec - 200.0) < 1e-9 &&
                oneSum.medianTrialRays == 5000000ull && fabs(oneSum.medianTrialMs - 25.0) < 1e-9,
            "Single-trial ComputeBenchmarkSummary mismatch");

        const std::vector<BenchmarkTrial> oddTrials = {
            {0u, 40.0, 4000000ull, 100.0, 8u}, {1u, 10.0, 1000000ull, 100.0, 8u},
            {2u, 30.0, 3333000ull, 111.1, 8u}, {3u, 50.0, 4500000ull, 90.0, 8u},
            {4u, 20.0, 2200000ull, 110.0, 8u},
        };
        const BenchmarkSummary oddSum = ComputeBenchmarkSummary(oddTrials, 1u);
        const double expectedOddStddev = std::sqrt(1000.0 / 4.0);
        const double expectedOddMeanMrays = (100.0 + 100.0 + 111.1 + 90.0 + 110.0) / 5.0;
        TEST_ASSERT(oddSum.warmupTrials == 1u && oddSum.measureTrials == 5u &&
                        fabs(oddSum.minMs - 10.0) < 1e-9 && fabs(oddSum.maxMs - 50.0) < 1e-9 &&
                        fabs(oddSum.meanMs - 30.0) < 1e-9 && fabs(oddSum.medianMs - 30.0) < 1e-9 &&
                        fabs(oddSum.p95Ms - 48.0) < 1e-9 &&
                        fabs(oddSum.stddevMs - expectedOddStddev) < 1e-9 &&
                        fabs(oddSum.meanMraysPerSec - expectedOddMeanMrays) < 1e-9 &&
                        fabs(oddSum.medianMraysPerSec - 100.0) < 1e-9 &&
                        fabs(oddSum.minMraysPerSec - 90.0) < 1e-9 &&
                        fabs(oddSum.maxMraysPerSec - 111.1) < 1e-9 &&
                        oddSum.medianTrialRays == 3333000ull &&
                        fabs(oddSum.medianTrialMs - 30.0) < 1e-9,
                    "5-trial odd ComputeBenchmarkSummary mismatch");

        const std::vector<BenchmarkTrial> evenTrials = {
            {0u, 40.0, 4000000ull, 100.0, 4u},
            {1u, 10.0, 2000000ull, 200.0, 4u},
            {2u, 20.0, 3000000ull, 150.0, 4u},
            {3u, 30.0, 3600000ull, 120.0, 4u},
        };
        const BenchmarkSummary evenSum = ComputeBenchmarkSummary(evenTrials, 2u);
        const double expectedEvenStddev = std::sqrt(500.0 / 3.0);
        TEST_ASSERT(evenSum.measureTrials == 4u && fabs(evenSum.medianMs - 25.0) < 1e-9 &&
                        fabs(evenSum.p95Ms - 38.5) < 1e-9 && fabs(evenSum.meanMs - 25.0) < 1e-9 &&
                        fabs(evenSum.stddevMs - expectedEvenStddev) < 1e-9 &&
                        fabs(evenSum.medianMraysPerSec - 135.0) < 1e-9 &&
                        evenSum.medianTrialRays == 3600000ull &&
                        fabs(evenSum.medianTrialMs - 30.0) < 1e-9,
                    "4-trial even ComputeBenchmarkSummary mismatch");
    }

    {
        const std::filesystem::path tmpDir = std::filesystem::temp_directory_path();
        TempFileGuard csvGuard((tmpDir / "momonga_p43_bench_test.csv").string());
        TempFileGuard jsonGuard((tmpDir / "momonga_p43_bench_test.json").string());

        BenchmarkMetadata meta;
        meta.sceneName = "cornell, \"box\"\\test\nline";
        meta.gpuName = "RTX 3080 \"Ampere\"";
        meta.backendName = "OptiX";
        meta.integratorName = "path";
        meta.width = 256u;
        meta.height = 192u;
        meta.spp = 16u;
        meta.maxDepth = 8;
        meta.bvhNodes = 123u;
        meta.bvhTris = 456u;
        meta.bvhBuildMs = 2.5;

        const std::vector<BenchmarkTrial> trials = {
            {0u, 12.5, 2500000ull, 200.0, 16u},
            {1u, 15.0, 2700000ull, 180.0, 16u},
            {2u, 20.0, 3200000ull, 160.0, 16u},
        };
        const BenchmarkSummary summary = ComputeBenchmarkSummary(trials, 1u);

        TEST_ASSERT(WriteBenchmarkCsv(csvGuard.path, meta, trials, summary),
                    "WriteBenchmarkCsv failed");
        TEST_ASSERT(WriteBenchmarkJson(jsonGuard.path, meta, trials, summary),
                    "WriteBenchmarkJson failed");

        std::string csvText;
        TEST_ASSERT(ReadTextFile(csvGuard.path, &csvText), "Failed to read written benchmark CSV");
        std::vector<std::vector<std::string>> csvRows;
        TEST_ASSERT(ParseCsvLines(csvText, &csvRows) && csvRows.size() == 4u,
                    "Benchmark CSV must parse into 1 header + 3 trial rows");
        TEST_ASSERT(csvRows[0].size() == 26u && csvRows[0][0] == "trial_index" &&
                        csvRows[0][3] == "scene" && csvRows[0][14] == "gpu_time_ms" &&
                        csvRows[0][19] == "summary_median_ms" && csvRows[0][20] == "summary_p95_ms",
                    "Benchmark CSV header columns mismatch");
        for (size_t r = 1u; r < csvRows.size(); ++r) {
            TEST_ASSERT(csvRows[r].size() == 26u, "Benchmark CSV row column count mismatch");
            TEST_ASSERT(csvRows[r][3] == meta.sceneName && csvRows[r][4] == meta.gpuName &&
                            csvRows[r][5] == "OptiX" && csvRows[r][6] == "path",
                        "Benchmark CSV escaped string round-trip mismatch");
            TEST_ASSERT(std::stod(csvRows[r][14]) > 10.0 &&
                            fabs(std::stod(csvRows[r][19]) - summary.medianMs) < 1e-3 &&
                            fabs(std::stod(csvRows[r][20]) - summary.p95Ms) < 1e-3,
                        "Benchmark CSV numeric trial/summary mismatch");
        }

        std::vector<uint8_t> jsonBytes;
        TEST_ASSERT(ReadBinaryFile(jsonGuard.path, &jsonBytes) && jsonBytes.size() >= 3u,
                    "Failed to read written benchmark JSON");
        TEST_ASSERT(!(jsonBytes[0] == 0xEFu && jsonBytes[1] == 0xBBu && jsonBytes[2] == 0xBFu),
                    "Benchmark JSON must not contain a UTF-8 BOM");
        const std::string jsonText(jsonBytes.begin(), jsonBytes.end());
        JsonValue root;
        StrictJsonParser parser(jsonText);
        TEST_ASSERT(parser.ParseRoot(&root) && root.kind == JsonValue::Kind::kObject,
                    "Benchmark JSON failed strict JSON parse");
        TEST_ASSERT(root.objVal.count("metadata") == 1u && root.objVal.count("summary") == 1u &&
                        root.objVal.count("trials") == 1u,
                    "Benchmark JSON missing top-level metadata/summary/trials keys");
        const auto& jMeta = root.objVal.at("metadata").objVal;
        const auto& jSum = root.objVal.at("summary").objVal;
        const auto& jTrials = root.objVal.at("trials").arrVal;
        TEST_ASSERT(jMeta.at("scene").strVal == meta.sceneName &&
                        jMeta.at("gpu").strVal == meta.gpuName &&
                        static_cast<uint32_t>(jMeta.at("width").numVal) == 256u &&
                        static_cast<uint32_t>(jMeta.at("spp").numVal) == 16u,
                    "Benchmark JSON metadata mismatch");
        TEST_ASSERT(static_cast<uint32_t>(jSum.at("warmup_trials").numVal) == 1u &&
                        static_cast<uint32_t>(jSum.at("measure_trials").numVal) == 3u &&
                        fabs(jSum.at("median_ms").numVal - summary.medianMs) < 1e-3 &&
                        fabs(jSum.at("p95_ms").numVal - summary.p95Ms) < 1e-3 &&
                        static_cast<uint64_t>(jSum.at("median_trial_rays").numVal) ==
                            summary.medianTrialRays,
                    "Benchmark JSON summary mismatch");
        TEST_ASSERT(jTrials.size() == 3u &&
                        fabs(jTrials[1].objVal.at("gpu_time_ms").numVal - 15.0) < 1e-4 &&
                        static_cast<uint64_t>(jTrials[1].objVal.at("rays_traced").numVal) ==
                            2700000ull,
                    "Benchmark JSON trials mismatch");

        TEST_ASSERT(!WriteBenchmarkCsv("", meta, trials, summary) &&
                        !WriteBenchmarkJson("", meta, trials, summary) &&
                        !WriteBenchmarkCsv(tmpDir.string(), meta, trials, summary) &&
                        !WriteBenchmarkJson(tmpDir.string(), meta, trials, summary),
                    "WriteBenchmarkCsv/Json must return false on invalid paths");
    }

    {
        CameraCliOverrides ov169;
        ov169.focalLengthMm = 35.0f;
        ov169.sensorWidthMm = 36.0f;
        ov169.apertureRotationDeg = 36.0f;
        CameraParams cam169{};
        ApplyCameraCliOverrides(ov169, &cam169, 1920u, 1080u);
        const float aspect169 = 1920.0f / 1080.0f;
        const float sensorH169 = 36.0f / aspect169;
        const float expFov169 = 2.0f * std::atan((0.5f * sensorH169) / 35.0f) * (180.0f / kPi);
        TEST_ASSERT(fabsf(cam169.focalLengthMm - 35.0f) < 1e-5f &&
                        fabsf(cam169.vfovDeg - expFov169) < 1e-4f &&
                        fabsf(cam169.apertureRotation - Radians(36.0f)) < 1e-6f,
                    "ApplyCameraCliOverrides 16:9 focalLengthMm or apertureRotationDeg mismatch");

        CameraParams camSq{};
        ApplyCameraCliOverrides(ov169, &camSq, 512u, 512u);
        const float expFovSq = 2.0f * std::atan(18.0f / 35.0f) * (180.0f / kPi);
        TEST_ASSERT(fabsf(camSq.vfovDeg - expFovSq) < 1e-4f &&
                        camSq.vfovDeg > cam169.vfovDeg + 15.0f,
                    "ApplyCameraCliOverrides 1:1 focalLengthMm vfov mismatch");

        CameraCliOverrides ovExplicitFov = ov169;
        ovExplicitFov.camFov = 60.0f;
        CameraParams camExplicit{};
        ApplyCameraCliOverrides(ovExplicitFov, &camExplicit, 1920u, 1080u);
        TEST_ASSERT(fabsf(camExplicit.vfovDeg - 60.0f) < 1e-5f &&
                        fabsf(camExplicit.focalLengthMm - 35.0f) < 1e-5f,
                    "Explicit camFov must take precedence over focalLengthMm vfov calculation");
    }

    {
        static_assert(kAovViewModeDescriptors.size() == 18u,
                      "kAovViewModeDescriptors must cover all 18 AOVViewMode values");
        const char* kCanonicalNames[18] = {
            "beauty",    "denoised", "albedo",    "normal",         "depth",    "world-pos",
            "roughness", "metallic", "object-id", "direct",         "indirect", "motion",
            "samples",   "error",    "volume",    "volume-scatter", "alpha",    "shadow-catcher",
        };
        for (size_t i = 0u; i < 18u; ++i) {
            TEST_ASSERT(static_cast<size_t>(kAovViewModeDescriptors[i].value) == i,
                        "kAovViewModeDescriptors index order mismatch");
            const auto parsed = TryParseEnumDescriptor(kAovViewModeDescriptors, kCanonicalNames[i]);
            TEST_ASSERT(parsed.has_value() && static_cast<size_t>(*parsed) == i,
                        "Failed to parse canonical AOV descriptor name");
        }

        const auto labels = EnumUiLabels(kAovViewModeDescriptors);
        for (const char* lbl : labels) {
            TEST_ASSERT(lbl != nullptr && lbl[0] != '\0', "Empty AOV UI label");
        }

        TEST_ASSERT(
            TryParseEnumDescriptor(kAovViewModeDescriptors, "worldpos") == AOVViewMode::kWorldPos &&
                TryParseEnumDescriptor(kAovViewModeDescriptors, "pos") == AOVViewMode::kWorldPos &&
                TryParseEnumDescriptor(kAovViewModeDescriptors, "objectid") ==
                    AOVViewMode::kObjectId &&
                TryParseEnumDescriptor(kAovViewModeDescriptors, "motion-vec") ==
                    AOVViewMode::kMotionVec &&
                TryParseEnumDescriptor(kAovViewModeDescriptors, "sample-count") ==
                    AOVViewMode::kSampleCount &&
                TryParseEnumDescriptor(kAovViewModeDescriptors, "adaptive-error") ==
                    AOVViewMode::kAdaptiveError &&
                TryParseEnumDescriptor(kAovViewModeDescriptors, "volumescatter") ==
                    AOVViewMode::kVolumeScatter &&
                TryParseEnumDescriptor(kAovViewModeDescriptors, "shadowcatcher") ==
                    AOVViewMode::kShadowCatcher &&
                TryParseEnumDescriptor(kAovViewModeDescriptors, "NORMAL") == AOVViewMode::kNormal,
            "AOV alias or case-insensitive parse failed");

        TEST_ASSERT(!TryParseEnumDescriptor(kAovViewModeDescriptors, "").has_value() &&
                        !TryParseEnumDescriptor(kAovViewModeDescriptors, "bogus").has_value() &&
                        !TryParseEnumDescriptor(kAovViewModeDescriptors, "beauty2").has_value(),
                    "Invalid AOV strings must not parse");
    }

    {
        LaunchOptions highOpts;
        highOpts.initialScene = BuiltinSceneId::kMaterials;
        highOpts.sceneFiles = {"scene_a.pbrt"};
        highOpts.width = 640u;
        highOpts.height = 480u;
        highOpts.animTime = 1.25f;
        highOpts.bvhCachePath = "cache.bvh";
        highOpts.enableDenoise = true;
        highOpts.aovExplicit = false;
        highOpts.render.maxDepth = 128;
        highOpts.render.volumeMaxDepth = 99;
        highOpts.render.sssMaxSteps = 300;
        highOpts.render.integrator = IntegratorType::kSppm;
        highOpts.render.tonemap = TonemapMode::kAgX;
        highOpts.render.colorMgmt.outputColorSpace = ColorSpace::kACEScg;
        highOpts.render.bloomStrength = 0.25f;
        highOpts.render.bloomBakeExr = true;

        const SceneSessionLoadParams headlessParams = ToSceneSessionLoadParams(highOpts, false);
        const SceneSessionLoadParams interactiveParams = ToSceneSessionLoadParams(highOpts, true);
        TEST_ASSERT(headlessParams.builtinScene == BuiltinSceneId::kMaterials &&
                        headlessParams.sceneFiles.size() == 1u &&
                        headlessParams.sceneFiles[0] == "scene_a.pbrt" &&
                        headlessParams.width == 640u && headlessParams.height == 480u &&
                        fabsf(headlessParams.animTime - 1.25f) < 1e-6f &&
                        headlessParams.bvhCachePath == "cache.bvh" &&
                        !headlessParams.fallbackToBuiltinOnError &&
                        interactiveParams.fallbackToBuiltinOnError,
                    "ToSceneSessionLoadParams field mapping or fallback flag mismatch");

        const RenderSettings clampedHigh = ResolveInitialRenderSettings(highOpts);
        TEST_ASSERT(clampedHigh.maxDepth == 64 && clampedHigh.volumeMaxDepth == 64 &&
                        clampedHigh.sssMaxSteps == 300 &&
                        clampedHigh.aovMode == AOVViewMode::kDenoised,
                    "ResolveInitialRenderSettings must clamp upper maxDepth/volumeMaxDepth and "
                    "select denoised AOV");

        LaunchOptions lowOpts;
        lowOpts.enableDenoise = false;
        lowOpts.aovExplicit = false;
        lowOpts.render.aovMode = AOVViewMode::kDenoised;
        lowOpts.render.maxDepth = 0;
        lowOpts.render.volumeMaxDepth = -4;
        lowOpts.render.sssMaxSteps = -7;

        SceneRenderDirectives dir;
        dir.maxDepth = 200;
        const RenderSettings clampedFromDir = ResolveInitialRenderSettings(lowOpts, &dir);
        TEST_ASSERT(clampedFromDir.maxDepth == 64 && clampedFromDir.volumeMaxDepth == 0 &&
                        clampedFromDir.sssMaxSteps == 0 &&
                        clampedFromDir.aovMode == AOVViewMode::kBeauty,
                    "ResolveInitialRenderSettings must clamp directive maxDepth and lower bounds");

        lowOpts.directiveOverrides.maxDepth = true;
        lowOpts.aovExplicit = true;
        lowOpts.render.aovMode = AOVViewMode::kNormal;
        const RenderSettings clampedLow = ResolveInitialRenderSettings(lowOpts, &dir);
        TEST_ASSERT(clampedLow.maxDepth == 1 && clampedLow.volumeMaxDepth == 0 &&
                        clampedLow.sssMaxSteps == 0 && clampedLow.aovMode == AOVViewMode::kNormal,
                    "ResolveInitialRenderSettings must clamp lower maxDepth and honor explicit "
                    "AOV");

        CameraParams metaCam{};
        const ExrWriteOptions exrOpts =
            ResolveFilmExrOptions(highOpts.exrOptions, clampedHigh, true, true);
        const ExrMetadata meta =
            BuildFilmExrMetadata(metaCam, 640u, 480u, "unit_scene", "OptiX", "OIDN", clampedHigh,
                                 16u, 12.5f, exrOpts.bakeBloom);
        TEST_ASSERT(exrOpts.multilayer && exrOpts.bakeBloom && exrOpts.includeAlpha &&
                        exrOpts.colorSpace == ColorSpace::kACEScg && meta.integrator == "sppm" &&
                        meta.tonemap == "agx" && meta.colorSpace == "acescg" &&
                        meta.maxDepth == 64 && meta.spp == 16u && meta.bloomBaked,
                    "ResolveFilmExrOptions or BuildFilmExrMetadata mismatch");
    }

    TEST_ASSERT(RunIntrospectionCliAndJsonHostChecks(),
                "Headless introspection CLI and JSON host checks failed");

    std::printf("[PASS] TestP43BenchmarkAndCliOverridesHost\n");
    return true;
}

bool TestP43ViewportUxHost() {
    using namespace pbrt;

    {
        static_assert(kAspectLockModeDescriptors.size() == 6u,
                      "kAspectLockModeDescriptors must cover all 6 AspectLockMode values");
        const char* kNames[6] = {"free", "native", "16:9", "4:3", "1:1", "custom"};
        for (size_t i = 0u; i < 6u; ++i) {
            TEST_ASSERT(static_cast<size_t>(kAspectLockModeDescriptors[i].value) == i,
                        "kAspectLockModeDescriptors ordering mismatch");
            const auto parsed = TryParseEnumDescriptor(kAspectLockModeDescriptors, kNames[i]);
            TEST_ASSERT(parsed.has_value() && static_cast<size_t>(*parsed) == i,
                        "AspectLockMode descriptor parse failed");
        }
        const auto labels = EnumUiLabels(kAspectLockModeDescriptors);
        for (const char* lbl : labels) {
            TEST_ASSERT(lbl != nullptr && lbl[0] != '\0', "AspectLockMode UI label is empty");
        }

        const ViewportRect zeroWin = ComputeFittedViewportRect(0u, 720u, 1280u, 720u, true);
        TEST_ASSERT(zeroWin.x == 0 && zeroWin.y == 0 && zeroWin.w == 0 && zeroWin.h == 0,
                    "Zero window must produce empty ViewportRect");

        const ViewportRect freeRect = ComputeFittedViewportRect(1920u, 1080u, 512u, 512u, false);
        TEST_ASSERT(freeRect.x == 0 && freeRect.y == 0 && freeRect.w == 1920 && freeRect.h == 1080,
                    "Free aspect mode must fill full window");

        const ViewportRect exactRect = ComputeFittedViewportRect(1280u, 720u, 640u, 360u, true);
        TEST_ASSERT(exactRect.x == 0 && exactRect.y == 0 && exactRect.w == 1280 &&
                        exactRect.h == 720,
                    "Matching aspect must fill full window");

        const ViewportRect pillarRect = ComputeFittedViewportRect(1920u, 1080u, 512u, 512u, true);
        TEST_ASSERT(pillarRect.h == 1080 && pillarRect.w == 1080 && pillarRect.x == 420 &&
                        pillarRect.y == 0 &&
                        std::fabs(static_cast<double>(pillarRect.w) / pillarRect.h - 1.0) < 1e-6,
                    "Pillarboxed square film rect mismatch");

        const ViewportRect letterRect = ComputeFittedViewportRect(800u, 1000u, 1600u, 900u, true);
        const double letterAspect = static_cast<double>(letterRect.w) / letterRect.h;
        TEST_ASSERT(letterRect.w == 800 && letterRect.h == 450 && letterRect.x == 0 &&
                        letterRect.y == 275 && std::fabs(letterAspect - (16.0 / 9.0)) < 1e-3,
                    "Letterboxed 16:9 film rect mismatch");

        const ViewportRect extremeRect = ComputeFittedViewportRect(10000u, 10u, 1u, 1000u, true);
        TEST_ASSERT(extremeRect.w >= 1 && extremeRect.h >= 1,
                    "Extreme aspect must clamp viewport dimensions >= 1");
    }

    {
        const ViewportRect asymRect{100, 150, 800, 400};
        uint32_t px = 999u;
        uint32_t py = 999u;
        float nx = -1.0f;
        float ny = -1.0f;

        TEST_ASSERT(!WindowToFilmPixel(500.0f, 200.0f, 1200u, 1000u, asymRect, 400u, 200u, &px, &py,
                                       &nx, &ny) &&
                        !WindowToFilmPixel(500.0f, 900.0f, 1200u, 1000u, asymRect, 400u, 200u, &px,
                                           &py, &nx, &ny) &&
                        !WindowToFilmPixel(50.0f, 650.0f, 1200u, 1000u, asymRect, 400u, 200u, &px,
                                           &py, &nx, &ny) &&
                        !WindowToFilmPixel(950.0f, 650.0f, 1200u, 1000u, asymRect, 400u, 200u, &px,
                                           &py, &nx, &ny),
                    "WindowToFilmPixel must reject clicks in letterbox/pillarbox margins");

        TEST_ASSERT(WindowToFilmPixel(100.5f, 450.5f, 1200u, 1000u, asymRect, 400u, 200u, &px, &py,
                                      &nx, &ny) &&
                        px == 0u && py == 0u && fabsf(nx - 0.5f / 800.0f) < 1e-5f &&
                        fabsf(ny - 0.5f / 400.0f) < 1e-5f,
                    "Top-left fitted rect click mapping failed");

        TEST_ASSERT(WindowToFilmPixel(899.5f, 849.5f, 1200u, 1000u, asymRect, 400u, 200u, &px, &py,
                                      &nx, &ny) &&
                        px == 399u && py == 199u,
                    "Bottom-right fitted rect click mapping failed");

        TEST_ASSERT(WindowToFilmPixel(500.0f, 650.0f, 1200u, 1000u, asymRect, 400u, 200u, &px, &py,
                                      &nx, &ny) &&
                        px == 200u && py == 100u && fabsf(nx - 0.5f) < 1e-5f &&
                        fabsf(ny - 0.5f) < 1e-5f,
                    "Center fitted rect click mapping failed");

        const ViewportOverlayRect ov =
            FilmNormRectToWindowOverlay(0.25f, 0.75f, 0.125f, 0.875f, 1000u, asymRect);
        TEST_ASSERT(fabsf(ov.x0 - 300.0f) < 1e-4f && fabsf(ov.x1 - 700.0f) < 1e-4f &&
                        fabsf(ov.y0 - 500.0f) < 1e-4f && fabsf(ov.y1 - 800.0f) < 1e-4f,
                    "FilmNormRectToWindowOverlay coordinates mismatch");

        float rtNx0 = 0.0f;
        float rtNy0 = 0.0f;
        float rtNx1 = 0.0f;
        float rtNy1 = 0.0f;
        TEST_ASSERT(WindowToFilmPixel(ov.x0, ov.y0, 1200u, 1000u, asymRect, 400u, 200u, &px, &py,
                                      &rtNx0, &rtNy0) &&
                        WindowToFilmPixel(ov.x1 - 1e-3f, ov.y1 - 1e-3f, 1200u, 1000u, asymRect,
                                          400u, 200u, &px, &py, &rtNx1, &rtNy1) &&
                        fabsf(rtNx0 - 0.25f) < 1e-4f && fabsf(rtNy0 - 0.125f) < 1e-4f &&
                        fabsf(rtNx1 - 0.75f) < 1e-4f && fabsf(rtNy1 - 0.875f) < 1e-4f,
                    "FilmNormRectToWindowOverlay <-> WindowToFilmPixel round-trip mismatch");
    }

    {
        CropMarqueeState marquee;
        float x0 = 0.0f;
        float x1 = 0.0f;
        float y0 = 0.0f;
        float y1 = 0.0f;
        TEST_ASSERT(marquee.phase == CropMarqueePhase::kIdle &&
                        !marquee.NormalizedBounds(&x0, &x1, &y0, &y1) &&
                        !marquee.EndDrag().has_value(),
                    "Idle CropMarqueeState must reject NormalizedBounds and EndDrag");

        marquee.BeginDrag(0.2f, 0.3f);
        marquee.UpdateDrag(0.7f, 0.85f);
        TEST_ASSERT(marquee.phase == CropMarqueePhase::kDragging &&
                        marquee.NormalizedBounds(&x0, &x1, &y0, &y1) && fabsf(x0 - 0.2f) < 1e-6f &&
                        fabsf(x1 - 0.7f) < 1e-6f && fabsf(y0 - 0.3f) < 1e-6f &&
                        fabsf(y1 - 0.85f) < 1e-6f,
                    "Forward marquee drag NormalizedBounds mismatch");
        const std::optional<RenderCropWindow> cw1 = marquee.EndDrag(0.01f);
        TEST_ASSERT(cw1.has_value() && marquee.phase == CropMarqueePhase::kIdle &&
                        fabsf(cw1->xMin - 0.2f) < 1e-6f && fabsf(cw1->xMax - 0.7f) < 1e-6f &&
                        fabsf(cw1->yMin - 0.3f) < 1e-6f && fabsf(cw1->yMax - 0.85f) < 1e-6f,
                    "Forward marquee EndDrag mismatch");

        marquee.BeginDrag(1.25f, 0.9f);
        marquee.UpdateDrag(0.15f, -0.1f);
        const std::optional<RenderCropWindow> cw2 = marquee.EndDrag(0.01f);
        TEST_ASSERT(cw2.has_value() && fabsf(cw2->xMin - 0.15f) < 1e-6f &&
                        fabsf(cw2->xMax - 1.0f) < 1e-6f && fabsf(cw2->yMin - 0.0f) < 1e-6f &&
                        fabsf(cw2->yMax - 0.9f) < 1e-6f,
                    "Reversed clamped marquee EndDrag mismatch");

        marquee.BeginDrag(0.5f, 0.5f);
        marquee.UpdateDrag(0.504f, 0.505f);
        TEST_ASSERT(!marquee.EndDrag(0.01f).has_value() && marquee.phase == CropMarqueePhase::kIdle,
                    "Tiny marquee drag < minSpan must be rejected");

        marquee.BeginDrag(0.1f, 0.1f);
        marquee.UpdateDrag(0.8f, 0.8f);
        marquee.Cancel();
        TEST_ASSERT(marquee.phase == CropMarqueePhase::kIdle &&
                        !marquee.NormalizedBounds(&x0, &x1, &y0, &y1) &&
                        !marquee.EndDrag().has_value(),
                    "Cancelled marquee must reset to idle");
    }

    {
        AnimationPlaybackState anim;
        anim.speed = 1.5f;
        TEST_ASSERT(!anim.Advance(0.5f, 2.0f) && fabsf(anim.timeSec) < 1e-6f,
                    "Paused animation must not advance");

        anim.TogglePlay(2.0f);
        TEST_ASSERT(anim.playing && anim.Advance(0.5f, 2.0f) && fabsf(anim.timeSec - 0.75f) < 1e-5f,
                    "Playing animation speed scaling failed");

        TEST_ASSERT(anim.Advance(1.0f, 2.0f) && anim.playing && fabsf(anim.timeSec - 0.25f) < 1e-5f,
                    "Loop wraparound failed");

        anim.TogglePlay(2.0f);
        TEST_ASSERT(!anim.playing && !anim.Advance(0.5f, 2.0f) &&
                        fabsf(anim.timeSec - 0.25f) < 1e-5f,
                    "Pause must stop advancing and preserve timeSec");

        anim.loop = false;
        anim.TogglePlay(2.0f);
        TEST_ASSERT(anim.Advance(2.0f, 2.0f) && !anim.playing && fabsf(anim.timeSec - 2.0f) < 1e-5f,
                    "Non-loop animation must clamp to durationSec and stop");
        TEST_ASSERT(!anim.Advance(0.5f, 2.0f), "Stopped animation at end must not advance further");

        anim.TogglePlay(2.0f);
        TEST_ASSERT(anim.playing && fabsf(anim.timeSec) < 1e-6f,
                    "TogglePlay at end of non-looping clip must restart from 0");
    }

    {
        const std::vector<std::string> sceneExts = {
            "scene.pbrt", "C:\\work\\test.PBRT", "model.gltf", "model.GLB", "mesh.obj",  "scan.PLY",
            "stage.usd",  "stage.USDA",          "stage.usdc", "pkg.usdz",  "look.mtlx", "rig.FBX",
            "part.stl",
        };
        for (const std::string& p : sceneExts) {
            TEST_ASSERT(ClassifyDroppedFile(p) == DroppedFileKind::kScene,
                        "Scene extension classification failed");
        }
        TEST_ASSERT(ClassifyDroppedFile("sky.hdr") == DroppedFileKind::kEnvMap &&
                        ClassifyDroppedFile("ENV.EXR") == DroppedFileKind::kEnvMap,
                    "EnvMap extension classification failed");
        TEST_ASSERT(ClassifyDroppedFile("film.cube") == DroppedFileKind::kLutOrOcio &&
                        ClassifyDroppedFile("config.OCIO") == DroppedFileKind::kLutOrOcio,
                    "LUT/OCIO extension classification failed");
        TEST_ASSERT(ClassifyDroppedFile("dgauss.dat") == DroppedFileKind::kLensFile &&
                        ClassifyDroppedFile("lens.ZMX") == DroppedFileKind::kLensFile,
                    "Lens file extension classification failed");
        TEST_ASSERT(ClassifyDroppedFile("") == DroppedFileKind::kUnknown &&
                        ClassifyDroppedFile("README") == DroppedFileKind::kUnknown &&
                        ClassifyDroppedFile("dir.pbrt/noext") == DroppedFileKind::kUnknown &&
                        ClassifyDroppedFile("photo.png") == DroppedFileKind::kUnknown &&
                        ClassifyDroppedFile("notes.txt") == DroppedFileKind::kUnknown,
                    "Unknown file extension classification failed");
    }

    {
        const float vfovs[4] = {18.0f, 40.0f, 75.0f, 120.0f};
        const float sensors[2] = {36.0f, 24.0f};
        const float aspects[3] = {16.0f / 9.0f, 4.0f / 3.0f, 1.0f};
        for (float fov : vfovs) {
            for (float sw : sensors) {
                for (float asp : aspects) {
                    const float fl = ComputeFocalLengthMmFromFov(fov, sw, asp);
                    const float rtFov = ComputeFovDegFromFocalLengthMm(fl, sw, asp);
                    TEST_ASSERT(fl > 0.1f && fabsf(rtFov - fov) < 1e-4f,
                                "Focal length <-> vFOV round-trip error exceeded 1e-4 deg");
                }
            }
        }
        TEST_ASSERT(ComputeFovDegFromFocalLengthMm(85.0f, 36.0f, 1.5f) <
                        ComputeFovDegFromFocalLengthMm(24.0f, 36.0f, 1.5f),
                    "Longer focal length must yield narrower vFOV");
    }

    {
        CameraParams cam{};
        cam.position = Point3f(0.0f, 1.0f, 3.5f);
        cam.lookAt = Point3f(0.0f, 1.0f, 0.0f);
        cam.up = Vec3f(0.0f, 1.0f, 0.0f);

        PixelProbeResult invalidProbe{};
        TEST_ASSERT(!ComputeAutofocusDistance(invalidProbe, cam).has_value(),
                    "Invalid probe must not return autofocus distance");

        PixelProbeResult missProbe{};
        missProbe.valid = true;
        missProbe.hasHit = false;
        missProbe.depth = 5.0f;
        TEST_ASSERT(!ComputeAutofocusDistance(missProbe, cam).has_value(),
                    "Miss probe must not return autofocus distance");

        PixelProbeResult depthProbe{};
        depthProbe.valid = true;
        depthProbe.hasHit = true;
        depthProbe.depth = 4.25f;
        const std::optional<float> d1 = ComputeAutofocusDistance(depthProbe, cam);
        TEST_ASSERT(d1.has_value() && fabsf(*d1 - 4.25f) < 1e-5f,
                    "ComputeAutofocusDistance depth mismatch");

        PixelProbeResult posProbe{};
        posProbe.valid = true;
        posProbe.hasHit = true;
        posProbe.depth = 0.0f;
        posProbe.worldPos = Point3f(0.5f, 1.2f, 0.0f);
        const std::optional<float> d2 = ComputeAutofocusDistance(posProbe, cam);
        TEST_ASSERT(d2.has_value() && fabsf(*d2 - 3.5f) < 1e-5f,
                    "ComputeAutofocusDistance worldPos fallback mismatch");

        depthProbe.depth = 0.005f;
        const std::optional<float> dLow = ComputeAutofocusDistance(depthProbe, cam);
        depthProbe.depth = 5000.0f;
        const std::optional<float> dHigh = ComputeAutofocusDistance(depthProbe, cam);
        TEST_ASSERT(dLow.has_value() && fabsf(*dLow - 0.05f) < 1e-6f && dHigh.has_value() &&
                        fabsf(*dHigh - 1000.0f) < 1e-3f,
                    "ComputeAutofocusDistance clamping to [0.05, 1000] failed");
    }

    {
        ProgressiveRenderSession sess;
        sess.ConfigureFullResolution(640u, 480u);
        const auto t0 = ProgressiveRenderSession::Clock::now();
        sess.ResetPassTimer(t0, true);

        sess.completedSpp = 0u;
        TEST_ASSERT(!sess.HasReachedTargetSpp(0u), "targetSpp=0 must never stop at 0 spp");
        sess.completedSpp = 10000u;
        TEST_ASSERT(!sess.HasReachedTargetSpp(0u), "targetSpp=0 must never stop at high spp");

        sess.completedSpp = 15u;
        TEST_ASSERT(!sess.HasReachedTargetSpp(16u), "Must not stop before targetSpp");
        sess.completedSpp = 16u;
        TEST_ASSERT(sess.HasReachedTargetSpp(16u), "Must stop at exact targetSpp boundary");
        sess.completedSpp = 20u;
        TEST_ASSERT(sess.HasReachedTargetSpp(16u), "Must stop above targetSpp");

        const auto tFuture = t0 + std::chrono::seconds(100);
        TEST_ASSERT(
            !sess.HasReachedTimeLimit(0.0f, tFuture) && !sess.HasReachedTimeLimit(-2.0f, tFuture) &&
                !sess.HasReachedTimeLimit(std::numeric_limits<float>::infinity(), tFuture) &&
                !sess.HasReachedTimeLimit(std::numeric_limits<float>::quiet_NaN(), tFuture),
            "Non-positive or non-finite maxRenderTimeSec must never stop");

        const auto tBefore = t0 + std::chrono::milliseconds(2499);
        const auto tExact = t0 + std::chrono::milliseconds(2500);
        const auto tAfter = t0 + std::chrono::milliseconds(3000);
        TEST_ASSERT(fabsf(sess.ElapsedPassSec(tExact) - 2.5f) < 1e-5f,
                    "ElapsedPassSec exact boundary mismatch");
        TEST_ASSERT(!sess.HasReachedTimeLimit(2.5f, tBefore),
                    "Must not stop before maxRenderTimeSec");
        TEST_ASSERT(sess.HasReachedTimeLimit(2.5f, tExact),
                    "Must stop at exact maxRenderTimeSec boundary");
        TEST_ASSERT(sess.HasReachedTimeLimit(2.5f, tAfter), "Must stop past maxRenderTimeSec");

        sess.ResetPassTimer(t0, true);
        const auto tPause = t0 + std::chrono::milliseconds(1500);
        sess.PausePassTimer(tPause);
        sess.PausePassTimer(t0 + std::chrono::milliseconds(5000));
        const auto tWhilePaused = t0 + std::chrono::seconds(20);
        TEST_ASSERT(fabsf(sess.ElapsedPassSec(tWhilePaused) - 1.5f) < 1e-5f &&
                        !sess.HasReachedTimeLimit(2.5f, tWhilePaused),
                    "Paused duration must be excluded from ElapsedPassSec and HasReachedTimeLimit");
        sess.ResumePassTimer(tWhilePaused);
        sess.ResumePassTimer(tWhilePaused + std::chrono::milliseconds(500));
        TEST_ASSERT(
            fabsf(sess.ElapsedPassSec(tWhilePaused + std::chrono::milliseconds(999)) - 2.499f) <
                    1e-5f &&
                !sess.HasReachedTimeLimit(2.5f, tWhilePaused + std::chrono::milliseconds(999)),
            "Resumed active time before limit must not trigger HasReachedTimeLimit");
        TEST_ASSERT(
            fabsf(sess.ElapsedPassSec(tWhilePaused + std::chrono::milliseconds(1000)) - 2.5f) <
                    1e-5f &&
                sess.HasReachedTimeLimit(2.5f, tWhilePaused + std::chrono::milliseconds(1000)),
            "Resumed active time at limit must trigger HasReachedTimeLimit");

        sess.ResetPassTimer(t0 - std::chrono::seconds(60), true);
        TEST_ASSERT(sess.HasReachedTimeLimit(10.0f, ProgressiveRenderSession::Clock::now()),
                    "Stale pass timer should trigger time limit before reset");
        sess.BeginFullResPass();
        TEST_ASSERT(!sess.HasReachedTimeLimit(10.0f, ProgressiveRenderSession::Clock::now()),
                    "BeginFullResPass must reset pass timer");
        sess.ResetPassTimer(t0 - std::chrono::seconds(60), true);
        sess.ResetForSceneChange(false);
        TEST_ASSERT(!sess.HasReachedTimeLimit(10.0f, ProgressiveRenderSession::Clock::now()),
                    "ResetForSceneChange must reset pass timer");
    }

    {
        std::deque<RenderCommand> q;
        PushCoalescedCommand(nullptr, RenderCommand{});

        RenderCommand anim1;
        anim1.type = RenderCommandType::kSetAnimTime;
        anim1.animTime = 0.5f;
        PushCoalescedCommand(&q, anim1);
        RenderCommand anim2;
        anim2.type = RenderCommandType::kSetAnimTime;
        anim2.animTime = 1.25f;
        PushCoalescedCommand(&q, anim2);
        TEST_ASSERT(q.size() == 1u && fabsf(q[0].animTime - 1.25f) < 1e-6f,
                    "kSetAnimTime must coalesce to latest time");

        RenderCommand sky1;
        sky1.type = RenderCommandType::kUpdatePhysicalSky;
        sky1.physicalSky.turbidity = 2.0f;
        PushCoalescedCommand(&q, sky1);
        RenderCommand sky2;
        sky2.type = RenderCommandType::kUpdatePhysicalSky;
        sky2.physicalSky.turbidity = 4.5f;
        PushCoalescedCommand(&q, sky2);
        TEST_ASSERT(q.size() == 2u && fabsf(q[1].physicalSky.turbidity - 4.5f) < 1e-6f,
                    "kUpdatePhysicalSky must coalesce");

        RenderCommand fog1;
        fog1.type = RenderCommandType::kUpdateFog;
        fog1.fogDensity = 0.2f;
        PushCoalescedCommand(&q, fog1);
        RenderCommand fog2;
        fog2.type = RenderCommandType::kUpdateFog;
        fog2.fogDensity = 0.8f;
        PushCoalescedCommand(&q, fog2);
        TEST_ASSERT(q.size() == 3u && fabsf(q[2].fogDensity - 0.8f) < 1e-6f,
                    "kUpdateFog must coalesce");

        RenderCommand mat0a;
        mat0a.type = RenderCommandType::kUpdateMaterial;
        mat0a.materialId = 0u;
        mat0a.materialEmissionChanged = true;
        mat0a.materialEdit.roughness = 0.1f;
        PushCoalescedCommand(&q, mat0a);

        RenderCommand mat1;
        mat1.type = RenderCommandType::kUpdateMaterial;
        mat1.materialId = 1u;
        mat1.materialEdit.roughness = 0.4f;
        PushCoalescedCommand(&q, mat1);

        RenderCommand mat0b;
        mat0b.type = RenderCommandType::kUpdateMaterial;
        mat0b.materialId = 0u;
        mat0b.materialEmissionChanged = false;
        mat0b.materialEdit.roughness = 0.7f;
        PushCoalescedCommand(&q, mat0b);
        TEST_ASSERT(
            q.size() == 5u && q[3].materialId == 0u &&
                fabsf(q[3].materialEdit.roughness - 0.7f) < 1e-6f && q[3].materialEmissionChanged &&
                q[4].materialId == 1u,
            "kUpdateMaterial must coalesce per materialId and preserve emission dirty flag");

        RenderCommand l0a;
        l0a.type = RenderCommandType::kUpdateLight;
        l0a.lightIndex = 0u;
        l0a.lightEdit.intensity = 2.0f;
        PushCoalescedCommand(&q, l0a);

        RenderCommand lAdd;
        lAdd.type = RenderCommandType::kUpdateLight;
        lAdd.addNewLight = true;
        lAdd.lightIndex = 1u;
        PushCoalescedCommand(&q, lAdd);

        RenderCommand l0b;
        l0b.type = RenderCommandType::kUpdateLight;
        l0b.lightIndex = 0u;
        l0b.lightEdit.intensity = 9.0f;
        PushCoalescedCommand(&q, l0b);
        TEST_ASSERT(q.size() == 7u && q[5].lightIndex == 0u &&
                        fabsf(q[5].lightEdit.intensity - 9.0f) < 1e-6f && q[6].addNewLight,
                    "kUpdateLight must coalesce per lightIndex without coalescing addNewLight");
    }

    {
        SceneData volSc = CreateBuiltinScene(BuiltinSceneId::kVolumes);
        TEST_ASSERT(volSc.media.size() == 3u && volSc.media[0].isBounded == 1u &&
                        !IsGlobalHomogeneousFogMedium(volSc.media[0]),
                    "kVolumes bounded homogeneous medium must not match global fog predicate");
        const Vec3f origSigmaS = volSc.media[0].sigmaS;

        ApplyGlobalFogEdit(&volSc, 0.0f, 0.3f, PhaseFunctionType::kHenyeyGreenstein);
        TEST_ASSERT(volSc.media.size() == 3u && volSc.media[0].isBounded == 1u &&
                        Length(volSc.media[0].sigmaS - origSigmaS) < 1e-6f,
                    "Disabling global fog must not delete kVolumes bounded homogeneous medium");

        ApplyGlobalFogEdit(&volSc, 0.4f, 0.25f, PhaseFunctionType::kHenyeyGreenstein);
        TEST_ASSERT(volSc.media.size() == 4u && volSc.media[0].isBounded == 1u &&
                        Length(volSc.media[0].sigmaS - origSigmaS) < 1e-6f &&
                        IsGlobalHomogeneousFogMedium(volSc.media[3]),
                    "Adding global fog must append unbounded fog and preserve bounded medium");

        ApplyGlobalFogEdit(&volSc, 0.0f, 0.25f, PhaseFunctionType::kHenyeyGreenstein);
        TEST_ASSERT(volSc.media.size() == 3u && volSc.media[0].isBounded == 1u &&
                        Length(volSc.media[0].sigmaS - origSigmaS) < 1e-6f,
                    "Clearing global fog must remove only unbounded fog");

        SceneData cornell = CreateBuiltinScene(BuiltinSceneId::kCornell);
        TEST_ASSERT(cornell.areaLights.size() == 2u, "Expected 2 ceiling quad area-light tris");
        ClearMaterialAreaLights(&cornell, 3u);
        RefreshSceneAreaLights(&cornell);
        TEST_ASSERT(cornell.areaLights.empty(),
                    "ClearMaterialAreaLights + RefreshSceneAreaLights must disable AddQuad light");
    }

    {
        PathConfig parsed;
        TEST_ASSERT(
            ParsePathConfigJson(
                R"({"assets_dir":"E:/MomongaData/scenes","cache_dir":"E:/MomongaData/cache","verify_dir":"E:/MomongaData/verify-runs","extra":123})",
                &parsed),
            "ParsePathConfigJson must parse valid flat JSON and ignore unknown keys");
        TEST_ASSERT(parsed.assetsDir == "E:/MomongaData/scenes" &&
                        parsed.cacheDir == "E:/MomongaData/cache" &&
                        parsed.verifyDir == "E:/MomongaData/verify-runs",
                    "ParsePathConfigJson must populate assetsDir, cacheDir, and verifyDir");

        PathConfig invalid;
        TEST_ASSERT(!ParsePathConfigJson("{not-json", &invalid),
                    "ParsePathConfigJson must reject malformed JSON");

        const std::filesystem::path tmpRoot =
            std::filesystem::temp_directory_path() / "momonga_path_config_test";
        std::error_code ec;
        std::filesystem::remove_all(tmpRoot, ec);
        std::filesystem::create_directories(tmpRoot / "assets" / "sub", ec);

        const std::filesystem::path userCfg = tmpRoot / "user_paths.json";
        const std::filesystem::path repoCfg = tmpRoot / "repo_paths.json";
        const std::filesystem::path cacheDir = tmpRoot / "cache_out";
        const std::filesystem::path sceneFile = tmpRoot / "assets" / "sub" / "demo.obj";

        TEST_ASSERT(
            WriteTextFile(
                userCfg.string(),
                R"({"assets_dir":"U:/scenes","cache_dir":"U:/cache","verify_dir":"U:/verify"})"),
            "Failed to write test user config");
        TEST_ASSERT(
            WriteTextFile(repoCfg.string(), R"({"assets_dir":"R:/scenes","cache_dir":"R:/cache"})"),
            "Failed to write test repo config");
        TEST_ASSERT(WriteTextFile(sceneFile.string(), "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"),
                    "Failed to write test scene file");

        PathConfigSources srcs;
        srcs.userConfigPath = userCfg.string();
        srcs.repoConfigPath = repoCfg.string();
        srcs.readEnvironment = false;

        const PathConfig merged = LoadPathConfig(PathConfig{"", "C:/cli_cache", ""}, srcs);
        TEST_ASSERT(merged.assetsDir == "R:/scenes" && merged.cacheDir == "C:/cli_cache" &&
                        merged.verifyDir == "U:/verify",
                    "LoadPathConfig must apply precedence cli > repo > user");

        TEST_ASSERT(ResolveAutoBvhCachePath("foo/bar.obj", "", false) == "foo/bar.obj.bvhcache",
                    "ResolveAutoBvhCachePath must keep legacy sibling path when cacheDir is empty");

        const std::string autoA = ResolveAutoBvhCachePath((tmpRoot / "a" / "scene.pbrt").string(),
                                                          cacheDir.string(), true);
        const std::string autoB = ResolveAutoBvhCachePath((tmpRoot / "b" / "scene.pbrt").string(),
                                                          cacheDir.string(), true);
        TEST_ASSERT(std::filesystem::is_directory(cacheDir, ec) && !ec,
                    "ResolveAutoBvhCachePath must create cacheDir when ensureDir is true");
        TEST_ASSERT(
            autoA != autoB && autoA.find("scene-") != std::string::npos &&
                autoA.ends_with(".bvhcache"),
            "ResolveAutoBvhCachePath must hash distinct scene paths to distinct cache files");

        const std::string resolvedRel =
            ResolveScenePath("sub/demo.obj", (tmpRoot / "assets").string());
        TEST_ASSERT(std::filesystem::equivalent(resolvedRel, sceneFile, ec) && !ec,
                    "ResolveScenePath must resolve relative scene path under assetsDir");
        TEST_ASSERT(ResolveScenePath(sceneFile.string(), "Z:/unused") == sceneFile.string(),
                    "ResolveScenePath must preserve existing direct scene paths");

        SceneSessionLoadParams loadParams;
        loadParams.sceneFiles = {"sub/demo.obj"};
        loadParams.bvhCachePath = "auto";
        loadParams.assetsDir = (tmpRoot / "assets").string();
        loadParams.cacheDir = cacheDir.string();
        PreparedSceneSession prepared;
        TEST_ASSERT(LoadAndPrepareScene(loadParams, &prepared),
                    "LoadAndPrepareScene must load relative scene from configured assetsDir");
        TEST_ASSERT(prepared.scene.mesh.geom.size() == 1u,
                    "LoadAndPrepareScene must load geometry from resolved assetsDir scene");
        const std::filesystem::path resolvedCacheParent =
            std::filesystem::path(prepared.resolvedBvhCachePath).parent_path();
        TEST_ASSERT(std::filesystem::equivalent(resolvedCacheParent, cacheDir, ec) && !ec &&
                        prepared.resolvedBvhCachePath.ends_with(".bvhcache"),
                    "LoadAndPrepareScene --bvh-cache auto must target configured cacheDir");

        std::filesystem::remove_all(tmpRoot, ec);
    }

    std::printf("[PASS] TestP43ViewportUxHost\n");
    return true;
}

} // namespace pbrt_tests
