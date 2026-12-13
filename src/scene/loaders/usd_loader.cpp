#include "scene/loaders/usd_loader.hpp"

#include "core/io_utils.hpp"
#include "core/transform.hpp"
#include "lights/env_map.hpp"
#include "media/medium.cuh"
#include "scene/loaders/loader_utils.hpp"
#include "scene/loaders/mtlx_loader.hpp"
#include "scene/scene_geometry.hpp"
#include "scene/scene_loader.hpp"
#include "scene/subdiv_displace.hpp"

#include <c/lightusd-core-c.h>
#include <eval/xform-eval.hh>
#include <layer/asset-anchor.hh>
#include <lightusd-next.hh>
#include <types/value-view.hh>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace pbrt {
namespace {

namespace lusd = lightusd::next;
namespace fs = std::filesystem;
using Hint = MtlxImageUsageHint;
using Ch = ProceduralChannel;
using Names = std::initializer_list<const char*>;

constexpr double kDefaultT = std::numeric_limits<double>::quiet_NaN();

std::string CleanSlash(std::string s) {
    std::replace(s.begin(), s.end(), '\\', '/');
    s = fs::path(s).lexically_normal().string();
    std::replace(s.begin(), s.end(), '\\', '/');
    while (s.size() >= 2u && s[0] == '.' && s[1] == '/')
        s.erase(0, 2);
    return s;
}

std::string ParentPrimPath(const std::string& p) {
    if (p.empty() || p == "/") return "";
    const size_t sl = p.find_last_of('/');
    return (sl == std::string::npos || sl == 0u) ? "/" : p.substr(0, sl);
}

std::string ResolvePrimPath(const std::string& ref, const std::string& owner) {
    if (ref.empty() || ref[0] == '/') return ref;
    std::string cur = owner;
    size_t pos = 0u;
    while (pos < ref.size()) {
        if (ref.compare(pos, 3u, "../") == 0) {
            cur = ParentPrimPath(cur);
            pos += 3u;
        } else if (ref.compare(pos, 2u, "./") == 0) {
            pos += 2u;
        } else {
            break;
        }
    }
    const std::string tail = ref.substr(pos);
    if (tail.empty()) return cur.empty() ? "/" : cur;
    return (cur.empty() || cur == "/") ? ("/" + tail) : (cur + "/" + tail);
}

template <typename Src, typename Dst>
bool CopyView(const lusd::Value& val,
              bool (*fn)(const lusd::Value&, lusd::ArrayScratch<Src>*, lusd::ArrayView<Src>*),
              std::vector<Dst>* out) {
    lusd::ArrayScratch<Src> sc;
    lusd::ArrayView<Src> vw;
    if (!fn(val, &sc, &vw)) return false;
    out->reserve(vw.size);
    for (Src v : vw)
        out->push_back(static_cast<Dst>(v));
    return true;
}

template <typename Dst, typename Src> bool PushScalar(const Src* p, std::vector<Dst>* out) {
    if (p == nullptr) return false;
    out->push_back(static_cast<Dst>(*p));
    return true;
}

bool ValueToFloats(const lusd::Value& val, std::vector<float>* out) {
    if (out == nullptr || val.is_empty()) return false;
    out->clear();
    if (val.is_array()) {
        if (CopyView<float, float>(val, &lusd::GetFloatArrayView, out) ||
            CopyView<double, float>(val, &lusd::GetDoubleArrayView, out)) {
            return true;
        }
        if (lu_value_array_component(static_cast<uint16_t>(val.type_id())) == LU_TYPE_HALF) {
            const lusd::Value mat = val.is_lazy() ? val.materialized_copy() : val;
            size_t nb = 0u;
            if (const uint8_t* b = mat.raw_bytes(&nb); b != nullptr && nb >= 2u) {
                const auto* h = reinterpret_cast<const uint16_t*>(b);
                out->reserve(nb / 2u);
                for (size_t i = 0u; i < nb / 2u; ++i)
                    out->push_back(lu_half_to_float(h[i]));
                return true;
            }
        }
        return CopyView<int32_t, float>(val, &lusd::GetIntArrayView, out);
    }
    const lusd::ValueView vw = val.view();
    float buf[4] = {0, 0, 0, 1};
    if (const int n = vw.to_float4(buf)   ? 4
                      : vw.to_float3(buf) ? 3
                      : vw.to_float2(buf) ? 2
                      : vw.to_float(buf)  ? 1
                                          : 0;
        n > 0) {
        out->assign(buf, buf + n);
        return true;
    }
    if (const double* m = vw.as_matrix4d()) {
        out->reserve(16u);
        for (int i = 0; i < 16; ++i)
            out->push_back(static_cast<float>(m[i]));
        return true;
    }
    if (const float* m = vw.as_matrix4f()) {
        out->assign(m, m + 16);
        return true;
    }
    return PushScalar(vw.as_int(), out) || PushScalar(vw.as_int64(), out) ||
           PushScalar(vw.as_uint(), out) || PushScalar(vw.as_uchar(), out) ||
           PushScalar(vw.as_bool(), out);
}

bool ValueToInts(const lusd::Value& val, std::vector<int32_t>* out) {
    if (out == nullptr || val.is_empty()) return false;
    out->clear();
    if (val.is_array()) {
        return CopyView<int32_t, int32_t>(val, &lusd::GetIntArrayView, out) ||
               CopyView<uint32_t, int32_t>(val, &lusd::GetUIntArrayView, out) ||
               CopyView<int64_t, int32_t>(val, &lusd::GetInt64ArrayView, out);
    }
    const lusd::ValueView vw = val.view();
    return PushScalar(vw.as_int(), out) || PushScalar(vw.as_int64(), out) ||
           PushScalar(vw.as_uint(), out);
}

bool ValueToString(const lusd::Value& val, std::string* out) {
    if (out == nullptr || val.is_empty()) return false;
    const lusd::ValueView vw = val.view();
    const lusd::StringView s =
        vw.as_asset_path() ? vw.as_asset_path() : (vw.as_token() ? vw.as_token() : vw.as_string());
    if (!s) return false;
    *out = std::string(s.data(), s.size());
    return true;
}

bool ValueToBool(const lusd::Value& val, bool* out) {
    if (out == nullptr || val.is_empty()) return false;
    const lusd::ValueView vw = val.view();
    if (const bool* b = vw.as_bool()) {
        *out = *b;
        return true;
    }
    auto set = [&](const auto* p) { return p != nullptr && (*out = (*p != 0), true); };
    if (set(vw.as_int()) || set(vw.as_int64()) || set(vw.as_uint())) return true;
    float f = 0.0f;
    return vw.to_float(&f) && (*out = (std::fabs(f) > 0.5f), true);
}

void UnpackVecAlpha(const std::vector<float>& f, Vec3f* v, float* a, int* comps = nullptr) {
    if (comps != nullptr) *comps = static_cast<int>(f.size());
    *v = f.size() == 1u ? Vec3f(f[0])
                        : (f.size() == 2u ? Vec3f(f[0], f[1], 0) : Vec3f(f[0], f[1], f[2]));
    if (a != nullptr) *a = f.size() == 1u ? f[0] : (f.size() >= 4u ? f[3] : 1.0f);
}

bool ReadPrimValue(const lusd::UsdPrim& prim, const std::string& prop, double time,
                   lusd::Value* outVal) {
    if (!prim.IsValid() || outVal == nullptr) return false;
    if (!std::isnan(time)) {
        if (lusd::Value iv = prim.GetInterpolatedValue(prop, time); !iv.is_empty()) {
            *outVal = std::move(iv);
            return true;
        }
        if (const lusd::Value* h = prim.GetValueAtTime(prop, time);
            h != nullptr && !h->is_empty()) {
            *outVal = *h;
            return true;
        }
    }
    const lusd::Value* d = prim.GetPropertyValue(prop);
    if (d == nullptr || d->is_empty()) return false;
    *outVal = *d;
    return true;
}

bool HasAttrName(const lusd::UsdPrim& prim, const std::string& prop) {
    if (!prim.IsValid()) return false;
    const lusd::PrimSpec* s = prim.GetPrimSpec();
    return (s != nullptr && s->property_value(prop) != nullptr) || prim.HasTimeSamples(prop);
}

bool ReadFloatArray(const lusd::UsdPrim& p, const std::string& n, std::vector<float>* o,
                    double t = kDefaultT) {
    lusd::Value v;
    return ReadPrimValue(p, n, t, &v) && ValueToFloats(v, o);
}

bool ReadIntArray(const lusd::UsdPrim& p, const std::string& n, std::vector<int32_t>* o,
                  double t = kDefaultT) {
    lusd::Value v;
    return ReadPrimValue(p, n, t, &v) && ValueToInts(v, o);
}

template <typename Fn> bool ReadFirst(const lusd::UsdPrim& p, Names names, double t, Fn&& fn) {
    for (const char* name : names) {
        if (lusd::Value v; ReadPrimValue(p, name, t, &v) && fn(v)) return true;
    }
    return false;
}

bool ReadAttr(const lusd::UsdPrim& p, Names names, float* out, double t = kDefaultT) {
    return ReadFirst(p, names, t, [&](const lusd::Value& v) {
        std::vector<float> f;
        return ValueToFloats(v, &f) && !f.empty() && (*out = f[0], true);
    });
}
bool ReadAttr(const lusd::UsdPrim& p, Names names, bool* out, double t = kDefaultT) {
    return ReadFirst(p, names, t, [&](const lusd::Value& v) { return ValueToBool(v, out); });
}
bool ReadAttr(const lusd::UsdPrim& p, Names names, std::string* out, double t = kDefaultT) {
    return ReadFirst(p, names, t, [&](const lusd::Value& v) { return ValueToString(v, out); });
}
bool ReadAttr(const lusd::UsdPrim& p, Names names, Vec3f* v, double t = kDefaultT,
              float* a = nullptr, int* comps = nullptr) {
    return ReadFirst(p, names, t, [&](const lusd::Value& val) {
        std::vector<float> f;
        return ValueToFloats(val, &f) && !f.empty() && (UnpackVecAlpha(f, v, a, comps), true);
    });
}

Mat4f RowVec16ToMat4f(const double m[16]) {
    Mat4f res;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c)
            res(r, c) = static_cast<float>(m[static_cast<size_t>(c) * 4u + static_cast<size_t>(r)]);
    }
    return res;
}

std::vector<std::string> CollectPropNames(const lusd::UsdPrim& prim) {
    std::vector<std::string> names = prim.GetPropertyNames();
    std::unordered_set<std::string> seen(names.begin(), names.end());
    if (const lusd::PrimSpec* spec = prim.GetPrimSpec()) {
        const auto& tbl = lusd::GetPropNameTable();
        for (lusd::PropNameId pid : spec->time_sampled_properties()) {
            if (std::string n(tbl.get(pid)); seen.insert(n).second) names.push_back(std::move(n));
        }
    }
    return names;
}

Mat4f ExtractLocalXform(const lusd::UsdPrim& prim, double time) {
    if (!prim.IsValid()) return Mat4f::Identity();
    double dm[16]{};
    return lusd::ComputeLocalTransform(prim, dm, time) ? RowVec16ToMat4f(dm) : Mat4f::Identity();
}

Mat4f ExtractWorldXform(const lusd::Stage& stage, const lusd::UsdPrim& prim, double time) {
    if (!prim.IsValid()) return Mat4f::Identity();
    std::vector<lusd::UsdPrim> chain;
    for (std::string p = prim.GetPath().prim_path().str(); !p.empty() && p != "/";
         p = ParentPrimPath(p)) {
        if (lusd::UsdPrim cur = stage.GetPrimAtPath(p); cur.IsValid()) chain.push_back(cur);
    }
    Mat4f acc = Mat4f::Identity();
    for (size_t i = chain.size(); i > 0u; --i) {
        const lusd::UsdPrim& cur = chain[i - 1u];
        const Mat4f loc = ExtractLocalXform(cur, time);
        acc = lusd::HasResetXformStack(cur) ? loc : (acc * loc);
    }
    return acc;
}

struct ResolvedAssetBytes {
    bool found = false, fromMemory = false;
    std::string diskPath, logicalName;
    const uint8_t* bytes = nullptr;
    size_t byteSize = 0u;
};

class UsdAssetStore {
public:
    UsdAssetStore(const std::string& rootFile, const fs::path& baseDir, uint32_t rootAnchorId)
        : rootFile_(rootFile), baseDir_(baseDir), rootAnchorId_(rootAnchorId) {
        if (ToLowerAscii(fs::path(rootFile_).extension().string()) != ".usdz") return;
        rootPkg_ = OpenPkg(rootFile_);
        if (const int idx = rootPkg_ ? rootPkg_->FindRootLayer() : -1; idx >= 0) {
            const std::string e = rootPkg_->EntryName(idx);
            if (const size_t sl = e.find_last_of('/'); sl != std::string::npos)
                rootSubdir_ = e.substr(0, sl + 1u);
        }
    }

    const fs::path& BaseDir() const { return baseDir_; }

    int32_t LoadTexture(SceneTextureCache& tc, const lusd::UsdPrim& prim, const std::string& raw,
                        bool srgb, std::vector<HostTexture>* out, TextureWrap wu, TextureWrap wv,
                        TextureFilter flt, TextureMipMode mip) {
        if (raw.empty() || out == nullptr) return -1;
        if (IsUdimTexturePattern(raw)) {
            if (const int32_t u = TryLoadPkgUdim(tc, prim, raw, srgb, out, wu, wv, flt, mip);
                u >= 0) {
                return u;
            }
        }
        const ResolvedAssetBytes r = Resolve(prim, raw);
        if (r.found) {
            return r.fromMemory
                       ? tc.LoadFromMemory(r.bytes, r.byteSize, srgb, out, wu, wv, flt, mip)
                       : tc.LoadFromFile(r.diskPath, srgb, out, wu, wv, flt, mip);
        }
        return LoadSceneTextureRelativeOrRaw(tc, raw, baseDir_, srgb, out, wu, wv, flt, mip);
    }

    bool LoadMaterialX(const lusd::UsdPrim& prim, const std::string& raw, MaterialXResult* out) {
        if (out == nullptr || raw.empty()) return false;
        const ResolvedAssetBytes r = Resolve(prim, raw);
        return (r.found && r.fromMemory)
                   ? LoadMaterialXString(
                         std::string(reinterpret_cast<const char*>(r.bytes), r.byteSize), out,
                         baseDir_.string())
                   : LoadMaterialXFile(
                         r.found ? r.diskPath : ResolveRelativeAssetPath(raw, baseDir_), out);
    }

    template <typename Fn>
    bool WithAssetFile(const lusd::UsdPrim& prim, const std::string& raw, Fn&& onFile) {
        if (raw.empty()) return false;
        const ResolvedAssetBytes r = Resolve(prim, raw);
        if (!r.found || !r.fromMemory) {
            const std::string disk = r.found ? r.diskPath : ResolveRelativeAssetPath(raw, baseDir_);
            return onFile(disk, disk);
        }
        static std::atomic<uint64_t> seq{0};
        const std::string ext = fs::path(raw).extension().string();
        const fs::path tmp =
            fs::temp_directory_path() /
            ("momonga_usdz_" + std::to_string(seq.fetch_add(1)) + (ext.empty() ? ".bin" : ext));
        bool wrote = false;
        if (std::ofstream out(tmp, std::ios::binary | std::ios::trunc); out.is_open()) {
            out.write(reinterpret_cast<const char*>(r.bytes),
                      static_cast<std::streamsize>(r.byteSize));
            wrote = out.good();
        }
        const bool ok = wrote && onFile(tmp.string(), r.logicalName);
        std::error_code ec;
        fs::remove(tmp, ec);
        return ok;
    }

private:
    std::string AnchorPath(const lusd::UsdPrim& prim, const std::string& raw) const {
        uint32_t id = rootAnchorId_;
        if (const lusd::PrimSpec* s = prim.IsValid() ? prim.GetPrimSpec() : nullptr;
            s != nullptr && s->asset_anchor_id() != 0u) {
            id = s->asset_anchor_id();
        }
        return id != 0u ? lusd::ResolveAssetAnchorPath(raw, id) : raw;
    }

    lusd::USDZReader* OpenPkg(const std::string& path) {
        if (path.empty()) return nullptr;
        const std::string key = CleanSlash(path);
        if (auto it = pkgs_.find(key); it != pkgs_.end()) return it->second.get();
        auto r = std::make_unique<lusd::USDZReader>();
        if (!r->OpenFile(path, lusd::USDZReadOptions{})) return pkgs_[key] = nullptr, nullptr;
        return (pkgs_[key] = std::move(r)).get();
    }

    bool FindPkgEntry(const lusd::USDZReader* r, const std::string& rawEntry,
                      ResolvedAssetBytes* out) const {
        if (r == nullptr || rawEntry.empty()) return false;
        const std::string tLow = ToLowerAscii(CleanSlash(rawEntry));
        for (size_t i = 0u, n = r->NumEntries(); i < n; ++i) {
            if (ToLowerAscii(CleanSlash(r->EntryName(i))) == tLow) {
                out->found = out->fromMemory = true;
                out->bytes = r->EntryData(i);
                out->byteSize = r->EntrySize(i);
                return out->bytes != nullptr && out->byteSize > 0u;
            }
        }
        return false;
    }

    lusd::USDZReader* ResolvePkg(const std::string& anc, const std::string& raw,
                                 std::string* entry) {
        if (std::string pkg; lusd::AssetResolver::ParsePackagePath(anc, &pkg, entry))
            return OpenPkg(pkg);
        return rootPkg_ ? (*entry = raw, rootPkg_) : nullptr;
    }

    ResolvedAssetBytes Resolve(const lusd::UsdPrim& prim, const std::string& raw) {
        ResolvedAssetBytes res{};
        if (raw.empty()) return res;
        const std::string anc = AnchorPath(prim, raw);
        std::string entry;
        if (lusd::USDZReader* rdr = ResolvePkg(anc, raw, &entry); rdr != nullptr) {
            const bool isRoot = (rdr == rootPkg_ && entry == raw);
            if (FindPkgEntry(rdr, entry, &res) ||
                (isRoot && !rootSubdir_.empty() && FindPkgEntry(rdr, rootSubdir_ + raw, &res))) {
                res.logicalName = isRoot ? (rootFile_ + "[" + raw + "]") : anc;
                return res;
            }
        }
        std::error_code ec;
        auto tryDisk = [&](const fs::path& p) {
            if (p.empty() || !fs::exists(p, ec)) return false;
            res.found = true;
            res.diskPath = res.logicalName = p.string();
            return true;
        };
        const fs::path ap =
            (!anc.empty() && anc.find('[') == std::string::npos) ? fs::path(anc) : fs::path();
        const fs::path rp(raw);
        if (tryDisk(ap) || (!baseDir_.empty() && ap.is_relative() && tryDisk(baseDir_ / ap)) ||
            (rp.is_absolute() && tryDisk(rp)) ||
            (!baseDir_.empty() && rp.is_relative() && tryDisk(baseDir_ / rp)) ||
            (!rootFile_.empty() && tryDisk(fs::path(rootFile_).parent_path() / rp))) {
            return res;
        }
        return res;
    }

    int32_t TryLoadPkgUdim(SceneTextureCache& tc, const lusd::UsdPrim& prim, const std::string& pat,
                           bool srgb, std::vector<HostTexture>* out, TextureWrap wu, TextureWrap wv,
                           TextureFilter flt, TextureMipMode mip) {
        std::string entryPat;
        lusd::USDZReader* rdr = ResolvePkg(AnchorPath(prim, pat), pat, &entryPat);
        if (rdr == nullptr) return -1;
        const std::string pl = ToLowerAscii(CleanSlash(entryPat));
        size_t tPos = pl.find("<udim>"), tLen = 6u;
        if (tPos == std::string::npos) {
            tPos = pl.find("%(udim)d");
            tLen = 8u;
        }
        if (tPos == std::string::npos) return -1;
        const std::string pre = pl.substr(0, tPos), suf = pl.substr(tPos + tLen);
        struct UdimTile {
            int u = 0, v = 0;
            int32_t id = -1;
        };
        std::vector<UdimTile> tiles;
        int uMin = 99, uMax = 0, vMin = 999, vMax = 0;
        for (size_t i = 0u, n = rdr->NumEntries(); i < n; ++i) {
            const std::string el = ToLowerAscii(CleanSlash(rdr->EntryName(i)));
            if (el.size() != pre.size() + 4u + suf.size() || el.compare(0, pre.size(), pre) != 0 ||
                el.compare(pre.size() + 4u, suf.size(), suf) != 0) {
                continue;
            }
            const std::string d = el.substr(pre.size(), 4u);
            if (!std::all_of(d.begin(), d.end(), [](char c) { return c >= '0' && c <= '9'; }))
                continue;
            const int udim = std::stoi(d);
            if (udim < 1001 || udim > 9999 || rdr->EntryData(i) == nullptr ||
                rdr->EntrySize(i) == 0u) {
                continue;
            }
            if (const int32_t tid = tc.LoadFromMemory(rdr->EntryData(i), rdr->EntrySize(i), srgb,
                                                      out, wu, wv, flt, mip);
                tid >= 0) {
                const int u = (udim - 1001) % 10, v = (udim - 1001) / 10;
                uMin = std::min(uMin, u);
                uMax = std::max(uMax, u);
                vMin = std::min(vMin, v);
                vMax = std::max(vMax, v);
                tiles.push_back(UdimTile{u, v, tid});
            }
        }
        if (tiles.empty()) return -1;
        HostTexture ctrl;
        ctrl.width = ctrl.height = 1u;
        ctrl.rgba8 = {255u, 255u, 255u, 255u};
        ctrl.isSRGB = srgb;
        ctrl.wrap = wu;
        ctrl.wrapV = wv;
        ctrl.filter = flt;
        ctrl.mipMode = mip;
        const uint32_t uc = static_cast<uint32_t>(uMax - uMin + 1),
                       vc = static_cast<uint32_t>(vMax - vMin + 1);
        ctrl.udim = {uMin, vMin, uc, vc, std::vector<int32_t>(static_cast<size_t>(uc) * vc, -1)};
        for (const UdimTile& t : tiles) {
            ctrl.udim.tileTexIds[static_cast<size_t>(t.v - vMin) * uc +
                                 static_cast<size_t>(t.u - uMin)] = t.id;
        }
        out->push_back(std::move(ctrl));
        return static_cast<int32_t>(out->size() - 1u);
    }

    std::string rootFile_, rootSubdir_;
    fs::path baseDir_;
    uint32_t rootAnchorId_ = 0u;
    std::unordered_map<std::string, std::unique_ptr<lusd::USDZReader>> pkgs_;
    lusd::USDZReader* rootPkg_ = nullptr;
};

bool GetConn(const lusd::UsdPrim& prim, const std::string& attr, std::string* outP,
             std::string* outProp) {
    const lusd::PrimSpec* s = prim.IsValid() ? prim.GetPrimSpec() : nullptr;
    const auto* conns = s ? s->connection(attr) : nullptr;
    if (conns == nullptr || conns->empty() || conns->front().empty() ||
        conns->front().str().empty()) {
        return false;
    }
    const lusd::Path& p = conns->front();
    const std::string owner = prim.GetPath().prim_path().str();
    if (!p.has_property()) {
        *outP = ResolvePrimPath(!p.prim_path().empty() ? p.prim_path().str() : p.str(), owner);
        outProp->clear();
        return !outP->empty();
    }
    *outP = ResolvePrimPath(p.prim_path().str(), owner);
    *outProp = p.property_name();
    return !outP->empty() && !outProp->empty();
}

bool GetFirstConn(const lusd::UsdPrim& prim, Names names, std::string* outP, std::string* outProp) {
    for (const char* n : names) {
        if (GetConn(prim, n, outP, outProp)) return true;
    }
    return false;
}

struct UsdCompiledRef {
    MtlxCompiledRef ref{};
    bool usesUv1 = false, usesDisplayColor = false;
    Vec3f texScale{1.0f};
    std::string customUvVarname;
};

class UsdStageShaderCompiler {
public:
    UsdStageShaderCompiler(const lusd::Stage& stage, UsdAssetStore& assets, SceneTextureCache& tc,
                           SceneData* outScene)
        : stage_(stage), assets_(assets), tc_(tc), outScene_(outScene),
          builder_(&outScene->proceduralNodes, &outScene->proceduralRampStops) {}

    UsdCompiledRef CompileOutput(const std::string& primPath, const std::string& rawOut, Hint hint,
                                 std::string* outPrimUv = nullptr,
                                 std::string* outSecUv = nullptr) {
        const std::string key = primPath + '\n' + StripOut(rawOut) + '\n' +
                                static_cast<char>('0' + static_cast<int>(hint));
        auto prop = [&](const UsdCompiledRef& r) {
            auto* dst = r.usesUv1 ? outSecUv : outPrimUv;
            if (dst && dst->empty() && !r.customUvVarname.empty()) *dst = r.customUvVarname;
            return r;
        };
        if (auto it = cache_.find(key); it != cache_.end()) return prop(it->second);
        if (!visiting_.insert(key).second) return UsdCompiledRef{};
        UsdCompiledRef c = CompileUncached(primPath, rawOut, hint);
        visiting_.erase(key);
        return prop(cache_.emplace(key, std::move(c)).first->second);
    }

    ProceduralGraphBuilder& Builder() { return builder_; }

private:
    struct PortRes {
        MtlxPortVal portVal{};
        bool usesUv1 = false, usesDisplayColor = false;
        std::string customUvVarname;
    };

    static std::string StripOut(const std::string& p) {
        return p.rfind("outputs:", 0) == 0 ? p.substr(8) : p;
    }

    static Vec3f Swizzle(const Vec3f& v, float a, int ch) {
        return ch == 0   ? Vec3f(v.x)
               : ch == 1 ? Vec3f(v.y)
               : ch == 2 ? Vec3f(v.z)
               : ch == 3 ? Vec3f(a)
                         : v;
    }

    UsdCompiledRef MakeConst(const Vec3f& v, float a) {
        UsdCompiledRef out{};
        out.ref.procNodeId = builder_.EmitConstant(v, a);
        out.ref.constVec = v;
        out.ref.constAlpha = a;
        out.ref.isConstant = out.ref.valid = true;
        return out;
    }

    PortRes ResolvePort(const lusd::UsdPrim& prim, const std::string& prop, Hint hint) {
        PortRes res{};
        if (lusd::Value val; ReadPrimValue(prim, prop, kDefaultT, &val)) {
            ValueToString(val, &res.portVal.strVal);
            if (std::vector<float> nums; ValueToFloats(val, &nums) && !nums.empty()) {
                res.portVal.hasNumeric = true;
                UnpackVecAlpha(nums, &res.portVal.vecVal, &res.portVal.alphaVal,
                               &res.portVal.numComponents);
            }
        }
        if (std::string tP, tPr; GetConn(prim, prop, &tP, &tPr)) {
            if (UsdCompiledRef sub = CompileOutput(tP, tPr, hint); sub.ref.valid) {
                res.portVal.connected = true;
                res.portVal.ref = sub.ref;
                res.usesUv1 = sub.usesUv1;
                res.usesDisplayColor = sub.usesDisplayColor;
                res.customUvVarname = std::move(sub.customUvVarname);
            }
        }
        return res;
    }

    UsdCompiledRef CompileUncached(const std::string& primPath, const std::string& rawOut,
                                   Hint hint) {
        UsdCompiledRef out{};
        const lusd::UsdPrim prim = stage_.GetPrimAtPath(primPath);
        if (!prim.IsValid()) return out;

        if (rawOut.rfind("inputs:", 0) == 0) {
            const PortRes p = ResolvePort(prim, rawOut, hint);
            if (p.portVal.connected) {
                return {p.portVal.ref, p.usesUv1, p.usesDisplayColor, Vec3f(1.0f),
                        p.customUvVarname};
            }
            return p.portVal.hasNumeric ? MakeConst(p.portVal.vecVal, p.portVal.alphaVal) : out;
        }
        if (const std::string& pt = prim.GetTypeName(); pt == "NodeGraph" || pt == "Material") {
            const std::string p = StripOut(rawOut),
                              cA = p.empty() ? "outputs:out" : ("outputs:" + p);
            std::string tP, tPr;
            return GetFirstConn(prim,
                                {cA.c_str(), "outputs:out", "outputs:result", "outputs:rgb",
                                 "outputs:surface", "outputs:displacement"},
                                &tP, &tPr)
                       ? CompileOutput(tP, tPr, hint)
                       : out;
        }

        const std::string infoId = lusd::GetShaderId(prim), idLow = ToLowerAscii(infoId);
        if (idLow.rfind("usdprimvarreader", 0) == 0) {
            std::string vnRaw = "st";
            ReadAttr(prim, {"inputs:varname", "varname"}, &vnRaw);
            const std::string vn = ToLowerAscii(TrimAscii(vnRaw));
            if (vn == "displaycolor") {
                out = MakeConst(Vec3f(1.0f), 1.0f);
                out.usesDisplayColor = true;
                return out;
            }
            const bool isUv1 = vn == "st1" || vn == "uv1" || vn == "st_1" || vn == "uv_1" ||
                               vn == "texcoord1" || vn == "map1";
            const bool isDefUv = vn.empty() || vn == "st" || vn == "uv" || vn == "st0" ||
                                 vn == "uv0" || vn == "texcoord" || vn == "texcoord0" ||
                                 vn == "map0";
            const uint32_t mode = (vn == "p" || vn == "position") ? 0u
                                  : (vn == "n" || vn == "normal") ? 3u
                                  : isUv1                         ? 6u
                                                                  : 2u;
            out.usesUv1 = isUv1;
            if (isUv1 || (mode == 2u && !isDefUv)) out.customUvVarname = vnRaw;
            out.ref.procNodeId = builder_.EmitCoord(mode);
            out.ref.valid = true;
            return out;
        }
        if (idLow == "usdtransform2d") {
            const auto inP = ResolvePort(prim, "inputs:in", Hint::kData);
            const auto scP = ResolvePort(prim, "inputs:scale", Hint::kData).portVal;
            const auto rotP = ResolvePort(prim, "inputs:rotation", Hint::kData).portVal;
            const auto trP = ResolvePort(prim, "inputs:translation", Hint::kData).portVal;
            const int uvSet = inP.usesUv1 ? 1 : 0;
            const int32_t inUv =
                (inP.portVal.connected && inP.portVal.ref.valid && inP.portVal.ref.procNodeId >= 0)
                    ? inP.portVal.ref.procNodeId
                    : builder_.EmitCoord(uvSet ? 6u : 2u);
            const Vec2f sc = !scP.hasNumeric          ? Vec2f(1.0f)
                             : scP.numComponents == 1 ? Vec2f(scP.vecVal.x)
                                                      : Vec2f(scP.vecVal.x, scP.vecVal.y);
            const Vec2f tr = trP.hasNumeric ? Vec2f(trP.vecVal.x, trP.vecVal.y) : Vec2f(0.0f);
            out.ref.procNodeId = builder_.EmitUvTransform(
                inUv, sc, Radians(rotP.hasNumeric ? rotP.vecVal.x : 0.0f), tr, {0, 0}, uvSet);
            out.ref.valid = true;
            out.usesUv1 = inP.usesUv1;
            out.customUvVarname = inP.customUvVarname;
            return out;
        }
        if (idLow == "usduvtexture")
            return CompileTextureShader(prim, StripOut(rawOut), hint, true);
        if (infoId.rfind("ND_", 0) == 0) {
            const std::string body = infoId.substr(3);
            const size_t us = body.find_last_of('_');
            const bool hasT = us != std::string::npos && us > 0u && us + 1u < body.size();
            const std::string op = ToLowerAscii(hasT ? body.substr(0, us) : body);
            const std::string ty = hasT ? ToLowerAscii(body.substr(us + 1u)) : "color3";
            if (op == "texcoord") {
                float fidx = 0.0f;
                ReadAttr(prim, {"inputs:index"}, &fidx);
                out.usesUv1 = (static_cast<int>(std::lround(fidx)) == 1);
                out.ref.procNodeId = builder_.EmitCoord(out.usesUv1 ? 6u : 2u);
                out.ref.valid = true;
                return out;
            }
            if (op == "image" || op == "tiledimage")
                return CompileTextureShader(prim, "", hint, false);
            std::string primUv, secUv;
            auto res = [&](const std::string& port, Hint subH) {
                PortRes r = ResolvePort(prim, "inputs:" + port, subH);
                out.usesUv1 |= r.usesUv1;
                out.usesDisplayColor |= r.usesDisplayColor;
                auto& dst = r.usesUv1 ? secUv : primUv;
                if (dst.empty() && !r.customUvVarname.empty()) dst = r.customUvVarname;
                return r.portVal;
            };
            out.ref = CompileMtlxProceduralNode(
                op, ty, StripOut(rawOut), res, assets_.BaseDir(), tc_, &outScene_->textures,
                &outScene_->proceduralNodes, &outScene_->proceduralRampStops, hint);
            out.customUvVarname = out.usesUv1 ? secUv : primUv;
        }
        return out;
    }

    UsdCompiledRef CompileTextureShader(const lusd::UsdPrim& prim, const std::string& portName,
                                        Hint hint, bool isUsd) {
        UsdCompiledRef out{};
        std::string filePath, ws, wt, fl, cs;
        ReadAttr(prim, {"inputs:file", "file"}, &filePath);
        ReadAttr(prim, isUsd ? Names{"inputs:wrapS", "wrapS"} : Names{"inputs:uaddressmode"}, &ws);
        ReadAttr(prim, isUsd ? Names{"inputs:wrapT", "wrapT"} : Names{"inputs:vaddressmode"}, &wt);
        if (isUsd) {
            ReadAttr(prim, {"inputs:filtertype", "inputs:filter"}, &fl);
            ReadAttr(prim, {"inputs:sourceColorSpace", "sourceColorSpace"}, &cs);
        }
        if (cs.empty()) {
            if (const auto* fm = prim.GetPropertyMeta("inputs:file")) cs = fm->colorSpace;
        }

        const std::string pl = isUsd ? ToLowerAscii(portName) : std::string();
        const int ch = pl == "r" ? 0 : pl == "g" ? 1 : pl == "b" ? 2 : pl == "a" ? 3 : -1;
        const std::string csL = ToLowerAscii(cs);
        const bool isLinear = csL == "raw" || csL == "linear" || csL == "lin_rec709" ||
                              csL == "none" || hint == Hint::kNormal || hint == Hint::kOpacity ||
                              hint == Hint::kData;
        const bool srgb =
            !isLinear && ch != 3 &&
            (csL == "srgb" || hint == Hint::kColor || hint == Hint::kColorPremultAlpha);
        const TextureMipMode mip = hint == Hint::kNormal ? TextureMipMode::kNormalToksvig
                                   : (hint == Hint::kOpacity || hint == Hint::kColorPremultAlpha)
                                       ? TextureMipMode::kPremultipliedAlpha
                                       : TextureMipMode::kStandard;
        const int32_t texId = assets_.LoadTexture(
            tc_, prim, filePath, srgb, &outScene_->textures,
            ws.empty() ? TextureWrap::kRepeat : ParseWrapModeString(ws),
            wt.empty() ? TextureWrap::kRepeat : ParseWrapModeString(wt),
            fl.empty() ? TextureFilter::kLinear : ParseFilterModeString(fl), mip);

        const PortRes uvP = ResolvePort(prim, isUsd ? "inputs:st" : "inputs:texcoord", Hint::kData);
        const int uvSet = uvP.usesUv1 ? 1 : 0;
        out.usesUv1 = uvP.usesUv1;
        out.customUvVarname = uvP.customUvVarname;
        int32_t uvNode = -1;
        if (const int32_t id = uvP.portVal.ref.procNodeId;
            uvP.portVal.connected && id >= 0 &&
            static_cast<size_t>(id) < outScene_->proceduralNodes.size()) {
            const auto& n = outScene_->proceduralNodes[static_cast<size_t>(id)];
            if (n.type != static_cast<uint32_t>(ProceduralNodeType::kCoord) ||
                (n.mode != 2u && n.mode != 6u)) {
                uvNode = id;
            }
        }
        auto finish = [&](int32_t node, bool plain, bool isNorm = false) {
            out.ref.procNodeId = node;
            out.ref.plainTexId = texId;
            out.ref.isPlainImage = (texId >= 0) && (uvNode < 0) && plain;
            out.ref.isNormalMap = isNorm;
            out.ref.valid = (texId >= 0 || node >= 0);
            return out;
        };

        Vec3f fbV(0.0f), scV(1.0f), biV(0.0f);
        float fbA = 1.0f, scA = 1.0f, biA = 0.0f;
        const bool hasFb =
            ReadAttr(prim, {isUsd ? "inputs:fallback" : "inputs:default"}, &fbV, kDefaultT, &fbA);
        if (!isUsd) {
            return finish(builder_.EmitImage(texId, uvNode, 0u, hasFb ? fbV : Vec3f(1),
                                             hasFb ? fbA : 1.0f, uvSet),
                          true);
        }
        ReadAttr(prim, {"inputs:scale"}, &scV, kDefaultT, &scA);
        ReadAttr(prim, {"inputs:bias"}, &biV, kDefaultT, &biA);
        if (hint == Hint::kNormal && LengthSquared(scV - Vec3f(2)) < 0.0075f &&
            LengthSquared(biV + Vec3f(1)) < 0.0075f) {
            return finish(builder_.EmitImage(texId, uvNode, 5u, fbV, fbA, uvSet), true, true);
        }
        const float effFbA = hasFb ? fbA : 1.0f;
        const Vec3f effFb = Swizzle(hasFb ? fbV : Vec3f(1), effFbA, ch);
        if (texId < 0 && hasFb) {
            UsdCompiledRef c = MakeConst(effFb, effFbA);
            c.usesUv1 = out.usesUv1;
            c.customUvVarname = out.customUvVarname;
            return c;
        }
        int32_t node = builder_.EmitImage(
            texId, uvNode, ch >= 0 ? static_cast<uint32_t>(ch + 1) : 0u, effFb, effFbA, uvSet);
        const Vec3f effSc = Swizzle(scV, scA, ch), effBi = Swizzle(biV, biA, ch);
        out.texScale = effSc;
        const bool hasSc = LengthSquared(effSc - Vec3f(1)) > 1e-8f,
                   hasBi = LengthSquared(effBi) > 1e-8f;
        if (hasSc) node = builder_.EmitMath(1u, node, -1, -1, Vec3f(0), effSc);
        if (hasBi) node = builder_.EmitMath(0u, node, -1, -1, Vec3f(0), effBi);
        return finish(node, !hasSc && !hasBi && (ch < 0 || hint != Hint::kColor));
    }

    const lusd::Stage& stage_;
    UsdAssetStore& assets_;
    SceneTextureCache& tc_;
    SceneData* outScene_ = nullptr;
    ProceduralGraphBuilder builder_;
    std::unordered_map<std::string, UsdCompiledRef> cache_;
    std::unordered_set<std::string> visiting_;
};

struct UsdMatInfo {
    uint32_t matId = 0u;
    Vec3f emission{0.0f};
    MaterialDisplacementDesc disp{};
    std::string primaryUvVarname, secondaryUvVarname;
};

lusd::UsdPrim FindTerminalShader(const lusd::Stage& stage, const lusd::UsdPrim& matPrim,
                                 Names ports, const char* fbPort, bool isSurface) {
    auto unwrap = [&](lusd::UsdPrim cur, std::string prop) {
        for (int hop = 0; hop < 8 && cur.IsValid() && cur.GetTypeName() == "NodeGraph"; ++hop) {
            const std::string pAttr = prop.empty() ? std::string(fbPort) : prop;
            std::string nP, nPr;
            if (!GetFirstConn(cur, {pAttr.c_str(), fbPort, "outputs:out", "outputs:result"}, &nP,
                              &nPr)) {
                break;
            }
            cur = stage.GetPrimAtPath(nP);
            prop = std::move(nPr);
        }
        return cur;
    };
    if (std::string tP, tPr; GetFirstConn(matPrim, ports, &tP, &tPr)) {
        if (lusd::UsdPrim r = unwrap(stage.GetPrimAtPath(tP), tPr); r.IsValid()) return r;
    }
    const std::string fb = isSurface
                               ? lusd::GetSurfaceShaderWithRenderContextFallback(stage, matPrim)
                               : lusd::GetDisplacementShader(stage, matPrim);
    return fb.empty() ? lusd::UsdPrim{} : unwrap(stage.GetPrimAtPath(fb), fbPort);
}

class UsdMaterialResolver {
public:
    UsdMaterialResolver(const lusd::Stage& stage, UsdAssetStore& assets, SceneTextureCache& tc,
                        SceneData* outScene, uint32_t defMatId)
        : stage_(stage), assets_(assets), outScene_(outScene),
          compiler_(stage, assets, tc, outScene), defaultMatId_(defMatId) {
        UsdMatInfo defInfo{};
        defInfo.matId = defaultMatId_;
        byMatId_[defaultMatId_] = std::move(defInfo);
    }

    const UsdMatInfo& GetInfoForId(uint32_t id) const {
        auto it = byMatId_.find(id);
        return it != byMatId_.end() ? it->second : byMatId_.at(defaultMatId_);
    }

    std::string FindBoundMaterialPath(const lusd::UsdPrim& prim) const {
        if (!prim.IsValid()) return "";
        const std::string p = prim.GetPath().prim_path().str();
        if (auto mp = lusd::GetInheritedBoundMaterialPath(stage_, p); !mp.empty()) return mp;
        for (const char* purp : {"full", "preview"}) {
            if (auto mp = lusd::GetInheritedBoundMaterialPathForPurpose(stage_, p, purp);
                !mp.empty()) {
                return mp;
            }
        }
        return "";
    }

    const UsdMatInfo& ResolveForPrim(const lusd::UsdPrim& prim, bool forceDS) {
        return ResolveAtPath(FindBoundMaterialPath(prim), forceDS);
    }

    const UsdMatInfo& ResolveAtPath(const std::string& matPath, bool forceDS) {
        const lusd::UsdPrim matPrim =
            matPath.empty() ? lusd::UsdPrim{} : stage_.GetPrimAtPath(matPath);
        if (!matPrim.IsValid() && !forceDS) return byMatId_.at(defaultMatId_);
        const std::string key =
            (matPrim.IsValid() ? matPath : "__DEFAULT__") + (forceDS ? "|DS1" : "|DS0");
        if (auto it = pathCache_.find(key); it != pathCache_.end()) return it->second;
        UsdMatInfo info{};
        if (matPrim.IsValid()) {
            info = BuildMaterialInfo(matPrim, forceDS);
        } else {
            info.matId = CloneMaterialWithProcedural(outScene_, defaultMatId_);
            outScene_->materials[info.matId].flags |= kMatFlagDoubleSided;
        }
        const uint32_t id = info.matId;
        auto& ref = (pathCache_[key] = std::move(info));
        return byMatId_[id] = ref;
    }

private:
    UsdMatInfo BuildMaterialInfo(const lusd::UsdPrim& matPrim, bool forceDS) {
        UsdMatInfo info{};
        const lusd::UsdPrim surf = FindTerminalShader(
            stage_, matPrim, {"outputs:mtlx:surface", "outputs:ri:surface", "outputs:surface"},
            "outputs:surface", true);
        std::vector<lusd::UsdPrim> sources;
        if (surf.IsValid()) sources.push_back(surf);
        sources.push_back(matPrim);

        for (const lusd::UsdPrim& p : sources) {
            std::string asset;
            if (ReadAttr(p, {"inputs:mtlx:sourceAsset", "mtlx:sourceAsset"}, &asset) &&
                !asset.empty()) {
                if (MaterialXResult mr{}; assets_.LoadMaterialX(p, asset, &mr)) {
                    info.matId = AppendMaterialXResult(outScene_, mr);
                    if (forceDS) outScene_->materials[info.matId].flags |= kMatFlagDoubleSided;
                    if (mr.displacement.valid) info.disp = mr.displacement;
                    return info;
                }
            }
        }
        const lusd::UsdPrim dispShader = FindTerminalShader(
            stage_, matPrim,
            {"outputs:mtlx:displacement", "outputs:ri:displacement", "outputs:displacement"},
            "outputs:displacement", false);

        auto getVal = [&](Names names, auto def, bool* found = nullptr) {
            auto val = def;
            for (const lusd::UsdPrim& s : sources) {
                if (ReadAttr(s, names, &val)) {
                    if (found) *found = true;
                    return val;
                }
            }
            if (found) *found = false;
            return def;
        };
        auto findConn = [&](Names names, std::string* tp, std::string* tpr) {
            for (const lusd::UsdPrim& s : sources) {
                if (GetFirstConn(s, names, tp, tpr)) return true;
            }
            return false;
        };

        bool hasGraph = false, hasProc = false;
        HostProceduralMaterialBinding procBind{};
        auto compileConn = [&](const std::string& tp, const std::string& tpr, Hint h) {
            UsdCompiledRef r = compiler_.CompileOutput(tp, tpr, h, &info.primaryUvVarname,
                                                       &info.secondaryUvVarname);
            hasGraph |= r.ref.valid;
            return r;
        };
        auto compileFirst = [&](Names names, Hint h) {
            std::string tp, tpr;
            return findConn(names, &tp, &tpr) ? compileConn(tp, tpr, h) : UsdCompiledRef{};
        };
        auto bindProc = [&](Ch ch, int32_t id) {
            if (id >= 0) {
                procBind.channelNode[static_cast<size_t>(ch)] = id;
                hasProc = true;
            }
        };
        auto isPlain = [](const UsdCompiledRef& r) {
            return r.ref.isPlainImage && r.ref.plainTexId >= 0;
        };

        const Names kDiff = {"inputs:diffuseColor", "inputs:base_color"};
        const Names kOp = {"inputs:opacity", "inputs:geometry_opacity"};
        const Names kEmit = {"inputs:emissiveColor", "inputs:emission_color"};
        const Names kSpec = {"inputs:specularColor", "inputs:specular_color"};
        const Names kMetal = {"inputs:metallic", "inputs:metalness", "inputs:base_metalness"};
        const Names kRough = {"inputs:roughness", "inputs:specular_roughness"};
        const Names kCoat = {"inputs:clearcoat", "inputs:coat", "inputs:coat_weight"};
        const Names kCoatR = {"inputs:clearcoatRoughness", "inputs:coat_roughness"};

        bool hasDiff = false, hasOpThresh = false, hasOcc = false;
        Vec3f diffCol = getVal(kDiff, Vec3f(0.18f), &hasDiff);
        if (!hasDiff && sources.size() > 1u) diffCol = Vec3f(0.65f);
        const bool useSpec = getVal({"inputs:useSpecularWorkflow"}, false);
        const float metallic = useSpec ? 0.0f : getVal(kMetal, 0.0f);
        const float rough = getVal(kRough, 0.5f);
        const float ior = getVal({"inputs:ior", "inputs:specular_IOR"}, 1.5f);
        const float opacity = getVal(kOp, 1.0f);
        const float opThresh = getVal({"inputs:opacityThreshold"}, 0.0f, &hasOpThresh);
        const float occScalar = getVal({"inputs:occlusion"}, 1.0f, &hasOcc);
        const Vec3f emitCol = getVal(kEmit, Vec3f(0));
        const float emW = getVal({"inputs:emission_luminance", "inputs:emission"}, 1.0f);

        bool sameBaseOp = false;
        if (std::string aP, aPr, oP, oPr;
            findConn(kDiff, &aP, &aPr) && findConn(kOp, &oP, &oPr) && aP == oP) {
            const std::string pA = ToLowerAscii(aPr), pO = ToLowerAscii(oPr);
            sameBaseOp = (pA.empty() || pA == "outputs:rgb" || pA == "rgb" || pA == "outputs:out" ||
                          pA == "out" || pA == "outputs:result" || pA == "result") &&
                         (pO == "outputs:a" || pO == "a" || pO == pA);
        }

        const UsdCompiledRef rAlb =
            compileFirst(kDiff, sameBaseOp ? Hint::kColorPremultAlpha : Hint::kColor);
        sameBaseOp &= rAlb.ref.valid && rAlb.ref.isPlainImage;
        if (rAlb.usesDisplayColor && !hasDiff) diffCol = Vec3f(1.0f);
        const UsdCompiledRef rOp = sameBaseOp ? rAlb : compileFirst(kOp, Hint::kOpacity);
        const UsdCompiledRef rSpec = useSpec ? compileFirst(kSpec, Hint::kColor) : UsdCompiledRef{};
        const UsdCompiledRef rNorm = compileFirst({"inputs:normal"}, Hint::kNormal);
        const UsdCompiledRef rEmit = compileFirst(kEmit, Hint::kColor);
        const UsdCompiledRef rOcc = compileFirst({"inputs:occlusion"}, Hint::kData);

        for (auto [ch, ns] : std::initializer_list<std::pair<Ch, Names>>{
                 {Ch::kRoughness, kRough},
                 {Ch::kMetallic, useSpec ? Names{} : kMetal},
                 {Ch::kClearcoat, kCoat},
                 {Ch::kClearcoatRough, kCoatR}}) {
            if (const UsdCompiledRef r = compileFirst(ns, Hint::kData); r.ref.valid)
                bindProc(ch, r.ref.procNodeId);
        }

        UsdCompiledRef rDisp{};
        float dispScale = getVal({"inputs:displacementScale", "displacementScale"}, 1.0f);
        if (std::string dp, dpr; findConn({"inputs:displacement"}, &dp, &dpr)) {
            rDisp = compileConn(dp, dpr, Hint::kData);
        } else if (dispShader.IsValid()) {
            if (ToLowerAscii(lusd::GetShaderId(dispShader)).rfind("nd_displacement", 0) == 0) {
                ReadAttr(dispShader, {"inputs:scale"}, &dispScale);
                std::string ip, ipr;
                float dc = 0.0f;
                if (GetConn(dispShader, "inputs:displacement", &ip, &ipr)) {
                    rDisp = compileConn(ip, ipr, Hint::kData);
                } else if (ReadAttr(dispShader, {"inputs:displacement"}, &dc)) {
                    rDisp.ref.procNodeId = compiler_.Builder().EmitConstant(Vec3f(dc), 1.0f);
                    rDisp.ref.valid = hasGraph = true;
                }
            } else {
                rDisp = compileConn(dispShader.GetPath().prim_path().str(), "out", Hint::kData);
            }
        }

        const bool isGlass = !hasGraph && opacity < 0.5f && metallic < 0.2f && !hasOpThresh;
        GpuMaterial gm = isGlass ? MakeGlassMaterial(diffCol, ior, rough)
                                 : MakePrincipledMaterial(diffCol, metallic, rough, ior);
        if (!isGlass) {
            gm.clearcoat = getVal(kCoat, 0.0f);
            gm.clearcoatRoughness = Clamp(getVal(kCoatR, 0.01f), 0.01f, 1.0f);
            gm.opacity = Clamp(opacity, 0.0f, 1.0f);
            if (useSpec) {
                gm.specular = getVal(kSpec, Vec3f(0));
                gm.specularFactor = 1.0f;
            }
            if (hasOpThresh && opThresh > 0.0f) {
                gm.flags |= kMatFlagAlphaMask;
                gm.alphaCutoff = Clamp(opThresh, 0.001f, 0.999f);
            }
        }

        GpuMaterialExt ext{};
        InitDefaultMaterialExt(&ext);
        ext.coatColor = getVal({"inputs:coat_color"}, Vec3f(1.0f));
        ext.coatIor = getVal({"inputs:coat_IOR"}, 1.5f);
        ext.transmissionWeight =
            Clamp(getVal({"inputs:transmission", "inputs:transmission_weight"}, 0.0f), 0.0f, 1.0f);
        ext.subsurfaceWeight =
            std::max(0.0f, getVal({"inputs:subsurface", "inputs:subsurface_weight"}, 0.0f));

        if (rAlb.ref.valid) {
            gm.albedo = Vec3f(1.0f);
            if (isPlain(rAlb)) {
                gm.albedoTexId = rAlb.ref.plainTexId;
                if (rAlb.usesUv1) ext.uvSetMask |= 1u;
            } else {
                bindProc(Ch::kAlbedo, rAlb.ref.procNodeId);
            }
        }
        if (rSpec.ref.valid && isPlain(rSpec)) {
            gm.specularTexId = rSpec.ref.plainTexId;
            gm.specular = Vec3f(1.0f);
        }
        if (rNorm.ref.valid) {
            gm.normalScale = rNorm.ref.normalScale;
            if (rNorm.ref.isBumpMap) {
                procBind.bumpStrength = rNorm.ref.normalScale;
                isPlain(rNorm) ? (void)(gm.bumpTexId = rNorm.ref.plainTexId)
                               : bindProc(Ch::kBump, rNorm.ref.procNodeId);
            } else if (isPlain(rNorm)) {
                gm.normalTexId = rNorm.ref.plainTexId;
                if (IsTwoChannelNormalTexture(outScene_->textures, rNorm.ref.plainTexId))
                    gm.flags |= kMatFlagNormalTwoChannel;
            } else if (rNorm.ref.procNodeId >= 0) {
                bindProc(Ch::kNormal, rNorm.ref.procNodeId);
                const size_t i = static_cast<size_t>(rNorm.ref.procNodeId);
                if (i < outScene_->proceduralNodes.size() &&
                    outScene_->proceduralNodes[i].type ==
                        static_cast<uint32_t>(ProceduralNodeType::kTriplanar) &&
                    (outScene_->proceduralNodes[i].mode == 1u ||
                     outScene_->proceduralNodes[i].mode == 2u)) {
                    procBind.normalIsWorldSpace = true;
                }
            }
        }
        if (rOp.ref.valid) {
            gm.flags |= kMatFlagAlphaMask;
            gm.alphaCutoff = hasOpThresh ? Clamp(opThresh, 0.001f, 0.999f) : 0.5f;
            if (!sameBaseOp) bindProc(Ch::kOpacity, rOp.ref.procNodeId);
        }
        if (rOcc.ref.valid && rOcc.ref.plainTexId >= 0) {
            ext.occlusionTexId = rOcc.ref.plainTexId;
            ext.occlusionStrength = Clamp(rOcc.texScale.x, 0.0f, 1.0f);
        } else if (!rOcc.ref.valid && hasOcc && occScalar < 0.999f) {
            ext.occlusionStrength = Clamp(occScalar, 0.0f, 1.0f);
        }
        if (rEmit.ref.valid && emW > 0.0f) {
            isPlain(rEmit) ? (void)(gm.emissiveTexId = rEmit.ref.plainTexId)
                           : bindProc(Ch::kEmission, rEmit.ref.procNodeId);
            ext.emissionColor = Vec3f(1.0f);
            ext.emissionScale = emW;
        } else if (const Vec3f sc = emW > 0.0f ? emitCol * emW : Vec3f(0); Luminance(sc) > 0.0f) {
            ext.emissionColor = emitCol;
            ext.emissionScale = emW;
            info.emission = sc;
        }
        if (rDisp.ref.valid && rDisp.ref.procNodeId >= 0) {
            bindProc(Ch::kDisplacement, rDisp.ref.procNodeId);
            info.disp.valid = true;
            info.disp.scale = dispScale;
        }

        if (forceDS) gm.flags |= kMatFlagDoubleSided;
        if (hasProc) gm.flags |= kMatFlagProcedural;
        const bool hasExt = MaterialExtHasNonDefault(ext);
        if (hasExt) gm.flags |= kMatFlagHasExt;
        info.matId = outScene_->AddMaterial(gm, hasExt ? &ext : nullptr);
        if (hasProc) {
            procBind.matId = info.matId;
            outScene_->proceduralBindings.push_back(procBind);
        }
        return info;
    }

    const lusd::Stage& stage_;
    UsdAssetStore& assets_;
    SceneData* outScene_ = nullptr;
    UsdStageShaderCompiler compiler_;
    uint32_t defaultMatId_ = 0u;
    std::unordered_map<std::string, UsdMatInfo> pathCache_;
    std::unordered_map<uint32_t, UsdMatInfo> byMatId_;
};

enum class UsdInterpMode : uint8_t { kAuto, kConstant, kUniform, kVertex, kFaceVarying };

struct UsdPrimvarData {
    std::vector<float> raw;
    std::vector<int32_t> idxs;
    UsdInterpMode mode = UsdInterpMode::kAuto;
    int comps = 1;
    bool valid = false;

    size_t Lookup(size_t f, size_t c, int32_t vi) const {
        const size_t n = raw.size() / static_cast<size_t>(comps);
        if (n == 0u) return 0u;
        const size_t k = mode == UsdInterpMode::kFaceVarying ? c
                         : mode == UsdInterpMode::kVertex ? (vi >= 0 ? static_cast<size_t>(vi) : 0u)
                         : mode == UsdInterpMode::kUniform ? f
                                                           : 0u;
        return !idxs.empty() ? ((k < idxs.size() && idxs[k] >= 0)
                                    ? std::min(static_cast<size_t>(idxs[k]), n - 1u)
                                    : 0u)
                             : std::min(k, n - 1u);
    }
};

UsdPrimvarData ExtractPrimvar(const lusd::UsdPrim& prim, const std::vector<std::string>& names,
                              int comps, size_t nF, size_t nC, size_t nP, double t) {
    const size_t cs = static_cast<size_t>(comps);
    for (const std::string& name : names) {
        std::vector<float> f;
        if (!ReadFloatArray(prim, name, &f, t) || f.size() < cs) continue;
        std::vector<int32_t> idxs;
        ReadIntArray(prim, name + ":indices", &idxs, t);
        UsdInterpMode mode = UsdInterpMode::kAuto;
        if (const auto* pm = prim.GetPropertyMeta(name);
            pm != nullptr && (pm->authored & lusd::PropMeta::kInterpolation) != 0u) {
            const std::string l = ToLowerAscii(TrimAscii(pm->interpolation));
            mode = l == "facevarying"                  ? UsdInterpMode::kFaceVarying
                   : (l == "vertex" || l == "varying") ? UsdInterpMode::kVertex
                   : l == "uniform"                    ? UsdInterpMode::kUniform
                   : l == "constant"                   ? UsdInterpMode::kConstant
                                                       : UsdInterpMode::kAuto;
        }
        const size_t nEl = idxs.empty() ? (f.size() / cs) : idxs.size();
        if (mode == UsdInterpMode::kAuto) {
            mode = (nEl == nC && nC > 0u)   ? UsdInterpMode::kFaceVarying
                   : (nEl == nP && nP > 0u) ? UsdInterpMode::kVertex
                   : (nEl == nF && nF > 0u) ? UsdInterpMode::kUniform
                   : nEl >= 1u              ? UsdInterpMode::kConstant
                                            : UsdInterpMode::kAuto;
        }
        if (mode != UsdInterpMode::kAuto) return {std::move(f), std::move(idxs), mode, comps, true};
    }
    return {};
}

template <typename T> void ReverseCorners(std::vector<T>& v, size_t s, size_t n) {
    if (n >= 3u && s + n <= v.size()) {
        std::reverse(v.begin() + static_cast<std::ptrdiff_t>(s + 1u),
                     v.begin() + static_cast<std::ptrdiff_t>(s + n));
    }
}

bool ExtractMeshPolyAndMat(const lusd::UsdPrim& prim, double t, UsdMaterialResolver& matRes,
                           const UsdMatInfo& baseMat, bool ds, bool isLH, HostPolyMesh* outPoly,
                           MaterialDisplacementDesc* outDisp) {
    std::vector<float> pts;
    std::vector<int32_t> counts, idxs;
    if (!ReadFloatArray(prim, "points", &pts, t) || pts.size() < 9u ||
        !ReadIntArray(prim, "faceVertexCounts", &counts, t) || counts.empty() ||
        !ReadIntArray(prim, "faceVertexIndices", &idxs, t) || idxs.empty()) {
        return false;
    }

    HostPolyMesh& poly = *outPoly;
    poly = HostPolyMesh{};
    const size_t numPts = pts.size() / 3u, nF = counts.size(), nC = idxs.size();
    poly.positions.reserve(numPts);
    for (size_t i = 0u; i < numPts; ++i)
        poly.positions.emplace_back(pts[i * 3u], pts[i * 3u + 1u], pts[i * 3u + 2u]);

    std::vector<uint32_t> faceMats(nF, baseMat.matId);
    for (const lusd::UsdPrim& ch : prim.GetChildren()) {
        if (!ch.IsActive() || ch.GetTypeName() != "GeomSubset") continue;
        std::string et = "face";
        ReadAttr(ch, {"elementType"}, &et);
        const std::string mp = ToLowerAscii(et) == "face" ? matRes.FindBoundMaterialPath(ch) : "";
        std::vector<int32_t> subFaces;
        if (mp.empty() || !ReadIntArray(ch, "indices", &subFaces, t)) continue;
        const uint32_t mid = matRes.ResolveAtPath(mp, ds).matId;
        for (int32_t fi : subFaces) {
            if (fi >= 0 && static_cast<size_t>(fi) < nF) faceMats[static_cast<size_t>(fi)] = mid;
        }
    }

    auto extPv = [&](int c, const std::vector<std::string>& ns) {
        return ExtractPrimvar(prim, ns, c, nF, nC, numPts, t);
    };
    auto uvCands = [](const std::string& c, Names defs) {
        std::vector<std::string> out;
        if (!c.empty()) out = {"primvars:" + c, c};
        out.insert(out.end(), defs.begin(), defs.end());
        return out;
    };
    const auto nPv = extPv(3, {"normals", "primvars:normals"});
    const auto uv0Pv =
        extPv(2, uvCands(baseMat.primaryUvVarname, {"primvars:st", "primvars:uv", "primvars:st0",
                                                    "primvars:UVMap", "st", "uv"}));
    const auto uv1Pv =
        extPv(2, uvCands(baseMat.secondaryUvVarname, {"primvars:st1", "primvars:uv1",
                                                      "primvars:st_1", "primvars:uv_1", "st1"}));
    const auto colPv = extPv(3, {"primvars:displayColor", "displayColor"});
    const auto opPv =
        colPv.valid ? extPv(1, {"primvars:displayOpacity", "displayOpacity"}) : UsdPrimvarData{};

    for (size_t f = 0u, cur = 0u; f < nF; cur += static_cast<size_t>(std::max(0, counts[f++]))) {
        const int fc = counts[f];
        if (fc < 3 || cur + static_cast<size_t>(fc) > nC) continue;
        const size_t fcu = static_cast<size_t>(fc);
        if (!std::all_of(idxs.begin() + static_cast<std::ptrdiff_t>(cur),
                         idxs.begin() + static_cast<std::ptrdiff_t>(cur + fcu),
                         [&](int32_t vi) { return vi >= 0 && static_cast<size_t>(vi) < numPts; })) {
            continue;
        }
        const size_t c0 = poly.faceVertexIndices.size();
        poly.faceVertexCounts.push_back(static_cast<uint32_t>(fc));
        poly.faceMatIds.push_back(faceMats[f]);
        for (size_t k = 0u; k < fcu; ++k) {
            const size_t rc = cur + k;
            const int32_t vi = idxs[rc];
            poly.faceVertexIndices.push_back(static_cast<uint32_t>(vi));
            if (nPv.valid) {
                const size_t ni = nPv.Lookup(f, rc, vi) * 3u;
                poly.fvNormals.push_back(
                    SafeNormalize(Normal3f(nPv.raw[ni], nPv.raw[ni + 1u], nPv.raw[ni + 2u])));
            }
            if (uv0Pv.valid) {
                const size_t ui = uv0Pv.Lookup(f, rc, vi) * 2u;
                poly.fvUvs.emplace_back(uv0Pv.raw[ui], uv0Pv.raw[ui + 1u]);
            }
            if (uv1Pv.valid) {
                const size_t ui = uv1Pv.Lookup(f, rc, vi) * 2u;
                poly.fvUv1s.emplace_back(uv1Pv.raw[ui], uv1Pv.raw[ui + 1u]);
            }
            if (colPv.valid) {
                const size_t ci = colPv.Lookup(f, rc, vi) * 3u;
                const float a = opPv.valid ? opPv.raw[opPv.Lookup(f, rc, vi)] : 1.0f;
                poly.fvVcolPacked.push_back(
                    PackVertexColorRGBA8(colPv.raw[ci], colPv.raw[ci + 1u], colPv.raw[ci + 2u], a));
            }
        }
        if (isLH) {
            ReverseCorners(poly.faceVertexIndices, c0, fcu);
            if (nPv.valid) ReverseCorners(poly.fvNormals, c0, fcu);
            if (uv0Pv.valid) ReverseCorners(poly.fvUvs, c0, fcu);
            if (uv1Pv.valid) ReverseCorners(poly.fvUv1s, c0, fcu);
            if (colPv.valid) ReverseCorners(poly.fvVcolPacked, c0, fcu);
        }
    }
    if (poly.faceVertexCounts.empty()) return false;

    std::vector<int32_t> crIdx, crLen, coIdx;
    std::vector<float> crShp, coShp;
    if (ReadIntArray(prim, "creaseIndices", &crIdx, t) &&
        ReadIntArray(prim, "creaseLengths", &crLen, t) &&
        ReadFloatArray(prim, "creaseSharpnesses", &crShp, t) && !crShp.empty()) {
        size_t totE = 0u;
        for (int32_t cl : crLen)
            totE += cl >= 2 ? static_cast<size_t>(cl - 1) : 0u;
        const bool perEdge = (crShp.size() == totE && crShp.size() != crLen.size());
        for (size_t c = 0u, ci = 0u, ei = 0u; c < crLen.size();
             ci += static_cast<size_t>(std::max(0, crLen[c++]))) {
            const int32_t cl = crLen[c];
            if (cl < 2 || ci + static_cast<size_t>(cl) > crIdx.size()) continue;
            for (int32_t k = 0; k + 1 < cl; ++k, ++ei) {
                const int32_t v0 = crIdx[ci + static_cast<size_t>(k)],
                              v1 = crIdx[ci + static_cast<size_t>(k + 1)];
                const float sh = crShp[std::min(perEdge ? ei : c, crShp.size() - 1u)];
                if (v0 >= 0 && v1 >= 0 && static_cast<size_t>(v0) < numPts &&
                    static_cast<size_t>(v1) < numPts && sh > 0.0f) {
                    poly.creases.push_back(
                        {static_cast<uint32_t>(v0), static_cast<uint32_t>(v1), sh});
                }
            }
        }
    }
    if (ReadIntArray(prim, "cornerIndices", &coIdx, t) &&
        ReadFloatArray(prim, "cornerSharpnesses", &coShp, t)) {
        for (size_t i = 0u; i < std::min(coIdx.size(), coShp.size()); ++i) {
            if (coIdx[i] >= 0 && static_cast<size_t>(coIdx[i]) < numPts && coShp[i] > 0.0f)
                poly.corners.push_back({static_cast<uint32_t>(coIdx[i]), coShp[i]});
        }
    }
    if (outDisp != nullptr) {
        if (std::string dm;
            ReadAttr(prim,
                     {"inputs:displacementMap", "displacementMap", "primvars:displacementMap"},
                     &dm) &&
            !dm.empty()) {
            outDisp->valid = true;
            outDisp->mapPath = std::move(dm);
        }
        ReadAttr(prim,
                 {"inputs:displacementScale", "displacementScale", "primvars:displacementScale"},
                 &outDisp->scale);
    }
    return true;
}

Vec3f AxisMap(const std::string& ax, float x, float y, float z) {
    return (ax == "X" || ax == "x") ? Vec3f(z, x, y)
                                    : ((ax == "Y" || ax == "y") ? Vec3f(x, z, -y) : Vec3f(x, y, z));
}

HostPolyMesh BuildPrimGeometryPoly(const lusd::UsdPrim& prim, const std::string& pType,
                                   uint32_t matId, bool isLH) {
    HostPolyMesh poly;
    auto pushFace = [&](std::initializer_list<uint32_t> idxs, std::initializer_list<Normal3f> nrms,
                        std::initializer_list<Vec2f> uvs) {
        const size_t s = poly.faceVertexIndices.size(), n = idxs.size();
        poly.faceVertexCounts.push_back(static_cast<uint32_t>(n));
        poly.faceMatIds.push_back(matId);
        poly.faceVertexIndices.insert(poly.faceVertexIndices.end(), idxs);
        poly.fvNormals.insert(poly.fvNormals.end(), nrms);
        poly.fvUvs.insert(poly.fvUvs.end(), uvs);
        if (isLH) {
            ReverseCorners(poly.faceVertexIndices, s, n);
            ReverseCorners(poly.fvNormals, s, n);
            ReverseCorners(poly.fvUvs, s, n);
        }
    };

    auto addPoly = [&](std::initializer_list<Point3f> pts, std::initializer_list<Normal3f> nrms,
                       std::initializer_list<Vec2f> uvs) {
        const uint32_t b = static_cast<uint32_t>(poly.positions.size());
        poly.positions.insert(poly.positions.end(), pts);
        if (pts.size() == 3u)
            pushFace({b, b + 1u, b + 2u}, nrms, uvs);
        else
            pushFace({b, b + 1u, b + 2u, b + 3u}, nrms, uvs);
    };

    if (pType == "Cube") {
        float sz = 2.0f;
        ReadAttr(prim, {"size"}, &sz);
        const float h = 0.5f * sz;
        const Vec3f faces[6][2] = {{{0, 0, 1}, {1, 0, 0}},  {{0, 0, -1}, {-1, 0, 0}},
                                   {{1, 0, 0}, {0, 0, -1}}, {{-1, 0, 0}, {0, 0, 1}},
                                   {{0, 1, 0}, {1, 0, 0}},  {{0, -1, 0}, {1, 0, 0}}};
        for (const auto& f : faces) {
            const Vec3f n = f[0], u = f[1], v = Cross(n, u);
            const Point3f c(n * h);
            const Normal3f nn(n);
            addPoly({c - u * h - v * h, c + u * h - v * h, c + u * h + v * h, c - u * h + v * h},
                    {nn, nn, nn, nn}, {{0, 0}, {1, 0}, {1, 1}, {0, 1}});
        }
    } else if (pType == "Sphere") {
        float r = 1.0f;
        ReadAttr(prim, {"radius"}, &r);
        constexpr int kSt = 16, kSl = 24;
        for (int iy = 0; iy <= kSt; ++iy) {
            const float phi = (static_cast<float>(iy) / kSt) * kPi;
            for (int ix = 0; ix <= kSl; ++ix) {
                const float th = (static_cast<float>(ix) / kSl) * 2.0f * kPi;
                poly.positions.emplace_back(r * std::sin(phi) * std::cos(th), r * std::cos(phi),
                                            r * std::sin(phi) * std::sin(th));
            }
        }
        const uint32_t st = static_cast<uint32_t>(kSl + 1);
        auto nAt = [&](uint32_t i) -> Normal3f {
            const Point3f& p = poly.positions[i];
            return Normalize(Normal3f(p.x, p.y, p.z));
        };
        for (int iy = 0; iy < kSt; ++iy) {
            const float v0 = 1.0f - static_cast<float>(iy) / kSt,
                        v1 = 1.0f - static_cast<float>(iy + 1) / kSt;
            for (int ix = 0; ix < kSl; ++ix) {
                const float u0 = static_cast<float>(ix) / kSl,
                            u1 = static_cast<float>(ix + 1) / kSl;
                const uint32_t a = static_cast<uint32_t>(iy) * st + static_cast<uint32_t>(ix),
                               b = a + 1u, c = a + st, d = c + 1u;
                if (iy > 0)
                    pushFace({a, b, c}, {nAt(a), nAt(b), nAt(c)}, {{u0, v0}, {u1, v0}, {u0, v1}});
                if (iy + 1 < kSt)
                    pushFace({b, d, c}, {nAt(b), nAt(d), nAt(c)}, {{u1, v0}, {u1, v1}, {u0, v1}});
            }
        }
    } else if (pType == "Cylinder" || pType == "Cone") {
        float r = 1.0f, h = 2.0f;
        std::string ax = "Z";
        ReadAttr(prim, {"radius"}, &r);
        ReadAttr(prim, {"height"}, &h);
        ReadAttr(prim, {"axis"}, &ax);
        const float hh = 0.5f * h;
        constexpr int kSegs = 24;
        const Point3f botC(AxisMap(ax, 0, 0, -hh)), topC(AxisMap(ax, 0, 0, hh));
        const Normal3f botN(AxisMap(ax, 0, 0, -1)), topN(AxisMap(ax, 0, 0, 1));
        for (int i = 0; i < kSegs; ++i) {
            const float u0 = static_cast<float>(i) / kSegs, u1 = static_cast<float>(i + 1) / kSegs;
            const float c0 = std::cos(u0 * 2.0f * kPi), s0 = std::sin(u0 * 2.0f * kPi),
                        c1 = std::cos(u1 * 2.0f * kPi), s1 = std::sin(u1 * 2.0f * kPi);
            const Point3f b0(AxisMap(ax, r * c0, r * s0, -hh)),
                b1(AxisMap(ax, r * c1, r * s1, -hh));
            addPoly({botC, b1, b0}, {botN, botN, botN}, {{0.5f, 0.5f}, {0.5f, 0.5f}, {0.5f, 0.5f}});
            if (pType == "Cylinder") {
                const Point3f t0(AxisMap(ax, r * c0, r * s0, hh)),
                    t1(AxisMap(ax, r * c1, r * s1, hh));
                addPoly({topC, t0, t1}, {topN, topN, topN},
                        {{0.5f, 0.5f}, {0.5f, 0.5f}, {0.5f, 0.5f}});
                const Normal3f n0(AxisMap(ax, c0, s0, 0)), n1(AxisMap(ax, c1, s1, 0));
                addPoly({b0, b1, t1, t0}, {n0, n1, n1, n0}, {{u0, 0}, {u1, 0}, {u1, 1}, {u0, 1}});
            } else {
                const Normal3f n0 = Normalize(Normal3f(AxisMap(ax, c0 * h, s0 * h, r))),
                               n1 = Normalize(Normal3f(AxisMap(ax, c1 * h, s1 * h, r)));
                addPoly({b0, b1, topC}, {n0, n1, Normalize(n0 + n1)}, {{0, 0}, {1, 0}, {0.5f, 1}});
            }
        }
    }
    return poly;
}

HostTriangleMesh BuildTriMeshFromPoly(const lusd::UsdPrim& prim, HostPolyMesh poly,
                                      const MaterialDisplacementDesc& disp, const fs::path& baseDir,
                                      SceneData* outScene) {
    std::string scheme = "none", bnd = "edgeAndCorner", fv = "cornersPlus1";
    float sl = 0.0f;
    ReadAttr(prim, {"subdivisionScheme"}, &scheme);
    ReadAttr(prim, {"interpolateBoundary"}, &bnd);
    ReadAttr(prim, {"faceVaryingLinearInterpolation"}, &fv);
    ReadAttr(prim, {"subdivLevels", "inputs:subdivLevels", "primvars:subdivLevels"}, &sl);
    scheme = ToLowerAscii(scheme);
    bnd = ToLowerAscii(bnd);
    fv = ToLowerAscii(fv);
    SubdivOptions opts;
    opts.scheme = scheme == "catmullclark" ? SubdivScheme::kCatmullClark
                  : scheme == "loop"       ? SubdivScheme::kLoop
                                           : SubdivScheme::kNone;
    opts.levels = static_cast<uint32_t>(std::max(0, static_cast<int>(std::lround(sl))));
    opts.boundaryRule = bnd == "none"       ? SubdivBoundaryRule::kNone
                        : bnd == "edgeonly" ? SubdivBoundaryRule::kEdgeOnly
                                            : SubdivBoundaryRule::kEdgeAndCorner;
    opts.fvRule = fv == "all"           ? FaceVaryingRule::kAll
                  : fv == "cornersonly" ? FaceVaryingRule::kCornersOnly
                  : fv == "boundaries"  ? FaceVaryingRule::kBoundaries
                  : fv == "none"        ? FaceVaryingRule::kNone
                                        : FaceVaryingRule::kCornersPlus1;
    opts.preserveHardEdges = true;
    if (opts.levels > 0u && opts.scheme != SubdivScheme::kNone) {
        poly = opts.scheme == SubdivScheme::kCatmullClark
                   ? SubdivideCatmullClarkPolyMesh(poly, opts)
                   : SubdivideLoopPolyMesh(poly, opts);
    }
    HostTriangleMesh mesh = TriangulatePolyMesh(poly, opts.preserveHardEdges);
    if (!disp.mapPath.empty()) {
        (void)ApplyDisplacementBinding(&mesh, disp, baseDir);
    } else if (disp.valid) {
        const uint32_t matId = mesh.shading.empty() ? 0u : mesh.shading[0].matId;
        DisplaceMeshProcedural(&mesh, *outScene, ToDisplacementOptions(disp, true), matId);
        for (auto& pb : outScene->proceduralBindings) {
            if (pb.matId == matId && pb.channelNode[static_cast<size_t>(Ch::kDisplacement)] >= 0)
                pb.displacementApplied = true;
        }
    }
    return mesh;
}

void AppendTriMesh(const HostTriangleMesh& src, HostTriangleMesh* dstMesh, SceneData* dstScene,
                   const UsdMaterialResolver* matRes) {
    if (src.geom.empty()) return;
    const size_t n = std::min(src.geom.size(), src.shading.size());
    const bool hasEx = (src.vertexExtra.size() >= n);
    auto copyEx = [&](size_t k, HostTriangleMesh* dst) {
        if (!hasEx && dst->vertexExtra.empty()) return;
        const TriVertexExtra ve = hasEx ? src.vertexExtra[k] : TriVertexExtra{};
        AppendTriangleVertexExtra(
            dst, (ve.extraFlags & kTriExtraTangents) != 0u, ve.tangent0, ve.tangent1, ve.tangent2,
            (ve.extraFlags & kTriExtraUv1) != 0u, ve.uv1_0, ve.uv1_1, ve.uv1_2,
            (ve.extraFlags & kTriExtraVcol) != 0u, ve.vcol0, ve.vcol1, ve.vcol2);
    };
    for (size_t k = 0u; k < n; ++k) {
        const TriGeom& tg = src.geom[k];
        const TriShading& ts = src.shading[k];
        if (dstScene != nullptr && matRes != nullptr) {
            const size_t prev = dstScene->mesh.geom.size();
            AddTriangle(*dstScene, tg.v0, tg.v1, tg.v2, ts.n0, ts.n1, ts.n2, ts.uv0, ts.uv1, ts.uv2,
                        ts.matId, matRes->GetInfoForId(ts.matId).emission);
            if (dstScene->mesh.geom.size() == prev + 1u) copyEx(k, &dstScene->mesh);
        } else if (dstMesh != nullptr) {
            Normal3f gn = ts.geomNormal;
            if (!ComputeTriangleGeomNormal(tg.v0, tg.v1, tg.v2, &gn)) continue;
            AppendMeshTriangle(dstMesh, tg.v0, tg.v1, tg.v2, ts.n0, ts.n1, ts.n2, ts.uv0, ts.uv1,
                               ts.uv2, ts.matId, ts.lightId, (tg.flags & kTriFlagAlphaMask) != 0u,
                               gn);
            copyEx(k, dstMesh);
        }
    }
}

void CollectSubtreeTimes(const lusd::UsdPrim& prim, std::vector<double>* out) {
    if (!prim.IsValid()) return;
    for (const std::string& pn : CollectPropNames(prim)) {
        if (const auto ts = prim.GetTimeSampleTimes(pn); !ts.empty())
            out->insert(out->end(), ts.begin(), ts.end());
    }
    for (const lusd::UsdPrim& c : prim.GetChildren())
        CollectSubtreeTimes(c, out);
}

bool PrimHasXformMotion(const lusd::Stage& stage, const lusd::UsdPrim& prim) {
    for (std::string p = prim.GetPath().prim_path().str(); !p.empty() && p != "/";
         p = ParentPrimPath(p)) {
        if (const lusd::UsdPrim cur = stage.GetPrimAtPath(p); cur.IsValid()) {
            for (const std::string& pn : CollectPropNames(cur)) {
                if (pn.rfind("xformOp:", 0) == 0 && cur.GetTimeSampleTimes(pn).size() >= 2u)
                    return true;
            }
        }
    }
    return false;
}

bool PrimHasSamples(const lusd::UsdPrim& prim, Names names) {
    for (const char* n : names) {
        if (prim.GetTimeSampleTimes(n).size() >= 2u) return true;
    }
    return false;
}

struct StageMotionTiming {
    bool hasMotion = false;
    double tStart = 0.0, tEnd = 1.0, evalStaticTime = kDefaultT;
    size_t keyCount = 1u;
};

StageMotionTiming AnalyzeStageMotion(const lusd::Stage& stage) {
    StageMotionTiming info{};
    std::vector<double> ts;
    for (const lusd::UsdPrim& rp : stage.GetRootPrims())
        CollectSubtreeTimes(rp, &ts);
    std::sort(ts.begin(), ts.end());
    ts.erase(std::unique(ts.begin(), ts.end(),
                         [](double a, double b) { return std::fabs(a - b) < 1e-6; }),
             ts.end());
    const lusd::StageMeta& sm = stage.GetMeta();
    const bool hasMeta =
        sm.startTimeCode_set && sm.endTimeCode_set && sm.endTimeCode > sm.startTimeCode + 1e-6;
    if (ts.size() >= 2u) {
        info.hasMotion = true;
        info.tStart = info.evalStaticTime = hasMeta ? sm.startTimeCode : ts.front();
        info.tEnd = hasMeta ? sm.endTimeCode : ts.back();
        const size_t inR = static_cast<size_t>(std::count_if(ts.begin(), ts.end(), [&](double t) {
            return t >= info.tStart - 1e-5 && t <= info.tEnd + 1e-5;
        }));
        info.keyCount = std::clamp<size_t>(inR, 2u, 17u);
    } else if (!ts.empty() || sm.startTimeCode_set) {
        info.evalStaticTime = !ts.empty() ? ts[0] : sm.startTimeCode;
    }
    return info;
}

double LerpTime(double t0, double t1, size_t i, size_t n) {
    return n <= 1u ? t0 : (t0 + (t1 - t0) * (static_cast<double>(i) / (n - 1u)));
}

void ExtractCamPose(const Mat4f& m, Point3f* pos, Point3f* lookAt, Vec3f* up) {
    *pos = m.TransformPoint(Point3f(0.0f));
    *lookAt = *pos + SafeNormalize(m.TransformVector(Vec3f(0, 0, -1)), Vec3f(0, 0, -1));
    *up = SafeNormalize(m.TransformVector(Vec3f(0, 1, 0)));
}

bool IsGeomType(const std::string& t) {
    return t == "Mesh" || t == "Sphere" || t == "Cube" || t == "Cylinder" || t == "Cone";
}

class UsdStageImporter {
public:
    UsdStageImporter(const lusd::Stage& stage, const std::string& rootFile, const fs::path& baseDir,
                     SceneData* outScene)
        : stage_(stage), baseDir_(baseDir), outScene_(outScene),
          assets_(rootFile, baseDir,
                  stage.GetRootLayer() ? stage.GetRootLayer()->source_asset_anchor_id() : 0u),
          defaultMatId_(
              outScene->AddMaterial(MakePrincipledMaterial(Vec3f(0.65f), 0.0f, 0.4f, 1.5f))),
          matRes_(stage_, assets_, tc_, outScene_, defaultMatId_) {
        const lusd::StageMeta& sm = stage_.GetMeta();
        if (sm.metersPerUnit_set && sm.metersPerUnit > 0.0)
            unitScale_ = static_cast<float>(sm.metersPerUnit);
        rootXform_ = ((sm.upAxis_set && ToLowerAscii(sm.upAxis) == "z")
                          ? Mat4f::Rotate(-90.0f, Vec3f(1, 0, 0))
                          : Mat4f::Identity()) *
                     Mat4f::Scale(Vec3f(unitScale_));
        timing_ = AnalyzeStageMotion(stage_);
        if (timing_.hasMotion) {
            outScene_->motionTimeStart = static_cast<float>(timing_.tStart);
            outScene_->motionTimeEnd = static_cast<float>(timing_.tEnd);
        }
    }

    bool Import() {
        for (const lusd::UsdPrim& rp : stage_.GetRootPrims())
            TraversePrim(rp, true);
        FinalizeMotion();
        RefreshSceneAreaLights(outScene_);
        return outScene_->HasRenderableContent();
    }

private:
    bool IsVisible(const lusd::UsdPrim& p, bool parentVis) const {
        if (!parentVis || !p.IsActive() || p.IsAbstract()) return false;
        std::string vis = "inherited";
        return !ReadAttr(p, {"visibility"}, &vis, timing_.evalStaticTime) ||
               ToLowerAscii(vis) != "invisible";
    }

    Mat4f WorldXform(const lusd::UsdPrim& p, double t) const {
        return rootXform_ * ExtractWorldXform(stage_, p, t);
    }

    bool BuildLocalGeom(const lusd::UsdPrim& p, const std::string& pType, double t,
                        HostTriangleMesh* outLocal) {
        bool ds = false;
        std::string orient = "rightHanded";
        ReadAttr(p, {"doubleSided"}, &ds);
        ReadAttr(p, {"orientation"}, &orient);
        const bool isLH = ToLowerAscii(orient) == "lefthanded";
        const UsdMatInfo& mat = matRes_.ResolveForPrim(p, ds);
        HostPolyMesh poly;
        MaterialDisplacementDesc disp = mat.disp;
        if (pType == "Mesh") {
            if (!ExtractMeshPolyAndMat(p, t, matRes_, mat, ds, isLH, &poly, &disp)) return false;
        } else if (poly = BuildPrimGeometryPoly(p, pType, mat.matId, isLH);
                   poly.faceVertexCounts.empty()) {
            return false;
        }
        *outLocal = BuildTriMeshFromPoly(p, std::move(poly), disp, baseDir_, outScene_);
        return !outLocal->geom.empty();
    }

    void TraversePrim(const lusd::UsdPrim& prim, bool parentVis) {
        if (!prim.IsValid() || !IsVisible(prim, parentVis)) return;
        const std::string& t = prim.GetTypeName();
        if (t == "PointInstancer") return ImportPointInstancer(prim);
        if (IsGeomType(t))
            ImportGeomPrim(prim, t);
        else if (t == "SphereLight" || t == "DiskLight" || t == "RectLight" ||
                 t == "DistantLight" || t == "DomeLight" || t == "PortalLight")
            ImportLight(prim, t);
        else if (t == "Camera")
            ImportCamera(prim);
        else if (t == "Volume")
            ImportVolume(prim);
        for (const lusd::UsdPrim& ch : prim.GetChildren())
            TraversePrim(ch, true);
    }

    void ImportGeomPrim(const lusd::UsdPrim& prim, const std::string& pType) {
        const bool hasDeform =
            timing_.hasMotion && pType == "Mesh" && PrimHasSamples(prim, {"points", "normals"});
        const bool isAnim = hasDeform || (timing_.hasMotion && PrimHasXformMotion(stage_, prim));
        const double t0 = isAnim ? timing_.tStart : timing_.evalStaticTime;
        HostTriangleMesh local0;
        if (!BuildLocalGeom(prim, pType, t0, &local0)) return;
        HostTriangleMesh tri0 = local0;
        TransformTriangleMeshInPlace(&tri0, WorldXform(prim, t0));
        if (tri0.geom.empty()) return;

        const size_t triStart = outScene_->mesh.geom.size();
        AppendTriMesh(tri0, nullptr, outScene_, &matRes_);
        const size_t emitted = outScene_->mesh.geom.size() - triStart;
        if (emitted == 0u || !isAnim) return;

        std::vector<HostTriangleMesh> keys(timing_.keyCount);
        keys[0] = std::move(tri0);
        bool stable = keys[0].geom.size() == emitted;
        for (size_t k = 1u; k < timing_.keyCount && stable; ++k) {
            const double tk = LerpTime(timing_.tStart, timing_.tEnd, k, timing_.keyCount);
            stable = !hasDeform ||
                     (BuildLocalGeom(prim, pType, tk, &keys[k]) && keys[k].geom.size() == emitted);
            if (!hasDeform) keys[k] = local0;
            if (stable) TransformTriangleMeshInPlace(&keys[k], WorldXform(prim, tk));
        }
        if (!stable || keys.size() < 2u) return;

        AnimMeshRec rec{triStart, keys.size(), std::vector<std::vector<Point3f>>(keys.size()),
                        std::vector<std::vector<Normal3f>>(keys.size())};
        for (size_t k = 0u; k < keys.size(); ++k) {
            rec.keyV[k].reserve(emitted * 3u);
            rec.keyN[k].reserve(emitted * 3u);
            for (size_t i = 0u; i < emitted; ++i) {
                const auto& tg = keys[k].geom[i];
                const auto& ts = keys[k].shading[i];
                rec.keyV[k].insert(rec.keyV[k].end(), {tg.v0, tg.v1, tg.v2});
                rec.keyN[k].insert(rec.keyN[k].end(), {ts.n0, ts.n1, ts.n2});
            }
        }
        animMeshRecs_.push_back(std::move(rec));
    }

    uint32_t BuildProtoBlas(const lusd::UsdPrim& protoRoot) {
        if (!protoRoot.IsValid()) return UINT32_MAX;
        const std::string pPath = protoRoot.GetPath().prim_path().str();
        if (auto it = protoBlas_.find(pPath); it != protoBlas_.end()) return it->second;
        HostTriangleMesh blas;
        std::function<void(const lusd::UsdPrim&, const Mat4f&, bool)> walk =
            [&](const lusd::UsdPrim& cur, const Mat4f& par, bool isRoot) {
                if (!cur.IsValid() || !cur.IsActive() || cur.IsAbstract()) return;
                if (!isRoot && !IsVisible(cur, true)) return;
                const Mat4f loc = ExtractLocalXform(cur, timing_.evalStaticTime);
                const Mat4f acc = (isRoot || lusd::HasResetXformStack(cur)) ? loc : (par * loc);
                if (const std::string& ct = cur.GetTypeName(); IsGeomType(ct)) {
                    if (HostTriangleMesh pc; BuildLocalGeom(cur, ct, timing_.evalStaticTime, &pc)) {
                        TransformTriangleMeshInPlace(&pc, acc);
                        AppendTriMesh(pc, &blas, nullptr, nullptr);
                    }
                }
                for (const lusd::UsdPrim& ch : cur.GetChildren())
                    walk(ch, acc, false);
            };
        walk(protoRoot, Mat4f::Identity(), true);
        if (blas.geom.empty()) return UINT32_MAX;
        const uint32_t idx = static_cast<uint32_t>(outScene_->blasMeshes.size());
        outScene_->blasMeshes.push_back(std::move(blas));
        return protoBlas_[pPath] = idx;
    }

    void ImportPointInstancer(const lusd::UsdPrim& prim) {
        lusd::UsdGeomPointInstancer inst(prim);
        std::vector<lusd::Path> protos = inst.GetPrototypes();
        if (protos.empty()) prim.GetForwardedRelationshipTargets("prototypes", &protos);
        if (protos.empty()) return;

        std::vector<uint32_t> protoIds(protos.size(), UINT32_MAX);
        for (size_t i = 0u; i < protos.size(); ++i) {
            lusd::UsdPrim pp = stage_.GetPrimAtPath(
                ResolvePrimPath(protos[i].prim_path().str(), prim.GetPath().prim_path().str()));
            if (!pp.IsValid()) pp = stage_.GetPrimAtPath(protos[i].str());
            protoIds[i] = BuildProtoBlas(pp);
        }

        const bool hasAnim =
            timing_.hasMotion &&
            (PrimHasXformMotion(stage_, prim) ||
             PrimHasSamples(prim, {"positions", "orientations", "scales", "protoIndices"}));
        auto evalAt = [&](double t, std::vector<uint32_t>* outB, std::vector<Mat4f>* outW) {
            outB->clear();
            outW->clear();
            const std::vector<int32_t> pIdxs = inst.GetProtoIndices(t);
            if (pIdxs.empty()) return;
            std::vector<float> posF, oriF, sclF;
            ReadFloatArray(prim, "positions", &posF, t);
            ReadFloatArray(prim, "orientations", &oriF, t);
            ReadFloatArray(prim, "scales", &sclF, t);
            const std::vector<bool> mask = inst.ComputeMaskAtTime(t);
            const Mat4f iWorld = WorldXform(prim, t);
            for (size_t i = 0u; i < pIdxs.size(); ++i) {
                if ((i < mask.size() && !mask[i]) || pIdxs[i] < 0 ||
                    static_cast<size_t>(pIdxs[i]) >= protoIds.size()) {
                    continue;
                }
                const uint32_t bid = protoIds[static_cast<size_t>(pIdxs[i])];
                if (bid == UINT32_MAX) continue;
                const Vec3f tr = i * 3u + 2u < posF.size()
                                     ? Vec3f(posF[i * 3u], posF[i * 3u + 1u], posF[i * 3u + 2u])
                                     : Vec3f(0);
                const Quaternion q = i * 4u + 3u < oriF.size()
                                         ? Quaternion{oriF[i * 4u + 1u], oriF[i * 4u + 2u],
                                                      oriF[i * 4u + 3u], oriF[i * 4u]}
                                         : Quaternion{0, 0, 0, 1};
                const Vec3f sc = i * 3u + 2u < sclF.size()
                                     ? Vec3f(sclF[i * 3u], sclF[i * 3u + 1u], sclF[i * 3u + 2u])
                                     : Vec3f(1);
                outB->push_back(bid);
                outW->push_back(iWorld * Mat4f::FromTRS(tr, q, sc));
            }
        };

        std::vector<uint32_t> blas0;
        std::vector<Mat4f> world0;
        evalAt(hasAnim ? timing_.tStart : timing_.evalStaticTime, &blas0, &world0);
        if (blas0.empty()) return;

        const size_t instStart = outScene_->instances.size();
        outScene_->instances.reserve(instStart + blas0.size());
        for (size_t i = 0u; i < blas0.size(); ++i) {
            HostInstanceDesc d{};
            d.blasIdx = blas0[i];
            d.objToWorld = world0[i];
            outScene_->instances.push_back(d);
        }
        if (!hasAnim) return;
        AnimInstRec rec{instStart, blas0.size(), std::vector<std::vector<Mat4f>>(timing_.keyCount)};
        rec.keyMats[0] = std::move(world0);
        bool ok = true;
        for (size_t k = 1u; k < timing_.keyCount && ok; ++k) {
            std::vector<uint32_t> tmpB;
            evalAt(LerpTime(timing_.tStart, timing_.tEnd, k, timing_.keyCount), &tmpB,
                   &rec.keyMats[k]);
            ok = rec.keyMats[k].size() == rec.instCount;
        }
        if (ok && rec.keyMats.size() >= 2u) animInstRecs_.push_back(std::move(rec));
    }

    void ImportLight(const lusd::UsdPrim& prim, const std::string& pType) {
        const double t = timing_.evalStaticTime;
        const Mat4f xf = WorldXform(prim, t);
        auto read = [&](const char* bare, auto* out) {
            const std::string in = std::string("inputs:") + bare;
            return ReadAttr(prim, {in.c_str(), bare}, out, t);
        };

        float intensity = 1.0f, exposure = 0.0f, colorTemp = 6500.0f;
        Vec3f color(1.0f);
        bool enableTemp = false, normPow = false;
        std::string texFile;
        read("intensity", &intensity);
        read("exposure", &exposure);
        read("color", &color);
        read("enableColorTemperature", &enableTemp);
        read("colorTemperature", &colorTemp);
        read("normalize", &normPow);
        read("texture:file", &texFile);
        if (enableTemp) {
            const Vec3f raw = BlackbodyPlanckRGB(Clamp(colorTemp, 1000.0f, 15000.0f));
            color = color * Max(Vec3f(0), raw / std::max(1e-8f, Luminance(raw)));
        }
        const Vec3f baseP = color * intensity * std::exp2(exposure);
        const Vec3f wDir = SafeNormalize(xf.TransformVector(Vec3f(0, 0, -1)), Vec3f(0, 0, -1));
        const Vec3f wEu = SafeNormalize(xf.TransformVector(Vec3f(1, 0, 0)), Vec3f(1, 0, 0));

        if (pType == "DomeLight") {
            HostInfiniteLight il;
            il.intensity = 1.0f;
            il.tint = baseP;
            const Vec3f c[3] = {wEu, SafeNormalize(xf.TransformVector(Vec3f(0, 1, 0))),
                                SafeNormalize(xf.TransformVector(Vec3f(0, 0, 1)), Vec3f(0, 0, 1))};
            il.lightToWorld = Mat4f::Identity();
            for (int col = 0; col < 3; ++col) {
                il.lightToWorld(0, col) = c[col].x;
                il.lightToWorld(1, col) = c[col].y;
                il.lightToWorld(2, col) = c[col].z;
            }
            il.hasMatrix = true;
            if (!assets_.WithAssetFile(
                    prim, texFile, [&](const std::string& p, const std::string& n) {
                        return LoadEnvMapFromFile(p, &il.envMap) && (il.envMapPath = n, true);
                    })) {
                il.envMap.width = 4u;
                il.envMap.height = 2u;
                il.envMap.rgbaFloat.assign(32ull, 1.0f);
            }
            outScene_->infiniteLights.push_back(std::move(il));
            return;
        }

        GpuPunctualLight pl{};
        pl.direction = wDir;
        pl.edgeU = wEu;
        if (pType == "PortalLight" || pType == "RectLight") {
            float w = 1.0f, h = 1.0f;
            read("width", &w);
            read("height", &h);
            const Vec3f eU = xf.TransformVector(Vec3f(w, 0, 0)),
                        eV = xf.TransformVector(Vec3f(0, h, 0));
            const Point3f v0 = xf.TransformPoint(Point3f(0)) - 0.5f * eU - 0.5f * eV;
            if (pType == "PortalLight") {
                if (const auto p = MakePortalLight(v0, v0 + eU, v0 + eU + eV, v0 + eV);
                    p.area > 1e-8f) {
                    outScene_->portals.push_back(p);
                }
                return;
            }
            pl.type = static_cast<uint32_t>(PunctualLightType::kQuad);
            pl.position = v0;
            pl.edgeU = eU;
            pl.edgeV = eV;
            pl.colorIntensity = normPow ? (baseP / std::max(1e-6f, Length(Cross(eU, eV)))) : baseP;
            if (const int32_t tid = assets_.LoadTexture(
                    tc_, prim, texFile, true, &outScene_->textures, TextureWrap::kClamp,
                    TextureWrap::kClamp, TextureFilter::kLinear, TextureMipMode::kStandard);
                tid >= 0) {
                pl.SetProfileTexId(tid);
            }
        } else if (pType == "DistantLight") {
            float angleDeg = 0.53f;
            read("angle", &angleDeg);
            const float halfRad = Radians(0.5f * Clamp(angleDeg, 0.0f, 180.0f));
            pl.type = static_cast<uint32_t>(PunctualLightType::kDirectional);
            pl.colorIntensity = baseP;
            pl.radius = halfRad;
            pl.cosOuter = pl.cosInner = std::cos(halfRad);
        } else {
            const bool isDisk = pType == "DiskLight";
            float radius = 0.5f, cone = 90.0f, soft = 0.0f, focus = 0.0f, gAsp = 1.0f, gRoll = 0.0f;
            bool ptLight = false, iesNorm = false;
            std::string iesFile, goboFile;
            read("radius", &radius);
            if (!isDisk) read("treatAsPoint", &ptLight);
            const bool hasCone = read("shaping:cone:angle", &cone);
            read("shaping:cone:softness", &soft);
            const bool hasFocus = read("shaping:focus", &focus);
            read("shaping:ies:file", &iesFile);
            read("shaping:ies:normalize", &iesNorm);
            read("shaping:gobo:file", &goboFile);
            const bool hasGAsp = read("shaping:gobo:aspect", &gAsp);
            read("shaping:gobo:roll", &gRoll);

            const float lx = Length(xf.TransformVector(Vec3f(1, 0, 0))),
                        ly = Length(xf.TransformVector(Vec3f(0, 1, 0))),
                        lz = Length(xf.TransformVector(Vec3f(0, 0, 1)));
            pl.position = xf.TransformPoint(Point3f(0));
            pl.type = static_cast<uint32_t>(
                isDisk ? PunctualLightType::kDisk
                       : (ptLight ? PunctualLightType::kPoint : PunctualLightType::kSphere));
            pl.radius = std::max(0.01f, radius * (isDisk ? std::sqrt(std::max(1e-12f, lx * ly))
                                                         : std::max({lx, ly, lz, 1e-6f})));
            const float area = std::max(1e-6f, (isDisk ? kPi : 4.0f * kPi) * pl.radius * pl.radius);
            pl.colorIntensity = (normPow && (isDisk || !ptLight)) ? (baseP / area) : baseP;
            if (hasCone) {
                const float outer = Clamp(cone, 0.0f, 180.0f);
                pl.cosOuter = std::cos(Radians(outer));
                pl.cosInner = std::cos(Radians(outer * (1.0f - Clamp(soft, 0.0f, 1.0f))));
                if (!isDisk) pl.type = static_cast<uint32_t>(PunctualLightType::kSpot);
            } else if (hasFocus && focus > 0.0f && isDisk) {
                const float fd = Clamp(90.0f / std::sqrt(1.0f + focus), 5.0f, 89.0f);
                pl.cosOuter = std::cos(Radians(fd));
                pl.cosInner = std::cos(Radians(0.5f * fd));
            }
            const std::string goboRel = !goboFile.empty() ? goboFile : (hasCone ? texFile : "");
            if (!iesFile.empty()) {
                assets_.WithAssetFile(prim, iesFile, [&](const std::string& p, const std::string&) {
                    return AttachIESProfileToLight(outScene_, &pl, p, baseDir_.string(), 0.0f,
                                                   iesNorm);
                });
            } else if (!goboRel.empty()) {
                assets_.WithAssetFile(prim, goboRel, [&](const std::string& p, const std::string&) {
                    return AttachGoboTextureToLight(
                        outScene_, &pl, p, hasGAsp ? std::optional<float>(gAsp) : std::nullopt,
                        gRoll, !hasCone, 90.0f);
                });
            }
        }
        outScene_->punctualLights.push_back(pl);
    }

    void ImportCamera(const lusd::UsdPrim& prim) {
        const bool hasAnim = timing_.hasMotion && (PrimHasXformMotion(stage_, prim) ||
                                                   PrimHasSamples(prim, {"focalLength"}));
        const double evalT = hasAnim ? timing_.tStart : timing_.evalStaticTime;
        lusd::CameraData cd{};
        lusd::GetCameraData(stage_, prim, &cd, evalT);

        CameraParams cam;
        ExtractCamPose(WorldXform(prim, evalT), &cam.position, &cam.lookAt, &cam.up);
        const float ha = std::max(1e-4f, cd.horizontal_aperture),
                    va = std::max(1e-4f, cd.vertical_aperture),
                    fl = std::max(1.0f, cd.focal_length);
        cam.focalLengthMm = fl;
        cam.sensorWidthMm = ha;
        cam.vfovDeg = (2.0f * std::atan((0.5f * va) / fl)) * (180.0f / kPi);
        cam.focalDistance = cd.focus_distance > 0.0f ? cd.focus_distance * unitScale_ : 1e6f;
        if (cd.f_stop > 0.0f) cam.lensRadius = (fl * 0.001f) / (2.0f * cd.f_stop);

        if (cd.projection == lusd::CameraProjection::Orthographic) {
            cam.type = CameraType::kOrthographic;
            const float os = 0.1f * unitScale_, hw = 0.5f * ha * os, hh = 0.5f * va * os;
            const float ox = cd.horizontal_aperture_offset * os,
                        oy = cd.vertical_aperture_offset * os;
            cam.screenWindow[0] = ox - hw;
            cam.screenWindow[1] = ox + hw;
            cam.screenWindow[2] = oy - hh;
            cam.screenWindow[3] = oy + hh;
            cam.hasScreenWindow = true;
        } else {
            cam.type = CameraType::kPerspective;
            if (std::fabs(cd.horizontal_aperture_offset) > 1e-6f ||
                std::fabs(cd.vertical_aperture_offset) > 1e-6f) {
                cam.shiftX = (2.0f * cd.horizontal_aperture_offset) / va;
                cam.shiftY = (2.0f * cd.vertical_aperture_offset) / va;
            }
        }
        if (HasAttrName(prim, "clippingRange")) {
            cam.clipNear = std::max(0.0f, cd.clipping_near * unitScale_);
            cam.clipFar = std::max(0.0f, cd.clipping_far * unitScale_);
        }

        float shO = 0.0f, shC = 0.0f;
        const bool hasO = ReadAttr(prim, {"shutter:open"}, &shO),
                   hasC = ReadAttr(prim, {"shutter:close"}, &shC);
        if (hasO || hasC) {
            cam.shutterOpen = shO;
            cam.shutterClose = hasC ? shC : shO;
        } else if (hasAnim) {
            cam.shutterOpen = static_cast<float>(timing_.tStart);
            cam.shutterClose = static_cast<float>(timing_.tEnd);
        }
        if (hasAnim && timing_.keyCount >= 2u) {
            const bool useSh = cam.shutterClose > cam.shutterOpen;
            const bool inRng = (hasO || hasC) && useSh &&
                               cam.shutterOpen >= timing_.tStart - 1e-4 &&
                               cam.shutterClose <= timing_.tEnd + 1e-4;
            const double u0 = inRng ? cam.shutterOpen : timing_.tStart,
                         u1 = inRng ? cam.shutterClose : timing_.tEnd;
            const double k0 = useSh ? cam.shutterOpen : u0, k1 = useSh ? cam.shutterClose : u1;
            cam.motionKeyframes.resize(timing_.keyCount);
            for (size_t k = 0u; k < timing_.keyCount; ++k) {
                auto& kf = cam.motionKeyframes[k];
                kf.time = static_cast<float>(LerpTime(k0, k1, k, timing_.keyCount));
                ExtractCamPose(WorldXform(prim, LerpTime(u0, u1, k, timing_.keyCount)),
                               &kf.position, &kf.lookAt, &kf.up);
            }
        }
        outScene_->cameras.push_back(NamedCamera{prim.GetName(), std::move(cam)});
    }

    void ImportVolume(const lusd::UsdPrim& prim) {
        std::string vdbRel;
        lusd::UsdPrim vdbPrim = prim;
        ReadAttr(prim, {"filePath"}, &vdbRel, timing_.evalStaticTime);
        for (const lusd::UsdPrim& ch : prim.GetChildren()) {
            std::string cFile, fName;
            if (!ch.IsActive() || ch.GetTypeName() != "OpenVDBAsset" ||
                !ReadAttr(ch, {"filePath"}, &cFile, timing_.evalStaticTime) || cFile.empty()) {
                continue;
            }
            ReadAttr(ch, {"fieldName"}, &fName);
            if (vdbRel.empty() || fName == "density" || fName.empty()) {
                vdbRel = std::move(cFile);
                vdbPrim = ch;
                if (fName == "density" || fName.empty()) break;
            }
        }
        HostVolumeGrid vol;
        if (!assets_.WithAssetFile(vdbPrim, vdbRel, [&](const std::string& p, const std::string&) {
                return LoadVolumeFile(p, &vol) ||
                       LoadVolumeGridRelativeOrRaw(vdbRel, baseDir_, &vol);
            })) {
            return;
        }
        GpuMedium med{};
        med.sigmaA = Vec3f(0.05f);
        med.sigmaS = Vec3f(1.0f);
        med.densityScale = 1.0f;
        ReadAttr(prim, {"inputs:absorption", "absorption"}, &med.sigmaA);
        ReadAttr(prim, {"inputs:scattering", "scattering"}, &med.sigmaS);
        ReadAttr(prim, {"inputs:anisotropy", "anisotropy"}, &med.g);
        ReadAttr(prim, {"inputs:densityScale", "densityScale"}, &med.densityScale);
        (void)RegisterHeterogeneousVolumeMedium(outScene_, std::move(vol), med,
                                                WorldXform(prim, timing_.evalStaticTime));
    }

    void FinalizeMotion() {
        if (!animMeshRecs_.empty() && !outScene_->mesh.geom.empty()) {
            const size_t nTris = outScene_->mesh.geom.size();
            size_t maxK = 2u;
            for (const AnimMeshRec& r : animMeshRecs_)
                maxK = std::max(maxK, r.keyCount);
            std::vector<Point3f> baseV;
            std::vector<Normal3f> baseN;
            baseV.reserve(nTris * 3u);
            baseN.reserve(nTris * 3u);
            for (size_t i = 0u; i < nTris; ++i) {
                const auto& tg = outScene_->mesh.geom[i];
                const auto& ts = outScene_->mesh.shading[i];
                baseV.insert(baseV.end(), {tg.v0, tg.v1, tg.v2});
                baseN.insert(baseN.end(), {ts.n0, ts.n1, ts.n2});
            }
            outScene_->triKeyVerts.assign(maxK, baseV);
            outScene_->triKeyNormals.assign(maxK, baseN);
            for (const AnimMeshRec& r : animMeshRecs_) {
                const auto off = static_cast<std::ptrdiff_t>(r.triStart * 3u);
                for (size_t k = 0u, uK = std::min(maxK, r.keyCount); k < uK; ++k) {
                    std::copy(r.keyV[k].begin(), r.keyV[k].end(),
                              outScene_->triKeyVerts[k].begin() + off);
                    std::copy(r.keyN[k].begin(), r.keyN[k].end(),
                              outScene_->triKeyNormals[k].begin() + off);
                }
            }
            outScene_->triMotion.assign(nTris, TriGeomMotion{});
            outScene_->triNormalMotion.assign(nTris, TriNormalMotion{});
            const auto &vS = outScene_->triKeyVerts.front(), &vE = outScene_->triKeyVerts.back();
            const auto &nS = outScene_->triKeyNormals.front(),
                       &nE = outScene_->triKeyNormals.back();
            for (size_t i = 0u; i < nTris; ++i) {
                auto& tm = outScene_->triMotion[i];
                auto& nm = outScene_->triNormalMotion[i];
                tm.dv0 = vE[i * 3u] - vS[i * 3u];
                tm.dv1 = vE[i * 3u + 1u] - vS[i * 3u + 1u];
                tm.dv2 = vE[i * 3u + 2u] - vS[i * 3u + 2u];
                nm.dn0 = nE[i * 3u] - nS[i * 3u];
                nm.dn1 = nE[i * 3u + 1u] - nS[i * 3u + 1u];
                nm.dn2 = nE[i * 3u + 2u] - nS[i * 3u + 2u];
            }
        }
        if (!animInstRecs_.empty() && !outScene_->instances.empty()) {
            size_t maxK = 2u;
            for (const AnimInstRec& r : animInstRecs_)
                maxK = std::max(maxK, r.keyMats.size());
            std::vector<Mat4f> baseM;
            baseM.reserve(outScene_->instances.size());
            for (const HostInstanceDesc& d : outScene_->instances)
                baseM.push_back(d.objToWorld);
            outScene_->instanceKeyTransforms.assign(maxK, baseM);
            for (const AnimInstRec& r : animInstRecs_) {
                for (size_t k = 0u, uK = std::min(maxK, r.keyMats.size()); k < uK; ++k) {
                    std::copy(r.keyMats[k].begin(), r.keyMats[k].end(),
                              outScene_->instanceKeyTransforms[k].begin() +
                                  static_cast<std::ptrdiff_t>(r.instStart));
                }
            }
        }
    }

    struct AnimMeshRec {
        size_t triStart = 0u, keyCount = 0u;
        std::vector<std::vector<Point3f>> keyV;
        std::vector<std::vector<Normal3f>> keyN;
    };
    struct AnimInstRec {
        size_t instStart = 0u, instCount = 0u;
        std::vector<std::vector<Mat4f>> keyMats;
    };

    const lusd::Stage& stage_;
    fs::path baseDir_;
    SceneData* outScene_ = nullptr;
    SceneTextureCache tc_;
    UsdAssetStore assets_;
    uint32_t defaultMatId_ = 0u;
    UsdMaterialResolver matRes_;
    float unitScale_ = 1.0f;
    Mat4f rootXform_ = Mat4f::Identity();
    StageMotionTiming timing_{};
    std::unordered_map<std::string, uint32_t> protoBlas_;
    std::vector<AnimMeshRec> animMeshRecs_;
    std::vector<AnimInstRec> animInstRecs_;
};

bool LoadUsdStage(const std::string& path, const std::string* mem, const std::string& baseDir,
                  SceneData* outScene) {
    lusd::LoadUSDOptions lo;
    lo.input_policy = lusd::InputPolicy::Trusted;
    lusd::pcp::CompositionOptions co;
    co.load_payloads = co.detect_instances = true;
    lusd::Stage stage;
    std::string warn, err;
    if (mem != nullptr) {
        if (!lusd::LoadUSDFromMemory(reinterpret_cast<const uint8_t*>(mem->data()), mem->size(),
                                     &stage, lo, &warn, &err)) {
            std::fprintf(stderr, "[USDLoader] Failed to parse USD memory buffer: %s\n",
                         err.c_str());
            return false;
        }
        const fs::path bDir = baseDir.empty() ? fs::path() : fs::path(baseDir);
        const std::string anchor = baseDir.empty() ? "" : (bDir / "_memory_root.usda").string();
        if (lusd::StageNeedsComposition(stage)) {
            lusd::AssetResolver resolver;
            if (!baseDir.empty()) {
                resolver.SetWorkingDirectory(baseDir);
                resolver.AddSearchPath(baseDir);
            }
            if (!lusd::ComposeLoadedStage(&stage, resolver, anchor, lo, &warn, &err, &co)) {
                std::fprintf(stderr, "[USDLoader] Composition failed for USD string: %s\n",
                             err.c_str());
                return false;
            }
        }
        return UsdStageImporter(stage, anchor, bDir, outScene).Import();
    }
    if (!lusd::LoadUSDComposed(path, &stage, lo, &warn, &err, &co)) {
        std::fprintf(stderr, "[USDLoader] Failed to load %s: %s\n", path.c_str(), err.c_str());
        return false;
    }
    return UsdStageImporter(stage, path, fs::path(path).parent_path(), outScene).Import();
}

} // namespace

bool LoadUsdFromString(const std::string& content, const std::string& baseDir,
                       SceneData* outScene) {
    return outScene != nullptr && !content.empty() && LoadUsdStage("", &content, baseDir, outScene);
}

bool LoadUsdScene(const std::string& path, SceneData* outScene) {
    return outScene != nullptr && !path.empty() && LoadUsdStage(path, nullptr, "", outScene);
}

} // namespace pbrt
