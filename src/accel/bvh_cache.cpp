#include "accel/bvh_cache.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace pbrt {

namespace {

constexpr std::array<char, 8> kCacheMagic = {'P', 'B', 'R', 'T', 'B', 'V', 'H', '5'};
constexpr uint32_t kCacheVersion = 1u;

uint64_t Fnv1aBytes(uint64_t h, const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

template <typename T> uint64_t Fnv1aVal(uint64_t h, const T& v) {
    return Fnv1aBytes(h, &v, sizeof(T));
}

uint64_t HashMesh(uint64_t h, const HostTriangleMesh& mesh) {
    const uint64_t n = mesh.geom.size();
    h = Fnv1aVal(h, n);
    if (n == 0) return h;
    const size_t stride = std::max<size_t>(1, n / 4096u);
    for (size_t i = 0; i < n; i += stride) {
        const TriGeom& tg = mesh.geom[i];
        h = Fnv1aVal(h, tg.v0);
        h = Fnv1aVal(h, tg.v1);
        h = Fnv1aVal(h, tg.v2);
        h = Fnv1aVal(h, tg.flags);
        if (i < mesh.shading.size()) {
            h = Fnv1aVal(h, mesh.shading[i].matId);
            h = Fnv1aVal(h, mesh.shading[i].lightId);
        }
    }
    return h;
}

struct CacheHeader {
    char magic[8]{};
    uint32_t version = 0;
    uint32_t isTwoLevel = 0;
    uint64_t fingerprint = 0;

    uint32_t tlasNodeCount = 0;
    uint32_t instanceCount = 0;
    uint32_t blasNodeCount = 0;
    uint32_t triCount = 0;
    uint32_t lightNodeCount = 0;
    uint32_t lightCount = 0;

    uint32_t statsNodeCount = 0;
    uint32_t statsTriCount = 0;
    uint32_t statsLeafCount = 0;
    uint32_t statsMaxDepth = 0;
    uint32_t tlasMaxDepth = 0;
    uint32_t blasMaxDepth = 0;
    uint32_t uniqueTriCount = 0;
    uint32_t lightMaxDepth = 0;

    float totalLightPower = 0.0f;
    float worldBoundsMin[3]{};
    float worldBoundsMax[3]{};
};

template <typename T> bool WriteVector(std::ofstream& out, const std::vector<T>& v) {
    if (v.empty()) return true;
    out.write(reinterpret_cast<const char*>(v.data()),
              static_cast<std::streamsize>(v.size() * sizeof(T)));
    return static_cast<bool>(out);
}

template <typename T> bool ReadVector(std::ifstream& in, uint32_t count, std::vector<T>& out) {
    if (count > 200000000u) return false;
    out.resize(count);
    if (count == 0u) return true;
    in.read(reinterpret_cast<char*>(out.data()),
            static_cast<std::streamsize>(static_cast<size_t>(count) * sizeof(T)));
    return static_cast<bool>(in);
}

} // namespace

uint64_t ComputeSceneAccelFingerprint(const HostTriangleMesh& staticMesh,
                                      const std::vector<HostTriangleMesh>& blasMeshes,
                                      const std::vector<HostInstanceDesc>& instances,
                                      const std::vector<GpuAreaLight>& areaLights) {
    uint64_t h = 14695981039346656037ull;
    h = HashMesh(h, staticMesh);
    uint64_t nb = blasMeshes.size();
    h = Fnv1aVal(h, nb);
    for (const HostTriangleMesh& m : blasMeshes) {
        h = HashMesh(h, m);
    }
    uint64_t ni = instances.size();
    h = Fnv1aVal(h, ni);
    if (ni > 0) {
        const size_t stride = std::max<size_t>(1, ni / 4096u);
        for (size_t i = 0; i < ni; i += stride) {
            h = Fnv1aVal(h, instances[i].blasIdx);
            h = Fnv1aVal(h, instances[i].objToWorld.m);
        }
    }
    uint64_t nl = areaLights.size();
    h = Fnv1aVal(h, nl);
    if (nl > 0) {
        const size_t stride = std::max<size_t>(1, nl / 2048u);
        for (size_t i = 0; i < nl; i += stride) {
            h = Fnv1aVal(h, areaLights[i].power);
            h = Fnv1aVal(h, areaLights[i].radiance);
        }
    }
    return h;
}

bool SaveBVHCache(const std::string& path, uint64_t fingerprint, const CWBVHBackend& accel,
                  const LightBVHResource& lightBvh) {
    if (path.empty()) return false;
    std::error_code ec;
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;

    CacheHeader hdr{};
    std::memcpy(hdr.magic, kCacheMagic.data(), kCacheMagic.size());
    hdr.version = kCacheVersion;
    hdr.isTwoLevel = accel.IsTwoLevel() ? 1u : 0u;
    hdr.fingerprint = fingerprint;

    BVHStats st = accel.Stats();
    Bounds3f wb = accel.WorldBounds();
    hdr.statsNodeCount = st.nodeCount;
    hdr.statsTriCount = st.triCount;
    hdr.statsLeafCount = st.leafCount;
    hdr.statsMaxDepth = st.maxDepth;
    hdr.tlasMaxDepth = accel.TlasMaxDepth();
    hdr.blasMaxDepth = accel.BlasMaxDepth();
    hdr.uniqueTriCount = accel.UniqueTriCount();
    hdr.lightNodeCount = lightBvh.NodeCount();
    hdr.lightCount = lightBvh.LightCount();
    hdr.lightMaxDepth = lightBvh.MaxDepth();
    hdr.totalLightPower = lightBvh.TotalPower();
    hdr.worldBoundsMin[0] = wb.pMin.x;
    hdr.worldBoundsMin[1] = wb.pMin.y;
    hdr.worldBoundsMin[2] = wb.pMin.z;
    hdr.worldBoundsMax[0] = wb.pMax.x;
    hdr.worldBoundsMax[1] = wb.pMax.y;
    hdr.worldBoundsMax[2] = wb.pMax.z;

    if (accel.IsTwoLevel()) {
        const TwoLevelCWBVHData& tl = accel.TwoLevelHostData();
        hdr.tlasNodeCount = static_cast<uint32_t>(tl.tlasNodes.size());
        hdr.instanceCount = static_cast<uint32_t>(tl.instances.size());
        hdr.blasNodeCount = static_cast<uint32_t>(tl.blasNodes.size());
        hdr.triCount = static_cast<uint32_t>(tl.triGeom.size());

        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!WriteVector(out, tl.tlasNodes) || !WriteVector(out, tl.instances) ||
            !WriteVector(out, tl.blasNodes) || !WriteVector(out, tl.triGeom) ||
            !WriteVector(out, tl.triShading)) {
            return false;
        }
    } else {
        const CWBVHData& sl = accel.HostData();
        hdr.tlasNodeCount = 0u;
        hdr.instanceCount = 0u;
        hdr.blasNodeCount = static_cast<uint32_t>(sl.nodes.size());
        hdr.triCount = static_cast<uint32_t>(sl.triGeom.size());

        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!WriteVector(out, sl.nodes) || !WriteVector(out, sl.triGeom) ||
            !WriteVector(out, sl.triShading)) {
            return false;
        }
    }

    return WriteVector(out, lightBvh.HostNodes()) && WriteVector(out, lightBvh.HostLights());
}

bool LoadBVHCache(const std::string& path, uint64_t expectedFingerprint, CWBVHBackend* accelOut,
                  LightBVHResource* lightBvhOut) {
    if (path.empty() || accelOut == nullptr || lightBvhOut == nullptr) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;

    CacheHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!in) return false;
    if (std::memcmp(hdr.magic, kCacheMagic.data(), kCacheMagic.size()) != 0) return false;
    if (hdr.version != kCacheVersion || hdr.fingerprint != expectedFingerprint) return false;

    Bounds3f wb(Point3f(hdr.worldBoundsMin[0], hdr.worldBoundsMin[1], hdr.worldBoundsMin[2]),
                Point3f(hdr.worldBoundsMax[0], hdr.worldBoundsMax[1], hdr.worldBoundsMax[2]));

    CWBVHData sl;
    TwoLevelCWBVHData tl;
    if (hdr.isTwoLevel != 0u) {
        if (!ReadVector(in, hdr.tlasNodeCount, tl.tlasNodes) ||
            !ReadVector(in, hdr.instanceCount, tl.instances) ||
            !ReadVector(in, hdr.blasNodeCount, tl.blasNodes) ||
            !ReadVector(in, hdr.triCount, tl.triGeom) ||
            !ReadVector(in, hdr.triCount, tl.triShading)) {
            return false;
        }
        tl.stats.nodeCount = hdr.statsNodeCount;
        tl.stats.triCount = hdr.statsTriCount;
        tl.stats.leafCount = hdr.statsLeafCount;
        tl.stats.maxDepth = hdr.statsMaxDepth;
        tl.tlasMaxDepth = hdr.tlasMaxDepth;
        tl.blasMaxDepth = hdr.blasMaxDepth;
        tl.uniqueTriCount = hdr.uniqueTriCount;
        tl.instanceCount = hdr.instanceCount;
        tl.worldBounds = wb;
    } else {
        if (!ReadVector(in, hdr.blasNodeCount, sl.nodes) ||
            !ReadVector(in, hdr.triCount, sl.triGeom) ||
            !ReadVector(in, hdr.triCount, sl.triShading)) {
            return false;
        }
        sl.stats.nodeCount = hdr.statsNodeCount;
        sl.stats.triCount = hdr.statsTriCount;
        sl.stats.leafCount = hdr.statsLeafCount;
        sl.stats.maxDepth = hdr.statsMaxDepth;
        sl.worldBounds = wb;
    }

    LightBVHBuildResult lb;
    if (!ReadVector(in, hdr.lightNodeCount, lb.nodes) ||
        !ReadVector(in, hdr.lightCount, lb.lights)) {
        return false;
    }
    lb.totalPower = hdr.totalLightPower;
    lb.maxDepth = hdr.lightMaxDepth;

    if (hdr.isTwoLevel != 0u) {
        accelOut->UploadPrebuiltTwoLevel(std::move(tl));
    } else {
        accelOut->UploadPrebuilt(std::move(sl));
    }
    lightBvhOut->UploadPrebuilt(std::move(lb));
    return true;
}

} // namespace pbrt
