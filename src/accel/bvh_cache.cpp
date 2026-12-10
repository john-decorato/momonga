#include "accel/bvh_cache.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace pbrt {

namespace {

constexpr std::array<char, 8> kCacheMagic = {'P', 'B', 'R', 'T', 'B', 'V', 'H', '5'};
constexpr uint32_t kCacheVersion = 4u;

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
    for (size_t i = 0; i < n; ++i) {
        const TriGeom& tg = mesh.geom[i];
        h = Fnv1aVal(h, tg.v0);
        h = Fnv1aVal(h, tg.v1);
        h = Fnv1aVal(h, tg.v2);
        h = Fnv1aVal(h, tg.flags);
        if (i < mesh.shading.size()) {
            const TriShading& ts = mesh.shading[i];
            h = Fnv1aVal(h, ts.n0);
            h = Fnv1aVal(h, ts.n1);
            h = Fnv1aVal(h, ts.n2);
            h = Fnv1aVal(h, ts.geomNormal);
            h = Fnv1aVal(h, ts.uv0);
            h = Fnv1aVal(h, ts.uv1);
            h = Fnv1aVal(h, ts.uv2);
            h = Fnv1aVal(h, ts.matId);
            h = Fnv1aVal(h, ts.lightId);
            h = Fnv1aVal(h, ts.objectId);
        }
        if (i < mesh.vertexExtra.size()) {
            h = Fnv1aVal(h, mesh.vertexExtra[i]);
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
    uint32_t punctualLightCount = 0;
    uint32_t lightAliasEntryCount = 0;
    uint32_t lightAliasDescCount = 0;
    uint32_t lightDirCount = 0;
    uint32_t hasAnalyticLights = 0;

    uint32_t statsNodeCount = 0;
    uint32_t statsTriCount = 0;
    uint32_t statsLeafCount = 0;
    uint32_t statsMaxDepth = 0;
    uint32_t tlasMaxDepth = 0;
    uint32_t blasMaxDepth = 0;
    uint32_t uniqueTriCount = 0;
    uint32_t lightMaxDepth = 0;
    uint32_t blasSlotCount = 0;
    uint32_t userBlasCount = 0;
    uint32_t hasStaticMesh = 0;
    uint32_t triMotionCount = 0;
    uint32_t instanceMotionCount = 0;
    uint32_t triVertexExtraCount = 0;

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
                                      const std::vector<GpuAreaLight>& areaLights,
                                      const std::vector<TriGeomMotion>* triMotion,
                                      const std::vector<Mat4f>* instanceEndTransforms,
                                      const std::vector<GpuPunctualLight>* punctualLights) {
    uint64_t h = 14695981039346656037ull;
    h = HashMesh(h, staticMesh);
    uint64_t nb = blasMeshes.size();
    h = Fnv1aVal(h, nb);
    for (const HostTriangleMesh& m : blasMeshes) {
        h = HashMesh(h, m);
    }
    uint64_t ni = instances.size();
    h = Fnv1aVal(h, ni);
    for (size_t i = 0; i < ni; ++i) {
        h = Fnv1aVal(h, instances[i].blasIdx);
        h = Fnv1aVal(h, instances[i].objToWorld.m);
    }
    uint64_t nl = areaLights.size();
    h = Fnv1aVal(h, nl);
    for (size_t i = 0; i < nl; ++i) {
        const GpuAreaLight& l = areaLights[i];
        h = Fnv1aVal(h, l.v0);
        h = Fnv1aVal(h, l.v1);
        h = Fnv1aVal(h, l.v2);
        h = Fnv1aVal(h, l.normal);
        h = Fnv1aVal(h, l.area);
        h = Fnv1aVal(h, l.radiance);
        h = Fnv1aVal(h, l.uv0);
        h = Fnv1aVal(h, l.uv1);
        h = Fnv1aVal(h, l.uv2);
        h = Fnv1aVal(h, l.emissiveTexId);
        h = Fnv1aVal(h, l.spdId);
        h = Fnv1aVal(h, l.power);
        uint32_t ds = l.IsDoubleSided() ? 1u : 0u;
        h = Fnv1aVal(h, ds);
    }
    const uint64_t np = (punctualLights != nullptr) ? punctualLights->size() : 0ull;
    h = Fnv1aVal(h, np);
    if (punctualLights != nullptr) {
        for (const GpuPunctualLight& pl : *punctualLights) {
            h = Fnv1aVal(h, pl.position);
            h = Fnv1aVal(h, pl.type);
            h = Fnv1aVal(h, pl.direction);
            h = Fnv1aVal(h, pl.range);
            h = Fnv1aVal(h, pl.colorIntensity);
            h = Fnv1aVal(h, pl.cosOuter);
            h = Fnv1aVal(h, pl.cosInner);
            h = Fnv1aVal(h, pl.profileTexIdPlusOne);
            h = Fnv1aVal(h, pl.radius);
            h = Fnv1aVal(h, pl.flags);
            h = Fnv1aVal(h, pl.edgeU);
            h = Fnv1aVal(h, pl.spdId);
            h = Fnv1aVal(h, pl.edgeV);
            h = Fnv1aVal(h, pl.goboAspect);
            h = Fnv1aVal(h, pl.goboRollRad);
        }
    }
    const uint64_t ntm = (triMotion != nullptr) ? triMotion->size() : 0ull;
    h = Fnv1aVal(h, ntm);
    if (triMotion != nullptr) {
        for (const TriGeomMotion& tm : *triMotion) {
            h = Fnv1aVal(h, tm.dv0);
            h = Fnv1aVal(h, tm.dv1);
            h = Fnv1aVal(h, tm.dv2);
        }
    }
    const uint64_t nim = (instanceEndTransforms != nullptr) ? instanceEndTransforms->size() : 0ull;
    h = Fnv1aVal(h, nim);
    if (instanceEndTransforms != nullptr) {
        for (const Mat4f& m : *instanceEndTransforms) {
            h = Fnv1aVal(h, m.m);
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
    hdr.punctualLightCount = lightBvh.PunctualLightCount();
    hdr.lightAliasEntryCount = static_cast<uint32_t>(lightBvh.HostAliasEntries().size());
    hdr.lightAliasDescCount = lightBvh.AliasDescCount();
    hdr.lightDirCount = lightBvh.DirectionalCount();
    hdr.hasAnalyticLights = lightBvh.HasAnalyticLights() ? 1u : 0u;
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
        hdr.blasSlotCount = static_cast<uint32_t>(tl.blasLocalBounds.size());
        hdr.userBlasCount = tl.userBlasCount;
        hdr.hasStaticMesh = tl.hasStaticMesh ? 1u : 0u;
        hdr.instanceMotionCount = static_cast<uint32_t>(tl.instanceMotion.size());
        hdr.triVertexExtraCount = static_cast<uint32_t>(tl.triVertexExtra.size());

        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!WriteVector(out, tl.tlasNodes) || !WriteVector(out, tl.instances) ||
            !WriteVector(out, tl.blasNodes) || !WriteVector(out, tl.triGeom) ||
            !WriteVector(out, tl.triShading) || !WriteVector(out, tl.triVertexExtra) ||
            !WriteVector(out, tl.blasLocalBounds) || !WriteVector(out, tl.blasNodeOffsets) ||
            !WriteVector(out, tl.blasTriOffsets) || !WriteVector(out, tl.blasSourceTriCounts) ||
            !WriteVector(out, tl.instanceMotion)) {
            return false;
        }
    } else {
        const CWBVHData& sl = accel.HostData();
        hdr.tlasNodeCount = 0u;
        hdr.instanceCount = 0u;
        hdr.blasNodeCount = static_cast<uint32_t>(sl.nodes.size());
        hdr.triCount = static_cast<uint32_t>(sl.triGeom.size());
        hdr.triMotionCount = static_cast<uint32_t>(sl.triMotion.size());
        hdr.triVertexExtraCount = static_cast<uint32_t>(sl.triVertexExtra.size());

        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!WriteVector(out, sl.nodes) || !WriteVector(out, sl.triGeom) ||
            !WriteVector(out, sl.triShading) || !WriteVector(out, sl.triVertexExtra) ||
            !WriteVector(out, sl.triMotion)) {
            return false;
        }
    }

    return WriteVector(out, lightBvh.HostNodes()) && WriteVector(out, lightBvh.HostLights()) &&
           WriteVector(out, lightBvh.HostPunctualLights()) &&
           WriteVector(out, lightBvh.HostAliasEntries()) &&
           WriteVector(out, lightBvh.HostAliasDescs()) &&
           WriteVector(out, lightBvh.HostDirectionalIndices()) &&
           WriteVector(out, lightBvh.HostDirectionalCdf()) &&
           WriteVector(out, lightBvh.HostDirectionalPmf());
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
            !ReadVector(in, hdr.triCount, tl.triShading) ||
            !ReadVector(in, hdr.triVertexExtraCount, tl.triVertexExtra) ||
            !ReadVector(in, hdr.blasSlotCount, tl.blasLocalBounds) ||
            !ReadVector(in, hdr.blasSlotCount, tl.blasNodeOffsets) ||
            !ReadVector(in, hdr.blasSlotCount, tl.blasTriOffsets) ||
            !ReadVector(in, hdr.blasSlotCount, tl.blasSourceTriCounts) ||
            !ReadVector(in, hdr.instanceMotionCount, tl.instanceMotion)) {
            return false;
        }
        tl.userBlasCount = hdr.userBlasCount;
        tl.hasStaticMesh = (hdr.hasStaticMesh != 0u);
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
            !ReadVector(in, hdr.triCount, sl.triShading) ||
            !ReadVector(in, hdr.triVertexExtraCount, sl.triVertexExtra) ||
            !ReadVector(in, hdr.triMotionCount, sl.triMotion)) {
            return false;
        }
        sl.stats.nodeCount = hdr.statsNodeCount;
        sl.stats.triCount = hdr.statsTriCount;
        sl.stats.leafCount = hdr.statsLeafCount;
        sl.stats.maxDepth = hdr.statsMaxDepth;
        sl.worldBounds = wb;
    }

    LightBVHBuildResult lb;
    uint32_t dirCdfCount = (hdr.lightDirCount > 0u) ? (hdr.lightDirCount + 1u) : 0u;
    if (!ReadVector(in, hdr.lightNodeCount, lb.nodes) ||
        !ReadVector(in, hdr.lightCount, lb.lights) ||
        !ReadVector(in, hdr.punctualLightCount, lb.punctualLights) ||
        !ReadVector(in, hdr.lightAliasEntryCount, lb.aliasEntries) ||
        !ReadVector(in, hdr.lightAliasDescCount, lb.aliasDescs) ||
        !ReadVector(in, hdr.lightDirCount, lb.directionalLightIndices) ||
        !ReadVector(in, dirCdfCount, lb.directionalCdf) ||
        !ReadVector(in, hdr.lightDirCount, lb.directionalPmf)) {
        return false;
    }
    lb.totalPower = hdr.totalLightPower;
    lb.maxDepth = hdr.lightMaxDepth;
    lb.hasAnalyticLights = (hdr.hasAnalyticLights != 0u);

    if (hdr.isTwoLevel != 0u) {
        accelOut->UploadPrebuiltTwoLevel(std::move(tl));
    } else {
        accelOut->UploadPrebuilt(std::move(sl));
    }
    lightBvhOut->UploadPrebuilt(std::move(lb));
    return true;
}

} // namespace pbrt
