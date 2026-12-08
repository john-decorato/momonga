#include "lights/light_bvh_builder.hpp"

#include "core/math.cuh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace pbrt {

namespace {

struct LightCone {
    Vec3f axis{0.0f, 1.0f, 0.0f};
    float cosThetaO = 1.0f;
    float cosThetaE = 0.0f; // Lambertian emitter emits into hemisphere (pi/2 -> cos = 0)
};

LightCone UnionCones(const LightCone& a, const LightCone& b) {
    if (LengthSquared(a.axis) < 1e-12f) return b;
    if (LengthSquared(b.axis) < 1e-12f) return a;

    float thetaA = acosf(Clamp(a.cosThetaO, -1.0f, 1.0f));
    float thetaB = acosf(Clamp(b.cosThetaO, -1.0f, 1.0f));
    float thetaD = acosf(Clamp(Dot(a.axis, b.axis), -1.0f, 1.0f));

    if (std::min(thetaD + thetaB, kPi) <= thetaA) {
        return {a.axis, a.cosThetaO, std::min(a.cosThetaE, b.cosThetaE)};
    }
    if (std::min(thetaD + thetaA, kPi) <= thetaB) {
        return {b.axis, b.cosThetaO, std::min(a.cosThetaE, b.cosThetaE)};
    }

    float thetaO = (thetaA + thetaD + thetaB) * 0.5f;
    if (thetaO >= kPi) {
        return {Vec3f(0.0f, 1.0f, 0.0f), -1.0f, 0.0f};
    }
    float thetaR = thetaO - thetaA;
    // Rotate a.axis toward b.axis by thetaR
    Vec3f ortho = b.axis - Dot(a.axis, b.axis) * a.axis;
    float orthoLen = Length(ortho);
    Vec3f axis = (orthoLen > 1e-6f)
                     ? Normalize(a.axis * cosf(thetaR) + (ortho / orthoLen) * sinf(thetaR))
                     : a.axis;
    return {axis, cosf(thetaO), std::min(a.cosThetaE, b.cosThetaE)};
}

float OrientationMeasure(const LightCone& cone) {
    float thetaO = acosf(Clamp(cone.cosThetaO, -1.0f, 1.0f));
    float thetaW = std::min(thetaO + kPiOver2, kPi);
    float sinThetaO = sinf(thetaO);
    float cosThetaO = cosf(thetaO);
    return 2.0f * kPi * (1.0f - cosThetaO) +
           kPiOver2 * (2.0f * thetaW * sinThetaO - cosf(thetaO - 2.0f * thetaW) -
                       2.0f * thetaO * sinThetaO + cosThetaO);
}

struct LightInfo {
    uint32_t index = 0;
    Bounds3f bounds;
    Point3f centroid;
    LightCone cone;
    float power = 0.0f;
};

uint32_t BuildRecursive(std::vector<LightInfo>& infos, uint32_t start, uint32_t end,
                        uint64_t bitTrail, uint32_t depth, uint32_t& maxDepth,
                        std::vector<LightBVHNode>& nodes, std::vector<GpuAreaLight>& lights) {
    uint32_t nodeIdx = static_cast<uint32_t>(nodes.size());
    nodes.emplace_back();

    Bounds3f bounds;
    LightCone cone = infos[start].cone;
    float totalPhi = 0.0f;
    for (uint32_t i = start; i < end; ++i) {
        bounds.Expand(infos[i].bounds);
        cone = UnionCones(cone, infos[i].cone);
        totalPhi += infos[i].power;
    }

    uint32_t count = end - start;
    if (count == 1) {
        maxDepth = std::max(maxDepth, depth);
        uint32_t lightIdx = infos[start].index;
        lights[lightIdx].SetBitTrail(bitTrail);
        lights[lightIdx].SetTrailLen(depth);

        LightBVHNode leaf{};
        leaf.bounds = bounds;
        leaf.axis = cone.axis;
        leaf.cosThetaO = cone.cosThetaO;
        leaf.cosThetaE = cone.cosThetaE;
        leaf.phi = totalPhi;
        leaf.leftOrLight = lightIdx;
        leaf.isLeaf = 1;
        nodes[nodeIdx] = leaf;
        return nodeIdx;
    }

    // Evaluate SAOH across 3 axes with 8 bins
    Bounds3f centroidBounds;
    for (uint32_t i = start; i < end; ++i) {
        centroidBounds.Expand(infos[i].centroid);
    }
    Vec3f diag = centroidBounds.Diagonal();

    int bestAxis = -1;
    int bestBucket = -1;
    float bestCost = kInfinity;
    constexpr int kBuckets = 8;

    if (depth < 56u) {
        for (int axis = 0; axis < 3; ++axis) {
            if (diag[axis] <= 1e-6f) continue;

            struct Bucket {
                uint32_t count = 0;
                Bounds3f bounds;
                LightCone cone;
                float phi = 0.0f;
            };
            Bucket buckets[kBuckets];

            for (uint32_t i = start; i < end; ++i) {
                float t = (infos[i].centroid[axis] - centroidBounds.pMin[axis]) / diag[axis];
                int b = std::clamp(static_cast<int>(t * kBuckets), 0, kBuckets - 1);
                if (buckets[b].count == 0) {
                    buckets[b].cone = infos[i].cone;
                } else {
                    buckets[b].cone = UnionCones(buckets[b].cone, infos[i].cone);
                }
                buckets[b].bounds.Expand(infos[i].bounds);
                buckets[b].phi += infos[i].power;
                buckets[b].count++;
            }

            for (int split = 1; split < kBuckets; ++split) {
                Bounds3f bL, bR;
                LightCone cL, cR;
                float phiL = 0.0f;
                float phiR = 0.0f;
                uint32_t nL = 0;
                uint32_t nR = 0;
                for (int i = 0; i < split; ++i) {
                    if (buckets[i].count == 0) continue;
                    cL = (nL == 0) ? buckets[i].cone : UnionCones(cL, buckets[i].cone);
                    bL.Expand(buckets[i].bounds);
                    phiL += buckets[i].phi;
                    nL += buckets[i].count;
                }
                for (int i = split; i < kBuckets; ++i) {
                    if (buckets[i].count == 0) continue;
                    cR = (nR == 0) ? buckets[i].cone : UnionCones(cR, buckets[i].cone);
                    bR.Expand(buckets[i].bounds);
                    phiR += buckets[i].phi;
                    nR += buckets[i].count;
                }
                if (nL == 0 || nR == 0) continue;

                float mL = phiL * bL.SurfaceArea() * OrientationMeasure(cL);
                float mR = phiR * bR.SurfaceArea() * OrientationMeasure(cR);
                float cost = mL + mR;
                if (cost < bestCost) {
                    bestCost = cost;
                    bestAxis = axis;
                    bestBucket = split;
                }
            }
        }
    }

    uint32_t mid = start + count / 2;
    if (bestAxis >= 0) {
        auto it =
            std::partition(infos.begin() + start, infos.begin() + end, [&](const LightInfo& info) {
                float t =
                    (info.centroid[bestAxis] - centroidBounds.pMin[bestAxis]) / diag[bestAxis];
                int b = std::clamp(static_cast<int>(t * kBuckets), 0, kBuckets - 1);
                return b < bestBucket;
            });
        mid = static_cast<uint32_t>(it - infos.begin());
        if (mid == start || mid == end) {
            mid = start + count / 2;
        }
    }

    // Left child is placed immediately at nodeIdx + 1
    uint64_t rightBit = (depth < 63u) ? (1ull << depth) : 0ull;
    BuildRecursive(infos, start, mid, bitTrail, depth + 1, maxDepth, nodes, lights);
    uint32_t rightIdx =
        BuildRecursive(infos, mid, end, bitTrail | rightBit, depth + 1, maxDepth, nodes, lights);

    LightBVHNode internal{};
    internal.bounds = bounds;
    internal.axis = cone.axis;
    internal.cosThetaO = cone.cosThetaO;
    internal.cosThetaE = cone.cosThetaE;
    internal.phi = totalPhi;
    internal.leftOrLight = rightIdx;
    internal.isLeaf = 0;
    nodes[nodeIdx] = internal;
    return nodeIdx;
}

} // namespace

LightBVHBuildResult BuildLightBVH(std::vector<GpuAreaLight> lights) {
    LightBVHBuildResult res;
    if (lights.empty()) {
        return res;
    }

    std::vector<LightInfo> infos(lights.size());
    for (size_t i = 0; i < lights.size(); ++i) {
        const auto& l = lights[i];
        Bounds3f b;
        b.Expand(l.v0);
        b.Expand(l.v1);
        b.Expand(l.v2);
        Vec3f n =
            (LengthSquared(l.normal) > 1e-12f) ? Normalize(l.normal) : Vec3f(0.0f, 1.0f, 0.0f);
        float power = (std::isfinite(l.power) && l.power > 0.0f) ? l.power : 0.0f;
        infos[i].index = static_cast<uint32_t>(i);
        infos[i].bounds = b;
        infos[i].centroid = (l.v0 + l.v1 + l.v2) * (1.0f / 3.0f);
        infos[i].cone = l.IsDoubleSided() ? LightCone{n, -1.0f, -1.0f} : LightCone{n, 1.0f, 0.0f};
        infos[i].power = power;
        res.totalPower += power;
    }

    res.nodes.reserve(lights.size() * 2);
    uint32_t maxDepth = 0;
    BuildRecursive(infos, 0, static_cast<uint32_t>(infos.size()), 0ull, 0u, maxDepth, res.nodes,
                   lights);
    res.maxDepth = maxDepth;
    res.lights = std::move(lights);
    return res;
}

void LightBVHResource::BuildAndUpload(std::vector<GpuAreaLight> lights) {
    UploadPrebuilt(BuildLightBVH(std::move(lights)));
}

void LightBVHResource::UploadPrebuilt(LightBVHBuildResult&& built) {
    hostNodes_ = std::move(built.nodes);
    hostLights_ = std::move(built.lights);
    totalPower_ = built.totalPower;
    maxDepth_ = built.maxDepth;
    dNodes_.Upload(hostNodes_);
    dLights_.Upload(hostLights_);
}

} // namespace pbrt
