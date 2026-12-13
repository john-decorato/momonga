#include "lights/light_bvh_builder.hpp"

#include "core/math.cuh"
#include "sampling/distributions.cuh"
#include "scene/texture.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace pbrt {

namespace {

struct LightCone {
    Vec3f axis{0.0f, 1.0f, 0.0f};
    float cosThetaO = 1.0f;
    float cosThetaE = 0.0f;
};

LightCone UnionCones(const LightCone& a, const LightCone& b) {
    float minE = std::min(a.cosThetaE, b.cosThetaE);
    if (LengthSquared(a.axis) < 1e-12f) return {b.axis, b.cosThetaO, minE};
    if (LengthSquared(b.axis) < 1e-12f) return {a.axis, a.cosThetaO, minE};

    float thetaA = acosf(Clamp(a.cosThetaO, -1.0f, 1.0f));
    float thetaB = acosf(Clamp(b.cosThetaO, -1.0f, 1.0f));
    float thetaD = acosf(Clamp(Dot(a.axis, b.axis), -1.0f, 1.0f));

    if (std::min(thetaD + thetaB, kPi) <= thetaA) {
        return {a.axis, a.cosThetaO, minE};
    }
    if (std::min(thetaD + thetaA, kPi) <= thetaB) {
        return {b.axis, b.cosThetaO, minE};
    }

    float thetaO = (thetaA + thetaD + thetaB) * 0.5f;
    if (thetaO >= kPi) {
        return {Vec3f(0.0f, 1.0f, 0.0f), -1.0f, minE};
    }
    float thetaR = thetaO - thetaA;
    Vec3f ortho = b.axis - Dot(a.axis, b.axis) * a.axis;
    float orthoLen = Length(ortho);
    Vec3f axis = (orthoLen > 1e-6f)
                     ? Normalize(a.axis * cosf(thetaR) + (ortho / orthoLen) * sinf(thetaR))
                     : a.axis;
    return {axis, cosf(thetaO), minE};
}

float OrientationMeasure(const LightCone& cone) {
    float cosO = Clamp(cone.cosThetaO, -1.0f, 1.0f);
    float thetaO = acosf(cosO);
    float thetaE = acosf(Clamp(cone.cosThetaE, -1.0f, 1.0f));
    float effThetaE = std::min(thetaE, kPiOver2);
    float thetaW = std::min(thetaO + effThetaE, kPi);
    float sinThetaO = sinf(thetaO);
    float mCos = 2.0f * kPi * (1.0f - cosO) + kPiOver2 * (2.0f * (thetaW - thetaO) * sinThetaO +
                                                          cosO - cosf(thetaO - 2.0f * thetaW));
    float excess = (thetaE > kPiOver2)
                       ? 2.0f * kPi * (-Clamp(cone.cosThetaE, -1.0f, 0.0f)) * 0.5f * (1.0f + cosO)
                       : 0.0f;
    return std::max(1e-4f, mCos + excess);
}

struct LightInfo {
    uint32_t isLeaf = 1u; // 1 = GpuAreaLight, 2 = finite GpuPunctualLight
    uint32_t index = 0u;
    uint32_t flags = 0u;
    Bounds3f bounds;
    Point3f centroid;
    LightCone cone;
    float power = 0.0f;
};

LightInfo MakeAreaLightInfo(uint32_t idx, GpuAreaLight& l) {
    LightInfo info;
    info.isLeaf = 1u;
    info.index = idx;
    info.flags = 0u;
    info.bounds.Expand(l.v0);
    info.bounds.Expand(l.v1);
    info.bounds.Expand(l.v2);
    info.centroid = (l.v0 + l.v1 + l.v2) * (1.0f / 3.0f);
    Vec3f n =
        (LengthSquared(l.normal) > 1e-12f) ? Vec3f(Normalize(l.normal)) : Vec3f(0.0f, 1.0f, 0.0f);
    info.cone = l.IsDoubleSided() ? LightCone{n, -1.0f, -1.0f} : LightCone{n, 1.0f, 0.0f};
    if (!(std::isfinite(l.power) && l.power >= 0.0f) ||
        (l.power == 0.0f && l.emissiveTexId < 0 && Luminance(l.radiance) > 0.0f)) {
        l.power = (l.IsDoubleSided() ? 2.0f : 1.0f) * kPi * l.area *
                  std::max(0.0f, Luminance(l.radiance));
    }
    info.power = (std::isfinite(l.power) && l.power > 0.0f) ? l.power : 0.0f;
    return info;
}

struct ProfileMetrics {
    float fluxScale = 1.0f;
    float cosThetaE = -1.0f;
    bool hasCosThetaE = false;
};

float ComputeBasePunctualPower(const GpuPunctualLight& pl) {
    auto type = static_cast<PunctualLightType>(pl.type);
    float lum = std::max(0.0f, Luminance(pl.colorIntensity));
    if (type == PunctualLightType::kPoint) {
        return 4.0f * kPi * lum;
    }
    if (type == PunctualLightType::kSpot) {
        float cosO = Clamp(pl.cosOuter, -1.0f, 1.0f);
        float cosI = Clamp(pl.cosInner, cosO, 1.0f);
        if ((pl.flags & kPunctualFlagGobo) != 0u) {
            float cosClamp = Clamp(pl.cosOuter, 0.01f, 0.9999f);
            float tanO = sqrtf(fmaxf(1e-6f, 1.0f - cosClamp * cosClamp)) / cosClamp;
            float aspect = (pl.goboAspect > 1e-4f) ? pl.goboAspect : 1.0f;
            float a = aspect * tanO;
            float b = tanO;
            float solidAngle =
                4.0f * asinf(Clamp((a * b) / sqrtf((1.0f + a * a) * (1.0f + b * b)), 0.0f, 1.0f));
            return solidAngle * lum;
        }
        return 2.0f * kPi * lum *
               std::max(0.0f, 1.0f - (2.0f / 3.0f) * cosI - (1.0f / 3.0f) * cosO);
    }
    if (type == PunctualLightType::kSphere) {
        float r = std::max(0.0f, pl.radius);
        return 4.0f * kPi * kPi * r * r * lum;
    }
    if (type == PunctualLightType::kDisk) {
        float r = std::max(0.0f, pl.radius);
        bool ds = (pl.flags & kPunctualFlagDoubleSided) != 0u;
        return (ds ? 2.0f : 1.0f) * kPi * kPi * r * r * lum;
    }
    if (type == PunctualLightType::kQuad) {
        bool ds = (pl.flags & kPunctualFlagDoubleSided) != 0u;
        float area = Length(Cross(pl.edgeU, pl.edgeV));
        return (ds ? 2.0f : 1.0f) * kPi * area * lum;
    }
    return 0.0f;
}

ProfileMetrics BuildPunctualProfileMetrics(const std::vector<HostTexture>& textures,
                                           GpuPunctualLight* pl,
                                           std::vector<AliasEntry>* outEntries,
                                           std::vector<AliasTable2DDesc>* outDescs) {
    ProfileMetrics pm;
    if (pl == nullptr) return pm;
    pl->profileDistId = -1;
    int32_t texId = pl->ProfileTexId();
    if (texId < 0 || static_cast<size_t>(texId) >= textures.size()) return pm;
    const HostTexture& tex = textures[texId];
    if (!tex.Valid() || tex.width == 0u || tex.height == 0u) return pm;

    auto type = static_cast<PunctualLightType>(pl->type);
    if ((pl->flags & kPunctualFlagGobo) != 0u || type == PunctualLightType::kQuad) {
        double sumLum = 0.0;
        for (uint32_t y = 0u; y < tex.height; ++y) {
            for (uint32_t x = 0u; x < tex.width; ++x) {
                Vec4f c = tex.FetchLinearTexel(x, y);
                sumLum += std::max(0.0, static_cast<double>(Luminance(Vec3f(c.x, c.y, c.z))));
            }
        }
        pm.fluxScale = static_cast<float>(
            sumLum / static_cast<double>(static_cast<size_t>(tex.width) * tex.height));
        return pm;
    }

    const uint32_t w = tex.width;
    const uint32_t h = tex.height;
    std::vector<float> weights(static_cast<size_t>(w) * h, 0.0f);
    const float dTheta = kPi / static_cast<float>(h);
    const float dPhi = 2.0f * kPi / static_cast<float>(w);
    double fluxIntegral = 0.0;
    double totalWeight = 0.0;
    float minCosThetaE = 1.0f;
    bool anyNonZero = false;

    for (uint32_t iy = 0u; iy < h; ++iy) {
        float theta = ((static_cast<float>(iy) + 0.5f) / static_cast<float>(h)) * kPi;
        float sinTheta = sinf(theta);
        float rowEdgeCos = cosf(std::min(kPi, theta + dTheta)) - 1e-3f;
        for (uint32_t ix = 0u; ix < w; ++ix) {
            Vec4f tc = tex.FetchLinearTexel(ix, iy);
            float lum = std::max(0.0f, Luminance(Vec3f(tc.x, tc.y, tc.z)));
            float wt = lum * sinTheta;
            weights[static_cast<size_t>(iy) * w + ix] = wt;
            totalWeight += static_cast<double>(wt);
            fluxIntegral +=
                static_cast<double>(wt) * static_cast<double>(dTheta) * static_cast<double>(dPhi);
            if (lum > 1e-6f) {
                anyNonZero = true;
                minCosThetaE = std::min(minCosThetaE, rowEdgeCos);
            }
        }
    }

    if (outEntries != nullptr && outDescs != nullptr && totalWeight > 0.0) {
        std::vector<AliasEntry> entries;
        BuildAliasTable(weights, &entries);
        uint32_t offset = static_cast<uint32_t>(outEntries->size());
        uint32_t descId = static_cast<uint32_t>(outDescs->size());
        outEntries->insert(outEntries->end(), entries.begin(), entries.end());
        outDescs->push_back(AliasTable2DDesc{offset, w, h, static_cast<float>(totalWeight)});
        pl->profileDistId = static_cast<int32_t>(descId);
    }

    pm.fluxScale =
        std::max(0.0f, static_cast<float>(fluxIntegral / (4.0 * static_cast<double>(kPi))));
    if (anyNonZero) {
        pm.cosThetaE = Clamp(minCosThetaE, -1.0f, 1.0f);
        pm.hasCosThetaE = true;
    }
    return pm;
}

LightInfo MakePunctualLightInfo(uint32_t idx, GpuPunctualLight& pl, const ProfileMetrics& pm = {}) {
    LightInfo info;
    info.isLeaf = 2u;
    info.index = idx;
    auto type = static_cast<PunctualLightType>(pl.type);
    float basePower = ComputeBasePunctualPower(pl);
    if (type == PunctualLightType::kPoint) {
        info.bounds = Bounds3f(pl.position, pl.position);
        info.centroid = pl.position;
        if (pm.hasCosThetaE) {
            Vec3f dir = (LengthSquared(pl.direction) > 1e-12f) ? Normalize(pl.direction)
                                                               : Vec3f(0.0f, -1.0f, 0.0f);
            info.cone = {dir, 1.0f, pm.cosThetaE};
        } else {
            info.cone = {Vec3f(0.0f, 1.0f, 0.0f), -1.0f, -1.0f};
        }
        info.power = basePower * pm.fluxScale;
        info.flags = 0u;
    } else if (type == PunctualLightType::kSpot) {
        Vec3f dir = (LengthSquared(pl.direction) > 1e-12f) ? Normalize(pl.direction)
                                                           : Vec3f(0.0f, -1.0f, 0.0f);
        info.bounds = Bounds3f(pl.position, pl.position);
        info.centroid = pl.position;
        if ((pl.flags & kPunctualFlagGobo) != 0u) {
            float cosO = Clamp(pl.cosOuter, 0.01f, 0.9999f);
            float tanO = sqrtf(fmaxf(1e-6f, 1.0f - cosO * cosO)) / cosO;
            float aspect = (pl.goboAspect > 1e-4f) ? pl.goboAspect : 1.0f;
            float a = aspect * tanO;
            float b = tanO;
            float cosCone = 1.0f / sqrtf(1.0f + a * a + b * b);
            info.cone = {dir, 1.0f, Clamp(cosCone - 1e-3f, -1.0f, 1.0f)};
        } else {
            float cosO = Clamp(pl.cosOuter, -1.0f, 1.0f);
            float spotCosE = Clamp(cosO - 1e-4f, -1.0f, 1.0f);
            float effCosE = pm.hasCosThetaE ? std::max(spotCosE, pm.cosThetaE) : spotCosE;
            info.cone = {dir, 1.0f, effCosE};
        }
        info.power = basePower * pm.fluxScale;
        info.flags = 0u;
    } else if (type == PunctualLightType::kSphere) {
        float r = std::max(0.0f, pl.radius);
        info.bounds = Bounds3f(pl.position - Vec3f(r), pl.position + Vec3f(r));
        info.centroid = pl.position;
        if (pm.hasCosThetaE) {
            Vec3f dir = (LengthSquared(pl.direction) > 1e-12f) ? Normalize(pl.direction)
                                                               : Vec3f(0.0f, -1.0f, 0.0f);
            info.cone = {dir, 1.0f, pm.cosThetaE};
        } else {
            info.cone = {Vec3f(0.0f, 1.0f, 0.0f), -1.0f, -1.0f};
        }
        info.power = basePower * pm.fluxScale;
        info.flags = kLightNodeHasAnalytic;
    } else if (type == PunctualLightType::kDisk) {
        float r = std::max(0.0f, pl.radius);
        Vec3f n = (LengthSquared(pl.direction) > 1e-12f) ? Normalize(pl.direction)
                                                         : Vec3f(0.0f, 1.0f, 0.0f);
        Vec3f ext(r * sqrtf(fmaxf(0.0f, 1.0f - n.x * n.x)),
                  r * sqrtf(fmaxf(0.0f, 1.0f - n.y * n.y)),
                  r * sqrtf(fmaxf(0.0f, 1.0f - n.z * n.z)));
        info.bounds = Bounds3f(pl.position - ext, pl.position + ext);
        info.centroid = pl.position;
        bool ds = (pl.flags & kPunctualFlagDoubleSided) != 0u;
        if (pm.hasCosThetaE) {
            float effCosE = ds ? pm.cosThetaE : std::max(0.0f, pm.cosThetaE);
            info.cone = {n, 1.0f, effCosE};
        } else {
            info.cone = ds ? LightCone{n, -1.0f, -1.0f} : LightCone{n, 1.0f, 0.0f};
        }
        info.power = basePower * pm.fluxScale;
        info.flags = kLightNodeHasAnalytic;
    } else if (type == PunctualLightType::kQuad) {
        info.bounds.Expand(pl.position);
        info.bounds.Expand(pl.position + pl.edgeU);
        info.bounds.Expand(pl.position + pl.edgeV);
        info.bounds.Expand(pl.position + pl.edgeU + pl.edgeV);
        info.centroid = pl.position + 0.5f * pl.edgeU + 0.5f * pl.edgeV;
        Vec3f n = Vec3f(QuadLightNormal(pl));
        bool ds = (pl.flags & kPunctualFlagDoubleSided) != 0u;
        info.cone = ds ? LightCone{n, -1.0f, -1.0f} : LightCone{n, 1.0f, 0.0f};
        info.power = basePower * pm.fluxScale;
        info.flags = kLightNodeHasAnalytic;
    }
    if (!std::isfinite(info.power) || info.power < 0.0f) info.power = 0.0f;
    pl.power = info.power;
    return info;
}

uint32_t BuildRecursive(std::vector<LightInfo>& infos, uint32_t start, uint32_t end,
                        uint32_t parentIdx, uint32_t depth, uint32_t& maxDepth,
                        std::vector<LightBVHNode>& nodes, std::vector<GpuAreaLight>& areaLights,
                        std::vector<GpuPunctualLight>& punctualLights) {
    uint32_t nodeIdx = static_cast<uint32_t>(nodes.size());
    nodes.emplace_back();

    Bounds3f bounds;
    LightCone cone = infos[start].cone;
    float totalPhi = 0.0f;
    uint32_t nodeFlags = 0u;
    for (uint32_t i = start; i < end; ++i) {
        bounds.Expand(infos[i].bounds);
        cone = UnionCones(cone, infos[i].cone);
        totalPhi += infos[i].power;
        nodeFlags |= infos[i].flags;
    }

    uint32_t count = end - start;
    if (count == 1u) {
        maxDepth = std::max(maxDepth, depth);
        uint32_t lightIdx = infos[start].index;
        if (infos[start].isLeaf == 1u) {
            areaLights[lightIdx].SetTrailLen(depth);
            areaLights[lightIdx].leafNodeIdx = nodeIdx;
        } else {
            punctualLights[lightIdx].leafNodeIdx = nodeIdx;
        }

        LightBVHNode leaf{};
        leaf.bounds = bounds;
        leaf.axis = cone.axis;
        leaf.cosThetaO = cone.cosThetaO;
        leaf.cosThetaE = cone.cosThetaE;
        leaf.phi = totalPhi;
        leaf.leftOrLight = lightIdx;
        leaf.isLeaf = infos[start].isLeaf;
        leaf.parentIdx = parentIdx;
        leaf.flags = infos[start].flags;
        nodes[nodeIdx] = leaf;
        return nodeIdx;
    }

    Bounds3f centroidBounds;
    for (uint32_t i = start; i < end; ++i) {
        centroidBounds.Expand(infos[i].centroid);
    }
    Vec3f diag = centroidBounds.Diagonal();

    int bestAxis = -1;
    int bestBucket = -1;
    float bestCost = kInfinity;
    constexpr int kBuckets = 8;

    if (depth < 32u) {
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

                float mL = phiL * std::max(1e-6f, bL.SurfaceArea()) * OrientationMeasure(cL);
                float mR = phiR * std::max(1e-6f, bR.SurfaceArea()) * OrientationMeasure(cR);
                float cost = mL + mR;
                if (cost < bestCost) {
                    bestCost = cost;
                    bestAxis = axis;
                    bestBucket = split;
                }
            }
        }
    }

    uint32_t mid = start + count / 2u;
    bool useMedianSplit = (bestAxis < 0 || depth >= 32u);
    if (!useMedianSplit) {
        auto it =
            std::partition(infos.begin() + start, infos.begin() + end, [&](const LightInfo& info) {
                float t =
                    (info.centroid[bestAxis] - centroidBounds.pMin[bestAxis]) / diag[bestAxis];
                int b = std::clamp(static_cast<int>(t * kBuckets), 0, kBuckets - 1);
                return b < bestBucket;
            });
        mid = static_cast<uint32_t>(it - infos.begin());
        useMedianSplit = (mid == start || mid == end) ||
                         (depth >= 24u && (mid - start < count / 8u || end - mid < count / 8u));
    }
    if (useMedianSplit) {
        int splitAxis = 0;
        if (diag.y > diag.x && diag.y >= diag.z) splitAxis = 1;
        if (diag.z > diag.x && diag.z > diag.y) splitAxis = 2;
        mid = start + count / 2u;
        std::nth_element(infos.begin() + start, infos.begin() + mid, infos.begin() + end,
                         [splitAxis](const LightInfo& a, const LightInfo& b) {
                             return a.centroid[splitAxis] < b.centroid[splitAxis];
                         });
    }

    // Left child is placed immediately at nodeIdx + 1
    BuildRecursive(infos, start, mid, nodeIdx, depth + 1u, maxDepth, nodes, areaLights,
                   punctualLights);
    uint32_t rightIdx = BuildRecursive(infos, mid, end, nodeIdx, depth + 1u, maxDepth, nodes,
                                       areaLights, punctualLights);

    LightBVHNode internal{};
    internal.bounds = bounds;
    internal.axis = cone.axis;
    internal.cosThetaO = cone.cosThetaO;
    internal.cosThetaE = cone.cosThetaE;
    internal.phi = totalPhi;
    internal.leftOrLight = rightIdx;
    internal.isLeaf = 0u;
    internal.parentIdx = parentIdx;
    internal.flags = nodeFlags;
    nodes[nodeIdx] = internal;
    return nodeIdx;
}

Vec4f SampleTextureWrappedHost(const HostTexture& tex, const Vec2f& uv) {
    if (!tex.Valid() || tex.width == 0u || tex.height == 0u) {
        return {1.0f, 1.0f, 1.0f, 1.0f};
    }
    TextureWrap wrapU = tex.wrap;
    TextureWrap wrapV = (tex.wrapV == TextureWrap::kSameAsU) ? tex.wrap : tex.wrapV;
    float u = uv.x;
    float v = uv.y;
    if ((wrapU == TextureWrap::kBlack && (u < 0.0f || u > 1.0f)) ||
        (wrapV == TextureWrap::kBlack && (v < 0.0f || v > 1.0f))) {
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }
    u = (wrapU == TextureWrap::kClamp) ? Clamp(u, 0.0f, 0.999999f) : (u - std::floor(u));
    v = (wrapV == TextureWrap::kClamp) ? Clamp(v, 0.0f, 0.999999f) : (v - std::floor(v));
    uint32_t ix =
        std::min(tex.width - 1u, static_cast<uint32_t>(u * static_cast<float>(tex.width)));
    uint32_t iy =
        std::min(tex.height - 1u, static_cast<uint32_t>(v * static_cast<float>(tex.height)));
    return tex.FetchLinearTexel(ix, iy);
}

void BuildDirectionalTables(const std::vector<GpuPunctualLight>& punctualLights,
                            std::vector<uint32_t>* outIndices, std::vector<float>* outCdf,
                            std::vector<float>* outPmf) {
    outIndices->clear();
    outCdf->clear();
    outPmf->clear();
    for (uint32_t i = 0u; i < static_cast<uint32_t>(punctualLights.size()); ++i) {
        if (static_cast<PunctualLightType>(punctualLights[i].type) ==
            PunctualLightType::kDirectional) {
            outIndices->push_back(i);
        }
    }
    if (outIndices->empty()) return;

    const size_t n = outIndices->size();
    std::vector<double> w(n, 0.0);
    double sum = 0.0;
    for (size_t k = 0; k < n; ++k) {
        const GpuPunctualLight& pl = punctualLights[(*outIndices)[k]];
        double lum = std::max(0.0, static_cast<double>(Luminance(pl.colorIntensity)));
        w[k] = lum;
        sum += lum;
    }

    outCdf->resize(n + 1, 0.0f);
    outPmf->resize(n, 0.0f);
    if (sum <= 1e-12) {
        double p = 1.0 / static_cast<double>(n);
        for (size_t k = 0; k < n; ++k) {
            (*outPmf)[k] = static_cast<float>(p);
            (*outCdf)[k + 1] = static_cast<float>(static_cast<double>(k + 1) * p);
        }
        outCdf->back() = 1.0f;
        return;
    }

    // Ensure every active directional light has at least a small 1e-5 weight floor
    double floorW = 1e-5 * sum / static_cast<double>(n);
    double total = 0.0;
    for (size_t k = 0; k < n; ++k) {
        w[k] = std::max(w[k], floorW);
        total += w[k];
    }
    double running = 0.0;
    for (size_t k = 0; k < n; ++k) {
        running += w[k];
        (*outPmf)[k] = static_cast<float>(w[k] / total);
        (*outCdf)[k + 1] = static_cast<float>(running / total);
    }
    outCdf->back() = 1.0f;
}

} // namespace

void BuildAliasTable(const std::vector<float>& weights, std::vector<AliasEntry>* outEntries) {
    if (outEntries == nullptr) return;
    const uint32_t n = static_cast<uint32_t>(weights.size());
    outEntries->clear();
    if (n == 0u) return;

    outEntries->resize(n);
    std::vector<double> w(n, 0.0);
    double sum = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double v = (std::isfinite(weights[i]) && weights[i] > 0.0f)
                       ? static_cast<double>(weights[i])
                       : 0.0;
        w[i] = v;
        sum += v;
    }

    if (sum <= 0.0) {
        float p = 1.0f / static_cast<float>(n);
        for (uint32_t i = 0u; i < n; ++i) {
            (*outEntries)[i] = AliasEntry{1.0f, i, p, 0u};
        }
        return;
    }

    std::vector<double> scaled(n);
    std::vector<uint32_t> small;
    std::vector<uint32_t> large;
    small.reserve(n);
    large.reserve(n);
    const double scale = static_cast<double>(n) / sum;
    for (uint32_t i = 0u; i < n; ++i) {
        (*outEntries)[i].pmf = static_cast<float>(w[i] / sum);
        (*outEntries)[i].pad = 0u;
        scaled[i] = w[i] * scale;
        if (scaled[i] < 1.0) {
            small.push_back(i);
        } else {
            large.push_back(i);
        }
    }

    while (!small.empty() && !large.empty()) {
        uint32_t l = small.back();
        small.pop_back();
        uint32_t g = large.back();
        large.pop_back();

        (*outEntries)[l].threshold = static_cast<float>(std::clamp(scaled[l], 0.0, 1.0));
        (*outEntries)[l].alias = g;
        scaled[g] = (scaled[g] + scaled[l]) - 1.0;
        if (scaled[g] < 1.0) {
            small.push_back(g);
        } else {
            large.push_back(g);
        }
    }

    while (!large.empty()) {
        uint32_t g = large.back();
        large.pop_back();
        (*outEntries)[g].threshold = 1.0f;
        (*outEntries)[g].alias = g;
    }
    while (!small.empty()) {
        uint32_t l = small.back();
        small.pop_back();
        (*outEntries)[l].threshold = 1.0f;
        (*outEntries)[l].alias = l;
    }
}

void BuildTexturedAreaLightDists(const std::vector<HostTexture>& textures,
                                 std::vector<GpuAreaLight>* lights,
                                 std::vector<AliasEntry>* outEntries,
                                 std::vector<AliasTable2DDesc>* outDescs) {
    if (lights == nullptr || outEntries == nullptr || outDescs == nullptr) return;
    outEntries->clear();
    outDescs->clear();

    constexpr uint32_t kRes = 16u;
    constexpr uint32_t kCells = kRes * kRes;

    for (GpuAreaLight& l : *lights) {
        l.distId = -1;
        if (l.emissiveTexId < 0 || static_cast<size_t>(l.emissiveTexId) >= textures.size()) {
            continue;
        }
        const HostTexture& tex = textures[l.emissiveTexId];
        if (!tex.Valid() || (!tex.udim.Active() && (tex.width == 0u || tex.height == 0u))) {
            continue;
        }

        Vec3f baseRad = l.radiance;
        if (Luminance(baseRad) <= 0.0f && l.spdId >= 0) {
            baseRad = Vec3f(1.0f);
        }

        std::vector<float> cellWeights(kCells, 0.0f);
        double totalLum = 0.0;
        for (uint32_t iy = 0u; iy < kRes; ++iy) {
            for (uint32_t ix = 0u; ix < kRes; ++ix) {
                double cellSum = 0.0;
                for (uint32_t sy = 0u; sy < 2u; ++sy) {
                    for (uint32_t sx = 0u; sx < 2u; ++sx) {
                        float ux =
                            (static_cast<float>(ix) + (static_cast<float>(sx) + 0.5f) * 0.5f) /
                            static_cast<float>(kRes);
                        float uy =
                            (static_cast<float>(iy) + (static_cast<float>(sy) + 0.5f) * 0.5f) /
                            static_cast<float>(kRes);
                        Vec2f bary = SampleUniformTriangle({ux, uy});
                        float b0 = bary.x;
                        float b1 = bary.y;
                        float b2 = 1.0f - b0 - b1;
                        Vec2f uv = b0 * l.uv0 + b1 * l.uv1 + b2 * l.uv2;
                        Vec4f texCol =
                            tex.udim.Active()
                                ? SampleSceneTextureBilinear(textures, l.emissiveTexId, uv)
                                : SampleTextureWrappedHost(tex, uv);
                        Vec3f rad = baseRad * Vec3f(texCol.x, texCol.y, texCol.z);
                        cellSum += std::max(0.0, static_cast<double>(Luminance(rad)));
                    }
                }
                float cellAvg = static_cast<float>(cellSum * 0.25);
                cellWeights[iy * kRes + ix] = cellAvg;
                totalLum += static_cast<double>(cellAvg);
            }
        }

        double avgEmittedLum = totalLum / static_cast<double>(kCells);
        l.power =
            (l.IsDoubleSided() ? 2.0f : 1.0f) * kPi * l.area * static_cast<float>(avgEmittedLum);
        if (avgEmittedLum <= 1e-12) {
            continue;
        }

        float floorWeight = static_cast<float>(1e-4 * avgEmittedLum);
        for (float& w : cellWeights) {
            if (w < floorWeight) w = floorWeight;
        }

        std::vector<AliasEntry> entries;
        BuildAliasTable(cellWeights, &entries);
        uint32_t offset = static_cast<uint32_t>(outEntries->size());
        uint32_t descId = static_cast<uint32_t>(outDescs->size());
        outEntries->insert(outEntries->end(), entries.begin(), entries.end());
        outDescs->push_back(AliasTable2DDesc{offset, kRes, kRes, static_cast<float>(totalLum)});
        l.distId = static_cast<int32_t>(descId);
    }
}

float ComputePunctualLightPower(const GpuPunctualLight& pl, float sceneRadius) {
    float lum = std::max(0.0f, Luminance(pl.colorIntensity));
    auto type = static_cast<PunctualLightType>(pl.type);
    if (type == PunctualLightType::kDirectional) {
        return kPi * sceneRadius * sceneRadius * lum;
    }
    GpuPunctualLight copy = pl;
    return MakePunctualLightInfo(0u, copy).power;
}

LightBVHBuildResult BuildLightBVH(std::vector<GpuAreaLight> areaLights,
                                  std::vector<GpuPunctualLight> punctualLights,
                                  const std::vector<HostTexture>* textures) {
    LightBVHBuildResult res;
    if (textures != nullptr && !areaLights.empty()) {
        BuildTexturedAreaLightDists(*textures, &areaLights, &res.aliasEntries, &res.aliasDescs);
    }

    BuildDirectionalTables(punctualLights, &res.directionalLightIndices, &res.directionalCdf,
                           &res.directionalPmf);

    std::vector<LightInfo> infos;
    infos.reserve(areaLights.size() + punctualLights.size());
    for (uint32_t i = 0u; i < static_cast<uint32_t>(areaLights.size()); ++i) {
        areaLights[i].leafNodeIdx = 0xFFFFFFFFu;
        LightInfo info = MakeAreaLightInfo(i, areaLights[i]);
        res.totalPower += info.power;
        infos.push_back(info);
    }
    for (uint32_t i = 0u; i < static_cast<uint32_t>(punctualLights.size()); ++i) {
        punctualLights[i].leafNodeIdx = 0xFFFFFFFFu;
        auto type = static_cast<PunctualLightType>(punctualLights[i].type);
        if (type == PunctualLightType::kDirectional) {
            punctualLights[i].power = ComputePunctualLightPower(punctualLights[i], 1.0f);
            continue;
        }
        ProfileMetrics pm{};
        if (textures != nullptr) {
            pm = BuildPunctualProfileMetrics(*textures, &punctualLights[i], &res.aliasEntries,
                                             &res.aliasDescs);
        }
        LightInfo info = MakePunctualLightInfo(i, punctualLights[i], pm);
        res.totalPower += info.power;
        if ((info.flags & kLightNodeHasAnalytic) != 0u) {
            res.hasAnalyticLights = true;
        }
        infos.push_back(info);
    }

    if (!infos.empty()) {
        res.nodes.reserve(infos.size() * 2u);
        uint32_t maxDepth = 0u;
        BuildRecursive(infos, 0u, static_cast<uint32_t>(infos.size()), 0xFFFFFFFFu, 0u, maxDepth,
                       res.nodes, areaLights, punctualLights);
        res.maxDepth = maxDepth;
    }

    res.lights = std::move(areaLights);
    res.punctualLights = std::move(punctualLights);
    return res;
}

void LightBVHResource::BuildAndUpload(std::vector<GpuAreaLight> areaLights,
                                      std::vector<GpuPunctualLight> punctualLights,
                                      const std::vector<HostTexture>* textures) {
    UploadPrebuilt(BuildLightBVH(std::move(areaLights), std::move(punctualLights), textures));
}

void LightBVHResource::Refit(const std::vector<GpuAreaLight>& updatedArea,
                             const std::vector<GpuPunctualLight>& updatedPunctual) {
    if (updatedArea.size() != hostLights_.size() ||
        updatedPunctual.size() != hostPunctualLights_.size()) {
        BuildAndUpload(updatedArea, updatedPunctual, nullptr);
        return;
    }

    for (size_t i = 0; i < updatedArea.size(); ++i) {
        uint32_t savedLeaf = hostLights_[i].leafNodeIdx;
        uint32_t savedTrailLen = hostLights_[i].TrailLen();
        int32_t savedDistId = hostLights_[i].distId;
        int32_t oldEmissiveTexId = hostLights_[i].emissiveTexId;
        float oldArea = hostLights_[i].area;
        float oldPower = hostLights_[i].power;

        hostLights_[i] = updatedArea[i];
        hostLights_[i].leafNodeIdx = savedLeaf;
        hostLights_[i].SetTrailLen(savedTrailLen);
        if (updatedArea[i].emissiveTexId == oldEmissiveTexId) {
            if (updatedArea[i].distId < 0 && savedDistId >= 0) {
                hostLights_[i].distId = savedDistId;
                if (oldArea > 1e-12f && oldPower >= 0.0f) {
                    hostLights_[i].power = oldPower * (hostLights_[i].area / oldArea);
                }
            }
        } else {
            hostLights_[i].distId = -1;
        }
    }

    std::vector<ProfileMetrics> refitPm(updatedPunctual.size());
    for (size_t i = 0; i < updatedPunctual.size(); ++i) {
        uint32_t savedLeaf = hostPunctualLights_[i].leafNodeIdx;
        int32_t savedDist = hostPunctualLights_[i].profileDistId;
        float oldPower = hostPunctualLights_[i].power;
        float oldBase = ComputeBasePunctualPower(hostPunctualLights_[i]);
        uint32_t oldTexId = hostPunctualLights_[i].profileTexIdPlusOne;
        float oldCosE = (savedLeaf < hostNodes_.size()) ? hostNodes_[savedLeaf].cosThetaE : -1.0f;

        hostPunctualLights_[i] = updatedPunctual[i];
        hostPunctualLights_[i].leafNodeIdx = savedLeaf;
        if (hostPunctualLights_[i].profileTexIdPlusOne > 0u &&
            hostPunctualLights_[i].profileTexIdPlusOne == oldTexId) {
            if (hostPunctualLights_[i].profileDistId < 0) {
                hostPunctualLights_[i].profileDistId = savedDist;
            }
            if (oldBase > 1e-12f && oldPower >= 0.0f) {
                refitPm[i].fluxScale = oldPower / oldBase;
            }
            if ((hostPunctualLights_[i].flags & kPunctualFlagGobo) == 0u && oldCosE > -0.99f) {
                refitPm[i].cosThetaE = oldCosE;
                refitPm[i].hasCosThetaE = true;
            }
        }
    }

    BuildDirectionalTables(hostPunctualLights_, &hostDirIndices_, &hostDirCdf_, &hostDirPmf_);

    totalPower_ = 0.0f;
    hasAnalyticLights_ = false;
    for (int idx = static_cast<int>(hostNodes_.size()) - 1; idx >= 0; --idx) {
        LightBVHNode& node = hostNodes_[idx];
        if (node.isLeaf == 1u) {
            uint32_t lid = node.leftOrLight;
            LightInfo info = MakeAreaLightInfo(lid, hostLights_[lid]);
            node.bounds = info.bounds;
            node.axis = info.cone.axis;
            node.cosThetaO = info.cone.cosThetaO;
            node.cosThetaE = info.cone.cosThetaE;
            node.phi = info.power;
            node.flags = info.flags;
            totalPower_ += info.power;
        } else if (node.isLeaf == 2u) {
            uint32_t pid = node.leftOrLight;
            LightInfo info = MakePunctualLightInfo(pid, hostPunctualLights_[pid], refitPm[pid]);
            node.bounds = info.bounds;
            node.axis = info.cone.axis;
            node.cosThetaO = info.cone.cosThetaO;
            node.cosThetaE = info.cone.cosThetaE;
            node.phi = info.power;
            node.flags = info.flags;
            totalPower_ += info.power;
            if ((info.flags & kLightNodeHasAnalytic) != 0u) hasAnalyticLights_ = true;
        } else {
            uint32_t leftIdx = static_cast<uint32_t>(idx) + 1u;
            uint32_t rightIdx = node.leftOrLight;
            const LightBVHNode& L = hostNodes_[leftIdx];
            const LightBVHNode& R = hostNodes_[rightIdx];
            node.bounds = L.bounds;
            node.bounds.Expand(R.bounds);
            LightCone cL{L.axis, L.cosThetaO, L.cosThetaE};
            LightCone cR{R.axis, R.cosThetaO, R.cosThetaE};
            LightCone merged = UnionCones(cL, cR);
            node.axis = merged.axis;
            node.cosThetaO = merged.cosThetaO;
            node.cosThetaE = merged.cosThetaE;
            node.phi = L.phi + R.phi;
            node.flags = L.flags | R.flags;
            if ((node.flags & kLightNodeHasAnalytic) != 0u) hasAnalyticLights_ = true;
        }
    }

    dNodes_.Upload(hostNodes_);
    dLights_.Upload(hostLights_);
    dPunctualLights_.Upload(hostPunctualLights_);
    dDirIndices_.Upload(hostDirIndices_);
    dDirCdf_.Upload(hostDirCdf_);
    dDirPmf_.Upload(hostDirPmf_);
}

void LightBVHResource::UploadPrebuilt(LightBVHBuildResult&& built) {
    hostNodes_ = std::move(built.nodes);
    hostLights_ = std::move(built.lights);
    hostPunctualLights_ = std::move(built.punctualLights);
    hostAliasEntries_ = std::move(built.aliasEntries);
    hostAliasDescs_ = std::move(built.aliasDescs);
    hostDirIndices_ = std::move(built.directionalLightIndices);
    hostDirCdf_ = std::move(built.directionalCdf);
    hostDirPmf_ = std::move(built.directionalPmf);
    totalPower_ = built.totalPower;
    maxDepth_ = built.maxDepth;
    hasAnalyticLights_ = built.hasAnalyticLights;

    dNodes_.Upload(hostNodes_);
    dLights_.Upload(hostLights_);
    dPunctualLights_.Upload(hostPunctualLights_);
    dAliasEntries_.Upload(hostAliasEntries_);
    dAliasDescs_.Upload(hostAliasDescs_);
    dDirIndices_.Upload(hostDirIndices_);
    dDirCdf_.Upload(hostDirCdf_);
    dDirPmf_.Upload(hostDirPmf_);
}

float LightBVHResource::ComputeDirectionalPower(float sceneRadius) const {
    double sum = 0.0;
    for (uint32_t idx : hostDirIndices_) {
        if (idx < hostPunctualLights_.size()) {
            sum += static_cast<double>(
                ComputePunctualLightPower(hostPunctualLights_[idx], sceneRadius));
        }
    }
    return static_cast<float>(sum);
}

} // namespace pbrt
