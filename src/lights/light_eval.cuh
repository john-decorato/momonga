#pragma once

#include "core/math.cuh"
#include "lights/light_bvh.cuh"
#include "sampling/distributions.cuh"

namespace pbrt {

// Trig-free clamped angle subtraction helpers (Conty Estevez & Kulla 2018)
PBRT_HD float CosSubClamped(float cosA, float sinA, float cosB, float sinB) {
    return (cosA >= cosB) ? 1.0f : (cosA * cosB + sinA * sinB);
}

PBRT_HD float SinSubClamped(float cosA, float sinA, float cosB, float sinB) {
    return (cosA >= cosB) ? 0.0f : fmaxf(0.0f, sinA * cosB - cosA * sinB);
}

// Conty Estevez & Kulla (2018) Light BVH importance metric at shading point (p, n)
PBRT_HD float LightClusterImportance(const LightBVHNode& node, const Point3f& p, const Normal3f& n,
                                     bool hasNormal) {
    if (node.phi <= 0.0f) return 0.0f;

    Point3f center = node.bounds.Centroid();
    Vec3f halfDiag = 0.5f * node.bounds.Diagonal();
    float rBound = Length(halfDiag);

    Vec3f pc = center - p;
    float d2 = LengthSquared(pc);
    float d = sqrtf(d2);
    float dMin = fmaxf(d - rBound, 0.5f * rBound);
    dMin = fmaxf(dMin, 1e-3f);

    float sinThetaU = (d > 1e-5f) ? Clamp(rBound / d, 0.0f, 1.0f) : 1.0f;
    float cosThetaU = sqrtf(fmaxf(0.0f, 1.0f - sinThetaU * sinThetaU));

    float cosFactor = 1.0f;
    if (hasNormal && d > 1e-5f) {
        Vec3f dir = pc / d;
        float cosThetaI = Clamp(Dot(n, dir), -1.0f, 1.0f);
        float sinThetaI = sqrtf(fmaxf(0.0f, 1.0f - cosThetaI * cosThetaI));
        cosFactor = fmaxf(0.0f, CosSubClamped(cosThetaI, sinThetaI, cosThetaU, sinThetaU));
    }

    float emitFactor = 1.0f;
    if (d > 1e-5f && node.cosThetaO > -0.99f) {
        Vec3f toP = -pc / d;
        float cosTheta = Clamp(Dot(node.axis, toP), -1.0f, 1.0f);
        float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - cosTheta * cosTheta));
        float cosThetaO = Clamp(node.cosThetaO, -1.0f, 1.0f);
        float sinThetaO = sqrtf(fmaxf(0.0f, 1.0f - cosThetaO * cosThetaO));

        float cosSubO = CosSubClamped(cosTheta, sinTheta, cosThetaO, sinThetaO);
        float sinSubO = SinSubClamped(cosTheta, sinTheta, cosThetaO, sinThetaO);
        emitFactor = fmaxf(0.0f, CosSubClamped(cosSubO, sinSubO, cosThetaU, sinThetaU));
    }

    float imp = node.phi * cosFactor * emitFactor / (dMin * dMin);
    return fmaxf(imp, 1e-8f * node.phi);
}

struct LightSampleResult {
    uint32_t lightIdx = 0;
    float pmf = 0.0f;
    Point3f lightPoint;
    Normal3f lightNormal;
    Vec3f radiance;
    Vec2f uv{0.0f, 0.0f};
    int32_t emissiveTexId = -1;
    float areaPdf = 0.0f; // solid-angle PDF at shading point p
    bool valid = false;
};

PBRT_HD LightSampleResult SampleLightBVH(const LightBVHNode* __restrict__ nodes,
                                         const GpuAreaLight* __restrict__ lights,
                                         uint32_t nodeCount, const Point3f& p, const Normal3f& n,
                                         bool hasNormal, float uSelect, const Vec2f& uPos) {
    LightSampleResult res;
    if (nodes == nullptr || nodeCount == 0) return res;

    uint32_t nodeIdx = 0;
    float pmf = 1.0f;
    float u = uSelect;

    while (nodes[nodeIdx].isLeaf == 0u) {
        uint32_t leftIdx = nodeIdx + 1u;
        uint32_t rightIdx = nodes[nodeIdx].leftOrLight;
        float wL = LightClusterImportance(nodes[leftIdx], p, n, hasNormal);
        float wR = LightClusterImportance(nodes[rightIdx], p, n, hasNormal);
        float sum = wL + wR;
        float pL = (sum > 0.0f) ? (wL / sum) : 0.5f;

        if (u < pL) {
            u = u / fmaxf(pL, 1e-6f);
            pmf *= pL;
            nodeIdx = leftIdx;
        } else {
            float pR = 1.0f - pL;
            u = (u - pL) / fmaxf(pR, 1e-6f);
            pmf *= pR;
            nodeIdx = rightIdx;
        }
    }

    uint32_t lightIdx = nodes[nodeIdx].leftOrLight;
    const GpuAreaLight& light = lights[lightIdx];
    Vec2f bary = SampleUniformTriangle(uPos);
    float b0 = bary.x;
    float b1 = bary.y;
    float b2 = 1.0f - b0 - b1;

    Point3f lp = b0 * light.v0 + b1 * light.v1 + b2 * light.v2;
    Vec3f toLight = lp - p;
    float dist2 = LengthSquared(toLight);
    if (dist2 <= 1e-10f) return res;
    float dist = sqrtf(dist2);
    Vec3f wi = toLight / dist;
    float dotLight = Dot(light.normal, -wi);
    float cosLight = light.IsDoubleSided() ? fabsf(dotLight) : dotLight;
    if (cosLight <= 0.0f) return res;

    float areaPdf = 1.0f / fmaxf(light.area, 1e-10f);
    float solidAnglePdf = pmf * areaPdf * dist2 / cosLight;
    if (solidAnglePdf <= 1e-10f) return res;

    res.lightIdx = lightIdx;
    res.pmf = pmf;
    res.lightPoint = lp;
    res.lightNormal = (light.IsDoubleSided() && dotLight < 0.0f) ? -light.normal : light.normal;
    res.radiance = light.radiance;
    res.uv = b0 * light.uv0 + b1 * light.uv1 + b2 * light.uv2;
    res.emissiveTexId = light.emissiveTexId;
    res.areaPdf = solidAnglePdf;
    res.valid = true;
    return res;
}

PBRT_HD float LightBVHPmf(const LightBVHNode* __restrict__ nodes,
                          const GpuAreaLight* __restrict__ lights, uint32_t nodeCount,
                          const Point3f& p, const Normal3f& n, bool hasNormal, uint32_t lightIdx) {
    if (nodes == nullptr || nodeCount == 0) return 0.0f;
    const GpuAreaLight& light = lights[lightIdx];
    uint64_t trail = light.BitTrail();
    uint32_t rawLen = light.TrailLen();
    uint32_t len = (rawLen < 64u) ? rawLen : 64u;

    uint32_t nodeIdx = 0;
    float pmf = 1.0f;
    for (uint32_t d = 0; d < len; ++d) {
        if (nodes[nodeIdx].isLeaf != 0u) break;
        uint32_t leftIdx = nodeIdx + 1u;
        uint32_t rightIdx = nodes[nodeIdx].leftOrLight;
        float wL = LightClusterImportance(nodes[leftIdx], p, n, hasNormal);
        float wR = LightClusterImportance(nodes[rightIdx], p, n, hasNormal);
        float sum = wL + wR;
        float pL = (sum > 0.0f) ? (wL / sum) : 0.5f;

        if ((trail & (1ull << d)) == 0ull) {
            pmf *= pL;
            nodeIdx = leftIdx;
        } else {
            pmf *= (1.0f - pL);
            nodeIdx = rightIdx;
        }
    }
    return pmf;
}

struct PunctualSampleResult {
    Vec3f wi;
    Vec3f radiance;
    float tMax = kInfinity;
    float pdf = 1.0f;
    Point3f shadowOrig;
    bool isDelta = true;
    bool valid = false;
};

#if defined(__CUDA_ARCH__)
#define PBRT_DEVICE_COLD __device__ __noinline__
#else
#define PBRT_DEVICE_COLD inline
#endif

PBRT_DEVICE_COLD Vec3f EvalPhotometricProfile(const GpuPunctualLight& light,
                                              const Vec3f& dirFromLight,
                                              const cudaTextureObject_t* textures,
                                              uint32_t textureCount) {
#if defined(__CUDA_ARCH__)
    int32_t texId = light.ProfileTexId();
    if (texId < 0 || textures == nullptr || static_cast<uint32_t>(texId) >= textureCount) {
        return Vec3f(1.0f);
    }
    Vec3f fwd = (LengthSquared(light.direction) > 1e-8f) ? Normalize(light.direction)
                                                         : Vec3f(0.0f, -1.0f, 0.0f);
    Frame f = Frame::FromZ(fwd);
    Vec3f local = f.ToLocal(dirFromLight);
    if ((light.flags & kPunctualFlagGobo) != 0u) {
        if (local.z <= 1e-5f) return Vec3f(0.0f);
        float cosO = Clamp(light.cosOuter, 0.01f, 0.9999f);
        float tanO = sqrtf(fmaxf(1e-6f, 1.0f - cosO * cosO)) / cosO;
        float u = 0.5f + 0.5f * (local.x / (local.z * tanO));
        float v = 0.5f + 0.5f * (local.y / (local.z * tanO));
        if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) return Vec3f(0.0f);
        float4 c = tex2D<float4>(textures[texId], u, v);
        return Vec3f(c.x, c.y, c.z);
    }
    float theta = acosf(Clamp(local.z, -1.0f, 1.0f));
    float phi = atan2f(local.y, local.x);
    if (phi < 0.0f) phi += 2.0f * kPi;
    float u = phi * kInv2Pi;
    float v = theta * kInvPi;
    float4 c = tex2D<float4>(textures[texId], u, v);
    return Vec3f(c.x, c.y, c.z);
#else
    (void)light;
    (void)dirFromLight;
    (void)textures;
    (void)textureCount;
    return Vec3f(1.0f);
#endif
}

PBRT_DEVICE_COLD PunctualSampleResult SampleAnalyticAreaLightDist(const GpuPunctualLight& light,
                                                                  const Point3f& p, float errDist,
                                                                  const Normal3f& ng,
                                                                  const Vec2f& uShape) {
    PunctualSampleResult res;
    auto type = static_cast<PunctualLightType>(light.type);
    if (type == PunctualLightType::kSphere) {
        float r = light.radius;
        if (r > 1e-5f) {
            Vec3f toCenter = light.position - p;
            float d2 = LengthSquared(toCenter);
            float r2 = r * r;
            if (d2 <= r2 + 1e-6f) return res;
            float d = sqrtf(d2);
            Vec3f wc = toCenter / d;
            float sinThetaMax2 = Clamp(r2 / d2, 0.0f, 1.0f);
            float cosThetaMax = sqrtf(fmaxf(0.0f, 1.0f - sinThetaMax2));
            float solidAngle = 2.0f * kPi * fmaxf(1e-7f, 1.0f - cosThetaMax);
            float cosTheta = (1.0f - uShape.x) + uShape.x * cosThetaMax;
            float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - cosTheta * cosTheta));
            float phi = 2.0f * kPi * uShape.y;
            Frame f = Frame::FromZ(wc);
            Vec3f wi =
                Normalize(f.ToWorld(Vec3f(sinTheta * cosf(phi), sinTheta * sinf(phi), cosTheta)));
            float disc = fmaxf(0.0f, r2 - d2 * sinTheta * sinTheta);
            float hitDist = fmaxf(1e-4f, d * cosTheta - sqrtf(disc));
            Point3f lp = p + wi * hitDist;
            Point3f sOrig = OffsetRayOriginDist(p, errDist, ng, wi);
            float segLen = Length(lp - sOrig);
            if (segLen <= 1e-4f) return res;
            res.wi = Normalize(lp - sOrig);
            res.radiance = light.colorIntensity;
            res.tMax = segLen * 0.999f;
            res.pdf = 1.0f / solidAngle;
            res.shadowOrig = sOrig;
            res.isDelta = false;
            res.valid = (Luminance(res.radiance) > 0.0f);
            return res;
        }
    }

    if (type == PunctualLightType::kDisk) {
        float r = light.radius;
        if (r > 1e-5f) {
            Vec3f nLight = Normalize(light.direction);
            Frame f = Frame::FromZ(nLight);
            Vec2f dDisk = r * SampleConcentricDisk(uShape);
            Point3f lp = light.position + f.x * dDisk.x + f.y * dDisk.y;
            Vec3f toL = lp - p;
            float dist2 = LengthSquared(toL);
            if (dist2 <= 1e-8f) return res;
            Vec3f dirEst = toL / sqrtf(dist2);
            Point3f sOrig = OffsetRayOriginDist(p, errDist, ng, dirEst);
            Vec3f seg = lp - sOrig;
            float seg2 = LengthSquared(seg);
            if (seg2 <= 1e-8f) return res;
            float segLen = sqrtf(seg2);
            Vec3f wi = seg / segLen;
            float dotL = Dot(nLight, -wi);
            float cosL = ((light.flags & kPunctualFlagDoubleSided) != 0u) ? fabsf(dotL) : dotL;
            if (cosL <= 1e-6f) return res;
            float area = kPi * r * r;
            res.wi = wi;
            res.radiance = light.colorIntensity;
            res.tMax = segLen * 0.999f;
            res.pdf = seg2 / (area * cosL);
            res.shadowOrig = sOrig;
            res.isDelta = false;
            res.valid = (res.pdf > 1e-8f && Luminance(res.radiance) > 0.0f);
            return res;
        }
    }

    if (type == PunctualLightType::kQuad) {
        float exLen = Length(light.edgeU);
        float eyLen = Length(light.edgeV);
        if (exLen > 1e-5f && eyLen > 1e-5f) {
            Vec3f ax = light.edgeU / exLen;
            Vec3f ayRaw = light.edgeV / eyLen;
            Vec3f az = Normalize(Cross(ax, ayRaw));
            Vec3f ay = Normalize(Cross(az, ax));
            Vec3f d = light.position - p;
            float x0 = Dot(d, ax);
            float y0 = Dot(d, ay);
            float z0 = Dot(d, az);
            if (fabsf(z0) <= 1e-5f) return res;
            if (z0 > 0.0f) {
                if ((light.flags & kPunctualFlagDoubleSided) == 0u) return res;
                az = -az;
                z0 = -z0;
            }
            float x1 = x0 + exLen;
            float y1 = y0 + eyLen;
            float z = z0;

            Vec3f v00(x0, y0, z);
            Vec3f v10(x1, y0, z);
            Vec3f v11(x1, y1, z);
            Vec3f v01(x0, y1, z);
            Vec3f n0 = Normalize(Cross(v00, v10));
            Vec3f n1 = Normalize(Cross(v10, v11));
            Vec3f n2 = Normalize(Cross(v11, v01));
            Vec3f n3 = Normalize(Cross(v01, v00));

            float g0 = acosf(Clamp(-Dot(n0, n1), -1.0f, 1.0f));
            float g1 = acosf(Clamp(-Dot(n1, n2), -1.0f, 1.0f));
            float g2 = acosf(Clamp(-Dot(n2, n3), -1.0f, 1.0f));
            float g3 = acosf(Clamp(-Dot(n3, n0), -1.0f, 1.0f));
            float solidAngle = g0 + g1 + g2 + g3 - 2.0f * kPi;
            if (solidAngle <= 1e-7f) return res;

            float b0 = n0.z;
            float b1 = n2.z;
            float b0sq = b0 * b0;
            float k = 2.0f * kPi - g2 - g3;
            float au = uShape.x * solidAngle + k;
            float sinAu = sinf(au);
            if (fabsf(sinAu) <= 1e-6f) sinAu = (sinAu >= 0.0f) ? 1e-6f : -1e-6f;
            float fu = (cosf(au) * b0 - b1) / sinAu;
            float cu = Clamp((fu >= 0.0f ? 1.0f : -1.0f) / sqrtf(fu * fu + b0sq), -1.0f, 1.0f);
            float xu = Clamp(-(cu * z) / sqrtf(fmaxf(1e-12f, 1.0f - cu * cu)), x0, x1);
            float dVal = sqrtf(xu * xu + z * z);
            float h0 = y0 / sqrtf(dVal * dVal + y0 * y0);
            float h1 = y1 / sqrtf(dVal * dVal + y1 * y1);
            float hv = h0 + uShape.y * (h1 - h0);
            float hv2 = hv * hv;
            float yv = (hv2 < 1.0f - 1e-12f) ? (hv * dVal) / sqrtf(1.0f - hv2) : y1;
            yv = Clamp(yv, y0, y1);

            Point3f lp = p + ax * xu + ay * yv + az * z;
            Vec3f dirEst = Normalize(lp - p);
            Point3f sOrig = OffsetRayOriginDist(p, errDist, ng, dirEst);
            Vec3f seg = lp - sOrig;
            float segLen = Length(seg);
            if (segLen <= 1e-4f) return res;

            res.wi = seg / segLen;
            res.radiance = light.colorIntensity;
            res.tMax = segLen * 0.999f;
            res.pdf = 1.0f / solidAngle;
            res.shadowOrig = sOrig;
            res.isDelta = false;
            res.valid = (Luminance(res.radiance) > 0.0f);
            return res;
        }
    }
    return res;
}

#undef PBRT_DEVICE_COLD

PBRT_HD PunctualSampleResult SamplePunctualLightDist(const GpuPunctualLight& light,
                                                     const Point3f& p, float errDist,
                                                     const Normal3f& ng, const Vec2f& uShape,
                                                     const cudaTextureObject_t* textures,
                                                     uint32_t textureCount) {
    PunctualSampleResult res;
    auto type = static_cast<PunctualLightType>(light.type);
    if (type == PunctualLightType::kDirectional) {
        res.wi = -light.direction;
        res.radiance = light.colorIntensity;
        res.tMax = kInfinity;
        res.pdf = 1.0f;
        res.isDelta = true;
        res.shadowOrig = OffsetRayOriginDist(p, errDist, ng, res.wi);
        res.valid = (Luminance(res.radiance) > 0.0f);
        return res;
    }

    if (type == PunctualLightType::kSphere || type == PunctualLightType::kDisk ||
        type == PunctualLightType::kQuad) {
        return SampleAnalyticAreaLightDist(light, p, errDist, ng, uShape);
    }

    Vec3f toLight = light.position - p;
    float dist = Length(toLight);
    if (dist <= 1e-4f) return res;
    Vec3f dirEst = toLight / dist;
    Point3f shadowOrig = OffsetRayOriginDist(p, errDist, ng, dirEst);
    Vec3f seg = light.position - shadowOrig;
    float segLen = Length(seg);
    if (segLen <= 1e-4f) return res;

    Vec3f wi = seg / segLen;
    float att = 1.0f / (segLen * segLen);
    if (light.range > 0.0f) {
        float r = segLen / light.range;
        float r2 = r * r;
        float w = Clamp(1.0f - r2 * r2, 0.0f, 1.0f);
        att *= w * w;
    }
    if (type == PunctualLightType::kSpot) {
        float cosAngle = Dot(light.direction, -wi);
        float angleScale = 1.0f / fmaxf(0.001f, light.cosInner - light.cosOuter);
        float spot = Clamp((cosAngle - light.cosOuter) * angleScale, 0.0f, 1.0f);
        att *= spot * spot;
    }

    Vec3f profile = EvalPhotometricProfile(light, -wi, textures, textureCount);
    res.wi = wi;
    res.radiance = light.colorIntensity * profile * att;
    res.tMax = segLen * 0.999f;
    res.pdf = 1.0f;
    res.shadowOrig = shadowOrig;
    res.isDelta = true;
    res.valid = (att > 0.0f && Luminance(res.radiance) > 0.0f);
    return res;
}

PBRT_HD PunctualSampleResult SamplePunctualLightDist(const GpuPunctualLight& light,
                                                     const Point3f& p, float errDist,
                                                     const Normal3f& ng) {
    return SamplePunctualLightDist(light, p, errDist, ng, Vec2f(0.5f, 0.5f), nullptr, 0u);
}

PBRT_HD PunctualSampleResult SamplePunctualLight(const GpuPunctualLight& light, const Point3f& p,
                                                 const Vec3f& pErr, const Normal3f& ng) {
    return SamplePunctualLightDist(light, p, Dot(Abs(ng), pErr), ng);
}

// Smooth physically-inspired gradient studio/sky environment light
PBRT_HD Vec3f EvaluateEnvLight(const Vec3f& dir, bool enableSky, float intensity) {
    if (!enableSky) return Vec3f(0.0f);
    float t = Clamp(0.5f * (dir.y + 1.0f), 0.0f, 1.0f);
    Vec3f ground(0.06f, 0.06f, 0.07f);
    Vec3f horizon(0.55f, 0.62f, 0.72f);
    Vec3f zenith(0.18f, 0.34f, 0.65f);
    Vec3f sky =
        (t < 0.5f) ? Lerp(t * 2.0f, ground, horizon) : Lerp((t - 0.5f) * 2.0f, horizon, zenith);
    return sky * intensity;
}

} // namespace pbrt
