#pragma once

#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

enum class ProceduralNodeType : uint32_t {
    kChecker3D = 0u,
    kPerlin3D = 1u,
    kFbm3D = 2u,
    kVoronoi3D = 3u,
    kTriplanar = 4u,
    kColorRamp = 5u,
    kMix = 6u,
    kMath = 7u,
};

struct alignas(16) GpuProceduralNode {
    uint32_t type = 0u;
    int32_t inputA = -1;
    int32_t inputB = -1;
    uint32_t octaves = 4u;

    Vec3f colorA{0.1f, 0.1f, 0.1f};
    float scale = 1.0f;

    Vec3f colorB{0.9f, 0.9f, 0.9f};
    float lacunarity = 2.0f;

    Vec3f offset{0.0f, 0.0f, 0.0f};
    float gain = 0.5f;

    float param0 = 0.0f;
    float param1 = 1.0f;
    int32_t texId = -1;
    uint32_t mode = 0u;
};
static_assert(sizeof(GpuProceduralNode) == 80, "GpuProceduralNode must be 80 bytes");
static_assert(alignof(GpuProceduralNode) == 16, "GpuProceduralNode must be 16-byte aligned");

PBRT_HD uint32_t HashGrid3(int ix, int iy, int iz) {
    uint32_t h = static_cast<uint32_t>(ix) * 73856093u ^ static_cast<uint32_t>(iy) * 19349663u ^
                 static_cast<uint32_t>(iz) * 83492791u;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

PBRT_HD float GradDot3(uint32_t hash, float x, float y, float z) {
    uint32_t h = hash & 15u;
    float u = (h < 8u) ? x : y;
    float v = (h < 4u) ? y : ((h == 12u || h == 14u) ? x : z);
    return (((h & 1u) == 0u) ? u : -u) + (((h & 2u) == 0u) ? v : -v);
}

PBRT_HD float FadeCurve(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

PBRT_HD float PerlinNoise3D(const Point3f& p) {
    float fx = floorf(p.x);
    float fy = floorf(p.y);
    float fz = floorf(p.z);
    int X = static_cast<int>(fx);
    int Y = static_cast<int>(fy);
    int Z = static_cast<int>(fz);
    float x = p.x - fx;
    float y = p.y - fy;
    float z = p.z - fz;
    float u = FadeCurve(x);
    float v = FadeCurve(y);
    float w = FadeCurve(z);

    float n000 = GradDot3(HashGrid3(X, Y, Z), x, y, z);
    float n100 = GradDot3(HashGrid3(X + 1, Y, Z), x - 1.0f, y, z);
    float n010 = GradDot3(HashGrid3(X, Y + 1, Z), x, y - 1.0f, z);
    float n110 = GradDot3(HashGrid3(X + 1, Y + 1, Z), x - 1.0f, y - 1.0f, z);
    float n001 = GradDot3(HashGrid3(X, Y, Z + 1), x, y, z - 1.0f);
    float n101 = GradDot3(HashGrid3(X + 1, Y, Z + 1), x - 1.0f, y, z - 1.0f);
    float n011 = GradDot3(HashGrid3(X, Y + 1, Z + 1), x, y - 1.0f, z - 1.0f);
    float n111 = GradDot3(HashGrid3(X + 1, Y + 1, Z + 1), x - 1.0f, y - 1.0f, z - 1.0f);

    float nx00 = Lerp(u, n000, n100);
    float nx10 = Lerp(u, n010, n110);
    float nx01 = Lerp(u, n001, n101);
    float nx11 = Lerp(u, n011, n111);
    float nxy0 = Lerp(v, nx00, nx10);
    float nxy1 = Lerp(v, nx01, nx11);
    return Clamp(0.5f + 0.5f * Lerp(w, nxy0, nxy1), 0.0f, 1.0f);
}

PBRT_HD float FbmNoise3D(const Point3f& p, uint32_t octaves, float lacunarity, float gain) {
    uint32_t oct = (octaves < 1u) ? 1u : ((octaves > 8u) ? 8u : octaves);
    float amp = 0.5f;
    float sum = 0.0f;
    float norm = 0.0f;
    Point3f q = p;
    for (uint32_t o = 0u; o < oct; ++o) {
        sum += amp * PerlinNoise3D(q);
        norm += amp;
        q = Point3f(q.x * lacunarity, q.y * lacunarity, q.z * lacunarity);
        amp *= gain;
    }
    return Clamp(sum / fmaxf(1e-6f, norm), 0.0f, 1.0f);
}

PBRT_HD float Voronoi3D(const Point3f& p) {
    float fx = floorf(p.x);
    float fy = floorf(p.y);
    float fz = floorf(p.z);
    int ix = static_cast<int>(fx);
    int iy = static_cast<int>(fy);
    int iz = static_cast<int>(fz);
    float fxLocal = p.x - fx;
    float fyLocal = p.y - fy;
    float fzLocal = p.z - fz;

    float minD2 = 10.0f;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                uint32_t h = HashGrid3(ix + dx, iy + dy, iz + dz);
                float jx = static_cast<float>(h & 0xFFu) * (1.0f / 255.0f);
                float jy = static_cast<float>((h >> 8u) & 0xFFu) * (1.0f / 255.0f);
                float jz = static_cast<float>((h >> 16u) & 0xFFu) * (1.0f / 255.0f);
                float rx = static_cast<float>(dx) + jx - fxLocal;
                float ry = static_cast<float>(dy) + jy - fyLocal;
                float rz = static_cast<float>(dz) + jz - fzLocal;
                minD2 = fminf(minD2, rx * rx + ry * ry + rz * rz);
            }
        }
    }
    return Clamp(sqrtf(minD2), 0.0f, 1.0f);
}

PBRT_HD float Checker3D(const Point3f& p) {
    int ix = static_cast<int>(floorf(p.x + 1e-4f));
    int iy = static_cast<int>(floorf(p.y + 1e-4f));
    int iz = static_cast<int>(floorf(p.z + 1e-4f));
    return (((ix + iy + iz) & 1) == 0) ? 1.0f : 0.0f;
}

PBRT_HD Vec3f EvalSingleProceduralLeaf(const GpuProceduralNode& n, const Point3f& worldPos,
                                       const Normal3f& worldNormal,
                                       const cudaTextureObject_t* textures, uint32_t textureCount) {
    Point3f q(worldPos.x * n.scale + n.offset.x, worldPos.y * n.scale + n.offset.y,
              worldPos.z * n.scale + n.offset.z);
    auto type = static_cast<ProceduralNodeType>(n.type);
    if (type == ProceduralNodeType::kChecker3D) {
        float c = Checker3D(q);
        return Lerp(c, n.colorA, n.colorB);
    }
    if (type == ProceduralNodeType::kPerlin3D) {
        float t = PerlinNoise3D(q);
        return Lerp(t, n.colorA, n.colorB);
    }
    if (type == ProceduralNodeType::kFbm3D) {
        float t = (n.mode == 1u)
                      ? (0.5f + 0.5f * sinf(q.x * 2.5f +
                                            5.0f * FbmNoise3D(q, n.octaves, n.lacunarity, n.gain)))
                      : FbmNoise3D(q, n.octaves, n.lacunarity, n.gain);
        return Lerp(Clamp(t, 0.0f, 1.0f), n.colorA, n.colorB);
    }
    if (type == ProceduralNodeType::kVoronoi3D) {
        float t = Voronoi3D(q);
        return Lerp(t, n.colorA, n.colorB);
    }
    if (type == ProceduralNodeType::kTriplanar) {
        Vec3f w(fabsf(worldNormal.x), fabsf(worldNormal.y), fabsf(worldNormal.z));
        float wSum = fmaxf(1e-6f, w.x + w.y + w.z);
        w = w * (1.0f / wSum);
#if defined(__CUDA_ARCH__)
        if (n.texId >= 0 && static_cast<uint32_t>(n.texId) < textureCount && textures != nullptr) {
            cudaTextureObject_t tex = textures[n.texId];
            float4 sx = tex2D<float4>(tex, q.y, q.z);
            float4 sy = tex2D<float4>(tex, q.x, q.z);
            float4 sz = tex2D<float4>(tex, q.x, q.y);
            return Vec3f(sx.x, sx.y, sx.z) * w.x + Vec3f(sy.x, sy.y, sy.z) * w.y +
                   Vec3f(sz.x, sz.y, sz.z) * w.z;
        }
#else
        (void)textures;
        (void)textureCount;
#endif
        float f = Checker3D(q) * w.y + PerlinNoise3D(q) * (w.x + w.z);
        return Lerp(Clamp(f, 0.0f, 1.0f), n.colorA, n.colorB);
    }
    return n.colorA;
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    Vec3f
    EvalProceduralNode(const GpuProceduralNode* nodes, uint32_t nodeCount, int32_t startIdx,
                       const Point3f& worldPos, const Normal3f& worldNormal,
                       const cudaTextureObject_t* textures, uint32_t textureCount) {
    if (nodes == nullptr || startIdx < 0 || static_cast<uint32_t>(startIdx) >= nodeCount) {
        return Vec3f(1.0f);
    }
    const GpuProceduralNode root = nodes[startIdx];
    auto type = static_cast<ProceduralNodeType>(root.type);
    if (type == ProceduralNodeType::kColorRamp) {
        Vec3f inV = (root.inputA >= 0 && static_cast<uint32_t>(root.inputA) < nodeCount)
                        ? EvalSingleProceduralLeaf(nodes[root.inputA], worldPos, worldNormal,
                                                   textures, textureCount)
                        : Vec3f(PerlinNoise3D(worldPos * root.scale + root.offset));
        float t = Clamp((Luminance(inV) - root.param0) / fmaxf(1e-5f, root.param1 - root.param0),
                        0.0f, 1.0f);
        return Lerp(t, root.colorA, root.colorB);
    }
    if (type == ProceduralNodeType::kMix) {
        Vec3f a = (root.inputA >= 0 && static_cast<uint32_t>(root.inputA) < nodeCount)
                      ? EvalSingleProceduralLeaf(nodes[root.inputA], worldPos, worldNormal,
                                                 textures, textureCount)
                      : root.colorA;
        Vec3f b = (root.inputB >= 0 && static_cast<uint32_t>(root.inputB) < nodeCount)
                      ? EvalSingleProceduralLeaf(nodes[root.inputB], worldPos, worldNormal,
                                                 textures, textureCount)
                      : root.colorB;
        return Lerp(Clamp(root.param0, 0.0f, 1.0f), a, b);
    }
    if (type == ProceduralNodeType::kMath) {
        Vec3f a = (root.inputA >= 0 && static_cast<uint32_t>(root.inputA) < nodeCount)
                      ? EvalSingleProceduralLeaf(nodes[root.inputA], worldPos, worldNormal,
                                                 textures, textureCount)
                      : root.colorA;
        Vec3f b = (root.inputB >= 0 && static_cast<uint32_t>(root.inputB) < nodeCount)
                      ? EvalSingleProceduralLeaf(nodes[root.inputB], worldPos, worldNormal,
                                                 textures, textureCount)
                      : root.colorB;
        if (root.mode == 0u) return a + b;
        if (root.mode == 1u) return a * b;
        return Max(Vec3f(0.0f), a - b);
    }
    return EvalSingleProceduralLeaf(root, worldPos, worldNormal, textures, textureCount);
}

} // namespace pbrt
