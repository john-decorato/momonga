#pragma once

#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

struct alignas(16) AliasEntry {
    float threshold;
    uint32_t alias;
    float pmf;
    uint32_t pad = 0u;
};
static_assert(sizeof(AliasEntry) == 16, "AliasEntry must be 16 bytes");
static_assert(alignof(AliasEntry) == 16, "AliasEntry must be 16-byte aligned");

struct alignas(16) AliasTable2DDesc {
    uint32_t offset;
    uint32_t width;
    uint32_t height;
    float totalWeight;
};
static_assert(sizeof(AliasTable2DDesc) == 16, "AliasTable2DDesc must be 16 bytes");
static_assert(alignof(AliasTable2DDesc) == 16, "AliasTable2DDesc must be 16-byte aligned");

PBRT_HD uint32_t SampleAliasTable1D(const AliasEntry* table, uint32_t n, float u, float* remappedU,
                                    float* outPmf) {
    if (table == nullptr || n == 0u) {
        if (remappedU != nullptr) *remappedU = Clamp(u, 0.0f, 0.99999f);
        if (outPmf != nullptr) *outPmf = 0.0f;
        return 0u;
    }
    float uf = Clamp(u, 0.0f, 0.99999f) * static_cast<float>(n);
    uint32_t i = static_cast<uint32_t>(uf);
    if (i >= n) i = n - 1u;
    float r = Clamp(uf - static_cast<float>(i), 0.0f, 0.99999f);
    const AliasEntry e = table[i];
    if (r < e.threshold) {
        if (remappedU != nullptr) {
            *remappedU = (e.threshold > 1e-12f) ? Clamp(r / e.threshold, 0.0f, 0.99999f) : 0.0f;
        }
        if (outPmf != nullptr) *outPmf = e.pmf;
        return i;
    }
    uint32_t alt = (e.alias < n) ? e.alias : i;
    if (remappedU != nullptr) {
        float denom = 1.0f - e.threshold;
        *remappedU = (denom > 1e-12f) ? Clamp((r - e.threshold) / denom, 0.0f, 0.99999f) : 0.0f;
    }
    if (outPmf != nullptr) *outPmf = table[alt].pmf;
    return alt;
}

PBRT_HD Vec2f SampleAliasTable2D(const AliasEntry* entries, const AliasTable2DDesc& desc,
                                 const Vec2f& u2, float* outPdf) {
    uint32_t n = desc.width * desc.height;
    if (entries == nullptr || n == 0u) {
        if (outPdf != nullptr) *outPdf = 1.0f;
        return {Clamp(u2.x, 0.0f, 1.0f), Clamp(u2.y, 0.0f, 1.0f)};
    }
    float remappedX = 0.0f;
    float pmf = 0.0f;
    uint32_t idx = SampleAliasTable1D(entries + desc.offset, n, u2.x, &remappedX, &pmf);
    uint32_t ix = idx % desc.width;
    uint32_t iy = idx / desc.width;
    float ux = (static_cast<float>(ix) + Clamp(remappedX, 0.0f, 0.99999f)) /
               static_cast<float>(desc.width);
    float uy =
        (static_cast<float>(iy) + Clamp(u2.y, 0.0f, 0.99999f)) / static_cast<float>(desc.height);
    if (outPdf != nullptr) {
        *outPdf = pmf * static_cast<float>(n);
    }
    return {Clamp(ux, 0.0f, 0.999999f), Clamp(uy, 0.0f, 0.999999f)};
}

PBRT_HD float AliasTable2DPdf(const AliasEntry* entries, const AliasTable2DDesc& desc,
                              const Vec2f& uv) {
    uint32_t n = desc.width * desc.height;
    if (entries == nullptr || n == 0u) return 1.0f;
    float u = Clamp(uv.x, 0.0f, 0.999999f);
    float v = Clamp(uv.y, 0.0f, 0.999999f);
    uint32_t ix = static_cast<uint32_t>(u * static_cast<float>(desc.width));
    uint32_t iy = static_cast<uint32_t>(v * static_cast<float>(desc.height));
    if (ix >= desc.width) ix = desc.width - 1u;
    if (iy >= desc.height) iy = desc.height - 1u;
    return entries[desc.offset + iy * desc.width + ix].pmf * static_cast<float>(n);
}

} // namespace pbrt
