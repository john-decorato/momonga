#pragma once

#include "core/math.cuh"
#include "display/image_io.hpp"
#include "gpu/wavefront_integrator.hpp"
#include "scene/scene.hpp"
#include "test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace pbrt_tests {

inline bool AllFiniteBuffer(const std::vector<float>& buf) {
    for (float v : buf) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

inline float MeanImageLuminance(const std::vector<float>& rgb) {
    const size_t n = rgb.size() / 3u;
    if (n == 0u) return 0.0f;
    double sum = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        sum += static_cast<double>(
            pbrt::Luminance(pbrt::Vec3f(rgb[i * 3u], rgb[i * 3u + 1u], rgb[i * 3u + 2u])));
    }
    return static_cast<float>(sum / static_cast<double>(n));
}

inline pbrt::Vec3f MeanImageRgb(const std::vector<float>& rgb) {
    const size_t n = rgb.size() / 3u;
    if (n == 0u) return pbrt::Vec3f(0.0f);
    double sr = 0.0;
    double sg = 0.0;
    double sb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        sr += static_cast<double>(rgb[i * 3u + 0u]);
        sg += static_cast<double>(rgb[i * 3u + 1u]);
        sb += static_cast<double>(rgb[i * 3u + 2u]);
    }
    const double inv = 1.0 / static_cast<double>(n);
    return pbrt::Vec3f(static_cast<float>(sr * inv), static_cast<float>(sg * inv),
                       static_cast<float>(sb * inv));
}

inline double ComputeImageRmseDouble(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 1e9;
    double sumSq = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sumSq += d * d;
    }
    return std::sqrt(sumSq / static_cast<double>(a.size()));
}

inline float ComputeImageRmse(const std::vector<float>& a, const std::vector<float>& b) {
    return static_cast<float>(ComputeImageRmseDouble(a, b));
}

inline float ComputeClampedRmse(const std::vector<float>& a, const std::vector<float>& b,
                                float maxVal) {
    if (a.size() != b.size() || a.empty()) return 1e9f;
    double sumSq = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        const double d = static_cast<double>(pbrt::Clamp(a[i], 0.0f, maxVal)) -
                         static_cast<double>(pbrt::Clamp(b[i], 0.0f, maxVal));
        sumSq += d * d;
    }
    return static_cast<float>(std::sqrt(sumSq / static_cast<double>(a.size())));
}

inline float ComputeReinhardRmse(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 1e9f;
    double sumSq = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        const double ca = std::max(0.0, static_cast<double>(a[i]));
        const double cb = std::max(0.0, static_cast<double>(b[i]));
        const double ta = ca / (1.0 + ca);
        const double tb = cb / (1.0 + cb);
        const double d = ta - tb;
        sumSq += d * d;
    }
    return static_cast<float>(std::sqrt(sumSq / static_cast<double>(a.size())));
}

inline float ComputeImageSsim(const std::vector<float>& a, const std::vector<float>& b,
                              bool clampLuminanceToOne = false) {
    if (a.size() != b.size() || a.size() < 3u) return 0.0f;
    const size_t nPx = a.size() / 3u;
    double ma = 0.0;
    double mb = 0.0;
    for (size_t i = 0u; i < nPx; ++i) {
        double la = 0.2126 * a[i * 3u] + 0.7152 * a[i * 3u + 1u] + 0.0722 * a[i * 3u + 2u];
        double lb = 0.2126 * b[i * 3u] + 0.7152 * b[i * 3u + 1u] + 0.0722 * b[i * 3u + 2u];
        if (clampLuminanceToOne) {
            la = std::min(la, 1.0);
            lb = std::min(lb, 1.0);
        }
        ma += la;
        mb += lb;
    }
    ma /= static_cast<double>(nPx);
    mb /= static_cast<double>(nPx);
    double va = 0.0;
    double vb = 0.0;
    double cov = 0.0;
    for (size_t i = 0u; i < nPx; ++i) {
        double la = 0.2126 * a[i * 3u] + 0.7152 * a[i * 3u + 1u] + 0.0722 * a[i * 3u + 2u];
        double lb = 0.2126 * b[i * 3u] + 0.7152 * b[i * 3u + 1u] + 0.0722 * b[i * 3u + 2u];
        if (clampLuminanceToOne) {
            la = std::min(la, 1.0);
            lb = std::min(lb, 1.0);
        }
        const double da = la - ma;
        const double db = lb - mb;
        va += da * da;
        vb += db * db;
        cov += da * db;
    }
    va /= static_cast<double>(nPx);
    vb /= static_cast<double>(nPx);
    cov /= static_cast<double>(nPx);
    constexpr double c1 = 1e-4;
    constexpr double c2 = 9e-4;
    return static_cast<float>(((2.0 * ma * mb + c1) * (2.0 * cov + c2)) /
                              ((ma * ma + mb * mb + c1) * (va + vb + c2)));
}

inline float ComputeRoiRmse(const std::vector<float>& a, const std::vector<float>& b, uint32_t w,
                            uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    double sumSq = 0.0;
    size_t n = 0u;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            const size_t p = (static_cast<size_t>(y) * w + x) * 3u;
            for (size_t c = 0u; c < 3u; ++c) {
                const double d = static_cast<double>(a[p + c]) - static_cast<double>(b[p + c]);
                sumSq += d * d;
                ++n;
            }
        }
    }
    return (n > 0u) ? static_cast<float>(std::sqrt(sumSq / static_cast<double>(n))) : 1e9f;
}

inline pbrt::Vec3f PixelRgb(const std::vector<float>& img, uint32_t w, uint32_t x, uint32_t y) {
    const size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
    return pbrt::Vec3f(img[idx + 0u], img[idx + 1u], img[idx + 2u]);
}

inline float PixelLuminance(const std::vector<float>& img, uint32_t w, uint32_t x, uint32_t y) {
    return pbrt::Luminance(PixelRgb(img, w, x, y));
}

inline pbrt::Vec3f RoiMeanRgb(const std::vector<float>& img, uint32_t w, uint32_t x0, uint32_t y0,
                              uint32_t x1, uint32_t y1) {
    double sr = 0.0;
    double sg = 0.0;
    double sb = 0.0;
    size_t n = 0u;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
            sr += static_cast<double>(img[idx + 0u]);
            sg += static_cast<double>(img[idx + 1u]);
            sb += static_cast<double>(img[idx + 2u]);
            ++n;
        }
    }
    if (n == 0u) return pbrt::Vec3f(0.0f);
    const double inv = 1.0 / static_cast<double>(n);
    return pbrt::Vec3f(static_cast<float>(sr * inv), static_cast<float>(sg * inv),
                       static_cast<float>(sb * inv));
}

inline float RoiMeanLuminance(const std::vector<float>& img, uint32_t w, uint32_t x0, uint32_t y0,
                              uint32_t x1, uint32_t y1) {
    double sum = 0.0;
    size_t n = 0u;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            sum += static_cast<double>(PixelLuminance(img, w, x, y));
            ++n;
        }
    }
    return (n > 0u) ? static_cast<float>(sum / static_cast<double>(n)) : 0.0f;
}

inline void RoiMeanAndVariance(const std::vector<float>& img, uint32_t w, uint32_t x0, uint32_t y0,
                               uint32_t x1, uint32_t y1, pbrt::Vec3f* outMeanRgb,
                               float* outLumVar) {
    double sr = 0.0;
    double sg = 0.0;
    double sb = 0.0;
    double sumLum = 0.0;
    double sumLum2 = 0.0;
    size_t n = 0u;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            const pbrt::Vec3f c = PixelRgb(img, w, x, y);
            const double lum = static_cast<double>(pbrt::Luminance(c));
            sr += static_cast<double>(c.x);
            sg += static_cast<double>(c.y);
            sb += static_cast<double>(c.z);
            sumLum += lum;
            sumLum2 += lum * lum;
            ++n;
        }
    }
    if (outMeanRgb != nullptr) {
        if (n > 0u) {
            const double inv = 1.0 / static_cast<double>(n);
            *outMeanRgb = pbrt::Vec3f(static_cast<float>(sr * inv), static_cast<float>(sg * inv),
                                      static_cast<float>(sb * inv));
        } else {
            *outMeanRgb = pbrt::Vec3f(0.0f);
        }
    }
    if (outLumVar != nullptr) {
        if (n > 0u) {
            const double inv = 1.0 / static_cast<double>(n);
            const double meanL = sumLum * inv;
            *outLumVar = static_cast<float>(std::max(0.0, sumLum2 * inv - meanL * meanL));
        } else {
            *outLumVar = 0.0f;
        }
    }
}

inline bool ProjectWorldToPixel(const pbrt::CameraParams& cam, uint32_t w, uint32_t h,
                                const pbrt::Point3f& p, int* outX, int* outY) {
    const pbrt::Vec3f fwd = pbrt::Normalize(cam.lookAt - cam.position);
    const pbrt::Vec3f right = pbrt::Normalize(pbrt::Cross(fwd, cam.up));
    const pbrt::Vec3f up = pbrt::Normalize(pbrt::Cross(right, fwd));
    const pbrt::Vec3f d = p - cam.position;
    const float z = pbrt::Dot(d, fwd);
    if (z <= 1e-4f) return false;
    const float tanY = std::tan(pbrt::Radians(cam.vfovDeg) * 0.5f);
    const float tanX = tanY * (static_cast<float>(w) / static_cast<float>(h));
    const float ndcX = pbrt::Dot(d, right) / (z * tanX);
    const float ndcY = pbrt::Dot(d, up) / (z * tanY);
    *outX = static_cast<int>((ndcX * 0.5f + 0.5f) * static_cast<float>(w));
    *outY = static_cast<int>((0.5f - 0.5f * ndcY) * static_cast<float>(h));
    return (*outX >= 0 && *outX < static_cast<int>(w) && *outY >= 0 && *outY < static_cast<int>(h));
}

inline pbrt::Vec3f SamplePixelNeighborhoodRgb(const std::vector<float>& img, uint32_t w, uint32_t h,
                                              int cx, int cy, int radius) {
    pbrt::Vec3f sum(0.0f);
    int cnt = 0;
    for (int dy = -radius; dy <= radius; ++dy) {
        const int y = cy + dy;
        if (y < 0 || y >= static_cast<int>(h)) continue;
        for (int dx = -radius; dx <= radius; ++dx) {
            const int x = cx + dx;
            if (x < 0 || x >= static_cast<int>(w)) continue;
            sum += PixelRgb(img, w, static_cast<uint32_t>(x), static_cast<uint32_t>(y));
            ++cnt;
        }
    }
    return (cnt > 0) ? (sum / static_cast<float>(cnt)) : pbrt::Vec3f(0.0f);
}

inline pbrt::Vec3f SampleProjectedWorldRgb(const std::vector<float>& img, uint32_t w, uint32_t h,
                                           const pbrt::CameraParams& cam,
                                           const pbrt::Point3f& worldPt, int radiusPx = 1) {
    const pbrt::Vec3f fwd = pbrt::Normalize(cam.lookAt - cam.position);
    const pbrt::Vec3f right = pbrt::Normalize(pbrt::Cross(fwd, cam.up));
    const pbrt::Vec3f up = pbrt::Cross(right, fwd);
    const pbrt::Vec3f rel = worldPt - cam.position;
    const float z = pbrt::Dot(rel, fwd);
    if (z <= 1e-4f) return pbrt::Vec3f(0.0f);
    const float tanHalf = std::tan(pbrt::Radians(0.5f * cam.vfovDeg));
    const float aspect = static_cast<float>(w) / static_cast<float>(h);
    const float sx = pbrt::Dot(rel, right) / (z * tanHalf);
    const float sy = pbrt::Dot(rel, up) / (z * tanHalf);
    const int cx =
        std::clamp(static_cast<int>(((sx / aspect) * 0.5f + 0.5f) * static_cast<float>(w)), 0,
                   static_cast<int>(w) - 1);
    const int cy = std::clamp(static_cast<int>((0.5f - sy * 0.5f) * static_cast<float>(h)), 0,
                              static_cast<int>(h) - 1);
    pbrt::Vec3f sum(0.0f);
    int cnt = 0;
    for (int dy = -radiusPx; dy <= radiusPx; ++dy) {
        const int y = std::clamp(cy + dy, 0, static_cast<int>(h) - 1);
        for (int dx = -radiusPx; dx <= radiusPx; ++dx) {
            const int x = std::clamp(cx + dx, 0, static_cast<int>(w) - 1);
            sum += PixelRgb(img, w, static_cast<uint32_t>(x), static_cast<uint32_t>(y));
            ++cnt;
        }
    }
    return (cnt > 0) ? (sum / static_cast<float>(cnt)) : pbrt::Vec3f(0.0f);
}

inline pbrt::RenderSettings MakeTestRenderSettings(int maxDepth, bool enableSpectral = false,
                                                   bool sortRays = true) {
    pbrt::RenderSettings settings{};
    settings.maxDepth = maxDepth;
    settings.enableSpectral = enableSpectral;
    settings.sortRays = sortRays;
    return settings;
}

struct GpuRenderExtras {
    std::vector<float>* albedo = nullptr;
    std::vector<float>* normal = nullptr;
    std::vector<float>* roughness = nullptr;
    std::vector<float>* metallic = nullptr;
    std::vector<float>* direct = nullptr;
    std::vector<float>* indirect = nullptr;
    std::vector<float>* volume = nullptr;
    std::vector<float>* volumeScatter = nullptr;
    std::vector<uint32_t>* objectId = nullptr;
    std::vector<uint32_t>* pixelSamples = nullptr;
    pbrt::SampleStats* stats = nullptr;
    bool checkFinite = true;
};

struct ObjectMaskMetrics {
    uint32_t count = 0u;
    uint32_t interior = 0u;
    double meanLum = 0.0;
    double refMeanLum = 0.0;
    float rgbRmse = 0.0f;
    float lapRms = 0.0f;
    float refLapRms = 0.0f;
    float peakLum = 0.0f;
};

inline ObjectMaskMetrics MeasureObjectMask(const std::vector<float>& img,
                                           const std::vector<float>& ref,
                                           const std::vector<uint32_t>& objIds, uint32_t targetId,
                                           uint32_t w, uint32_t h) {
    ObjectMaskMetrics m{};
    if (w < 3u || h < 3u || img.size() < static_cast<size_t>(w) * h * 3u ||
        objIds.size() < static_cast<size_t>(w) * h) {
        return m;
    }
    const bool hasRef = (ref.size() == img.size());
    double sum = 0.0;
    double refSum = 0.0;
    double sqDiff = 0.0;
    double lapSq = 0.0;
    double refLapSq = 0.0;
    auto lumAt = [](const std::vector<float>& buf, size_t idx) -> double {
        const size_t k = idx * 3u;
        return static_cast<double>(pbrt::Luminance(pbrt::Vec3f(buf[k], buf[k + 1u], buf[k + 2u])));
    };
    for (uint32_t y = 1u; y + 1u < h; ++y) {
        for (uint32_t x = 1u; x + 1u < w; ++x) {
            const size_t pIdx = static_cast<size_t>(y) * w + x;
            if (objIds[pIdx] != targetId) continue;
            ++m.count;
            const double l = lumAt(img, pIdx);
            sum += l;
            if (static_cast<float>(l) > m.peakLum) m.peakLum = static_cast<float>(l);
            if (hasRef) {
                refSum += lumAt(ref, pIdx);
                for (size_t ch = 0u; ch < 3u; ++ch) {
                    const double d = static_cast<double>(img[pIdx * 3u + ch]) -
                                     static_cast<double>(ref[pIdx * 3u + ch]);
                    sqDiff += d * d;
                }
            }
            if (objIds[pIdx - 1u] == targetId && objIds[pIdx + 1u] == targetId &&
                objIds[pIdx - w] == targetId && objIds[pIdx + w] == targetId) {
                const double dImg = l - 0.25 * (lumAt(img, pIdx - 1u) + lumAt(img, pIdx + 1u) +
                                                lumAt(img, pIdx - w) + lumAt(img, pIdx + w));
                lapSq += dImg * dImg;
                if (hasRef) {
                    const double dRef =
                        lumAt(ref, pIdx) - 0.25 * (lumAt(ref, pIdx - 1u) + lumAt(ref, pIdx + 1u) +
                                                   lumAt(ref, pIdx - w) + lumAt(ref, pIdx + w));
                    refLapSq += dRef * dRef;
                }
                ++m.interior;
            }
        }
    }
    if (m.count > 0u) {
        const double invC = 1.0 / static_cast<double>(m.count);
        m.meanLum = sum * invC;
        m.refMeanLum = refSum * invC;
        m.rgbRmse = static_cast<float>(std::sqrt(sqDiff / static_cast<double>(m.count * 3u)));
    }
    if (m.interior > 0u) {
        const double invI = 1.0 / static_cast<double>(m.interior);
        m.lapRms = static_cast<float>(std::sqrt(lapSq * invI));
        m.refLapRms = static_cast<float>(std::sqrt(refLapSq * invI));
    }
    return m;
}

inline std::vector<float>
RenderResourceLinear(pbrt::WavefrontIntegrator& integ, const pbrt::SceneResource& res,
                     const pbrt::CameraParams& cam, const pbrt::RenderSettings& settings,
                     uint32_t spp, float* outMeanLum = nullptr, GpuRenderExtras* extras = nullptr) {
    integ.ResetFilm();
    const pbrt::SampleStats st = integ.RenderSamples(res, cam, settings, spp);
    integ.ResolveAOVs();
    if (extras != nullptr && extras->stats != nullptr) {
        *extras->stats = st;
    }
    std::vector<float> col = integ.Film().linearColor.DownloadVector();
    const bool checkFinite = (extras == nullptr || extras->checkFinite);
    if (checkFinite && !AllFiniteBuffer(col)) return {};
    if (extras != nullptr) {
        if (extras->albedo != nullptr) *extras->albedo = integ.Film().linearAlbedo.DownloadVector();
        if (extras->normal != nullptr) *extras->normal = integ.Film().linearNormal.DownloadVector();
        if (extras->roughness != nullptr) {
            *extras->roughness = integ.Film().linearRoughness.DownloadVector();
        }
        if (extras->metallic != nullptr) {
            *extras->metallic = integ.Film().linearMetallic.DownloadVector();
        }
        if (extras->direct != nullptr) *extras->direct = integ.Film().linearDirect.DownloadVector();
        if (extras->indirect != nullptr) {
            *extras->indirect = integ.Film().linearIndirect.DownloadVector();
            if (checkFinite && !AllFiniteBuffer(*extras->indirect)) return {};
        }
        if (extras->volume != nullptr) *extras->volume = integ.Film().linearVolume.DownloadVector();
        if (extras->volumeScatter != nullptr) {
            *extras->volumeScatter = integ.Film().linearVolumeScatter.DownloadVector();
        }
        if (extras->objectId != nullptr) *extras->objectId = integ.Film().objectId.DownloadVector();
        if (extras->pixelSamples != nullptr) {
            *extras->pixelSamples = integ.Film().pixelSamples.DownloadVector();
        }
    }
    if (outMeanLum != nullptr) {
        *outMeanLum = MeanImageLuminance(col);
    }
    return col;
}

inline std::vector<float>
RenderResourceLinear(const pbrt::SceneResource& res, const pbrt::CameraParams& cam,
                     const pbrt::RenderSettings& settings, uint32_t w, uint32_t h, uint32_t spp,
                     float* outMeanLum = nullptr, GpuRenderExtras* extras = nullptr) {
    pbrt::WavefrontIntegrator integ;
    integ.Initialize(w, h);
    return RenderResourceLinear(integ, res, cam, settings, spp, outMeanLum, extras);
}

inline std::vector<float> RenderResourceLinear(const pbrt::SceneResource& res,
                                               const pbrt::CameraParams& cam, uint32_t w,
                                               uint32_t h, uint32_t spp, int maxDepth,
                                               float* outMeanLum = nullptr,
                                               bool enableSpectral = false) {
    return RenderResourceLinear(res, cam, MakeTestRenderSettings(maxDepth, enableSpectral), w, h,
                                spp, outMeanLum);
}

inline std::vector<float>
RenderSceneLinear(const pbrt::SceneData& scene, const pbrt::CameraParams& cam,
                  const pbrt::RenderSettings& settings, uint32_t w, uint32_t h, uint32_t spp,
                  pbrt::RayTraceBackend backend = pbrt::RayTraceBackend::kAuto,
                  float* outMeanLum = nullptr, GpuRenderExtras* extras = nullptr) {
    pbrt::SceneResource res;
    res.Build(scene, 0u, "", backend);
    return RenderResourceLinear(res, cam, settings, w, h, spp, outMeanLum, extras);
}

struct GpuAovRenderResult {
    std::vector<float> color;
    std::vector<float> albedo;
    std::vector<float> normal;
    std::vector<float> roughness;
    std::vector<float> metallic;
    size_t texVramBytes = 0u;
};

inline void RenderSceneAovs(const pbrt::SceneData& sd, const pbrt::CameraParams& cam,
                            pbrt::RayTraceBackend backend, uint32_t w, uint32_t h, uint32_t spp,
                            GpuAovRenderResult* out, bool enableSpectral = false,
                            int maxDepth = 2) {
    pbrt::SceneResource res;
    res.Build(sd, 0u, "", backend);
    out->texVramBytes = res.TextureVramBytes();
    pbrt::WavefrontIntegrator integ;
    integ.Initialize(w, h);
    pbrt::RenderSettings settings{};
    settings.maxDepth = maxDepth;
    settings.sortRays = false;
    settings.enableSpectral = enableSpectral;
    integ.RenderSamples(res, cam, settings, spp);
    integ.ResolveAOVs();
    out->color = integ.Film().linearColor.DownloadVector();
    out->albedo = integ.Film().linearAlbedo.DownloadVector();
    out->normal = integ.Film().linearNormal.DownloadVector();
    out->roughness = integ.Film().linearRoughness.DownloadVector();
    out->metallic = integ.Film().linearMetallic.DownloadVector();
}

inline void RenderSceneAovsWithIntegrator(pbrt::WavefrontIntegrator& integ,
                                          const pbrt::SceneData& sd, const pbrt::CameraParams& cam,
                                          pbrt::RayTraceBackend backend, uint32_t spp,
                                          GpuAovRenderResult* out, bool enableSpectral = false,
                                          int maxDepth = 3) {
    pbrt::SceneResource res;
    res.Build(sd, 0u, "", backend);
    out->texVramBytes = res.TextureVramBytes();
    integ.ResetFilm();
    pbrt::RenderSettings settings{};
    settings.maxDepth = maxDepth;
    settings.sortRays = false;
    settings.enableSpectral = enableSpectral;
    integ.RenderSamples(res, cam, settings, spp);
    integ.ResolveAOVs();
    out->color = integ.Film().linearColor.DownloadVector();
    out->albedo = integ.Film().linearAlbedo.DownloadVector();
    out->normal = integ.Film().linearNormal.DownloadVector();
}

inline double RenderWithIntegratorCheckFinite(const pbrt::SceneResource& res,
                                              const pbrt::CameraParams& cam,
                                              const pbrt::RenderSettings& settings, uint32_t spp,
                                              pbrt::WavefrontIntegrator* integ,
                                              std::vector<float>* outRgb) {
    integ->ResetFilm();
    integ->ClearRestirHistory();
    integ->RenderSamples(res, cam, settings, spp);
    integ->ResolveAOVs();
    *outRgb = integ->Film().linearColor.DownloadVector();
    if (!AllFiniteBuffer(*outRgb)) return -1.0;
    return static_cast<double>(MeanImageLuminance(*outRgb));
}

inline void AddUvQuadZ(pbrt::SceneData& sd, float x0, float y0, float x1, float y1, float z,
                       float u0, float v0, float u1, float v1, uint32_t matId,
                       const pbrt::Vec3f& emission = pbrt::Vec3f(0.0f)) {
    const pbrt::Normal3f n(0.0f, 0.0f, 1.0f);
    pbrt::AddTriangle(sd, pbrt::Point3f(x0, y0, z), pbrt::Point3f(x1, y0, z),
                      pbrt::Point3f(x1, y1, z), n, n, n, pbrt::Vec2f(u0, v0), pbrt::Vec2f(u1, v0),
                      pbrt::Vec2f(u1, v1), matId, emission);
    pbrt::AddTriangle(sd, pbrt::Point3f(x0, y0, z), pbrt::Point3f(x1, y1, z),
                      pbrt::Point3f(x0, y1, z), n, n, n, pbrt::Vec2f(u0, v0), pbrt::Vec2f(u1, v1),
                      pbrt::Vec2f(u0, v1), matId, emission);
}

inline void AddTexturedQuad(pbrt::SceneData& sc, const pbrt::Point3f& p0, const pbrt::Point3f& p1,
                            const pbrt::Point3f& p2, const pbrt::Point3f& p3,
                            const pbrt::Vec2f& uv0, const pbrt::Vec2f& uv1, const pbrt::Vec2f& uv2,
                            const pbrt::Vec2f& uv3, uint32_t matId) {
    const pbrt::Normal3f gn(pbrt::Normalize(pbrt::Cross(p1 - p0, p2 - p0)));
    pbrt::AddTriangle(sc, p0, p1, p2, gn, gn, gn, uv0, uv1, uv2, matId);
    pbrt::AddTriangle(sc, p0, p2, p3, gn, gn, gn, uv0, uv2, uv3, matId);
}

inline void AddQuadWithObjectId(pbrt::SceneData& sc, const pbrt::Point3f& p0,
                                const pbrt::Point3f& p1, const pbrt::Point3f& p2,
                                const pbrt::Point3f& p3, uint32_t matId, uint32_t objId,
                                const pbrt::Vec3f& emission = pbrt::Vec3f(0.0f)) {
    const size_t start = sc.mesh.shading.size();
    pbrt::AddQuad(sc, p0, p1, p2, p3, matId, emission);
    for (size_t i = start; i < sc.mesh.shading.size(); ++i) {
        sc.mesh.shading[i].objectId = objId;
    }
}

inline void AddQuadWithObjectId(pbrt::SceneData& sc, const pbrt::Point3f& p0,
                                const pbrt::Point3f& p1, const pbrt::Point3f& p2,
                                const pbrt::Point3f& p3, uint32_t matId, uint32_t objId,
                                int32_t lightId) {
    const size_t start = sc.mesh.shading.size();
    pbrt::AddQuad(sc, p0, p1, p2, p3, matId);
    for (size_t i = start; i < sc.mesh.shading.size(); ++i) {
        sc.mesh.shading[i].objectId = objId;
        sc.mesh.shading[i].lightId = lightId;
    }
}

inline void AddSphereWithObjectId(pbrt::SceneData& sc, const pbrt::Point3f& center, float radius,
                                  uint32_t matId, uint32_t objId, int segs = 24, int rings = 16) {
    const size_t start = sc.mesh.shading.size();
    pbrt::AddSphere(sc, center, radius, matId, segs, rings);
    for (size_t i = start; i < sc.mesh.shading.size(); ++i) {
        sc.mesh.shading[i].objectId = objId;
    }
}

inline bool WriteRgbaPng(const std::filesystem::path& path, uint32_t w, uint32_t h,
                         const std::vector<uint8_t>& rgba) {
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    return pbrt::SavePNG(path.string(), w, h, rgba.data());
}

inline bool WriteSolidRgbaPng(const std::filesystem::path& path, uint32_t w, uint32_t h, uint8_t r,
                              uint8_t g, uint8_t b, uint8_t a = 255u) {
    std::vector<uint8_t> px(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
    for (size_t i = 0u; i < px.size(); i += 4u) {
        px[i + 0u] = r;
        px[i + 1u] = g;
        px[i + 2u] = b;
        px[i + 3u] = a;
    }
    return WriteRgbaPng(path, w, h, px);
}

} // namespace pbrt_tests
