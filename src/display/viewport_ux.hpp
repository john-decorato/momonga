#pragma once

#include "core/enum_descriptors.hpp"
#include "core/io_utils.hpp"
#include "core/math.cuh"
#include "gpu/pass_resources.cuh"
#include "gpu/wavefront_integrator.hpp"
#include "scene/scene.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

namespace pbrt {

enum class AspectLockMode : uint8_t {
    kFree = 0,
    kSceneNative,
    k16x9,
    k4x3,
    k1x1,
    kCustom,
};

inline constexpr std::array<EnumDescriptor<AspectLockMode, 2>, 6> kAspectLockModeDescriptors = {{
    {AspectLockMode::kFree, "free", "Free (Window)", {"unlocked"}},
    {AspectLockMode::kSceneNative, "native", "Scene Native", {"scene", "scene-native"}},
    {AspectLockMode::k16x9, "16:9", "16:9", {"16x9"}},
    {AspectLockMode::k4x3, "4:3", "4:3", {"4x3"}},
    {AspectLockMode::k1x1, "1:1", "1:1 (Square)", {"1x1", "square"}},
    {AspectLockMode::kCustom, "custom", "Custom", {}},
}};

struct ViewportRect {
    int x = 0;
    int y = 0;
    int w = 0;
    int h = 0;
};

struct ViewportOverlayRect {
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
};

inline ViewportRect ComputeFittedViewportRect(uint32_t windowW, uint32_t windowH, uint32_t filmW,
                                              uint32_t filmH, bool lockAspect) {
    if (windowW == 0u || windowH == 0u) {
        return ViewportRect{0, 0, 0, 0};
    }
    if (!lockAspect || filmW == 0u || filmH == 0u) {
        return ViewportRect{0, 0, static_cast<int>(windowW), static_cast<int>(windowH)};
    }
    const double winAspect = static_cast<double>(windowW) / static_cast<double>(windowH);
    const double filmAspect = static_cast<double>(filmW) / static_cast<double>(filmH);
    int rectW = static_cast<int>(windowW);
    int rectH = static_cast<int>(windowH);
    if (winAspect > filmAspect) {
        rectH = static_cast<int>(windowH);
        rectW =
            std::max(1, static_cast<int>(std::lround(static_cast<double>(windowH) * filmAspect)));
        rectW = std::min(rectW, static_cast<int>(windowW));
    } else if (winAspect < filmAspect) {
        rectW = static_cast<int>(windowW);
        rectH =
            std::max(1, static_cast<int>(std::lround(static_cast<double>(windowW) / filmAspect)));
        rectH = std::min(rectH, static_cast<int>(windowH));
    }
    const int rectX = (static_cast<int>(windowW) - rectW) / 2;
    const int rectY = (static_cast<int>(windowH) - rectH) / 2;
    return ViewportRect{rectX, rectY, rectW, rectH};
}

inline bool WindowToFilmPixel(float winX, float winY, uint32_t windowW, uint32_t windowH,
                              const ViewportRect& glRect, uint32_t filmW, uint32_t filmH,
                              uint32_t* outPx, uint32_t* outPy, float* outNormX = nullptr,
                              float* outNormY = nullptr) {
    if (windowW == 0u || windowH == 0u || glRect.w <= 0 || glRect.h <= 0 || filmW == 0u ||
        filmH == 0u || !std::isfinite(winX) || !std::isfinite(winY)) {
        return false;
    }
    const float rectX = static_cast<float>(glRect.x);
    const float topLeftRectY =
        static_cast<float>(windowH) - static_cast<float>(glRect.y + glRect.h);
    const float rectW = static_cast<float>(glRect.w);
    const float rectH = static_cast<float>(glRect.h);
    if (winX < rectX || winX >= rectX + rectW || winY < topLeftRectY ||
        winY >= topLeftRectY + rectH) {
        return false;
    }
    const float normX = Clamp((winX - rectX) / rectW, 0.0f, 1.0f);
    const float normY = Clamp((winY - topLeftRectY) / rectH, 0.0f, 1.0f);
    const uint32_t px =
        std::min(filmW - 1u, static_cast<uint32_t>(std::floor(normX * static_cast<float>(filmW))));
    const uint32_t py =
        std::min(filmH - 1u, static_cast<uint32_t>(std::floor(normY * static_cast<float>(filmH))));
    if (outPx != nullptr) *outPx = px;
    if (outPy != nullptr) *outPy = py;
    if (outNormX != nullptr) *outNormX = normX;
    if (outNormY != nullptr) *outNormY = normY;
    return true;
}

inline ViewportOverlayRect FilmNormRectToWindowOverlay(float nx0, float nx1, float ny0, float ny1,
                                                       uint32_t windowH,
                                                       const ViewportRect& glRect) {
    const float rectX = static_cast<float>(glRect.x);
    const float topLeftRectY =
        static_cast<float>(windowH) - static_cast<float>(glRect.y + glRect.h);
    const float rectW = static_cast<float>(glRect.w);
    const float rectH = static_cast<float>(glRect.h);
    const float cx0 = Clamp(std::min(nx0, nx1), 0.0f, 1.0f);
    const float cx1 = Clamp(std::max(nx0, nx1), 0.0f, 1.0f);
    const float cy0 = Clamp(std::min(ny0, ny1), 0.0f, 1.0f);
    const float cy1 = Clamp(std::max(ny0, ny1), 0.0f, 1.0f);
    return ViewportOverlayRect{
        rectX + cx0 * rectW,
        topLeftRectY + cy0 * rectH,
        rectX + cx1 * rectW,
        topLeftRectY + cy1 * rectH,
    };
}

enum class CropMarqueePhase : uint8_t {
    kIdle = 0,
    kDragging,
};

struct CropMarqueeState {
    CropMarqueePhase phase = CropMarqueePhase::kIdle;
    float startNormX = 0.0f;
    float startNormY = 0.0f;
    float curNormX = 0.0f;
    float curNormY = 0.0f;

    void BeginDrag(float normX, float normY) {
        const float cx = Clamp(normX, 0.0f, 1.0f);
        const float cy = Clamp(normY, 0.0f, 1.0f);
        phase = CropMarqueePhase::kDragging;
        startNormX = cx;
        startNormY = cy;
        curNormX = cx;
        curNormY = cy;
    }

    void UpdateDrag(float normX, float normY) {
        if (phase != CropMarqueePhase::kDragging) return;
        curNormX = Clamp(normX, 0.0f, 1.0f);
        curNormY = Clamp(normY, 0.0f, 1.0f);
    }

    bool NormalizedBounds(float* x0, float* x1, float* y0, float* y1) const {
        if (phase != CropMarqueePhase::kDragging) {
            return false;
        }
        const float loX = Clamp(std::min(startNormX, curNormX), 0.0f, 1.0f);
        const float hiX = Clamp(std::max(startNormX, curNormX), 0.0f, 1.0f);
        const float loY = Clamp(std::min(startNormY, curNormY), 0.0f, 1.0f);
        const float hiY = Clamp(std::max(startNormY, curNormY), 0.0f, 1.0f);
        if (x0 != nullptr) *x0 = loX;
        if (x1 != nullptr) *x1 = hiX;
        if (y0 != nullptr) *y0 = loY;
        if (y1 != nullptr) *y1 = hiY;
        return true;
    }

    std::optional<RenderCropWindow> EndDrag(float minSpan = 0.01f) {
        float x0 = 0.0f;
        float x1 = 0.0f;
        float y0 = 0.0f;
        float y1 = 0.0f;
        if (!NormalizedBounds(&x0, &x1, &y0, &y1)) {
            return std::nullopt;
        }
        phase = CropMarqueePhase::kIdle;
        if ((x1 - x0) < minSpan || (y1 - y0) < minSpan) {
            return std::nullopt;
        }
        return RenderCropWindow{x0, x1, y0, y1};
    }

    void Cancel() { phase = CropMarqueePhase::kIdle; }
};

struct AnimationPlaybackState {
    bool playing = false;
    bool loop = true;
    float speed = 1.0f;
    float timeSec = 0.0f;

    bool Advance(float dtSec, float durationSec) {
        if (!playing || !(durationSec > 0.0f) || !(dtSec > 0.0f) || !std::isfinite(dtSec) ||
            !std::isfinite(speed)) {
            return false;
        }
        const float prevTime = timeSec;
        float nextTime = timeSec + dtSec * speed;
        if (loop) {
            nextTime = std::fmod(nextTime, durationSec);
            if (nextTime < 0.0f) {
                nextTime += durationSec;
            }
        } else if (nextTime >= durationSec) {
            nextTime = durationSec;
            playing = false;
        } else if (nextTime <= 0.0f) {
            nextTime = 0.0f;
            playing = false;
        }
        timeSec = nextTime;
        return timeSec != prevTime;
    }

    void TogglePlay(float durationSec) {
        if (playing) {
            playing = false;
            return;
        }
        if (!loop && durationSec > 0.0f && timeSec >= durationSec - 1e-6f) {
            timeSec = 0.0f;
        }
        playing = true;
    }
};

enum class DroppedFileKind : uint8_t {
    kUnknown = 0,
    kScene,
    kEnvMap,
    kLutOrOcio,
    kLensFile,
};

inline DroppedFileKind ClassifyDroppedFile(const std::string& path) {
    struct ExtMapping {
        const char* ext;
        DroppedFileKind kind;
    };
    static constexpr std::array<ExtMapping, 18> kMappings = {{
        {".pbrt", DroppedFileKind::kScene},
        {".gltf", DroppedFileKind::kScene},
        {".glb", DroppedFileKind::kScene},
        {".obj", DroppedFileKind::kScene},
        {".ply", DroppedFileKind::kScene},
        {".usd", DroppedFileKind::kScene},
        {".usda", DroppedFileKind::kScene},
        {".usdc", DroppedFileKind::kScene},
        {".usdz", DroppedFileKind::kScene},
        {".mtlx", DroppedFileKind::kScene},
        {".fbx", DroppedFileKind::kScene},
        {".stl", DroppedFileKind::kScene},
        {".hdr", DroppedFileKind::kEnvMap},
        {".exr", DroppedFileKind::kEnvMap},
        {".cube", DroppedFileKind::kLutOrOcio},
        {".ocio", DroppedFileKind::kLutOrOcio},
        {".dat", DroppedFileKind::kLensFile},
        {".zmx", DroppedFileKind::kLensFile},
    }};
    const size_t slash = path.find_last_of("/\\");
    const std::string filename = (slash == std::string::npos) ? path : path.substr(slash + 1u);
    const std::string ext = LowerExtension(filename);
    if (ext.empty()) {
        return DroppedFileKind::kUnknown;
    }
    for (const ExtMapping& m : kMappings) {
        if (ext == m.ext) {
            return m.kind;
        }
    }
    return DroppedFileKind::kUnknown;
}

inline float ComputeFocalLengthMmFromFov(float vfovDeg, float sensorWidthMm, float aspect) {
    const float sensorH = std::max(1.0f, sensorWidthMm) / std::max(0.1f, aspect);
    const float halfRad = 0.5f * Radians(Clamp(vfovDeg, 1.0f, 179.0f));
    return std::max(0.1f, (0.5f * sensorH) / std::max(1e-4f, std::tan(halfRad)));
}

inline float ComputeFovDegFromFocalLengthMm(float focalLengthMm, float sensorWidthMm,
                                            float aspect) {
    const float sensorH = std::max(1.0f, sensorWidthMm) / std::max(0.1f, aspect);
    const float fl = std::max(0.1f, focalLengthMm);
    const float vfovDeg = 2.0f * std::atan((0.5f * sensorH) / fl) * (180.0f / kPi);
    return Clamp(vfovDeg, 1.0f, 179.0f);
}

inline std::optional<float> ComputeAutofocusDistance(const PixelProbeResult& probe,
                                                     const CameraParams& cam) {
    if (!probe.valid || !probe.hasHit) {
        return std::nullopt;
    }
    float dist = 0.0f;
    if (std::isfinite(probe.depth) && probe.depth > 1e-4f) {
        dist = probe.depth;
    } else {
        const Vec3f viewDelta = cam.lookAt - cam.position;
        const Vec3f fwd =
            (LengthSquared(viewDelta) > 1e-12f) ? Normalize(viewDelta) : Vec3f(0.0f, 0.0f, -1.0f);
        dist = Dot(probe.worldPos - cam.position, fwd);
        if (!std::isfinite(dist) || dist <= 1e-4f) {
            return std::nullopt;
        }
    }
    return Clamp(dist, 0.05f, 1000.0f);
}

} // namespace pbrt
