#pragma once

#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "denoise/denoiser.hpp"
#include "display/file_dialog.hpp"
#include "display/image_io.hpp"
#include "display/preview_window.hpp"
#include "display/viewport_ux.hpp"
#include "gpu/wavefront_integrator.hpp"
#include "lights/env_map.hpp"
#include "scene/scene_loader.hpp"

#ifdef _WIN32
#include <windows.h>
#endif

#include <GLFW/glfw3.h>
#ifndef APIENTRY
#define APIENTRY
#endif

#include <cuda_runtime.h>
#include <imgui.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace pbrt {
namespace preview_detail {

struct OrbitCameraController {
    CameraParams base{};
    Vec3f upAxis{0.0f, 1.0f, 0.0f};
    Vec3f basisX{1.0f, 0.0f, 0.0f};
    Vec3f basisZ{0.0f, 0.0f, 1.0f};
    float yaw = 0.0f;
    float pitch = 0.0f;
    float distance = 3.5f;
    Point3f target{0.0f, 1.0f, 0.0f};
    float vfovDeg = 40.0f;
    float lensRadius = 0.0f;
    float focalDistance = 3.5f;
    bool modified = false;
    bool poseModified = false;

    void Reset(const CameraParams& cam) {
        base = cam;
        modified = false;
        poseModified = false;
        target = cam.lookAt;
        vfovDeg = cam.vfovDeg;
        lensRadius = cam.lensRadius;
        upAxis = (LengthSquared(cam.up) > 1e-6f) ? Normalize(cam.up) : Vec3f(0.0f, 1.0f, 0.0f);
        Vec3f ref = (fabsf(upAxis.z) < 0.9f) ? Vec3f(0.0f, 0.0f, 1.0f) : Vec3f(0.0f, 1.0f, 0.0f);
        basisX = Normalize(Cross(upAxis, ref));
        basisZ = Cross(basisX, upAxis);
        Vec3f offset = cam.position - cam.lookAt;
        distance = std::max(0.2f, Length(offset));
        focalDistance = (cam.focalDistance < 1e5f) ? cam.focalDistance : distance;
        Vec3f dir = offset / distance;
        pitch = asinf(Clamp(Dot(dir, upAxis), -0.99f, 0.99f));
        yaw = atan2f(Dot(dir, basisX), Dot(dir, basisZ));
    }

    CameraParams Current() const {
        if (!modified) {
            return base;
        }
        CameraParams c = base;
        c.vfovDeg = vfovDeg;
        c.lensRadius = lensRadius;
        c.focalDistance = focalDistance;
        if (poseModified) {
            float cp = cosf(pitch);
            Vec3f offset =
                basisX * (sinf(yaw) * cp) + upAxis * sinf(pitch) + basisZ * (cosf(yaw) * cp);
            c.lookAt = target;
            c.position = target + offset * distance;
            c.up = upAxis;
            c.motionKeyframes.clear();
        }
        return c;
    }
};

struct DisplayExchange {
    std::mutex mtx;
    std::condition_variable cv;
    DeviceBuffer<uchar4> stagingRgba[3];
    cudaEvent_t stagingReady[3]{};
    uint32_t stagingW[3]{};
    uint32_t stagingH[3]{};
    int latestSlot = -1;
    int readingSlot = -1;
    uint64_t latestSeq = 0;
    uint64_t consumedSeq = 0;

    void Init() {
        for (auto& ev : stagingReady) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        }
    }

    void Destroy() {
        for (int i = 0; i < 3; ++i) {
            if (stagingReady[i] != nullptr) {
                CUDA_CHECK(cudaEventDestroy(stagingReady[i]));
                stagingReady[i] = nullptr;
            }
            stagingRgba[i].Free();
        }
    }

    void WaitForReaderIdle() {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [&]() { return readingSlot == -1; });
    }

    void PublishFrame(const DeviceBuffer<uchar4>& src, uint32_t w, uint32_t h,
                      cudaStream_t renderStream) {
        if (w == 0u || h == 0u || src.Empty()) return;

        int writeSlot = -1;
        {
            std::lock_guard<std::mutex> lock(mtx);
            for (int i = 0; i < 3; ++i) {
                if (i != latestSlot && i != readingSlot) {
                    writeSlot = i;
                    break;
                }
            }
        }
        if (writeSlot < 0) return;

        size_t count = static_cast<size_t>(w) * h;
        if (stagingW[writeSlot] != w || stagingH[writeSlot] != h ||
            stagingRgba[writeSlot].Size() != count) {
            if (stagingW[writeSlot] != 0u) {
                CUDA_CHECK(cudaEventSynchronize(stagingReady[writeSlot]));
            }
            stagingRgba[writeSlot].Resize(count);
            stagingW[writeSlot] = w;
            stagingH[writeSlot] = h;
        }

        stagingRgba[writeSlot].CopyFromAsync(src, count, renderStream);
        CUDA_CHECK(cudaEventRecord(stagingReady[writeSlot], renderStream));

        {
            std::lock_guard<std::mutex> lock(mtx);
            latestSlot = writeSlot;
            ++latestSeq;
        }
    }
};

struct PixelProbeRequest {
    uint64_t requestGen = 0u;
    uint32_t px = 0u;
    uint32_t py = 0u;
    bool forAutofocus = false;
};

struct PixelProbeReply {
    uint64_t resultGen = 0u;
    bool forAutofocus = false;
    PixelProbeResult probe{};
};

struct SharedPixelProbe {
    struct ProbeChannel {
        PixelProbeRequest req{};
        uint64_t servicedGen = 0u;
        PixelProbeReply reply{};
    };

    std::mutex mtx;
    ProbeChannel channels[2]{};

    static constexpr size_t ChannelIdx(bool forAutofocus) { return forAutofocus ? 0u : 1u; }

    uint64_t PostRequest(uint32_t px, uint32_t py, bool forAutofocus) {
        std::lock_guard<std::mutex> lock(mtx);
        ProbeChannel& ch = channels[ChannelIdx(forAutofocus)];
        ++ch.req.requestGen;
        ch.req.px = px;
        ch.req.py = py;
        ch.req.forAutofocus = forAutofocus;
        return ch.req.requestGen;
    }

    bool HasPending() {
        std::lock_guard<std::mutex> lock(mtx);
        return (channels[0].req.requestGen > channels[0].servicedGen) ||
               (channels[1].req.requestGen > channels[1].servicedGen);
    }

    bool TakePending(bool forAutofocus, PixelProbeRequest* out) {
        std::lock_guard<std::mutex> lock(mtx);
        const ProbeChannel& ch = channels[ChannelIdx(forAutofocus)];
        if (ch.req.requestGen <= ch.servicedGen) return false;
        *out = ch.req;
        return true;
    }

    void PublishReply(const PixelProbeRequest& req, bool isAutofocus, const PixelProbeResult& res) {
        std::lock_guard<std::mutex> lock(mtx);
        ProbeChannel& ch = channels[ChannelIdx(isAutofocus)];
        ch.servicedGen = std::max(ch.servicedGen, req.requestGen);
        ch.reply.resultGen = req.requestGen;
        ch.reply.forAutofocus = isAutofocus;
        ch.reply.probe = res;
    }

    bool PollReply(bool forAutofocus, uint64_t* seenGen, PixelProbeReply* out) {
        std::lock_guard<std::mutex> lock(mtx);
        const ProbeChannel& ch = channels[ChannelIdx(forAutofocus)];
        if (ch.reply.resultGen <= *seenGen) return false;
        *seenGen = ch.reply.resultGen;
        *out = ch.reply;
        return true;
    }
};

struct ControlStateData {
    bool shutdown = false;

    CameraParams camera;
    uint64_t camGen = 1;
    RenderSettings settings;
    uint64_t renderResetGen = 1;
    uint64_t displayGen = 1;

    float envIntensity = 1.0f;
    float envRotDeg = 0.0f;
    uint64_t envGen = 1;

    uint32_t width = 1280;
    uint32_t height = 720;
    uint64_t resizeGen = 1;

    bool interacting = false;
    std::chrono::steady_clock::time_point lastInteractTime;

    bool pauseRender = false;
    bool enableDenoise = false;
    bool dynamicInteractive = true;
    float targetSliceMs = 20.0f;
    int interactiveMaxDepth = 3;
    float minInteractiveScale = 0.25f;
    ExrWriteOptions exrOptions{};
    bool png16 = false;
    int jpegQuality = 92;
};

struct SharedControlState : ControlStateData {
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<RenderCommand> commands;
};

struct ControlSnapshot : ControlStateData {
    bool hasCommands = false;
};

inline ControlSnapshot ReadControlSnapshot(SharedControlState& ctrl) {
    std::lock_guard<std::mutex> lock(ctrl.mtx);
    ControlSnapshot s;
    static_cast<ControlStateData&>(s) = static_cast<const ControlStateData&>(ctrl);
    s.hasCommands = !ctrl.commands.empty();
    return s;
}

struct SubdivSourceGeometry {
    HostTriangleMesh mesh;
    std::vector<HostTriangleMesh> blasMeshes;
    std::vector<GpuAreaLight> areaLights;
    std::vector<GpuMaterial> materials;
    std::vector<GpuMaterialExt> materialExt;
    std::vector<GpuMaterialSpectral> materialSpectral;
    std::vector<TriGeomMotion> triMotion;
    std::vector<TriNormalMotion> triNormalMotion;
    std::vector<std::vector<Point3f>> triKeyVerts;
    std::vector<std::vector<Normal3f>> triKeyNormals;
    std::vector<std::vector<TriGeomMotion>> blasTriMotion;
    std::vector<std::vector<TriNormalMotion>> blasTriNormalMotion;
    std::vector<DeformableMeshBinding> deformBindings;
    bool valid = false;

    void Capture(const SceneData& src) {
        mesh = src.mesh;
        blasMeshes = src.blasMeshes;
        areaLights = src.areaLights;
        materials = src.materials;
        materialExt = src.materialExt;
        materialSpectral = src.materialSpectral;
        triMotion = src.triMotion;
        triNormalMotion = src.triNormalMotion;
        triKeyVerts = src.triKeyVerts;
        triKeyNormals = src.triKeyNormals;
        blasTriMotion = src.blasTriMotion;
        blasTriNormalMotion = src.blasTriNormalMotion;
        deformBindings = src.animation.deformBindings;
        valid = true;
    }

    void RestoreInto(SceneData* dst) const {
        if (!valid || dst == nullptr) return;
        dst->mesh = mesh;
        dst->blasMeshes = blasMeshes;
        dst->areaLights = areaLights;
        dst->materials = materials;
        dst->materialExt = materialExt;
        dst->materialSpectral = materialSpectral;
        dst->triMotion = triMotion;
        dst->triNormalMotion = triNormalMotion;
        dst->triKeyVerts = triKeyVerts;
        dst->triKeyNormals = triKeyNormals;
        dst->blasTriMotion = blasTriMotion;
        dst->blasTriNormalMotion = blasTriNormalMotion;
        dst->animation.deformBindings = deformBindings;
    }
};

struct SharedTelemetry {
    std::mutex mtx;
    TelemetryData data;

    TelemetryData Snapshot() {
        std::lock_guard<std::mutex> lock(mtx);
        return data;
    }

    void SetExportMessage(const std::string& msg) {
        std::lock_guard<std::mutex> lock(mtx);
        data.exportMsg = msg;
        ++data.exportMsgGen;
    }

    void SetModeLabel(const char* label) {
        std::lock_guard<std::mutex> lock(mtx);
        data.modeLabel = label;
    }

    void SetLoading(bool loading, const char* label = nullptr) {
        std::lock_guard<std::mutex> lock(mtx);
        data.isBusyLoading = loading;
        if (label != nullptr) {
            data.modeLabel = label;
        }
    }

    template <typename Fn> void Update(Fn&& fn) {
        std::lock_guard<std::mutex> lock(mtx);
        fn(data);
    }
};

struct SharedSceneInfo {
    std::mutex mtx;
    SceneInfo data;

    bool PollIfChanged(uint64_t* seenRevision, SceneInfo* out) {
        std::lock_guard<std::mutex> lock(mtx);
        if (data.sceneRevision == *seenRevision) return false;
        *seenRevision = data.sceneRevision;
        *out = data;
        return true;
    }
};

struct PreviewUiState {
    static constexpr uint32_t kMaxTexResChoices[5] = {0u, 4096u, 2048u, 1024u, 512u};

    bool vsyncEnabled = true;
    int activeCamIdx = 0;
    BuiltinSceneId currentSceneId = BuiltinSceneId::kCornell;
    int maxTexResIdx = 0;
    uint32_t currentMaxTexRes = 0;
    bool useBvhCache = false;

    char scenePathBuf[512]{};
    char envPathBuf[512]{};
    char lensPathBuf[512]{};

    AspectLockMode aspectLockMode = AspectLockMode::kFree;
    uint32_t filmWidth = 1280u;
    uint32_t filmHeight = 720u;
    int filmWidthEdit = 1280;
    int filmHeightEdit = 720;
    float nativeAspectRatio = 16.0f / 9.0f;

    CropMarqueeState cropMarquee{};
    bool cropToolActive = false;
    bool pickFocusMode = false;
    std::string autofocusStatusMsg;

    bool pixelInspectorOpen = false;
    bool inspectorPinned = false;
    uint32_t pinnedPx = 0u;
    uint32_t pinnedPy = 0u;
    uint32_t lastInspectReqPx = 0xFFFFFFFFu;
    uint32_t lastInspectReqPy = 0xFFFFFFFFu;
    ProgressiveRenderSession::Clock::time_point lastInspectReqTime =
        ProgressiveRenderSession::Clock::now() - std::chrono::seconds(1);
    ProgressiveRenderSession::Clock::time_point lastPinnedRefreshTime =
        ProgressiveRenderSession::Clock::now() - std::chrono::seconds(1);
    PixelProbeResult inspectedProbe{};

    float envIntensity = 1.0f;
    float envRotDeg = 0.0f;
    bool usePhysicalSky = false;
    PhysicalSkyParams physicalSky{};
    float fogDensity = 0.0f;
    float fogG = 0.3f;
    int fogPhaseIdx = 0;
    bool syncedSkyFog = false;

    bool enableDenoise = false;
    int denoiserIdx = 0;
    bool adaptiveEnabled = false;
    float adaptiveThresh = 0.015f;
    bool pauseRender = false;
    bool dynamicInteractive = true;
    float targetSliceMs = 20.0f;
    int interactiveMaxDepth = 3;
    float minInteractiveScale = 0.25f;
    RenderSettings settings;
    ExrWriteOptions exrOptions{};
    bool png16 = false;
    int jpegQuality = 92;
    char ocioConfigBuf[512]{};
    char lutPathBuf[512]{};

    int animClipIdx = 0;
    int skinningMode = 0;
    AnimationPlaybackState animPlayback{};
    uint64_t nextAnimFrameGen = 0u;
    uint64_t inflightAnimFrameGen = 0u;
    ProgressiveRenderSession::Clock::time_point animCmdSentTime =
        ProgressiveRenderSession::Clock::now();
    ProgressiveRenderSession::Clock::time_point lastAnimStepTime =
        ProgressiveRenderSession::Clock::now();

    int subdivSchemeIdx = 0;
    int subdivLevels = 0;
    bool adaptiveSubdiv = false;
    float adaptiveTargetPx = 4.0f;
    char dispMapBuf[260]{};
    float dispScale = 0.0f;
    float dispMidlevel = 0.5f;
    bool dispVector = false;

    int selectedMatIdx = 0;
    MaterialInspectorEntry editMat{};
    size_t prevMatCount = 0u;
    std::string prevMatSceneName;

    int selectedLightIdx = 0;
    PunctualLightInspectorEntry editLight{};
    size_t prevLightCount = 0u;
    std::string prevLightSceneName;

    double lastMouseX = 0.0;
    double lastMouseY = 0.0;
    bool mouseInit = false;

    void InitializeFrom(const LaunchOptions& opts, const RenderSettings& initialSettings,
                        uint32_t initW, uint32_t initH) {
        currentSceneId = opts.initialScene;
        currentMaxTexRes = opts.maxTexRes;
        maxTexResIdx = 0;
        for (int i = 0; i < 5; ++i) {
            if (opts.maxTexRes == kMaxTexResChoices[i]) {
                maxTexResIdx = i;
                break;
            }
        }
        useBvhCache = !opts.bvhCachePath.empty();
        if (!opts.sceneFiles.empty()) {
            std::snprintf(scenePathBuf, sizeof(scenePathBuf), "%s",
                          opts.sceneFiles.front().c_str());
        }
        std::snprintf(envPathBuf, sizeof(envPathBuf), "%s", opts.lighting.envMapPath.c_str());
        std::snprintf(lensPathBuf, sizeof(lensPathBuf), "%s", opts.camera.lensFile.c_str());

        filmWidth = initW;
        filmHeight = initH;
        filmWidthEdit = static_cast<int>(initW);
        filmHeightEdit = static_cast<int>(initH);
        if (initH > 0u) {
            nativeAspectRatio = static_cast<float>(initW) / static_cast<float>(initH);
        }

        envIntensity = opts.lighting.envIntensity.value_or(1.0f);
        envRotDeg = opts.lighting.envRotDeg.value_or(0.0f);
        usePhysicalSky = opts.lighting.physicalSky;
        fogDensity = std::max(0.0f, opts.lighting.fogDensity);
        fogG = opts.lighting.fogG;
        fogPhaseIdx =
            EnumDescriptorIndex(kPhaseFunctionTypeDescriptors, static_cast<PhaseFunctionType>(0));
        if (const auto parsedPhase =
                TryParseEnumDescriptor(kPhaseFunctionTypeDescriptors, opts.lighting.fogPhase)) {
            fogPhaseIdx = EnumDescriptorIndex(kPhaseFunctionTypeDescriptors, *parsedPhase);
        }

        enableDenoise = opts.enableDenoise;
        denoiserIdx = EnumDescriptorIndex(kDenoiserBackendPrefDescriptors, opts.denoiserPref);
        adaptiveEnabled = (opts.render.adaptiveThreshold > 0.0f);
        adaptiveThresh =
            (opts.render.adaptiveThreshold > 0.0f) ? opts.render.adaptiveThreshold : 0.015f;
        settings = initialSettings;
        exrOptions = opts.exrOptions;
        png16 = opts.png16;
        jpegQuality = opts.jpegQuality;
        std::snprintf(ocioConfigBuf, sizeof(ocioConfigBuf), "%s",
                      initialSettings.colorMgmt.ocioConfig.c_str());
        std::snprintf(lutPathBuf, sizeof(lutPathBuf), "%s",
                      initialSettings.colorMgmt.lutPath.c_str());

        skinningMode =
            EnumDescriptorIndex(kSkinningModeDescriptors, opts.geometryOverrides.skinningMode);
        animPlayback.timeSec = opts.animTime;
        subdivSchemeIdx =
            EnumDescriptorIndex(kSubdivSchemeDescriptors, opts.geometryOverrides.subdivScheme);
        subdivLevels = static_cast<int>(opts.geometryOverrides.subdivLevels);
        adaptiveSubdiv = opts.geometryOverrides.adaptiveSubdiv;
        adaptiveTargetPx = opts.geometryOverrides.adaptiveTargetPx;
        std::snprintf(dispMapBuf, sizeof(dispMapBuf), "%s",
                      opts.geometryOverrides.displacementMap.c_str());
        dispScale = opts.geometryOverrides.displacementScale;
        dispMidlevel = opts.geometryOverrides.displacementMidlevel;
        dispVector = opts.geometryOverrides.displacementVector;
    }
};

struct UiFrameMutations {
    bool camChanged = false;
    bool resetChanged = false;
    bool displayChanged = false;
    bool envChanged = false;
    bool sliderInteracting = false;
    std::deque<RenderCommand> pendingCmds;
};

template <typename Enum, size_t AliasN, size_t N>
bool ComboEnum(const char* label, const std::array<EnumDescriptor<Enum, AliasN>, N>& descriptors,
               Enum* value) {
    const auto labels = EnumUiLabels(descriptors);
    int idx = EnumDescriptorIndex(descriptors, *value);
    if (!ImGui::Combo(label, &idx, labels.data(), static_cast<int>(labels.size()))) {
        return false;
    }
    *value = descriptors[static_cast<size_t>(idx)].value;
    return true;
}

template <typename Enum, size_t AliasN, size_t N>
bool ComboEnum(const char* label, const std::array<EnumDescriptor<Enum, AliasN>, N>& descriptors,
               int* idx) {
    const auto labels = EnumUiLabels(descriptors);
    return ImGui::Combo(label, idx, labels.data(), static_cast<int>(labels.size()));
}

template <typename VecT>
bool DragVec3(const char* label, VecT* v, float speed, UiFrameMutations* mut = nullptr) {
    float arr[3] = {v->x, v->y, v->z};
    const bool changed = ImGui::DragFloat3(label, arr, speed);
    if (changed) {
        *v = VecT(arr[0], arr[1], arr[2]);
    }
    if (mut != nullptr && ImGui::IsItemActive()) {
        mut->sliderInteracting = true;
    }
    return changed;
}

template <size_t N>
std::optional<std::string> FileBrowseRow(const char* label, const char* browseButtonLabel,
                                         char (&buf)[N], FileDialogFilter filter,
                                         bool writeBufOnPick = true,
                                         ImGuiInputTextFlags inputFlags = 0) {
    const bool submitted = ImGui::InputText(label, buf, N, inputFlags);
    ImGui::SameLine();
    if (ImGui::Button(browseButtonLabel)) {
        if (auto chosen = ShowOpenFileDialog(filter, buf)) {
            if (writeBufOnPick) {
                std::snprintf(buf, N, "%s", chosen->c_str());
            }
            return chosen;
        }
    }
    if ((inputFlags & ImGuiInputTextFlags_EnterReturnsTrue) != 0 && submitted) {
        return std::string(buf);
    }
    return std::nullopt;
}

std::string SanitizeOutputStem(const std::string& raw, BuiltinSceneId fallbackScene);
void PublishSceneInfo(SharedSceneInfo& shared, const SceneData& sd, const SceneResource& res,
                      int preferredCamIdx, bool resetCamera, uint32_t renderWidth = 0u,
                      uint32_t renderHeight = 0u, const RenderSettings* initialSettings = nullptr);
void RenderWorkerMain(const LaunchOptions& opts, SharedControlState& ctrl, SharedTelemetry& telem,
                      SharedSceneInfo& sceneInfo, DisplayExchange& displayExchange,
                      SharedPixelProbe& pixelProbe);

Vec3f PreviewProbeSwatchSRGB(const Vec3f& linearRgb, const RenderSettings& settings);
void ApplyAutofocusFromProbe(const PixelProbeResult& probe, OrbitCameraController& camCtrl,
                             PreviewUiState& ui, UiFrameMutations& mut);
void ApplyColorLutOrOcioPath(const std::string& path, PreviewUiState& ui, UiFrameMutations& mut);
void ApplyLensFilePath(const std::string& path, OrbitCameraController& camCtrl, PreviewUiState& ui,
                       UiFrameMutations& mut);
void ProcessDroppedFiles(std::vector<std::string>& droppedFiles, GLFWwindow* window,
                         OrbitCameraController& camCtrl, PreviewUiState& ui, UiFrameMutations& mut);
void HandleViewportInput(GLFWwindow* window, const ImGuiIO& io, OrbitCameraController& camCtrl,
                         PreviewUiState& ui, SharedPixelProbe& pixelProbe, float dt, uint32_t fbW,
                         uint32_t fbH, const ViewportRect& glRect, uint32_t filmW, uint32_t filmH,
                         UiFrameMutations& mut, bool* isInteractingNow);

uint32_t ComputeLockedFilmHeight(uint32_t filmWidth, AspectLockMode mode, float sceneNativeAspect,
                                 uint32_t customHeight);
void PushAnimCommand(
    PreviewUiState& ui, UiFrameMutations& mut,
    ProgressiveRenderSession::Clock::time_point sentTime = ProgressiveRenderSession::Clock::now());
void DrawViewportOverlays(uint32_t fbW, uint32_t fbH, const ViewportRect& glRect, uint32_t filmW,
                          uint32_t filmH, const ImGuiIO& io, const PreviewUiState& ui);
void DrawControlPanels(const cudaDeviceProp& devProp, const ImGuiIO& io, uint32_t fbW, uint32_t fbH,
                       uint32_t filmW, uint32_t filmH, const TelemetryData& rep,
                       const SceneInfo& scene, OrbitCameraController& camCtrl, PreviewUiState& ui,
                       UiFrameMutations& mut);

} // namespace preview_detail
} // namespace pbrt
