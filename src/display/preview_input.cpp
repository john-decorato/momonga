#include "display/preview_window_internal.hpp"

#include "color/color_spaces.cuh"
#include "core/io_utils.hpp"

namespace pbrt {
namespace preview_detail {

namespace {

struct ViewportMouseContext {
    GLFWwindow* window = nullptr;
    const ImGuiIO& io;
    float fbMouseX = 0.0f;
    float fbMouseY = 0.0f;
    uint32_t fbH = 0u;
    const ViewportRect& glRect;
    bool mouseInFilm = false;
    uint32_t hoverPx = 0u;
    uint32_t hoverPy = 0u;
    float hoverNx = 0.0f;
    float hoverNy = 0.0f;
    double dx = 0.0;
    double dy = 0.0;
};

void HandleViewportMouseTools(const ViewportMouseContext& mc, PreviewUiState& ui,
                              SharedPixelProbe& pixelProbe, UiFrameMutations& mut,
                              bool* toolConsumedLeftMouse, bool* autofocusClickThisFrame) {
    const bool leftClicked = ImGui::IsMouseClicked(ImGuiMouseButton_Left);
    const bool leftDown = (glfwGetMouseButton(mc.window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS);
    const bool midClicked = ImGui::IsMouseClicked(ImGuiMouseButton_Middle);

    if ((ui.pickFocusMode || mc.io.KeyAlt) && leftClicked && mc.mouseInFilm) {
        pixelProbe.PostRequest(mc.hoverPx, mc.hoverPy, true);
        *toolConsumedLeftMouse = true;
        *autofocusClickThisFrame = true;
    } else if (ui.pickFocusMode || mc.io.KeyAlt) {
        *toolConsumedLeftMouse = leftDown;
    }

    const bool wantMarquee = (ui.cropToolActive || mc.io.KeyCtrl);
    if (!*toolConsumedLeftMouse &&
        (wantMarquee || ui.cropMarquee.phase == CropMarqueePhase::kDragging)) {
        if (leftClicked && wantMarquee && mc.mouseInFilm) {
            ui.cropMarquee.BeginDrag(mc.hoverNx, mc.hoverNy);
            *toolConsumedLeftMouse = true;
        } else if (ui.cropMarquee.phase == CropMarqueePhase::kDragging) {
            const float rectW = static_cast<float>(std::max(1, mc.glRect.w));
            const float rectH = static_cast<float>(std::max(1, mc.glRect.h));
            const float topLeftY =
                static_cast<float>(mc.fbH) - static_cast<float>(mc.glRect.y + mc.glRect.h);
            const float clampedNx =
                Clamp((mc.fbMouseX - static_cast<float>(mc.glRect.x)) / rectW, 0.0f, 1.0f);
            const float clampedNy = Clamp((mc.fbMouseY - topLeftY) / rectH, 0.0f, 1.0f);
            if (leftDown) {
                ui.cropMarquee.UpdateDrag(clampedNx, clampedNy);
            } else if (const std::optional<RenderCropWindow> cw = ui.cropMarquee.EndDrag(0.01f)) {
                ui.settings.cropWindow = *cw;
                mut.resetChanged = true;
                ui.cropToolActive = false;
            }
            *toolConsumedLeftMouse = true;
        } else if (wantMarquee && leftDown) {
            *toolConsumedLeftMouse = true;
        }
    }

    if (ui.pixelInspectorOpen && mc.mouseInFilm &&
        (midClicked || (mc.io.KeyShift && leftClicked && !*toolConsumedLeftMouse))) {
        if (ui.inspectorPinned) {
            ui.inspectorPinned = false;
        } else {
            ui.inspectorPinned = true;
            ui.pinnedPx = mc.hoverPx;
            ui.pinnedPy = mc.hoverPy;
            pixelProbe.PostRequest(mc.hoverPx, mc.hoverPy, false);
            ui.lastInspectReqPx = mc.hoverPx;
            ui.lastInspectReqPy = mc.hoverPy;
            ui.lastInspectReqTime = ProgressiveRenderSession::Clock::now();
            ui.lastPinnedRefreshTime = ui.lastInspectReqTime;
        }
        if (mc.io.KeyShift && leftClicked) {
            *toolConsumedLeftMouse = true;
        }
    }
}

void HandleViewportCameraOrbitPanZoom(const ViewportMouseContext& mc, bool toolConsumedLeftMouse,
                                      OrbitCameraController& camCtrl, UiFrameMutations& mut,
                                      bool* isInteractingNow) {
    const bool leftDown = (glfwGetMouseButton(mc.window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS);
    const bool rightDown = (glfwGetMouseButton(mc.window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS);

    if (!toolConsumedLeftMouse && leftDown) {
        *isInteractingNow = true;
        if (mc.dx != 0.0 || mc.dy != 0.0) {
            camCtrl.yaw -= static_cast<float>(mc.dx) * 0.005f;
            camCtrl.pitch =
                Clamp(camCtrl.pitch + static_cast<float>(mc.dy) * 0.005f, -1.45f, 1.45f);
            camCtrl.poseModified = true;
            mut.camChanged = true;
        }
    }
    if (rightDown) {
        *isInteractingNow = true;
        if (mc.dx != 0.0 || mc.dy != 0.0) {
            const CameraParams cur = camCtrl.Current();
            const Vec3f fwd = Normalize(cur.lookAt - cur.position);
            const Vec3f right = Normalize(Cross(fwd, cur.up));
            const Vec3f up = Cross(right, fwd);
            const float scale = camCtrl.distance * 0.0015f;
            camCtrl.target +=
                (-right * static_cast<float>(mc.dx) + up * static_cast<float>(mc.dy)) * scale;
            camCtrl.poseModified = true;
            mut.camChanged = true;
        }
    }
    if (mc.io.MouseWheel != 0.0f) {
        camCtrl.distance = std::max(0.2f, camCtrl.distance * powf(0.9f, mc.io.MouseWheel));
        camCtrl.poseModified = true;
        mut.camChanged = true;
        *isInteractingNow = true;
    }
}

void PollPixelInspectorRequests(const ImGuiIO& io, PreviewUiState& ui, SharedPixelProbe& pixelProbe,
                                bool mouseInFilm, uint32_t hoverPx, uint32_t hoverPy,
                                bool autofocusClickThisFrame, bool isInteractingNow) {
    if (!ui.pixelInspectorOpen || autofocusClickThisFrame) return;
    const auto now = ProgressiveRenderSession::Clock::now();
    if (ui.inspectorPinned) {
        if ((now - ui.lastPinnedRefreshTime) >= std::chrono::milliseconds(250)) {
            pixelProbe.PostRequest(ui.pinnedPx, ui.pinnedPy, false);
            ui.lastPinnedRefreshTime = now;
        }
    } else if (!io.WantCaptureMouse && mouseInFilm && !isInteractingNow &&
               ui.cropMarquee.phase == CropMarqueePhase::kIdle) {
        const bool moved = (hoverPx != ui.lastInspectReqPx || hoverPy != ui.lastInspectReqPy);
        const bool elapsed = (now - ui.lastInspectReqTime) >= std::chrono::milliseconds(150);
        if (moved || elapsed) {
            pixelProbe.PostRequest(hoverPx, hoverPy, false);
            ui.lastInspectReqPx = hoverPx;
            ui.lastInspectReqPy = hoverPy;
            ui.lastInspectReqTime = now;
        }
    }
}

void HandleViewportKeyboardFly(GLFWwindow* window, OrbitCameraController& camCtrl, float dt,
                               UiFrameMutations& mut, bool* isInteractingNow) {
    float speedMult = 1.0f;
    if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
        glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS) {
        speedMult = 3.0f;
    } else if (glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS ||
               glfwGetKey(window, GLFW_KEY_RIGHT_CONTROL) == GLFW_PRESS) {
        speedMult = 0.25f;
    }
    const float speed = 1.6f * camCtrl.distance * speedMult * dt;
    const CameraParams cur = camCtrl.Current();
    const Vec3f fwd = Normalize(cur.lookAt - cur.position);
    const Vec3f right = Normalize(Cross(fwd, cur.up));
    const Vec3f up = Cross(right, fwd);
    bool movedKey = false;
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) {
        camCtrl.target += fwd * speed;
        movedKey = true;
    }
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) {
        camCtrl.target -= fwd * speed;
        movedKey = true;
    }
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) {
        camCtrl.target -= right * speed;
        movedKey = true;
    }
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) {
        camCtrl.target += right * speed;
        movedKey = true;
    }
    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) {
        camCtrl.target += up * speed;
        movedKey = true;
    }
    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) {
        camCtrl.target -= up * speed;
        movedKey = true;
    }
    if (movedKey) {
        camCtrl.poseModified = true;
        mut.camChanged = true;
        *isInteractingNow = true;
    }
}

} // namespace

Vec3f PreviewProbeSwatchSRGB(const Vec3f& linearRgb, const RenderSettings& settings) {
    Vec3f col = Max(Vec3f(0.0f), linearRgb) * std::exp2(settings.exposure);
    if (!IsFinite(col)) {
        col = Vec3f(0.0f);
    }
    if (settings.tonemap == TonemapMode::kACES) {
        col = EvalACESFitted(col);
    } else if (settings.tonemap == TonemapMode::kReinhard) {
        col = col / (Vec3f(1.0f) + col);
    } else if (settings.tonemap == TonemapMode::kAgX) {
        col = EvalAgXTonemap(col, settings.colorMgmt.agxLook);
    } else if (settings.tonemap == TonemapMode::kPBRNeutral) {
        col = EvalPBRNeutralTonemap(col);
    } else {
        col = ClampVec(col, 0.0f, 1.0f);
    }
    return Vec3f(LinearToSRGB(col.x), LinearToSRGB(col.y), LinearToSRGB(col.z));
}

void ApplyAutofocusFromProbe(const PixelProbeResult& probe, OrbitCameraController& camCtrl,
                             PreviewUiState& ui, UiFrameMutations& mut) {
    const std::optional<float> focusDist = ComputeAutofocusDistance(probe, camCtrl.Current());
    if (focusDist.has_value()) {
        camCtrl.focalDistance = *focusDist;
        camCtrl.base.focalDistance = *focusDist;
        camCtrl.modified = true;
        mut.camChanged = true;
        char buf[64]{};
        std::snprintf(buf, sizeof(buf), "Autofocus: %.2f m", *focusDist);
        ui.autofocusStatusMsg = buf;
    } else {
        ui.autofocusStatusMsg = "Autofocus: miss";
    }
}

void ApplyColorLutOrOcioPath(const std::string& path, PreviewUiState& ui, UiFrameMutations& mut) {
    const std::string ext = LowerExtension(path);
    if (ext == ".ocio") {
        std::snprintf(ui.ocioConfigBuf, sizeof(ui.ocioConfigBuf), "%s", path.c_str());
        ui.lutPathBuf[0] = '\0';
        ui.settings.colorMgmt.ocioConfig = path;
        ui.settings.colorMgmt.lutPath.clear();
        mut.displayChanged = true;
    } else if (!path.empty()) {
        std::snprintf(ui.lutPathBuf, sizeof(ui.lutPathBuf), "%s", path.c_str());
        ui.ocioConfigBuf[0] = '\0';
        ui.settings.colorMgmt.lutPath = path;
        ui.settings.colorMgmt.ocioConfig.clear();
        mut.displayChanged = true;
    }
}

void ApplyLensFilePath(const std::string& path, OrbitCameraController& camCtrl, PreviewUiState& ui,
                       UiFrameMutations& mut) {
    std::snprintf(ui.lensPathBuf, sizeof(ui.lensPathBuf), "%s", path.c_str());
    camCtrl.base.lensFile = path;
    camCtrl.base.lensPresetId = 0u;
    camCtrl.base.type = CameraType::kRealistic;
    camCtrl.modified = true;
    mut.camChanged = true;
}

void ProcessDroppedFiles(std::vector<std::string>& droppedFiles, GLFWwindow* window,
                         OrbitCameraController& camCtrl, PreviewUiState& ui,
                         UiFrameMutations& mut) {
    if (droppedFiles.empty()) return;
    std::vector<std::string> batch;
    batch.swap(droppedFiles);
    const bool shiftHeld = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                            glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);
    for (const std::string& path : batch) {
        switch (ClassifyDroppedFile(path)) {
        case DroppedFileKind::kScene: {
            std::snprintf(ui.scenePathBuf, sizeof(ui.scenePathBuf), "%s", path.c_str());
            RenderCommand c;
            c.type = shiftHeld ? RenderCommandType::kAppendFile : RenderCommandType::kLoadFile;
            c.path = path;
            c.envPath = ui.envPathBuf;
            c.maxTexRes = ui.currentMaxTexRes;
            c.useBvhCache = ui.useBvhCache;
            PushCoalescedCommand(&mut.pendingCmds, std::move(c));
            break;
        }
        case DroppedFileKind::kEnvMap: {
            std::snprintf(ui.envPathBuf, sizeof(ui.envPathBuf), "%s", path.c_str());
            RenderCommand c;
            c.type = RenderCommandType::kLoadEnv;
            c.path = path;
            PushCoalescedCommand(&mut.pendingCmds, std::move(c));
            break;
        }
        case DroppedFileKind::kLutOrOcio:
            ApplyColorLutOrOcioPath(path, ui, mut);
            break;
        case DroppedFileKind::kLensFile:
            ApplyLensFilePath(path, camCtrl, ui, mut);
            break;
        case DroppedFileKind::kUnknown:
        default:
            break;
        }
    }
}

void HandleViewportInput(GLFWwindow* window, const ImGuiIO& io, OrbitCameraController& camCtrl,
                         PreviewUiState& ui, SharedPixelProbe& pixelProbe, float dt, uint32_t fbW,
                         uint32_t fbH, const ViewportRect& glRect, uint32_t filmW, uint32_t filmH,
                         UiFrameMutations& mut, bool* isInteractingNow) {
    double mx = 0.0;
    double my = 0.0;
    glfwGetCursorPos(window, &mx, &my);
    if (!ui.mouseInit) {
        ui.lastMouseX = mx;
        ui.lastMouseY = my;
        ui.mouseInit = true;
    }
    const double dx = mx - ui.lastMouseX;
    const double dy = my - ui.lastMouseY;
    ui.lastMouseX = mx;
    ui.lastMouseY = my;

    const float scaleX =
        (io.DisplaySize.x > 0.0f && fbW > 0u) ? (static_cast<float>(fbW) / io.DisplaySize.x) : 1.0f;
    const float scaleY =
        (io.DisplaySize.y > 0.0f && fbH > 0u) ? (static_cast<float>(fbH) / io.DisplaySize.y) : 1.0f;
    const float fbMouseX = static_cast<float>(mx) * scaleX;
    const float fbMouseY = static_cast<float>(my) * scaleY;

    if (!io.WantCaptureKeyboard) {
        if (ImGui::IsKeyPressed(ImGuiKey_I, false)) {
            ui.pixelInspectorOpen = !ui.pixelInspectorOpen;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
            ui.cropMarquee.Cancel();
            ui.cropToolActive = false;
            ui.pickFocusMode = false;
        }
    }

    uint32_t hoverPx = 0u;
    uint32_t hoverPy = 0u;
    float hoverNx = 0.0f;
    float hoverNy = 0.0f;
    const bool mouseInFilm = WindowToFilmPixel(fbMouseX, fbMouseY, fbW, fbH, glRect, filmW, filmH,
                                               &hoverPx, &hoverPy, &hoverNx, &hoverNy);

    bool toolConsumedLeftMouse = false;
    bool autofocusClickThisFrame = false;

    if (!io.WantCaptureMouse) {
        const ViewportMouseContext mc{window,  io,          fbMouseX, fbMouseY, fbH,
                                      glRect,  mouseInFilm, hoverPx,  hoverPy,  hoverNx,
                                      hoverNy, dx,          dy};
        HandleViewportMouseTools(mc, ui, pixelProbe, mut, &toolConsumedLeftMouse,
                                 &autofocusClickThisFrame);
        HandleViewportCameraOrbitPanZoom(mc, toolConsumedLeftMouse, camCtrl, mut, isInteractingNow);
    } else if (ui.cropMarquee.phase == CropMarqueePhase::kDragging &&
               glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_RELEASE) {
        if (const std::optional<RenderCropWindow> cw = ui.cropMarquee.EndDrag(0.01f)) {
            ui.settings.cropWindow = *cw;
            mut.resetChanged = true;
            ui.cropToolActive = false;
        }
    }

    PollPixelInspectorRequests(io, ui, pixelProbe, mouseInFilm, hoverPx, hoverPy,
                               autofocusClickThisFrame, *isInteractingNow);

    if (!io.WantCaptureKeyboard) {
        HandleViewportKeyboardFly(window, camCtrl, dt, mut, isInteractingNow);
    }

    if (mut.camChanged) {
        camCtrl.modified = true;
    }
}

} // namespace preview_detail
} // namespace pbrt
