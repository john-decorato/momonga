#include "display/preview_window_internal.hpp"

namespace pbrt {
namespace preview_detail {

namespace {

bool InteractiveSliderFloat(const char* label, float* v, float vMin, float vMax, const char* fmt,
                            UiFrameMutations& mut, ImGuiSliderFlags flags = 0) {
    const bool changed = ImGui::SliderFloat(label, v, vMin, vMax, fmt, flags);
    if (ImGui::IsItemActive()) {
        mut.sliderInteracting = true;
    }
    return changed;
}

bool ColorEditVec3(const char* label, Vec3f* v, UiFrameMutations* mut = nullptr) {
    float arr[3] = {v->x, v->y, v->z};
    const bool changed = ImGui::ColorEdit3(label, arr);
    if (changed) {
        *v = Vec3f(arr[0], arr[1], arr[2]);
    }
    if (mut != nullptr && ImGui::IsItemActive()) {
        mut->sliderInteracting = true;
    }
    return changed;
}

bool SliderVec3(const char* label, Vec3f* v, float vMin, float vMax, const char* fmt,
                UiFrameMutations* mut = nullptr) {
    float arr[3] = {v->x, v->y, v->z};
    const bool changed = ImGui::SliderFloat3(label, arr, vMin, vMax, fmt);
    if (changed) {
        *v = Vec3f(arr[0], arr[1], arr[2]);
    }
    if (mut != nullptr && ImGui::IsItemActive()) {
        mut->sliderInteracting = true;
    }
    return changed;
}

void SaveCommandButton(const char* label, RenderCommandType cmdType, UiFrameMutations& mut,
                       std::optional<FileDialogFilter> dialogFilter = std::nullopt,
                       const std::string& defaultName = {}) {
    if (!ImGui::Button(label)) {
        return;
    }
    RenderCommand c;
    c.type = cmdType;
    if (dialogFilter.has_value()) {
        const auto chosen = ShowSaveFileDialog(*dialogFilter, defaultName);
        if (!chosen.has_value()) {
            return;
        }
        c.path = *chosen;
    }
    PushCoalescedCommand(&mut.pendingCmds, std::move(c));
}

const char* MaterialTypeLabel(MaterialType t) {
    switch (t) {
    case MaterialType::kMatte:
        return "Matte";
    case MaterialType::kMirror:
        return "Mirror";
    case MaterialType::kGlass:
        return "Glass";
    case MaterialType::kMetal:
        return "Metal";
    case MaterialType::kPlastic:
        return "Plastic";
    case MaterialType::kPrincipled:
        return "Principled";
    case MaterialType::kTranslucent:
        return "Translucent";
    case MaterialType::kSubstrate:
        return "Substrate";
    case MaterialType::kSubsurface:
        return "Subsurface";
    case MaterialType::kHair:
        return "Hair";
    case MaterialType::kLayered:
        return "Layered";
    case MaterialType::kMix:
        return "Mix";
    case MaterialType::kInterface:
        return "Interface";
    default:
        return "Unknown";
    }
}

const char* PunctualLightTypeLabel(PunctualLightType t) {
    switch (t) {
    case PunctualLightType::kDirectional:
        return "Directional";
    case PunctualLightType::kPoint:
        return "Point";
    case PunctualLightType::kSpot:
        return "Spot";
    case PunctualLightType::kSphere:
        return "Sphere";
    case PunctualLightType::kDisk:
        return "Disk";
    case PunctualLightType::kQuad:
        return "Quad";
    default:
        return "Light";
    }
}

void DrawTelemetryHudSection(const cudaDeviceProp& devProp, const ImGuiIO& io, uint32_t fbW,
                             uint32_t fbH, uint32_t filmW, uint32_t filmH, const TelemetryData& rep,
                             const SceneInfo& scene, const RenderSettings& settings,
                             bool adaptiveEnabled) {
    ImGui::Text("GPU: %s", devProp.name);
    ImGui::Text("UI: %.1f FPS | Window: %u x %u | Film: %u x %u", io.Framerate, fbW, fbH, filmW,
                filmH);
    ImGui::Text("Renderer: %s (%u x %u)", rep.modeLabel.c_str(), rep.activeWidth, rep.activeHeight);
    if (rep.activeTileCount > 1u) {
        if (settings.targetSpp > 0u) {
            ImGui::Text("SPP: %u / %u (Tile %u/%u) | Slice: %.2f ms (Est: %.1f ms)",
                        rep.completedSpp, settings.targetSpp, rep.activeTileIdx,
                        rep.activeTileCount, rep.lastSliceMs, rep.estFullResMs);
        } else {
            ImGui::Text("SPP: %u (Tile %u/%u) | Slice: %.2f ms (Est: %.1f ms)", rep.completedSpp,
                        rep.activeTileIdx, rep.activeTileCount, rep.lastSliceMs, rep.estFullResMs);
        }
    } else if (rep.maxBounce > 0) {
        if (settings.targetSpp > 0u) {
            ImGui::Text("SPP: %u / %u (Bounce %d/%d) | Slice: %.2f ms (Est: %.1f ms)",
                        rep.completedSpp, settings.targetSpp, rep.activeBounce, rep.maxBounce,
                        rep.lastSliceMs, rep.estFullResMs);
        } else {
            ImGui::Text("SPP: %u (Bounce %d/%d) | Slice: %.2f ms (Est: %.1f ms)", rep.completedSpp,
                        rep.activeBounce, rep.maxBounce, rep.lastSliceMs, rep.estFullResMs);
        }
    } else {
        if (settings.targetSpp > 0u) {
            ImGui::Text("SPP: %u / %u | Sample: %.2f ms", rep.completedSpp, settings.targetSpp,
                        rep.lastSliceMs);
        } else {
            ImGui::Text("SPP: %u | Sample: %.2f ms", rep.completedSpp, rep.lastSliceMs);
        }
    }
    if (settings.maxRenderTimeSec > 0.0f) {
        ImGui::Text("Time: %.1f / %.1f s | Throughput: %.2f Mrays/s", rep.elapsedPassSec,
                    settings.maxRenderTimeSec, rep.mraysPerSec);
    } else {
        ImGui::Text("Time: %.1f s | Throughput: %.2f Mrays/s", rep.elapsedPassSec, rep.mraysPerSec);
    }
    if (adaptiveEnabled && rep.totalPixels > 0u) {
        const float pct =
            100.0f * static_cast<float>(rep.convergedPixels) / static_cast<float>(rep.totalPixels);
        ImGui::Text("Adaptive: %.1f%% converged (%u/%u)%s", pct, rep.convergedPixels,
                    rep.totalPixels, rep.allConverged ? " [Done]" : "");
    }

    if (scene.sceneRevision > 0u) {
        ImGui::Text("%s: %u nodes, %u tris (%.1f ms%s)", scene.backendName.c_str(),
                    scene.bvhStats.nodeCount, scene.bvhStats.triCount, scene.bvhStats.buildTimeMs,
                    scene.loadedFromCache ? ", cached" : "");
        if (scene.isTwoLevel) {
            ImGui::Text("TLAS: %u instances (%u unique -> %u eff)", scene.instanceCount,
                        scene.uniqueTriCount, scene.bvhStats.triCount);
        }
        const double texMb = static_cast<double>(scene.textureVramBytes) / (1024.0 * 1024.0);
        ImGui::Text("Lights: %u (+%u punctual) | Tex: %u (%.1f MB)", scene.lightCount,
                    scene.punctualLightCount, scene.textureCount, texMb);
        const char* envMode = scene.usePhysicalSky
                                  ? "Physical Sky"
                                  : (scene.hasEnvMap ? "HDR" : (scene.enableSky ? "Sky" : "None"));
        ImGui::Text("Env: %s | Denoiser: %s (%.1f ms)", envMode, rep.denoiseBackend.c_str(),
                    rep.denoiseMs);
    } else {
        ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.3f, 1.0f), "Building initial scene...");
    }
}

void DrawViewportAndFilmSection(uint32_t filmW, uint32_t filmH, PreviewUiState& ui,
                                UiFrameMutations& mut) {
    if (!ImGui::CollapsingHeader("Viewport & Film")) {
        return;
    }

    if (ComboEnum("Aspect Lock", kAspectLockModeDescriptors, &ui.aspectLockMode)) {
        if (ui.aspectLockMode != AspectLockMode::kFree) {
            const uint32_t clampedW =
                ProgressiveRenderSession::AlignEvenClamp(ui.filmWidth, 64u, 8192u);
            const uint32_t clampedH = ComputeLockedFilmHeight(clampedW, ui.aspectLockMode,
                                                              ui.nativeAspectRatio, ui.filmHeight);
            ui.filmWidth = clampedW;
            ui.filmHeight = clampedH;
            ui.filmWidthEdit = static_cast<int>(clampedW);
            ui.filmHeightEdit = static_cast<int>(clampedH);
        }
    }

    if (ui.aspectLockMode == AspectLockMode::kFree) {
        ImGui::Text("Film Resolution: %u x %u (Tracks Window)", filmW, filmH);
    } else {
        bool commitRes = false;
        ImGui::InputInt("Film Width", &ui.filmWidthEdit, 16, 128);
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            commitRes = true;
        }
        const uint32_t previewW = ProgressiveRenderSession::AlignEvenClamp(
            static_cast<uint32_t>(std::max(64, ui.filmWidthEdit)), 64u, 8192u);
        if (ui.aspectLockMode == AspectLockMode::kCustom) {
            ImGui::InputInt("Film Height", &ui.filmHeightEdit, 16, 128);
            if (ImGui::IsItemDeactivatedAfterEdit()) {
                commitRes = true;
            }
        } else {
            const uint32_t autoH =
                ComputeLockedFilmHeight(previewW, ui.aspectLockMode, ui.nativeAspectRatio,
                                        static_cast<uint32_t>(std::max(64, ui.filmHeightEdit)));
            ui.filmHeightEdit = static_cast<int>(autoH);
            ImGui::Text("Film Height: %u px (Auto-Locked)", autoH);
        }
        if (ImGui::Button("Apply Resolution")) {
            commitRes = true;
        }
        if (commitRes) {
            const uint32_t newW = previewW;
            const uint32_t newH =
                ComputeLockedFilmHeight(newW, ui.aspectLockMode, ui.nativeAspectRatio,
                                        static_cast<uint32_t>(std::max(64, ui.filmHeightEdit)));
            ui.filmWidth = newW;
            ui.filmHeight = newH;
            ui.filmWidthEdit = static_cast<int>(newW);
            ui.filmHeightEdit = static_cast<int>(newH);
        }
    }

    ImGui::Separator();
    const bool pushedFocusColor = ui.pickFocusMode;
    if (pushedFocusColor) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.55f, 0.85f, 1.0f));
    }
    if (ImGui::Button("Pick Focus (Alt+Click)")) {
        ui.pickFocusMode = !ui.pickFocusMode;
        if (ui.pickFocusMode) {
            ui.cropToolActive = false;
        }
    }
    if (pushedFocusColor) {
        ImGui::PopStyleColor();
    }
    ImGui::SameLine();
    ImGui::Checkbox("Pixel Inspector (I)", &ui.pixelInspectorOpen);
    if (!ui.autofocusStatusMsg.empty()) {
        ImGui::TextColored(ImVec4(0.6f, 0.9f, 1.0f, 1.0f), "%s", ui.autofocusStatusMsg.c_str());
    }

    const bool pushedCropColor = ui.cropToolActive;
    if (pushedCropColor) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.85f, 0.55f, 0.15f, 1.0f));
    }
    if (ImGui::Button("Crop Marquee (Ctrl+Drag)")) {
        ui.cropToolActive = !ui.cropToolActive;
        if (ui.cropToolActive) {
            ui.pickFocusMode = false;
        }
    }
    if (pushedCropColor) {
        ImGui::PopStyleColor();
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset Crop")) {
        ui.cropMarquee.Cancel();
        ui.cropToolActive = false;
        if (!ui.settings.cropWindow.IsFullFrame()) {
            ui.settings.cropWindow = RenderCropWindow{};
            mut.resetChanged = true;
        }
    }
    if (ui.settings.cropWindow.IsFullFrame()) {
        ImGui::Text("Crop Window: Full Frame");
    } else {
        const RenderTile ct = ui.settings.cropWindow.ToPixelTile(filmW, filmH);
        ImGui::Text("Crop Window: %u x %u px ([%.2f..%.2f], [%.2f..%.2f])", ct.w, ct.h,
                    ui.settings.cropWindow.xMin, ui.settings.cropWindow.xMax,
                    ui.settings.cropWindow.yMin, ui.settings.cropWindow.yMax);
    }
}

void DrawSceneControlsSection(const TelemetryData& rep, const SceneInfo& scene,
                              OrbitCameraController& camCtrl, PreviewUiState& ui,
                              UiFrameMutations& mut) {
    ImGui::BeginDisabled(rep.isBusyLoading);
#if defined(PBRT_HAS_OPTIX)
    const char* backendLabels[] = {"OptiX (RT Cores)", "CWBVH8 (CUDA)"};
    int backendIdx = scene.usingOptix ? 0 : 1;
    if (ImGui::Combo("Ray Backend", &backendIdx, backendLabels, 2)) {
        RenderCommand c;
        c.type = RenderCommandType::kSwitchBackend;
        c.backend = (backendIdx == 0) ? RayTraceBackend::kOptiX : RayTraceBackend::kCWBVH8;
        c.path = ui.scenePathBuf;
        c.useBvhCache = ui.useBvhCache;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }
#endif
    if (ComboEnum("Builtin Scene", kBuiltinSceneDescriptors, &ui.currentSceneId)) {
        RenderCommand c;
        c.type = RenderCommandType::kLoadBuiltin;
        c.builtinId = ui.currentSceneId;
        c.maxTexRes = ui.currentMaxTexRes;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }
    if (scene.hasAnimation) {
        if (ImGui::Button(ui.animPlayback.playing ? "Pause Anim" : "Play Anim")) {
            ui.animPlayback.TogglePlay(scene.animDuration);
            if (ui.animPlayback.playing) {
                ui.lastAnimStepTime = ProgressiveRenderSession::Clock::now();
            }
        }
        ImGui::SameLine();
        ImGui::Checkbox("Loop", &ui.animPlayback.loop);
        ImGui::SliderFloat("Anim Speed", &ui.animPlayback.speed, 0.1f, 4.0f, "%.2fx");
        if (scene.animClipNames.size() > 1u) {
            std::vector<const char*> clipCStrs;
            clipCStrs.reserve(scene.animClipNames.size());
            for (const std::string& nm : scene.animClipNames) {
                clipCStrs.push_back(nm.c_str());
            }
            if (ImGui::Combo("Anim Clip", &ui.animClipIdx, clipCStrs.data(),
                             static_cast<int>(clipCStrs.size()))) {
                PushAnimCommand(ui, mut);
            }
        }
        if (ComboEnum("Skinning", kSkinningModeDescriptors, &ui.skinningMode)) {
            PushAnimCommand(ui, mut);
        }
        const float maxT = std::max(0.1f, scene.animDuration);
        if (InteractiveSliderFloat("Anim Time", &ui.animPlayback.timeSec, 0.0f, maxT, "%.2f s",
                                   mut)) {
            PushAnimCommand(ui, mut);
        }
    }
    FileBrowseRow("Scene File", "Browse...##Scene", ui.scenePathBuf, FileDialogFilter::kScene);
    if (ImGui::Button("Load")) {
        RenderCommand c;
        c.type = RenderCommandType::kLoadFile;
        c.path = ui.scenePathBuf;
        c.envPath = ui.envPathBuf;
        c.maxTexRes = ui.currentMaxTexRes;
        c.useBvhCache = ui.useBvhCache;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }
    ImGui::SameLine();
    if (ImGui::Button("Append")) {
        RenderCommand c;
        c.type = RenderCommandType::kAppendFile;
        c.path = ui.scenePathBuf;
        c.maxTexRes = ui.currentMaxTexRes;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }
    const char* kMaxTexResLabels[] = {"Native", "4096", "2048", "1024", "512"};
    if (ImGui::Combo("Max Tex Res", &ui.maxTexResIdx, kMaxTexResLabels, 5)) {
        ui.currentMaxTexRes = PreviewUiState::kMaxTexResChoices[ui.maxTexResIdx];
    }
    ImGui::Checkbox("Auto BVH Cache", &ui.useBvhCache);
    if (!scene.cameras.empty()) {
        std::vector<const char*> camLabels;
        camLabels.reserve(scene.cameras.size());
        for (const auto& c : scene.cameras) {
            camLabels.push_back(c.name.c_str());
        }
        if (ImGui::Combo("Scene Camera", &ui.activeCamIdx, camLabels.data(),
                         static_cast<int>(camLabels.size()))) {
            camCtrl.Reset(scene.cameras[static_cast<size_t>(ui.activeCamIdx)].params);
            std::snprintf(ui.lensPathBuf, sizeof(ui.lensPathBuf), "%s",
                          camCtrl.Current().lensFile.c_str());
            mut.camChanged = true;
        }
    }
    if (const auto chosen =
            FileBrowseRow("Env Map", "Browse...##Env", ui.envPathBuf, FileDialogFilter::kEnvMap)) {
        RenderCommand c;
        c.type = RenderCommandType::kLoadEnv;
        c.path = *chosen;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }
    ImGui::SameLine();
    if (ImGui::Button("Set Env")) {
        RenderCommand c;
        c.type = RenderCommandType::kLoadEnv;
        c.path = ui.envPathBuf;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }
    ImGui::EndDisabled();

    if (scene.hasEnvMap || ui.usePhysicalSky) {
        if (InteractiveSliderFloat("Env Intensity", &ui.envIntensity, 0.0f, 5000.0f, "%.2f", mut,
                                   ImGuiSliderFlags_Logarithmic)) {
            mut.envChanged = true;
            mut.resetChanged = true;
        }
        if (InteractiveSliderFloat("Env Rotation", &ui.envRotDeg, -180.0f, 180.0f, "%.1f deg",
                                   mut)) {
            mut.envChanged = true;
            mut.resetChanged = true;
        }
    }
}

void DrawEnvironmentSkyAndFogSection(PreviewUiState& ui, UiFrameMutations& mut) {
    if (!ImGui::CollapsingHeader("Environment, Sky & Fog")) {
        return;
    }
    bool skyDirty = false;
    skyDirty |= ImGui::Checkbox("Physical Sky", &ui.usePhysicalSky);
    if (ui.usePhysicalSky) {
        skyDirty |= InteractiveSliderFloat("Sun Elevation", &ui.physicalSky.sunElevationDeg, -10.0f,
                                           90.0f, "%.1f deg", mut);
        skyDirty |= InteractiveSliderFloat("Sun Azimuth", &ui.physicalSky.sunAzimuthDeg, -180.0f,
                                           180.0f, "%.1f deg", mut);
        skyDirty |= InteractiveSliderFloat("Turbidity", &ui.physicalSky.turbidity, 1.0f, 10.0f,
                                           "%.2f", mut);
        skyDirty |= InteractiveSliderFloat("Sky Intensity", &ui.physicalSky.skyIntensity, 0.0f,
                                           10.0f, "%.2f", mut);
        skyDirty |= InteractiveSliderFloat("Sun Intensity", &ui.physicalSky.sunIntensity, 0.0f,
                                           10.0f, "%.2f", mut);
        skyDirty |= InteractiveSliderFloat("Sun Radius", &ui.physicalSky.sunAngularRadiusDeg, 0.1f,
                                           5.0f, "%.3f deg", mut);
        skyDirty |= ColorEditVec3("Ground Albedo", &ui.physicalSky.groundAlbedo);
        skyDirty |= InteractiveSliderFloat("Ozone Scale", &ui.physicalSky.ozoneScale, 0.0f, 3.0f,
                                           "%.2f", mut);
        skyDirty |= InteractiveSliderFloat("Aerosol Scale", &ui.physicalSky.aerosolScale, 0.0f,
                                           5.0f, "%.2f", mut);
        skyDirty |= ImGui::Checkbox("Aerial Perspective", &ui.physicalSky.enableAerialPerspective);
        if (ui.physicalSky.enableAerialPerspective) {
            skyDirty |= InteractiveSliderFloat(
                "Aerial Scale", &ui.physicalSky.aerialPerspectiveScale, 0.0f, 5.0f, "%.2f", mut);
        }
    }
    if (skyDirty) {
        ui.physicalSky.envIntensity = ui.envIntensity;
        ui.physicalSky.envRotDeg = ui.envRotDeg;
        RenderCommand c;
        c.type = RenderCommandType::kUpdatePhysicalSky;
        c.usePhysicalSky = ui.usePhysicalSky;
        c.physicalSky = ui.physicalSky;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }

    ImGui::Separator();
    bool fogDirty = false;
    fogDirty |=
        InteractiveSliderFloat("Fog Density", &ui.fogDensity, 0.0f, 2.0f, "%.3f (0=off)", mut);
    fogDirty |= InteractiveSliderFloat("Fog Anisotropy g", &ui.fogG, -0.95f, 0.95f, "%.2f", mut);
    fogDirty |= ComboEnum("Fog Phase", kPhaseFunctionTypeDescriptors, &ui.fogPhaseIdx);
    if (fogDirty) {
        RenderCommand c;
        c.type = RenderCommandType::kUpdateFog;
        c.fogDensity = std::max(0.0f, ui.fogDensity);
        c.fogG = Clamp(ui.fogG, -0.95f, 0.95f);
        c.fogPhase = kPhaseFunctionTypeDescriptors[static_cast<size_t>(ui.fogPhaseIdx)].value;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }
}

void DrawCameraAndOpticsSection(uint32_t filmW, uint32_t filmH, OrbitCameraController& camCtrl,
                                PreviewUiState& ui, UiFrameMutations& mut) {
    if (!ImGui::CollapsingHeader("Camera & Optics")) {
        return;
    }
    const float aspect =
        static_cast<float>(std::max(1u, filmW)) / static_cast<float>(std::max(1u, filmH));
    bool opticsChanged = false;

    opticsChanged |= ComboEnum("Camera Type", kCameraTypeDescriptors, &camCtrl.base.type);

    if (InteractiveSliderFloat("Camera FOV", &camCtrl.vfovDeg, 10.0f, 120.0f, "%.1f deg", mut)) {
        camCtrl.base.vfovDeg = camCtrl.vfovDeg;
        camCtrl.base.focalLengthMm =
            ComputeFocalLengthMmFromFov(camCtrl.vfovDeg, camCtrl.base.sensorWidthMm, aspect);
        opticsChanged = true;
    }
    if (InteractiveSliderFloat("Focal Length", &camCtrl.base.focalLengthMm, 10.0f, 300.0f,
                               "%.1f mm", mut)) {
        camCtrl.vfovDeg = ComputeFovDegFromFocalLengthMm(camCtrl.base.focalLengthMm,
                                                         camCtrl.base.sensorWidthMm, aspect);
        camCtrl.base.vfovDeg = camCtrl.vfovDeg;
        opticsChanged = true;
    }
    if (InteractiveSliderFloat("Lens Radius", &camCtrl.lensRadius, 0.0f, 0.3f, "%.3f", mut)) {
        camCtrl.base.lensRadius = camCtrl.lensRadius;
        opticsChanged = true;
    }
    if (InteractiveSliderFloat("Focal Distance", &camCtrl.focalDistance, 0.1f, 200.0f, "%.2f", mut,
                               ImGuiSliderFlags_Logarithmic)) {
        camCtrl.base.focalDistance = camCtrl.focalDistance;
        opticsChanged = true;
    }

    auto lensPreset = static_cast<LensPresetId>(camCtrl.base.lensPresetId);
    if (ComboEnum("Realistic Lens Preset", kLensPresetDescriptors, &lensPreset)) {
        camCtrl.base.lensPresetId = static_cast<uint32_t>(lensPreset);
        if (camCtrl.base.lensPresetId != 0u) {
            camCtrl.base.lensFile.clear();
            ui.lensPathBuf[0] = '\0';
            camCtrl.base.type = CameraType::kRealistic;
        }
        opticsChanged = true;
    }

    if (const auto chosen = FileBrowseRow("Lens File", "Browse...##Lens", ui.lensPathBuf,
                                          FileDialogFilter::kLensFile, false,
                                          ImGuiInputTextFlags_EnterReturnsTrue)) {
        ApplyLensFilePath(*chosen, camCtrl, ui, mut);
    }

    if (ImGui::SliderInt("Aperture Blades", &camCtrl.base.apertureBlades, 0, 16)) {
        opticsChanged = true;
    }
    float apRotDeg = camCtrl.base.apertureRotation * (180.0f / kPi);
    if (InteractiveSliderFloat("Aperture Rotation", &apRotDeg, -180.0f, 180.0f, "%.1f deg", mut)) {
        camCtrl.base.apertureRotation = Radians(apRotDeg);
        opticsChanged = true;
    }
    opticsChanged |=
        InteractiveSliderFloat("Vignette", &camCtrl.base.vignetteStrength, 0.0f, 2.0f, "%.2f", mut);
    opticsChanged |=
        InteractiveSliderFloat("Cat's-Eye", &camCtrl.base.catsEyeStrength, 0.0f, 2.0f, "%.2f", mut);
    if (InteractiveSliderFloat("Sensor Width", &camCtrl.base.sensorWidthMm, 10.0f, 70.0f, "%.1f mm",
                               mut)) {
        camCtrl.base.focalLengthMm =
            ComputeFocalLengthMmFromFov(camCtrl.vfovDeg, camCtrl.base.sensorWidthMm, aspect);
        opticsChanged = true;
    }
    if (InteractiveSliderFloat("Shutter Open", &camCtrl.base.shutterOpen, 0.0f, 1.0f, "%.2f",
                               mut)) {
        camCtrl.base.shutterClose = std::max(camCtrl.base.shutterClose, camCtrl.base.shutterOpen);
        opticsChanged = true;
    }
    if (InteractiveSliderFloat("Shutter Close", &camCtrl.base.shutterClose, 0.0f, 1.0f, "%.2f",
                               mut)) {
        camCtrl.base.shutterOpen = std::min(camCtrl.base.shutterOpen, camCtrl.base.shutterClose);
        opticsChanged = true;
    }
    opticsChanged |=
        InteractiveSliderFloat("Shift X", &camCtrl.base.shiftX, -1.0f, 1.0f, "%.3f", mut);
    opticsChanged |=
        InteractiveSliderFloat("Shift Y", &camCtrl.base.shiftY, -1.0f, 1.0f, "%.3f", mut);
    opticsChanged |=
        InteractiveSliderFloat("Tilt X", &camCtrl.base.tiltXDeg, -45.0f, 45.0f, "%.1f deg", mut);
    opticsChanged |=
        InteractiveSliderFloat("Tilt Y", &camCtrl.base.tiltYDeg, -45.0f, 45.0f, "%.1f deg", mut);
    opticsChanged |=
        InteractiveSliderFloat("Radial K1", &camCtrl.base.radialK1, -1.0f, 1.0f, "%.3f", mut);
    opticsChanged |=
        InteractiveSliderFloat("Radial K2", &camCtrl.base.radialK2, -1.0f, 1.0f, "%.3f", mut);

    if (camCtrl.base.type == CameraType::kFisheye) {
        opticsChanged |= InteractiveSliderFloat("Fisheye FOV", &camCtrl.base.fisheyeFovDeg, 30.0f,
                                                360.0f, "%.1f deg", mut);
    } else if (camCtrl.base.type == CameraType::kSphericalStereo) {
        opticsChanged |= InteractiveSliderFloat("Stereo IPD", &camCtrl.base.interocularDist, 0.01f,
                                                0.2f, "%.3f m", mut);
    }

    if (opticsChanged) {
        camCtrl.modified = true;
        mut.camChanged = true;
    }
}

void DrawSamplingAndFilterControls(PreviewUiState& ui, UiFrameMutations& mut) {
    int targetSppEdit = static_cast<int>(ui.settings.targetSpp);
    if (ImGui::InputInt("Target SPP (0=inf)", &targetSppEdit, 16, 64)) {
        ui.settings.targetSpp = static_cast<uint32_t>(std::max(0, targetSppEdit));
    }
    if (ImGui::InputFloat("Max Time s (0=inf)", &ui.settings.maxRenderTimeSec, 5.0f, 30.0f,
                          "%.1f")) {
        ui.settings.maxRenderTimeSec = std::max(0.0f, ui.settings.maxRenderTimeSec);
    }

    if (ImGui::Checkbox("AI Denoise", &ui.enableDenoise)) {
        mut.displayChanged = true;
        if (ui.enableDenoise && ui.settings.aovMode == AOVViewMode::kBeauty) {
            ui.settings.aovMode = AOVViewMode::kDenoised;
        } else if (!ui.enableDenoise && ui.settings.aovMode == AOVViewMode::kDenoised) {
            ui.settings.aovMode = AOVViewMode::kBeauty;
        }
    }
    ImGui::SameLine();
    ImGui::Checkbox("Pause", &ui.pauseRender);
    ImGui::SameLine();
    if (ImGui::Checkbox("VSync (UI)", &ui.vsyncEnabled)) {
        glfwSwapInterval(ui.vsyncEnabled ? 1 : 0);
    }
    if (ComboEnum("Denoiser", kDenoiserBackendPrefDescriptors, &ui.denoiserIdx)) {
        RenderCommand c;
        c.type = RenderCommandType::kSwitchDenoiser;
        c.denoiserPref = kDenoiserBackendPrefDescriptors[static_cast<size_t>(ui.denoiserIdx)].value;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }
    if (ComboEnum("Integrator", kIntegratorTypeDescriptors, &ui.settings.integrator)) {
        mut.resetChanged = true;
    }
    if (ui.settings.integrator == IntegratorType::kSppm) {
        int sppmPhotons = static_cast<int>(ui.settings.sppmPhotonsPerIter);
        if (ImGui::InputInt("SPPM Photons/Iter (0=auto)", &sppmPhotons, 10000, 100000)) {
            ui.settings.sppmPhotonsPerIter = static_cast<uint32_t>(std::max(0, sppmPhotons));
            mut.resetChanged = true;
        }
        if (ImGui::SliderFloat("SPPM Initial Radius", &ui.settings.sppmInitialRadius, 0.0f, 5.0f,
                               "%.3f (0=auto)")) {
            mut.resetChanged = true;
        }
        if (ImGui::SliderFloat("SPPM Alpha", &ui.settings.sppmAlpha, 0.1f, 1.0f, "%.3f")) {
            mut.resetChanged = true;
        }
    }

    if (ImGui::Checkbox("ReSTIR DI", &ui.settings.enableRestirDI)) {
        mut.resetChanged = true;
    }
    ImGui::SameLine();
    if (ImGui::Checkbox("ReSTIR GI", &ui.settings.enableRestirGI)) {
        mut.resetChanged = true;
    }
    if (ui.settings.enableRestirDI || ui.settings.enableRestirGI) {
        int candVal = static_cast<int>(ui.settings.restirCandidates);
        if (ImGui::SliderInt("ReSTIR Candidates", &candVal, 1, 64)) {
            ui.settings.restirCandidates = static_cast<uint32_t>(candVal);
            mut.resetChanged = true;
        }
        int spatSamp = static_cast<int>(ui.settings.restirSpatialSamples);
        if (ImGui::SliderInt("ReSTIR Spatial Samples", &spatSamp, 0, 8)) {
            ui.settings.restirSpatialSamples = static_cast<uint32_t>(spatSamp);
            mut.resetChanged = true;
        }
        int spatPass = static_cast<int>(ui.settings.restirSpatialPasses);
        if (ImGui::SliderInt("ReSTIR Spatial Passes", &spatPass, 1, 4)) {
            ui.settings.restirSpatialPasses = static_cast<uint32_t>(spatPass);
            mut.resetChanged = true;
        }
    }

    if (ImGui::Checkbox("Path Guiding", &ui.settings.enablePathGuiding)) {
        mut.resetChanged = true;
    }
    ImGui::SameLine();
    if (ImGui::Checkbox("SMS Caustics", &ui.settings.enableSmsCaustics)) {
        mut.resetChanged = true;
    }
    ImGui::SameLine();
    if (ImGui::Checkbox("Hero Spectral", &ui.settings.enableSpectral)) {
        mut.resetChanged = true;
    }
    if (ImGui::Checkbox("Adaptive Sampling", &ui.adaptiveEnabled)) {
        ui.settings.adaptiveThreshold = ui.adaptiveEnabled ? ui.adaptiveThresh : 0.0f;
        mut.resetChanged = true;
    }
    if (ui.adaptiveEnabled) {
        if (ImGui::SliderFloat("Adaptive Noise", &ui.adaptiveThresh, 0.005f, 0.05f, "%.3f")) {
            ui.settings.adaptiveThreshold = ui.adaptiveThresh;
            mut.resetChanged = true;
        }
        int minSppVal = static_cast<int>(ui.settings.adaptiveMinSpp);
        if (ImGui::SliderInt("Adaptive Min SPP", &minSppVal, 2, 64)) {
            ui.settings.adaptiveMinSpp = static_cast<uint32_t>(minSppVal);
            mut.resetChanged = true;
        }
    }
    if (ComboEnum("Sampler", kSamplerTypeDescriptors, &ui.settings.samplerType)) {
        mut.resetChanged = true;
    }
    if (ImGui::Checkbox("Sort Bounce Rays", &ui.settings.sortRays)) {
        mut.resetChanged = true;
    }
    if (ComboEnum("Pixel Filter", kPixelFilterTypeDescriptors, &ui.settings.pixelFilter)) {
        ui.settings.filterRadius = DefaultFilterRadius(ui.settings.pixelFilter);
        mut.resetChanged = true;
    }
    if (ImGui::SliderFloat("Filter Radius", &ui.settings.filterRadius, 0.25f, 3.0f, "%.2f px")) {
        mut.resetChanged = true;
    }
    if (ui.settings.pixelFilter == PixelFilterType::kGaussian) {
        if (ImGui::SliderFloat("Gaussian Sigma", &ui.settings.filterSigma, 0.15f, 1.5f, "%.2f")) {
            mut.resetChanged = true;
        }
    } else if (ui.settings.pixelFilter == PixelFilterType::kMitchell) {
        if (ImGui::SliderFloat("Mitchell B", &ui.settings.filterB, 0.0f, 1.0f, "%.2f")) {
            mut.resetChanged = true;
        }
        if (ImGui::SliderFloat("Mitchell C", &ui.settings.filterC, 0.0f, 1.0f, "%.2f")) {
            mut.resetChanged = true;
        }
    }
}

void DrawRayDepthControls(PreviewUiState& ui, UiFrameMutations& mut) {
    if (!ImGui::CollapsingHeader("Ray Depth & Integrator Tuning")) {
        return;
    }
    if (ImGui::SliderInt("Max Bounces", &ui.settings.maxDepth, 1, 64)) {
        mut.resetChanged = true;
    }
    if (ImGui::SliderInt("Volume Max Depth", &ui.settings.volumeMaxDepth, 0, 64)) {
        mut.resetChanged = true;
    }
    if (ImGui::SliderInt("RR Start Depth", &ui.settings.rrStartDepth, 1, 32)) {
        mut.resetChanged = true;
    }
    if (ImGui::Checkbox("Equiangular Sampling", &ui.settings.enableEquiangular)) {
        mut.resetChanged = true;
    }
    if (ImGui::Checkbox("Path Regularization", &ui.settings.enablePathRegularization)) {
        mut.resetChanged = true;
    }
    if (ImGui::SliderInt("SSS Max Steps", &ui.settings.sssMaxSteps, 0, 256)) {
        mut.resetChanged = true;
    }
    if (ImGui::SliderInt("Max Diffuse Depth (-1=global)", &ui.settings.maxDiffuseDepth, -1, 15)) {
        mut.resetChanged = true;
    }
    if (ImGui::SliderInt("Max Glossy Depth (-1=global)", &ui.settings.maxGlossyDepth, -1, 15)) {
        mut.resetChanged = true;
    }
    if (ImGui::SliderInt("Max Transmission Depth (-1=global)", &ui.settings.maxTransmissionDepth,
                         -1, 15)) {
        mut.resetChanged = true;
    }
    if (ImGui::SliderInt("Max SSS Depth (-1=global)", &ui.settings.maxSssDepth, -1, 7)) {
        mut.resetChanged = true;
    }
    if (ImGui::SliderFloat("Indirect Clamp", &ui.settings.indirectClamp, 0.0f, 50.0f,
                           "%.1f (0=off)")) {
        mut.resetChanged = true;
    }
}

void DrawSubdivAndDisplacementControls(PreviewUiState& ui, UiFrameMutations& mut) {
    if (!ImGui::CollapsingHeader("Subdivision & Displacement")) {
        return;
    }
    ComboEnum("Subdiv Scheme", kSubdivSchemeDescriptors, &ui.subdivSchemeIdx);
    ImGui::SliderInt("Subdiv Levels", &ui.subdivLevels, 0, 4);
    ImGui::Checkbox("Adaptive Screen-Space", &ui.adaptiveSubdiv);
    if (ui.adaptiveSubdiv) {
        ImGui::SliderFloat("Target Edge (px)", &ui.adaptiveTargetPx, 1.0f, 32.0f, "%.1f px");
    }
    FileBrowseRow("Disp Map", "Browse...##Disp", ui.dispMapBuf, FileDialogFilter::kDisplacementMap);
    ImGui::SliderFloat("Disp Scale", &ui.dispScale, -1.0f, 2.0f, "%.3f");
    ImGui::SliderFloat("Disp Midlevel", &ui.dispMidlevel, 0.0f, 1.0f, "%.3f");
    ImGui::Checkbox("Vector Displacement", &ui.dispVector);
    if (ImGui::Button("Apply Subdiv / Displace")) {
        RenderCommand c;
        c.type = RenderCommandType::kApplySubdivDisplace;
        c.maxTexRes = ui.currentMaxTexRes;
        c.geometryOverrides.subdivScheme =
            kSubdivSchemeDescriptors[static_cast<size_t>(ui.subdivSchemeIdx)].value;
        c.geometryOverrides.subdivLevels = static_cast<uint32_t>(std::max(0, ui.subdivLevels));
        c.geometryOverrides.adaptiveSubdiv = ui.adaptiveSubdiv;
        c.geometryOverrides.adaptiveTargetPx = ui.adaptiveTargetPx;
        c.geometryOverrides.displacementMap = ui.dispMapBuf;
        c.geometryOverrides.displacementScale = ui.dispScale;
        c.geometryOverrides.displacementMidlevel = ui.dispMidlevel;
        c.geometryOverrides.displacementVector = ui.dispVector;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }
}

void DrawPostProcessAndColorControls(PreviewUiState& ui, UiFrameMutations& mut) {
    if (!ImGui::CollapsingHeader("Post-Processing & Color")) {
        return;
    }
    if (ImGui::SliderFloat("Bloom Strength", &ui.settings.bloomStrength, 0.0f, 2.0f, "%.2f")) {
        mut.displayChanged = true;
    }
    if (ImGui::SliderFloat("Bloom Threshold", &ui.settings.bloomThreshold, 0.0f, 10.0f, "%.2f")) {
        mut.displayChanged = true;
    }
    if (ImGui::SliderFloat("Bloom Soft Knee", &ui.settings.bloomKnee, 0.0f, 1.0f, "%.2f")) {
        mut.displayChanged = true;
    }
    if (ImGui::SliderFloat("Bloom Radius", &ui.settings.bloomRadius, 0.25f, 3.0f, "%.2f")) {
        mut.displayChanged = true;
    }
    if (ImGui::SliderFloat("Bloom Scatter", &ui.settings.bloomScatter, 0.1f, 1.0f, "%.2f")) {
        mut.displayChanged = true;
    }
    ImGui::Checkbox("Bake Bloom to EXR", &ui.settings.bloomBakeExr);

    if (ComboEnum("Output Color Space", kColorSpaceDescriptors,
                  &ui.settings.colorMgmt.outputColorSpace)) {
        mut.displayChanged = true;
    }
    if (ui.settings.tonemap == TonemapMode::kAgX) {
        if (ComboEnum("AgX Look", kAgXLookDescriptors, &ui.settings.colorMgmt.agxLook)) {
            mut.displayChanged = true;
        }
    }
    if (ImGui::SliderFloat("WB Temp (K)", &ui.settings.colorMgmt.whiteBalanceTempK, 2000.0f,
                           15000.0f, "%.0f K")) {
        mut.displayChanged = true;
    }
    if (ImGui::SliderFloat("WB Tint", &ui.settings.colorMgmt.whiteBalanceTint, -1.0f, 1.0f,
                           "%.2f")) {
        mut.displayChanged = true;
    }
    if (ImGui::SliderFloat("Contrast", &ui.settings.colorMgmt.contrast, 0.25f, 3.0f, "%.2f")) {
        mut.displayChanged = true;
    }
    if (ImGui::SliderFloat("Saturation", &ui.settings.colorMgmt.saturation, 0.0f, 2.5f, "%.2f")) {
        mut.displayChanged = true;
    }
    if (ImGui::SliderFloat("Hue Shift", &ui.settings.colorMgmt.hueShiftDeg, -180.0f, 180.0f,
                           "%.1f deg")) {
        mut.displayChanged = true;
    }
    mut.displayChanged |= SliderVec3("Lift", &ui.settings.colorMgmt.lift, -0.5f, 0.5f, "%.2f");
    mut.displayChanged |= SliderVec3("Gamma", &ui.settings.colorMgmt.gamma, 0.2f, 3.0f, "%.2f");
    mut.displayChanged |= SliderVec3("Gain", &ui.settings.colorMgmt.gain, 0.0f, 3.0f, "%.2f");
    if (ImGui::Checkbox("Transparent Background", &ui.settings.transparentBackground)) {
        mut.resetChanged = true;
    }
    if (const auto chosen = FileBrowseRow("OCIO Config", "Browse...##Ocio", ui.ocioConfigBuf,
                                          FileDialogFilter::kColorLutOrOcio, false)) {
        ApplyColorLutOrOcioPath(*chosen, ui, mut);
    }
    if (const auto chosen = FileBrowseRow("3D LUT Path", "Browse...##Lut", ui.lutPathBuf,
                                          FileDialogFilter::kColorLutOrOcio, false)) {
        ApplyColorLutOrOcioPath(*chosen, ui, mut);
    }
    if (ImGui::Button("Apply OCIO / LUT")) {
        ui.settings.colorMgmt.ocioConfig = ui.ocioConfigBuf;
        ui.settings.colorMgmt.lutPath = ui.lutPathBuf;
        mut.displayChanged = true;
    }
    if (ImGui::SliderFloat("LUT Intensity", &ui.settings.colorMgmt.lutIntensity, 0.0f, 1.0f,
                           "%.2f")) {
        mut.displayChanged = true;
    }
}

void DrawDisplayAndExportControls(const TelemetryData& rep, const SceneInfo& scene,
                                  OrbitCameraController& camCtrl, PreviewUiState& ui,
                                  UiFrameMutations& mut) {
    if (ImGui::CollapsingHeader("Interactivity Tuning")) {
        ImGui::Checkbox("Dynamic Interactivity", &ui.dynamicInteractive);
        ImGui::SliderFloat("GPU Slice Budget", &ui.targetSliceMs, 4.0f, 60.0f, "%.1f ms");
        ImGui::SliderInt("Interactive Bounces", &ui.interactiveMaxDepth, 1, 8);
        ImGui::SliderFloat("Min Interactive Scale", &ui.minInteractiveScale, 0.125f, 1.0f, "%.3f");
    }

    if (ComboEnum("View AOV", kAovViewModeDescriptors, &ui.settings.aovMode)) {
        mut.displayChanged = true;
    }
    if (ComboEnum("Tonemap", kTonemapModeDescriptors, &ui.settings.tonemap)) {
        mut.displayChanged = true;
    }
    if (ImGui::SliderFloat("Exposure", &ui.settings.exposure, -14.0f, 8.0f, "%.2f EV")) {
        mut.displayChanged = true;
    }

    ComboEnum("EXR Compression", kExrCompressionDescriptors, &ui.exrOptions.compression);
    bool exrHalf = (ui.exrOptions.pixelType == ExrPixelType::kHalf);
    if (ImGui::Checkbox("EXR 16-bit Half", &exrHalf)) {
        ui.exrOptions.pixelType = exrHalf ? ExrPixelType::kHalf : ExrPixelType::kFloat;
    }
    ImGui::SameLine();
    ImGui::Checkbox("16-bit PNG", &ui.png16);

    if (ImGui::Button("Reset Camera")) {
        const CameraParams& resetCam =
            (ui.activeCamIdx >= 0 && static_cast<size_t>(ui.activeCamIdx) < scene.cameras.size())
                ? scene.cameras[static_cast<size_t>(ui.activeCamIdx)].params
                : scene.ActiveCamera();
        camCtrl.Reset(resetCam);
        std::snprintf(ui.lensPathBuf, sizeof(ui.lensPathBuf), "%s",
                      camCtrl.Current().lensFile.c_str());
        mut.camChanged = true;
    }
    ImGui::SameLine();
    SaveCommandButton("Save PNG", RenderCommandType::kSavePng, mut);
    ImGui::SameLine();
    SaveCommandButton("Save EXR", RenderCommandType::kSaveExr, mut);
    ImGui::SameLine();
    SaveCommandButton("Save Multi-EXR", RenderCommandType::kSaveMultiLayerExr, mut);

    const std::string stem = SanitizeOutputStem(scene.sceneName, ui.currentSceneId);
    SaveCommandButton("Save Image As...", RenderCommandType::kSavePng, mut,
                      FileDialogFilter::kImageSavePng, stem + "_preview.png");
    ImGui::SameLine();
    SaveCommandButton("Save EXR As...", RenderCommandType::kSaveExr, mut,
                      FileDialogFilter::kImageSaveExr, stem + "_preview.exr");
    ImGui::SameLine();
    SaveCommandButton("Save Multi-EXR As...", RenderCommandType::kSaveMultiLayerExr, mut,
                      FileDialogFilter::kImageSaveExr, stem + "_multilayer.exr");

    if (!rep.exportMsg.empty()) {
        ImGui::TextColored(ImVec4(0.4f, 1.0f, 0.5f, 1.0f), "%s", rep.exportMsg.c_str());
    }
    ImGui::Separator();
    ImGui::TextWrapped("Controls: Left-drag Orbit | Right-drag Pan | Scroll Zoom | WASD+QE Fly | "
                       "Alt+Click Focus | Ctrl+Drag Crop | I Inspector");
}

void DrawIntegratorAndDisplayControls(const TelemetryData& rep, const SceneInfo& scene,
                                      OrbitCameraController& camCtrl, PreviewUiState& ui,
                                      UiFrameMutations& mut) {
    DrawSamplingAndFilterControls(ui, mut);
    DrawRayDepthControls(ui, mut);
    DrawSubdivAndDisplacementControls(ui, mut);
    DrawPostProcessAndColorControls(ui, mut);
    DrawDisplayAndExportControls(rep, scene, camCtrl, ui, mut);
}

void DrawMaterialInspectorSection(const SceneInfo& scene, PreviewUiState& ui,
                                  UiFrameMutations& mut) {
    if (!ImGui::CollapsingHeader("Live Material Inspector")) {
        return;
    }
    if (scene.materialEntries.empty()) {
        ImGui::TextDisabled("No materials in scene");
        return;
    }
    if (ui.selectedMatIdx < 0 ||
        static_cast<size_t>(ui.selectedMatIdx) >= scene.materialEntries.size()) {
        ui.selectedMatIdx = 0;
        ui.editMat = scene.materialEntries[0];
    }

    std::vector<std::string> labels;
    std::vector<const char*> labelPtrs;
    labels.reserve(scene.materialEntries.size());
    labelPtrs.reserve(scene.materialEntries.size());
    for (const MaterialInspectorEntry& m : scene.materialEntries) {
        labels.push_back("[" + std::to_string(m.id) + "] " + m.name + " (" +
                         MaterialTypeLabel(m.type) + ")");
    }
    for (const std::string& lbl : labels) {
        labelPtrs.push_back(lbl.c_str());
    }
    if (ImGui::Combo("Material", &ui.selectedMatIdx, labelPtrs.data(),
                     static_cast<int>(labelPtrs.size()))) {
        ui.editMat = scene.materialEntries[static_cast<size_t>(ui.selectedMatIdx)];
    }

    ImGui::Text("Type: %s | ID: %u", MaterialTypeLabel(ui.editMat.type), ui.editMat.id);
    bool matChanged = false;
    bool emitChanged = false;

    matChanged |= ColorEditVec3("Albedo", &ui.editMat.albedo, &mut);
    matChanged |=
        InteractiveSliderFloat("Roughness", &ui.editMat.roughness, 0.0f, 1.0f, "%.3f", mut);
    matChanged |= InteractiveSliderFloat("Metallic", &ui.editMat.metallic, 0.0f, 1.0f, "%.3f", mut);
    matChanged |= InteractiveSliderFloat("IOR", &ui.editMat.ior, 1.0f, 3.0f, "%.3f", mut);
    matChanged |=
        InteractiveSliderFloat("Clearcoat", &ui.editMat.clearcoat, 0.0f, 1.0f, "%.3f", mut);

    if (ColorEditVec3("Emission Color", &ui.editMat.emissionColor, &mut)) {
        matChanged = true;
        emitChanged = true;
    }
    if (InteractiveSliderFloat("Emission Scale", &ui.editMat.emissionScale, 0.0f, 100.0f, "%.2f",
                               mut, ImGuiSliderFlags_Logarithmic)) {
        matChanged = true;
        emitChanged = true;
    }

    matChanged |= InteractiveSliderFloat("Transmission", &ui.editMat.transmissionWeight, 0.0f, 1.0f,
                                         "%.3f", mut);
    matChanged |=
        InteractiveSliderFloat("Subsurface", &ui.editMat.subsurfaceWeight, 0.0f, 1.0f, "%.3f", mut);

    if (matChanged) {
        RenderCommand c;
        c.type = RenderCommandType::kUpdateMaterial;
        c.materialId = ui.editMat.id;
        c.materialEdit = ui.editMat;
        c.materialEmissionChanged = emitChanged;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }
}

void DrawLightInspectorSection(const SceneInfo& scene, const OrbitCameraController& camCtrl,
                               PreviewUiState& ui, UiFrameMutations& mut) {
    if (!ImGui::CollapsingHeader("Live Light Inspector")) {
        return;
    }
    const char* envMode = scene.usePhysicalSky
                              ? "Physical Sky"
                              : (scene.hasEnvMap ? "HDR" : (scene.enableSky ? "Sky" : "None"));
    ImGui::Text("Area Lights: %u | Punctual: %zu | Env: %s", scene.areaLightCount,
                scene.punctualLights.size(), envMode);

    if (ImGui::Button("Add Point Light")) {
        PunctualLightInspectorEntry newL;
        newL.index = static_cast<uint32_t>(scene.punctualLights.size());
        newL.type = PunctualLightType::kPoint;
        newL.position = camCtrl.target + Vec3f(0.0f, 0.6f, 0.0f);
        newL.color = Vec3f(1.0f, 0.96f, 0.90f);
        newL.intensity = 5.0f;
        RenderCommand c;
        c.type = RenderCommandType::kUpdateLight;
        c.lightIndex = newL.index;
        c.lightEdit = newL;
        c.addNewLight = true;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }

    if (scene.punctualLights.empty()) {
        ImGui::TextDisabled("No punctual lights (click Add Point Light to insert one).");
        return;
    }
    if (ui.selectedLightIdx < 0 ||
        static_cast<size_t>(ui.selectedLightIdx) >= scene.punctualLights.size()) {
        ui.selectedLightIdx = 0;
        ui.editLight = scene.punctualLights[0];
    }

    std::vector<std::string> labels;
    std::vector<const char*> labelPtrs;
    labels.reserve(scene.punctualLights.size());
    labelPtrs.reserve(scene.punctualLights.size());
    for (const PunctualLightInspectorEntry& l : scene.punctualLights) {
        labels.push_back("[" + std::to_string(l.index) + "] " + PunctualLightTypeLabel(l.type));
    }
    for (const std::string& lbl : labels) {
        labelPtrs.push_back(lbl.c_str());
    }
    if (ImGui::Combo("Punctual Light", &ui.selectedLightIdx, labelPtrs.data(),
                     static_cast<int>(labelPtrs.size()))) {
        ui.editLight = scene.punctualLights[static_cast<size_t>(ui.selectedLightIdx)];
    }

    bool lightChanged = false;
    lightChanged |= ColorEditVec3("Light Color", &ui.editLight.color, &mut);
    lightChanged |= InteractiveSliderFloat("Light Intensity", &ui.editLight.intensity, 0.0f, 500.0f,
                                           "%.2f", mut, ImGuiSliderFlags_Logarithmic);

    if (ui.editLight.type != PunctualLightType::kDirectional) {
        lightChanged |= DragVec3("Light Position", &ui.editLight.position, 0.05f, &mut);
    }
    if (ui.editLight.type == PunctualLightType::kDirectional ||
        ui.editLight.type == PunctualLightType::kSpot ||
        ui.editLight.type == PunctualLightType::kDisk ||
        ui.editLight.type == PunctualLightType::kQuad) {
        lightChanged |= DragVec3("Light Direction", &ui.editLight.direction, 0.02f, &mut);
    }
    if (ui.editLight.type == PunctualLightType::kSphere ||
        ui.editLight.type == PunctualLightType::kDisk) {
        lightChanged |=
            InteractiveSliderFloat("Light Radius", &ui.editLight.radius, 0.0f, 5.0f, "%.3f", mut);
    }

    if (lightChanged) {
        RenderCommand c;
        c.type = RenderCommandType::kUpdateLight;
        c.lightIndex = ui.editLight.index;
        c.lightEdit = ui.editLight;
        c.addNewLight = false;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }
}

void DrawPixelInspectorWindow(const SceneInfo& scene, OrbitCameraController& camCtrl,
                              PreviewUiState& ui, UiFrameMutations& mut) {
    if (!ui.pixelInspectorOpen) {
        return;
    }
    ImGui::SetNextWindowPos(ImVec2(405.0f, 12.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(315.0f, 265.0f), ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Pixel Inspector", &ui.pixelInspectorOpen,
                     ImGuiWindowFlags_NoFocusOnAppearing)) {
        const PixelProbeResult& p = ui.inspectedProbe;
        if (!p.valid) {
            ImGui::TextDisabled(
                "Hover viewport to inspect pixel (Middle-Click / Shift+Click pins)");
        } else {
            if (ui.inspectorPinned) {
                ImGui::Text("Pixel (%u, %u)", p.x, p.y);
                ImGui::SameLine();
                ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.2f, 1.0f), "[Pinned]");
            } else {
                ImGui::Text("Pixel (%u, %u)", p.x, p.y);
            }

            const Vec3f dispLinear = p.hasDenoised ? p.denoisedRgb : p.linearRgb;
            const Vec3f swatchSrgb = PreviewProbeSwatchSRGB(dispLinear, ui.settings);
            ImGui::ColorButton("##ProbeSwatch",
                               ImVec4(swatchSrgb.x, swatchSrgb.y, swatchSrgb.z, 1.0f),
                               ImGuiColorEditFlags_NoTooltip, ImVec2(48.0f, 24.0f));
            ImGui::SameLine();
            ImGui::Text("Lum Y: %.4f", p.luminance);

            ImGui::Text("Linear RGB: (%.4f, %.4f, %.4f)", p.linearRgb.x, p.linearRgb.y,
                        p.linearRgb.z);
            if (p.hasDenoised) {
                ImGui::Text("Denoised RGB: (%.4f, %.4f, %.4f)", p.denoisedRgb.x, p.denoisedRgb.y,
                            p.denoisedRgb.z);
            }
            if (p.hasHit) {
                ImGui::Text("Depth Z: %.3f m", p.depth);
                if (p.objectId < scene.objectNames.size() &&
                    !scene.objectNames[p.objectId].empty()) {
                    ImGui::Text("Object: %u (%s)", p.objectId,
                                scene.objectNames[p.objectId].c_str());
                } else {
                    ImGui::Text("Object ID: %u", p.objectId);
                }
                ImGui::Text("Albedo: (%.3f, %.3f, %.3f)", p.albedo.x, p.albedo.y, p.albedo.z);
                ImGui::Text("Normal: (%.3f, %.3f, %.3f)", p.normal.x, p.normal.y, p.normal.z);
            } else {
                ImGui::Text("Depth: Miss (Background)");
            }
            ImGui::Text("Samples: %u | Hits: %u", p.sampleCount, p.hitCount);
            if (p.hasHit && ImGui::Button("Focus Here")) {
                ApplyAutofocusFromProbe(p, camCtrl, ui, mut);
            }
        }
    }
    ImGui::End();
}

} // namespace

uint32_t ComputeLockedFilmHeight(uint32_t filmWidth, AspectLockMode mode, float sceneNativeAspect,
                                 uint32_t customHeight) {
    const uint32_t w = ProgressiveRenderSession::AlignEvenClamp(filmWidth, 64u, 8192u);
    float aspect = 0.0f;
    switch (mode) {
    case AspectLockMode::kSceneNative:
        aspect = (sceneNativeAspect > 0.05f && std::isfinite(sceneNativeAspect)) ? sceneNativeAspect
                                                                                 : (16.0f / 9.0f);
        break;
    case AspectLockMode::k16x9:
        aspect = 16.0f / 9.0f;
        break;
    case AspectLockMode::k4x3:
        aspect = 4.0f / 3.0f;
        break;
    case AspectLockMode::k1x1:
        aspect = 1.0f;
        break;
    case AspectLockMode::kCustom:
    case AspectLockMode::kFree:
    default:
        return ProgressiveRenderSession::AlignEvenClamp(customHeight, 64u, 8192u);
    }
    const uint32_t rawH = static_cast<uint32_t>(std::lround(static_cast<float>(w) / aspect));
    return ProgressiveRenderSession::AlignEvenClamp(rawH, 64u, 8192u);
}

void PushAnimCommand(PreviewUiState& ui, UiFrameMutations& mut,
                     ProgressiveRenderSession::Clock::time_point sentTime) {
    RenderCommand c;
    c.type = RenderCommandType::kSetAnimTime;
    c.animTime = ui.animPlayback.timeSec;
    c.animFrameGen = ++ui.nextAnimFrameGen;
    c.animClipIdx = ui.animClipIdx;
    c.skinningMode = ui.skinningMode;
    ui.inflightAnimFrameGen = c.animFrameGen;
    ui.animCmdSentTime = sentTime;
    PushCoalescedCommand(&mut.pendingCmds, std::move(c));
}

void DrawViewportOverlays(uint32_t fbW, uint32_t fbH, const ViewportRect& glRect, uint32_t filmW,
                          uint32_t filmH, const ImGuiIO& io, const PreviewUiState& ui) {
    if (fbW == 0u || fbH == 0u || glRect.w <= 0 || glRect.h <= 0) return;
    const float invScaleX =
        (io.DisplaySize.x > 0.0f) ? (io.DisplaySize.x / static_cast<float>(fbW)) : 1.0f;
    const float invScaleY =
        (io.DisplaySize.y > 0.0f) ? (io.DisplaySize.y / static_cast<float>(fbH)) : 1.0f;

    ImDrawList* drawList = ImGui::GetForegroundDrawList();
    if (drawList == nullptr) return;

    auto drawNormRect = [&](float nx0, float nx1, float ny0, float ny1, ImU32 fillCol,
                            ImU32 borderCol) {
        const ViewportOverlayRect ov = FilmNormRectToWindowOverlay(nx0, nx1, ny0, ny1, fbH, glRect);
        const ImVec2 p0(ov.x0 * invScaleX, ov.y0 * invScaleY);
        const ImVec2 p1(ov.x1 * invScaleX, ov.y1 * invScaleY);
        if (fillCol != 0u) {
            drawList->AddRectFilled(p0, p1, fillCol);
        }
        drawList->AddRect(p0, p1, borderCol, 0.0f, 0, 2.0f);
        const uint32_t pxW = static_cast<uint32_t>(
            std::max<long>(1l, std::lround((nx1 - nx0) * static_cast<float>(filmW))));
        const uint32_t pxH = static_cast<uint32_t>(
            std::max<long>(1l, std::lround((ny1 - ny0) * static_cast<float>(filmH))));
        char lbl[48]{};
        std::snprintf(lbl, sizeof(lbl), "Crop: %ux%u", pxW, pxH);
        const float textY = std::max(4.0f, p0.y - 18.0f);
        drawList->AddText(ImVec2(p0.x + 2.0f, textY), borderCol, lbl);
    };

    if (!ui.settings.cropWindow.IsFullFrame()) {
        drawNormRect(ui.settings.cropWindow.xMin, ui.settings.cropWindow.xMax,
                     ui.settings.cropWindow.yMin, ui.settings.cropWindow.yMax, 0u,
                     IM_COL32(255, 200, 60, 230));
    }
    float mx0 = 0.0f;
    float mx1 = 0.0f;
    float my0 = 0.0f;
    float my1 = 0.0f;
    if (ui.cropMarquee.NormalizedBounds(&mx0, &mx1, &my0, &my1)) {
        drawNormRect(mx0, mx1, my0, my1, IM_COL32(80, 190, 255, 40), IM_COL32(80, 215, 255, 255));
    }
}

void DrawControlPanels(const cudaDeviceProp& devProp, const ImGuiIO& io, uint32_t fbW, uint32_t fbH,
                       uint32_t filmW, uint32_t filmH, const TelemetryData& rep,
                       const SceneInfo& scene, OrbitCameraController& camCtrl, PreviewUiState& ui,
                       UiFrameMutations& mut) {
    ImGui::SetNextWindowPos(ImVec2(12.0f, 12.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(385.0f, 680.0f), ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Momonga Telemetry & Controls")) {
        DrawTelemetryHudSection(devProp, io, fbW, fbH, filmW, filmH, rep, scene, ui.settings,
                                ui.adaptiveEnabled);
        ImGui::Separator();
        DrawViewportAndFilmSection(filmW, filmH, ui, mut);
        DrawSceneControlsSection(rep, scene, camCtrl, ui, mut);
        DrawEnvironmentSkyAndFogSection(ui, mut);
        DrawCameraAndOpticsSection(filmW, filmH, camCtrl, ui, mut);
        DrawIntegratorAndDisplayControls(rep, scene, camCtrl, ui, mut);
        DrawMaterialInspectorSection(scene, ui, mut);
        DrawLightInspectorSection(scene, camCtrl, ui, mut);
    }
    ImGui::End();
    DrawPixelInspectorWindow(scene, camCtrl, ui, mut);
}

} // namespace preview_detail
} // namespace pbrt
