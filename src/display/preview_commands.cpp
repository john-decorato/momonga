#include "display/preview_window_internal.hpp"

#include "core/path_config.hpp"

#include <thread>

namespace pbrt {
namespace preview_detail {

namespace {

struct RenderWorkerContext {
    SharedControlState& ctrl;
    SharedTelemetry& telem;
    SharedSceneInfo& sceneInfo;
    DisplayExchange& displayExchange;
    SharedPixelProbe& pixelProbe;
    cudaStream_t renderStream = nullptr;
    SceneData& sceneData;
    SceneResource& sceneRes;
    SubdivSourceGeometry& subdivSource;
    WavefrontIntegrator& integrator;
    Denoiser& denoiser;
    DeviceBuffer<uchar4>& resolvedRgba;
    ProgressiveRenderSession& session;
    BuiltinSceneId& currentBuiltinId;
    RayTraceBackend& activeBackend;
    bool useGpuLbvh = false;
    uint64_t& seenCamGen;
    uint64_t& seenResetGen;
    uint64_t& seenDisplayGen;
    uint64_t& seenEnvGen;
    uint64_t& seenResizeGen;
    bool& prevEnableDenoise;
    PathConfig pathCfg;
    uint64_t activeAnimFrameGen = 0u;

    void ResetAfterSceneChange(bool clearViewport, bool resetTimings) {
        session.ResetForSceneChange(resetTimings);
        denoiser.ResetTemporalHistory();
        integrator.SetActiveResolution(session.fullWidth, session.fullHeight);
        integrator.ClearRestirHistoryAsync();
        integrator.ResetFilmAsync();
        if (clearViewport) {
            resolvedRgba.ZeroAsync(renderStream);
            displayExchange.PublishFrame(resolvedRgba, session.fullWidth, session.fullHeight,
                                         renderStream);
        }
    }

    void ResetAfterSceneEdit(bool clearInteractiveTiles = true, bool publishInfo = true) {
        session.ResetProgress(true, clearInteractiveTiles);
        denoiser.ResetTemporalHistory();
        integrator.ClearRestirHistoryAsync();
        integrator.ResetFilmAsync();
        if (publishInfo) {
            PublishSceneInfo(sceneInfo, sceneData, sceneRes,
                             static_cast<int>(sceneData.ActiveCameraIndex()), false);
        }
    }

    void SyncLoadedSceneControl(bool syncCamera = true) {
        std::lock_guard<std::mutex> lock(ctrl.mtx);
        if (syncCamera) {
            ctrl.camera = sceneData.ActiveCamera();
            seenCamGen = ++ctrl.camGen;
        }
        ctrl.envIntensity = sceneData.PrimaryEnvIntensity();
        ctrl.envRotDeg = sceneData.PrimaryEnvRotationDeg();
        seenEnvGen = ++ctrl.envGen;
    }

    void PublishResolvedFrame(
        const RenderSettings& settings, bool resolveAovs, bool useDenoised,
        bool preserveEmpty = false,
        std::optional<ProgressiveRenderSession::Clock::time_point> markTime = std::nullopt) {
        if (resolveAovs) {
            integrator.ResolveAOVsAsync();
        }
        integrator.TonemapToRGBA8Async(resolvedRgba.Data(), session.fullWidth, session.fullHeight,
                                       settings, useDenoised, preserveEmpty);
        displayExchange.PublishFrame(resolvedRgba, session.fullWidth, session.fullHeight,
                                     renderStream);
        if (markTime.has_value()) {
            session.MarkPublished(*markTime);
        }
    }

    void RunFullResDenoiseAndPublish() {
        telem.SetModeLabel("Denoising");
        if (session.filmDirtyForResolve) {
            integrator.ResolveAOVsAsync();
            session.filmDirtyForResolve = false;
        }
        if (!denoiser.UsingOptiX()) {
            CUDA_CHECK(cudaStreamSynchronize(renderStream));
        }
        const bool ok = denoiser.Denoise(
            session.fullWidth, session.fullHeight, integrator.Film().linearColor.Data(),
            integrator.Film().linearAlbedo.Data(), integrator.Film().linearNormal.Data(),
            integrator.Film().denoisedColor.Data(), renderStream,
            integrator.Film().linearMotion.Data(), !session.hasTemporalDenoise);
        const ControlSnapshot postSnap = ReadControlSnapshot(ctrl);
        const bool stillValid = !postSnap.shutdown && postSnap.camGen == seenCamGen &&
                                postSnap.renderResetGen == seenResetGen &&
                                postSnap.resizeGen == seenResizeGen;
        if (stillValid && ok) {
            session.RecordDenoiseSuccess(ProgressiveRenderSession::Clock::now());
            integrator.SyncMotionCamera();
            PublishResolvedFrame(postSnap.settings, false, true);
            telem.Update([&](TelemetryData& d) {
                d.denoiseMs = denoiser.LastDenoiseMs();
                d.hasDenoised = true;
            });
        }
    }

    void PublishStepTelemetry(uint32_t tileIdx, uint32_t tileCount, int activeBounce, int maxBounce,
                              std::string modeLabel, float sliceMs, bool updateEstFull,
                              bool updateMrays, float mraysPerSec, bool denoised,
                              bool updateConvergence) {
        const float elapsedSec = session.ElapsedPassSec(ProgressiveRenderSession::Clock::now());
        telem.Update([&](TelemetryData& d) {
            d.completedSpp = session.completedSpp;
            d.activeWidth = session.activeWidth;
            d.activeHeight = session.activeHeight;
            d.activeTileIdx = tileIdx;
            d.activeTileCount = tileCount;
            d.activeBounce = activeBounce;
            d.maxBounce = maxBounce;
            d.modeLabel = std::move(modeLabel);
            d.lastSliceMs = sliceMs;
            d.elapsedPassSec = elapsedSec;
            if (updateEstFull) {
                d.estFullResMs = session.emaFullResMs;
            }
            if (updateMrays) {
                d.mraysPerSec = mraysPerSec;
            }
            d.hasDenoised = denoised;
            if (session.completedSpp >= 1u) {
                d.completedAnimFrameGen = activeAnimFrameGen;
            }
            if (updateConvergence) {
                d.convergedPixels = session.convergedPixels;
                d.totalPixels = session.totalPixels;
                d.allConverged = session.allConverged;
            }
        });
    }
};

void ServicePendingPixelProbe(RenderWorkerContext& ctx) {
    if (ctx.session.fullWidth == 0u || ctx.session.fullHeight == 0u ||
        ctx.session.activeWidth == 0u || ctx.session.activeHeight == 0u) {
        return;
    }
    auto serviceOne = [&](const PixelProbeRequest& req, bool isAutofocus) {
        if (ctx.session.filmDirtyForResolve && ctx.session.AtSampleBoundary()) {
            ctx.integrator.ResolveAOVsAsync();
            ctx.session.filmDirtyForResolve = false;
        }
        uint32_t probeX = req.px;
        uint32_t probeY = req.py;
        if (ctx.session.activeWidth != ctx.session.fullWidth ||
            ctx.session.activeHeight != ctx.session.fullHeight) {
            probeX = static_cast<uint32_t>(
                (static_cast<uint64_t>(req.px) * ctx.session.activeWidth) / ctx.session.fullWidth);
            probeY =
                static_cast<uint32_t>((static_cast<uint64_t>(req.py) * ctx.session.activeHeight) /
                                      ctx.session.fullHeight);
        }
        probeX = std::min(probeX, ctx.session.activeWidth - 1u);
        probeY = std::min(probeY, ctx.session.activeHeight - 1u);

        PixelProbeResult res{};
        const bool probeDenoised = !ctx.session.inInteractiveMode && ctx.session.hasDenoised;
        if (ctx.integrator.ProbeFilmPixel(probeX, probeY, probeDenoised, &res)) {
            res.x = std::min(req.px, ctx.session.fullWidth - 1u);
            res.y = std::min(req.py, ctx.session.fullHeight - 1u);
        }
        ctx.pixelProbe.PublishReply(req, isAutofocus, res);
    };

    for (const bool isAutofocus : {true, false}) {
        PixelProbeRequest req{};
        if (ctx.pixelProbe.TakePending(isAutofocus, &req)) {
            serviceOne(req, isAutofocus);
        }
    }
}

bool EnsureFullResForExport(RenderWorkerContext& ctx, const ControlSnapshot& snap) {
    if (ctx.session.fullWidth == 0u || ctx.session.fullHeight == 0u) return false;
    CUDA_CHECK(cudaStreamSynchronize(ctx.renderStream));
    if (ctx.session.NeedsFullResPromotionForExport()) {
        ctx.session.BeginFullResPass();
        ctx.integrator.SetActiveResolution(ctx.session.fullWidth, ctx.session.fullHeight);
        ctx.integrator.ResetFilmAsync();
        ctx.integrator.RenderSample(ctx.sceneRes, snap.camera, snap.settings);
        ctx.session.completedSpp = 1u;
        ctx.integrator.ResolveAOVsAsync();
        ctx.session.filmDirtyForResolve = false;
        if (snap.enableDenoise && ctx.denoiser.IsReady()) {
            const bool ok = ctx.denoiser.Denoise(
                ctx.session.fullWidth, ctx.session.fullHeight,
                ctx.integrator.Film().linearColor.Data(), ctx.integrator.Film().linearAlbedo.Data(),
                ctx.integrator.Film().linearNormal.Data(),
                ctx.integrator.Film().denoisedColor.Data(), ctx.renderStream);
            if (ok) {
                ctx.session.RecordDenoiseSuccess(ProgressiveRenderSession::Clock::now());
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(ctx.renderStream));
    } else if (ctx.session.filmDirtyForResolve && ctx.session.AtSampleBoundary()) {
        ctx.integrator.ResolveAOVsAsync();
        ctx.session.filmDirtyForResolve = false;
        CUDA_CHECK(cudaStreamSynchronize(ctx.renderStream));
    }
    return true;
}

bool HandleSceneLoadCommand(RenderWorkerContext& ctx, const RenderCommand& cmd,
                            const ControlSnapshot& snap) {
    if (cmd.type != RenderCommandType::kLoadBuiltin && cmd.type != RenderCommandType::kLoadFile &&
        cmd.type != RenderCommandType::kAppendFile && cmd.type != RenderCommandType::kLoadEnv &&
        cmd.type != RenderCommandType::kSwitchBackend &&
        cmd.type != RenderCommandType::kApplySubdivDisplace) {
        return false;
    }

    ctx.telem.SetLoading(true, "Loading...");
    CUDA_CHECK(cudaStreamSynchronize(ctx.renderStream));

    if (cmd.type == RenderCommandType::kLoadBuiltin) {
        ctx.currentBuiltinId = cmd.builtinId;
        ctx.sceneData = CreateBuiltinScene(ctx.currentBuiltinId);
        ctx.subdivSource = SubdivSourceGeometry{};
        ctx.sceneRes.Build(ctx.sceneData, cmd.maxTexRes, std::string(), ctx.activeBackend,
                           ctx.useGpuLbvh);
        ctx.SyncLoadedSceneControl(true);
        PublishSceneInfo(ctx.sceneInfo, ctx.sceneData, ctx.sceneRes,
                         static_cast<int>(ctx.sceneData.ActiveCameraIndex()), true);
        ctx.ResetAfterSceneChange(true, true);
    } else if (cmd.type == RenderCommandType::kLoadFile) {
        const std::string resolvedPath = ResolveScenePath(cmd.path, ctx.pathCfg.assetsDir);
        SceneData loaded;
        if (LoadSceneFromFile(resolvedPath, &loaded)) {
            ctx.sceneData = std::move(loaded);
            if (!ctx.sceneData.HasEnvMap() && !cmd.envPath.empty()) {
                HostEnvMap em;
                if (LoadEnvMapFromFile(cmd.envPath, &em)) {
                    ctx.sceneData.SetPrimaryEnvMap(std::move(em), cmd.envPath);
                }
            }
            ctx.subdivSource = SubdivSourceGeometry{};
            std::string cachePath =
                cmd.useBvhCache ? ResolveAutoBvhCachePath(resolvedPath, ctx.pathCfg.cacheDir)
                                : std::string();
            ctx.sceneRes.Build(ctx.sceneData, cmd.maxTexRes, cachePath, ctx.activeBackend,
                               ctx.useGpuLbvh);
            ctx.SyncLoadedSceneControl(true);
            PublishSceneInfo(ctx.sceneInfo, ctx.sceneData, ctx.sceneRes,
                             static_cast<int>(ctx.sceneData.ActiveCameraIndex()), true);
            ctx.ResetAfterSceneChange(true, true);
            ctx.telem.SetExportMessage("Loaded " + ctx.sceneData.name);
        } else {
            ctx.telem.SetExportMessage("Failed to load scene");
        }
    } else if (cmd.type == RenderCommandType::kAppendFile) {
        const std::string resolvedPath = ResolveScenePath(cmd.path, ctx.pathCfg.assetsDir);
        if (AppendSceneFromFile(resolvedPath, &ctx.sceneData)) {
            ctx.sceneData.SetPrimaryEnvIntensity(snap.envIntensity);
            ctx.sceneData.SetPrimaryEnvRotationDeg(snap.envRotDeg);
            ctx.subdivSource = SubdivSourceGeometry{};
            ctx.sceneRes.Build(ctx.sceneData, cmd.maxTexRes, std::string(), ctx.activeBackend,
                               ctx.useGpuLbvh);
            PublishSceneInfo(ctx.sceneInfo, ctx.sceneData, ctx.sceneRes,
                             static_cast<int>(ctx.sceneData.ActiveCameraIndex()), false);
            ctx.ResetAfterSceneChange(false, true);
            ctx.telem.SetExportMessage("Appended " + cmd.path);
        } else {
            ctx.telem.SetExportMessage("Failed to append scene");
        }
    } else if (cmd.type == RenderCommandType::kLoadEnv) {
        HostEnvMap em;
        if (LoadEnvMapFromFile(cmd.path, &em)) {
            HostInfiniteLight& primary = ctx.sceneData.SetPrimaryEnvMap(
                std::move(em), cmd.path, snap.envIntensity, snap.envRotDeg);
            ctx.sceneRes.SetEnvMap(primary.envMap, snap.envIntensity, snap.envRotDeg);
            PublishSceneInfo(ctx.sceneInfo, ctx.sceneData, ctx.sceneRes,
                             static_cast<int>(ctx.sceneData.ActiveCameraIndex()), false);
            ctx.ResetAfterSceneChange(false, false);
            ctx.telem.SetExportMessage("Loaded HDR env");
        } else {
            ctx.telem.SetExportMessage("Failed to load env map");
        }
    } else if (cmd.type == RenderCommandType::kSwitchBackend) {
        ctx.activeBackend = cmd.backend;
        const std::string resolvedPath = ResolveScenePath(cmd.path, ctx.pathCfg.assetsDir);
        std::string cachePath = (cmd.useBvhCache && !resolvedPath.empty())
                                    ? ResolveAutoBvhCachePath(resolvedPath, ctx.pathCfg.cacheDir)
                                    : "";
        ctx.sceneRes.RebuildAccel(ctx.sceneData, cachePath, ctx.activeBackend, ctx.useGpuLbvh);
        PublishSceneInfo(ctx.sceneInfo, ctx.sceneData, ctx.sceneRes,
                         static_cast<int>(ctx.sceneData.ActiveCameraIndex()), false);
        ctx.ResetAfterSceneChange(false, true);
        ctx.telem.SetExportMessage(std::string("Backend: ") + ctx.sceneRes.BackendName());
    } else if (cmd.type == RenderCommandType::kApplySubdivDisplace) {
        if (!ctx.subdivSource.valid) {
            ctx.subdivSource.Capture(ctx.sceneData);
        }
        SubdivSourceGeometry prevActive;
        prevActive.Capture(ctx.sceneData);
        ctx.subdivSource.RestoreInto(&ctx.sceneData);
        ctx.sceneData.ActiveCamera() = snap.camera;
        ctx.sceneData.SetPrimaryEnvIntensity(snap.envIntensity);
        ctx.sceneData.SetPrimaryEnvRotationDeg(snap.envRotDeg);
        if (ApplySceneGeometryOverrides(&ctx.sceneData, cmd.geometryOverrides,
                                        ctx.session.fullHeight)) {
            ctx.sceneRes.Build(ctx.sceneData, cmd.maxTexRes, std::string(), ctx.activeBackend,
                               ctx.useGpuLbvh);
            PublishSceneInfo(ctx.sceneInfo, ctx.sceneData, ctx.sceneRes,
                             static_cast<int>(ctx.sceneData.ActiveCameraIndex()), false);
            ctx.ResetAfterSceneChange(false, true);
            ctx.telem.SetExportMessage("Applied subdiv/displace (" +
                                       std::to_string(ctx.sceneData.mesh.geom.size()) + " tris)");
        } else {
            prevActive.RestoreInto(&ctx.sceneData);
            ctx.telem.SetExportMessage("Subdiv/displace failed");
        }
    }

    ctx.telem.SetLoading(false);
    return true;
}

bool HandleSceneEditCommand(RenderWorkerContext& ctx, const RenderCommand& cmd,
                            const ControlSnapshot& snap) {
    if (cmd.type == RenderCommandType::kSwitchDenoiser) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.renderStream));
        ctx.denoiser.SetPreference(cmd.denoiserPref);
        ctx.session.ResetDenoiserState();
        ctx.denoiser.ResetTemporalHistory();
        ctx.telem.Update([&](TelemetryData& d) {
            d.denoiseBackend = ctx.denoiser.BackendName();
            d.hasDenoised = false;
        });
        ctx.telem.SetExportMessage("Denoiser: " + ctx.denoiser.BackendName());
        return true;
    }
    if (cmd.type == RenderCommandType::kSetAnimTime) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.renderStream));
        if (cmd.animClipIdx >= 0 &&
            static_cast<size_t>(cmd.animClipIdx) < ctx.sceneData.animation.clips.size()) {
            ctx.sceneData.animation.activeClipIdx = static_cast<uint32_t>(cmd.animClipIdx);
        }
        if (cmd.skinningMode >= 0 &&
            static_cast<size_t>(cmd.skinningMode) < kSkinningModeDescriptors.size()) {
            ctx.sceneData.animation.skinningMode =
                kSkinningModeDescriptors[static_cast<size_t>(cmd.skinningMode)].value;
        }
        AnimEvalDirtyFlags dirty =
            ctx.sceneRes.SkinAndRefitMeshGPU(ctx.sceneData, cmd.animTime, ctx.renderStream);
        if (dirty.cameraDirty) {
            {
                std::lock_guard<std::mutex> lock(ctx.ctrl.mtx);
                ctx.ctrl.camera = ctx.sceneData.ActiveCamera();
                ++ctx.ctrl.camGen;
            }
            PublishSceneInfo(ctx.sceneInfo, ctx.sceneData, ctx.sceneRes,
                             static_cast<int>(ctx.sceneData.ActiveCameraIndex()), true);
        } else if (cmd.animClipIdx >= 0 || cmd.skinningMode >= 0) {
            PublishSceneInfo(ctx.sceneInfo, ctx.sceneData, ctx.sceneRes,
                             static_cast<int>(ctx.sceneData.ActiveCameraIndex()), false);
        }
        ctx.activeAnimFrameGen = cmd.animFrameGen;
        const bool keepInteractive = (snap.dynamicInteractive && snap.interacting);
        ctx.ResetAfterSceneEdit(!keepInteractive, false);
        return true;
    }
    if (cmd.type == RenderCommandType::kUpdatePhysicalSky) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.renderStream));
        ctx.sceneData.usePhysicalSky = cmd.usePhysicalSky;
        ctx.sceneData.physicalSky = cmd.physicalSky;
        ctx.sceneRes.UpdateEnvironmentAndSky(ctx.sceneData);
        ctx.SyncLoadedSceneControl(false);
        ctx.ResetAfterSceneEdit();
        return true;
    }
    if (cmd.type == RenderCommandType::kUpdateFog) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.renderStream));
        ApplyGlobalFogEdit(&ctx.sceneData, cmd.fogDensity, cmd.fogG, cmd.fogPhase);
        ctx.sceneRes.UpdateMedia(ctx.sceneData);
        ctx.ResetAfterSceneEdit();
        return true;
    }
    if (cmd.type == RenderCommandType::kUpdateMaterial) {
        if (cmd.materialId < ctx.sceneData.materials.size()) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.renderStream));
            GpuMaterial& m = ctx.sceneData.materials[cmd.materialId];
            m.albedo = Max(cmd.materialEdit.albedo, Vec3f(0.0f));
            m.roughness = Clamp(cmd.materialEdit.roughness, 0.0f, 1.0f);
            m.roughnessV = m.roughness;
            m.metallic = Clamp(cmd.materialEdit.metallic, 0.0f, 1.0f);
            m.eta = std::max(1.0f, cmd.materialEdit.ior);
            m.clearcoat = Clamp(cmd.materialEdit.clearcoat, 0.0f, 1.0f);

            GpuMaterialExt& ext = ctx.sceneData.EnsureMaterialExt(cmd.materialId);
            Vec3f prevEmit = ext.emissionColor * ext.emissionScale;
            if (Luminance(prevEmit) <= 0.0f) {
                for (const TriShading& ts : ctx.sceneData.mesh.shading) {
                    if (ts.matId == cmd.materialId && ts.lightId >= 0 &&
                        static_cast<size_t>(ts.lightId) < ctx.sceneData.areaLights.size()) {
                        prevEmit =
                            ctx.sceneData.areaLights[static_cast<size_t>(ts.lightId)].radiance;
                        break;
                    }
                }
            }
            ext.emissionColor = Max(cmd.materialEdit.emissionColor, Vec3f(0.0f));
            ext.emissionScale = std::max(0.0f, cmd.materialEdit.emissionScale);
            ext.transmissionWeight = Clamp(cmd.materialEdit.transmissionWeight, 0.0f, 1.0f);
            ext.subsurfaceWeight = Clamp(cmd.materialEdit.subsurfaceWeight, 0.0f, 1.0f);
            const Vec3f newEmit = ext.emissionColor * ext.emissionScale;
            const bool emitChanged =
                cmd.materialEmissionChanged || (LengthSquared(newEmit - prevEmit) > 1e-10f);

            ctx.sceneRes.UpdateMaterials(ctx.sceneData);
            if (emitChanged) {
                if (Luminance(newEmit) <= 0.0f) {
                    ClearMaterialAreaLights(&ctx.sceneData, cmd.materialId);
                }
                RefreshSceneAreaLights(&ctx.sceneData);
                ctx.sceneRes.UpdateLights(ctx.sceneData);
            }
            ctx.ResetAfterSceneEdit();
        }
        return true;
    }
    if (cmd.type == RenderCommandType::kUpdateLight) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.renderStream));
        auto sanitizeDir = [](const Vec3f& d) -> Vec3f {
            return (LengthSquared(d) > 1e-12f) ? Normalize(d) : Vec3f(0.0f, -1.0f, 0.0f);
        };
        if (cmd.addNewLight || cmd.lightIndex >= ctx.sceneData.punctualLights.size()) {
            GpuPunctualLight pl{};
            pl.type = static_cast<uint32_t>(cmd.lightEdit.type);
            pl.position = cmd.lightEdit.position;
            pl.direction = sanitizeDir(cmd.lightEdit.direction);
            pl.colorIntensity =
                Max(cmd.lightEdit.color, Vec3f(0.0f)) * std::max(0.0f, cmd.lightEdit.intensity);
            pl.radius = std::max(0.0f, cmd.lightEdit.radius);
            pl.cosOuter = cmd.lightEdit.spotCosOuter;
            pl.cosInner = cmd.lightEdit.spotCosInner;
            ctx.sceneData.punctualLights.push_back(pl);
        } else {
            GpuPunctualLight& pl = ctx.sceneData.punctualLights[cmd.lightIndex];
            pl.position = cmd.lightEdit.position;
            pl.direction = sanitizeDir(cmd.lightEdit.direction);
            pl.colorIntensity =
                Max(cmd.lightEdit.color, Vec3f(0.0f)) * std::max(0.0f, cmd.lightEdit.intensity);
            pl.radius = std::max(0.0f, cmd.lightEdit.radius);
            pl.cosOuter = cmd.lightEdit.spotCosOuter;
            pl.cosInner = cmd.lightEdit.spotCosInner;
        }
        ctx.sceneRes.UpdateLights(ctx.sceneData);
        ctx.ResetAfterSceneEdit();
        return true;
    }
    return false;
}

void HandleExportCommand(RenderWorkerContext& ctx, const RenderCommand& cmd,
                         const ControlSnapshot& snap) {
    if (cmd.type == RenderCommandType::kSavePng) {
        if (!EnsureFullResForExport(ctx, snap)) return;
        const std::string fname =
            cmd.path.empty()
                ? (SanitizeOutputStem(ctx.sceneData.name, ctx.currentBuiltinId) + "_preview.png")
                : cmd.path;
        bool saved = false;
        if (!cmd.path.empty()) {
            const ExrMetadata meta = BuildFilmExrMetadata(
                snap.camera, ctx.session.fullWidth, ctx.session.fullHeight, ctx.sceneData.name,
                ctx.sceneRes.BackendName(), ctx.denoiser.BackendName(), snap.settings,
                ctx.session.completedSpp, ctx.session.emaFullResMs, false);
            saved = ExportFilmImage(fname, ctx.integrator, ctx.session.fullWidth,
                                    ctx.session.fullHeight, snap.settings, ctx.session.hasDenoised,
                                    snap.exrOptions, &meta, snap.png16, snap.jpegQuality);
        } else {
            saved = snap.png16 ? ExportFilmPng16(fname, ctx.integrator, ctx.session.fullWidth,
                                                 ctx.session.fullHeight, snap.settings,
                                                 ctx.session.hasDenoised)
                               : ExportFilmPng(fname, ctx.integrator, ctx.session.fullWidth,
                                               ctx.session.fullHeight, snap.settings,
                                               ctx.session.hasDenoised);
        }
        if (saved) {
            ctx.telem.SetExportMessage("Saved " + fname + (snap.png16 ? " (16-bit)" : ""));
        } else {
            ctx.telem.SetExportMessage("Failed to save " + fname);
        }
    } else if (cmd.type == RenderCommandType::kSaveExr ||
               cmd.type == RenderCommandType::kSaveMultiLayerExr) {
        if (!EnsureFullResForExport(ctx, snap)) return;
        const bool multi = (cmd.type == RenderCommandType::kSaveMultiLayerExr);
        const ExrWriteOptions exrOpts = ResolveFilmExrOptions(
            snap.exrOptions, snap.settings, multi, ctx.integrator.Film().passBuffers.HasAlpha());
        const ExrMetadata meta = BuildFilmExrMetadata(
            snap.camera, ctx.session.fullWidth, ctx.session.fullHeight, ctx.sceneData.name,
            ctx.sceneRes.BackendName(), ctx.denoiser.BackendName(), snap.settings,
            ctx.session.completedSpp, ctx.session.emaFullResMs, exrOpts.bakeBloom);

        const std::string fname =
            cmd.path.empty() ? (SanitizeOutputStem(ctx.sceneData.name, ctx.currentBuiltinId) +
                                (multi ? "_multilayer.exr" : "_preview.exr"))
                             : cmd.path;
        if (ExportFilmExr(fname, ctx.integrator, ctx.session.fullWidth, ctx.session.fullHeight,
                          snap.settings, ctx.session.hasDenoised, exrOpts, &meta)) {
            ctx.telem.SetExportMessage("Saved " + fname);
        } else {
            ctx.telem.SetExportMessage("Failed to save " + fname);
        }
    }
}

void HandleRenderCommand(RenderWorkerContext& ctx, const RenderCommand& cmd,
                         const ControlSnapshot& snap) {
    if (HandleSceneLoadCommand(ctx, cmd, snap)) return;
    if (HandleSceneEditCommand(ctx, cmd, snap)) return;
    HandleExportCommand(ctx, cmd, snap);
}

void StepInteractivePass(RenderWorkerContext& ctx, const ControlSnapshot& snap,
                         bool displayChanged) {
    ProgressiveRenderSession& sess = ctx.session;
    uint32_t iw = 0u;
    uint32_t ih = 0u;
    sess.ComputeInteractiveResolution(snap.minInteractiveScale, &iw, &ih);

    RenderSettings interSettings = snap.settings;
    interSettings.maxDepth = std::min(snap.settings.maxDepth, snap.interactiveMaxDepth);
    interSettings.volumeMaxDepth = std::min(snap.settings.volumeMaxDepth, snap.interactiveMaxDepth);
    if (interSettings.aovMode == AOVViewMode::kDenoised) {
        interSettings.aovMode = AOVViewMode::kBeauty;
    }

    const bool needNewInteractive = !sess.inInteractiveMode || (snap.camGen != ctx.seenCamGen) ||
                                    (snap.renderResetGen != ctx.seenResetGen) ||
                                    (sess.activeWidth != iw) || (sess.activeHeight != ih);
    if (needNewInteractive) {
        if (snap.renderResetGen != ctx.seenResetGen) {
            sess.ResetTimings(false);
            sess.hasTemporalDenoise = false;
            ctx.denoiser.ResetTemporalHistory();
            ctx.integrator.ClearRestirHistoryAsync();
        }
        ctx.seenCamGen = snap.camGen;
        ctx.seenResetGen = snap.renderResetGen;
        sess.BeginInteractivePass(iw, ih, snap.targetSliceMs);
        ctx.integrator.SetActiveResolution(sess.activeWidth, sess.activeHeight);
        ctx.integrator.ResetFilmAsync();
    } else if (displayChanged) {
        ctx.PublishResolvedFrame(interSettings, false, false);
    }

    if (sess.interactiveTileIdx < sess.interactiveTiles.size()) {
        RenderTile tile = sess.interactiveTiles[sess.interactiveTileIdx];
        SampleStats st = ctx.integrator.RenderTileSamples(ctx.sceneRes, snap.camera, interSettings,
                                                          tile, sess.completedSpp, 1u);
        const bool finishedPass = sess.RecordInteractiveTileSample(
            tile, st.gpuTimeMs, snap.targetSliceMs, snap.minInteractiveScale);
        if (finishedPass) {
            ctx.integrator.SetCompletedSampleCount(sess.completedSpp);
        }

        ctx.integrator.ResolveAOVsAsync();
        bool interDenoised = false;
        if (snap.enableDenoise && ctx.denoiser.UsingOptiX() && sess.interactiveTiles.size() == 1u) {
            if (ctx.denoiser.Denoise(sess.activeWidth, sess.activeHeight,
                                     ctx.integrator.Film().linearColor.Data(),
                                     ctx.integrator.Film().linearAlbedo.Data(),
                                     ctx.integrator.Film().linearNormal.Data(),
                                     ctx.integrator.Film().denoisedColor.Data(), ctx.renderStream,
                                     ctx.integrator.Film().linearMotion.Data(),
                                     !sess.hasTemporalDenoise, 0.0f, true)) {
                interDenoised = true;
                sess.hasTemporalDenoise = true;
                ctx.integrator.SyncMotionCamera();
            }
        }
        RenderSettings dispInterSettings = interSettings;
        if (interDenoised && snap.settings.aovMode == AOVViewMode::kDenoised) {
            dispInterSettings.aovMode = AOVViewMode::kDenoised;
        }
        ctx.PublishResolvedFrame(dispInterSettings, false, interDenoised);

        ctx.telem.Update([&](TelemetryData& d) {
            d.completedSpp = sess.completedSpp;
            d.activeWidth = sess.activeWidth;
            d.activeHeight = sess.activeHeight;
            d.activeTileIdx = sess.interactiveTileIdx;
            d.activeTileCount = static_cast<uint32_t>(sess.interactiveTiles.size());
            d.activeBounce = 0;
            d.maxBounce = 0;
            d.modeLabel = "Interactive";
            d.lastSliceMs = st.gpuTimeMs;
            d.elapsedPassSec = sess.ElapsedPassSec(ProgressiveRenderSession::Clock::now());
            d.mraysPerSec = st.mraysPerSec;
            d.hasDenoised = interDenoised;
            if (sess.completedSpp >= 1u) {
                d.completedAnimFrameGen = ctx.activeAnimFrameGen;
            }
            if (interDenoised) {
                d.denoiseMs = ctx.denoiser.LastDenoiseMs();
            }
        });
    } else if (!sess.TryStartInteractiveRefinement()) {
        ServicePendingPixelProbe(ctx);
        std::unique_lock<std::mutex> lock(ctx.ctrl.mtx);
        ctx.ctrl.cv.wait_for(lock, std::chrono::milliseconds(5), [&]() {
            return ctx.ctrl.shutdown || ctx.ctrl.camGen != ctx.seenCamGen ||
                   ctx.ctrl.renderResetGen != ctx.seenResetGen || !ctx.ctrl.commands.empty() ||
                   ctx.pixelProbe.HasPending();
        });
    }
}

void FinalizeAndIdlePass(RenderWorkerContext& ctx, const ControlSnapshot& snap,
                         ProgressiveRenderSession::Clock::time_point now, const char* stopLabel) {
    ProgressiveRenderSession& sess = ctx.session;
    if (sess.filmDirtyForResolve) {
        ctx.PublishResolvedFrame(snap.settings, true, sess.hasDenoised, false,
                                 ProgressiveRenderSession::Clock::now());
    }
    if (snap.enableDenoise && ctx.denoiser.IsReady() && sess.completedSpp >= 1u &&
        (!sess.hasDenoised || sess.lastDenoisedSpp < sess.completedSpp)) {
        ctx.RunFullResDenoiseAndPublish();
    }
    ctx.prevEnableDenoise = snap.enableDenoise;
    ctx.telem.Update([&](TelemetryData& d) {
        d.completedSpp = sess.completedSpp;
        d.modeLabel = stopLabel;
        d.elapsedPassSec = sess.ElapsedPassSec(now);
        d.hasDenoised = sess.hasDenoised;
    });
    ServicePendingPixelProbe(ctx);
    std::unique_lock<std::mutex> lock(ctx.ctrl.mtx);
    ctx.ctrl.cv.wait_for(lock, std::chrono::milliseconds(50), [&]() {
        return ctx.ctrl.shutdown || ctx.ctrl.camGen != ctx.seenCamGen ||
               ctx.ctrl.renderResetGen != ctx.seenResetGen ||
               ctx.ctrl.displayGen != ctx.seenDisplayGen ||
               ctx.ctrl.resizeGen != ctx.seenResizeGen || !ctx.ctrl.commands.empty() ||
               ctx.ctrl.pauseRender || ctx.pixelProbe.HasPending() ||
               ctx.ctrl.enableDenoise != snap.enableDenoise ||
               ctx.ctrl.settings.targetSpp != snap.settings.targetSpp ||
               ctx.ctrl.settings.maxRenderTimeSec != snap.settings.maxRenderTimeSec ||
               ctx.ctrl.settings.adaptiveThreshold != snap.settings.adaptiveThreshold;
    });
}

void StepFullResProgressive(RenderWorkerContext& ctx, const ControlSnapshot& snap,
                            ProgressiveRenderSession::Clock::time_point now, bool displayChanged) {
    ProgressiveRenderSession& sess = ctx.session;
    const bool needResetFull = sess.inInteractiveMode || (snap.camGen != ctx.seenCamGen) ||
                               (snap.renderResetGen != ctx.seenResetGen);
    if (needResetFull) {
        if (snap.renderResetGen != ctx.seenResetGen) {
            sess.ResetTimings(false);
            sess.hasTemporalDenoise = false;
            ctx.denoiser.ResetTemporalHistory();
            ctx.integrator.ClearRestirHistoryAsync();
        }
        ctx.seenCamGen = snap.camGen;
        ctx.seenResetGen = snap.renderResetGen;
        sess.BeginFullResPass();
        ctx.integrator.SetActiveResolution(sess.fullWidth, sess.fullHeight);
        ctx.integrator.ResetFilmAsync();
        ctx.telem.Update([&](TelemetryData& d) {
            d.convergedPixels = 0u;
            d.totalPixels = sess.totalPixels;
            d.allConverged = false;
            d.elapsedPassSec = 0.0f;
        });
    } else if (displayChanged) {
        const bool preserveEmpty = (sess.completedSpp == 0u && sess.activeWidth == sess.fullWidth &&
                                    sess.activeHeight == sess.fullHeight);
        ctx.PublishResolvedFrame(snap.settings, sess.filmDirtyForResolve && sess.AtSampleBoundary(),
                                 sess.hasDenoised, preserveEmpty,
                                 ProgressiveRenderSession::Clock::now());
    }

    const bool hitTargetSpp = sess.HasReachedTargetSpp(snap.settings.targetSpp);
    const bool hitTimeLimit = sess.HasReachedTimeLimit(snap.settings.maxRenderTimeSec, now);
    if (sess.AtSampleBoundary() && (hitTargetSpp || hitTimeLimit)) {
        FinalizeAndIdlePass(ctx, snap, now,
                            hitTargetSpp ? "Target SPP Reached" : "Time Limit Reached");
        return;
    }

    if (snap.settings.adaptiveThreshold > 0.0f && sess.AtSampleBoundary() && sess.allConverged) {
        FinalizeAndIdlePass(ctx, snap, now, "Converged (Idle)");
        return;
    }

    const bool denoiseToggledOn = snap.enableDenoise && !ctx.prevEnableDenoise;
    ctx.prevEnableDenoise = snap.enableDenoise;
    if (sess.ShouldDenoiseNow(snap.enableDenoise, ctx.denoiser.IsReady(), ctx.denoiser.UsingOptiX(),
                              denoiseToggledOn, now, snap.lastInteractTime)) {
        ctx.RunFullResDenoiseAndPublish();
        return;
    }

    const RenderTile fullTile =
        snap.settings.cropWindow.IsFullFrame()
            ? RenderTile{0u, 0u, sess.fullWidth, sess.fullHeight}
            : snap.settings.cropWindow.ToPixelTile(sess.fullWidth, sess.fullHeight);
    const bool isSppm = (snap.settings.integrator == IntegratorType::kSppm);

    if (!isSppm && sess.ShouldRunColdStart()) {
        SampleStats st = ctx.integrator.RenderTileBounceRange(
            ctx.sceneRes, snap.camera, snap.settings, fullTile, sess.completedSpp, 0, 1);
        const bool sampleCompleted = sess.RecordColdStartBounce(st, snap.settings.maxDepth);
        if (sampleCompleted) {
            ctx.integrator.SetCompletedSampleCount(sess.completedSpp);
            ctx.PublishResolvedFrame(snap.settings, true, sess.hasDenoised, false,
                                     ProgressiveRenderSession::Clock::now());
            ctx.PublishStepTelemetry(1u, 1u, 0, 0, "Full Frame", st.gpuTimeMs, true, true,
                                     st.mraysPerSec, sess.hasDenoised, false);
        } else {
            ctx.PublishStepTelemetry(1u, 1u, sess.currentDepth, snap.settings.maxDepth,
                                     "Bounce-Sliced", st.gpuTimeMs, true, true, st.mraysPerSec,
                                     sess.hasDenoised, false);
        }
        return;
    }

    if (isSppm || sess.ShouldUseTier1FullFrame(snap.targetSliceMs)) {
        const uint32_t batch = isSppm ? 1u : sess.ChooseFullFrameBatch(snap.targetSliceMs);
        SampleStats st = ctx.integrator.RenderTileSamples(ctx.sceneRes, snap.camera, snap.settings,
                                                          fullTile, sess.completedSpp, batch);
        const uint32_t effBatch = sess.RecordFullFrameBatch(st, snap.settings.maxDepth);
        ctx.integrator.SetCompletedSampleCount(sess.completedSpp);

        const auto publishNowTime = ProgressiveRenderSession::Clock::now();
        if (sess.ShouldPublishFullFrame(publishNowTime, st.allConverged)) {
            ctx.PublishResolvedFrame(snap.settings, true, sess.hasDenoised, false, publishNowTime);
        } else {
            sess.filmDirtyForResolve = true;
        }

        std::string label =
            (effBatch > 1u) ? ("Batched x" + std::to_string(effBatch)) : std::string("Full Frame");
        ctx.PublishStepTelemetry(1u, 1u, 0, 0, std::move(label), st.gpuTimeMs, true, true,
                                 st.mraysPerSec, sess.hasDenoised, true);
        return;
    }

    if (sess.ShouldUseTier2BounceSlice(snap.targetSliceMs)) {
        const int prevDepth = sess.currentDepth;
        const int bouncesPerSlice =
            sess.ChooseBouncesPerSlice(snap.targetSliceMs, snap.settings.maxDepth);
        const int endDepth = std::min(prevDepth + bouncesPerSlice, snap.settings.maxDepth);

        SampleStats st =
            ctx.integrator.RenderTileBounceRange(ctx.sceneRes, snap.camera, snap.settings, fullTile,
                                                 sess.completedSpp, prevDepth, endDepth);
        float finishedSampleMs = 0.0f;
        float sampleMrays = 0.0f;
        const bool sampleCompleted = sess.RecordBounceSlice(
            st, prevDepth, endDepth, snap.settings.maxDepth, &finishedSampleMs, &sampleMrays);
        if (sampleCompleted) {
            ctx.integrator.SetCompletedSampleCount(sess.completedSpp);
            const auto publishNowTime = ProgressiveRenderSession::Clock::now();
            if (sess.ShouldPublishFullFrame(publishNowTime)) {
                ctx.PublishResolvedFrame(snap.settings, true, sess.hasDenoised, false,
                                         publishNowTime);
            } else {
                sess.filmDirtyForResolve = true;
            }
            ctx.PublishStepTelemetry(1u, 1u, 0, 0, "Full-Res (Sliced)", finishedSampleMs, true,
                                     true, sampleMrays, sess.hasDenoised, true);
        } else {
            ctx.PublishStepTelemetry(1u, 1u, sess.currentDepth, snap.settings.maxDepth,
                                     "Bounce-Sliced", st.gpuTimeMs, true, sess.completedSpp == 0u,
                                     st.mraysPerSec, sess.hasDenoised, false);
        }
        return;
    }

    sess.EnsureCoarseTilePlan(snap.targetSliceMs, fullTile);
    if (!sess.tilePlan.empty() && sess.currentTileIdx < sess.tilePlan.size()) {
        const RenderTile tile = sess.tilePlan[sess.currentTileIdx];
        const int bouncesPerTile = sess.ChooseTileBounces(
            tile, snap.targetSliceMs, snap.settings.maxDepth, fullTile.w * fullTile.h);
        const int prevDepth = sess.tileDepth;
        const int endDepth = std::min(prevDepth + bouncesPerTile, snap.settings.maxDepth);

        SampleStats st = ctx.integrator.RenderTileBounceRange(
            ctx.sceneRes, snap.camera, snap.settings, tile, sess.completedSpp, prevDepth, endDepth);
        const CoarseTileStepResult step =
            sess.RecordCoarseTileSlice(st, endDepth, snap.settings.maxDepth);

        if (step.tileFinished) {
            ctx.integrator.ResolveAOVsTileAsync(tile);
            if (step.sampleFinished && snap.settings.bloomStrength > 0.0f) {
                ctx.integrator.TonemapToRGBA8Async(ctx.resolvedRgba.Data(), sess.fullWidth,
                                                   sess.fullHeight, snap.settings, sess.hasDenoised,
                                                   false);
            } else {
                ctx.integrator.TonemapTileToRGBA8Async(ctx.resolvedRgba.Data(), tile, snap.settings,
                                                       sess.hasDenoised);
            }

            const auto publishNowTime = ProgressiveRenderSession::Clock::now();
            if (sess.completedSpp == 0u || step.sampleFinished ||
                (publishNowTime - sess.lastPublishTime) >=
                    ProgressiveRenderSession::kPublishInterval) {
                ctx.displayExchange.PublishFrame(ctx.resolvedRgba, sess.fullWidth, sess.fullHeight,
                                                 ctx.renderStream);
                sess.lastPublishTime = publishNowTime;
                sess.hasPendingTilePublish = false;
            } else {
                sess.hasPendingTilePublish = true;
            }

            if (step.sampleFinished) {
                ctx.integrator.SetCompletedSampleCount(sess.completedSpp);
                ctx.PublishStepTelemetry(step.reportedTileIdx, step.reportedTileCount, 0, 0,
                                         "Coarse Tiled", step.finishedSampleMs, true, true,
                                         step.sampleMrays, sess.hasDenoised, true);
                return;
            }
        }

        ctx.PublishStepTelemetry(step.reportedTileIdx, step.reportedTileCount, sess.tileDepth,
                                 snap.settings.maxDepth, "Coarse Tiled", st.gpuTimeMs, true,
                                 sess.completedSpp == 0u, st.mraysPerSec, sess.hasDenoised, false);
    }
}

void HandlePausedWorkerState(RenderWorkerContext& ctx, const ControlSnapshot& snap,
                             ProgressiveRenderSession::Clock::time_point now, bool displayChanged) {
    ProgressiveRenderSession& sess = ctx.session;
    sess.PausePassTimer(now);
    if (sess.filmDirtyForResolve && sess.AtSampleBoundary()) {
        ctx.PublishResolvedFrame(snap.settings, true, sess.hasDenoised, false,
                                 ProgressiveRenderSession::Clock::now());
    } else if (sess.hasPendingTilePublish) {
        ctx.displayExchange.PublishFrame(ctx.resolvedRgba, sess.fullWidth, sess.fullHeight,
                                         ctx.renderStream);
        sess.lastPublishTime = ProgressiveRenderSession::Clock::now();
        sess.hasPendingTilePublish = false;
    } else if (displayChanged) {
        RenderSettings dispSettings = snap.settings;
        if (sess.inInteractiveMode) {
            dispSettings.maxDepth = std::min(snap.settings.maxDepth, snap.interactiveMaxDepth);
            dispSettings.volumeMaxDepth =
                std::min(snap.settings.volumeMaxDepth, snap.interactiveMaxDepth);
        }
        const bool preserveEmpty =
            (!sess.inInteractiveMode && sess.completedSpp == 0u &&
             sess.activeWidth == sess.fullWidth && sess.activeHeight == sess.fullHeight);
        ctx.PublishResolvedFrame(dispSettings, false, sess.hasDenoised, preserveEmpty);
        sess.lastPublishTime = ProgressiveRenderSession::Clock::now();
    }
    ctx.telem.SetModeLabel("Paused");
    std::unique_lock<std::mutex> lock(ctx.ctrl.mtx);
    ctx.ctrl.cv.wait_for(lock, std::chrono::milliseconds(50), [&]() {
        return ctx.ctrl.shutdown || !ctx.ctrl.pauseRender || !ctx.ctrl.commands.empty() ||
               ctx.ctrl.displayGen != ctx.seenDisplayGen ||
               ctx.ctrl.resizeGen != ctx.seenResizeGen || ctx.pixelProbe.HasPending();
    });
}

} // namespace

std::string SanitizeOutputStem(const std::string& raw, BuiltinSceneId fallbackScene) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char ch : raw) {
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
            ch == '_' || ch == '-') {
            out.push_back(static_cast<char>(ch));
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) {
        return SceneIdToName(fallbackScene);
    }
    return out;
}

void PublishSceneInfo(SharedSceneInfo& shared, const SceneData& sd, const SceneResource& res,
                      int preferredCamIdx, bool resetCamera, uint32_t renderWidth,
                      uint32_t renderHeight, const RenderSettings* initialSettings) {
    std::lock_guard<std::mutex> lock(shared.mtx);
    SceneInfo& dst = shared.data;
    ++dst.sceneRevision;
    dst.resetCameraOnRevision = resetCamera;
    dst.initialRenderWidth = renderWidth;
    dst.initialRenderHeight = renderHeight;
    if (initialSettings != nullptr) {
        dst.initialSettings = *initialSettings;
        dst.hasInitialSettings = true;
    } else {
        dst.hasInitialSettings = false;
    }
    dst.sceneName = sd.name;
    dst.bvhStats = res.GetBVHStats();
    dst.isTwoLevel = res.IsTwoLevel();
    dst.instanceCount = res.InstanceCount();
    dst.uniqueTriCount = res.UniqueTriCount();
    dst.lightCount = res.LightCount();
    dst.punctualLightCount = res.PunctualLightCount();
    dst.areaLightCount = res.LightCount();
    dst.textureCount = res.TextureCount();
    dst.textureVramBytes = res.TextureVramBytes();
    dst.hasEnvMap = res.HasEnvMap();
    dst.enableSky = sd.enableSky;
    dst.usePhysicalSky = sd.usePhysicalSky;
    dst.physicalSky = sd.physicalSky;

    dst.fogDensity = 0.0f;
    dst.fogG = 0.3f;
    dst.fogPhase = PhaseFunctionType::kHenyeyGreenstein;
    for (const GpuMedium& med : sd.media) {
        if (IsGlobalHomogeneousFogMedium(med)) {
            const Vec3f sigmaT = med.sigmaA + med.sigmaS;
            dst.fogDensity = (sigmaT.x + sigmaT.y + sigmaT.z) / 3.0f;
            dst.fogG = med.g;
            dst.fogPhase = static_cast<PhaseFunctionType>(med.phaseType);
            break;
        }
    }

    if (sd.hasFilmResolution && sd.filmWidth > 0u && sd.filmHeight > 0u) {
        dst.nativeAspectRatio =
            static_cast<float>(sd.filmWidth) / static_cast<float>(sd.filmHeight);
    } else if (renderWidth > 0u && renderHeight > 0u) {
        dst.nativeAspectRatio = static_cast<float>(renderWidth) / static_cast<float>(renderHeight);
    } else if (sd.ActiveCamera().hasScreenWindow) {
        const CameraParams& ac = sd.ActiveCamera();
        const float swW = std::fabs(ac.screenWindow[1] - ac.screenWindow[0]);
        const float swH = std::fabs(ac.screenWindow[3] - ac.screenWindow[2]);
        if (swW > 1e-4f && swH > 1e-4f) {
            dst.nativeAspectRatio = swW / swH;
        }
    } else if (resetCamera && !(dst.nativeAspectRatio > 0.05f)) {
        dst.nativeAspectRatio = 16.0f / 9.0f;
    }

    dst.cameras = sd.cameras;
    if (dst.cameras.empty()) {
        dst.cameras.emplace_back(NamedCamera{"Default", sd.ActiveCamera()});
    }
    dst.preferredCamIdx =
        (preferredCamIdx >= 0 && static_cast<size_t>(preferredCamIdx) < dst.cameras.size())
            ? preferredCamIdx
            : static_cast<int>(sd.ActiveCameraIndex());
    dst.loadedFromCache = res.LoadedFromCache();
    dst.usingOptix = res.UsingOptix();
    dst.hasAnimation = !sd.animation.Empty();
    dst.animClipNames.clear();
    dst.animClipNames.reserve(sd.animation.clips.size());
    for (size_t i = 0; i < sd.animation.clips.size(); ++i) {
        if (!sd.animation.clips[i].name.empty()) {
            dst.animClipNames.push_back(sd.animation.clips[i].name);
        } else {
            dst.animClipNames.push_back("Clip " + std::to_string(i));
        }
    }
    const uint32_t clampedClip =
        (!sd.animation.clips.empty())
            ? std::min(sd.animation.activeClipIdx,
                       static_cast<uint32_t>(sd.animation.clips.size() - 1u))
            : 0u;
    dst.activeAnimClip = static_cast<int>(clampedClip);
    dst.skinningMode = EnumDescriptorIndex(kSkinningModeDescriptors, sd.animation.skinningMode);
    dst.animDuration =
        (!sd.animation.clips.empty()) ? sd.animation.clips[clampedClip].duration : 2.0f;
    dst.backendName = res.BackendName();
    dst.envIntensity = sd.PrimaryEnvIntensity();
    dst.envRotDeg = sd.PrimaryEnvRotationDeg();
    dst.envMapPath = sd.PrimaryEnvMapPath();
    dst.objectNames = sd.objectNames;

    dst.materialEntries.clear();
    dst.materialEntries.reserve(sd.materials.size());
    for (size_t i = 0; i < sd.materials.size(); ++i) {
        const GpuMaterial& m = sd.materials[i];
        MaterialInspectorEntry e;
        e.id = static_cast<uint32_t>(i);
        e.name = (i < sd.materialNames.size() && !sd.materialNames[i].empty())
                     ? sd.materialNames[i]
                     : ("Material " + std::to_string(i));
        e.type = static_cast<MaterialType>(m.type);
        e.albedo = m.albedo;
        e.roughness = m.roughness;
        e.metallic = m.metallic;
        e.ior = m.eta;
        e.clearcoat = m.clearcoat;
        if (i < sd.materialExt.size()) {
            const GpuMaterialExt& ext = sd.materialExt[i];
            e.emissionColor = ext.emissionColor;
            e.emissionScale = ext.emissionScale;
            e.transmissionWeight = ext.transmissionWeight;
            e.subsurfaceWeight = ext.subsurfaceWeight;
        }
        if (e.emissionScale <= 0.0f || Luminance(e.emissionColor) <= 0.0f) {
            for (const TriShading& ts : sd.mesh.shading) {
                if (ts.matId == e.id && ts.lightId >= 0 &&
                    static_cast<size_t>(ts.lightId) < sd.areaLights.size()) {
                    const Vec3f& rad = sd.areaLights[static_cast<size_t>(ts.lightId)].radiance;
                    if (Luminance(rad) > 0.0f) {
                        e.emissionColor = rad;
                        e.emissionScale = 1.0f;
                        break;
                    }
                }
            }
        }
        dst.materialEntries.push_back(std::move(e));
    }

    dst.punctualLights.clear();
    dst.punctualLights.reserve(sd.punctualLights.size());
    for (size_t i = 0; i < sd.punctualLights.size(); ++i) {
        const GpuPunctualLight& pl = sd.punctualLights[i];
        PunctualLightInspectorEntry e;
        e.index = static_cast<uint32_t>(i);
        e.type = static_cast<PunctualLightType>(pl.type);
        e.position = pl.position;
        e.direction = pl.direction;
        const float maxCol = MaxComponent(pl.colorIntensity);
        if (maxCol > 1e-6f) {
            e.intensity = maxCol;
            e.color = pl.colorIntensity / maxCol;
        } else {
            e.intensity = 0.0f;
            e.color = Vec3f(1.0f, 1.0f, 1.0f);
        }
        e.radius = pl.radius;
        e.spotCosOuter = pl.cosOuter;
        e.spotCosInner = pl.cosInner;
        dst.punctualLights.push_back(e);
    }
}

void RenderWorkerMain(const LaunchOptions& opts, SharedControlState& ctrl, SharedTelemetry& telem,
                      SharedSceneInfo& sceneInfo, DisplayExchange& displayExchange,
                      SharedPixelProbe& pixelProbe) {
    CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t renderStream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&renderStream, cudaStreamNonBlocking));

    BuiltinSceneId currentBuiltinId = opts.initialScene;
    const SceneSessionLoadParams loadParams = ToSceneSessionLoadParams(opts, true);

    PreparedSceneSession prepared;
    SubdivSourceGeometry subdivSource;
    const bool hasInitSubdivOrDisp = opts.geometryOverrides.subdivLevels > 0u ||
                                     opts.geometryOverrides.adaptiveSubdiv ||
                                     !opts.geometryOverrides.displacementMap.empty();
    SceneData preSubdivTmp;
    (void)LoadAndPrepareScene(loadParams, &prepared, hasInitSubdivOrDisp ? &preSubdivTmp : nullptr);
    SceneData sceneData = std::move(prepared.scene);
    if (hasInitSubdivOrDisp) {
        subdivSource.Capture(preSubdivTmp);
        preSubdivTmp = SceneData{};
    }
    const int initCamIdx = static_cast<int>(sceneData.ActiveCameraIndex());
    const CameraParams initCam = sceneData.ActiveCamera();

    RayTraceBackend activeBackend = opts.backend;
    const bool useGpuLbvh = prepared.useGpuLbvh;
    SceneResource sceneRes;
    sceneRes.Build(sceneData, opts.maxTexRes, prepared.resolvedBvhCachePath, activeBackend,
                   useGpuLbvh);

    const RenderSettings resolvedSettings =
        ResolveInitialRenderSettings(opts, &sceneData.renderDirectives);

    {
        std::lock_guard<std::mutex> lock(ctrl.mtx);
        ctrl.camera = initCam;
        ctrl.envIntensity = sceneData.PrimaryEnvIntensity();
        ctrl.envRotDeg = sceneData.PrimaryEnvRotationDeg();
        ctrl.settings = resolvedSettings;
        if (prepared.renderWidth > 0u && prepared.renderHeight > 0u &&
            (ctrl.width != prepared.renderWidth || ctrl.height != prepared.renderHeight)) {
            ctrl.width = prepared.renderWidth;
            ctrl.height = prepared.renderHeight;
            ++ctrl.resizeGen;
        }
        ++ctrl.camGen;
    }
    PublishSceneInfo(sceneInfo, sceneData, sceneRes, initCamIdx, true, prepared.renderWidth,
                     prepared.renderHeight, &resolvedSettings);

    ControlSnapshot snap = ReadControlSnapshot(ctrl);
    ProgressiveRenderSession session;
    session.ConfigureFullResolution(snap.width, snap.height);

    WavefrontIntegrator integrator;
    integrator.Initialize(session.fullWidth, session.fullHeight);
    integrator.SetStream(renderStream);

    Denoiser denoiser(opts.denoiserPref);
    telem.Update([&](TelemetryData& d) {
        d.denoiseBackend = denoiser.BackendName();
        d.isBusyLoading = false;
        d.modeLabel = "Starting";
    });

    DeviceBuffer<uchar4> resolvedRgba(static_cast<size_t>(session.fullWidth) * session.fullHeight);
    resolvedRgba.ZeroAsync(renderStream);

    uint64_t seenCamGen = 0;
    uint64_t seenResetGen = 0;
    uint64_t seenDisplayGen = snap.displayGen;
    uint64_t seenEnvGen = snap.envGen;
    uint64_t seenResizeGen = snap.resizeGen;
    bool prevEnableDenoise = snap.enableDenoise;

    const PathConfig pathCfg = LoadPathConfig(PathConfig{opts.assetsDir, opts.cacheDir, {}});
    RenderWorkerContext ctx{
        ctrl,           telem,
        sceneInfo,      displayExchange,
        pixelProbe,     renderStream,
        sceneData,      sceneRes,
        subdivSource,   integrator,
        denoiser,       resolvedRgba,
        session,        currentBuiltinId,
        activeBackend,  useGpuLbvh,
        seenCamGen,     seenResetGen,
        seenDisplayGen, seenEnvGen,
        seenResizeGen,  prevEnableDenoise,
        pathCfg,
    };

    while (true) {
        RenderCommand cmd;
        bool gotCmd = false;
        {
            std::lock_guard<std::mutex> lock(ctrl.mtx);
            if (ctrl.shutdown) break;
            if (!ctrl.commands.empty()) {
                cmd = std::move(ctrl.commands.front());
                ctrl.commands.pop_front();
                gotCmd = true;
            }
        }

        if (gotCmd) {
            snap = ReadControlSnapshot(ctrl);
            HandleRenderCommand(ctx, cmd, snap);
            if (snap.pauseRender) {
                session.PausePassTimer(ProgressiveRenderSession::Clock::now());
            }
            continue;
        }

        snap = ReadControlSnapshot(ctrl);
        if (snap.shutdown) break;

        if (snap.resizeGen != seenResizeGen) {
            seenResizeGen = snap.resizeGen;
            if (snap.width > 0u && snap.height > 0u) {
                CUDA_CHECK(cudaStreamSynchronize(renderStream));
                displayExchange.WaitForReaderIdle();
                session.ConfigureFullResolution(snap.width, snap.height);
                integrator.Resize(session.fullWidth, session.fullHeight);
                resolvedRgba.Resize(static_cast<size_t>(session.fullWidth) * session.fullHeight);
                resolvedRgba.ZeroAsync(renderStream);
                session.ResetTimings(true);
                session.ResetProgress(true, true);
                denoiser.ResetTemporalHistory();
                seenCamGen = snap.camGen;
                seenResetGen = snap.renderResetGen;
            }
        }

        if (snap.envGen != seenEnvGen) {
            seenEnvGen = snap.envGen;
            sceneData.SetPrimaryEnvIntensity(snap.envIntensity);
            sceneData.SetPrimaryEnvRotationDeg(snap.envRotDeg);
            if (sceneRes.HasEnvMap()) {
                sceneRes.SetEnvIntensity(snap.envIntensity);
                sceneRes.SetEnvRotationDeg(snap.envRotDeg);
            }
            integrator.ClearRestirHistoryAsync();
        }

        ServicePendingPixelProbe(ctx);

        const auto now = ProgressiveRenderSession::Clock::now();
        const bool inSettleWindow = snap.dynamicInteractive &&
                                    (snap.interacting || ((now - snap.lastInteractTime) <
                                                          ProgressiveRenderSession::kSettleDelay));

        const bool displayChanged = (snap.displayGen != seenDisplayGen);
        if (displayChanged) {
            seenDisplayGen = snap.displayGen;
            if (!snap.enableDenoise) {
                session.hasDenoised = false;
            }
        }

        if (snap.pauseRender) {
            HandlePausedWorkerState(ctx, snap, now, displayChanged);
            continue;
        }

        session.ResumePassTimer(now);

        if (session.fullWidth == 0u || session.fullHeight == 0u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        if (inSettleWindow) {
            StepInteractivePass(ctx, snap, displayChanged);
            continue;
        }

        StepFullResProgressive(ctx, snap, now, displayChanged);
        ServicePendingPixelProbe(ctx);
    }

    CUDA_CHECK(cudaStreamSynchronize(renderStream));
    CUDA_CHECK(cudaStreamDestroy(renderStream));
}

} // namespace preview_detail
} // namespace pbrt
