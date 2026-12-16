#include "display/preview_window_internal.hpp"

#include <cuda_gl_interop.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <thread>

namespace pbrt {

namespace {

using namespace preview_detail;

constexpr GLenum kGlArrayBuffer = 0x8892;
constexpr GLenum kGlElementArrayBuffer = 0x8893;
constexpr GLenum kGlPixelUnpackBuffer = 0x88EC;
constexpr GLenum kGlStaticDraw = 0x88E4;
constexpr GLenum kGlDynamicDraw = 0x88E8;
constexpr GLenum kGlFragmentShader = 0x8B30;
constexpr GLenum kGlVertexShader = 0x8B31;
constexpr GLenum kGlCompileStatus = 0x8B81;
constexpr GLenum kGlLinkStatus = 0x8B82;
constexpr GLenum kGlInfoLogLength = 0x8B84;
constexpr GLenum kGlTexture0 = 0x84C0;

struct GlApi {
    void(APIENTRY* GenBuffers)(GLsizei, GLuint*) = nullptr;
    void(APIENTRY* DeleteBuffers)(GLsizei, const GLuint*) = nullptr;
    void(APIENTRY* BindBuffer)(GLenum, GLuint) = nullptr;
    void(APIENTRY* BufferData)(GLenum, ptrdiff_t, const void*, GLenum) = nullptr;
    void(APIENTRY* GenVertexArrays)(GLsizei, GLuint*) = nullptr;
    void(APIENTRY* DeleteVertexArrays)(GLsizei, const GLuint*) = nullptr;
    void(APIENTRY* BindVertexArray)(GLuint) = nullptr;
    void(APIENTRY* EnableVertexAttribArray)(GLuint) = nullptr;
    void(APIENTRY* VertexAttribPointer)(GLuint, GLint, GLenum, GLboolean, GLsizei,
                                        const void*) = nullptr;
    GLuint(APIENTRY* CreateShader)(GLenum) = nullptr;
    void(APIENTRY* ShaderSource)(GLuint, GLsizei, const char* const*, const GLint*) = nullptr;
    void(APIENTRY* CompileShader)(GLuint) = nullptr;
    void(APIENTRY* GetShaderiv)(GLuint, GLenum, GLint*) = nullptr;
    void(APIENTRY* GetShaderInfoLog)(GLuint, GLsizei, GLsizei*, char*) = nullptr;
    void(APIENTRY* DeleteShader)(GLuint) = nullptr;
    GLuint(APIENTRY* CreateProgram)() = nullptr;
    void(APIENTRY* AttachShader)(GLuint, GLuint) = nullptr;
    void(APIENTRY* LinkProgram)(GLuint) = nullptr;
    void(APIENTRY* GetProgramiv)(GLuint, GLenum, GLint*) = nullptr;
    void(APIENTRY* GetProgramInfoLog)(GLuint, GLsizei, GLsizei*, char*) = nullptr;
    void(APIENTRY* UseProgram)(GLuint) = nullptr;
    void(APIENTRY* DeleteProgram)(GLuint) = nullptr;
    GLint(APIENTRY* GetUniformLocation)(GLuint, const char*) = nullptr;
    void(APIENTRY* Uniform1i)(GLint, GLint) = nullptr;
    void(APIENTRY* ActiveTexture)(GLenum) = nullptr;

    bool Load() {
        auto get = [](const char* name) { return glfwGetProcAddress(name); };
        GenBuffers = reinterpret_cast<decltype(GenBuffers)>(get("glGenBuffers"));
        DeleteBuffers = reinterpret_cast<decltype(DeleteBuffers)>(get("glDeleteBuffers"));
        BindBuffer = reinterpret_cast<decltype(BindBuffer)>(get("glBindBuffer"));
        BufferData = reinterpret_cast<decltype(BufferData)>(get("glBufferData"));
        GenVertexArrays = reinterpret_cast<decltype(GenVertexArrays)>(get("glGenVertexArrays"));
        DeleteVertexArrays =
            reinterpret_cast<decltype(DeleteVertexArrays)>(get("glDeleteVertexArrays"));
        BindVertexArray = reinterpret_cast<decltype(BindVertexArray)>(get("glBindVertexArray"));
        EnableVertexAttribArray =
            reinterpret_cast<decltype(EnableVertexAttribArray)>(get("glEnableVertexAttribArray"));
        VertexAttribPointer =
            reinterpret_cast<decltype(VertexAttribPointer)>(get("glVertexAttribPointer"));
        CreateShader = reinterpret_cast<decltype(CreateShader)>(get("glCreateShader"));
        ShaderSource = reinterpret_cast<decltype(ShaderSource)>(get("glShaderSource"));
        CompileShader = reinterpret_cast<decltype(CompileShader)>(get("glCompileShader"));
        GetShaderiv = reinterpret_cast<decltype(GetShaderiv)>(get("glGetShaderiv"));
        GetShaderInfoLog = reinterpret_cast<decltype(GetShaderInfoLog)>(get("glGetShaderInfoLog"));
        DeleteShader = reinterpret_cast<decltype(DeleteShader)>(get("glDeleteShader"));
        CreateProgram = reinterpret_cast<decltype(CreateProgram)>(get("glCreateProgram"));
        AttachShader = reinterpret_cast<decltype(AttachShader)>(get("glAttachShader"));
        LinkProgram = reinterpret_cast<decltype(LinkProgram)>(get("glLinkProgram"));
        GetProgramiv = reinterpret_cast<decltype(GetProgramiv)>(get("glGetProgramiv"));
        GetProgramInfoLog =
            reinterpret_cast<decltype(GetProgramInfoLog)>(get("glGetProgramInfoLog"));
        UseProgram = reinterpret_cast<decltype(UseProgram)>(get("glUseProgram"));
        DeleteProgram = reinterpret_cast<decltype(DeleteProgram)>(get("glDeleteProgram"));
        GetUniformLocation =
            reinterpret_cast<decltype(GetUniformLocation)>(get("glGetUniformLocation"));
        Uniform1i = reinterpret_cast<decltype(Uniform1i)>(get("glUniform1i"));
        ActiveTexture = reinterpret_cast<decltype(ActiveTexture)>(get("glActiveTexture"));

        const bool allLoaded =
            GenBuffers != nullptr && DeleteBuffers != nullptr && BindBuffer != nullptr &&
            BufferData != nullptr && GenVertexArrays != nullptr && DeleteVertexArrays != nullptr &&
            BindVertexArray != nullptr && EnableVertexAttribArray != nullptr &&
            VertexAttribPointer != nullptr && CreateShader != nullptr && ShaderSource != nullptr &&
            CompileShader != nullptr && GetShaderiv != nullptr && GetShaderInfoLog != nullptr &&
            DeleteShader != nullptr && CreateProgram != nullptr && AttachShader != nullptr &&
            LinkProgram != nullptr && GetProgramiv != nullptr && GetProgramInfoLog != nullptr &&
            UseProgram != nullptr && DeleteProgram != nullptr && GetUniformLocation != nullptr &&
            Uniform1i != nullptr && ActiveTexture != nullptr;
        if (!allLoaded) {
            std::fprintf(stderr, "Failed to load required OpenGL 3.3 function pointers\n");
        }
        return allLoaded;
    }
};

constexpr const char* kVertSrc = R"(
#version 330 core
layout (location = 0) in vec2 aPos;
layout (location = 1) in vec2 aUV;
out vec2 vUV;
void main() {
    vUV = vec2(aUV.x, 1.0 - aUV.y);
    gl_Position = vec4(aPos, 0.0, 1.0);
}
)";

constexpr const char* kFragSrc = R"(
#version 330 core
in vec2 vUV;
out vec4 FragColor;
uniform sampler2D uTex;
void main() {
    FragColor = texture(uTex, vUV);
}
)";

GLuint CompileShader(const GlApi& gl, GLenum type, const char* src) {
    GLuint s = gl.CreateShader(type);
    if (s == 0) {
        std::fprintf(stderr, "glCreateShader failed for shader type 0x%x\n", type);
        return 0;
    }
    gl.ShaderSource(s, 1, &src, nullptr);
    gl.CompileShader(s);
    GLint compiled = GL_FALSE;
    gl.GetShaderiv(s, kGlCompileStatus, &compiled);
    if (compiled == GL_FALSE) {
        GLint logLen = 0;
        gl.GetShaderiv(s, kGlInfoLogLength, &logLen);
        std::string log(static_cast<size_t>(std::max(1, logLen)), '\0');
        if (logLen > 0) {
            gl.GetShaderInfoLog(s, logLen, nullptr, log.data());
        }
        std::fprintf(stderr, "OpenGL shader compile error (type 0x%x): %s\n", type, log.c_str());
        gl.DeleteShader(s);
        return 0;
    }
    return s;
}

GLuint CreateQuadProgram(const GlApi& gl) {
    GLuint vs = CompileShader(gl, kGlVertexShader, kVertSrc);
    GLuint fs = CompileShader(gl, kGlFragmentShader, kFragSrc);
    if (vs == 0 || fs == 0) {
        if (vs != 0) gl.DeleteShader(vs);
        if (fs != 0) gl.DeleteShader(fs);
        return 0;
    }
    GLuint prog = gl.CreateProgram();
    if (prog == 0) {
        gl.DeleteShader(vs);
        gl.DeleteShader(fs);
        std::fprintf(stderr, "glCreateProgram failed\n");
        return 0;
    }
    gl.AttachShader(prog, vs);
    gl.AttachShader(prog, fs);
    gl.LinkProgram(prog);
    gl.DeleteShader(vs);
    gl.DeleteShader(fs);

    GLint linked = GL_FALSE;
    gl.GetProgramiv(prog, kGlLinkStatus, &linked);
    if (linked == GL_FALSE) {
        GLint logLen = 0;
        gl.GetProgramiv(prog, kGlInfoLogLength, &logLen);
        std::string log(static_cast<size_t>(std::max(1, logLen)), '\0');
        if (logLen > 0) {
            gl.GetProgramInfoLog(prog, logLen, nullptr, log.data());
        }
        std::fprintf(stderr, "OpenGL program link error: %s\n", log.c_str());
        gl.DeleteProgram(prog);
        return 0;
    }
    return prog;
}

struct GlCudaViewport {
    GlApi gl;
    GLuint pbo = 0;
    GLuint tex = 0;
    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint ebo = 0;
    GLuint prog = 0;
    GLint uTexLoc = -1;
    cudaGraphicsResource_t cudaPbo = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;

    bool InitQuad() {
        if (!gl.Load()) {
            return false;
        }

        const float verts[] = {
            -1.0f, -1.0f, 0.0f, 0.0f, //
            1.0f,  -1.0f, 1.0f, 0.0f, //
            1.0f,  1.0f,  1.0f, 1.0f, //
            -1.0f, 1.0f,  0.0f, 1.0f,
        };
        const unsigned int indices[] = {0, 1, 2, 0, 2, 3};

        gl.GenVertexArrays(1, &vao);
        gl.GenBuffers(1, &vbo);
        gl.GenBuffers(1, &ebo);
        gl.BindVertexArray(vao);
        gl.BindBuffer(kGlArrayBuffer, vbo);
        gl.BufferData(kGlArrayBuffer, sizeof(verts), verts, kGlStaticDraw);
        gl.BindBuffer(kGlElementArrayBuffer, ebo);
        gl.BufferData(kGlElementArrayBuffer, sizeof(indices), indices, kGlStaticDraw);
        gl.VertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), nullptr);
        gl.EnableVertexAttribArray(0);
        gl.VertexAttribPointer(
            1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float),
            reinterpret_cast<void*>(2 * sizeof(float))); // NOLINT(performance-no-int-to-ptr)
        gl.EnableVertexAttribArray(1);
        gl.BindVertexArray(0);

        prog = CreateQuadProgram(gl);
        if (prog == 0) {
            if (vao != 0) {
                gl.DeleteVertexArrays(1, &vao);
                vao = 0;
            }
            if (vbo != 0) {
                gl.DeleteBuffers(1, &vbo);
                vbo = 0;
            }
            if (ebo != 0) {
                gl.DeleteBuffers(1, &ebo);
                ebo = 0;
            }
            return false;
        }
        uTexLoc = gl.GetUniformLocation(prog, "uTex");
        glGenTextures(1, &tex);
        return true;
    }

    void Resize(uint32_t w, uint32_t h) {
        if (w == 0 || h == 0 || (w == width && h == height)) return;
        width = w;
        height = h;
        if (cudaPbo != nullptr) {
            CUDA_CHECK(cudaGraphicsUnregisterResource(cudaPbo));
            cudaPbo = nullptr;
        }
        if (pbo != 0) {
            gl.DeleteBuffers(1, &pbo);
            pbo = 0;
        }

        gl.GenBuffers(1, &pbo);
        gl.BindBuffer(kGlPixelUnpackBuffer, pbo);
        gl.BufferData(kGlPixelUnpackBuffer, static_cast<ptrdiff_t>(w) * h * 4, nullptr,
                      kGlDynamicDraw);
        gl.BindBuffer(kGlPixelUnpackBuffer, 0);

        CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&cudaPbo, pbo, cudaGraphicsMapFlagsWriteDiscard));

        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(w), static_cast<GLsizei>(h),
                     0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glBindTexture(GL_TEXTURE_2D, 0);
    }

    uchar4* MapPBO(cudaStream_t stream) {
        CUDA_CHECK(cudaGraphicsMapResources(1, &cudaPbo, stream));
        void* ptr = nullptr;
        size_t bytes = 0;
        CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(&ptr, &bytes, cudaPbo));
        return static_cast<uchar4*>(ptr);
    }

    void UnmapAndUpload(cudaStream_t stream) {
        CUDA_CHECK(cudaGraphicsUnmapResources(1, &cudaPbo, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        gl.BindBuffer(kGlPixelUnpackBuffer, pbo);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, static_cast<GLsizei>(width),
                        static_cast<GLsizei>(height), GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        gl.BindBuffer(kGlPixelUnpackBuffer, 0);
        glBindTexture(GL_TEXTURE_2D, 0);
    }

    void Draw() const {
        gl.UseProgram(prog);
        gl.ActiveTexture(kGlTexture0);
        glBindTexture(GL_TEXTURE_2D, tex);
        gl.Uniform1i(uTexLoc, 0);
        gl.BindVertexArray(vao);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, nullptr);
        gl.BindVertexArray(0);
    }

    void Destroy() {
        if (cudaPbo != nullptr) {
            CUDA_CHECK(cudaGraphicsUnregisterResource(cudaPbo));
            cudaPbo = nullptr;
        }
        if (pbo != 0) {
            gl.DeleteBuffers(1, &pbo);
            pbo = 0;
        }
        if (tex != 0) {
            glDeleteTextures(1, &tex);
            tex = 0;
        }
        if (vao != 0) {
            gl.DeleteVertexArrays(1, &vao);
            vao = 0;
        }
        if (vbo != 0) {
            gl.DeleteBuffers(1, &vbo);
            vbo = 0;
        }
        if (ebo != 0) {
            gl.DeleteBuffers(1, &ebo);
            ebo = 0;
        }
        if (prog != 0) {
            gl.DeleteProgram(prog);
            prog = 0;
        }
    }
};

struct PreviewWindowGuard {
    GLFWwindow* window = nullptr;
    bool glfwInitialized = false;
    bool imguiContext = false;
    bool imguiGlfw = false;
    bool imguiGl3 = false;

    PreviewWindowGuard() = default;
    PreviewWindowGuard(const PreviewWindowGuard&) = delete;
    PreviewWindowGuard& operator=(const PreviewWindowGuard&) = delete;

    ~PreviewWindowGuard() {
        if (imguiGl3) {
            ImGui_ImplOpenGL3_Shutdown();
        }
        if (imguiGlfw) {
            ImGui_ImplGlfw_Shutdown();
        }
        if (imguiContext) {
            ImGui::DestroyContext();
        }
        if (window != nullptr) {
            glfwDestroyWindow(window);
        }
        if (glfwInitialized) {
            glfwTerminate();
        }
    }
};

bool ConsumeDisplayFrameToViewport(DisplayExchange& exchange, GlCudaViewport& viewport,
                                   uint32_t expectedW, uint32_t expectedH,
                                   cudaStream_t displayStream) {
    int slot = -1;
    uint64_t seq = 0;
    {
        std::lock_guard<std::mutex> lock(exchange.mtx);
        if (exchange.latestSlot < 0 || exchange.latestSeq == exchange.consumedSeq) {
            return false;
        }
        slot = exchange.latestSlot;
        if (exchange.stagingW[slot] != expectedW || exchange.stagingH[slot] != expectedH) {
            return false;
        }
        cudaError_t q = cudaEventQuery(exchange.stagingReady[slot]);
        if (q == cudaErrorNotReady) {
            return false;
        }
        if (q != cudaSuccess) {
            CUDA_CHECK(q);
        }
        exchange.readingSlot = slot;
        seq = exchange.latestSeq;
    }

    uchar4* pboPtr = viewport.MapPBO(displayStream);
    const size_t bytes = static_cast<size_t>(expectedW) * expectedH * sizeof(uchar4);
    const uchar4* srcPtr = exchange.stagingRgba[slot].Data();
    CUDA_CHECK(cudaMemcpyAsync(pboPtr, srcPtr, bytes, cudaMemcpyDeviceToDevice, displayStream));
    viewport.UnmapAndUpload(displayStream);

    {
        std::lock_guard<std::mutex> lock(exchange.mtx);
        exchange.consumedSeq = seq;
        exchange.readingSlot = -1;
    }
    exchange.cv.notify_all();
    return true;
}

bool SyncSceneInfoToUi(const LaunchOptions& opts, const SceneInfo& cachedScene, GLFWwindow* window,
                       GlCudaViewport& viewport, OrbitCameraController& camCtrl, PreviewUiState& ui,
                       uint32_t* width, uint32_t* height, bool* syncedInitialSettings) {
    bool skipFbTrack = false;
    if (!*syncedInitialSettings && cachedScene.hasInitialSettings) {
        ui.settings = cachedScene.initialSettings;
        *syncedInitialSettings = true;
        if (!opts.width.has_value() && !opts.height.has_value() &&
            cachedScene.initialRenderWidth > 0u && cachedScene.initialRenderHeight > 0u &&
            (cachedScene.initialRenderWidth != *width ||
             cachedScene.initialRenderHeight != *height)) {
            *width = cachedScene.initialRenderWidth;
            *height = cachedScene.initialRenderHeight;
            ui.filmWidth = *width;
            ui.filmHeight = *height;
            ui.filmWidthEdit = static_cast<int>(*width);
            ui.filmHeightEdit = static_cast<int>(*height);
            glfwSetWindowSize(window, static_cast<int>(*width), static_cast<int>(*height));
            viewport.Resize(*width, *height);
            skipFbTrack = true;
        }
    }
    ui.nativeAspectRatio = cachedScene.nativeAspectRatio;
    if (ui.aspectLockMode == AspectLockMode::kSceneNative) {
        ui.filmHeight = ComputeLockedFilmHeight(ui.filmWidth, ui.aspectLockMode,
                                                ui.nativeAspectRatio, ui.filmHeight);
        ui.filmHeightEdit = static_cast<int>(ui.filmHeight);
    }
    ui.animClipIdx = cachedScene.activeAnimClip;
    ui.skinningMode = cachedScene.skinningMode;
    ui.envIntensity = cachedScene.envIntensity;
    ui.envRotDeg = cachedScene.envRotDeg;
    if (!cachedScene.envMapPath.empty()) {
        std::snprintf(ui.envPathBuf, sizeof(ui.envPathBuf), "%s", cachedScene.envMapPath.c_str());
    } else {
        ui.envPathBuf[0] = '\0';
    }
    if (cachedScene.resetCameraOnRevision) {
        ui.activeCamIdx = cachedScene.preferredCamIdx;
        camCtrl.Reset(cachedScene.ActiveCamera());
        std::snprintf(ui.lensPathBuf, sizeof(ui.lensPathBuf), "%s",
                      camCtrl.Current().lensFile.c_str());
        ui.animPlayback.playing = false;
        ui.inflightAnimFrameGen = 0u;
    }
    if (!ui.syncedSkyFog || cachedScene.resetCameraOnRevision) {
        ui.usePhysicalSky = cachedScene.usePhysicalSky;
        ui.physicalSky = cachedScene.physicalSky;
        ui.fogDensity = cachedScene.fogDensity;
        ui.fogG = cachedScene.fogG;
        ui.fogPhaseIdx = EnumDescriptorIndex(kPhaseFunctionTypeDescriptors, cachedScene.fogPhase);
        ui.syncedSkyFog = true;
    }
    const bool matListChanged = cachedScene.resetCameraOnRevision ||
                                cachedScene.sceneName != ui.prevMatSceneName ||
                                cachedScene.materialEntries.size() != ui.prevMatCount;
    if (matListChanged && !cachedScene.materialEntries.empty()) {
        ui.selectedMatIdx = std::clamp(ui.selectedMatIdx, 0,
                                       static_cast<int>(cachedScene.materialEntries.size()) - 1);
        ui.editMat = cachedScene.materialEntries[static_cast<size_t>(ui.selectedMatIdx)];
    }
    ui.prevMatCount = cachedScene.materialEntries.size();
    ui.prevMatSceneName = cachedScene.sceneName;

    const bool lightListChanged = cachedScene.resetCameraOnRevision ||
                                  cachedScene.sceneName != ui.prevLightSceneName ||
                                  cachedScene.punctualLights.size() != ui.prevLightCount;
    if (lightListChanged && !cachedScene.punctualLights.empty()) {
        if (!cachedScene.resetCameraOnRevision &&
            cachedScene.punctualLights.size() > ui.prevLightCount) {
            ui.selectedLightIdx = static_cast<int>(cachedScene.punctualLights.size()) - 1;
        } else {
            ui.selectedLightIdx = std::clamp(
                ui.selectedLightIdx, 0, static_cast<int>(cachedScene.punctualLights.size()) - 1);
        }
        ui.editLight = cachedScene.punctualLights[static_cast<size_t>(ui.selectedLightIdx)];
    }
    ui.prevLightCount = cachedScene.punctualLights.size();
    ui.prevLightSceneName = cachedScene.sceneName;
    return skipFbTrack;
}

void AdvanceAnimationPlayback(const SceneInfo& cachedScene, const TelemetryData& rep,
                              ProgressiveRenderSession::Clock::time_point now, PreviewUiState& ui,
                              UiFrameMutations& mut, bool* isInteractingNow) {
    if (!cachedScene.hasAnimation || !ui.animPlayback.playing) return;
    if (!ui.pauseRender) {
        *isInteractingNow = true;
    }
    const bool animFrameReady = !rep.isBusyLoading && !ui.pauseRender &&
                                ((rep.completedAnimFrameGen >= ui.inflightAnimFrameGen &&
                                  (ui.inflightAnimFrameGen == 0u || rep.completedSpp >= 1u)) ||
                                 (ui.inflightAnimFrameGen > rep.completedAnimFrameGen &&
                                  (now - ui.animCmdSentTime) >= std::chrono::seconds(2)));
    if (!animFrameReady) return;
    const float stepDt =
        std::clamp(std::chrono::duration<float>(now - ui.lastAnimStepTime).count(), 0.0f, 0.25f);
    ui.lastAnimStepTime = now;
    if (ui.animPlayback.Advance(stepDt, cachedScene.animDuration)) {
        PushAnimCommand(ui, mut, now);
    }
}

void CommitFrameControlState(SharedControlState& ctrl, const OrbitCameraController& camCtrl,
                             const PreviewUiState& ui, UiFrameMutations& mut, uint32_t filmW,
                             uint32_t filmH, bool resized, bool syncedInitialSettings,
                             bool isInteractingNow,
                             ProgressiveRenderSession::Clock::time_point now) {
    {
        const bool interactingAny = isInteractingNow || mut.sliderInteracting;
        std::lock_guard<std::mutex> lock(ctrl.mtx);
        if (resized) {
            ctrl.width = filmW;
            ctrl.height = filmH;
            ++ctrl.resizeGen;
        }
        if (mut.camChanged) {
            ctrl.camera = camCtrl.Current();
            ++ctrl.camGen;
        }
        if (mut.resetChanged) {
            ++ctrl.renderResetGen;
        }
        if (mut.displayChanged) {
            ++ctrl.displayGen;
        }
        if (mut.envChanged) {
            ctrl.envIntensity = ui.envIntensity;
            ctrl.envRotDeg = ui.envRotDeg;
            ++ctrl.envGen;
        }
        if (syncedInitialSettings) {
            ctrl.settings = ui.settings;
        }
        ctrl.enableDenoise = ui.enableDenoise;
        ctrl.pauseRender = ui.pauseRender;
        ctrl.dynamicInteractive = ui.dynamicInteractive;
        ctrl.targetSliceMs = ui.targetSliceMs;
        ctrl.interactiveMaxDepth = ui.interactiveMaxDepth;
        ctrl.minInteractiveScale = ui.minInteractiveScale;
        ctrl.exrOptions = ui.exrOptions;
        ctrl.png16 = ui.png16;
        ctrl.jpegQuality = ui.jpegQuality;
        ctrl.interacting = interactingAny;
        if (interactingAny || mut.camChanged || mut.sliderInteracting) {
            ctrl.lastInteractTime = now;
        }
        for (RenderCommand& c : mut.pendingCmds) {
            PushCoalescedCommand(&ctrl.commands, std::move(c));
        }
    }
    ctrl.cv.notify_all();
}

} // namespace

int RunInteractivePreview(const LaunchOptions& opts) {
    uint32_t width = opts.width.value_or(1280u);
    uint32_t height = opts.height.value_or(720u);
    PreviewWindowGuard guiGuard;
    if (!glfwInit()) {
        std::fprintf(stderr, "Failed to initialize GLFW\n");
        return 1;
    }
    guiGuard.glfwInitialized = true;

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(static_cast<int>(width), static_cast<int>(height),
                                          "Momonga - CUDA Wavefront Path Tracer", nullptr, nullptr);
    if (window == nullptr) {
        std::fprintf(stderr, "Failed to create GLFW window\n");
        return 1;
    }
    guiGuard.window = window;
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    guiGuard.imguiContext = true;
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    guiGuard.imguiGlfw = true;
    ImGui_ImplOpenGL3_Init("#version 330 core");
    guiGuard.imguiGl3 = true;

    GlCudaViewport viewport;
    if (!viewport.InitQuad()) {
        std::fprintf(stderr, "Failed to initialize OpenGL viewport quad shaders\n");
        viewport.Destroy();
        return 1;
    }
    viewport.Resize(width, height);

    std::vector<std::string> droppedFiles;
    glfwSetWindowUserPointer(window, &droppedFiles);
    glfwSetDropCallback(window, [](GLFWwindow* win, int count, const char** paths) {
        auto* list = static_cast<std::vector<std::string>*>(glfwGetWindowUserPointer(win));
        if (list == nullptr || paths == nullptr) return;
        for (int i = 0; i < count; ++i) {
            if (paths[i] != nullptr && paths[i][0] != '\0') {
                list->emplace_back(paths[i]);
            }
        }
    });

    cudaStream_t displayStream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&displayStream, cudaStreamNonBlocking));

    DisplayExchange displayExchange;
    displayExchange.Init();

    cudaDeviceProp devProp{};
    CUDA_CHECK(cudaGetDeviceProperties(&devProp, 0));

    SharedControlState ctrl;
    ctrl.width = width;
    ctrl.height = height;
    ctrl.settings = ResolveInitialRenderSettings(opts);
    ctrl.enableDenoise = opts.enableDenoise;
    ctrl.envIntensity = opts.lighting.envIntensity.value_or(1.0f);
    ctrl.envRotDeg = opts.lighting.envRotDeg.value_or(0.0f);
    ctrl.exrOptions = opts.exrOptions;
    ctrl.png16 = opts.png16;
    ctrl.jpegQuality = opts.jpegQuality;
    ctrl.lastInteractTime = ProgressiveRenderSession::Clock::now() - std::chrono::seconds(2);

    SharedTelemetry telem;
    SharedSceneInfo sceneInfo;
    SharedPixelProbe pixelProbe;

    std::thread renderThread(RenderWorkerMain, std::cref(opts), std::ref(ctrl), std::ref(telem),
                             std::ref(sceneInfo), std::ref(displayExchange), std::ref(pixelProbe));

    OrbitCameraController camCtrl;
    PreviewUiState ui;
    ui.InitializeFrom(opts, ctrl.settings, width, height);
    SceneInfo cachedScene;
    uint64_t seenSceneRevision = 0;
    uint64_t seenAfReplyGen = 0;
    uint64_t seenInspectReplyGen = 0;
    bool syncedInitialSettings = false;
    auto prevFrameTime = ProgressiveRenderSession::Clock::now();

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        const auto now = ProgressiveRenderSession::Clock::now();
        const float dt =
            std::clamp(std::chrono::duration<float>(now - prevFrameTime).count(), 0.0f, 0.1f);
        prevFrameTime = now;

        bool skipFbTrackThisFrame = false;
        if (sceneInfo.PollIfChanged(&seenSceneRevision, &cachedScene)) {
            skipFbTrackThisFrame = SyncSceneInfoToUi(opts, cachedScene, window, viewport, camCtrl,
                                                     ui, &width, &height, &syncedInitialSettings);
        }

        int rawFbW = 0;
        int rawFbH = 0;
        glfwGetFramebufferSize(window, &rawFbW, &rawFbH);
        const uint32_t fbW = (rawFbW > 0) ? static_cast<uint32_t>(rawFbW) : 0u;
        const uint32_t fbH = (rawFbH > 0) ? static_cast<uint32_t>(rawFbH) : 0u;

        if (!skipFbTrackThisFrame && ui.aspectLockMode == AspectLockMode::kFree && fbW > 0u &&
            fbH > 0u) {
            ui.filmWidth = fbW;
            ui.filmHeight = fbH;
            ui.filmWidthEdit = static_cast<int>(fbW);
            ui.filmHeightEdit = static_cast<int>(fbH);
        }

        bool resized = false;
        if (ui.filmWidth > 0u && ui.filmHeight > 0u &&
            (ui.filmWidth != width || ui.filmHeight != height)) {
            width = ui.filmWidth;
            height = ui.filmHeight;
            viewport.Resize(width, height);
            resized = true;
        }
        const uint32_t filmW = width;
        const uint32_t filmH = height;
        const ViewportRect glRect = ComputeFittedViewportRect(
            fbW, fbH, filmW, filmH, ui.aspectLockMode != AspectLockMode::kFree);

        ConsumeDisplayFrameToViewport(displayExchange, viewport, filmW, filmH, displayStream);

        if (fbW > 0u && fbH > 0u) {
            glViewport(0, 0, static_cast<GLsizei>(fbW), static_cast<GLsizei>(fbH));
            glClearColor(0.08f, 0.08f, 0.09f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            if (glRect.w > 0 && glRect.h > 0) {
                glViewport(glRect.x, glRect.y, glRect.w, glRect.h);
                viewport.Draw();
            }
            glViewport(0, 0, static_cast<GLsizei>(fbW), static_cast<GLsizei>(fbH));
        }

        const TelemetryData rep = telem.Snapshot();

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        ImGuiIO& io = ImGui::GetIO();
        UiFrameMutations mut;
        bool isInteractingNow = false;

        ProcessDroppedFiles(droppedFiles, window, camCtrl, ui, mut);
        AdvanceAnimationPlayback(cachedScene, rep, now, ui, mut, &isInteractingNow);

        PixelProbeReply afReply{};
        if (pixelProbe.PollReply(true, &seenAfReplyGen, &afReply)) {
            ui.pickFocusMode = false;
            ApplyAutofocusFromProbe(afReply.probe, camCtrl, ui, mut);
        }
        PixelProbeReply inspectReply{};
        if (pixelProbe.PollReply(false, &seenInspectReplyGen, &inspectReply)) {
            ui.inspectedProbe = inspectReply.probe;
        }

        HandleViewportInput(window, io, camCtrl, ui, pixelProbe, dt, fbW, fbH, glRect, filmW, filmH,
                            mut, &isInteractingNow);

        DrawControlPanels(devProp, io, fbW, fbH, filmW, filmH, rep, cachedScene, camCtrl, ui, mut);
        DrawViewportOverlays(fbW, fbH, glRect, filmW, filmH, io, ui);

        CommitFrameControlState(ctrl, camCtrl, ui, mut, filmW, filmH, resized,
                                syncedInitialSettings, isInteractingNow, now);

        ImGui::Render();
        if (fbW > 0u && fbH > 0u) {
            glViewport(0, 0, static_cast<GLsizei>(fbW), static_cast<GLsizei>(fbH));
        }
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }

    {
        std::lock_guard<std::mutex> lock(ctrl.mtx);
        ctrl.shutdown = true;
    }
    ctrl.cv.notify_all();
    renderThread.join();

    CUDA_CHECK(cudaStreamSynchronize(displayStream));
    displayExchange.Destroy();
    CUDA_CHECK(cudaStreamDestroy(displayStream));

    viewport.Destroy();
    return 0;
}

} // namespace pbrt
