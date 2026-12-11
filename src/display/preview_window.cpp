#include "display/preview_window.hpp"

#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "denoise/oidn_denoiser.hpp"
#include "display/image_io.hpp"
#include "gpu/wavefront_integrator.hpp"
#include "lights/env_map.hpp"
#include "scene/scene_loader.hpp"

#include <windows.h>

#include <GLFW/glfw3.h>
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace pbrt {

namespace {

// Minimal GL 3.3 constants and function pointers loaded via glfwGetProcAddress
constexpr GLenum kGlArrayBuffer = 0x8892;
constexpr GLenum kGlElementArrayBuffer = 0x8893;
constexpr GLenum kGlPixelUnpackBuffer = 0x88EC;
constexpr GLenum kGlStaticDraw = 0x88E4;
constexpr GLenum kGlDynamicDraw = 0x88E8;
constexpr GLenum kGlFragmentShader = 0x8B30;
constexpr GLenum kGlVertexShader = 0x8B31;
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
    void(APIENTRY* DeleteShader)(GLuint) = nullptr;
    GLuint(APIENTRY* CreateProgram)() = nullptr;
    void(APIENTRY* AttachShader)(GLuint, GLuint) = nullptr;
    void(APIENTRY* LinkProgram)(GLuint) = nullptr;
    void(APIENTRY* UseProgram)(GLuint) = nullptr;
    void(APIENTRY* DeleteProgram)(GLuint) = nullptr;
    GLint(APIENTRY* GetUniformLocation)(GLuint, const char*) = nullptr;
    void(APIENTRY* Uniform1i)(GLint, GLint) = nullptr;
    void(APIENTRY* ActiveTexture)(GLenum) = nullptr;

    void Load() {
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
        DeleteShader = reinterpret_cast<decltype(DeleteShader)>(get("glDeleteShader"));
        CreateProgram = reinterpret_cast<decltype(CreateProgram)>(get("glCreateProgram"));
        AttachShader = reinterpret_cast<decltype(AttachShader)>(get("glAttachShader"));
        LinkProgram = reinterpret_cast<decltype(LinkProgram)>(get("glLinkProgram"));
        UseProgram = reinterpret_cast<decltype(UseProgram)>(get("glUseProgram"));
        DeleteProgram = reinterpret_cast<decltype(DeleteProgram)>(get("glDeleteProgram"));
        GetUniformLocation =
            reinterpret_cast<decltype(GetUniformLocation)>(get("glGetUniformLocation"));
        Uniform1i = reinterpret_cast<decltype(Uniform1i)>(get("glUniform1i"));
        ActiveTexture = reinterpret_cast<decltype(ActiveTexture)>(get("glActiveTexture"));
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
    gl.ShaderSource(s, 1, &src, nullptr);
    gl.CompileShader(s);
    return s;
}

GLuint CreateQuadProgram(const GlApi& gl) {
    GLuint vs = CompileShader(gl, kGlVertexShader, kVertSrc);
    GLuint fs = CompileShader(gl, kGlFragmentShader, kFragSrc);
    GLuint prog = gl.CreateProgram();
    gl.AttachShader(prog, vs);
    gl.AttachShader(prog, fs);
    gl.LinkProgram(prog);
    gl.DeleteShader(vs);
    gl.DeleteShader(fs);
    return prog;
}

struct OrbitCameraController {
    CameraParams base;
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

    void Reset(const CameraParams& cam) {
        base = cam;
        modified = false;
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
        float cp = cosf(pitch);
        Vec3f offset = basisX * (sinf(yaw) * cp) + upAxis * sinf(pitch) + basisZ * (cosf(yaw) * cp);
        CameraParams c = base;
        c.lookAt = target;
        c.position = target + offset * distance;
        c.up = upAxis;
        c.vfovDeg = vfovDeg;
        c.lensRadius = lensRadius;
        c.focalDistance = focalDistance;
        c.hasEndPose = false;
        return c;
    }
};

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

    void InitQuad() {
        gl.Load();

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
        uTexLoc = gl.GetUniformLocation(prog, "uTex");
        glGenTextures(1, &tex);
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
        if (pbo != 0) gl.DeleteBuffers(1, &pbo);
        if (tex != 0) glDeleteTextures(1, &tex);
        if (vao != 0) gl.DeleteVertexArrays(1, &vao);
        if (vbo != 0) gl.DeleteBuffers(1, &vbo);
        if (ebo != 0) gl.DeleteBuffers(1, &ebo);
        if (prog != 0) gl.DeleteProgram(prog);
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

    bool TryConsumeToViewport(GlCudaViewport& viewport, uint32_t expectedW, uint32_t expectedH,
                              cudaStream_t displayStream) {
        int slot = -1;
        uint64_t seq = 0;
        {
            std::lock_guard<std::mutex> lock(mtx);
            if (latestSlot < 0 || latestSeq == consumedSeq) {
                return false;
            }
            slot = latestSlot;
            if (stagingW[slot] != expectedW || stagingH[slot] != expectedH) {
                return false;
            }
            cudaError_t q = cudaEventQuery(stagingReady[slot]);
            if (q == cudaErrorNotReady) {
                return false;
            }
            if (q != cudaSuccess) {
                CUDA_CHECK(q);
            }
            readingSlot = slot;
            seq = latestSeq;
        }

        uchar4* pboPtr = viewport.MapPBO(displayStream);
        const size_t bytes = static_cast<size_t>(expectedW) * expectedH * sizeof(uchar4);
        const uchar4* srcPtr = stagingRgba[slot].Data();
        CUDA_CHECK(cudaMemcpyAsync(pboPtr, srcPtr, bytes, cudaMemcpyDeviceToDevice, displayStream));
        viewport.UnmapAndUpload(displayStream);

        {
            std::lock_guard<std::mutex> lock(mtx);
            consumedSeq = seq;
            readingSlot = -1;
        }
        cv.notify_all();
        return true;
    }
};

enum class RenderCommandType : uint8_t {
    kLoadBuiltin,
    kLoadFile,
    kAppendFile,
    kLoadEnv,
    kSwitchBackend,
    kSwitchDenoiser,
    kSetAnimTime,
    kApplySubdivDisplace,
    kSavePng,
    kSaveExr,
};

struct RenderCommand {
    RenderCommandType type = RenderCommandType::kLoadBuiltin;
    BuiltinSceneId builtinId = BuiltinSceneId::kCornell;
    RayTraceBackend backend = RayTraceBackend::kAuto;
    DenoiserBackendPref denoiserPref = DenoiserBackendPref::kAuto;
    std::string path;
    std::string envPath;
    uint32_t maxTexRes = 0;
    bool useBvhCache = false;
    float animTime = 0.0f;
    int animClipIdx = -1;
    int skinningMode = -1;
    SceneGeometryCliOverrides geometryOverrides;
};

struct SharedControlState {
    std::mutex mtx;
    std::condition_variable cv;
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

    std::deque<RenderCommand> commands;
};

struct ControlSnapshot {
    bool shutdown = false;
    CameraParams camera;
    uint64_t camGen = 0;
    RenderSettings settings;
    uint64_t renderResetGen = 0;
    uint64_t displayGen = 0;
    float envIntensity = 1.0f;
    float envRotDeg = 0.0f;
    uint64_t envGen = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t resizeGen = 0;
    bool interacting = false;
    std::chrono::steady_clock::time_point lastInteractTime;
    bool pauseRender = false;
    bool enableDenoise = false;
    bool dynamicInteractive = true;
    float targetSliceMs = 20.0f;
    int interactiveMaxDepth = 3;
    float minInteractiveScale = 0.25f;
    bool hasCommands = false;
};

ControlSnapshot ReadControlSnapshot(SharedControlState& ctrl) {
    std::lock_guard<std::mutex> lock(ctrl.mtx);
    ControlSnapshot s;
    s.shutdown = ctrl.shutdown;
    s.camera = ctrl.camera;
    s.camGen = ctrl.camGen;
    s.settings = ctrl.settings;
    s.renderResetGen = ctrl.renderResetGen;
    s.displayGen = ctrl.displayGen;
    s.envIntensity = ctrl.envIntensity;
    s.envRotDeg = ctrl.envRotDeg;
    s.envGen = ctrl.envGen;
    s.width = ctrl.width;
    s.height = ctrl.height;
    s.resizeGen = ctrl.resizeGen;
    s.interacting = ctrl.interacting;
    s.lastInteractTime = ctrl.lastInteractTime;
    s.pauseRender = ctrl.pauseRender;
    s.enableDenoise = ctrl.enableDenoise;
    s.dynamicInteractive = ctrl.dynamicInteractive;
    s.targetSliceMs = ctrl.targetSliceMs;
    s.interactiveMaxDepth = ctrl.interactiveMaxDepth;
    s.minInteractiveScale = ctrl.minInteractiveScale;
    s.hasCommands = !ctrl.commands.empty();
    return s;
}

struct TelemetrySnapshot {
    std::mutex mtx;
    uint32_t completedSpp = 0;
    uint32_t activeWidth = 0;
    uint32_t activeHeight = 0;
    uint32_t activeTileIdx = 0;
    uint32_t activeTileCount = 1;
    int activeBounce = 0;
    int maxBounce = 0;
    std::string modeLabel = "Loading";
    float lastSliceMs = 0.0f;
    float estFullResMs = 0.0f;
    float mraysPerSec = 0.0f;
    std::string denoiseBackend = "None";
    float denoiseMs = 0.0f;
    bool hasDenoised = false;
    bool isBusyLoading = true;
    uint32_t convergedPixels = 0u;
    uint32_t totalPixels = 0u;
    bool allConverged = false;
    std::string exportMsg;
    uint64_t exportMsgGen = 0;
};

struct SceneInfoSnapshot {
    std::mutex mtx;
    uint64_t sceneRevision = 0;
    bool resetCameraOnRevision = true;
    std::string sceneName;
    BVHStats bvhStats{};
    bool isTwoLevel = false;
    uint32_t instanceCount = 0;
    uint32_t uniqueTriCount = 0;
    uint32_t lightCount = 0;
    uint32_t punctualLightCount = 0;
    uint32_t textureCount = 0;
    size_t textureVramBytes = 0;
    bool hasEnvMap = false;
    bool enableSky = false;
    std::vector<NamedCamera> cameras;
    CameraParams defaultCamera;
    int preferredCamIdx = 0;
    bool loadedFromCache = false;
    bool usingOptix = false;
    bool hasAnimation = false;
    float animDuration = 0.0f;
    std::vector<std::string> animClipNames;
    int activeAnimClip = 0;
    int skinningMode = 0;
    std::string backendName = "CWBVH8";
    float envIntensity = 1.0f;
    float envRotDeg = 0.0f;
    std::string envMapPath;
};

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

std::vector<RenderTile> BuildCenterOutTiles(uint32_t width, uint32_t height, uint32_t tileW,
                                            uint32_t tileH) {
    std::vector<RenderTile> tiles;
    if (width == 0u || height == 0u || tileW == 0u || tileH == 0u) return tiles;

    for (uint32_t y = 0u; y < height; y += tileH) {
        uint32_t h = std::min(tileH, height - y);
        for (uint32_t x = 0u; x < width; x += tileW) {
            uint32_t w = std::min(tileW, width - x);
            tiles.push_back(RenderTile{x, y, w, h});
        }
    }

    float cxImg = static_cast<float>(width) * 0.5f;
    float cyImg = static_cast<float>(height) * 0.5f;
    std::sort(tiles.begin(), tiles.end(), [cxImg, cyImg](const RenderTile& a, const RenderTile& b) {
        float ax = static_cast<float>(a.x) + static_cast<float>(a.w) * 0.5f - cxImg;
        float ay = static_cast<float>(a.y) + static_cast<float>(a.h) * 0.5f - cyImg;
        float bx = static_cast<float>(b.x) + static_cast<float>(b.w) * 0.5f - cxImg;
        float by = static_cast<float>(b.y) + static_cast<float>(b.h) * 0.5f - cyImg;
        return (ax * ax + ay * ay) < (bx * bx + by * by);
    });
    return tiles;
}

uint32_t AlignEvenClamp(uint32_t v, uint32_t minVal, uint32_t maxVal) {
    uint32_t clamped = std::clamp(v, minVal, maxVal);
    if (clamped > 2u && (clamped & 1u) != 0u && clamped - 1u >= minVal) {
        clamped -= 1u;
    }
    return clamped;
}

void PublishSceneInfo(SceneInfoSnapshot& dst, const SceneData& sd, const SceneResource& res,
                      const CameraParams& defaultCam, int preferredCamIdx, bool resetCamera) {
    std::lock_guard<std::mutex> lock(dst.mtx);
    ++dst.sceneRevision;
    dst.resetCameraOnRevision = resetCamera;
    dst.sceneName = sd.name;
    dst.bvhStats = res.GetBVHStats();
    dst.isTwoLevel = res.IsTwoLevel();
    dst.instanceCount = res.InstanceCount();
    dst.uniqueTriCount = res.UniqueTriCount();
    dst.lightCount = res.LightCount();
    dst.punctualLightCount = res.PunctualLightCount();
    dst.textureCount = res.TextureCount();
    dst.textureVramBytes = res.TextureVramBytes();
    dst.hasEnvMap = res.HasEnvMap();
    dst.enableSky = sd.enableSky;
    dst.cameras = sd.cameras;
    dst.defaultCamera = defaultCam;
    dst.preferredCamIdx = preferredCamIdx;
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
    dst.skinningMode = (sd.animation.skinningMode == SkinningMode::kDualQuaternion) ? 1 : 0;
    dst.animDuration =
        (!sd.animation.clips.empty()) ? sd.animation.clips[clampedClip].duration : 2.0f;
    dst.backendName = res.BackendName();
    dst.envIntensity = sd.envIntensity;
    dst.envRotDeg = sd.envRotationDeg;
    dst.envMapPath = sd.envMapPath;
}

void SetTelemetryMessage(TelemetrySnapshot& telem, const std::string& msg) {
    std::lock_guard<std::mutex> lock(telem.mtx);
    telem.exportMsg = msg;
    ++telem.exportMsgGen;
}

void RenderWorkerMain(const LaunchOptions& opts, SharedControlState& ctrl, TelemetrySnapshot& telem,
                      SceneInfoSnapshot& sceneInfo, DisplayExchange& displayExchange) {
    CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t renderStream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&renderStream, cudaStreamNonBlocking));

    BuiltinSceneId currentBuiltinId = opts.initialScene;
    SceneData sceneData;
    SceneData baseSceneData;
    bool hasBaseScene = false;
    if (!opts.sceneFiles.empty() && LoadScenesFromFiles(opts.sceneFiles, &sceneData)) {
        // Loaded external file(s)
    } else {
        sceneData = CreateBuiltinScene(currentBuiltinId);
    }
    (void)ApplyLightingOverrides(opts.lighting, &sceneData);
    ApplySceneAnimationOverrides(&sceneData, opts.geometryOverrides);
    CaptureSceneAnimationMotion(&sceneData, opts.animTime, opts.camera.shutterTime,
                                opts.camera.shutterOpen, opts.camera.shutterClose,
                                opts.camera.hasShutterOpen, opts.camera.hasShutterClose,
                                opts.camera.motionSteps);

    int initCamIdx = 0;
    CameraParams initCam = sceneData.defaultCamera;
    if (opts.camera.cameraIdx >= 0 &&
        static_cast<size_t>(opts.camera.cameraIdx) < sceneData.cameras.size()) {
        initCamIdx = opts.camera.cameraIdx;
        initCam = sceneData.cameras[opts.camera.cameraIdx].params;
    }
    ApplyCameraCliOverrides(opts.camera, &initCam);
    sceneData.defaultCamera = initCam;
    baseSceneData = sceneData;
    hasBaseScene = true;
    if (opts.geometryOverrides.subdivLevels > 0u || opts.geometryOverrides.adaptiveSubdiv ||
        !opts.geometryOverrides.displacementMap.empty()) {
        (void)ApplySceneGeometryOverrides(&sceneData, opts.geometryOverrides, opts.height);
    }

    RayTraceBackend activeBackend = opts.backend;
    const bool useGpuLbvh = (opts.geometryOverrides.bvhBuilder == "lbvh");
    SceneResource sceneRes;
    sceneRes.Build(sceneData, opts.maxTexRes, opts.bvhCachePath, activeBackend, useGpuLbvh);

    {
        std::lock_guard<std::mutex> lock(ctrl.mtx);
        ctrl.camera = initCam;
        ctrl.envIntensity = sceneData.envIntensity;
        ctrl.envRotDeg = sceneData.envRotationDeg;
        ++ctrl.camGen;
    }
    PublishSceneInfo(sceneInfo, sceneData, sceneRes, initCam, initCamIdx, true);

    ControlSnapshot snap = ReadControlSnapshot(ctrl);
    uint32_t fullW = snap.width;
    uint32_t fullH = snap.height;

    WavefrontIntegrator integrator;
    integrator.Initialize(fullW, fullH);
    integrator.SetStream(renderStream);

    OidnDenoiser denoiser(opts.denoiserPref);
    {
        std::lock_guard<std::mutex> lock(telem.mtx);
        telem.denoiseBackend = denoiser.BackendName();
        telem.isBusyLoading = false;
        telem.modeLabel = "Starting";
    }

    DeviceBuffer<uchar4> resolvedRgba(static_cast<size_t>(fullW) * fullH);
    resolvedRgba.ZeroAsync(renderStream);

    constexpr float kScaleLadder[] = {1.0f, 0.75f, 0.5f, 0.375f, 0.25f, 0.1875f, 0.125f};
    constexpr int kNumScales = static_cast<int>(sizeof(kScaleLadder) / sizeof(kScaleLadder[0]));
    constexpr auto kSettleDelay = std::chrono::milliseconds(150);
    constexpr auto kDenoiseSettleDelay = std::chrono::milliseconds(250);

    int scaleIdx = 2;
    int fastInteractiveStreak = 0;
    float emaFullResMs = 0.0f;
    bool hasFullResTiming = false;
    float emaBounceMs = 0.0f;
    bool hasBounceTiming = false;
    float emaInterMs = 0.0f;
    bool hasInterTiming = false;

    bool inInteractiveMode = false;
    uint32_t activeW = fullW;
    uint32_t activeH = fullH;
    uint32_t completedSpp = 0;
    bool hasDenoised = false;
    bool hasTemporalDenoise = false;
    uint32_t lastDenoisedSpp = 0;
    auto lastDenoiseTime = std::chrono::steady_clock::now();
    auto lastPublishTime = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    bool filmDirtyForResolve = false;
    bool hasPendingTilePublish = false;

    int currentDepth = 0;
    float sampleGpuMsAccum = 0.0f;
    uint64_t sampleRaysAccum = 0ull;

    std::vector<RenderTile> tilePlan;
    uint32_t currentTileIdx = 0;
    int tileDepth = 0;
    std::vector<RenderTile> interactiveTiles;
    uint32_t interactiveTileIdx = 0;

    uint64_t seenCamGen = 0;
    uint64_t seenResetGen = 0;
    uint64_t seenDisplayGen = snap.displayGen;
    uint64_t seenEnvGen = snap.envGen;
    uint64_t seenResizeGen = snap.resizeGen;
    bool prevEnableDenoise = snap.enableDenoise;

    auto resetProgressiveState = [&]() {
        completedSpp = 0u;
        hasDenoised = false;
        hasTemporalDenoise = false;
        denoiser.ResetTemporalHistory();
        lastDenoisedSpp = 0u;
        filmDirtyForResolve = false;
        hasPendingTilePublish = false;
        currentDepth = 0;
        sampleGpuMsAccum = 0.0f;
        sampleRaysAccum = 0ull;
        tilePlan.clear();
        currentTileIdx = 0u;
        tileDepth = 0;
        interactiveTiles.clear();
        interactiveTileIdx = 0u;
        inInteractiveMode = false;
    };

    while (true) {
        // 1. Drain any pending commands (load scene, save image, etc.)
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
            if (cmd.type == RenderCommandType::kLoadBuiltin ||
                cmd.type == RenderCommandType::kLoadFile ||
                cmd.type == RenderCommandType::kAppendFile ||
                cmd.type == RenderCommandType::kLoadEnv ||
                cmd.type == RenderCommandType::kSwitchBackend ||
                cmd.type == RenderCommandType::kApplySubdivDisplace) {
                {
                    std::lock_guard<std::mutex> lock(telem.mtx);
                    telem.isBusyLoading = true;
                    telem.modeLabel = "Loading...";
                }
                CUDA_CHECK(cudaStreamSynchronize(renderStream));

                if (cmd.type == RenderCommandType::kLoadBuiltin) {
                    currentBuiltinId = cmd.builtinId;
                    sceneData = CreateBuiltinScene(currentBuiltinId);
                    sceneData.envIntensity = snap.envIntensity;
                    sceneData.envRotationDeg = snap.envRotDeg;
                    baseSceneData = sceneData;
                    hasBaseScene = true;
                    sceneRes.Build(sceneData, cmd.maxTexRes, std::string(), activeBackend,
                                   useGpuLbvh);
                    {
                        std::lock_guard<std::mutex> lock(ctrl.mtx);
                        ctrl.camera = sceneData.defaultCamera;
                        seenCamGen = ++ctrl.camGen;
                    }
                    PublishSceneInfo(sceneInfo, sceneData, sceneRes, sceneData.defaultCamera, 0,
                                     true);
                    hasFullResTiming = false;
                    emaFullResMs = 0.0f;
                    hasBounceTiming = false;
                    emaBounceMs = 0.0f;
                    hasInterTiming = false;
                    emaInterMs = 0.0f;
                    resetProgressiveState();
                    activeW = fullW;
                    activeH = fullH;
                    integrator.SetActiveResolution(fullW, fullH);
                    integrator.ClearRestirHistory();
                    integrator.ResetFilmAsync();
                    resolvedRgba.ZeroAsync(renderStream);
                    displayExchange.PublishFrame(resolvedRgba, fullW, fullH, renderStream);
                } else if (cmd.type == RenderCommandType::kLoadFile) {
                    SceneData loaded;
                    if (LoadSceneFromFile(cmd.path, &loaded)) {
                        sceneData = std::move(loaded);
                        if (sceneData.envMap.rgbaFloat.empty() && !cmd.envPath.empty()) {
                            if (LoadEnvMapFromFile(cmd.envPath, &sceneData.envMap)) {
                                sceneData.envMapPath = cmd.envPath;
                            }
                        }
                        sceneData.envIntensity = snap.envIntensity;
                        sceneData.envRotationDeg = snap.envRotDeg;
                        baseSceneData = sceneData;
                        hasBaseScene = true;
                        std::string cachePath =
                            cmd.useBvhCache ? (cmd.path + ".bvhcache") : std::string();
                        sceneRes.Build(sceneData, cmd.maxTexRes, cachePath, activeBackend,
                                       useGpuLbvh);
                        {
                            std::lock_guard<std::mutex> lock(ctrl.mtx);
                            ctrl.camera = sceneData.defaultCamera;
                            seenCamGen = ++ctrl.camGen;
                        }
                        PublishSceneInfo(sceneInfo, sceneData, sceneRes, sceneData.defaultCamera, 0,
                                         true);
                        hasFullResTiming = false;
                        emaFullResMs = 0.0f;
                        hasBounceTiming = false;
                        emaBounceMs = 0.0f;
                        hasInterTiming = false;
                        emaInterMs = 0.0f;
                        resetProgressiveState();
                        activeW = fullW;
                        activeH = fullH;
                        integrator.SetActiveResolution(fullW, fullH);
                        integrator.ClearRestirHistory();
                        integrator.ResetFilmAsync();
                        resolvedRgba.ZeroAsync(renderStream);
                        displayExchange.PublishFrame(resolvedRgba, fullW, fullH, renderStream);
                        SetTelemetryMessage(telem, "Loaded " + sceneData.name);
                    } else {
                        SetTelemetryMessage(telem, "Failed to load scene");
                    }
                } else if (cmd.type == RenderCommandType::kAppendFile) {
                    if (AppendSceneFromFile(cmd.path, &sceneData)) {
                        sceneData.envIntensity = snap.envIntensity;
                        sceneData.envRotationDeg = snap.envRotDeg;
                        baseSceneData = sceneData;
                        hasBaseScene = true;
                        sceneRes.Build(sceneData, cmd.maxTexRes, std::string(), activeBackend,
                                       useGpuLbvh);
                        PublishSceneInfo(sceneInfo, sceneData, sceneRes, sceneData.defaultCamera, 0,
                                         false);
                        hasFullResTiming = false;
                        emaFullResMs = 0.0f;
                        hasBounceTiming = false;
                        emaBounceMs = 0.0f;
                        hasInterTiming = false;
                        emaInterMs = 0.0f;
                        resetProgressiveState();
                        activeW = fullW;
                        activeH = fullH;
                        integrator.SetActiveResolution(fullW, fullH);
                        integrator.ClearRestirHistory();
                        integrator.ResetFilmAsync();
                        SetTelemetryMessage(telem, "Appended " + cmd.path);
                    } else {
                        SetTelemetryMessage(telem, "Failed to append scene");
                    }
                } else if (cmd.type == RenderCommandType::kLoadEnv) {
                    HostEnvMap em;
                    if (LoadEnvMapFromFile(cmd.path, &em)) {
                        sceneData.envMap = std::move(em);
                        sceneData.envMapPath = cmd.path;
                        sceneRes.SetEnvMap(sceneData.envMap, snap.envIntensity, snap.envRotDeg);
                        PublishSceneInfo(sceneInfo, sceneData, sceneRes, sceneData.defaultCamera, 0,
                                         false);
                        resetProgressiveState();
                        activeW = fullW;
                        activeH = fullH;
                        integrator.SetActiveResolution(fullW, fullH);
                        integrator.ClearRestirHistory();
                        integrator.ResetFilmAsync();
                        SetTelemetryMessage(telem, "Loaded HDR env");
                    } else {
                        SetTelemetryMessage(telem, "Failed to load env map");
                    }
                } else if (cmd.type == RenderCommandType::kSwitchBackend) {
                    activeBackend = cmd.backend;
                    std::string cachePath =
                        (cmd.useBvhCache && !cmd.path.empty()) ? (cmd.path + ".bvhcache") : "";
                    sceneRes.RebuildAccel(sceneData, cachePath, activeBackend, useGpuLbvh);
                    PublishSceneInfo(sceneInfo, sceneData, sceneRes, sceneData.defaultCamera, 0,
                                     false);
                    hasFullResTiming = false;
                    emaFullResMs = 0.0f;
                    hasBounceTiming = false;
                    emaBounceMs = 0.0f;
                    hasInterTiming = false;
                    emaInterMs = 0.0f;
                    resetProgressiveState();
                    activeW = fullW;
                    activeH = fullH;
                    integrator.SetActiveResolution(fullW, fullH);
                    integrator.ClearRestirHistory();
                    integrator.ResetFilmAsync();
                    SetTelemetryMessage(telem, std::string("Backend: ") + sceneRes.BackendName());
                } else if (cmd.type == RenderCommandType::kApplySubdivDisplace) {
                    if (!hasBaseScene) {
                        baseSceneData = sceneData;
                        hasBaseScene = true;
                    }
                    SceneData workScene = baseSceneData;
                    workScene.defaultCamera = snap.camera;
                    workScene.envIntensity = snap.envIntensity;
                    workScene.envRotationDeg = snap.envRotDeg;
                    if (ApplySceneGeometryOverrides(&workScene, cmd.geometryOverrides, fullH)) {
                        sceneData = std::move(workScene);
                        sceneRes.Build(sceneData, cmd.maxTexRes, std::string(), activeBackend,
                                       useGpuLbvh);
                        PublishSceneInfo(sceneInfo, sceneData, sceneRes, sceneData.defaultCamera, 0,
                                         false);
                        hasFullResTiming = false;
                        emaFullResMs = 0.0f;
                        hasBounceTiming = false;
                        emaBounceMs = 0.0f;
                        hasInterTiming = false;
                        emaInterMs = 0.0f;
                        resetProgressiveState();
                        activeW = fullW;
                        activeH = fullH;
                        integrator.SetActiveResolution(fullW, fullH);
                        integrator.ClearRestirHistory();
                        integrator.ResetFilmAsync();
                        SetTelemetryMessage(telem, "Applied subdiv/displace (" +
                                                       std::to_string(sceneData.mesh.geom.size()) +
                                                       " tris)");
                    } else {
                        SetTelemetryMessage(telem, "Subdiv/displace failed");
                    }
                }

                {
                    std::lock_guard<std::mutex> lock(telem.mtx);
                    telem.isBusyLoading = false;
                }
            } else if (cmd.type == RenderCommandType::kSwitchDenoiser) {
                CUDA_CHECK(cudaStreamSynchronize(renderStream));
                denoiser.SetPreference(cmd.denoiserPref);
                hasDenoised = false;
                hasTemporalDenoise = false;
                denoiser.ResetTemporalHistory();
                lastDenoisedSpp = 0u;
                {
                    std::lock_guard<std::mutex> lock(telem.mtx);
                    telem.denoiseBackend = denoiser.BackendName();
                    telem.hasDenoised = false;
                }
                SetTelemetryMessage(telem, "Denoiser: " + denoiser.BackendName());
            } else if (cmd.type == RenderCommandType::kSetAnimTime) {
                CUDA_CHECK(cudaStreamSynchronize(renderStream));
                if (cmd.animClipIdx >= 0 &&
                    static_cast<size_t>(cmd.animClipIdx) < sceneData.animation.clips.size()) {
                    sceneData.animation.activeClipIdx = static_cast<uint32_t>(cmd.animClipIdx);
                }
                if (cmd.skinningMode == 0) {
                    sceneData.animation.skinningMode = SkinningMode::kLinearBlend;
                } else if (cmd.skinningMode == 1) {
                    sceneData.animation.skinningMode = SkinningMode::kDualQuaternion;
                }
                AnimEvalDirtyFlags dirty =
                    sceneRes.SkinAndRefitMeshGPU(sceneData, cmd.animTime, renderStream);
                if (dirty.cameraDirty) {
                    {
                        std::lock_guard<std::mutex> lock(ctrl.mtx);
                        ctrl.camera = sceneData.defaultCamera;
                        ++ctrl.camGen;
                    }
                    PublishSceneInfo(sceneInfo, sceneData, sceneRes, sceneData.defaultCamera, 0,
                                     true);
                } else if (cmd.animClipIdx >= 0 || cmd.skinningMode >= 0) {
                    PublishSceneInfo(sceneInfo, sceneData, sceneRes, sceneData.defaultCamera, 0,
                                     false);
                }
                resetProgressiveState();
                integrator.ClearRestirHistory();
                integrator.ResetFilmAsync();
            } else if (cmd.type == RenderCommandType::kSavePng) {
                CUDA_CHECK(cudaStreamSynchronize(renderStream));
                if (filmDirtyForResolve && currentDepth == 0 && tilePlan.empty()) {
                    integrator.ResolveAOVsAsync();
                    filmDirtyForResolve = false;
                }
                if (activeW > 0u && activeH > 0u) {
                    std::vector<uchar4> hostPx(static_cast<size_t>(activeW) * activeH);
                    DeviceBuffer<uchar4> tmpOut(static_cast<size_t>(activeW) * activeH);
                    integrator.TonemapToRGBA8Async(tmpOut.Data(), activeW, activeH, snap.settings,
                                                   hasDenoised, false);
                    CUDA_CHECK(cudaStreamSynchronize(renderStream));
                    tmpOut.Download(hostPx.data(), hostPx.size());
                    std::string fname =
                        SanitizeOutputStem(sceneData.name, currentBuiltinId) + "_preview.png";
                    if (SavePNG(fname, activeW, activeH,
                                reinterpret_cast<const uint8_t*>(hostPx.data()))) {
                        SetTelemetryMessage(telem, "Saved " + fname);
                    } else {
                        SetTelemetryMessage(telem, "Failed to save " + fname);
                    }
                }
            } else if (cmd.type == RenderCommandType::kSaveExr) {
                CUDA_CHECK(cudaStreamSynchronize(renderStream));
                if (filmDirtyForResolve && currentDepth == 0 && tilePlan.empty()) {
                    integrator.ResolveAOVsAsync();
                    filmDirtyForResolve = false;
                }
                if (activeW > 0u && activeH > 0u) {
                    size_t floatCount = static_cast<size_t>(activeW) * activeH * 3u;
                    std::vector<float> hostExr(floatCount);
                    const auto& buf =
                        (snap.settings.aovMode == AOVViewMode::kDenoised && hasDenoised)
                            ? integrator.Film().denoisedColor
                            : integrator.Film().linearColor;
                    buf.Download(hostExr.data(), floatCount);
                    std::string fname =
                        SanitizeOutputStem(sceneData.name, currentBuiltinId) + "_preview.exr";
                    if (SaveEXR(fname, activeW, activeH, hostExr.data())) {
                        SetTelemetryMessage(telem, "Saved " + fname);
                    } else {
                        SetTelemetryMessage(telem, "Failed to save " + fname);
                    }
                }
            }
            continue;
        }

        // 2. Read current control snapshot
        snap = ReadControlSnapshot(ctrl);
        if (snap.shutdown) break;

        if (snap.resizeGen != seenResizeGen) {
            seenResizeGen = snap.resizeGen;
            if (snap.width > 0u && snap.height > 0u) {
                CUDA_CHECK(cudaStreamSynchronize(renderStream));
                displayExchange.WaitForReaderIdle();
                fullW = snap.width;
                fullH = snap.height;
                integrator.Resize(fullW, fullH);
                resolvedRgba.Resize(static_cast<size_t>(fullW) * fullH);
                resolvedRgba.ZeroAsync(renderStream);
                activeW = fullW;
                activeH = fullH;
                hasFullResTiming = false;
                emaFullResMs = 0.0f;
                hasBounceTiming = false;
                emaBounceMs = 0.0f;
                hasInterTiming = false;
                emaInterMs = 0.0f;
                resetProgressiveState();
                seenCamGen = snap.camGen;
                seenResetGen = snap.renderResetGen;
            }
        }

        if (snap.envGen != seenEnvGen) {
            seenEnvGen = snap.envGen;
            if (sceneRes.HasEnvMap()) {
                sceneRes.SetEnvIntensity(snap.envIntensity);
                sceneRes.SetEnvRotationDeg(snap.envRotDeg);
            }
            integrator.ClearRestirHistory();
        }

        auto now = std::chrono::steady_clock::now();
        bool inSettleWindow = snap.dynamicInteractive &&
                              (snap.interacting || ((now - snap.lastInteractTime) < kSettleDelay));

        bool displayChanged = (snap.displayGen != seenDisplayGen);
        if (displayChanged) {
            seenDisplayGen = snap.displayGen;
            if (!snap.enableDenoise) {
                hasDenoised = false;
            }
        }

        // 3. Handle Pause state cleanly (flush pending resolved display & wait on CV)
        if (snap.pauseRender) {
            if (filmDirtyForResolve && currentDepth == 0 && tilePlan.empty()) {
                integrator.ResolveAOVsAsync();
                integrator.TonemapToRGBA8Async(resolvedRgba.Data(), fullW, fullH, snap.settings,
                                               hasDenoised, false);
                displayExchange.PublishFrame(resolvedRgba, fullW, fullH, renderStream);
                lastPublishTime = std::chrono::steady_clock::now();
                filmDirtyForResolve = false;
                hasPendingTilePublish = false;
            } else if (hasPendingTilePublish) {
                displayExchange.PublishFrame(resolvedRgba, fullW, fullH, renderStream);
                lastPublishTime = std::chrono::steady_clock::now();
                hasPendingTilePublish = false;
            } else if (displayChanged) {
                RenderSettings dispSettings = snap.settings;
                if (inInteractiveMode) {
                    dispSettings.maxDepth =
                        std::min(snap.settings.maxDepth, snap.interactiveMaxDepth);
                    dispSettings.volumeMaxDepth =
                        std::min(snap.settings.volumeMaxDepth, snap.interactiveMaxDepth);
                }
                bool preserveEmpty = (!inInteractiveMode && completedSpp == 0u &&
                                      activeW == fullW && activeH == fullH);
                integrator.TonemapToRGBA8Async(resolvedRgba.Data(), fullW, fullH, dispSettings,
                                               hasDenoised, preserveEmpty);
                displayExchange.PublishFrame(resolvedRgba, fullW, fullH, renderStream);
                lastPublishTime = std::chrono::steady_clock::now();
            }
            {
                std::lock_guard<std::mutex> lock(telem.mtx);
                telem.modeLabel = "Paused";
            }
            std::unique_lock<std::mutex> lock(ctrl.mtx);
            ctrl.cv.wait_for(lock, std::chrono::milliseconds(50), [&]() {
                return ctrl.shutdown || !ctrl.pauseRender || !ctrl.commands.empty() ||
                       ctrl.displayGen != seenDisplayGen || ctrl.resizeGen != seenResizeGen;
            });
            continue;
        }

        if (fullW == 0u || fullH == 0u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        // 4. Interactive Mode (sub-resolution + capped bounces + optional tiling)
        if (inSettleWindow) {
            int maxScaleIdx = kNumScales - 1;
            for (int i = 0; i < kNumScales; ++i) {
                if (kScaleLadder[i] + 1e-4f >= snap.minInteractiveScale) {
                    maxScaleIdx = i;
                }
            }
            scaleIdx = std::clamp(scaleIdx, 0, maxScaleIdx);
            float scale = kScaleLadder[scaleIdx];

            uint32_t minW = std::min(fullW, 160u);
            uint32_t minH = std::min(fullH, 90u);
            uint32_t iw = AlignEvenClamp(static_cast<uint32_t>(static_cast<float>(fullW) * scale),
                                         minW, fullW);
            uint32_t ih = AlignEvenClamp(static_cast<uint32_t>(static_cast<float>(fullH) * scale),
                                         minH, fullH);

            RenderSettings interSettings = snap.settings;
            interSettings.maxDepth = std::min(snap.settings.maxDepth, snap.interactiveMaxDepth);
            interSettings.volumeMaxDepth =
                std::min(snap.settings.volumeMaxDepth, snap.interactiveMaxDepth);
            if (interSettings.aovMode == AOVViewMode::kDenoised) {
                interSettings.aovMode = AOVViewMode::kBeauty;
            }

            bool needNewInteractive = !inInteractiveMode || (snap.camGen != seenCamGen) ||
                                      (snap.renderResetGen != seenResetGen) || (activeW != iw) ||
                                      (activeH != ih);
            if (needNewInteractive) {
                if (snap.renderResetGen != seenResetGen) {
                    hasFullResTiming = false;
                    emaFullResMs = 0.0f;
                    hasBounceTiming = false;
                    emaBounceMs = 0.0f;
                    hasTemporalDenoise = false;
                    denoiser.ResetTemporalHistory();
                    integrator.ClearRestirHistory();
                }
                inInteractiveMode = true;
                seenCamGen = snap.camGen;
                seenResetGen = snap.renderResetGen;
                activeW = iw;
                activeH = ih;
                integrator.SetActiveResolution(activeW, activeH);
                integrator.ResetFilmAsync();
                completedSpp = 0u;
                hasDenoised = false;
                lastDenoisedSpp = 0u;
                filmDirtyForResolve = false;
                hasPendingTilePublish = false;
                currentDepth = 0;
                sampleGpuMsAccum = 0.0f;
                sampleRaysAccum = 0ull;
                tilePlan.clear();
                currentTileIdx = 0u;
                tileDepth = 0;

                float targetInterMs = std::min(snap.targetSliceMs, 10.0f);
                if (hasInterTiming && emaInterMs > targetInterMs * 1.5f) {
                    uint32_t tCount = std::clamp(static_cast<uint32_t>(std::ceil(
                                                     emaInterMs / std::max(1.0f, targetInterMs))),
                                                 2u, 16u);
                    float aspect = static_cast<float>(activeW) / static_cast<float>(activeH);
                    uint32_t ty =
                        std::max(1u, static_cast<uint32_t>(std::round(std::sqrt(tCount / aspect))));
                    uint32_t tx = std::max(1u, (tCount + ty - 1u) / ty);
                    uint32_t tw = std::max(32u, ((activeW + tx - 1u) / tx + 15u) & ~15u);
                    uint32_t th = std::max(32u, ((activeH + ty - 1u) / ty + 15u) & ~15u);
                    interactiveTiles = BuildCenterOutTiles(activeW, activeH, tw, th);
                } else {
                    interactiveTiles = {RenderTile{0u, 0u, activeW, activeH}};
                }
                interactiveTileIdx = 0u;
            } else if (displayChanged) {
                integrator.TonemapToRGBA8Async(resolvedRgba.Data(), fullW, fullH, interSettings,
                                               false, false);
                displayExchange.PublishFrame(resolvedRgba, fullW, fullH, renderStream);
            }

            if (interactiveTileIdx < interactiveTiles.size()) {
                RenderTile tile = interactiveTiles[interactiveTileIdx];
                SampleStats st = integrator.RenderTileSamples(sceneRes, snap.camera, interSettings,
                                                              tile, completedSpp, 1u);
                float frac = static_cast<float>(tile.w * tile.h) /
                             static_cast<float>(std::max(1u, activeW * activeH));
                float fullInterMs = (frac > 1e-6f) ? (st.gpuTimeMs / frac) : st.gpuTimeMs;
                emaInterMs =
                    hasInterTiming ? (0.6f * emaInterMs + 0.4f * fullInterMs) : fullInterMs;
                hasInterTiming = true;

                float targetInterMs = std::min(snap.targetSliceMs, 10.0f);
                if (fullInterMs > targetInterMs * 1.35f && scaleIdx < maxScaleIdx) {
                    ++scaleIdx;
                    fastInteractiveStreak = 0;
                } else if (fullInterMs < targetInterMs * 0.55f && scaleIdx > 0) {
                    if (++fastInteractiveStreak >= 3) {
                        --scaleIdx;
                        fastInteractiveStreak = 0;
                    }
                } else {
                    fastInteractiveStreak = 0;
                }

                integrator.ResolveAOVsAsync();
                bool interDenoised = false;
                if (snap.enableDenoise && denoiser.UsingOptiX() && interactiveTiles.size() == 1u) {
                    if (denoiser.Denoise(activeW, activeH, integrator.Film().linearColor.Data(),
                                         integrator.Film().linearAlbedo.Data(),
                                         integrator.Film().linearNormal.Data(),
                                         integrator.Film().denoisedColor.Data(), renderStream,
                                         integrator.Film().linearMotion.Data(), !hasTemporalDenoise,
                                         0.0f, true)) {
                        interDenoised = true;
                        hasTemporalDenoise = true;
                        integrator.SyncMotionCamera();
                    }
                }
                RenderSettings dispInterSettings = interSettings;
                if (interDenoised && snap.settings.aovMode == AOVViewMode::kDenoised) {
                    dispInterSettings.aovMode = AOVViewMode::kDenoised;
                }
                integrator.TonemapToRGBA8Async(resolvedRgba.Data(), fullW, fullH, dispInterSettings,
                                               interDenoised, false);
                displayExchange.PublishFrame(resolvedRgba, fullW, fullH, renderStream);

                ++interactiveTileIdx;
                if (interactiveTileIdx >= interactiveTiles.size()) {
                    ++completedSpp;
                    integrator.SetCompletedSampleCount(completedSpp);
                }

                {
                    std::lock_guard<std::mutex> lock(telem.mtx);
                    telem.completedSpp = completedSpp;
                    telem.activeWidth = activeW;
                    telem.activeHeight = activeH;
                    telem.activeTileIdx = interactiveTileIdx;
                    telem.activeTileCount = static_cast<uint32_t>(interactiveTiles.size());
                    telem.activeBounce = 0;
                    telem.maxBounce = 0;
                    telem.modeLabel = "Interactive";
                    telem.lastSliceMs = st.gpuTimeMs;
                    telem.mraysPerSec = st.mraysPerSec;
                    telem.hasDenoised = interDenoised;
                    if (interDenoised) {
                        telem.denoiseMs = denoiser.LastDenoiseMs();
                    }
                }
            } else if (completedSpp < 4u && interactiveTiles.size() == 1u) {
                // Smoothly refine slightly during brief pauses inside the 150ms settle window
                interactiveTileIdx = 0u;
            } else {
                std::unique_lock<std::mutex> lock(ctrl.mtx);
                ctrl.cv.wait_for(lock, std::chrono::milliseconds(5), [&]() {
                    return ctrl.shutdown || ctrl.camGen != seenCamGen ||
                           ctrl.renderResetGen != seenResetGen || !ctrl.commands.empty();
                });
            }
            continue;
        }

        // 5. Full-Resolution Progressive Refinement (Batched, Bounce-Sliced, or Coarse Tiled)
        bool needResetFull = inInteractiveMode || (snap.camGen != seenCamGen) ||
                             (snap.renderResetGen != seenResetGen);
        if (needResetFull) {
            if (snap.renderResetGen != seenResetGen) {
                hasFullResTiming = false;
                emaFullResMs = 0.0f;
                hasBounceTiming = false;
                emaBounceMs = 0.0f;
                hasTemporalDenoise = false;
                denoiser.ResetTemporalHistory();
                integrator.ClearRestirHistory();
            }
            inInteractiveMode = false;
            seenCamGen = snap.camGen;
            seenResetGen = snap.renderResetGen;
            activeW = fullW;
            activeH = fullH;
            integrator.SetActiveResolution(fullW, fullH);
            integrator.ResetFilmAsync();
            completedSpp = 0u;
            hasDenoised = false;
            lastDenoisedSpp = 0u;
            filmDirtyForResolve = false;
            hasPendingTilePublish = false;
            currentDepth = 0;
            sampleGpuMsAccum = 0.0f;
            sampleRaysAccum = 0ull;
            tilePlan.clear();
            currentTileIdx = 0u;
            tileDepth = 0;
            interactiveTiles.clear();
            interactiveTileIdx = 0u;
            {
                std::lock_guard<std::mutex> lock(telem.mtx);
                telem.convergedPixels = 0u;
                telem.totalPixels = fullW * fullH;
                telem.allConverged = false;
            }
        } else if (displayChanged) {
            if (filmDirtyForResolve && currentDepth == 0 && tilePlan.empty()) {
                integrator.ResolveAOVsAsync();
                filmDirtyForResolve = false;
            }
            bool preserveEmpty = (completedSpp == 0u && activeW == fullW && activeH == fullH);
            integrator.TonemapToRGBA8Async(resolvedRgba.Data(), fullW, fullH, snap.settings,
                                           hasDenoised, preserveEmpty);
            displayExchange.PublishFrame(resolvedRgba, fullW, fullH, renderStream);
            lastPublishTime = std::chrono::steady_clock::now();
            hasPendingTilePublish = false;
        }

        if (snap.settings.adaptiveThreshold > 0.0f && currentDepth == 0 && tilePlan.empty()) {
            bool repConv = false;
            {
                std::lock_guard<std::mutex> lock(telem.mtx);
                repConv = telem.allConverged;
            }
            if (repConv) {
                if (filmDirtyForResolve) {
                    integrator.ResolveAOVsAsync();
                    integrator.TonemapToRGBA8Async(resolvedRgba.Data(), fullW, fullH, snap.settings,
                                                   hasDenoised, false);
                    displayExchange.PublishFrame(resolvedRgba, fullW, fullH, renderStream);
                    lastPublishTime = std::chrono::steady_clock::now();
                    filmDirtyForResolve = false;
                }
                {
                    std::lock_guard<std::mutex> lock(telem.mtx);
                    telem.modeLabel = "Converged (Idle)";
                }
                std::unique_lock<std::mutex> lock(ctrl.mtx);
                ctrl.cv.wait_for(lock, std::chrono::milliseconds(16), [&]() {
                    return ctrl.shutdown || ctrl.camGen != seenCamGen ||
                           ctrl.renderResetGen != seenResetGen ||
                           ctrl.displayGen != seenDisplayGen || ctrl.resizeGen != seenResizeGen ||
                           !ctrl.commands.empty();
                });
                continue;
            }
        }

        // Non-blocking AI denoising on settled full-res complete sample boundaries
        bool denoiseToggledOn = snap.enableDenoise && !prevEnableDenoise;
        prevEnableDenoise = snap.enableDenoise;
        auto activeDenoiseDelay =
            denoiser.UsingOptiX() ? std::chrono::milliseconds(0) : kDenoiseSettleDelay;
        if (snap.enableDenoise && denoiser.IsReady() && currentDepth == 0 && tilePlan.empty() &&
            completedSpp >= 1u && ((now - snap.lastInteractTime) >= activeDenoiseDelay)) {
            bool atMilestone =
                denoiser.UsingOptiX()
                    ? ((completedSpp == 1u) || (completedSpp == 2u) || (completedSpp == 4u) ||
                       (completedSpp == 8u) || (completedSpp == 16u) ||
                       (completedSpp - lastDenoisedSpp >= 4u &&
                        (now - lastDenoiseTime) >= std::chrono::milliseconds(200)))
                    : ((completedSpp == 1u) || (completedSpp == 4u) || (completedSpp == 8u) ||
                       (completedSpp == 16u) ||
                       (completedSpp - lastDenoisedSpp >= 16u &&
                        (now - lastDenoiseTime) >= std::chrono::milliseconds(1000)));
            bool shouldDenoise =
                !hasDenoised || denoiseToggledOn || (completedSpp > lastDenoisedSpp && atMilestone);
            if (shouldDenoise) {
                {
                    std::lock_guard<std::mutex> lock(telem.mtx);
                    telem.modeLabel = "Denoising";
                }
                if (filmDirtyForResolve) {
                    integrator.ResolveAOVsAsync();
                    filmDirtyForResolve = false;
                }
                if (!denoiser.UsingOptiX()) {
                    CUDA_CHECK(cudaStreamSynchronize(renderStream));
                }
                bool ok = denoiser.Denoise(
                    fullW, fullH, integrator.Film().linearColor.Data(),
                    integrator.Film().linearAlbedo.Data(), integrator.Film().linearNormal.Data(),
                    integrator.Film().denoisedColor.Data(), renderStream,
                    integrator.Film().linearMotion.Data(), !hasTemporalDenoise);
                ControlSnapshot postSnap = ReadControlSnapshot(ctrl);
                bool stillValid = !postSnap.shutdown && postSnap.camGen == seenCamGen &&
                                  postSnap.renderResetGen == seenResetGen &&
                                  postSnap.resizeGen == seenResizeGen;
                if (stillValid && ok) {
                    hasDenoised = true;
                    hasTemporalDenoise = true;
                    integrator.SyncMotionCamera();
                    lastDenoisedSpp = completedSpp;
                    lastDenoiseTime = std::chrono::steady_clock::now();
                    integrator.TonemapToRGBA8Async(resolvedRgba.Data(), fullW, fullH,
                                                   postSnap.settings, true, false);
                    displayExchange.PublishFrame(resolvedRgba, fullW, fullH, renderStream);
                    lastPublishTime = std::chrono::steady_clock::now();
                    hasPendingTilePublish = false;
                    {
                        std::lock_guard<std::mutex> lock(telem.mtx);
                        telem.denoiseMs = denoiser.LastDenoiseMs();
                        telem.hasDenoised = true;
                    }
                }
                continue;
            }
        }

        const RenderTile fullTile{0u, 0u, fullW, fullH};

        // Cold-start Sample 0: measure bounce 0 at full 100% wavefront width
        if (!hasFullResTiming && currentDepth == 0 && tilePlan.empty()) {
            SampleStats st = integrator.RenderTileBounceRange(sceneRes, snap.camera, snap.settings,
                                                              fullTile, completedSpp, 0, 1);
            emaBounceMs = st.gpuTimeMs;
            hasBounceTiming = true;
            sampleGpuMsAccum = st.gpuTimeMs;
            sampleRaysAccum = st.raysTraced;
            currentDepth = 1;

            if (currentDepth >= snap.settings.maxDepth) {
                ++completedSpp;
                integrator.SetCompletedSampleCount(completedSpp);
                emaFullResMs = sampleGpuMsAccum;
                hasFullResTiming = true;
                emaBounceMs =
                    emaFullResMs / static_cast<float>(std::max(1, snap.settings.maxDepth));

                integrator.ResolveAOVsAsync();
                integrator.TonemapToRGBA8Async(resolvedRgba.Data(), fullW, fullH, snap.settings,
                                               hasDenoised, false);
                displayExchange.PublishFrame(resolvedRgba, fullW, fullH, renderStream);
                lastPublishTime = std::chrono::steady_clock::now();
                filmDirtyForResolve = false;

                currentDepth = 0;
                sampleGpuMsAccum = 0.0f;
                sampleRaysAccum = 0ull;

                std::lock_guard<std::mutex> lock(telem.mtx);
                telem.completedSpp = completedSpp;
                telem.activeWidth = fullW;
                telem.activeHeight = fullH;
                telem.activeTileIdx = 1u;
                telem.activeTileCount = 1u;
                telem.activeBounce = 0;
                telem.maxBounce = 0;
                telem.modeLabel = "Full Frame";
                telem.lastSliceMs = st.gpuTimeMs;
                telem.estFullResMs = emaFullResMs;
                telem.mraysPerSec = st.mraysPerSec;
                telem.hasDenoised = hasDenoised;
            } else {
                emaFullResMs = st.gpuTimeMs * static_cast<float>(snap.settings.maxDepth);
                std::lock_guard<std::mutex> lock(telem.mtx);
                telem.completedSpp = completedSpp;
                telem.activeWidth = fullW;
                telem.activeHeight = fullH;
                telem.activeTileIdx = 1u;
                telem.activeTileCount = 1u;
                telem.activeBounce = currentDepth;
                telem.maxBounce = snap.settings.maxDepth;
                telem.modeLabel = "Bounce-Sliced";
                telem.lastSliceMs = st.gpuTimeMs;
                telem.estFullResMs = emaFullResMs;
                telem.mraysPerSec = st.mraysPerSec;
                telem.hasDenoised = hasDenoised;
            }
            continue;
        }

        // Tier 1: Full-frame dynamic batching (fast/medium scenes)
        if (hasFullResTiming && currentDepth == 0 && tilePlan.empty() &&
            emaFullResMs <= snap.targetSliceMs) {
            uint32_t batch =
                (completedSpp == 0u)
                    ? 1u
                    : std::clamp(static_cast<uint32_t>(std::round(snap.targetSliceMs /
                                                                  std::max(0.25f, emaFullResMs))),
                                 1u, 16u);
            SampleStats st = integrator.RenderTileSamples(sceneRes, snap.camera, snap.settings,
                                                          fullTile, completedSpp, batch);
            completedSpp += st.completedSamples;
            integrator.SetCompletedSampleCount(completedSpp);

            uint32_t effBatch = std::max(1u, st.completedSamples);
            float perSampleMs = st.gpuTimeMs / static_cast<float>(effBatch);
            emaFullResMs = 0.7f * emaFullResMs + 0.3f * perSampleMs;
            emaBounceMs = emaFullResMs / static_cast<float>(std::max(1, snap.settings.maxDepth));

            auto publishNowTime = std::chrono::steady_clock::now();
            if (completedSpp <= 2u || st.allConverged ||
                (publishNowTime - lastPublishTime) >= std::chrono::milliseconds(33)) {
                integrator.ResolveAOVsAsync();
                integrator.TonemapToRGBA8Async(resolvedRgba.Data(), fullW, fullH, snap.settings,
                                               hasDenoised, false);
                displayExchange.PublishFrame(resolvedRgba, fullW, fullH, renderStream);
                lastPublishTime = publishNowTime;
                filmDirtyForResolve = false;
            } else {
                filmDirtyForResolve = true;
            }

            {
                std::lock_guard<std::mutex> lock(telem.mtx);
                telem.completedSpp = completedSpp;
                telem.activeWidth = fullW;
                telem.activeHeight = fullH;
                telem.activeTileIdx = 1u;
                telem.activeTileCount = 1u;
                telem.activeBounce = 0;
                telem.maxBounce = 0;
                telem.modeLabel = (effBatch > 1u) ? ("Batched x" + std::to_string(effBatch))
                                                  : std::string("Full Frame");
                telem.lastSliceMs = st.gpuTimeMs;
                telem.estFullResMs = emaFullResMs;
                telem.mraysPerSec = st.mraysPerSec;
                telem.hasDenoised = hasDenoised;
                telem.convergedPixels = st.convergedPixels;
                telem.totalPixels = st.totalPixels;
                telem.allConverged = st.allConverged;
            }
            continue;
        }

        // Tier 2: Full-frame bounce-step slicing (heavy scenes, 100% wavefront width)
        if (tilePlan.empty() && (currentDepth > 0 || emaBounceMs <= snap.targetSliceMs * 1.5f ||
                                 fullW * fullH <= 262144u)) {
            int prevDepth = currentDepth;
            int bouncesPerSlice = std::clamp(
                static_cast<int>(std::floor(snap.targetSliceMs / std::max(0.5f, emaBounceMs))), 1,
                snap.settings.maxDepth);
            int endDepth = std::min(prevDepth + bouncesPerSlice, snap.settings.maxDepth);

            SampleStats st = integrator.RenderTileBounceRange(
                sceneRes, snap.camera, snap.settings, fullTile, completedSpp, prevDepth, endDepth);
            sampleGpuMsAccum += st.gpuTimeMs;
            sampleRaysAccum += st.raysTraced;
            currentDepth = endDepth;

            float slicePerBounce =
                st.gpuTimeMs / static_cast<float>(std::max(1, endDepth - prevDepth));
            emaBounceMs =
                hasBounceTiming ? (0.7f * emaBounceMs + 0.3f * slicePerBounce) : slicePerBounce;
            hasBounceTiming = true;

            if (currentDepth >= snap.settings.maxDepth) {
                ++completedSpp;
                integrator.SetCompletedSampleCount(completedSpp);

                float sampleMrays =
                    (sampleGpuMsAccum > 0.0f)
                        ? (static_cast<float>(sampleRaysAccum) / (sampleGpuMsAccum * 1000.0f))
                        : st.mraysPerSec;
                emaFullResMs = hasFullResTiming ? (0.7f * emaFullResMs + 0.3f * sampleGpuMsAccum)
                                                : sampleGpuMsAccum;
                hasFullResTiming = true;
                emaBounceMs =
                    emaFullResMs / static_cast<float>(std::max(1, snap.settings.maxDepth));

                auto publishNowTime = std::chrono::steady_clock::now();
                if (completedSpp <= 2u ||
                    (publishNowTime - lastPublishTime) >= std::chrono::milliseconds(33)) {
                    integrator.ResolveAOVsAsync();
                    integrator.TonemapToRGBA8Async(resolvedRgba.Data(), fullW, fullH, snap.settings,
                                                   hasDenoised, false);
                    displayExchange.PublishFrame(resolvedRgba, fullW, fullH, renderStream);
                    lastPublishTime = publishNowTime;
                    filmDirtyForResolve = false;
                } else {
                    filmDirtyForResolve = true;
                }

                float finishedSampleMs = sampleGpuMsAccum;
                currentDepth = 0;
                sampleGpuMsAccum = 0.0f;
                sampleRaysAccum = 0ull;

                std::lock_guard<std::mutex> lock(telem.mtx);
                telem.completedSpp = completedSpp;
                telem.activeWidth = fullW;
                telem.activeHeight = fullH;
                telem.activeTileIdx = 1u;
                telem.activeTileCount = 1u;
                telem.activeBounce = 0;
                telem.maxBounce = 0;
                telem.modeLabel = "Full-Res (Sliced)";
                telem.lastSliceMs = finishedSampleMs;
                telem.estFullResMs = emaFullResMs;
                telem.mraysPerSec = sampleMrays;
                telem.hasDenoised = hasDenoised;
                telem.convergedPixels = st.convergedPixels;
                telem.totalPixels = st.totalPixels;
                telem.allConverged = st.allConverged;
            } else {
                std::lock_guard<std::mutex> lock(telem.mtx);
                telem.completedSpp = completedSpp;
                telem.activeWidth = fullW;
                telem.activeHeight = fullH;
                telem.activeTileIdx = 1u;
                telem.activeTileCount = 1u;
                telem.activeBounce = currentDepth;
                telem.maxBounce = snap.settings.maxDepth;
                telem.modeLabel = "Bounce-Sliced";
                telem.lastSliceMs = st.gpuTimeMs;
                telem.estFullResMs = emaFullResMs;
                if (completedSpp == 0u) {
                    telem.mraysPerSec = st.mraysPerSec;
                }
                telem.hasDenoised = hasDenoised;
            }
            continue;
        }

        // Tier 3: Coarse spatial tiling + bounce slicing (only when a single bounce exceeds budget)
        if (tilePlan.empty()) {
            constexpr uint32_t kMinTilePixels = 262144u;
            uint32_t maxTilesByFloor = std::max(2u, (fullW * fullH) / kMinTilePixels);
            uint32_t desiredTiles = std::clamp(
                static_cast<uint32_t>(std::ceil(emaBounceMs / std::max(1.0f, snap.targetSliceMs))),
                2u, maxTilesByFloor);
            float aspect = static_cast<float>(fullW) / static_cast<float>(std::max(1u, fullH));
            uint32_t tilesY =
                std::max(1u, static_cast<uint32_t>(std::round(std::sqrt(
                                 static_cast<float>(desiredTiles) / std::max(0.1f, aspect)))));
            uint32_t tilesX = std::max(1u, (desiredTiles + tilesY - 1u) / tilesY);
            uint32_t tw = std::max(64u, ((fullW + tilesX - 1u) / tilesX + 15u) & ~15u);
            uint32_t th = std::max(64u, ((fullH + tilesY - 1u) / tilesY + 15u) & ~15u);
            tilePlan = BuildCenterOutTiles(fullW, fullH, tw, th);
            currentTileIdx = 0u;
            tileDepth = 0;
            sampleGpuMsAccum = 0.0f;
            sampleRaysAccum = 0ull;
        }

        if (!tilePlan.empty() && currentTileIdx < tilePlan.size()) {
            RenderTile tile = tilePlan[currentTileIdx];
            float tileFrac = static_cast<float>(tile.w * tile.h) /
                             static_cast<float>(std::max(1u, fullW * fullH));
            float estTileBounceMs = std::max(0.5f, emaBounceMs * tileFrac);
            int bouncesPerTile =
                std::clamp(static_cast<int>(std::floor(snap.targetSliceMs / estTileBounceMs)), 1,
                           snap.settings.maxDepth);
            int prevDepth = tileDepth;
            int endDepth = std::min(prevDepth + bouncesPerTile, snap.settings.maxDepth);

            SampleStats st = integrator.RenderTileBounceRange(
                sceneRes, snap.camera, snap.settings, tile, completedSpp, prevDepth, endDepth);
            sampleGpuMsAccum += st.gpuTimeMs;
            sampleRaysAccum += st.raysTraced;
            tileDepth = endDepth;

            uint32_t reportedTileIdx = currentTileIdx + 1u;
            uint32_t reportedTileCount = static_cast<uint32_t>(tilePlan.size());

            if (tileDepth >= snap.settings.maxDepth) {
                integrator.ResolveAOVsTileAsync(tile);
                integrator.TonemapTileToRGBA8Async(resolvedRgba.Data(), tile, snap.settings,
                                                   hasDenoised);
                ++currentTileIdx;
                tileDepth = 0;

                auto publishNowTime = std::chrono::steady_clock::now();
                if (completedSpp == 0u || currentTileIdx >= tilePlan.size() ||
                    (publishNowTime - lastPublishTime) >= std::chrono::milliseconds(33)) {
                    displayExchange.PublishFrame(resolvedRgba, fullW, fullH, renderStream);
                    lastPublishTime = publishNowTime;
                    hasPendingTilePublish = false;
                } else {
                    hasPendingTilePublish = true;
                }

                if (currentTileIdx >= tilePlan.size()) {
                    ++completedSpp;
                    integrator.SetCompletedSampleCount(completedSpp);

                    float sampleMrays =
                        (sampleGpuMsAccum > 0.0f)
                            ? (static_cast<float>(sampleRaysAccum) / (sampleGpuMsAccum * 1000.0f))
                            : st.mraysPerSec;
                    emaFullResMs = 0.7f * emaFullResMs + 0.3f * sampleGpuMsAccum;
                    emaBounceMs =
                        emaFullResMs / static_cast<float>(std::max(1, snap.settings.maxDepth));

                    float finishedSampleMs = sampleGpuMsAccum;
                    currentTileIdx = 0u;
                    tilePlan.clear();
                    sampleGpuMsAccum = 0.0f;
                    sampleRaysAccum = 0ull;

                    std::lock_guard<std::mutex> lock(telem.mtx);
                    telem.completedSpp = completedSpp;
                    telem.activeWidth = fullW;
                    telem.activeHeight = fullH;
                    telem.activeTileIdx = reportedTileIdx;
                    telem.activeTileCount = reportedTileCount;
                    telem.activeBounce = 0;
                    telem.maxBounce = 0;
                    telem.modeLabel = "Coarse Tiled";
                    telem.lastSliceMs = finishedSampleMs;
                    telem.estFullResMs = emaFullResMs;
                    telem.mraysPerSec = sampleMrays;
                    telem.hasDenoised = hasDenoised;
                    telem.convergedPixels = st.convergedPixels;
                    telem.totalPixels = st.totalPixels;
                    telem.allConverged = st.allConverged;
                    continue;
                }
            }

            {
                std::lock_guard<std::mutex> lock(telem.mtx);
                telem.completedSpp = completedSpp;
                telem.activeWidth = fullW;
                telem.activeHeight = fullH;
                telem.activeTileIdx = reportedTileIdx;
                telem.activeTileCount = reportedTileCount;
                telem.activeBounce = tileDepth;
                telem.maxBounce = snap.settings.maxDepth;
                telem.modeLabel = "Coarse Tiled";
                telem.lastSliceMs = st.gpuTimeMs;
                telem.estFullResMs = emaFullResMs;
                if (completedSpp == 0u) {
                    telem.mraysPerSec = st.mraysPerSec;
                }
                telem.hasDenoised = hasDenoised;
            }
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(renderStream));
    CUDA_CHECK(cudaStreamDestroy(renderStream));
}

} // namespace

int RunInteractivePreview(const LaunchOptions& opts) {
    uint32_t width = opts.width;
    uint32_t height = opts.height;
    if (!glfwInit()) {
        std::fprintf(stderr, "Failed to initialize GLFW\n");
        return 1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(static_cast<int>(width), static_cast<int>(height),
                                          "Momonga - CUDA Wavefront Path Tracer", nullptr, nullptr);
    if (window == nullptr) {
        glfwTerminate();
        std::fprintf(stderr, "Failed to create GLFW window\n");
        return 1;
    }
    glfwMakeContextCurrent(window);
    bool vsyncEnabled = true;
    glfwSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330 core");

    GlCudaViewport viewport;
    viewport.InitQuad();
    viewport.Resize(width, height);

    cudaStream_t displayStream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&displayStream, cudaStreamNonBlocking));

    DisplayExchange displayExchange;
    displayExchange.Init();

    cudaDeviceProp devProp{};
    CUDA_CHECK(cudaGetDeviceProperties(&devProp, 0));

    SharedControlState ctrl;
    ctrl.width = width;
    ctrl.height = height;
    ctrl.settings.maxDepth = std::clamp(opts.maxDepth, 1, 64);
    ctrl.settings.volumeMaxDepth = std::clamp(opts.volumeMaxDepth, 0, 64);
    ctrl.settings.sssMaxSteps = std::max(0, opts.sssMaxSteps);
    ctrl.settings.enableEquiangular = opts.enableEquiangular;
    ctrl.settings.exposure = opts.exposure;
    ctrl.settings.sortRays = opts.sortRays;
    ctrl.settings.enableRestirDI = opts.enableRestir;
    ctrl.settings.enableRestirGI = opts.enableRestirGI;
    ctrl.settings.restirSpatialSamples = opts.restirSpatialSamples;
    ctrl.settings.restirSpatialPasses = opts.restirSpatialPasses;
    ctrl.settings.enablePathGuiding = opts.enablePathGuiding;
    ctrl.settings.enableSmsCaustics = opts.enableSmsCaustics;
    ctrl.settings.enableSpectral = opts.enableSpectral;
    ctrl.settings.bloomStrength = opts.bloomStrength;
    ctrl.settings.bloomThreshold = opts.bloomThreshold;
    ctrl.settings.adaptiveThreshold = opts.adaptiveThreshold;
    ctrl.settings.adaptiveMinSpp = opts.adaptiveMinSpp;
    ctrl.settings.samplerType = opts.samplerType;
    ctrl.settings.pixelFilter = opts.pixelFilter;
    ctrl.settings.filterRadius = opts.filterRadius;
    ctrl.settings.filterSigma = opts.filterSigma;
    ctrl.settings.filterB = opts.filterB;
    ctrl.settings.filterC = opts.filterC;
    ctrl.settings.indirectClamp = opts.indirectClamp;
    ctrl.settings.tonemap = opts.tonemap;
    ctrl.enableDenoise = opts.enableDenoise;
    if (opts.enableDenoise) {
        ctrl.settings.aovMode = AOVViewMode::kDenoised;
    }
    ctrl.envIntensity = opts.lighting.envIntensity;
    ctrl.envRotDeg = opts.lighting.envRotDeg;
    ctrl.lastInteractTime = std::chrono::steady_clock::now() - std::chrono::seconds(2);

    TelemetrySnapshot telem;
    SceneInfoSnapshot sceneInfo;

    std::thread renderThread(RenderWorkerMain, std::cref(opts), std::ref(ctrl), std::ref(telem),
                             std::ref(sceneInfo), std::ref(displayExchange));

    OrbitCameraController camCtrl;
    int activeCamIdx = 0;
    uint64_t seenSceneRevision = 0;

    BuiltinSceneId currentSceneId = opts.initialScene;
    constexpr uint32_t kMaxTexResChoices[] = {0u, 4096u, 2048u, 1024u, 512u};
    const char* kMaxTexResLabels[] = {"Native", "4096", "2048", "1024", "512"};
    int maxTexResIdx = 0;
    for (int i = 0; i < 5; ++i) {
        if (opts.maxTexRes == kMaxTexResChoices[i]) {
            maxTexResIdx = i;
            break;
        }
    }
    uint32_t currentMaxTexRes = opts.maxTexRes;
    bool useBvhCache = !opts.bvhCachePath.empty();

    char scenePathBuf[512]{};
    if (!opts.sceneFiles.empty()) {
        std::snprintf(scenePathBuf, sizeof(scenePathBuf), "%s", opts.sceneFiles.front().c_str());
    }
    char envPathBuf[512]{};
    std::snprintf(envPathBuf, sizeof(envPathBuf), "%s", opts.lighting.envMapPath.c_str());

    float envIntensity = opts.lighting.envIntensity;
    float envRotDeg = opts.lighting.envRotDeg;
    bool enableDenoise = opts.enableDenoise;
    int denoiserIdx = static_cast<int>(opts.denoiserPref);
    bool adaptiveEnabled = (opts.adaptiveThreshold > 0.0f);
    float adaptiveThresh = (opts.adaptiveThreshold > 0.0f) ? opts.adaptiveThreshold : 0.015f;
    bool pauseRender = false;
    bool dynamicInteractive = true;
    float targetSliceMs = 20.0f;
    int interactiveMaxDepth = 3;
    float minInteractiveScale = 0.25f;
    RenderSettings uiSettings = ctrl.settings;

    double lastMouseX = 0.0;
    double lastMouseY = 0.0;
    bool mouseInit = false;
    auto prevFrameTime = std::chrono::steady_clock::now();

    // Cached scene metadata for UI rendering without blocking
    uint64_t cachedSceneRev = 0;
    std::string cachedSceneName = "Loading...";
    BVHStats cachedBvhStats{};
    bool cachedIsTwoLevel = false;
    uint32_t cachedInstanceCount = 0;
    uint32_t cachedUniqueTriCount = 0;
    uint32_t cachedLightCount = 0;
    uint32_t cachedPunctualCount = 0;
    uint32_t cachedTexCount = 0;
    size_t cachedTexVramBytes = 0;
    bool cachedHasEnvMap = false;
    bool cachedEnableSky = false;
    bool cachedFromCache = false;
    bool cachedUsingOptix = false;
    bool cachedHasAnimation = false;
    float cachedAnimDuration = 2.0f;
    std::vector<std::string> cachedAnimClipNames;
    int uiAnimClipIdx = 0;
    int uiSkinningMode = (opts.geometryOverrides.skinningMode == "dqs" ||
                          opts.geometryOverrides.skinningMode == "dual-quat")
                             ? 1
                             : 0;
    float animTimeUi = opts.animTime;
    int uiSubdivSchemeIdx = (opts.geometryOverrides.subdivScheme == "loop")
                                ? 1
                                : ((opts.geometryOverrides.subdivScheme == "none") ? 2 : 0);
    int uiSubdivLevels = static_cast<int>(opts.geometryOverrides.subdivLevels);
    bool uiAdaptiveSubdiv = opts.geometryOverrides.adaptiveSubdiv;
    float uiAdaptiveTargetPx = opts.geometryOverrides.adaptiveTargetPx;
    char uiDispMapBuf[260]{};
    std::strncpy(uiDispMapBuf, opts.geometryOverrides.displacementMap.c_str(),
                 sizeof(uiDispMapBuf) - 1u);
    float uiDispScale = opts.geometryOverrides.displacementScale;
    float uiDispMidlevel = opts.geometryOverrides.displacementMidlevel;
    bool uiDispVector = opts.geometryOverrides.displacementVector;
    std::string cachedBackendName = "CWBVH8";
    std::vector<NamedCamera> cachedCameras;
    CameraParams cachedDefaultCam;

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        auto now = std::chrono::steady_clock::now();
        float dt =
            std::clamp(std::chrono::duration<float>(now - prevFrameTime).count(), 0.0f, 0.1f);
        prevFrameTime = now;

        // Sync scene info snapshot if a load/build finished on the render thread
        {
            std::lock_guard<std::mutex> lock(sceneInfo.mtx);
            if (sceneInfo.sceneRevision != seenSceneRevision) {
                seenSceneRevision = sceneInfo.sceneRevision;
                cachedSceneRev = sceneInfo.sceneRevision;
                cachedSceneName = sceneInfo.sceneName;
                cachedBvhStats = sceneInfo.bvhStats;
                cachedIsTwoLevel = sceneInfo.isTwoLevel;
                cachedInstanceCount = sceneInfo.instanceCount;
                cachedUniqueTriCount = sceneInfo.uniqueTriCount;
                cachedLightCount = sceneInfo.lightCount;
                cachedPunctualCount = sceneInfo.punctualLightCount;
                cachedTexCount = sceneInfo.textureCount;
                cachedTexVramBytes = sceneInfo.textureVramBytes;
                cachedHasEnvMap = sceneInfo.hasEnvMap;
                cachedEnableSky = sceneInfo.enableSky;
                cachedFromCache = sceneInfo.loadedFromCache;
                cachedUsingOptix = sceneInfo.usingOptix;
                cachedHasAnimation = sceneInfo.hasAnimation;
                cachedAnimDuration = sceneInfo.animDuration;
                cachedAnimClipNames = sceneInfo.animClipNames;
                uiAnimClipIdx = sceneInfo.activeAnimClip;
                uiSkinningMode = sceneInfo.skinningMode;
                cachedBackendName = sceneInfo.backendName;
                cachedCameras = sceneInfo.cameras;
                cachedDefaultCam = sceneInfo.defaultCamera;
                envIntensity = sceneInfo.envIntensity;
                envRotDeg = sceneInfo.envRotDeg;
                if (!sceneInfo.envMapPath.empty()) {
                    std::snprintf(envPathBuf, sizeof(envPathBuf), "%s",
                                  sceneInfo.envMapPath.c_str());
                }
                if (sceneInfo.resetCameraOnRevision) {
                    activeCamIdx = sceneInfo.preferredCamIdx;
                    camCtrl.Reset(sceneInfo.defaultCamera);
                }
            }
        }

        int fbW = 0;
        int fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        bool resized = false;
        if (fbW > 0 && fbH > 0 &&
            (static_cast<uint32_t>(fbW) != width || static_cast<uint32_t>(fbH) != height)) {
            width = static_cast<uint32_t>(fbW);
            height = static_cast<uint32_t>(fbH);
            viewport.Resize(width, height);
            resized = true;
        }

        ImGuiIO& io = ImGui::GetIO();
        bool camChanged = false;
        bool isInteractingNow = false;

        double mx = 0.0;
        double my = 0.0;
        glfwGetCursorPos(window, &mx, &my);
        if (!mouseInit) {
            lastMouseX = mx;
            lastMouseY = my;
            mouseInit = true;
        }
        double dx = mx - lastMouseX;
        double dy = my - lastMouseY;
        lastMouseX = mx;
        lastMouseY = my;

        if (!io.WantCaptureMouse) {
            if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) {
                isInteractingNow = true;
                if (dx != 0.0 || dy != 0.0) {
                    camCtrl.yaw -= static_cast<float>(dx) * 0.005f;
                    camCtrl.pitch =
                        Clamp(camCtrl.pitch + static_cast<float>(dy) * 0.005f, -1.45f, 1.45f);
                    camChanged = true;
                }
            }
            if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS) {
                isInteractingNow = true;
                if (dx != 0.0 || dy != 0.0) {
                    CameraParams cur = camCtrl.Current();
                    Vec3f fwd = Normalize(cur.lookAt - cur.position);
                    Vec3f right = Normalize(Cross(fwd, cur.up));
                    Vec3f up = Cross(right, fwd);
                    float scale = camCtrl.distance * 0.0015f;
                    camCtrl.target +=
                        (-right * static_cast<float>(dx) + up * static_cast<float>(dy)) * scale;
                    camChanged = true;
                }
            }
            if (io.MouseWheel != 0.0f) {
                camCtrl.distance = std::max(0.2f, camCtrl.distance * powf(0.9f, io.MouseWheel));
                camChanged = true;
                isInteractingNow = true;
            }
        }

        if (!io.WantCaptureKeyboard) {
            float speedMult = 1.0f;
            if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS) {
                speedMult = 3.0f;
            } else if (glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS ||
                       glfwGetKey(window, GLFW_KEY_RIGHT_CONTROL) == GLFW_PRESS) {
                speedMult = 0.25f;
            }
            float speed = 1.6f * camCtrl.distance * speedMult * dt;
            CameraParams cur = camCtrl.Current();
            Vec3f fwd = Normalize(cur.lookAt - cur.position);
            Vec3f right = Normalize(Cross(fwd, cur.up));
            Vec3f up = Cross(right, fwd);
            if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) {
                camCtrl.target += fwd * speed;
                camChanged = true;
                isInteractingNow = true;
            }
            if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) {
                camCtrl.target -= fwd * speed;
                camChanged = true;
                isInteractingNow = true;
            }
            if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) {
                camCtrl.target -= right * speed;
                camChanged = true;
                isInteractingNow = true;
            }
            if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) {
                camCtrl.target += right * speed;
                camChanged = true;
                isInteractingNow = true;
            }
            if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) {
                camCtrl.target += up * speed;
                camChanged = true;
                isInteractingNow = true;
            }
            if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) {
                camCtrl.target -= up * speed;
                camChanged = true;
                isInteractingNow = true;
            }
        }

        if (camChanged) {
            camCtrl.modified = true;
        }

        // Non-blocking upload of latest completed GPU frame (never stalls on renderStream)
        displayExchange.TryConsumeToViewport(viewport, width, height, displayStream);

        glViewport(0, 0, static_cast<GLsizei>(width), static_cast<GLsizei>(height));
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        viewport.Draw();

        // Snapshot telemetry for UI
        uint32_t repSpp = 0;
        uint32_t repActiveW = 0;
        uint32_t repActiveH = 0;
        uint32_t repTileIdx = 0;
        uint32_t repTileCount = 1;
        int repBounce = 0;
        int repMaxBounce = 0;
        std::string repMode;
        float repSliceMs = 0.0f;
        float repEstFullMs = 0.0f;
        float repMrays = 0.0f;
        std::string repDenoiseBackend;
        float repDenoiseMs = 0.0f;
        bool repBusyLoading = false;
        uint32_t repConvPixels = 0u;
        uint32_t repTotalPixels = 0u;
        bool repAllConverged = false;
        std::string repExportMsg;
        {
            std::lock_guard<std::mutex> lock(telem.mtx);
            repSpp = telem.completedSpp;
            repActiveW = telem.activeWidth;
            repActiveH = telem.activeHeight;
            repTileIdx = telem.activeTileIdx;
            repTileCount = telem.activeTileCount;
            repBounce = telem.activeBounce;
            repMaxBounce = telem.maxBounce;
            repMode = telem.modeLabel;
            repSliceMs = telem.lastSliceMs;
            repEstFullMs = telem.estFullResMs;
            repMrays = telem.mraysPerSec;
            repDenoiseBackend = telem.denoiseBackend;
            repDenoiseMs = telem.denoiseMs;
            repBusyLoading = telem.isBusyLoading;
            repConvPixels = telem.convergedPixels;
            repTotalPixels = telem.totalPixels;
            repAllConverged = telem.allConverged;
            repExportMsg = telem.exportMsg;
        }

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        bool resetChanged = false;
        bool displayChanged = false;
        bool envChanged = false;
        bool sliderInteracting = false;
        std::vector<RenderCommand> pendingCmds;

        ImGui::SetNextWindowPos(ImVec2(12.0f, 12.0f), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(375.0f, 590.0f), ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Momonga Telemetry & Controls")) {
            ImGui::Text("GPU: %s", devProp.name);
            ImGui::Text("UI: %.1f FPS | Viewport: %u x %u", io.Framerate, width, height);
            ImGui::Text("Renderer: %s (%u x %u)", repMode.c_str(), repActiveW, repActiveH);
            if (repTileCount > 1u) {
                ImGui::Text("SPP: %u (Tile %u/%u) | Slice: %.2f ms (Est: %.1f ms)", repSpp,
                            repTileIdx, repTileCount, repSliceMs, repEstFullMs);
            } else if (repMaxBounce > 0) {
                ImGui::Text("SPP: %u (Bounce %d/%d) | Slice: %.2f ms (Est: %.1f ms)", repSpp,
                            repBounce, repMaxBounce, repSliceMs, repEstFullMs);
            } else {
                ImGui::Text("SPP: %u | Sample: %.2f ms", repSpp, repSliceMs);
            }
            ImGui::Text("Throughput: %.2f Mrays/s", repMrays);
            if (adaptiveEnabled && repTotalPixels > 0u) {
                float pct =
                    100.0f * static_cast<float>(repConvPixels) / static_cast<float>(repTotalPixels);
                ImGui::Text("Adaptive: %.1f%% converged (%u/%u)%s", pct, repConvPixels,
                            repTotalPixels, repAllConverged ? " [Done]" : "");
            }

            if (cachedSceneRev > 0u) {
                ImGui::Text("%s: %u nodes, %u tris (%.1f ms%s)", cachedBackendName.c_str(),
                            cachedBvhStats.nodeCount, cachedBvhStats.triCount,
                            cachedBvhStats.buildTimeMs, cachedFromCache ? ", cached" : "");
                if (cachedIsTwoLevel) {
                    ImGui::Text("TLAS: %u instances (%u unique -> %u eff)", cachedInstanceCount,
                                cachedUniqueTriCount, cachedBvhStats.triCount);
                }
                double texMb = static_cast<double>(cachedTexVramBytes) / (1024.0 * 1024.0);
                ImGui::Text("Lights: %u (+%u punctual) | Tex: %u (%.1f MB)", cachedLightCount,
                            cachedPunctualCount, cachedTexCount, texMb);
                const char* envMode = cachedHasEnvMap ? "HDR" : (cachedEnableSky ? "Sky" : "None");
                ImGui::Text("Env: %s | Denoiser: %s (%.1f ms)", envMode, repDenoiseBackend.c_str(),
                            repDenoiseMs);
            } else {
                ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.3f, 1.0f), "Building initial scene...");
            }
            ImGui::Separator();

            ImGui::BeginDisabled(repBusyLoading);
#if defined(PBRT_HAS_OPTIX)
            const char* backendLabels[] = {"OptiX (RT Cores)", "CWBVH8 (CUDA)"};
            int backendIdx = cachedUsingOptix ? 0 : 1;
            if (ImGui::Combo("Ray Backend", &backendIdx, backendLabels, 2)) {
                RenderCommand c;
                c.type = RenderCommandType::kSwitchBackend;
                c.backend = (backendIdx == 0) ? RayTraceBackend::kOptiX : RayTraceBackend::kCWBVH8;
                c.path = scenePathBuf;
                c.useBvhCache = useBvhCache;
                pendingCmds.push_back(std::move(c));
            }
#endif
            const char* sceneNames[] = {"Cornell Box", "Material Showcase", "Many Lights (64)",
                                        "Volumes & Fire", "Full Feature Showcase"};
            int scIdx = static_cast<int>(currentSceneId);
            if (ImGui::Combo("Builtin Scene", &scIdx, sceneNames, 5)) {
                currentSceneId = static_cast<BuiltinSceneId>(scIdx);
                RenderCommand c;
                c.type = RenderCommandType::kLoadBuiltin;
                c.builtinId = currentSceneId;
                c.maxTexRes = currentMaxTexRes;
                pendingCmds.push_back(std::move(c));
            }
            if (cachedHasAnimation) {
                if (cachedAnimClipNames.size() > 1u) {
                    std::vector<const char*> clipCStrs;
                    clipCStrs.reserve(cachedAnimClipNames.size());
                    for (const std::string& nm : cachedAnimClipNames) {
                        clipCStrs.push_back(nm.c_str());
                    }
                    if (ImGui::Combo("Anim Clip", &uiAnimClipIdx, clipCStrs.data(),
                                     static_cast<int>(clipCStrs.size()))) {
                        RenderCommand c;
                        c.type = RenderCommandType::kSetAnimTime;
                        c.animTime = animTimeUi;
                        c.animClipIdx = uiAnimClipIdx;
                        c.skinningMode = uiSkinningMode;
                        pendingCmds.push_back(std::move(c));
                    }
                }
                const char* skinModes[] = {"Linear Blend (LBS)", "Dual Quaternion (DQS)"};
                if (ImGui::Combo("Skinning", &uiSkinningMode, skinModes, 2)) {
                    RenderCommand c;
                    c.type = RenderCommandType::kSetAnimTime;
                    c.animTime = animTimeUi;
                    c.animClipIdx = uiAnimClipIdx;
                    c.skinningMode = uiSkinningMode;
                    pendingCmds.push_back(std::move(c));
                }
                float maxT = std::max(0.1f, cachedAnimDuration);
                if (ImGui::SliderFloat("Anim Time", &animTimeUi, 0.0f, maxT, "%.2f s")) {
                    RenderCommand c;
                    c.type = RenderCommandType::kSetAnimTime;
                    c.animTime = animTimeUi;
                    c.animClipIdx = uiAnimClipIdx;
                    c.skinningMode = uiSkinningMode;
                    pendingCmds.push_back(std::move(c));
                }
            }
            ImGui::InputText("Scene File", scenePathBuf, sizeof(scenePathBuf));
            if (ImGui::Button("Load")) {
                RenderCommand c;
                c.type = RenderCommandType::kLoadFile;
                c.path = scenePathBuf;
                c.envPath = envPathBuf;
                c.maxTexRes = currentMaxTexRes;
                c.useBvhCache = useBvhCache;
                pendingCmds.push_back(std::move(c));
            }
            ImGui::SameLine();
            if (ImGui::Button("Append")) {
                RenderCommand c;
                c.type = RenderCommandType::kAppendFile;
                c.path = scenePathBuf;
                c.maxTexRes = currentMaxTexRes;
                pendingCmds.push_back(std::move(c));
            }
            if (ImGui::Combo("Max Tex Res", &maxTexResIdx, kMaxTexResLabels, 5)) {
                currentMaxTexRes = kMaxTexResChoices[maxTexResIdx];
            }
            ImGui::Checkbox("Auto BVH Cache", &useBvhCache);
            if (!cachedCameras.empty()) {
                std::vector<const char*> camLabels;
                camLabels.reserve(cachedCameras.size());
                for (const auto& c : cachedCameras) {
                    camLabels.push_back(c.name.c_str());
                }
                if (ImGui::Combo("Scene Camera", &activeCamIdx, camLabels.data(),
                                 static_cast<int>(camLabels.size()))) {
                    camCtrl.Reset(cachedCameras[activeCamIdx].params);
                    camChanged = true;
                }
            }
            ImGui::InputText("Env Map", envPathBuf, sizeof(envPathBuf));
            ImGui::SameLine();
            if (ImGui::Button("Set Env")) {
                RenderCommand c;
                c.type = RenderCommandType::kLoadEnv;
                c.path = envPathBuf;
                pendingCmds.push_back(std::move(c));
            }
            ImGui::EndDisabled();

            if (cachedHasEnvMap) {
                if (ImGui::SliderFloat("Env Intensity", &envIntensity, 0.0f, 5000.0f, "%.2f",
                                       ImGuiSliderFlags_Logarithmic)) {
                    envChanged = true;
                    resetChanged = true;
                }
                if (ImGui::IsItemActive()) sliderInteracting = true;

                if (ImGui::SliderFloat("Env Rotation", &envRotDeg, -180.0f, 180.0f, "%.1f deg")) {
                    envChanged = true;
                    resetChanged = true;
                }
                if (ImGui::IsItemActive()) sliderInteracting = true;
            }

            if (ImGui::SliderInt("Max Bounces", &uiSettings.maxDepth, 1, 64)) {
                resetChanged = true;
            }
            if (ImGui::SliderInt("Volume Max Depth", &uiSettings.volumeMaxDepth, 0, 64)) {
                resetChanged = true;
            }
            if (ImGui::SliderInt("RR Start Depth", &uiSettings.rrStartDepth, 1, 32)) {
                resetChanged = true;
            }
            if (ImGui::Checkbox("Equiangular Sampling", &uiSettings.enableEquiangular)) {
                resetChanged = true;
            }

            if (ImGui::Checkbox("AI Denoise", &enableDenoise)) {
                displayChanged = true;
                if (enableDenoise && uiSettings.aovMode == AOVViewMode::kBeauty) {
                    uiSettings.aovMode = AOVViewMode::kDenoised;
                } else if (!enableDenoise && uiSettings.aovMode == AOVViewMode::kDenoised) {
                    uiSettings.aovMode = AOVViewMode::kBeauty;
                }
            }
            ImGui::SameLine();
            ImGui::Checkbox("Pause", &pauseRender);
            ImGui::SameLine();
            if (ImGui::Checkbox("VSync (UI)", &vsyncEnabled)) {
                glfwSwapInterval(vsyncEnabled ? 1 : 0);
            }
            const char* denoiserNames[] = {"Auto (OptiX AI)", "OptiX AI (GPU)", "OIDN"};
            if (ImGui::Combo("Denoiser", &denoiserIdx, denoiserNames, 3)) {
                RenderCommand c;
                c.type = RenderCommandType::kSwitchDenoiser;
                c.denoiserPref = static_cast<DenoiserBackendPref>(denoiserIdx);
                pendingCmds.push_back(std::move(c));
            }
            if (ImGui::Checkbox("ReSTIR DI", &uiSettings.enableRestirDI)) {
                resetChanged = true;
            }
            ImGui::SameLine();
            if (ImGui::Checkbox("ReSTIR GI", &uiSettings.enableRestirGI)) {
                resetChanged = true;
            }
            if (ImGui::Checkbox("Path Guiding", &uiSettings.enablePathGuiding)) {
                resetChanged = true;
            }
            ImGui::SameLine();
            if (ImGui::Checkbox("SMS Caustics", &uiSettings.enableSmsCaustics)) {
                resetChanged = true;
            }
            ImGui::SameLine();
            if (ImGui::Checkbox("Hero Spectral", &uiSettings.enableSpectral)) {
                resetChanged = true;
            }
            if (ImGui::SliderFloat("HDR Bloom", &uiSettings.bloomStrength, 0.0f, 1.0f, "%.2f")) {
                displayChanged = true;
            }
            if (ImGui::Checkbox("Adaptive Sampling", &adaptiveEnabled)) {
                uiSettings.adaptiveThreshold = adaptiveEnabled ? adaptiveThresh : 0.0f;
                resetChanged = true;
            }
            if (adaptiveEnabled) {
                if (ImGui::SliderFloat("Adaptive Noise", &adaptiveThresh, 0.005f, 0.05f, "%.3f")) {
                    uiSettings.adaptiveThreshold = adaptiveThresh;
                    resetChanged = true;
                }
                int minSppVal = static_cast<int>(uiSettings.adaptiveMinSpp);
                if (ImGui::SliderInt("Adaptive Min SPP", &minSppVal, 2, 64)) {
                    uiSettings.adaptiveMinSpp = static_cast<uint32_t>(minSppVal);
                    resetChanged = true;
                }
            }
            const char* samplerNames[] = {"ZSobol (Blue Noise)", "Owen Sobol", "Independent"};
            int smpIdx = static_cast<int>(uiSettings.samplerType);
            if (ImGui::Combo("Sampler", &smpIdx, samplerNames, 3)) {
                uiSettings.samplerType = static_cast<SamplerType>(smpIdx);
                resetChanged = true;
            }
            if (ImGui::Checkbox("Sort Bounce Rays", &uiSettings.sortRays)) {
                resetChanged = true;
            }
            const char* filterNames[] = {"Box", "Gaussian", "Mitchell", "Blackman-Harris"};
            int fltIdx = static_cast<int>(uiSettings.pixelFilter);
            if (ImGui::Combo("Pixel Filter", &fltIdx, filterNames, 4)) {
                uiSettings.pixelFilter = static_cast<PixelFilterType>(fltIdx);
                uiSettings.filterRadius =
                    (uiSettings.pixelFilter == PixelFilterType::kBox)
                        ? 0.5f
                        : ((uiSettings.pixelFilter == PixelFilterType::kMitchell) ? 2.0f : 1.5f);
                resetChanged = true;
            }
            if (ImGui::SliderFloat("Filter Radius", &uiSettings.filterRadius, 0.25f, 3.0f,
                                   "%.2f px")) {
                resetChanged = true;
            }
            if (uiSettings.pixelFilter == PixelFilterType::kGaussian) {
                if (ImGui::SliderFloat("Gaussian Sigma", &uiSettings.filterSigma, 0.15f, 1.5f,
                                       "%.2f")) {
                    resetChanged = true;
                }
            } else if (uiSettings.pixelFilter == PixelFilterType::kMitchell) {
                if (ImGui::SliderFloat("Mitchell B", &uiSettings.filterB, 0.0f, 1.0f, "%.2f")) {
                    resetChanged = true;
                }
                if (ImGui::SliderFloat("Mitchell C", &uiSettings.filterC, 0.0f, 1.0f, "%.2f")) {
                    resetChanged = true;
                }
            }
            if (ImGui::SliderFloat("Indirect Clamp", &uiSettings.indirectClamp, 0.0f, 50.0f,
                                   "%.1f (0=off)")) {
                resetChanged = true;
            }

            if (ImGui::CollapsingHeader("Subdivision & Displacement")) {
                const char* schemeNames[] = {"Catmull-Clark", "Loop", "None"};
                ImGui::Combo("Subdiv Scheme", &uiSubdivSchemeIdx, schemeNames, 3);
                ImGui::SliderInt("Subdiv Levels", &uiSubdivLevels, 0, 4);
                ImGui::Checkbox("Adaptive Screen-Space", &uiAdaptiveSubdiv);
                if (uiAdaptiveSubdiv) {
                    ImGui::SliderFloat("Target Edge (px)", &uiAdaptiveTargetPx, 1.0f, 32.0f,
                                       "%.1f px");
                }
                ImGui::InputText("Disp Map", uiDispMapBuf, sizeof(uiDispMapBuf));
                ImGui::SliderFloat("Disp Scale", &uiDispScale, -1.0f, 2.0f, "%.3f");
                ImGui::SliderFloat("Disp Midlevel", &uiDispMidlevel, 0.0f, 1.0f, "%.3f");
                ImGui::Checkbox("Vector Displacement", &uiDispVector);
                if (ImGui::Button("Apply Subdiv / Displace")) {
                    RenderCommand c;
                    c.type = RenderCommandType::kApplySubdivDisplace;
                    c.maxTexRes = currentMaxTexRes;
                    c.geometryOverrides.subdivScheme =
                        (uiSubdivSchemeIdx == 1)
                            ? "loop"
                            : ((uiSubdivSchemeIdx == 2) ? "none" : "catmullclark");
                    c.geometryOverrides.subdivLevels =
                        static_cast<uint32_t>(std::max(0, uiSubdivLevels));
                    c.geometryOverrides.adaptiveSubdiv = uiAdaptiveSubdiv;
                    c.geometryOverrides.adaptiveTargetPx = uiAdaptiveTargetPx;
                    c.geometryOverrides.displacementMap = uiDispMapBuf;
                    c.geometryOverrides.displacementScale = uiDispScale;
                    c.geometryOverrides.displacementMidlevel = uiDispMidlevel;
                    c.geometryOverrides.displacementVector = uiDispVector;
                    pendingCmds.push_back(std::move(c));
                }
            }

            if (ImGui::CollapsingHeader("Interactivity Tuning")) {
                ImGui::Checkbox("Dynamic Interactivity", &dynamicInteractive);
                ImGui::SliderFloat("GPU Slice Budget", &targetSliceMs, 4.0f, 60.0f, "%.1f ms");
                ImGui::SliderInt("Interactive Bounces", &interactiveMaxDepth, 1, 8);
                ImGui::SliderFloat("Min Interactive Scale", &minInteractiveScale, 0.125f, 1.0f,
                                   "%.3f");
            }

            const char* aovNames[] = {
                "Beauty",       "Denoised",       "Albedo AOV", "Normal AOV",
                "Depth Z",      "World Pos",      "Roughness",  "Metallic",
                "Object ID",    "Direct",         "Indirect",   "Motion Vec",
                "Sample Count", "Adaptive Error", "Volume",     "Volume Scatter"};
            int aovIdx = static_cast<int>(uiSettings.aovMode);
            if (ImGui::Combo("View AOV", &aovIdx, aovNames, 16)) {
                uiSettings.aovMode = static_cast<AOVViewMode>(aovIdx);
                displayChanged = true;
            }

            const char* tmNames[] = {"ACES Filmic", "Reinhard", "Linear Clamp", "AgX",
                                     "PBR Neutral"};
            int tmIdx = static_cast<int>(uiSettings.tonemap);
            if (ImGui::Combo("Tonemap", &tmIdx, tmNames, 5)) {
                uiSettings.tonemap = static_cast<TonemapMode>(tmIdx);
                displayChanged = true;
            }
            if (ImGui::SliderFloat("Exposure", &uiSettings.exposure, -14.0f, 8.0f, "%.2f EV")) {
                displayChanged = true;
            }
            if (ImGui::SliderFloat("Camera FOV", &camCtrl.vfovDeg, 10.0f, 120.0f, "%.1f deg")) {
                camCtrl.modified = true;
                camChanged = true;
            }
            if (ImGui::IsItemActive()) sliderInteracting = true;

            if (ImGui::SliderFloat("Lens Radius", &camCtrl.lensRadius, 0.0f, 0.3f, "%.3f")) {
                camCtrl.modified = true;
                camChanged = true;
            }
            if (ImGui::IsItemActive()) sliderInteracting = true;

            if (ImGui::SliderFloat("Focal Distance", &camCtrl.focalDistance, 0.1f, 200.0f, "%.2f",
                                   ImGuiSliderFlags_Logarithmic)) {
                camCtrl.modified = true;
                camChanged = true;
            }
            if (ImGui::IsItemActive()) sliderInteracting = true;

            if (ImGui::Button("Reset Camera")) {
                const CameraParams& resetCam =
                    (activeCamIdx >= 0 && static_cast<size_t>(activeCamIdx) < cachedCameras.size())
                        ? cachedCameras[activeCamIdx].params
                        : cachedDefaultCam;
                camCtrl.Reset(resetCam);
                camChanged = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Save PNG")) {
                RenderCommand c;
                c.type = RenderCommandType::kSavePng;
                pendingCmds.push_back(std::move(c));
            }
            ImGui::SameLine();
            if (ImGui::Button("Save EXR")) {
                RenderCommand c;
                c.type = RenderCommandType::kSaveExr;
                pendingCmds.push_back(std::move(c));
            }
            if (!repExportMsg.empty()) {
                ImGui::TextColored(ImVec4(0.4f, 1.0f, 0.5f, 1.0f), "%s", repExportMsg.c_str());
            }
            ImGui::Separator();
            ImGui::TextWrapped(
                "Controls: Left-drag Orbit | Right-drag Pan | Scroll Zoom | WASD+QE Fly "
                "(Shift=Fast, Ctrl=Slow)");
        }
        ImGui::End();

        // Publish updated controls to render thread
        {
            bool interactingAny = isInteractingNow || sliderInteracting;
            std::lock_guard<std::mutex> lock(ctrl.mtx);
            if (resized) {
                ctrl.width = width;
                ctrl.height = height;
                ++ctrl.resizeGen;
            }
            if (camChanged) {
                ctrl.camera = camCtrl.Current();
                ++ctrl.camGen;
            }
            if (resetChanged) {
                ++ctrl.renderResetGen;
            }
            if (displayChanged) {
                ++ctrl.displayGen;
            }
            if (envChanged) {
                ctrl.envIntensity = envIntensity;
                ctrl.envRotDeg = envRotDeg;
                ++ctrl.envGen;
            }
            ctrl.settings = uiSettings;
            ctrl.enableDenoise = enableDenoise;
            ctrl.pauseRender = pauseRender;
            ctrl.dynamicInteractive = dynamicInteractive;
            ctrl.targetSliceMs = targetSliceMs;
            ctrl.interactiveMaxDepth = interactiveMaxDepth;
            ctrl.minInteractiveScale = minInteractiveScale;
            ctrl.interacting = interactingAny;
            if (interactingAny || camChanged || sliderInteracting) {
                ctrl.lastInteractTime = now;
            }
            for (auto& c : pendingCmds) {
                ctrl.commands.push_back(std::move(c));
            }
        }
        ctrl.cv.notify_all();

        ImGui::Render();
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
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}

} // namespace pbrt
