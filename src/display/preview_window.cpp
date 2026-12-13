#include "display/preview_window.hpp"

#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "denoise/denoiser.hpp"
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
        c.motionKeyframes.clear();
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
    kSaveMultiLayerExr,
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

ControlSnapshot ReadControlSnapshot(SharedControlState& ctrl) {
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
    std::vector<std::vector<Vec3f>> triKeyVerts;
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
                      int preferredCamIdx, bool resetCamera, uint32_t renderWidth = 0u,
                      uint32_t renderHeight = 0u, const RenderSettings* initialSettings = nullptr) {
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
    dst.textureCount = res.TextureCount();
    dst.textureVramBytes = res.TextureVramBytes();
    dst.hasEnvMap = res.HasEnvMap();
    dst.enableSky = sd.enableSky;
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
}

struct RenderWorkerContext {
    SharedControlState& ctrl;
    SharedTelemetry& telem;
    SharedSceneInfo& sceneInfo;
    DisplayExchange& displayExchange;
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
    uint64_t& seenResizeGen;
    bool& prevEnableDenoise;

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

    void PublishStepTelemetry(uint32_t tileIdx, uint32_t tileCount, int activeBounce, int maxBounce,
                              std::string modeLabel, float sliceMs, bool updateEstFull,
                              bool updateMrays, float mraysPerSec, bool denoised,
                              bool updateConvergence) {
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
            if (updateEstFull) {
                d.estFullResMs = session.emaFullResMs;
            }
            if (updateMrays) {
                d.mraysPerSec = mraysPerSec;
            }
            d.hasDenoised = denoised;
            if (updateConvergence) {
                d.convergedPixels = session.convergedPixels;
                d.totalPixels = session.totalPixels;
                d.allConverged = session.allConverged;
            }
        });
    }
};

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

void HandleRenderCommand(RenderWorkerContext& ctx, const RenderCommand& cmd,
                         const ControlSnapshot& snap) {
    if (cmd.type == RenderCommandType::kLoadBuiltin || cmd.type == RenderCommandType::kLoadFile ||
        cmd.type == RenderCommandType::kAppendFile || cmd.type == RenderCommandType::kLoadEnv ||
        cmd.type == RenderCommandType::kSwitchBackend ||
        cmd.type == RenderCommandType::kApplySubdivDisplace) {
        ctx.telem.SetLoading(true, "Loading...");
        CUDA_CHECK(cudaStreamSynchronize(ctx.renderStream));

        if (cmd.type == RenderCommandType::kLoadBuiltin) {
            ctx.currentBuiltinId = cmd.builtinId;
            ctx.sceneData = CreateBuiltinScene(ctx.currentBuiltinId);
            ctx.sceneData.SetPrimaryEnvIntensity(snap.envIntensity);
            ctx.sceneData.SetPrimaryEnvRotationDeg(snap.envRotDeg);
            ctx.subdivSource = SubdivSourceGeometry{};
            ctx.sceneRes.Build(ctx.sceneData, cmd.maxTexRes, std::string(), ctx.activeBackend,
                               ctx.useGpuLbvh);
            {
                std::lock_guard<std::mutex> lock(ctx.ctrl.mtx);
                ctx.ctrl.camera = ctx.sceneData.ActiveCamera();
                ctx.seenCamGen = ++ctx.ctrl.camGen;
            }
            PublishSceneInfo(ctx.sceneInfo, ctx.sceneData, ctx.sceneRes,
                             static_cast<int>(ctx.sceneData.ActiveCameraIndex()), true);
            ctx.ResetAfterSceneChange(true, true);
        } else if (cmd.type == RenderCommandType::kLoadFile) {
            SceneData loaded;
            if (LoadSceneFromFile(cmd.path, &loaded)) {
                ctx.sceneData = std::move(loaded);
                if (!ctx.sceneData.HasEnvMap() && !cmd.envPath.empty()) {
                    HostEnvMap em;
                    if (LoadEnvMapFromFile(cmd.envPath, &em)) {
                        ctx.sceneData.SetPrimaryEnvMap(std::move(em), cmd.envPath);
                    }
                }
                ctx.sceneData.SetPrimaryEnvIntensity(snap.envIntensity);
                ctx.sceneData.SetPrimaryEnvRotationDeg(snap.envRotDeg);
                ctx.subdivSource = SubdivSourceGeometry{};
                std::string cachePath = cmd.useBvhCache ? (cmd.path + ".bvhcache") : std::string();
                ctx.sceneRes.Build(ctx.sceneData, cmd.maxTexRes, cachePath, ctx.activeBackend,
                                   ctx.useGpuLbvh);
                {
                    std::lock_guard<std::mutex> lock(ctx.ctrl.mtx);
                    ctx.ctrl.camera = ctx.sceneData.ActiveCamera();
                    ctx.seenCamGen = ++ctx.ctrl.camGen;
                }
                PublishSceneInfo(ctx.sceneInfo, ctx.sceneData, ctx.sceneRes,
                                 static_cast<int>(ctx.sceneData.ActiveCameraIndex()), true);
                ctx.ResetAfterSceneChange(true, true);
                ctx.telem.SetExportMessage("Loaded " + ctx.sceneData.name);
            } else {
                ctx.telem.SetExportMessage("Failed to load scene");
            }
        } else if (cmd.type == RenderCommandType::kAppendFile) {
            if (AppendSceneFromFile(cmd.path, &ctx.sceneData)) {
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
            std::string cachePath =
                (cmd.useBvhCache && !cmd.path.empty()) ? (cmd.path + ".bvhcache") : "";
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
                                           std::to_string(ctx.sceneData.mesh.geom.size()) +
                                           " tris)");
            } else {
                prevActive.RestoreInto(&ctx.sceneData);
                ctx.telem.SetExportMessage("Subdiv/displace failed");
            }
        }

        ctx.telem.SetLoading(false);
    } else if (cmd.type == RenderCommandType::kSwitchDenoiser) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.renderStream));
        ctx.denoiser.SetPreference(cmd.denoiserPref);
        ctx.session.ResetDenoiserState();
        ctx.denoiser.ResetTemporalHistory();
        ctx.telem.Update([&](TelemetryData& d) {
            d.denoiseBackend = ctx.denoiser.BackendName();
            d.hasDenoised = false;
        });
        ctx.telem.SetExportMessage("Denoiser: " + ctx.denoiser.BackendName());
    } else if (cmd.type == RenderCommandType::kSetAnimTime) {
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
        ctx.session.ResetProgress(true, true);
        ctx.denoiser.ResetTemporalHistory();
        ctx.integrator.ClearRestirHistoryAsync();
        ctx.integrator.ResetFilmAsync();
    } else if (cmd.type == RenderCommandType::kSavePng) {
        if (EnsureFullResForExport(ctx, snap)) {
            const std::string fname =
                SanitizeOutputStem(ctx.sceneData.name, ctx.currentBuiltinId) + "_preview.png";
            const bool saved =
                snap.png16
                    ? ExportFilmPng16(fname, ctx.integrator, ctx.session.fullWidth,
                                      ctx.session.fullHeight, snap.settings,
                                      ctx.session.hasDenoised)
                    : ExportFilmPng(fname, ctx.integrator, ctx.session.fullWidth,
                                    ctx.session.fullHeight, snap.settings, ctx.session.hasDenoised);
            if (saved) {
                ctx.telem.SetExportMessage("Saved " + fname + (snap.png16 ? " (16-bit)" : ""));
            } else {
                ctx.telem.SetExportMessage("Failed to save " + fname);
            }
        }
    } else if (cmd.type == RenderCommandType::kSaveExr ||
               cmd.type == RenderCommandType::kSaveMultiLayerExr) {
        if (EnsureFullResForExport(ctx, snap)) {
            const bool multi = (cmd.type == RenderCommandType::kSaveMultiLayerExr);
            const bool useDenoised =
                (snap.settings.aovMode == AOVViewMode::kDenoised && ctx.session.hasDenoised);
            ExrWriteOptions exrOpts = snap.exrOptions;
            exrOpts.multilayer = multi;
            exrOpts.bakeBloom = snap.settings.bloomBakeExr;
            exrOpts.includeAlpha =
                snap.settings.transparentBackground || ctx.integrator.Film().passBuffers.HasAlpha();
            exrOpts.colorSpace = snap.settings.colorMgmt.outputColorSpace;

            const ExrMetadata meta = BuildExrMetadata(
                snap.camera, ctx.session.fullWidth, ctx.session.fullHeight, ctx.sceneData.name,
                EnumCliName(kIntegratorTypeDescriptors, snap.settings.integrator),
                ctx.sceneRes.BackendName(), ctx.denoiser.BackendName(),
                EnumCliName(kTonemapModeDescriptors, snap.settings.tonemap),
                snap.settings.colorMgmt.outputColorSpace, ctx.session.completedSpp,
                snap.settings.maxDepth, ctx.session.emaFullResMs, snap.settings.exposure,
                snap.settings.bloomStrength,
                exrOpts.bakeBloom && snap.settings.bloomStrength > 0.0f);

            const std::string fname = SanitizeOutputStem(ctx.sceneData.name, ctx.currentBuiltinId) +
                                      (multi ? "_multilayer.exr" : "_preview.exr");
            if (ExportFilmExr(fname, ctx.integrator, ctx.session.fullWidth, ctx.session.fullHeight,
                              snap.settings, useDenoised, exrOpts, &meta)) {
                ctx.telem.SetExportMessage("Saved " + fname);
            } else {
                ctx.telem.SetExportMessage("Failed to save " + fname);
            }
        }
    }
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
        ctx.integrator.TonemapToRGBA8Async(ctx.resolvedRgba.Data(), sess.fullWidth, sess.fullHeight,
                                           interSettings, false, false);
        ctx.displayExchange.PublishFrame(ctx.resolvedRgba, sess.fullWidth, sess.fullHeight,
                                         ctx.renderStream);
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
        ctx.integrator.TonemapToRGBA8Async(ctx.resolvedRgba.Data(), sess.fullWidth, sess.fullHeight,
                                           dispInterSettings, interDenoised, false);
        ctx.displayExchange.PublishFrame(ctx.resolvedRgba, sess.fullWidth, sess.fullHeight,
                                         ctx.renderStream);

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
            d.mraysPerSec = st.mraysPerSec;
            d.hasDenoised = interDenoised;
            if (interDenoised) {
                d.denoiseMs = ctx.denoiser.LastDenoiseMs();
            }
        });
    } else if (!sess.TryStartInteractiveRefinement()) {
        std::unique_lock<std::mutex> lock(ctx.ctrl.mtx);
        ctx.ctrl.cv.wait_for(lock, std::chrono::milliseconds(5), [&]() {
            return ctx.ctrl.shutdown || ctx.ctrl.camGen != ctx.seenCamGen ||
                   ctx.ctrl.renderResetGen != ctx.seenResetGen || !ctx.ctrl.commands.empty();
        });
    }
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
        });
    } else if (displayChanged) {
        if (sess.filmDirtyForResolve && sess.AtSampleBoundary()) {
            ctx.integrator.ResolveAOVsAsync();
            sess.filmDirtyForResolve = false;
        }
        const bool preserveEmpty = (sess.completedSpp == 0u && sess.activeWidth == sess.fullWidth &&
                                    sess.activeHeight == sess.fullHeight);
        ctx.integrator.TonemapToRGBA8Async(ctx.resolvedRgba.Data(), sess.fullWidth, sess.fullHeight,
                                           snap.settings, sess.hasDenoised, preserveEmpty);
        ctx.displayExchange.PublishFrame(ctx.resolvedRgba, sess.fullWidth, sess.fullHeight,
                                         ctx.renderStream);
        sess.MarkPublished(ProgressiveRenderSession::Clock::now());
    }

    if (snap.settings.adaptiveThreshold > 0.0f && sess.AtSampleBoundary() && sess.allConverged) {
        if (sess.filmDirtyForResolve) {
            ctx.integrator.ResolveAOVsAsync();
            ctx.integrator.TonemapToRGBA8Async(ctx.resolvedRgba.Data(), sess.fullWidth,
                                               sess.fullHeight, snap.settings, sess.hasDenoised,
                                               false);
            ctx.displayExchange.PublishFrame(ctx.resolvedRgba, sess.fullWidth, sess.fullHeight,
                                             ctx.renderStream);
            sess.MarkPublished(ProgressiveRenderSession::Clock::now());
        }
        ctx.telem.SetModeLabel("Converged (Idle)");
        std::unique_lock<std::mutex> lock(ctx.ctrl.mtx);
        ctx.ctrl.cv.wait_for(lock, std::chrono::milliseconds(16), [&]() {
            return ctx.ctrl.shutdown || ctx.ctrl.camGen != ctx.seenCamGen ||
                   ctx.ctrl.renderResetGen != ctx.seenResetGen ||
                   ctx.ctrl.displayGen != ctx.seenDisplayGen ||
                   ctx.ctrl.resizeGen != ctx.seenResizeGen || !ctx.ctrl.commands.empty();
        });
        return;
    }

    const bool denoiseToggledOn = snap.enableDenoise && !ctx.prevEnableDenoise;
    ctx.prevEnableDenoise = snap.enableDenoise;
    if (sess.ShouldDenoiseNow(snap.enableDenoise, ctx.denoiser.IsReady(), ctx.denoiser.UsingOptiX(),
                              denoiseToggledOn, now, snap.lastInteractTime)) {
        ctx.telem.SetModeLabel("Denoising");
        if (sess.filmDirtyForResolve) {
            ctx.integrator.ResolveAOVsAsync();
            sess.filmDirtyForResolve = false;
        }
        if (!ctx.denoiser.UsingOptiX()) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.renderStream));
        }
        const bool ok = ctx.denoiser.Denoise(
            sess.fullWidth, sess.fullHeight, ctx.integrator.Film().linearColor.Data(),
            ctx.integrator.Film().linearAlbedo.Data(), ctx.integrator.Film().linearNormal.Data(),
            ctx.integrator.Film().denoisedColor.Data(), ctx.renderStream,
            ctx.integrator.Film().linearMotion.Data(), !sess.hasTemporalDenoise);
        ControlSnapshot postSnap = ReadControlSnapshot(ctx.ctrl);
        const bool stillValid = !postSnap.shutdown && postSnap.camGen == ctx.seenCamGen &&
                                postSnap.renderResetGen == ctx.seenResetGen &&
                                postSnap.resizeGen == ctx.seenResizeGen;
        if (stillValid && ok) {
            sess.RecordDenoiseSuccess(ProgressiveRenderSession::Clock::now());
            ctx.integrator.SyncMotionCamera();
            ctx.integrator.TonemapToRGBA8Async(ctx.resolvedRgba.Data(), sess.fullWidth,
                                               sess.fullHeight, postSnap.settings, true, false);
            ctx.displayExchange.PublishFrame(ctx.resolvedRgba, sess.fullWidth, sess.fullHeight,
                                             ctx.renderStream);
            ctx.telem.Update([&](TelemetryData& d) {
                d.denoiseMs = ctx.denoiser.LastDenoiseMs();
                d.hasDenoised = true;
            });
        }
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
            ctx.integrator.ResolveAOVsAsync();
            ctx.integrator.TonemapToRGBA8Async(ctx.resolvedRgba.Data(), sess.fullWidth,
                                               sess.fullHeight, snap.settings, sess.hasDenoised,
                                               false);
            ctx.displayExchange.PublishFrame(ctx.resolvedRgba, sess.fullWidth, sess.fullHeight,
                                             ctx.renderStream);
            sess.MarkPublished(ProgressiveRenderSession::Clock::now());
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
            ctx.integrator.ResolveAOVsAsync();
            ctx.integrator.TonemapToRGBA8Async(ctx.resolvedRgba.Data(), sess.fullWidth,
                                               sess.fullHeight, snap.settings, sess.hasDenoised,
                                               false);
            ctx.displayExchange.PublishFrame(ctx.resolvedRgba, sess.fullWidth, sess.fullHeight,
                                             ctx.renderStream);
            sess.MarkPublished(publishNowTime);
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
                ctx.integrator.ResolveAOVsAsync();
                ctx.integrator.TonemapToRGBA8Async(ctx.resolvedRgba.Data(), sess.fullWidth,
                                                   sess.fullHeight, snap.settings, sess.hasDenoised,
                                                   false);
                ctx.displayExchange.PublishFrame(ctx.resolvedRgba, sess.fullWidth, sess.fullHeight,
                                                 ctx.renderStream);
                sess.MarkPublished(publishNowTime);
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

void RenderWorkerMain(const LaunchOptions& opts, SharedControlState& ctrl, SharedTelemetry& telem,
                      SharedSceneInfo& sceneInfo, DisplayExchange& displayExchange) {
    CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t renderStream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&renderStream, cudaStreamNonBlocking));

    BuiltinSceneId currentBuiltinId = opts.initialScene;
    SceneSessionLoadParams loadParams;
    loadParams.builtinScene = currentBuiltinId;
    loadParams.sceneFiles = opts.sceneFiles;
    loadParams.lighting = opts.lighting;
    loadParams.camera = opts.camera;
    loadParams.geometry = opts.geometryOverrides;
    loadParams.loader = opts.loader;
    loadParams.animTime = opts.animTime;
    loadParams.width = opts.width;
    loadParams.height = opts.height;
    loadParams.bvhCachePath = opts.bvhCachePath;
    loadParams.fallbackToBuiltinOnError = true;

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

    RenderSettings resolvedSettings = opts.render;
    ApplySceneRenderDirectives(sceneData.renderDirectives, opts.directiveOverrides,
                               &resolvedSettings);
    resolvedSettings.maxDepth = std::clamp(resolvedSettings.maxDepth, 1, 64);
    resolvedSettings.volumeMaxDepth = std::clamp(resolvedSettings.volumeMaxDepth, 0, 64);
    resolvedSettings.sssMaxSteps = std::max(0, resolvedSettings.sssMaxSteps);
    if (opts.enableDenoise) {
        resolvedSettings.aovMode = AOVViewMode::kDenoised;
    }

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

    RenderWorkerContext ctx{
        ctrl,         telem,        sceneInfo,        displayExchange, renderStream,
        sceneData,    sceneRes,     subdivSource,     integrator,      denoiser,
        resolvedRgba, session,      currentBuiltinId, activeBackend,   useGpuLbvh,
        seenCamGen,   seenResetGen, seenDisplayGen,   seenResizeGen,   prevEnableDenoise,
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
            if (session.filmDirtyForResolve && session.AtSampleBoundary()) {
                integrator.ResolveAOVsAsync();
                integrator.TonemapToRGBA8Async(resolvedRgba.Data(), session.fullWidth,
                                               session.fullHeight, snap.settings,
                                               session.hasDenoised, false);
                displayExchange.PublishFrame(resolvedRgba, session.fullWidth, session.fullHeight,
                                             renderStream);
                session.MarkPublished(ProgressiveRenderSession::Clock::now());
            } else if (session.hasPendingTilePublish) {
                displayExchange.PublishFrame(resolvedRgba, session.fullWidth, session.fullHeight,
                                             renderStream);
                session.lastPublishTime = ProgressiveRenderSession::Clock::now();
                session.hasPendingTilePublish = false;
            } else if (displayChanged) {
                RenderSettings dispSettings = snap.settings;
                if (session.inInteractiveMode) {
                    dispSettings.maxDepth =
                        std::min(snap.settings.maxDepth, snap.interactiveMaxDepth);
                    dispSettings.volumeMaxDepth =
                        std::min(snap.settings.volumeMaxDepth, snap.interactiveMaxDepth);
                }
                const bool preserveEmpty =
                    (!session.inInteractiveMode && session.completedSpp == 0u &&
                     session.activeWidth == session.fullWidth &&
                     session.activeHeight == session.fullHeight);
                integrator.TonemapToRGBA8Async(resolvedRgba.Data(), session.fullWidth,
                                               session.fullHeight, dispSettings,
                                               session.hasDenoised, preserveEmpty);
                displayExchange.PublishFrame(resolvedRgba, session.fullWidth, session.fullHeight,
                                             renderStream);
                session.lastPublishTime = ProgressiveRenderSession::Clock::now();
            }
            telem.SetModeLabel("Paused");
            std::unique_lock<std::mutex> lock(ctrl.mtx);
            ctrl.cv.wait_for(lock, std::chrono::milliseconds(50), [&]() {
                return ctrl.shutdown || !ctrl.pauseRender || !ctrl.commands.empty() ||
                       ctrl.displayGen != seenDisplayGen || ctrl.resizeGen != seenResizeGen;
            });
            continue;
        }

        if (session.fullWidth == 0u || session.fullHeight == 0u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        if (inSettleWindow) {
            StepInteractivePass(ctx, snap, displayChanged);
            continue;
        }

        StepFullResProgressive(ctx, snap, now, displayChanged);
    }

    CUDA_CHECK(cudaStreamSynchronize(renderStream));
    CUDA_CHECK(cudaStreamDestroy(renderStream));
}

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

    float envIntensity = 1.0f;
    float envRotDeg = 0.0f;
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
    float animTime = 0.0f;

    int subdivSchemeIdx = 0;
    int subdivLevels = 0;
    bool adaptiveSubdiv = false;
    float adaptiveTargetPx = 4.0f;
    char dispMapBuf[260]{};
    float dispScale = 0.0f;
    float dispMidlevel = 0.5f;
    bool dispVector = false;

    double lastMouseX = 0.0;
    double lastMouseY = 0.0;
    bool mouseInit = false;

    void InitializeFrom(const LaunchOptions& opts, const RenderSettings& initialSettings) {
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

        envIntensity = opts.lighting.envIntensity.value_or(1.0f);
        envRotDeg = opts.lighting.envRotDeg.value_or(0.0f);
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
        animTime = opts.animTime;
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
    std::vector<RenderCommand> pendingCmds;
};

void HandleViewportInput(GLFWwindow* window, const ImGuiIO& io, OrbitCameraController& camCtrl,
                         PreviewUiState& ui, float dt, bool* camChanged, bool* isInteractingNow) {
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

    if (!io.WantCaptureMouse) {
        if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) {
            *isInteractingNow = true;
            if (dx != 0.0 || dy != 0.0) {
                camCtrl.yaw -= static_cast<float>(dx) * 0.005f;
                camCtrl.pitch =
                    Clamp(camCtrl.pitch + static_cast<float>(dy) * 0.005f, -1.45f, 1.45f);
                *camChanged = true;
            }
        }
        if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS) {
            *isInteractingNow = true;
            if (dx != 0.0 || dy != 0.0) {
                CameraParams cur = camCtrl.Current();
                Vec3f fwd = Normalize(cur.lookAt - cur.position);
                Vec3f right = Normalize(Cross(fwd, cur.up));
                Vec3f up = Cross(right, fwd);
                float scale = camCtrl.distance * 0.0015f;
                camCtrl.target +=
                    (-right * static_cast<float>(dx) + up * static_cast<float>(dy)) * scale;
                *camChanged = true;
            }
        }
        if (io.MouseWheel != 0.0f) {
            camCtrl.distance = std::max(0.2f, camCtrl.distance * powf(0.9f, io.MouseWheel));
            *camChanged = true;
            *isInteractingNow = true;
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
        const float speed = 1.6f * camCtrl.distance * speedMult * dt;
        const CameraParams cur = camCtrl.Current();
        const Vec3f fwd = Normalize(cur.lookAt - cur.position);
        const Vec3f right = Normalize(Cross(fwd, cur.up));
        const Vec3f up = Cross(right, fwd);
        if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) {
            camCtrl.target += fwd * speed;
            *camChanged = true;
            *isInteractingNow = true;
        }
        if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) {
            camCtrl.target -= fwd * speed;
            *camChanged = true;
            *isInteractingNow = true;
        }
        if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) {
            camCtrl.target -= right * speed;
            *camChanged = true;
            *isInteractingNow = true;
        }
        if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) {
            camCtrl.target += right * speed;
            *camChanged = true;
            *isInteractingNow = true;
        }
        if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) {
            camCtrl.target += up * speed;
            *camChanged = true;
            *isInteractingNow = true;
        }
        if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) {
            camCtrl.target -= up * speed;
            *camChanged = true;
            *isInteractingNow = true;
        }
    }

    if (*camChanged) {
        camCtrl.modified = true;
    }
}

void DrawTelemetryHudSection(const cudaDeviceProp& devProp, const ImGuiIO& io, uint32_t width,
                             uint32_t height, const TelemetryData& rep, const SceneInfo& scene,
                             bool adaptiveEnabled) {
    ImGui::Text("GPU: %s", devProp.name);
    ImGui::Text("UI: %.1f FPS | Viewport: %u x %u", io.Framerate, width, height);
    ImGui::Text("Renderer: %s (%u x %u)", rep.modeLabel.c_str(), rep.activeWidth, rep.activeHeight);
    if (rep.activeTileCount > 1u) {
        ImGui::Text("SPP: %u (Tile %u/%u) | Slice: %.2f ms (Est: %.1f ms)", rep.completedSpp,
                    rep.activeTileIdx, rep.activeTileCount, rep.lastSliceMs, rep.estFullResMs);
    } else if (rep.maxBounce > 0) {
        ImGui::Text("SPP: %u (Bounce %d/%d) | Slice: %.2f ms (Est: %.1f ms)", rep.completedSpp,
                    rep.activeBounce, rep.maxBounce, rep.lastSliceMs, rep.estFullResMs);
    } else {
        ImGui::Text("SPP: %u | Sample: %.2f ms", rep.completedSpp, rep.lastSliceMs);
    }
    ImGui::Text("Throughput: %.2f Mrays/s", rep.mraysPerSec);
    if (adaptiveEnabled && rep.totalPixels > 0u) {
        float pct =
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
        const char* envMode = scene.hasEnvMap ? "HDR" : (scene.enableSky ? "Sky" : "None");
        ImGui::Text("Env: %s | Denoiser: %s (%.1f ms)", envMode, rep.denoiseBackend.c_str(),
                    rep.denoiseMs);
    } else {
        ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.3f, 1.0f), "Building initial scene...");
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
        mut.pendingCmds.push_back(std::move(c));
    }
#endif
    constexpr auto kSceneNames = EnumUiLabels(kBuiltinSceneDescriptors);
    int scIdx = EnumDescriptorIndex(kBuiltinSceneDescriptors, ui.currentSceneId);
    if (ImGui::Combo("Builtin Scene", &scIdx, kSceneNames.data(),
                     static_cast<int>(kSceneNames.size()))) {
        ui.currentSceneId = kBuiltinSceneDescriptors[static_cast<size_t>(scIdx)].value;
        RenderCommand c;
        c.type = RenderCommandType::kLoadBuiltin;
        c.builtinId = ui.currentSceneId;
        c.maxTexRes = ui.currentMaxTexRes;
        mut.pendingCmds.push_back(std::move(c));
    }
    if (scene.hasAnimation) {
        auto pushAnimCmd = [&]() {
            RenderCommand c;
            c.type = RenderCommandType::kSetAnimTime;
            c.animTime = ui.animTime;
            c.animClipIdx = ui.animClipIdx;
            c.skinningMode = ui.skinningMode;
            mut.pendingCmds.push_back(std::move(c));
        };
        if (scene.animClipNames.size() > 1u) {
            std::vector<const char*> clipCStrs;
            clipCStrs.reserve(scene.animClipNames.size());
            for (const std::string& nm : scene.animClipNames) {
                clipCStrs.push_back(nm.c_str());
            }
            if (ImGui::Combo("Anim Clip", &ui.animClipIdx, clipCStrs.data(),
                             static_cast<int>(clipCStrs.size()))) {
                pushAnimCmd();
            }
        }
        constexpr auto kSkinModes = EnumUiLabels(kSkinningModeDescriptors);
        if (ImGui::Combo("Skinning", &ui.skinningMode, kSkinModes.data(),
                         static_cast<int>(kSkinModes.size()))) {
            pushAnimCmd();
        }
        float maxT = std::max(0.1f, scene.animDuration);
        if (ImGui::SliderFloat("Anim Time", &ui.animTime, 0.0f, maxT, "%.2f s")) {
            pushAnimCmd();
        }
    }
    ImGui::InputText("Scene File", ui.scenePathBuf, sizeof(ui.scenePathBuf));
    if (ImGui::Button("Load")) {
        RenderCommand c;
        c.type = RenderCommandType::kLoadFile;
        c.path = ui.scenePathBuf;
        c.envPath = ui.envPathBuf;
        c.maxTexRes = ui.currentMaxTexRes;
        c.useBvhCache = ui.useBvhCache;
        mut.pendingCmds.push_back(std::move(c));
    }
    ImGui::SameLine();
    if (ImGui::Button("Append")) {
        RenderCommand c;
        c.type = RenderCommandType::kAppendFile;
        c.path = ui.scenePathBuf;
        c.maxTexRes = ui.currentMaxTexRes;
        mut.pendingCmds.push_back(std::move(c));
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
            camCtrl.Reset(scene.cameras[ui.activeCamIdx].params);
            mut.camChanged = true;
        }
    }
    ImGui::InputText("Env Map", ui.envPathBuf, sizeof(ui.envPathBuf));
    ImGui::SameLine();
    if (ImGui::Button("Set Env")) {
        RenderCommand c;
        c.type = RenderCommandType::kLoadEnv;
        c.path = ui.envPathBuf;
        mut.pendingCmds.push_back(std::move(c));
    }
    ImGui::EndDisabled();

    if (scene.hasEnvMap) {
        if (ImGui::SliderFloat("Env Intensity", &ui.envIntensity, 0.0f, 5000.0f, "%.2f",
                               ImGuiSliderFlags_Logarithmic)) {
            mut.envChanged = true;
            mut.resetChanged = true;
        }
        if (ImGui::IsItemActive()) mut.sliderInteracting = true;

        if (ImGui::SliderFloat("Env Rotation", &ui.envRotDeg, -180.0f, 180.0f, "%.1f deg")) {
            mut.envChanged = true;
            mut.resetChanged = true;
        }
        if (ImGui::IsItemActive()) mut.sliderInteracting = true;
    }
}

void DrawIntegratorAndDisplayControls(const TelemetryData& rep, const SceneInfo& scene,
                                      OrbitCameraController& camCtrl, PreviewUiState& ui,
                                      UiFrameMutations& mut) {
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
    constexpr auto kDenoiserNames = EnumUiLabels(kDenoiserBackendPrefDescriptors);
    if (ImGui::Combo("Denoiser", &ui.denoiserIdx, kDenoiserNames.data(),
                     static_cast<int>(kDenoiserNames.size()))) {
        RenderCommand c;
        c.type = RenderCommandType::kSwitchDenoiser;
        c.denoiserPref = kDenoiserBackendPrefDescriptors[static_cast<size_t>(ui.denoiserIdx)].value;
        mut.pendingCmds.push_back(std::move(c));
    }
    constexpr auto kIntegratorNames = EnumUiLabels(kIntegratorTypeDescriptors);
    int integIdx = EnumDescriptorIndex(kIntegratorTypeDescriptors, ui.settings.integrator);
    if (ImGui::Combo("Integrator", &integIdx, kIntegratorNames.data(),
                     static_cast<int>(kIntegratorNames.size()))) {
        ui.settings.integrator = kIntegratorTypeDescriptors[static_cast<size_t>(integIdx)].value;
        mut.resetChanged = true;
    }
    if (ImGui::Checkbox("ReSTIR DI", &ui.settings.enableRestirDI)) {
        mut.resetChanged = true;
    }
    ImGui::SameLine();
    if (ImGui::Checkbox("ReSTIR GI", &ui.settings.enableRestirGI)) {
        mut.resetChanged = true;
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
    if (ImGui::SliderFloat("HDR Bloom", &ui.settings.bloomStrength, 0.0f, 1.0f, "%.2f")) {
        mut.displayChanged = true;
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
    constexpr auto kSamplerNames = EnumUiLabels(kSamplerTypeDescriptors);
    int smpIdx = EnumDescriptorIndex(kSamplerTypeDescriptors, ui.settings.samplerType);
    if (ImGui::Combo("Sampler", &smpIdx, kSamplerNames.data(),
                     static_cast<int>(kSamplerNames.size()))) {
        ui.settings.samplerType = kSamplerTypeDescriptors[static_cast<size_t>(smpIdx)].value;
        mut.resetChanged = true;
    }
    if (ImGui::Checkbox("Sort Bounce Rays", &ui.settings.sortRays)) {
        mut.resetChanged = true;
    }
    constexpr auto kFilterNames = EnumUiLabels(kPixelFilterTypeDescriptors);
    int fltIdx = EnumDescriptorIndex(kPixelFilterTypeDescriptors, ui.settings.pixelFilter);
    if (ImGui::Combo("Pixel Filter", &fltIdx, kFilterNames.data(),
                     static_cast<int>(kFilterNames.size()))) {
        ui.settings.pixelFilter = kPixelFilterTypeDescriptors[static_cast<size_t>(fltIdx)].value;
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
    if (ImGui::SliderFloat("Indirect Clamp", &ui.settings.indirectClamp, 0.0f, 50.0f,
                           "%.1f (0=off)")) {
        mut.resetChanged = true;
    }

    if (ImGui::CollapsingHeader("Subdivision & Displacement")) {
        constexpr auto kSchemeNames = EnumUiLabels(kSubdivSchemeDescriptors);
        ImGui::Combo("Subdiv Scheme", &ui.subdivSchemeIdx, kSchemeNames.data(),
                     static_cast<int>(kSchemeNames.size()));
        ImGui::SliderInt("Subdiv Levels", &ui.subdivLevels, 0, 4);
        ImGui::Checkbox("Adaptive Screen-Space", &ui.adaptiveSubdiv);
        if (ui.adaptiveSubdiv) {
            ImGui::SliderFloat("Target Edge (px)", &ui.adaptiveTargetPx, 1.0f, 32.0f, "%.1f px");
        }
        ImGui::InputText("Disp Map", ui.dispMapBuf, sizeof(ui.dispMapBuf));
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
            mut.pendingCmds.push_back(std::move(c));
        }
    }

    if (ImGui::CollapsingHeader("Post-Processing & Color")) {
        if (ImGui::SliderFloat("Bloom Strength", &ui.settings.bloomStrength, 0.0f, 2.0f, "%.2f")) {
            mut.displayChanged = true;
        }
        if (ImGui::SliderFloat("Bloom Threshold", &ui.settings.bloomThreshold, 0.0f, 10.0f,
                               "%.2f")) {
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

        constexpr auto kColorSpaceNames = EnumUiLabels(kColorSpaceDescriptors);
        int csIdx =
            EnumDescriptorIndex(kColorSpaceDescriptors, ui.settings.colorMgmt.outputColorSpace);
        if (ImGui::Combo("Output Color Space", &csIdx, kColorSpaceNames.data(),
                         static_cast<int>(kColorSpaceNames.size()))) {
            ui.settings.colorMgmt.outputColorSpace =
                kColorSpaceDescriptors[static_cast<size_t>(csIdx)].value;
            mut.displayChanged = true;
        }
        if (ui.settings.tonemap == TonemapMode::kAgX) {
            constexpr auto kAgxLookNames = EnumUiLabels(kAgXLookDescriptors);
            int lookIdx = EnumDescriptorIndex(kAgXLookDescriptors, ui.settings.colorMgmt.agxLook);
            if (ImGui::Combo("AgX Look", &lookIdx, kAgxLookNames.data(),
                             static_cast<int>(kAgxLookNames.size()))) {
                ui.settings.colorMgmt.agxLook =
                    kAgXLookDescriptors[static_cast<size_t>(lookIdx)].value;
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
        if (ImGui::SliderFloat("Saturation", &ui.settings.colorMgmt.saturation, 0.0f, 2.5f,
                               "%.2f")) {
            mut.displayChanged = true;
        }
        if (ImGui::SliderFloat("Hue Shift", &ui.settings.colorMgmt.hueShiftDeg, -180.0f, 180.0f,
                               "%.1f deg")) {
            mut.displayChanged = true;
        }
        float liftArr[3] = {ui.settings.colorMgmt.lift.x, ui.settings.colorMgmt.lift.y,
                            ui.settings.colorMgmt.lift.z};
        if (ImGui::SliderFloat3("Lift", liftArr, -0.5f, 0.5f, "%.2f")) {
            ui.settings.colorMgmt.lift = Vec3f(liftArr[0], liftArr[1], liftArr[2]);
            mut.displayChanged = true;
        }
        float gammaArr[3] = {ui.settings.colorMgmt.gamma.x, ui.settings.colorMgmt.gamma.y,
                             ui.settings.colorMgmt.gamma.z};
        if (ImGui::SliderFloat3("Gamma", gammaArr, 0.2f, 3.0f, "%.2f")) {
            ui.settings.colorMgmt.gamma = Vec3f(gammaArr[0], gammaArr[1], gammaArr[2]);
            mut.displayChanged = true;
        }
        float gainArr[3] = {ui.settings.colorMgmt.gain.x, ui.settings.colorMgmt.gain.y,
                            ui.settings.colorMgmt.gain.z};
        if (ImGui::SliderFloat3("Gain", gainArr, 0.0f, 3.0f, "%.2f")) {
            ui.settings.colorMgmt.gain = Vec3f(gainArr[0], gainArr[1], gainArr[2]);
            mut.displayChanged = true;
        }
        if (ImGui::Checkbox("Transparent Background", &ui.settings.transparentBackground)) {
            mut.resetChanged = true;
        }
        ImGui::InputText("OCIO Config", ui.ocioConfigBuf, sizeof(ui.ocioConfigBuf));
        ImGui::InputText("3D LUT Path", ui.lutPathBuf, sizeof(ui.lutPathBuf));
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

    if (ImGui::CollapsingHeader("Interactivity Tuning")) {
        ImGui::Checkbox("Dynamic Interactivity", &ui.dynamicInteractive);
        ImGui::SliderFloat("GPU Slice Budget", &ui.targetSliceMs, 4.0f, 60.0f, "%.1f ms");
        ImGui::SliderInt("Interactive Bounces", &ui.interactiveMaxDepth, 1, 8);
        ImGui::SliderFloat("Min Interactive Scale", &ui.minInteractiveScale, 0.125f, 1.0f, "%.3f");
    }

    const char* aovNames[] = {"Beauty",       "Denoised",       "Albedo AOV", "Normal AOV",
                              "Depth Z",      "World Pos",      "Roughness",  "Metallic",
                              "Object ID",    "Direct",         "Indirect",   "Motion Vec",
                              "Sample Count", "Adaptive Error", "Volume",     "Volume Scatter",
                              "Alpha",        "Shadow Catcher"};
    int aovIdx = static_cast<int>(ui.settings.aovMode);
    if (ImGui::Combo("View AOV", &aovIdx, aovNames, 18)) {
        ui.settings.aovMode = static_cast<AOVViewMode>(aovIdx);
        mut.displayChanged = true;
    }

    constexpr auto kTonemapNames = EnumUiLabels(kTonemapModeDescriptors);
    int tmIdx = EnumDescriptorIndex(kTonemapModeDescriptors, ui.settings.tonemap);
    if (ImGui::Combo("Tonemap", &tmIdx, kTonemapNames.data(),
                     static_cast<int>(kTonemapNames.size()))) {
        ui.settings.tonemap = kTonemapModeDescriptors[static_cast<size_t>(tmIdx)].value;
        mut.displayChanged = true;
    }
    if (ImGui::SliderFloat("Exposure", &ui.settings.exposure, -14.0f, 8.0f, "%.2f EV")) {
        mut.displayChanged = true;
    }
    if (ImGui::SliderFloat("Camera FOV", &camCtrl.vfovDeg, 10.0f, 120.0f, "%.1f deg")) {
        camCtrl.modified = true;
        mut.camChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Lens Radius", &camCtrl.lensRadius, 0.0f, 0.3f, "%.3f")) {
        camCtrl.modified = true;
        mut.camChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Focal Distance", &camCtrl.focalDistance, 0.1f, 200.0f, "%.2f",
                           ImGuiSliderFlags_Logarithmic)) {
        camCtrl.modified = true;
        mut.camChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    constexpr auto kExrCompNames = EnumUiLabels(kExrCompressionDescriptors);
    int exrCompIdx = EnumDescriptorIndex(kExrCompressionDescriptors, ui.exrOptions.compression);
    if (ImGui::Combo("EXR Compression", &exrCompIdx, kExrCompNames.data(),
                     static_cast<int>(kExrCompNames.size()))) {
        ui.exrOptions.compression =
            kExrCompressionDescriptors[static_cast<size_t>(exrCompIdx)].value;
    }
    bool exrHalf = (ui.exrOptions.pixelType == ExrPixelType::kHalf);
    if (ImGui::Checkbox("EXR 16-bit Half", &exrHalf)) {
        ui.exrOptions.pixelType = exrHalf ? ExrPixelType::kHalf : ExrPixelType::kFloat;
    }
    ImGui::SameLine();
    ImGui::Checkbox("16-bit PNG", &ui.png16);

    if (ImGui::Button("Reset Camera")) {
        const CameraParams& resetCam =
            (ui.activeCamIdx >= 0 && static_cast<size_t>(ui.activeCamIdx) < scene.cameras.size())
                ? scene.cameras[ui.activeCamIdx].params
                : scene.ActiveCamera();
        camCtrl.Reset(resetCam);
        mut.camChanged = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Save PNG")) {
        RenderCommand c;
        c.type = RenderCommandType::kSavePng;
        mut.pendingCmds.push_back(std::move(c));
    }
    ImGui::SameLine();
    if (ImGui::Button("Save EXR")) {
        RenderCommand c;
        c.type = RenderCommandType::kSaveExr;
        mut.pendingCmds.push_back(std::move(c));
    }
    ImGui::SameLine();
    if (ImGui::Button("Save Multi-EXR")) {
        RenderCommand c;
        c.type = RenderCommandType::kSaveMultiLayerExr;
        mut.pendingCmds.push_back(std::move(c));
    }
    if (!rep.exportMsg.empty()) {
        ImGui::TextColored(ImVec4(0.4f, 1.0f, 0.5f, 1.0f), "%s", rep.exportMsg.c_str());
    }
    ImGui::Separator();
    ImGui::TextWrapped("Controls: Left-drag Orbit | Right-drag Pan | Scroll Zoom | WASD+QE Fly "
                       "(Shift=Fast, Ctrl=Slow)");
}

void DrawControlPanels(const cudaDeviceProp& devProp, const ImGuiIO& io, uint32_t width,
                       uint32_t height, const TelemetryData& rep, const SceneInfo& scene,
                       OrbitCameraController& camCtrl, PreviewUiState& ui, UiFrameMutations& mut) {
    ImGui::SetNextWindowPos(ImVec2(12.0f, 12.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(375.0f, 590.0f), ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Momonga Telemetry & Controls")) {
        DrawTelemetryHudSection(devProp, io, width, height, rep, scene, ui.adaptiveEnabled);
        ImGui::Separator();
        DrawSceneControlsSection(rep, scene, camCtrl, ui, mut);
        DrawIntegratorAndDisplayControls(rep, scene, camCtrl, ui, mut);
    }
    ImGui::End();
}

} // namespace

namespace {

std::optional<SamplerType> MapDirectiveSampler(const std::string& raw) {
    if (auto parsed = TryParseEnumDescriptor(kSamplerTypeDescriptors, raw)) {
        return parsed;
    }
    const std::string s = ToLowerAscii(raw);
    if (s == "halton" || s == "pmj02bn" || s == "stratified") return SamplerType::kZSobol;
    if (s == "random") return SamplerType::kIndependent;
    return std::nullopt;
}

std::optional<PixelFilterType> MapDirectiveFilter(const std::string& raw) {
    if (auto parsed = TryParseEnumDescriptor(kPixelFilterTypeDescriptors, raw)) {
        return parsed;
    }
    const std::string s = ToLowerAscii(raw);
    if (s == "triangle") return PixelFilterType::kBox;
    if (s == "sinc" || s == "lanczos") return PixelFilterType::kBlackmanHarris;
    return std::nullopt;
}

} // namespace

void ApplySceneRenderDirectives(const SceneRenderDirectives& dir,
                                const RenderDirectiveOverrides& overrides,
                                RenderSettings* settings) {
    if (settings == nullptr) return;
    if (!overrides.maxDepth && dir.maxDepth.has_value() && *dir.maxDepth > 0) {
        settings->maxDepth = *dir.maxDepth;
    }
    if (!overrides.sampler && dir.samplerName.has_value()) {
        if (auto mapped = MapDirectiveSampler(*dir.samplerName)) {
            settings->samplerType = *mapped;
        }
    }
    if (!overrides.filter && dir.pixelFilterName.has_value()) {
        if (auto mapped = MapDirectiveFilter(*dir.pixelFilterName)) {
            settings->pixelFilter = *mapped;
            if (!overrides.filterRadius && !dir.filterRadius.has_value()) {
                settings->filterRadius = DefaultFilterRadius(settings->pixelFilter);
            }
        }
    }
    if (!overrides.filterRadius && dir.filterRadius.has_value() && *dir.filterRadius > 0.0f) {
        settings->filterRadius = std::max(0.1f, *dir.filterRadius);
    }
    if (!overrides.filterSigma && dir.filterSigma.has_value() && *dir.filterSigma > 0.0f) {
        settings->filterSigma = std::max(0.05f, *dir.filterSigma);
    }
    if (!overrides.filterB && dir.filterB.has_value()) {
        settings->filterB = *dir.filterB;
    }
    if (!overrides.filterC && dir.filterC.has_value()) {
        settings->filterC = *dir.filterC;
    }
    if (dir.integratorName.has_value()) {
        const std::string iname = ToLowerAscii(*dir.integratorName);
        if (iname == "restir" && !overrides.restir) {
            settings->enableRestirDI = true;
        }
        if (!overrides.integrator) {
            if (auto mapped = TryParseEnumDescriptor(kIntegratorTypeDescriptors, iname)) {
                settings->integrator = *mapped;
            }
        }
    }
    if (!overrides.exposure && dir.filmScale.has_value() && *dir.filmScale > 0.0f) {
        settings->exposure += std::log2(*dir.filmScale);
    }
    if (!overrides.cropWindow && dir.cropWindow.has_value()) {
        const auto& cw = *dir.cropWindow;
        RenderCropWindow rcw{cw[0], cw[1], cw[2], cw[3]};
        if (rcw.xMax > rcw.xMin && rcw.yMax > rcw.yMin) {
            settings->cropWindow = rcw;
        }
    }
    if (!overrides.regularize && dir.regularize.has_value()) {
        settings->enablePathRegularization = *dir.regularize;
    }
}

int RunInteractivePreview(const LaunchOptions& opts) {
    uint32_t width = opts.width.value_or(1280u);
    uint32_t height = opts.height.value_or(720u);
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
    ctrl.settings = opts.render;
    ctrl.settings.maxDepth = std::clamp(ctrl.settings.maxDepth, 1, 64);
    ctrl.settings.volumeMaxDepth = std::clamp(ctrl.settings.volumeMaxDepth, 0, 64);
    ctrl.settings.sssMaxSteps = std::max(0, ctrl.settings.sssMaxSteps);
    ctrl.enableDenoise = opts.enableDenoise;
    if (opts.enableDenoise) {
        ctrl.settings.aovMode = AOVViewMode::kDenoised;
    }
    ctrl.envIntensity = opts.lighting.envIntensity.value_or(1.0f);
    ctrl.envRotDeg = opts.lighting.envRotDeg.value_or(0.0f);
    ctrl.exrOptions = opts.exrOptions;
    ctrl.png16 = opts.png16;
    ctrl.jpegQuality = opts.jpegQuality;
    ctrl.lastInteractTime = ProgressiveRenderSession::Clock::now() - std::chrono::seconds(2);

    SharedTelemetry telem;
    SharedSceneInfo sceneInfo;

    std::thread renderThread(RenderWorkerMain, std::cref(opts), std::ref(ctrl), std::ref(telem),
                             std::ref(sceneInfo), std::ref(displayExchange));

    OrbitCameraController camCtrl;
    PreviewUiState ui;
    ui.InitializeFrom(opts, ctrl.settings);
    SceneInfo cachedScene;
    uint64_t seenSceneRevision = 0;
    bool syncedInitialSettings = false;
    auto prevFrameTime = ProgressiveRenderSession::Clock::now();

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        const auto now = ProgressiveRenderSession::Clock::now();
        const float dt =
            std::clamp(std::chrono::duration<float>(now - prevFrameTime).count(), 0.0f, 0.1f);
        prevFrameTime = now;

        if (sceneInfo.PollIfChanged(&seenSceneRevision, &cachedScene)) {
            if (!syncedInitialSettings && cachedScene.hasInitialSettings) {
                ui.settings = cachedScene.initialSettings;
                syncedInitialSettings = true;
                if (!opts.width.has_value() && !opts.height.has_value() &&
                    cachedScene.initialRenderWidth > 0u && cachedScene.initialRenderHeight > 0u &&
                    (cachedScene.initialRenderWidth != width ||
                     cachedScene.initialRenderHeight != height)) {
                    width = cachedScene.initialRenderWidth;
                    height = cachedScene.initialRenderHeight;
                    glfwSetWindowSize(window, static_cast<int>(width), static_cast<int>(height));
                    viewport.Resize(width, height);
                }
            }
            ui.animClipIdx = cachedScene.activeAnimClip;
            ui.skinningMode = cachedScene.skinningMode;
            ui.envIntensity = cachedScene.envIntensity;
            ui.envRotDeg = cachedScene.envRotDeg;
            if (!cachedScene.envMapPath.empty()) {
                std::snprintf(ui.envPathBuf, sizeof(ui.envPathBuf), "%s",
                              cachedScene.envMapPath.c_str());
            }
            if (cachedScene.resetCameraOnRevision) {
                ui.activeCamIdx = cachedScene.preferredCamIdx;
                camCtrl.Reset(cachedScene.ActiveCamera());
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
        UiFrameMutations mut;
        bool isInteractingNow = false;
        HandleViewportInput(window, io, camCtrl, ui, dt, &mut.camChanged, &isInteractingNow);

        // Non-blocking upload of latest completed GPU frame (never stalls on renderStream)
        displayExchange.TryConsumeToViewport(viewport, width, height, displayStream);

        glViewport(0, 0, static_cast<GLsizei>(width), static_cast<GLsizei>(height));
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        viewport.Draw();

        const TelemetryData rep = telem.Snapshot();

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        DrawControlPanels(devProp, io, width, height, rep, cachedScene, camCtrl, ui, mut);

        {
            const bool interactingAny = isInteractingNow || mut.sliderInteracting;
            std::lock_guard<std::mutex> lock(ctrl.mtx);
            if (resized) {
                ctrl.width = width;
                ctrl.height = height;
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
            for (auto& c : mut.pendingCmds) {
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
