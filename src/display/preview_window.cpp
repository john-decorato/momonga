#include "display/preview_window.hpp"

#include "color/color_spaces.cuh"
#include "core/cuda_check.cuh"
#include "core/device_buffer.cuh"
#include "core/io_utils.hpp"
#include "denoise/denoiser.hpp"
#include "display/file_dialog.hpp"
#include "display/image_io.hpp"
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

#include <cuda_gl_interop.h>
#include <cuda_runtime.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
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
    std::mutex mtx;
    PixelProbeRequest afReq{};
    uint64_t afServicedGen = 0u;
    PixelProbeReply afReply{};
    PixelProbeRequest inspReq{};
    uint64_t inspServicedGen = 0u;
    PixelProbeReply inspReply{};

    uint64_t PostRequest(uint32_t px, uint32_t py, bool forAutofocus) {
        std::lock_guard<std::mutex> lock(mtx);
        if (forAutofocus) {
            ++afReq.requestGen;
            afReq.px = px;
            afReq.py = py;
            afReq.forAutofocus = true;
            return afReq.requestGen;
        }
        ++inspReq.requestGen;
        inspReq.px = px;
        inspReq.py = py;
        inspReq.forAutofocus = false;
        return inspReq.requestGen;
    }

    bool HasPending() {
        std::lock_guard<std::mutex> lock(mtx);
        return (afReq.requestGen > afServicedGen) || (inspReq.requestGen > inspServicedGen);
    }

    bool TakePendingAutofocus(PixelProbeRequest* out) {
        std::lock_guard<std::mutex> lock(mtx);
        if (afReq.requestGen <= afServicedGen) return false;
        *out = afReq;
        return true;
    }

    bool TakePendingInspect(PixelProbeRequest* out) {
        std::lock_guard<std::mutex> lock(mtx);
        if (inspReq.requestGen <= inspServicedGen) return false;
        *out = inspReq;
        return true;
    }

    void PublishReply(const PixelProbeRequest& req, bool isAutofocus, const PixelProbeResult& res) {
        std::lock_guard<std::mutex> lock(mtx);
        if (isAutofocus) {
            afServicedGen = std::max(afServicedGen, req.requestGen);
            afReply.resultGen = req.requestGen;
            afReply.forAutofocus = true;
            afReply.probe = res;
        } else {
            inspServicedGen = std::max(inspServicedGen, req.requestGen);
            inspReply.resultGen = req.requestGen;
            inspReply.forAutofocus = false;
            inspReply.probe = res;
        }
    }

    bool PollAutofocusReply(uint64_t* seenGen, PixelProbeReply* out) {
        std::lock_guard<std::mutex> lock(mtx);
        if (afReply.resultGen <= *seenGen) return false;
        *seenGen = afReply.resultGen;
        *out = afReply;
        return true;
    }

    bool PollInspectReply(uint64_t* seenGen, PixelProbeReply* out) {
        std::lock_guard<std::mutex> lock(mtx);
        if (inspReply.resultGen <= *seenGen) return false;
        *seenGen = inspReply.resultGen;
        *out = inspReply;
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

    PixelProbeRequest afReq{};
    if (ctx.pixelProbe.TakePendingAutofocus(&afReq)) {
        serviceOne(afReq, true);
    }
    PixelProbeRequest inspReq{};
    if (ctx.pixelProbe.TakePendingInspect(&inspReq)) {
        serviceOne(inspReq, false);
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
            ctx.subdivSource = SubdivSourceGeometry{};
            ctx.sceneRes.Build(ctx.sceneData, cmd.maxTexRes, std::string(), ctx.activeBackend,
                               ctx.useGpuLbvh);
            {
                std::lock_guard<std::mutex> lock(ctx.ctrl.mtx);
                ctx.ctrl.camera = ctx.sceneData.ActiveCamera();
                ctx.seenCamGen = ++ctx.ctrl.camGen;
                ctx.ctrl.envIntensity = ctx.sceneData.PrimaryEnvIntensity();
                ctx.ctrl.envRotDeg = ctx.sceneData.PrimaryEnvRotationDeg();
                ctx.seenEnvGen = ++ctx.ctrl.envGen;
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
                ctx.subdivSource = SubdivSourceGeometry{};
                std::string cachePath = cmd.useBvhCache ? (cmd.path + ".bvhcache") : std::string();
                ctx.sceneRes.Build(ctx.sceneData, cmd.maxTexRes, cachePath, ctx.activeBackend,
                                   ctx.useGpuLbvh);
                {
                    std::lock_guard<std::mutex> lock(ctx.ctrl.mtx);
                    ctx.ctrl.camera = ctx.sceneData.ActiveCamera();
                    ctx.seenCamGen = ++ctx.ctrl.camGen;
                    ctx.ctrl.envIntensity = ctx.sceneData.PrimaryEnvIntensity();
                    ctx.ctrl.envRotDeg = ctx.sceneData.PrimaryEnvRotationDeg();
                    ctx.seenEnvGen = ++ctx.ctrl.envGen;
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
        ctx.activeAnimFrameGen = cmd.animFrameGen;
        const bool keepInteractive = (snap.dynamicInteractive && snap.interacting);
        ctx.session.ResetProgress(true, !keepInteractive);
        ctx.denoiser.ResetTemporalHistory();
        ctx.integrator.ClearRestirHistoryAsync();
        ctx.integrator.ResetFilmAsync();
    } else if (cmd.type == RenderCommandType::kUpdatePhysicalSky) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.renderStream));
        ctx.sceneData.usePhysicalSky = cmd.usePhysicalSky;
        ctx.sceneData.physicalSky = cmd.physicalSky;
        ctx.sceneRes.UpdateEnvironmentAndSky(ctx.sceneData);
        {
            std::lock_guard<std::mutex> lock(ctx.ctrl.mtx);
            ctx.ctrl.envIntensity = ctx.sceneData.PrimaryEnvIntensity();
            ctx.ctrl.envRotDeg = ctx.sceneData.PrimaryEnvRotationDeg();
            ctx.seenEnvGen = ++ctx.ctrl.envGen;
        }
        ctx.session.ResetProgress(true, true);
        ctx.denoiser.ResetTemporalHistory();
        ctx.integrator.ClearRestirHistoryAsync();
        ctx.integrator.ResetFilmAsync();
        PublishSceneInfo(ctx.sceneInfo, ctx.sceneData, ctx.sceneRes,
                         static_cast<int>(ctx.sceneData.ActiveCameraIndex()), false);
    } else if (cmd.type == RenderCommandType::kUpdateFog) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.renderStream));
        ApplyGlobalFogEdit(&ctx.sceneData, cmd.fogDensity, cmd.fogG, cmd.fogPhase);
        ctx.sceneRes.UpdateMedia(ctx.sceneData);
        ctx.session.ResetProgress(true, true);
        ctx.denoiser.ResetTemporalHistory();
        ctx.integrator.ClearRestirHistoryAsync();
        ctx.integrator.ResetFilmAsync();
        PublishSceneInfo(ctx.sceneInfo, ctx.sceneData, ctx.sceneRes,
                         static_cast<int>(ctx.sceneData.ActiveCameraIndex()), false);
    } else if (cmd.type == RenderCommandType::kUpdateMaterial) {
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
            ctx.session.ResetProgress(true, true);
            ctx.denoiser.ResetTemporalHistory();
            ctx.integrator.ClearRestirHistoryAsync();
            ctx.integrator.ResetFilmAsync();
            PublishSceneInfo(ctx.sceneInfo, ctx.sceneData, ctx.sceneRes,
                             static_cast<int>(ctx.sceneData.ActiveCameraIndex()), false);
        }
    } else if (cmd.type == RenderCommandType::kUpdateLight) {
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
        ctx.session.ResetProgress(true, true);
        ctx.denoiser.ResetTemporalHistory();
        ctx.integrator.ClearRestirHistoryAsync();
        ctx.integrator.ResetFilmAsync();
        PublishSceneInfo(ctx.sceneInfo, ctx.sceneData, ctx.sceneRes,
                         static_cast<int>(ctx.sceneData.ActiveCameraIndex()), false);
    } else if (cmd.type == RenderCommandType::kSavePng) {
        if (EnsureFullResForExport(ctx, snap)) {
            const std::string fname =
                cmd.path.empty() ? (SanitizeOutputStem(ctx.sceneData.name, ctx.currentBuiltinId) +
                                    "_preview.png")
                                 : cmd.path;
            bool saved = false;
            if (!cmd.path.empty()) {
                const ExrMetadata meta = BuildExrMetadata(
                    snap.camera, ctx.session.fullWidth, ctx.session.fullHeight, ctx.sceneData.name,
                    EnumCliName(kIntegratorTypeDescriptors, snap.settings.integrator),
                    ctx.sceneRes.BackendName(), ctx.denoiser.BackendName(),
                    EnumCliName(kTonemapModeDescriptors, snap.settings.tonemap),
                    snap.settings.colorMgmt.outputColorSpace, ctx.session.completedSpp,
                    snap.settings.maxDepth, ctx.session.emaFullResMs, snap.settings.exposure,
                    snap.settings.bloomStrength, false);
                saved =
                    ExportFilmImage(fname, ctx.integrator, ctx.session.fullWidth,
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
        }
    } else if (cmd.type == RenderCommandType::kSaveExr ||
               cmd.type == RenderCommandType::kSaveMultiLayerExr) {
        if (EnsureFullResForExport(ctx, snap)) {
            const bool multi = (cmd.type == RenderCommandType::kSaveMultiLayerExr);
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
        ctx.integrator.ResolveAOVsAsync();
        ctx.integrator.TonemapToRGBA8Async(ctx.resolvedRgba.Data(), sess.fullWidth, sess.fullHeight,
                                           snap.settings, sess.hasDenoised, false);
        ctx.displayExchange.PublishFrame(ctx.resolvedRgba, sess.fullWidth, sess.fullHeight,
                                         ctx.renderStream);
        sess.MarkPublished(ProgressiveRenderSession::Clock::now());
    }
    if (snap.enableDenoise && ctx.denoiser.IsReady() && sess.completedSpp >= 1u &&
        (!sess.hasDenoised || sess.lastDenoisedSpp < sess.completedSpp)) {
        ctx.telem.SetModeLabel("Denoising");
        if (!ctx.denoiser.UsingOptiX()) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.renderStream));
        }
        const bool ok = ctx.denoiser.Denoise(
            sess.fullWidth, sess.fullHeight, ctx.integrator.Film().linearColor.Data(),
            ctx.integrator.Film().linearAlbedo.Data(), ctx.integrator.Film().linearNormal.Data(),
            ctx.integrator.Film().denoisedColor.Data(), ctx.renderStream,
            ctx.integrator.Film().linearMotion.Data(), !sess.hasTemporalDenoise);
        const ControlSnapshot postSnap = ReadControlSnapshot(ctx.ctrl);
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
                      SharedSceneInfo& sceneInfo, DisplayExchange& displayExchange,
                      SharedPixelProbe& pixelProbe) {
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
    if (opts.enableDenoise && !opts.aovExplicit) {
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
            session.PausePassTimer(now);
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
                       ctrl.displayGen != seenDisplayGen || ctrl.resizeGen != seenResizeGen ||
                       pixelProbe.HasPending();
            });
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
                         PreviewUiState& ui, SharedPixelProbe& pixelProbe, bool* postedProbe,
                         float dt, uint32_t fbW, uint32_t fbH, const ViewportRect& glRect,
                         uint32_t filmW, uint32_t filmH, UiFrameMutations& mut,
                         bool* isInteractingNow) {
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
        const bool leftClicked = ImGui::IsMouseClicked(ImGuiMouseButton_Left);
        const bool leftDown = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS);
        const bool rightDown = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS);
        const bool midClicked = ImGui::IsMouseClicked(ImGuiMouseButton_Middle);

        if ((ui.pickFocusMode || io.KeyAlt) && leftClicked && mouseInFilm) {
            pixelProbe.PostRequest(hoverPx, hoverPy, true);
            *postedProbe = true;
            toolConsumedLeftMouse = true;
            autofocusClickThisFrame = true;
        } else if (ui.pickFocusMode || io.KeyAlt) {
            toolConsumedLeftMouse = leftDown;
        }

        const bool wantMarquee = (ui.cropToolActive || io.KeyCtrl);
        if (!toolConsumedLeftMouse &&
            (wantMarquee || ui.cropMarquee.phase == CropMarqueePhase::kDragging)) {
            if (leftClicked && wantMarquee && mouseInFilm) {
                ui.cropMarquee.BeginDrag(hoverNx, hoverNy);
                toolConsumedLeftMouse = true;
            } else if (ui.cropMarquee.phase == CropMarqueePhase::kDragging) {
                const float rectW = static_cast<float>(std::max(1, glRect.w));
                const float rectH = static_cast<float>(std::max(1, glRect.h));
                const float topLeftY =
                    static_cast<float>(fbH) - static_cast<float>(glRect.y + glRect.h);
                const float clampedNx =
                    Clamp((fbMouseX - static_cast<float>(glRect.x)) / rectW, 0.0f, 1.0f);
                const float clampedNy = Clamp((fbMouseY - topLeftY) / rectH, 0.0f, 1.0f);
                if (leftDown) {
                    ui.cropMarquee.UpdateDrag(clampedNx, clampedNy);
                } else {
                    if (const std::optional<RenderCropWindow> cw = ui.cropMarquee.EndDrag(0.01f)) {
                        ui.settings.cropWindow = *cw;
                        mut.resetChanged = true;
                        ui.cropToolActive = false;
                    }
                }
                toolConsumedLeftMouse = true;
            } else if (wantMarquee && leftDown) {
                toolConsumedLeftMouse = true;
            }
        }

        if (ui.pixelInspectorOpen && mouseInFilm &&
            (midClicked || (io.KeyShift && leftClicked && !toolConsumedLeftMouse))) {
            if (ui.inspectorPinned) {
                ui.inspectorPinned = false;
            } else {
                ui.inspectorPinned = true;
                ui.pinnedPx = hoverPx;
                ui.pinnedPy = hoverPy;
                pixelProbe.PostRequest(hoverPx, hoverPy, false);
                ui.lastInspectReqPx = hoverPx;
                ui.lastInspectReqPy = hoverPy;
                ui.lastInspectReqTime = ProgressiveRenderSession::Clock::now();
                ui.lastPinnedRefreshTime = ui.lastInspectReqTime;
                *postedProbe = true;
            }
            if (io.KeyShift && leftClicked) {
                toolConsumedLeftMouse = true;
            }
        }

        if (!toolConsumedLeftMouse && leftDown) {
            *isInteractingNow = true;
            if (dx != 0.0 || dy != 0.0) {
                camCtrl.yaw -= static_cast<float>(dx) * 0.005f;
                camCtrl.pitch =
                    Clamp(camCtrl.pitch + static_cast<float>(dy) * 0.005f, -1.45f, 1.45f);
                camCtrl.poseModified = true;
                mut.camChanged = true;
            }
        }
        if (rightDown) {
            *isInteractingNow = true;
            if (dx != 0.0 || dy != 0.0) {
                const CameraParams cur = camCtrl.Current();
                const Vec3f fwd = Normalize(cur.lookAt - cur.position);
                const Vec3f right = Normalize(Cross(fwd, cur.up));
                const Vec3f up = Cross(right, fwd);
                const float scale = camCtrl.distance * 0.0015f;
                camCtrl.target +=
                    (-right * static_cast<float>(dx) + up * static_cast<float>(dy)) * scale;
                camCtrl.poseModified = true;
                mut.camChanged = true;
            }
        }
        if (io.MouseWheel != 0.0f) {
            camCtrl.distance = std::max(0.2f, camCtrl.distance * powf(0.9f, io.MouseWheel));
            camCtrl.poseModified = true;
            mut.camChanged = true;
            *isInteractingNow = true;
        }
    } else if (ui.cropMarquee.phase == CropMarqueePhase::kDragging &&
               glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_RELEASE) {
        if (const std::optional<RenderCropWindow> cw = ui.cropMarquee.EndDrag(0.01f)) {
            ui.settings.cropWindow = *cw;
            mut.resetChanged = true;
            ui.cropToolActive = false;
        }
    }

    if (ui.pixelInspectorOpen && !autofocusClickThisFrame) {
        const auto now = ProgressiveRenderSession::Clock::now();
        if (ui.inspectorPinned) {
            if ((now - ui.lastPinnedRefreshTime) >= std::chrono::milliseconds(250)) {
                pixelProbe.PostRequest(ui.pinnedPx, ui.pinnedPy, false);
                ui.lastPinnedRefreshTime = now;
                *postedProbe = true;
            }
        } else if (!io.WantCaptureMouse && mouseInFilm && !*isInteractingNow &&
                   ui.cropMarquee.phase == CropMarqueePhase::kIdle) {
            const bool moved = (hoverPx != ui.lastInspectReqPx || hoverPy != ui.lastInspectReqPy);
            const bool elapsed = (now - ui.lastInspectReqTime) >= std::chrono::milliseconds(150);
            if (moved || elapsed) {
                pixelProbe.PostRequest(hoverPx, hoverPy, false);
                ui.lastInspectReqPx = hoverPx;
                ui.lastInspectReqPy = hoverPy;
                ui.lastInspectReqTime = now;
                *postedProbe = true;
            }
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

    if (mut.camChanged) {
        camCtrl.modified = true;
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

    constexpr auto kAspectLabels = EnumUiLabels(kAspectLockModeDescriptors);
    int aspectIdx = EnumDescriptorIndex(kAspectLockModeDescriptors, ui.aspectLockMode);
    if (ImGui::Combo("Aspect Lock", &aspectIdx, kAspectLabels.data(),
                     static_cast<int>(kAspectLabels.size()))) {
        ui.aspectLockMode = kAspectLockModeDescriptors[static_cast<size_t>(aspectIdx)].value;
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
    constexpr auto kSceneNames = EnumUiLabels(kBuiltinSceneDescriptors);
    int scIdx = EnumDescriptorIndex(kBuiltinSceneDescriptors, ui.currentSceneId);
    if (ImGui::Combo("Builtin Scene", &scIdx, kSceneNames.data(),
                     static_cast<int>(kSceneNames.size()))) {
        ui.currentSceneId = kBuiltinSceneDescriptors[static_cast<size_t>(scIdx)].value;
        RenderCommand c;
        c.type = RenderCommandType::kLoadBuiltin;
        c.builtinId = ui.currentSceneId;
        c.maxTexRes = ui.currentMaxTexRes;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }
    if (scene.hasAnimation) {
        auto pushAnimCmd = [&]() {
            RenderCommand c;
            c.type = RenderCommandType::kSetAnimTime;
            c.animTime = ui.animPlayback.timeSec;
            c.animFrameGen = ++ui.nextAnimFrameGen;
            c.animClipIdx = ui.animClipIdx;
            c.skinningMode = ui.skinningMode;
            ui.inflightAnimFrameGen = c.animFrameGen;
            ui.animCmdSentTime = ProgressiveRenderSession::Clock::now();
            PushCoalescedCommand(&mut.pendingCmds, std::move(c));
        };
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
                pushAnimCmd();
            }
        }
        constexpr auto kSkinModes = EnumUiLabels(kSkinningModeDescriptors);
        if (ImGui::Combo("Skinning", &ui.skinningMode, kSkinModes.data(),
                         static_cast<int>(kSkinModes.size()))) {
            pushAnimCmd();
        }
        const float maxT = std::max(0.1f, scene.animDuration);
        if (ImGui::SliderFloat("Anim Time", &ui.animPlayback.timeSec, 0.0f, maxT, "%.2f s")) {
            pushAnimCmd();
        }
        if (ImGui::IsItemActive()) mut.sliderInteracting = true;
    }
    ImGui::InputText("Scene File", ui.scenePathBuf, sizeof(ui.scenePathBuf));
    ImGui::SameLine();
    if (ImGui::Button("Browse...##Scene")) {
        if (const auto chosen = ShowOpenFileDialog(FileDialogFilter::kScene, ui.scenePathBuf)) {
            std::snprintf(ui.scenePathBuf, sizeof(ui.scenePathBuf), "%s", chosen->c_str());
        }
    }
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
    ImGui::InputText("Env Map", ui.envPathBuf, sizeof(ui.envPathBuf));
    ImGui::SameLine();
    if (ImGui::Button("Browse...##Env")) {
        if (const auto chosen = ShowOpenFileDialog(FileDialogFilter::kEnvMap, ui.envPathBuf)) {
            std::snprintf(ui.envPathBuf, sizeof(ui.envPathBuf), "%s", chosen->c_str());
            RenderCommand c;
            c.type = RenderCommandType::kLoadEnv;
            c.path = *chosen;
            PushCoalescedCommand(&mut.pendingCmds, std::move(c));
        }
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

void DrawEnvironmentSkyAndFogSection(PreviewUiState& ui, UiFrameMutations& mut) {
    if (!ImGui::CollapsingHeader("Environment, Sky & Fog")) {
        return;
    }
    bool skyDirty = false;
    skyDirty |= ImGui::Checkbox("Physical Sky", &ui.usePhysicalSky);
    if (ui.usePhysicalSky) {
        skyDirty |= ImGui::SliderFloat("Sun Elevation", &ui.physicalSky.sunElevationDeg, -10.0f,
                                       90.0f, "%.1f deg");
        if (ImGui::IsItemActive()) mut.sliderInteracting = true;
        skyDirty |= ImGui::SliderFloat("Sun Azimuth", &ui.physicalSky.sunAzimuthDeg, -180.0f,
                                       180.0f, "%.1f deg");
        if (ImGui::IsItemActive()) mut.sliderInteracting = true;
        skyDirty |= ImGui::SliderFloat("Turbidity", &ui.physicalSky.turbidity, 1.0f, 10.0f, "%.2f");
        if (ImGui::IsItemActive()) mut.sliderInteracting = true;
        skyDirty |=
            ImGui::SliderFloat("Sky Intensity", &ui.physicalSky.skyIntensity, 0.0f, 10.0f, "%.2f");
        if (ImGui::IsItemActive()) mut.sliderInteracting = true;
        skyDirty |=
            ImGui::SliderFloat("Sun Intensity", &ui.physicalSky.sunIntensity, 0.0f, 10.0f, "%.2f");
        if (ImGui::IsItemActive()) mut.sliderInteracting = true;
        skyDirty |= ImGui::SliderFloat("Sun Radius", &ui.physicalSky.sunAngularRadiusDeg, 0.1f,
                                       5.0f, "%.3f deg");
        if (ImGui::IsItemActive()) mut.sliderInteracting = true;
        float gAlb[3] = {ui.physicalSky.groundAlbedo.x, ui.physicalSky.groundAlbedo.y,
                         ui.physicalSky.groundAlbedo.z};
        if (ImGui::ColorEdit3("Ground Albedo", gAlb)) {
            ui.physicalSky.groundAlbedo = Vec3f(gAlb[0], gAlb[1], gAlb[2]);
            skyDirty = true;
        }
        skyDirty |=
            ImGui::SliderFloat("Ozone Scale", &ui.physicalSky.ozoneScale, 0.0f, 3.0f, "%.2f");
        if (ImGui::IsItemActive()) mut.sliderInteracting = true;
        skyDirty |=
            ImGui::SliderFloat("Aerosol Scale", &ui.physicalSky.aerosolScale, 0.0f, 5.0f, "%.2f");
        if (ImGui::IsItemActive()) mut.sliderInteracting = true;
        skyDirty |= ImGui::Checkbox("Aerial Perspective", &ui.physicalSky.enableAerialPerspective);
        if (ui.physicalSky.enableAerialPerspective) {
            skyDirty |= ImGui::SliderFloat("Aerial Scale", &ui.physicalSky.aerialPerspectiveScale,
                                           0.0f, 5.0f, "%.2f");
            if (ImGui::IsItemActive()) mut.sliderInteracting = true;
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
    fogDirty |= ImGui::SliderFloat("Fog Density", &ui.fogDensity, 0.0f, 2.0f, "%.3f (0=off)");
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;
    fogDirty |= ImGui::SliderFloat("Fog Anisotropy g", &ui.fogG, -0.95f, 0.95f, "%.2f");
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;
    constexpr auto kPhaseLabels = EnumUiLabels(kPhaseFunctionTypeDescriptors);
    if (ImGui::Combo("Fog Phase", &ui.fogPhaseIdx, kPhaseLabels.data(),
                     static_cast<int>(kPhaseLabels.size()))) {
        fogDirty = true;
    }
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

    constexpr auto kCamTypeLabels = EnumUiLabels(kCameraTypeDescriptors);
    int camTypeIdx = EnumDescriptorIndex(kCameraTypeDescriptors, camCtrl.base.type);
    if (ImGui::Combo("Camera Type", &camTypeIdx, kCamTypeLabels.data(),
                     static_cast<int>(kCamTypeLabels.size()))) {
        camCtrl.base.type = kCameraTypeDescriptors[static_cast<size_t>(camTypeIdx)].value;
        opticsChanged = true;
    }

    if (ImGui::SliderFloat("Camera FOV", &camCtrl.vfovDeg, 10.0f, 120.0f, "%.1f deg")) {
        camCtrl.base.vfovDeg = camCtrl.vfovDeg;
        camCtrl.base.focalLengthMm =
            ComputeFocalLengthMmFromFov(camCtrl.vfovDeg, camCtrl.base.sensorWidthMm, aspect);
        opticsChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Focal Length", &camCtrl.base.focalLengthMm, 10.0f, 300.0f, "%.1f mm")) {
        camCtrl.vfovDeg = ComputeFovDegFromFocalLengthMm(camCtrl.base.focalLengthMm,
                                                         camCtrl.base.sensorWidthMm, aspect);
        camCtrl.base.vfovDeg = camCtrl.vfovDeg;
        opticsChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Lens Radius", &camCtrl.lensRadius, 0.0f, 0.3f, "%.3f")) {
        camCtrl.base.lensRadius = camCtrl.lensRadius;
        opticsChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Focal Distance", &camCtrl.focalDistance, 0.1f, 200.0f, "%.2f",
                           ImGuiSliderFlags_Logarithmic)) {
        camCtrl.base.focalDistance = camCtrl.focalDistance;
        opticsChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    constexpr auto kLensPresetLabels = EnumUiLabels(kLensPresetDescriptors);
    int presetIdx = EnumDescriptorIndex(kLensPresetDescriptors,
                                        static_cast<LensPresetId>(camCtrl.base.lensPresetId));
    if (ImGui::Combo("Realistic Lens Preset", &presetIdx, kLensPresetLabels.data(),
                     static_cast<int>(kLensPresetLabels.size()))) {
        camCtrl.base.lensPresetId =
            static_cast<uint32_t>(kLensPresetDescriptors[static_cast<size_t>(presetIdx)].value);
        if (camCtrl.base.lensPresetId != 0u) {
            camCtrl.base.lensFile.clear();
            ui.lensPathBuf[0] = '\0';
            camCtrl.base.type = CameraType::kRealistic;
        }
        opticsChanged = true;
    }

    if (ImGui::InputText("Lens File", ui.lensPathBuf, sizeof(ui.lensPathBuf),
                         ImGuiInputTextFlags_EnterReturnsTrue)) {
        ApplyLensFilePath(ui.lensPathBuf, camCtrl, ui, mut);
    }
    ImGui::SameLine();
    if (ImGui::Button("Browse...##Lens")) {
        if (const auto chosen = ShowOpenFileDialog(FileDialogFilter::kLensFile, ui.lensPathBuf)) {
            ApplyLensFilePath(*chosen, camCtrl, ui, mut);
        }
    }

    if (ImGui::SliderInt("Aperture Blades", &camCtrl.base.apertureBlades, 0, 16)) {
        opticsChanged = true;
    }
    float apRotDeg = camCtrl.base.apertureRotation * (180.0f / kPi);
    if (ImGui::SliderFloat("Aperture Rotation", &apRotDeg, -180.0f, 180.0f, "%.1f deg")) {
        camCtrl.base.apertureRotation = Radians(apRotDeg);
        opticsChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Vignette", &camCtrl.base.vignetteStrength, 0.0f, 2.0f, "%.2f")) {
        opticsChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Cat's-Eye", &camCtrl.base.catsEyeStrength, 0.0f, 2.0f, "%.2f")) {
        opticsChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Sensor Width", &camCtrl.base.sensorWidthMm, 10.0f, 70.0f, "%.1f mm")) {
        camCtrl.base.focalLengthMm =
            ComputeFocalLengthMmFromFov(camCtrl.vfovDeg, camCtrl.base.sensorWidthMm, aspect);
        opticsChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Shutter Open", &camCtrl.base.shutterOpen, 0.0f, 1.0f, "%.2f")) {
        camCtrl.base.shutterClose = std::max(camCtrl.base.shutterClose, camCtrl.base.shutterOpen);
        opticsChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Shutter Close", &camCtrl.base.shutterClose, 0.0f, 1.0f, "%.2f")) {
        camCtrl.base.shutterOpen = std::min(camCtrl.base.shutterOpen, camCtrl.base.shutterClose);
        opticsChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Shift X", &camCtrl.base.shiftX, -1.0f, 1.0f, "%.3f")) {
        opticsChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Shift Y", &camCtrl.base.shiftY, -1.0f, 1.0f, "%.3f")) {
        opticsChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Tilt X", &camCtrl.base.tiltXDeg, -45.0f, 45.0f, "%.1f deg")) {
        opticsChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Tilt Y", &camCtrl.base.tiltYDeg, -45.0f, 45.0f, "%.1f deg")) {
        opticsChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Radial K1", &camCtrl.base.radialK1, -1.0f, 1.0f, "%.3f")) {
        opticsChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Radial K2", &camCtrl.base.radialK2, -1.0f, 1.0f, "%.3f")) {
        opticsChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (camCtrl.base.type == CameraType::kFisheye) {
        if (ImGui::SliderFloat("Fisheye FOV", &camCtrl.base.fisheyeFovDeg, 30.0f, 360.0f,
                               "%.1f deg")) {
            opticsChanged = true;
        }
        if (ImGui::IsItemActive()) mut.sliderInteracting = true;
    } else if (camCtrl.base.type == CameraType::kSphericalStereo) {
        if (ImGui::SliderFloat("Stereo IPD", &camCtrl.base.interocularDist, 0.01f, 0.2f,
                               "%.3f m")) {
            opticsChanged = true;
        }
        if (ImGui::IsItemActive()) mut.sliderInteracting = true;
    }

    if (opticsChanged) {
        camCtrl.modified = true;
        mut.camChanged = true;
    }
}

void DrawIntegratorAndDisplayControls(const TelemetryData& rep, const SceneInfo& scene,
                                      OrbitCameraController& camCtrl, PreviewUiState& ui,
                                      UiFrameMutations& mut) {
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
    constexpr auto kDenoiserNames = EnumUiLabels(kDenoiserBackendPrefDescriptors);
    if (ImGui::Combo("Denoiser", &ui.denoiserIdx, kDenoiserNames.data(),
                     static_cast<int>(kDenoiserNames.size()))) {
        RenderCommand c;
        c.type = RenderCommandType::kSwitchDenoiser;
        c.denoiserPref = kDenoiserBackendPrefDescriptors[static_cast<size_t>(ui.denoiserIdx)].value;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }
    constexpr auto kIntegratorNames = EnumUiLabels(kIntegratorTypeDescriptors);
    int integIdx = EnumDescriptorIndex(kIntegratorTypeDescriptors, ui.settings.integrator);
    if (ImGui::Combo("Integrator", &integIdx, kIntegratorNames.data(),
                     static_cast<int>(kIntegratorNames.size()))) {
        ui.settings.integrator = kIntegratorTypeDescriptors[static_cast<size_t>(integIdx)].value;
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

    if (ImGui::CollapsingHeader("Ray Depth & Integrator Tuning")) {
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
        if (ImGui::SliderInt("Max Diffuse Depth (-1=global)", &ui.settings.maxDiffuseDepth, -1,
                             15)) {
            mut.resetChanged = true;
        }
        if (ImGui::SliderInt("Max Glossy Depth (-1=global)", &ui.settings.maxGlossyDepth, -1, 15)) {
            mut.resetChanged = true;
        }
        if (ImGui::SliderInt("Max Transmission Depth (-1=global)",
                             &ui.settings.maxTransmissionDepth, -1, 15)) {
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
        ImGui::SameLine();
        if (ImGui::Button("Browse...##Disp")) {
            if (const auto chosen =
                    ShowOpenFileDialog(FileDialogFilter::kDisplacementMap, ui.dispMapBuf)) {
                std::snprintf(ui.dispMapBuf, sizeof(ui.dispMapBuf), "%s", chosen->c_str());
            }
        }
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
        ImGui::SameLine();
        if (ImGui::Button("Browse...##Ocio")) {
            if (const auto chosen =
                    ShowOpenFileDialog(FileDialogFilter::kColorLutOrOcio, ui.ocioConfigBuf)) {
                ApplyColorLutOrOcioPath(*chosen, ui, mut);
            }
        }
        ImGui::InputText("3D LUT Path", ui.lutPathBuf, sizeof(ui.lutPathBuf));
        ImGui::SameLine();
        if (ImGui::Button("Browse...##Lut")) {
            if (const auto chosen =
                    ShowOpenFileDialog(FileDialogFilter::kColorLutOrOcio, ui.lutPathBuf)) {
                ApplyColorLutOrOcioPath(*chosen, ui, mut);
            }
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

    if (ImGui::CollapsingHeader("Interactivity Tuning")) {
        ImGui::Checkbox("Dynamic Interactivity", &ui.dynamicInteractive);
        ImGui::SliderFloat("GPU Slice Budget", &ui.targetSliceMs, 4.0f, 60.0f, "%.1f ms");
        ImGui::SliderInt("Interactive Bounces", &ui.interactiveMaxDepth, 1, 8);
        ImGui::SliderFloat("Min Interactive Scale", &ui.minInteractiveScale, 0.125f, 1.0f, "%.3f");
    }

    constexpr auto kAovNames = EnumUiLabels(kAovViewModeDescriptors);
    int aovIdx = EnumDescriptorIndex(kAovViewModeDescriptors, ui.settings.aovMode);
    if (ImGui::Combo("View AOV", &aovIdx, kAovNames.data(), static_cast<int>(kAovNames.size()))) {
        ui.settings.aovMode = kAovViewModeDescriptors[static_cast<size_t>(aovIdx)].value;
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
                ? scene.cameras[static_cast<size_t>(ui.activeCamIdx)].params
                : scene.ActiveCamera();
        camCtrl.Reset(resetCam);
        std::snprintf(ui.lensPathBuf, sizeof(ui.lensPathBuf), "%s",
                      camCtrl.Current().lensFile.c_str());
        mut.camChanged = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Save PNG")) {
        RenderCommand c;
        c.type = RenderCommandType::kSavePng;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }
    ImGui::SameLine();
    if (ImGui::Button("Save EXR")) {
        RenderCommand c;
        c.type = RenderCommandType::kSaveExr;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }
    ImGui::SameLine();
    if (ImGui::Button("Save Multi-EXR")) {
        RenderCommand c;
        c.type = RenderCommandType::kSaveMultiLayerExr;
        PushCoalescedCommand(&mut.pendingCmds, std::move(c));
    }

    const std::string stem = SanitizeOutputStem(scene.sceneName, ui.currentSceneId);
    if (ImGui::Button("Save Image As...")) {
        if (const auto chosen =
                ShowSaveFileDialog(FileDialogFilter::kImageSavePng, stem + "_preview.png")) {
            RenderCommand c;
            c.type = RenderCommandType::kSavePng;
            c.path = *chosen;
            PushCoalescedCommand(&mut.pendingCmds, std::move(c));
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Save EXR As...")) {
        if (const auto chosen =
                ShowSaveFileDialog(FileDialogFilter::kImageSaveExr, stem + "_preview.exr")) {
            RenderCommand c;
            c.type = RenderCommandType::kSaveExr;
            c.path = *chosen;
            PushCoalescedCommand(&mut.pendingCmds, std::move(c));
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Save Multi-EXR As...")) {
        if (const auto chosen =
                ShowSaveFileDialog(FileDialogFilter::kImageSaveExr, stem + "_multilayer.exr")) {
            RenderCommand c;
            c.type = RenderCommandType::kSaveMultiLayerExr;
            c.path = *chosen;
            PushCoalescedCommand(&mut.pendingCmds, std::move(c));
        }
    }

    if (!rep.exportMsg.empty()) {
        ImGui::TextColored(ImVec4(0.4f, 1.0f, 0.5f, 1.0f), "%s", rep.exportMsg.c_str());
    }
    ImGui::Separator();
    ImGui::TextWrapped("Controls: Left-drag Orbit | Right-drag Pan | Scroll Zoom | WASD+QE Fly | "
                       "Alt+Click Focus | Ctrl+Drag Crop | I Inspector");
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

    float alb[3] = {ui.editMat.albedo.x, ui.editMat.albedo.y, ui.editMat.albedo.z};
    if (ImGui::ColorEdit3("Albedo", alb)) {
        ui.editMat.albedo = Vec3f(alb[0], alb[1], alb[2]);
        matChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    matChanged |= ImGui::SliderFloat("Roughness", &ui.editMat.roughness, 0.0f, 1.0f, "%.3f");
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    matChanged |= ImGui::SliderFloat("Metallic", &ui.editMat.metallic, 0.0f, 1.0f, "%.3f");
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    matChanged |= ImGui::SliderFloat("IOR", &ui.editMat.ior, 1.0f, 3.0f, "%.3f");
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    matChanged |= ImGui::SliderFloat("Clearcoat", &ui.editMat.clearcoat, 0.0f, 1.0f, "%.3f");
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    float emCol[3] = {ui.editMat.emissionColor.x, ui.editMat.emissionColor.y,
                      ui.editMat.emissionColor.z};
    if (ImGui::ColorEdit3("Emission Color", emCol)) {
        ui.editMat.emissionColor = Vec3f(emCol[0], emCol[1], emCol[2]);
        matChanged = true;
        emitChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ImGui::SliderFloat("Emission Scale", &ui.editMat.emissionScale, 0.0f, 100.0f, "%.2f",
                           ImGuiSliderFlags_Logarithmic)) {
        matChanged = true;
        emitChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    matChanged |=
        ImGui::SliderFloat("Transmission", &ui.editMat.transmissionWeight, 0.0f, 1.0f, "%.3f");
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    matChanged |=
        ImGui::SliderFloat("Subsurface", &ui.editMat.subsurfaceWeight, 0.0f, 1.0f, "%.3f");
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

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
    float col[3] = {ui.editLight.color.x, ui.editLight.color.y, ui.editLight.color.z};
    if (ImGui::ColorEdit3("Light Color", col)) {
        ui.editLight.color = Vec3f(col[0], col[1], col[2]);
        lightChanged = true;
    }
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    lightChanged |= ImGui::SliderFloat("Light Intensity", &ui.editLight.intensity, 0.0f, 500.0f,
                                       "%.2f", ImGuiSliderFlags_Logarithmic);
    if (ImGui::IsItemActive()) mut.sliderInteracting = true;

    if (ui.editLight.type != PunctualLightType::kDirectional) {
        float pos[3] = {ui.editLight.position.x, ui.editLight.position.y, ui.editLight.position.z};
        if (ImGui::DragFloat3("Light Position", pos, 0.05f)) {
            ui.editLight.position = Point3f(pos[0], pos[1], pos[2]);
            lightChanged = true;
        }
        if (ImGui::IsItemActive()) mut.sliderInteracting = true;
    }
    if (ui.editLight.type == PunctualLightType::kDirectional ||
        ui.editLight.type == PunctualLightType::kSpot ||
        ui.editLight.type == PunctualLightType::kDisk ||
        ui.editLight.type == PunctualLightType::kQuad) {
        float dir[3] = {ui.editLight.direction.x, ui.editLight.direction.y,
                        ui.editLight.direction.z};
        if (ImGui::DragFloat3("Light Direction", dir, 0.02f)) {
            ui.editLight.direction = Vec3f(dir[0], dir[1], dir[2]);
            lightChanged = true;
        }
        if (ImGui::IsItemActive()) mut.sliderInteracting = true;
    }
    if (ui.editLight.type == PunctualLightType::kSphere ||
        ui.editLight.type == PunctualLightType::kDisk) {
        lightChanged |=
            ImGui::SliderFloat("Light Radius", &ui.editLight.radius, 0.0f, 5.0f, "%.3f");
        if (ImGui::IsItemActive()) mut.sliderInteracting = true;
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
    if (!viewport.InitQuad()) {
        std::fprintf(stderr, "Failed to initialize OpenGL viewport quad shaders\n");
        viewport.Destroy();
        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        glfwDestroyWindow(window);
        glfwTerminate();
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
    ctrl.settings = opts.render;
    ctrl.settings.maxDepth = std::clamp(ctrl.settings.maxDepth, 1, 64);
    ctrl.settings.volumeMaxDepth = std::clamp(ctrl.settings.volumeMaxDepth, 0, 64);
    ctrl.settings.sssMaxSteps = std::max(0, ctrl.settings.sssMaxSteps);
    ctrl.enableDenoise = opts.enableDenoise;
    if (opts.enableDenoise && !opts.aovExplicit) {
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
            if (!syncedInitialSettings && cachedScene.hasInitialSettings) {
                ui.settings = cachedScene.initialSettings;
                syncedInitialSettings = true;
                if (!opts.width.has_value() && !opts.height.has_value() &&
                    cachedScene.initialRenderWidth > 0u && cachedScene.initialRenderHeight > 0u &&
                    (cachedScene.initialRenderWidth != width ||
                     cachedScene.initialRenderHeight != height)) {
                    width = cachedScene.initialRenderWidth;
                    height = cachedScene.initialRenderHeight;
                    ui.filmWidth = width;
                    ui.filmHeight = height;
                    ui.filmWidthEdit = static_cast<int>(width);
                    ui.filmHeightEdit = static_cast<int>(height);
                    glfwSetWindowSize(window, static_cast<int>(width), static_cast<int>(height));
                    viewport.Resize(width, height);
                    skipFbTrackThisFrame = true;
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
                std::snprintf(ui.envPathBuf, sizeof(ui.envPathBuf), "%s",
                              cachedScene.envMapPath.c_str());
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
                ui.fogPhaseIdx =
                    EnumDescriptorIndex(kPhaseFunctionTypeDescriptors, cachedScene.fogPhase);
                ui.syncedSkyFog = true;
            }
            const bool matListChanged = cachedScene.resetCameraOnRevision ||
                                        cachedScene.sceneName != ui.prevMatSceneName ||
                                        cachedScene.materialEntries.size() != ui.prevMatCount;
            if (matListChanged && !cachedScene.materialEntries.empty()) {
                ui.selectedMatIdx = std::clamp(
                    ui.selectedMatIdx, 0, static_cast<int>(cachedScene.materialEntries.size()) - 1);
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
                    ui.selectedLightIdx =
                        std::clamp(ui.selectedLightIdx, 0,
                                   static_cast<int>(cachedScene.punctualLights.size()) - 1);
                }
                ui.editLight = cachedScene.punctualLights[static_cast<size_t>(ui.selectedLightIdx)];
            }
            ui.prevLightCount = cachedScene.punctualLights.size();
            ui.prevLightSceneName = cachedScene.sceneName;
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

        // Non-blocking upload of latest completed GPU frame (never stalls on renderStream)
        displayExchange.TryConsumeToViewport(viewport, filmW, filmH, displayStream);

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
        bool postedProbe = false;

        ProcessDroppedFiles(droppedFiles, window, camCtrl, ui, mut);

        if (cachedScene.hasAnimation && ui.animPlayback.playing) {
            if (!ui.pauseRender) {
                isInteractingNow = true;
            }
            const bool animFrameReady =
                !rep.isBusyLoading && !ui.pauseRender &&
                ((rep.completedAnimFrameGen >= ui.inflightAnimFrameGen &&
                  (ui.inflightAnimFrameGen == 0u || rep.completedSpp >= 1u)) ||
                 (ui.inflightAnimFrameGen > rep.completedAnimFrameGen &&
                  (now - ui.animCmdSentTime) >= std::chrono::seconds(2)));
            if (animFrameReady) {
                const float stepDt = std::clamp(
                    std::chrono::duration<float>(now - ui.lastAnimStepTime).count(), 0.0f, 0.25f);
                ui.lastAnimStepTime = now;
                if (ui.animPlayback.Advance(stepDt, cachedScene.animDuration)) {
                    RenderCommand c;
                    c.type = RenderCommandType::kSetAnimTime;
                    c.animTime = ui.animPlayback.timeSec;
                    c.animFrameGen = ++ui.nextAnimFrameGen;
                    c.animClipIdx = ui.animClipIdx;
                    c.skinningMode = ui.skinningMode;
                    ui.inflightAnimFrameGen = c.animFrameGen;
                    ui.animCmdSentTime = now;
                    PushCoalescedCommand(&mut.pendingCmds, std::move(c));
                }
            }
        }

        PixelProbeReply afReply{};
        if (pixelProbe.PollAutofocusReply(&seenAfReplyGen, &afReply)) {
            ui.pickFocusMode = false;
            ApplyAutofocusFromProbe(afReply.probe, camCtrl, ui, mut);
        }
        PixelProbeReply inspectReply{};
        if (pixelProbe.PollInspectReply(&seenInspectReplyGen, &inspectReply)) {
            ui.inspectedProbe = inspectReply.probe;
        }

        HandleViewportInput(window, io, camCtrl, ui, pixelProbe, &postedProbe, dt, fbW, fbH, glRect,
                            filmW, filmH, mut, &isInteractingNow);

        DrawControlPanels(devProp, io, fbW, fbH, filmW, filmH, rep, cachedScene, camCtrl, ui, mut);
        DrawViewportOverlays(fbW, fbH, glRect, filmW, filmH, io, ui);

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
        (void)postedProbe;
        ctrl.cv.notify_all();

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
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}

} // namespace pbrt
