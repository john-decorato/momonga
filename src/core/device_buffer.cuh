#pragma once

#include "core/cuda_check.cuh"

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

namespace pbrt {

inline bool SupportsStreamOrderedAlloc() {
    static const bool supported = []() {
        int dev = 0;
        cudaError_t devErr = cudaGetDevice(&dev);
        if (devErr != cudaSuccess) {
            (void)cudaGetLastError(); // gpu-lint: allow-unchecked-cuda (probe fallback)
            return false;
        }
        int attr = 0;
        cudaError_t attrErr = cudaDeviceGetAttribute(&attr, cudaDevAttrMemoryPoolsSupported, dev);
        if (attrErr != cudaSuccess) {
            (void)cudaGetLastError(); // gpu-lint: allow-unchecked-cuda (probe fallback)
            return false;
        }
        return attr != 0;
    }();
    return supported;
}

template <typename T> class PinnedBuffer {
public:
    PinnedBuffer() = default;
    explicit PinnedBuffer(std::size_t count) { Resize(count); }

    ~PinnedBuffer() { FreeNoThrow(); }

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    PinnedBuffer(PinnedBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)), count_(std::exchange(other.count_, 0)),
          capacity_(std::exchange(other.capacity_, 0)) {}

    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
        if (this != &other) {
            FreeNoThrow();
            ptr_ = std::exchange(other.ptr_, nullptr);
            count_ = std::exchange(other.count_, 0);
            capacity_ = std::exchange(other.capacity_, 0);
        }
        return *this;
    }

    void Resize(std::size_t count) {
        if (count <= capacity_) {
            count_ = count;
            return;
        }
        Free();
        if (count > 0) {
            const std::size_t bytes = count * sizeof(T);
            CUDA_CHECK(cudaHostAlloc(&ptr_, bytes, cudaHostAllocDefault));
            count_ = count;
            capacity_ = count;
        }
    }

    void Zero() {
        if (ptr_ != nullptr && count_ > 0) {
            std::memset(ptr_, 0, count_ * sizeof(T));
        }
    }

    void Free() {
        if (ptr_ != nullptr) {
            CUDA_CHECK(cudaFreeHost(ptr_));
            ptr_ = nullptr;
            count_ = 0;
            capacity_ = 0;
        }
    }

    T* Data() { return ptr_; }
    const T* Data() const { return ptr_; }
    std::size_t Size() const { return count_; }
    std::size_t Capacity() const { return capacity_; }
    bool Empty() const { return count_ == 0; }

    T& operator[](std::size_t idx) {
        PBRT_DASSERT(idx < count_);
        return ptr_[idx];
    }

    const T& operator[](std::size_t idx) const {
        PBRT_DASSERT(idx < count_);
        return ptr_[idx];
    }

private:
    void FreeNoThrow() noexcept {
        if (ptr_ != nullptr) {
            cudaError_t err = cudaFreeHost(ptr_); // gpu-lint: allow-unchecked-cuda (dtor)
            if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
                std::fprintf(stderr, "CUDA free host warning in ~PinnedBuffer: %s\n",
                             cudaGetErrorString(err));
                std::fflush(stderr);
            }
            ptr_ = nullptr;
            count_ = 0;
            capacity_ = 0;
        }
    }

    T* ptr_ = nullptr;
    std::size_t count_ = 0;
    std::size_t capacity_ = 0;
};

template <typename T> class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t count) { Resize(count); }

    ~DeviceBuffer() { FreeNoThrow(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)), count_(std::exchange(other.count_, 0)),
          capacity_(std::exchange(other.capacity_, 0)),
          allocStream_(std::exchange(other.allocStream_, nullptr)),
          allocEvent_(std::exchange(other.allocEvent_, nullptr)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            FreeNoThrow();
            ptr_ = std::exchange(other.ptr_, nullptr);
            count_ = std::exchange(other.count_, 0);
            capacity_ = std::exchange(other.capacity_, 0);
            allocStream_ = std::exchange(other.allocStream_, nullptr);
            allocEvent_ = std::exchange(other.allocEvent_, nullptr);
        }
        return *this;
    }

    void Resize(std::size_t count) {
        if (count <= capacity_) {
            SyncAllocStreamForHostOp();
            count_ = count;
            return;
        }
        Free();
        if (count > 0) {
            CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T)));
            count_ = count;
            capacity_ = count;
            allocStream_ = nullptr;
        }
    }

    void ResizeAsync(std::size_t count, cudaStream_t stream) {
        if (count <= capacity_) {
            SyncAllocStreamForStreamOp(stream);
            count_ = count;
            return;
        }
        FreeAsync(stream);
        if (count > 0) {
            const std::size_t bytes = count * sizeof(T);
            if (SupportsStreamOrderedAlloc()) {
                CUDA_CHECK(cudaMallocAsync(&ptr_, bytes, stream));
                if (allocEvent_ == nullptr) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&allocEvent_, cudaEventDisableTiming));
                }
                CUDA_CHECK(cudaEventRecord(allocEvent_, stream));
                allocStream_ = stream;
            } else {
                CUDA_CHECK(cudaMalloc(&ptr_, bytes));
                allocStream_ = nullptr;
            }
            count_ = count;
            capacity_ = count;
        }
    }

    void Free() {
        if (ptr_ != nullptr) {
            SyncAllocStreamForHostOp();
            CUDA_CHECK(cudaFree(ptr_));
            ptr_ = nullptr;
            count_ = 0;
            capacity_ = 0;
            allocStream_ = nullptr;
            DestroyAllocEvent();
        }
    }

    void FreeAsync(cudaStream_t stream) {
        if (ptr_ != nullptr) {
            if (IsStreamOrdered()) {
                SyncAllocStreamForStreamOp(stream);
                CUDA_CHECK(cudaFreeAsync(ptr_, stream));
            } else {
                CUDA_CHECK(cudaFree(ptr_));
            }
            ptr_ = nullptr;
            count_ = 0;
            capacity_ = 0;
            allocStream_ = nullptr;
            DestroyAllocEvent();
        }
    }

    void Zero() {
        if (ptr_ != nullptr && count_ > 0) {
            SyncAllocStreamForHostOp();
            CUDA_CHECK(cudaMemset(ptr_, 0, count_ * sizeof(T)));
        }
    }

    void ZeroAsync(cudaStream_t stream) {
        if (ptr_ != nullptr && count_ > 0) {
            SyncAllocStreamForStreamOp(stream);
            CUDA_CHECK(cudaMemsetAsync(ptr_, 0, count_ * sizeof(T), stream));
        }
    }

    void Upload(const T* hostData, std::size_t count) {
        if (count > capacity_) {
            Resize(count);
        } else {
            SyncAllocStreamForHostOp();
            count_ = count;
        }
        if (count > 0) {
            CUDA_CHECK(cudaMemcpy(ptr_, hostData, count * sizeof(T), cudaMemcpyHostToDevice));
        }
    }

    void Upload(const std::vector<T>& hostVec) { Upload(hostVec.data(), hostVec.size()); }

    void Sync(const T* hostData, std::size_t count) {
        if (count > 0) {
            Upload(hostData, count);
        } else {
            Free();
        }
    }

    void Sync(const std::vector<T>& hostVec) { Sync(hostVec.data(), hostVec.size()); }

    void UploadAsync(const T* hostData, std::size_t count, cudaStream_t stream) {
        if (count > capacity_) {
            ResizeAsync(count, stream);
        } else {
            SyncAllocStreamForStreamOp(stream);
            count_ = count;
        }
        if (count > 0) {
            const std::size_t bytes = count * sizeof(T);
            CUDA_CHECK(cudaMemcpyAsync(ptr_, hostData, bytes, cudaMemcpyHostToDevice, stream));
        }
    }

    void UploadAsync(const std::vector<T>& hostVec, cudaStream_t stream) {
        UploadAsync(hostVec.data(), hostVec.size(), stream);
    }

    void UploadAsync(const PinnedBuffer<T>& pinned, cudaStream_t stream) {
        UploadAsync(pinned.Data(), pinned.Size(), stream);
    }

    void UploadAsync(const PinnedBuffer<T>& pinned, std::size_t count, cudaStream_t stream) {
        PBRT_ASSERT(count <= pinned.Size());
        UploadAsync(pinned.Data(), count, stream);
    }

    void Download(T* hostData, std::size_t count) const {
        if (count > 0 && ptr_ != nullptr) {
            SyncAllocStreamForHostOp();
            CUDA_CHECK(cudaMemcpy(hostData, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }

    void DownloadAsync(T* hostData, std::size_t count, cudaStream_t stream) const {
        if (count > 0 && ptr_ != nullptr) {
            SyncAllocStreamForStreamOp(stream);
            const std::size_t bytes = count * sizeof(T);
            CUDA_CHECK(cudaMemcpyAsync(hostData, ptr_, bytes, cudaMemcpyDeviceToHost, stream));
        }
    }

    void CopyFromAsync(const DeviceBuffer<T>& src, std::size_t count, cudaStream_t stream) {
        if (count > capacity_) {
            if (IsStreamOrdered() || ptr_ == nullptr) {
                ResizeAsync(count, stream);
            } else {
                Resize(count);
            }
        } else {
            SyncAllocStreamForStreamOp(stream);
            count_ = count;
        }
        if (count > 0 && src.Data() != nullptr) {
            src.SyncAllocStreamForStreamOp(stream);
            CUDA_CHECK(cudaMemcpyAsync(ptr_, src.Data(), count * sizeof(T),
                                       cudaMemcpyDeviceToDevice, stream));
        }
    }

    std::vector<T> DownloadVector() const {
        std::vector<T> out(count_);
        Download(out.data(), count_);
        return out;
    }

    T* Data() { return ptr_; }
    const T* Data() const { return ptr_; }
    std::size_t Size() const { return count_; }
    std::size_t Capacity() const { return capacity_; }
    bool Empty() const { return count_ == 0; }
    bool IsStreamOrdered() const { return allocEvent_ != nullptr; }
    cudaStream_t AllocStream() const { return allocStream_; }

private:
    void DestroyAllocEvent() {
        if (allocEvent_ != nullptr) {
            CUDA_CHECK(cudaEventDestroy(allocEvent_));
            allocEvent_ = nullptr;
        }
    }

    void SyncAllocStreamForHostOp() const {
        if (ptr_ != nullptr && allocEvent_ != nullptr) {
            CUDA_CHECK(cudaEventSynchronize(allocEvent_));
        }
    }

    void SyncAllocStreamForStreamOp(cudaStream_t targetStream) const {
        if (ptr_ != nullptr && allocEvent_ != nullptr && targetStream != allocStream_) {
            CUDA_CHECK(cudaStreamWaitEvent(targetStream, allocEvent_, 0));
        }
    }

    void FreeNoThrow() noexcept {
        if (ptr_ != nullptr) {
            cudaError_t err = cudaFree(ptr_); // gpu-lint: allow-unchecked-cuda (dtor)
            if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
                std::fprintf(stderr, "CUDA free warning in ~DeviceBuffer: %s\n",
                             cudaGetErrorString(err));
                std::fflush(stderr);
            }
            ptr_ = nullptr;
            count_ = 0;
            capacity_ = 0;
            allocStream_ = nullptr;
        }
        if (allocEvent_ != nullptr) {
            cudaError_t evErr =
                cudaEventDestroy(allocEvent_); // gpu-lint: allow-unchecked-cuda (dtor)
            if (evErr != cudaSuccess && evErr != cudaErrorCudartUnloading) {
                std::fprintf(stderr, "CUDA event destroy warning in ~DeviceBuffer: %s\n",
                             cudaGetErrorString(evErr));
                std::fflush(stderr);
            }
            allocEvent_ = nullptr;
        }
    }

    T* ptr_ = nullptr;
    std::size_t count_ = 0;
    std::size_t capacity_ = 0;
    cudaStream_t allocStream_ = nullptr;
    cudaEvent_t allocEvent_ = nullptr;
};

template <typename... Bufs> inline void ResizeBuffers(std::size_t count, Bufs&... bufs) {
    (bufs.Resize(count), ...);
}

template <typename... Sidecars>
inline void ResizeIfAllocatedAll(uint32_t cap, Sidecars&... sidecars) {
    (sidecars.ResizeIfAllocated(cap), ...);
}

template <typename... Bufs> inline void ZeroBuffers(Bufs&... bufs) {
    (bufs.Zero(), ...);
}

template <typename... Bufs> inline void ZeroBuffersAsync(cudaStream_t stream, Bufs&... bufs) {
    (bufs.ZeroAsync(stream), ...);
}

template <typename... Bufs> inline void FreeBuffers(Bufs&... bufs) {
    (bufs.Free(), ...);
}

template <typename T>
inline bool EnsureBufferElems(DeviceBuffer<T>& buf, std::size_t elems, cudaStream_t stream,
                              bool zeroOnGrow) {
    if (buf.Size() >= elems) return false;
    buf.Resize(elems);
    if (zeroOnGrow) buf.ZeroAsync(stream);
    return true;
}

template <typename... Bufs>
inline bool EnsureBuffersElems(std::size_t elems, cudaStream_t stream, bool zeroOnGrow,
                               Bufs&... bufs) {
    bool grew = false;
    auto check = [&](auto& buf) {
        if (EnsureBufferElems(buf, elems, stream, zeroOnGrow)) grew = true;
    };
    (check(bufs), ...);
    return grew;
}

} // namespace pbrt
