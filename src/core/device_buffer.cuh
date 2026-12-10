#pragma once

#include "core/cuda_check.cuh"

#include <cstddef>
#include <cstdio>
#include <utility>
#include <vector>

namespace pbrt {

template <typename T> class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t count) { Resize(count); }

    ~DeviceBuffer() { FreeNoThrow(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)), count_(std::exchange(other.count_, 0)),
          capacity_(std::exchange(other.capacity_, 0)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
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
            CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T)));
            count_ = count;
            capacity_ = count;
        }
    }

    void Free() {
        if (ptr_ != nullptr) {
            CUDA_CHECK(cudaFree(ptr_));
            ptr_ = nullptr;
            count_ = 0;
            capacity_ = 0;
        }
    }

    void Zero() {
        if (ptr_ != nullptr && count_ > 0) {
            CUDA_CHECK(cudaMemset(ptr_, 0, count_ * sizeof(T)));
        }
    }

    void ZeroAsync(cudaStream_t stream) {
        if (ptr_ != nullptr && count_ > 0) {
            CUDA_CHECK(cudaMemsetAsync(ptr_, 0, count_ * sizeof(T), stream));
        }
    }

    void Upload(const T* hostData, std::size_t count) {
        if (count > capacity_) {
            Resize(count);
        } else {
            count_ = count;
        }
        if (count > 0) {
            CUDA_CHECK(cudaMemcpy(ptr_, hostData, count * sizeof(T), cudaMemcpyHostToDevice));
        }
    }

    void Upload(const std::vector<T>& hostVec) { Upload(hostVec.data(), hostVec.size()); }

    void Download(T* hostData, std::size_t count) const {
        if (count > 0 && ptr_ != nullptr) {
            CUDA_CHECK(cudaMemcpy(hostData, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }

    void DownloadAsync(T* hostData, std::size_t count, cudaStream_t stream) const {
        if (count > 0 && ptr_ != nullptr) {
            const std::size_t bytes = count * sizeof(T);
            CUDA_CHECK(cudaMemcpyAsync(hostData, ptr_, bytes, cudaMemcpyDeviceToHost, stream));
        }
    }

    void CopyFromAsync(const DeviceBuffer<T>& src, std::size_t count, cudaStream_t stream) {
        if (count > capacity_) {
            Resize(count);
        } else {
            count_ = count;
        }
        if (count > 0 && src.Data() != nullptr) {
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

private:
    void FreeNoThrow() noexcept {
        if (ptr_ != nullptr) {
            cudaError_t err =
                cudaFree(ptr_); // gpu-lint: allow-unchecked-cuda (no-exit inside destructor)
            if (err != cudaSuccess) {
                std::fprintf(stderr, "CUDA free warning in ~DeviceBuffer: %s\n",
                             cudaGetErrorString(err));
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

} // namespace pbrt
