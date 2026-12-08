#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <list>
#include <new>
#include <utility>

namespace pbrt {

// PBRT v3 cache-line aligned MemoryArena for host BVH construction and collapse.
class MemoryArena {
public:
    explicit MemoryArena(std::size_t blockSize = 262144) : blockSize_(blockSize) {}

    ~MemoryArena() {
        FreeAligned(currentBlock_);
        for (auto& block : usedBlocks_)
            FreeAligned(block.second);
        for (auto& block : availableBlocks_)
            FreeAligned(block.second);
    }

    MemoryArena(const MemoryArena&) = delete;
    MemoryArena& operator=(const MemoryArena&) = delete;

    void* Alloc(std::size_t nBytes) {
        constexpr std::size_t kAlign = 16;
        nBytes = (nBytes + kAlign - 1) & ~(kAlign - 1);
        if (currentBlockPos_ + nBytes > currentAllocSize_) {
            if (currentBlock_ != nullptr) {
                usedBlocks_.emplace_back(currentAllocSize_, currentBlock_);
                currentBlock_ = nullptr;
                currentAllocSize_ = 0;
            }
            for (auto iter = availableBlocks_.begin(); iter != availableBlocks_.end(); ++iter) {
                if (iter->first >= nBytes) {
                    currentAllocSize_ = iter->first;
                    currentBlock_ = iter->second;
                    availableBlocks_.erase(iter);
                    break;
                }
            }
            if (currentBlock_ == nullptr) {
                currentAllocSize_ = std::max(nBytes, blockSize_);
                currentBlock_ = AllocAligned(currentAllocSize_);
            }
            currentBlockPos_ = 0;
        }
        void* ret = currentBlock_ + currentBlockPos_;
        currentBlockPos_ += nBytes;
        return ret;
    }

    template <typename T, typename... Args> T* AllocNew(Args&&... args) {
        void* mem = Alloc(sizeof(T));
        return ::new (mem) T(std::forward<Args>(args)...);
    }

    template <typename T> T* AllocArray(std::size_t n, bool zeroInit = true) {
        T* ret = static_cast<T*>(Alloc(n * sizeof(T)));
        if (zeroInit) {
            std::memset(ret, 0, n * sizeof(T));
        }
        return ret;
    }

    void Reset() {
        currentBlockPos_ = 0;
        availableBlocks_.splice(availableBlocks_.begin(), usedBlocks_);
    }

    std::size_t TotalAllocated() const {
        std::size_t total = currentAllocSize_;
        for (const auto& b : usedBlocks_)
            total += b.first;
        for (const auto& b : availableBlocks_)
            total += b.first;
        return total;
    }

private:
    static std::uint8_t* AllocAligned(std::size_t size) {
        constexpr std::size_t kCacheLine = 64;
        std::size_t alignedSize = (size + kCacheLine - 1) & ~(kCacheLine - 1);
        return static_cast<std::uint8_t*>(_aligned_malloc(alignedSize, kCacheLine));
    }

    static void FreeAligned(void* ptr) {
        if (ptr != nullptr) {
            _aligned_free(ptr);
        }
    }

    const std::size_t blockSize_;
    std::size_t currentBlockPos_ = 0;
    std::size_t currentAllocSize_ = 0;
    std::uint8_t* currentBlock_ = nullptr;
    std::list<std::pair<std::size_t, std::uint8_t*>> usedBlocks_;
    std::list<std::pair<std::size_t, std::uint8_t*>> availableBlocks_;
};

} // namespace pbrt
