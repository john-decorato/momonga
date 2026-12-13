#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace pbrt {

class MemoryArena {
public:
    explicit MemoryArena(std::size_t blockSize = 262144)
        : blockSize_(std::max<std::size_t>(blockSize, 64)) {}

    ~MemoryArena() {
        RunDestructors();
        FreeAligned(currentBlock_);
        for (const Block& block : usedBlocks_) {
            FreeAligned(block.ptr);
        }
        for (const Block& block : availableBlocks_) {
            FreeAligned(block.ptr);
        }
    }

    MemoryArena(const MemoryArena&) = delete;
    MemoryArena& operator=(const MemoryArena&) = delete;

    void* Alloc(std::size_t nBytes, std::size_t alignment = 16) {
        if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
            throw std::bad_alloc();
        }

        std::size_t alignedPos = currentBlockPos_;
        bool fitsInCurrent = false;
        if (currentBlock_ != nullptr) {
            const std::uintptr_t baseAddr =
                reinterpret_cast<std::uintptr_t>(currentBlock_) + currentBlockPos_;
            const std::size_t mask = alignment - 1;
            const std::size_t misalign = static_cast<std::size_t>(baseAddr & mask);
            const std::size_t padding = (misalign == 0) ? 0 : (alignment - misalign);
            const std::size_t remaining = currentAllocSize_ - currentBlockPos_;
            if (padding <= remaining && nBytes <= remaining - padding) {
                alignedPos = currentBlockPos_ + padding;
                fitsInCurrent = true;
            }
        }

        if (!fitsInCurrent) {
            Block nextBlock{};
            std::size_t nextAlignedPos = 0;
            auto reusedIter = availableBlocks_.end();
            for (auto iter = availableBlocks_.begin(); iter != availableBlocks_.end(); ++iter) {
                const std::uintptr_t baseAddr = reinterpret_cast<std::uintptr_t>(iter->ptr);
                const std::size_t misalign = static_cast<std::size_t>(baseAddr & (alignment - 1));
                const std::size_t padding = (misalign == 0) ? 0 : (alignment - misalign);
                if (padding <= iter->size && nBytes <= iter->size - padding) {
                    nextBlock = *iter;
                    reusedIter = iter;
                    nextAlignedPos = padding;
                    break;
                }
            }

            bool allocatedFresh = false;
            if (nextBlock.ptr == nullptr) {
                const std::size_t blockAlign = std::max<std::size_t>(64, alignment);
                const std::size_t reqSize = std::max(nBytes, blockSize_);
                std::size_t actualSize = 0;
                std::uint8_t* ptr = AllocAligned(reqSize, blockAlign, &actualSize);
                nextBlock = Block{actualSize, ptr};
                allocatedFresh = true;
            }

            if (currentBlock_ != nullptr) {
                try {
                    usedBlocks_.push_back(Block{currentAllocSize_, currentBlock_});
                } catch (...) {
                    if (allocatedFresh) {
                        FreeAligned(nextBlock.ptr);
                    }
                    throw;
                }
            }

            if (!allocatedFresh) {
                availableBlocks_.erase(reusedIter);
            }

            currentBlock_ = nextBlock.ptr;
            currentAllocSize_ = nextBlock.size;
            currentBlockPos_ = 0;
            alignedPos = nextAlignedPos;
        }

        void* ret = currentBlock_ + alignedPos;
        currentBlockPos_ = alignedPos + nBytes;
        return ret;
    }

    template <typename T, typename... Args> T* AllocNew(Args&&... args) {
        void* mem = Alloc(sizeof(T), alignof(T));
        T* obj = ::new (mem) T(std::forward<Args>(args)...);
        if constexpr (!std::is_trivially_destructible_v<T>) {
            try {
                destructors_.push_back(DestructorEntry{&DestroyArray<T>, obj, 1});
            } catch (...) {
                obj->~T();
                throw;
            }
        }
        return obj;
    }

    template <typename T> T* AllocArray(std::size_t n, bool zeroInit = true) {
        if (n == 0) {
            return nullptr;
        }
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_alloc();
        }
        const std::size_t totalBytes = n * sizeof(T);
        void* mem = Alloc(totalBytes, alignof(T));
        T* ret = static_cast<T*>(mem);
        if constexpr (std::is_trivially_default_constructible_v<T> &&
                      std::is_trivially_destructible_v<T>) {
            if (zeroInit) {
                std::memset(static_cast<void*>(ret), 0, totalBytes);
            }
            return ret;
        } else {
            (void)zeroInit;
            if constexpr (std::is_nothrow_default_constructible_v<T>) {
                for (std::size_t i = 0; i < n; ++i) {
                    ::new (static_cast<void*>(ret + i)) T();
                }
            } else {
                std::size_t constructed = 0;
                try {
                    for (; constructed < n; ++constructed) {
                        ::new (static_cast<void*>(ret + constructed)) T();
                    }
                } catch (...) {
                    for (std::size_t i = constructed; i > 0; --i) {
                        ret[i - 1].~T();
                    }
                    throw;
                }
            }
            if constexpr (!std::is_trivially_destructible_v<T>) {
                try {
                    destructors_.push_back(DestructorEntry{&DestroyArray<T>, ret, n});
                } catch (...) {
                    DestroyArray<T>(ret, n);
                    throw;
                }
            }
            return ret;
        }
    }

    void Reset() {
        RunDestructors();
        currentBlockPos_ = 0;
        availableBlocks_.splice(availableBlocks_.begin(), usedBlocks_);
    }

    std::size_t TotalAllocated() const {
        std::size_t total = currentAllocSize_;
        for (const Block& b : usedBlocks_) {
            total += b.size;
        }
        for (const Block& b : availableBlocks_) {
            total += b.size;
        }
        return total;
    }

private:
    struct Block {
        std::size_t size = 0;
        std::uint8_t* ptr = nullptr;
    };

    struct DestructorEntry {
        void (*destroy)(void*, std::size_t) noexcept = nullptr;
        void* ptr = nullptr;
        std::size_t count = 0;
    };

    template <typename T> static void DestroyArray(void* ptr, std::size_t count) noexcept {
        T* arr = static_cast<T*>(ptr);
        for (std::size_t i = count; i > 0; --i) {
            arr[i - 1].~T();
        }
    }

    void RunDestructors() noexcept {
        for (std::size_t i = destructors_.size(); i > 0; --i) {
            const DestructorEntry& entry = destructors_[i - 1];
            entry.destroy(entry.ptr, entry.count);
        }
        destructors_.clear();
    }

    static std::uint8_t* AllocAligned(std::size_t size, std::size_t alignment,
                                      std::size_t* outActualSize) {
        const std::size_t effAlign = std::max<std::size_t>(64, alignment);
        if ((effAlign & (effAlign - 1)) != 0 ||
            size > std::numeric_limits<std::size_t>::max() - (effAlign - 1)) {
            throw std::bad_alloc();
        }
        std::size_t alignedSize = (size + effAlign - 1) & ~(effAlign - 1);
        if (alignedSize == 0) {
            alignedSize = effAlign;
        }
#ifdef _WIN32
        void* ptr = _aligned_malloc(alignedSize, effAlign);
#else
        void* ptr = std::aligned_alloc(effAlign, alignedSize);
#endif
        if (ptr == nullptr) {
            throw std::bad_alloc();
        }
        if (outActualSize != nullptr) {
            *outActualSize = alignedSize;
        }
        return static_cast<std::uint8_t*>(ptr);
    }

    static void FreeAligned(void* ptr) noexcept {
        if (ptr != nullptr) {
#ifdef _WIN32
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
        }
    }

    const std::size_t blockSize_;
    std::size_t currentBlockPos_ = 0;
    std::size_t currentAllocSize_ = 0;
    std::uint8_t* currentBlock_ = nullptr;
    std::list<Block> usedBlocks_;
    std::list<Block> availableBlocks_;
    std::vector<DestructorEntry> destructors_;
};

} // namespace pbrt
