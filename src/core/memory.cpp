#include "brainkoala/core/memory.hpp"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace brainkoala::core {

struct MemoryBudget::State final {
    explicit State(std::size_t maximum)
        : limit(maximum) {}

    const std::size_t limit;
    std::size_t used = 0;
    std::size_t peak = 0;
    std::mutex mutex;
};

MemoryBudget::MemoryBudget(std::size_t limit_bytes)
    : state_(std::make_shared<State>(limit_bytes)) {}

MemoryBudget::Lease::Lease(
    std::shared_ptr<State> state,
    std::size_t bytes
) noexcept
    : state_(std::move(state)),
      bytes_(bytes) {}

MemoryBudget::Lease::Lease(Lease&& other) noexcept
    : state_(std::move(other.state_)),
      bytes_(std::exchange(other.bytes_, 0)) {}

MemoryBudget::Lease::~Lease() {
    if (state_) {
        const std::lock_guard lock(state_->mutex);
        state_->used -= bytes_;
    }
}

std::size_t MemoryBudget::Lease::bytes() const noexcept {
    return bytes_;
}

MemoryBudget::Lease MemoryBudget::reserve(
    std::size_t bytes
) const {
    if (bytes == 0) {
        throw std::invalid_argument(
            "Zero-byte reservation"
        );
    }

    const std::lock_guard lock(state_->mutex);

    if (bytes > state_->limit - state_->used) {
        throw std::length_error(
            "Aggregate memory budget exceeded"
        );
    }

    state_->used += bytes;
    state_->peak = std::max(
        state_->peak,
        state_->used
    );

    return Lease(state_, bytes);
}

MemoryBudget::Snapshot MemoryBudget::snapshot() const {
    const std::lock_guard lock(state_->mutex);

    return {
        state_->limit,
        state_->used,
        state_->peak
    };
}

} // namespace brainkoala::core
