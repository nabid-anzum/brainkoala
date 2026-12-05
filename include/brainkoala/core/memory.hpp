#pragma once

#include <cstddef>
#include <memory>

namespace brainkoala::core {

class MemoryBudget final {
    struct State;

public:
    struct Snapshot final {
        std::size_t limit_bytes;
        std::size_t used_bytes;
        std::size_t peak_bytes;
    };

    class Lease final {
    public:
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& other) noexcept;
        Lease& operator=(Lease&&) = delete;
        ~Lease();

        [[nodiscard]]
        std::size_t bytes() const noexcept;

    private:
        friend class MemoryBudget;

        Lease(
            std::shared_ptr<State> state,
            std::size_t bytes
        ) noexcept;

        std::shared_ptr<State> state_;
        std::size_t bytes_;
    };

    explicit MemoryBudget(std::size_t limit_bytes);

    MemoryBudget(const MemoryBudget&) noexcept = default;
    MemoryBudget& operator=(const MemoryBudget&) = delete;

    [[nodiscard]]
    Lease reserve(std::size_t bytes) const;

    [[nodiscard]]
    Snapshot snapshot() const;

private:
    std::shared_ptr<State> state_;
};

} // namespace brainkoala::core
