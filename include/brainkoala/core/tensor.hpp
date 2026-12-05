#pragma once

#include "brainkoala/core/memory.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <span>

namespace brainkoala::core {

class TensorShape final {
public:
    static constexpr std::size_t max_rank = 8;

    explicit TensorShape(
        std::span<const std::size_t> dimensions
    );

    [[nodiscard]]
    std::size_t rank() const noexcept;

    [[nodiscard]]
    std::size_t elements() const noexcept;

    [[nodiscard]]
    std::size_t bytes() const noexcept;

    [[nodiscard]]
    std::size_t dimension(std::size_t axis) const;

    [[nodiscard]]
    std::size_t offset(
        std::span<const std::size_t> indices
    ) const;

private:
    std::array<std::size_t, max_rank> dimensions_{};
    std::size_t rank_ = 0;
    std::size_t elements_ = 0;
};

class Tensor final {
public:
    Tensor(
        std::span<const std::size_t> dimensions,
        const MemoryBudget& budget
    );

    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    Tensor(Tensor&&) noexcept = default;
    Tensor& operator=(Tensor&&) = delete;

    [[nodiscard]]
    const TensorShape& shape() const;

    [[nodiscard]]
    std::span<float> values() noexcept;

    [[nodiscard]]
    std::span<const float> values() const noexcept;

    float& at(std::span<const std::size_t> indices);

    const float& at(
        std::span<const std::size_t> indices
    ) const;

private:
    TensorShape shape_;
    MemoryBudget::Lease lease_;
    std::unique_ptr<float[]> data_;
};

} // namespace brainkoala::core
