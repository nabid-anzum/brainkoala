#pragma once

#include "brainkoala/core/tensor.hpp"

#include <cstddef>
#include <span>

namespace brainkoala::core {

class Matrix final {
public:
    Matrix(
        std::size_t rows,
        std::size_t columns,
        std::size_t max_bytes
    );

    Matrix(
        std::size_t rows,
        std::size_t columns,
        const MemoryBudget& budget
    );

    Matrix(const Matrix&) = delete;
    Matrix& operator=(const Matrix&) = delete;

    Matrix(Matrix&& other) noexcept;
    Matrix& operator=(Matrix&&) = delete;

    [[nodiscard]]
    std::size_t rows() const noexcept;

    [[nodiscard]]
    std::size_t columns() const noexcept;

    [[nodiscard]]
    std::size_t bytes() const noexcept;

    [[nodiscard]]
    std::span<float> values() noexcept;

    [[nodiscard]]
    std::span<const float> values() const noexcept;

    float& at(std::size_t row, std::size_t column);

    const float& at(
        std::size_t row,
        std::size_t column
    ) const;

private:
    std::size_t rows_;
    std::size_t columns_;
    Tensor tensor_;
};

} // namespace brainkoala::core
