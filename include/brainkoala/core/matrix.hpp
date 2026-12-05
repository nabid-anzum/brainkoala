#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace brainkoala::core {

class Matrix final {
public:
    Matrix(
        std::size_t rows,
        std::size_t columns,
        std::size_t max_bytes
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
    std::vector<float> values_;
};

} // namespace brainkoala::core
