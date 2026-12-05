#include "brainkoala/core/matrix.hpp"

#include <array>
#include <utility>

namespace brainkoala::core {

Matrix::Matrix(
    std::size_t rows,
    std::size_t columns,
    std::size_t max_bytes
)
    : Matrix(
          rows,
          columns,
          MemoryBudget(max_bytes)
      ) {}

Matrix::Matrix(
    std::size_t rows,
    std::size_t columns,
    const MemoryBudget& budget
)
    : rows_(rows),
      columns_(columns),
      tensor_(
          std::array<std::size_t, 2>{rows, columns},
          budget
      ) {}

Matrix::Matrix(Matrix&& other) noexcept
    : rows_(std::exchange(other.rows_, 0)),
      columns_(std::exchange(other.columns_, 0)),
      tensor_(std::move(other.tensor_)) {}

std::size_t Matrix::rows() const noexcept {
    return rows_;
}

std::size_t Matrix::columns() const noexcept {
    return columns_;
}

std::size_t Matrix::bytes() const noexcept {
    return tensor_.values().size_bytes();
}

std::span<float> Matrix::values() noexcept {
    return tensor_.values();
}

std::span<const float> Matrix::values() const noexcept {
    return tensor_.values();
}

float& Matrix::at(
    std::size_t row,
    std::size_t column
) {
    return tensor_.at(
        std::array<std::size_t, 2>{row, column}
    );
}

const float& Matrix::at(
    std::size_t row,
    std::size_t column
) const {
    return tensor_.at(
        std::array<std::size_t, 2>{row, column}
    );
}

} // namespace brainkoala::core
