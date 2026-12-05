#include "brainkoala/core/matrix.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace brainkoala::core {

namespace {

std::size_t checked_elements(
    std::size_t rows,
    std::size_t columns,
    std::size_t max_bytes
) {
    if (rows == 0 || columns == 0) {
        throw std::invalid_argument(
            "Matrix dimensions must be nonzero"
        );
    }

    if (rows >
        std::numeric_limits<std::size_t>::max() / columns) {
        throw std::length_error(
            "Matrix element count overflow"
        );
    }

    const auto count = rows * columns;

    if (count > max_bytes / sizeof(float)) {
        throw std::length_error(
            "Matrix exceeds allocation budget"
        );
    }

    return count;
}

} // namespace

Matrix::Matrix(
    std::size_t rows,
    std::size_t columns,
    std::size_t max_bytes
)
    : rows_(rows),
      columns_(columns),
      values_(
          checked_elements(rows, columns, max_bytes),
          0.0F
      ) {}

Matrix::Matrix(Matrix&& other) noexcept
    : rows_(std::exchange(other.rows_, 0)),
      columns_(std::exchange(other.columns_, 0)),
      values_(std::move(other.values_)) {}

std::size_t Matrix::rows() const noexcept {
    return rows_;
}

std::size_t Matrix::columns() const noexcept {
    return columns_;
}

std::size_t Matrix::bytes() const noexcept {
    return values_.size() * sizeof(float);
}

std::span<float> Matrix::values() noexcept {
    return values_;
}

std::span<const float> Matrix::values() const noexcept {
    return values_;
}

float& Matrix::at(
    std::size_t row,
    std::size_t column
) {
    if (row >= rows_ || column >= columns_) {
        throw std::out_of_range("Matrix index out of range");
    }

    return values_.at(row * columns_ + column);
}

const float& Matrix::at(
    std::size_t row,
    std::size_t column
) const {
    if (row >= rows_ || column >= columns_) {
        throw std::out_of_range("Matrix index out of range");
    }

    return values_.at(row * columns_ + column);
}

} // namespace brainkoala::core
