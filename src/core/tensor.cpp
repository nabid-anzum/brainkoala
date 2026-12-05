#include "brainkoala/core/tensor.hpp"

#include <limits>
#include <stdexcept>

namespace brainkoala::core {

static_assert(
    sizeof(float) == 4 &&
    std::numeric_limits<float>::is_iec559,
    "BrainKoala requires IEEE 754 FP32"
);

TensorShape::TensorShape(
    std::span<const std::size_t> dimensions
) {
    if (dimensions.empty() ||
        dimensions.size() > max_rank) {
        throw std::invalid_argument(
            "Unsupported tensor rank"
        );
    }

    rank_ = dimensions.size();
    elements_ = 1;

    constexpr auto maximum =
        std::numeric_limits<std::size_t>::max();

    for (std::size_t i = 0; i < rank_; ++i) {
        const auto size = dimensions[i];

        if (size == 0) {
            throw std::invalid_argument(
                "Zero tensor dimension"
            );
        }

        if (elements_ > maximum / size) {
            throw std::length_error(
                "Tensor element count overflow"
            );
        }

        dimensions_[i] = size;
        elements_ *= size;
    }

    if (elements_ > maximum / sizeof(float)) {
        throw std::length_error(
            "Tensor byte count overflow"
        );
    }
}

std::size_t TensorShape::rank() const noexcept {
    return rank_;
}

std::size_t TensorShape::elements() const noexcept {
    return elements_;
}

std::size_t TensorShape::bytes() const noexcept {
    return elements_ * sizeof(float);
}

std::size_t TensorShape::dimension(
    std::size_t axis
) const {
    if (axis >= rank_) {
        throw std::out_of_range("Invalid tensor axis");
    }

    return dimensions_[axis];
}

std::size_t TensorShape::offset(
    std::span<const std::size_t> indices
) const {
    if (indices.size() != rank_) {
        throw std::invalid_argument(
            "Tensor index rank mismatch"
        );
    }

    std::size_t result = 0;

    for (std::size_t i = 0; i < rank_; ++i) {
        if (indices[i] >= dimensions_[i]) {
            throw std::out_of_range(
                "Tensor index out of bounds"
            );
        }

        result = result * dimensions_[i] + indices[i];
    }

    return result;
}

Tensor::Tensor(
    std::span<const std::size_t> dimensions,
    const MemoryBudget& budget
)
    : shape_(dimensions),
      lease_(budget.reserve(shape_.bytes())),
      data_(std::make_unique<float[]>(
          shape_.elements()
      )) {}

const TensorShape& Tensor::shape() const {
    if (!data_) {
        throw std::logic_error("Moved-from tensor");
    }

    return shape_;
}

std::span<float> Tensor::values() noexcept {
    if (!data_) {
        return {};
    }

    return {data_.get(), shape_.elements()};
}

std::span<const float> Tensor::values() const noexcept {
    if (!data_) {
        return {};
    }

    return {data_.get(), shape_.elements()};
}

float& Tensor::at(
    std::span<const std::size_t> indices
) {
    const auto index = shape().offset(indices);
    return data_[index];
}

const float& Tensor::at(
    std::span<const std::size_t> indices
) const {
    const auto index = shape().offset(indices);
    return data_[index];
}

} // namespace brainkoala::core
