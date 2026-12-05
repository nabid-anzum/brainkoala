#include "brainkoala/core/ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace brainkoala::core::ops {

namespace {

double finite_value(float value) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(
            "Nonfinite tensor input"
        );
    }

    return static_cast<double>(value);
}

float checked_float(double value) {
    constexpr double limit =
        static_cast<double>(
            std::numeric_limits<float>::max()
        );

    if (!std::isfinite(value) ||
        value > limit || value < -limit) {
        throw std::overflow_error(
            "Nonfinite or out-of-range tensor result"
        );
    }

    return static_cast<float>(value);
}

void require_same_shape(
    const Tensor& left,
    const Tensor& right
) {
    const auto& a = left.shape();
    const auto& b = right.shape();

    if (a.rank() != b.rank()) {
        throw std::invalid_argument(
            "Tensor rank mismatch"
        );
    }

    for (std::size_t axis = 0;
         axis < a.rank(); ++axis) {
        if (a.dimension(axis) != b.dimension(axis)) {
            throw std::invalid_argument(
                "Tensor shape mismatch"
            );
        }
    }
}

Tensor allocate_like(
    const Tensor& input,
    const MemoryBudget& budget
) {
    const auto& shape = input.shape();

    std::array<
        std::size_t,
        TensorShape::max_rank
    > dimensions{};

    for (std::size_t axis = 0;
         axis < shape.rank(); ++axis) {
        dimensions[axis] = shape.dimension(axis);
    }

    return Tensor(
        std::span<const std::size_t>(
            dimensions.data(),
            shape.rank()
        ),
        budget
    );
}

double silu_scalar(double value) {
    if (value >= 0.0) {
        return value / (1.0 + std::exp(-value));
    }

    const double exponential = std::exp(value);

    return value * exponential /
        (1.0 + exponential);
}

} // namespace

Tensor add(
    const Tensor& left,
    const Tensor& right,
    const MemoryBudget& budget
) {
    require_same_shape(left, right);

    Tensor result = allocate_like(left, budget);

    const auto a = left.values();
    const auto b = right.values();
    auto out = result.values();

    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = checked_float(
            finite_value(a[i]) +
            finite_value(b[i])
        );
    }

    return result;
}

Tensor rms_norm(
    const Tensor& input,
    const Tensor& scale,
    double epsilon,
    const MemoryBudget& budget
) {
    const auto& shape = input.shape();

    const auto width =
        shape.dimension(shape.rank() - 1);

    if (scale.shape().rank() != 1 ||
        scale.shape().elements() != width) {
        throw std::invalid_argument(
            "Invalid RMS normalization scale"
        );
    }

    if (!std::isfinite(epsilon) ||
        epsilon <= 0.0) {
        throw std::invalid_argument(
            "Invalid normalization epsilon"
        );
    }

    Tensor result = allocate_like(input, budget);

    const auto x = input.values();
    const auto weight = scale.values();
    auto out = result.values();

    for (std::size_t base = 0;
         base < x.size(); base += width) {

        double sum_squares = 0.0;

        for (std::size_t j = 0; j < width; ++j) {
            const double value =
                finite_value(x[base + j]);

            sum_squares += value * value;
        }

        const double mean =
            sum_squares / static_cast<double>(width);

        const double inverse =
            1.0 / std::sqrt(mean + epsilon);

        for (std::size_t j = 0; j < width; ++j) {
            out[base + j] = checked_float(
                finite_value(x[base + j]) *
                inverse *
                finite_value(weight[j])
            );
        }
    }

    return result;
}

Tensor silu(
    const Tensor& input,
    const MemoryBudget& budget
) {
    Tensor result = allocate_like(input, budget);

    const auto x = input.values();
    auto out = result.values();

    for (std::size_t i = 0; i < x.size(); ++i) {
        out[i] = checked_float(
            silu_scalar(finite_value(x[i]))
        );
    }

    return result;
}

Tensor swiglu(
    const Tensor& gate,
    const Tensor& up,
    const MemoryBudget& budget
) {
    require_same_shape(gate, up);

    Tensor result = allocate_like(gate, budget);

    const auto g = gate.values();
    const auto u = up.values();
    auto out = result.values();

    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = checked_float(
            silu_scalar(finite_value(g[i])) *
            finite_value(u[i])
        );
    }

    return result;
}

Tensor softmax_last(
    const Tensor& input,
    const MemoryBudget& budget
) {
    const auto& shape = input.shape();

    const auto width =
        shape.dimension(shape.rank() - 1);

    Tensor result = allocate_like(input, budget);

    const auto x = input.values();
    auto out = result.values();

    for (std::size_t base = 0;
         base < x.size(); base += width) {

        double maximum = finite_value(x[base]);

        for (std::size_t j = 1; j < width; ++j) {
            maximum = std::max(
                maximum,
                finite_value(x[base + j])
            );
        }

        double sum = 0.0;

        for (std::size_t j = 0; j < width; ++j) {
            sum += std::exp(
                static_cast<double>(x[base + j])
                - maximum
            );
        }

        for (std::size_t j = 0; j < width; ++j) {
            out[base + j] = checked_float(
                std::exp(
                    static_cast<double>(x[base + j])
                    - maximum
                ) / sum
            );
        }
    }

    return result;
}

Tensor rope_llama(
    const Tensor& input,
    std::uint64_t position_start,
    double theta,
    const MemoryBudget& budget
) {
    const auto& shape = input.shape();

    if (shape.rank() != 3) {
        throw std::invalid_argument(
            "RoPE requires a rank-three tensor"
        );
    }

    const auto tokens = shape.dimension(0);
    const auto heads = shape.dimension(1);
    const auto width = shape.dimension(2);

    if (width % 2 != 0 ||
        !std::isfinite(theta) ||
        theta < 1.0) {
        throw std::invalid_argument(
            "Invalid RoPE configuration"
        );
    }

    // Keep integer positions exactly representable
    // by the reference double-precision computation.
    constexpr std::uint64_t max_position =
        9007199254740991ULL;

    if (position_start > max_position ||
        tokens - 1 > max_position - position_start) {
        throw std::length_error(
            "RoPE position overflow"
        );
    }

    const auto half = width / 2;

    Tensor result = allocate_like(input, budget);

    const auto x = input.values();
    auto out = result.values();

    for (std::size_t t = 0; t < tokens; ++t) {
        const double position =
            static_cast<double>(
                position_start +
                static_cast<std::uint64_t>(t)
            );

        for (std::size_t j = 0; j < half; ++j) {
            const double exponent =
                -static_cast<double>(j) /
                static_cast<double>(half);

            const double frequency =
                std::pow(theta, exponent);

            const double angle =
                position * frequency;

            const double cosine = std::cos(angle);
            const double sine = std::sin(angle);

            for (std::size_t h = 0;
                 h < heads; ++h) {
                const auto base =
                    (t * heads + h) * width;

                const double a =
                    finite_value(x[base + j]);

                const double b =
                    finite_value(x[base + j + half]);

                out[base + j] = checked_float(
                    a * cosine - b * sine
                );

                out[base + j + half] = checked_float(
                    b * cosine + a * sine
                );
            }
        }
    }

    return result;
}

} // namespace brainkoala::core::ops
