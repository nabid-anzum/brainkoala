#include "brainkoala/core/decoder.hpp"
#include "brainkoala/core/ops.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>

namespace brainkoala::core {

namespace {

void require_finite(std::span<const float> data) {
    for (const float value : data) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "Nonfinite decoder input or weight"
            );
        }
    }
}

float checked_float(double value) {
    constexpr double limit =
        static_cast<double>(
            std::numeric_limits<float>::max()
        );

    if (!std::isfinite(value) ||
        value < -limit || value > limit) {
        throw std::overflow_error(
            "Decoder projection overflow"
        );
    }

    return static_cast<float>(value);
}

std::size_t checked_product(
    std::size_t left,
    std::size_t right
) {
    if (left == 0 || right == 0) {
        throw std::invalid_argument(
            "Zero decoder dimension"
        );
    }

    if (left >
        std::numeric_limits<std::size_t>::max() / right) {
        throw std::length_error(
            "Decoder dimension overflow"
        );
    }

    return left * right;
}

void expect_shape(
    const Tensor& tensor,
    std::initializer_list<std::size_t> dimensions
) {
    const auto& shape = tensor.shape();

    if (shape.rank() != dimensions.size()) {
        throw std::invalid_argument(
            "Decoder tensor rank mismatch"
        );
    }

    std::size_t axis = 0;

    for (const auto dimension : dimensions) {
        if (shape.dimension(axis++) != dimension) {
            throw std::invalid_argument(
                "Decoder tensor shape mismatch"
            );
        }
    }
}

void validate_weight(
    const Tensor& tensor,
    std::initializer_list<std::size_t> dimensions
) {
    expect_shape(tensor, dimensions);
    require_finite(tensor.values());
}

// Reference projection with a configurable output
// shape. Rank-three attention tensors can be flattened
// logically without duplicating their payload.
Tensor project(
    const Tensor& input,
    const Tensor& weight,
    std::span<const std::size_t> output_dimensions,
    const MemoryBudget& budget
) {
    const auto& xshape = input.shape();
    const auto& wshape = weight.shape();

    if ((xshape.rank() != 2 && xshape.rank() != 3) ||
        wshape.rank() != 2) {
        throw std::invalid_argument(
            "Invalid projection rank"
        );
    }

    const auto rows = xshape.dimension(0);
    const auto width = xshape.elements() / rows;

    const auto outputs = wshape.dimension(0);

    if (wshape.dimension(1) != width) {
        throw std::invalid_argument(
            "Projection input width mismatch"
        );
    }

    const TensorShape target(output_dimensions);

    if (target.dimension(0) != rows ||
        target.elements() != checked_product(rows, outputs)) {
        throw std::invalid_argument(
            "Projection output shape mismatch"
        );
    }

    const auto x = input.values();
    const auto w = weight.values();

    require_finite(x);
    require_finite(w);

    Tensor result(output_dimensions, budget);
    auto y = result.values();

    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t o = 0; o < outputs; ++o) {
            double sum = 0.0;

            for (std::size_t i = 0; i < width; ++i) {
                sum +=
                    static_cast<double>(x[r * width + i]) *
                    static_cast<double>(w[o * width + i]);
            }

            y[r * outputs + o] = checked_float(sum);
        }
    }

    return result;
}

} // namespace

Tensor linear(
    const Tensor& input,
    const Tensor& weight,
    const MemoryBudget& budget
) {
    if (input.shape().rank() != 2 ||
        weight.shape().rank() != 2) {
        throw std::invalid_argument(
            "Linear projection requires rank two"
        );
    }

    return project(
        input,
        weight,
        std::array<std::size_t, 2>{
            input.shape().dimension(0),
            weight.shape().dimension(0)
        },
        budget
    );
}

DecoderLayer::DecoderLayer(
    DecoderConfig config,
    DecoderWeights&& weights
)
    : config_(config),
      weights_(std::move(weights)) {

    const auto& c = config_;
    const auto& w = weights_;

    const auto query_width =
        checked_product(c.query_heads, c.head_dimension);

    const auto kv_width =
        checked_product(c.kv_heads, c.head_dimension);

    if (c.hidden_size != query_width ||
        c.intermediate_size == 0 ||
        c.query_heads % c.kv_heads != 0 ||
        c.head_dimension % 2 != 0 ||
        !std::isfinite(c.rms_epsilon) ||
        c.rms_epsilon <= 0.0 ||
        !std::isfinite(c.rope_theta) ||
        c.rope_theta < 1.0) {
        throw std::invalid_argument(
            "Invalid Llama decoder configuration"
        );
    }

    validate_weight(w.attention_norm, {c.hidden_size});
    validate_weight(w.query, {query_width, c.hidden_size});
    validate_weight(w.key, {kv_width, c.hidden_size});
    validate_weight(w.value, {kv_width, c.hidden_size});

    validate_weight(
        w.attention_output,
        {c.hidden_size, query_width}
    );

    validate_weight(w.ffn_norm, {c.hidden_size});
    validate_weight(w.gate, {c.intermediate_size, c.hidden_size});
    validate_weight(w.up, {c.intermediate_size, c.hidden_size});
    validate_weight(w.down, {c.hidden_size, c.intermediate_size});
}

Tensor DecoderLayer::forward(
    const Tensor& hidden,
    KVCache& cache,
    const MemoryBudget& budget
) const {
    const auto& c = config_;
    const auto& w = weights_;

    if (hidden.shape().rank() != 2 ||
        hidden.shape().dimension(1) != c.hidden_size ||
        cache.kv_heads() != c.kv_heads ||
        cache.head_dimension() != c.head_dimension) {
        throw std::invalid_argument(
            "Incompatible decoder input or cache"
        );
    }

    const auto tokens = hidden.shape().dimension(0);
    const auto prefix = cache.length();

    if (tokens > cache.capacity() - prefix) {
        throw std::length_error(
            "Decoder cache capacity exceeded"
        );
    }

    try {
        const auto residual = [&]() {
            const auto attended = [&]() {
                const auto normalized = ops::rms_norm(
                    hidden,
                    w.attention_norm,
                    c.rms_epsilon,
                    budget
                );

                const auto q = ops::rope_llama(
                    project(
                        normalized,
                        w.query,
                        std::array<std::size_t, 3>{
                            tokens,
                            c.query_heads,
                            c.head_dimension
                        },
                        budget
                    ),
                    static_cast<std::uint64_t>(prefix),
                    c.rope_theta,
                    budget
                );

                const auto k = ops::rope_llama(
                    project(
                        normalized,
                        w.key,
                        std::array<std::size_t, 3>{
                            tokens,
                            c.kv_heads,
                            c.head_dimension
                        },
                        budget
                    ),
                    static_cast<std::uint64_t>(prefix),
                    c.rope_theta,
                    budget
                );

                const auto v = project(
                    normalized,
                    w.value,
                    std::array<std::size_t, 3>{
                        tokens,
                        c.kv_heads,
                        c.head_dimension
                    },
                    budget
                );

                return causal_attention(
                    q, k, v, cache, budget
                );
            }();

            const auto projected = project(
                attended,
                w.attention_output,
                std::array<std::size_t, 2>{
                    tokens, c.hidden_size
                },
                budget
            );

            return ops::add(
                hidden, projected, budget
            );
        }();

        const auto down = [&]() {
            const auto normalized = ops::rms_norm(
                residual,
                w.ffn_norm,
                c.rms_epsilon,
                budget
            );

            const auto gate =
                linear(normalized, w.gate, budget);

            const auto up =
                linear(normalized, w.up, budget);

            const auto activated =
                ops::swiglu(gate, up, budget);

            return linear(
                activated, w.down, budget
            );
        }();

        return ops::add(residual, down, budget);

    } catch (...) {
        // Attention may already have appended its
        // cache before a later MLP operation fails.
        // Restore the layer's original token boundary.
        cache.rollback(prefix);
        throw;
    }
}

} // namespace brainkoala::core
