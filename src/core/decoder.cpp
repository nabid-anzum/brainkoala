#include "brainkoala/core/decoder.hpp"
#include "brainkoala/core/projection.hpp"
#include "brainkoala/core/ops.hpp"

#include <array>
#include <atomic>
#include <cfenv>
#include <exception>
#include <system_error>
#include <thread>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>

namespace brainkoala::core {

namespace {

thread_local ProjectionMode projection_mode =
    ProjectionMode::scalar;

// At most one extra projection thread across concurrent
// calls in this process. Caller threads are controlled
// separately by the future inference scheduler.

std::atomic_flag auxiliary_busy = ATOMIC_FLAG_INIT;

struct AuxiliaryGuard final {
    ~AuxiliaryGuard() {
        auxiliary_busy.clear(std::memory_order_release);
    }
};

} // namespace

ProjectionMode current_projection_mode() noexcept {
    return projection_mode;
}

ScopedProjectionMode::ScopedProjectionMode(
    ProjectionMode mode
) : previous_(projection_mode) {
    switch (mode) {
        case ProjectionMode::scalar:
        case ProjectionMode::blocked:
        case ProjectionMode::parallel:
            projection_mode = mode;
            break;
        default:
            throw std::invalid_argument(
                "Invalid projection execution mode"
            );
    }
}

ScopedProjectionMode::~ScopedProjectionMode() noexcept {
    projection_mode = previous_;
}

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


    if (
        projection_mode != ProjectionMode::scalar &&
        std::fegetround() == FE_TONEAREST
    ) {
        // Each accumulator uses the original sequence
        // of products and additions, in double precision.
        // Tiling changes independent-output scheduling,
        // not the reduction order within a dot product.

        auto blocked = [&](std::size_t begin,
                           std::size_t end) {

            const float* xp = x.data();
            const float* wp = w.data();
            float* yp = y.data();

            std::size_t r = 0;

            // Reuse each weight row across four input
            // rows during prompt prefill.

            for (; rows-r >= 4; r += 4) {
                const float* x0 = xp+r*width;
                const float* x1 = x0+width;
                const float* x2 = x1+width;
                const float* x3 = x2+width;

                for (std::size_t o=begin; o<end; ++o) {
                    const float* weight_row =
                        wp+o*width;

                    double a=0.0;
                    double b=0.0;
                    double c=0.0;
                    double d=0.0;

                    for (std::size_t i=0; i<width; ++i) {
                        const double value =
                            static_cast<double>(weight_row[i]);

                        a += static_cast<double>(x0[i])*value;
                        b += static_cast<double>(x1[i])*value;
                        c += static_cast<double>(x2[i])*value;
                        d += static_cast<double>(x3[i])*value;
                    }

                    yp[r*outputs+o] = checked_float(a);
                    yp[(r+1)*outputs+o] = checked_float(b);
                    yp[(r+2)*outputs+o] = checked_float(c);
                    yp[(r+3)*outputs+o] = checked_float(d);
                }
            }

            // Incremental decoding and remaining input
            // rows reuse the input across four outputs.

            for (; r<rows; ++r) {
                const float* xr = xp+r*width;
                std::size_t o = begin;

                for (; end-o >= 4; o += 4) {
                    const float* w0 = wp+o*width;
                    const float* w1 = w0+width;
                    const float* w2 = w1+width;
                    const float* w3 = w2+width;

                    double a=0.0;
                    double b=0.0;
                    double c=0.0;
                    double d=0.0;

                    for (std::size_t i=0; i<width; ++i) {
                        const double value =
                            static_cast<double>(xr[i]);

                        a += value*static_cast<double>(w0[i]);
                        b += value*static_cast<double>(w1[i]);
                        c += value*static_cast<double>(w2[i]);
                        d += value*static_cast<double>(w3[i]);
                    }

                    yp[r*outputs+o] = checked_float(a);
                    yp[r*outputs+o+1] = checked_float(b);
                    yp[r*outputs+o+2] = checked_float(c);
                    yp[r*outputs+o+3] = checked_float(d);
                }

                for (; o<end; ++o) {
                    const float* wr = wp+o*width;
                    double sum=0.0;

                    for (std::size_t i=0; i<width; ++i) {
                        sum +=
                            static_cast<double>(xr[i]) *
                            static_cast<double>(wr[i]);
                    }

                    yp[r*outputs+o] = checked_float(sum);
                }
            }
        };

        // Avoid multiplication overflow when deciding
        // whether parallel work is large enough.

        constexpr std::size_t threshold = 262144;

        const auto minimum_outputs =
            threshold/width +
            static_cast<std::size_t>(
                threshold%width != 0
            );

        const bool parallel =
            projection_mode == ProjectionMode::parallel &&
            outputs >= 8 &&
            y.size() >= minimum_outputs;

        if (
            !parallel ||
            auxiliary_busy.test_and_set(
                std::memory_order_acquire
            )
        ) {
            blocked(0,outputs);
            return result;
        }

        const AuxiliaryGuard guard;
        const auto middle = outputs/2;

        std::exception_ptr worker_error;
        std::exception_ptr caller_error;

        std::thread worker;

        try {
            worker = std::thread([&] {
                try {
                    blocked(middle,outputs);
                } catch (...) {
                    worker_error = std::current_exception();
                }
            });
        } catch (const std::system_error&) {
            // Resource exhaustion during thread creation
            // must not make inference unavailable.
            blocked(0,outputs);
            return result;
        }

        try {
            blocked(0,middle);
        } catch (...) {
            caller_error = std::current_exception();
        }

        worker.join();

        if (caller_error) {
            std::rethrow_exception(caller_error);
        }

        if (worker_error) {
            std::rethrow_exception(worker_error);
        }

        return result;
    }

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
