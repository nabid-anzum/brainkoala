#include "brainkoala/core/attention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

namespace brainkoala::core {

namespace {

void require_finite(std::span<const float> values) {
    for (const float value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "Nonfinite attention input"
            );
        }
    }
}

float checked_float(double value) {
    const double limit =
        static_cast<double>(
            std::numeric_limits<float>::max()
        );

    if (!std::isfinite(value) ||
        value < -limit || value > limit) {
        throw std::overflow_error(
            "Invalid attention result"
        );
    }

    return static_cast<float>(value);
}

} // namespace

KVCache::KVCache(
    std::size_t capacity,
    std::size_t kv_heads,
    std::size_t head_dimension,
    const MemoryBudget& budget
)
    : capacity_(capacity),
      kv_heads_(kv_heads),
      head_dimension_(head_dimension),
      keys_(
          std::array<std::size_t, 3>{
              capacity, kv_heads, head_dimension
          },
          budget
      ),
      values_(
          std::array<std::size_t, 3>{
              capacity, kv_heads, head_dimension
          },
          budget
      ) {}

std::size_t KVCache::capacity() const noexcept {
    return capacity_;
}

std::size_t KVCache::length() const noexcept {
    return length_;
}

std::size_t KVCache::kv_heads() const noexcept {
    return kv_heads_;
}

std::size_t KVCache::head_dimension() const noexcept {
    return head_dimension_;
}

std::span<const float> KVCache::keys() const noexcept {
    return keys_.values().first(
        length_ * kv_heads_ * head_dimension_
    );
}

std::span<const float> KVCache::values() const noexcept {
    return values_.values().first(
        length_ * kv_heads_ * head_dimension_
    );
}

void KVCache::validate_append(
    const Tensor& keys,
    const Tensor& values
) const {
    const auto& k = keys.shape();
    const auto& v = values.shape();

    if (k.rank() != 3 || v.rank() != 3) {
        throw std::invalid_argument(
            "KV cache requires rank-three tensors"
        );
    }

    if (k.dimension(0) != v.dimension(0) ||
        k.dimension(1) != kv_heads_ ||
        v.dimension(1) != kv_heads_ ||
        k.dimension(2) != head_dimension_ ||
        v.dimension(2) != head_dimension_) {
        throw std::invalid_argument(
            "KV cache dimension mismatch"
        );
    }

    if (k.dimension(0) > capacity_ - length_) {
        throw std::length_error(
            "KV cache capacity exceeded"
        );
    }

    require_finite(keys.values());
    require_finite(values.values());
}

void KVCache::append(
    const Tensor& keys,
    const Tensor& values
) {
    validate_append(keys, values);

    const auto offset =
        length_ * kv_heads_ * head_dimension_;

    const auto k = keys.values();
    const auto v = values.values();

    auto key_destination =
        keys_.values().subspan(offset, k.size());

    auto value_destination =
        values_.values().subspan(offset, v.size());

    std::copy(
        k.begin(), k.end(), key_destination.begin()
    );

    std::copy(
        v.begin(), v.end(), value_destination.begin()
    );

    length_ += keys.shape().dimension(0);
}

void KVCache::rollback(std::size_t new_length) {
    if (new_length > length_) {
        throw std::out_of_range(
            "Invalid KV cache rollback position"
        );
    }

    const auto stride =
        kv_heads_ * head_dimension_;

    const auto offset = new_length * stride;
    const auto count = (length_ - new_length) * stride;

    auto key_tail =
        keys_.values().subspan(offset, count);

    auto value_tail =
        values_.values().subspan(offset, count);

    std::fill(key_tail.begin(), key_tail.end(), 0.0F);
    std::fill(value_tail.begin(), value_tail.end(), 0.0F);

    length_ = new_length;
}

void KVCache::clear() {
    rollback(0);
}

// Online stable softmax attention.
//
// Avoid materializing a quadratic attention score
// matrix. A single budget-controlled double-precision
// accumulator is reused across query heads.
Tensor causal_attention(
    const Tensor& queries,
    const Tensor& keys,
    const Tensor& values,
    KVCache& cache,
    const MemoryBudget& budget
) {
    cache.validate_append(keys, values);

    const auto& shape = queries.shape();

    if (shape.rank() != 3) {
        throw std::invalid_argument(
            "Attention queries require rank three"
        );
    }

    const auto tokens = shape.dimension(0);
    const auto query_heads = shape.dimension(1);
    const auto width = shape.dimension(2);
    const auto kv_heads = cache.kv_heads();

    if (tokens != keys.shape().dimension(0) ||
        width != cache.head_dimension() ||
        query_heads % kv_heads != 0) {
        throw std::invalid_argument(
            "Invalid grouped-query attention dimensions"
        );
    }

    require_finite(queries.values());

    const auto prefix = cache.length();
    const auto group_size = query_heads / kv_heads;

    if (width >
        std::numeric_limits<std::size_t>::max() /
        sizeof(double)) {
        throw std::length_error(
            "Attention accumulator size overflow"
        );
    }

    Tensor output(
        std::array<std::size_t, 3>{
            tokens, query_heads, width
        },
        budget
    );

    const auto scratch_lease =
        budget.reserve(width * sizeof(double));

    auto accumulator =
        std::make_unique<double[]>(width);

    const auto old_keys = cache.keys();
    const auto old_values = cache.values();

    const auto q = queries.values();
    const auto k = keys.values();
    const auto v = values.values();

    auto out = output.values();

    const double scale =
        1.0 / std::sqrt(static_cast<double>(width));

    for (std::size_t t = 0; t < tokens; ++t) {

        // Earlier cached tokens plus current tokens
        // through t. Future tokens are excluded.
        const auto visible = prefix + t + 1;

        for (std::size_t h = 0;
             h < query_heads; ++h) {

            const auto kv_head = h / group_size;

            const auto query_offset =
                (t * query_heads + h) * width;

            std::fill_n(
                accumulator.get(), width, 0.0
            );

            double maximum =
                -std::numeric_limits<double>::infinity();

            double denominator = 0.0;

            for (std::size_t s = 0;
                 s < visible; ++s) {

                const bool cached = s < prefix;

                const auto source_token =
                    cached ? s : s - prefix;

                const auto offset =
                    (source_token * kv_heads + kv_head)
                    * width;

                const auto key_source =
                    cached ? old_keys : k;

                const auto value_source =
                    cached ? old_values : v;

                double dot = 0.0;

                for (std::size_t d = 0;
                     d < width; ++d) {

                    dot +=
                        static_cast<double>(
                            q[query_offset + d]
                        ) *
                        static_cast<double>(
                            key_source[offset + d]
                        );
                }

                const double score = dot * scale;

                if (!std::isfinite(score)) {
                    throw std::overflow_error(
                        "Nonfinite attention score"
                    );
                }

                const double next_maximum =
                    std::max(maximum, score);

                const double previous_weight =
                    denominator == 0.0
                    ? 0.0
                    : std::exp(maximum - next_maximum);

                const double current_weight =
                    std::exp(score - next_maximum);

                denominator =
                    denominator * previous_weight
                    + current_weight;

                for (std::size_t d = 0;
                     d < width; ++d) {

                    accumulator[d] =
                        accumulator[d] * previous_weight
                        + current_weight *
                          static_cast<double>(
                              value_source[offset + d]
                          );
                }

                maximum = next_maximum;
            }

            if (!std::isfinite(denominator) ||
                denominator <= 0.0) {
                throw std::overflow_error(
                    "Invalid attention normalization"
                );
            }

            for (std::size_t d = 0;
                 d < width; ++d) {

                out[query_offset + d] =
                    checked_float(
                        accumulator[d] / denominator
                    );
            }
        }
    }

    // No cache mutation occurs before all output
    // calculations have completed successfully.
    cache.append(keys, values);

    return output;
}

} // namespace brainkoala::core
