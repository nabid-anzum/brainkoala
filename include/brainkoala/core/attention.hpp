#pragma once

#include "brainkoala/core/tensor.hpp"

#include <cstddef>
#include <span>

namespace brainkoala::core {

// One cache belongs to one attention layer of one
// inference session. Its owner serializes mutations.
class KVCache final {
public:
    KVCache(
        std::size_t capacity,
        std::size_t kv_heads,
        std::size_t head_dimension,
        const MemoryBudget& budget
    );

    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;
    KVCache(KVCache&&) = delete;
    KVCache& operator=(KVCache&&) = delete;

    [[nodiscard]]
    std::size_t capacity() const noexcept;

    [[nodiscard]]
    std::size_t length() const noexcept;

    [[nodiscard]]
    std::size_t kv_heads() const noexcept;

    [[nodiscard]]
    std::size_t head_dimension() const noexcept;

    // Read-only views of the committed cache prefix.
    // Views must not be retained across mutations.
    [[nodiscard]]
    std::span<const float> keys() const noexcept;

    [[nodiscard]]
    std::span<const float> values() const noexcept;

    // Append already projected and position-encoded
    // keys and their corresponding values.
    void append(
        const Tensor& keys,
        const Tensor& values
    );

    // Discard cached tokens after the supplied position.
    void rollback(std::size_t new_length);

    void clear();

private:
    friend Tensor causal_attention(
        const Tensor& queries,
        const Tensor& keys,
        const Tensor& values,
        KVCache& cache,
        const MemoryBudget& budget
    );

    void validate_append(
        const Tensor& keys,
        const Tensor& values
    ) const;

    const std::size_t capacity_;
    const std::size_t kv_heads_;
    const std::size_t head_dimension_;

    std::size_t length_ = 0;

    Tensor keys_;
    Tensor values_;
};

// Queries: [new_tokens, query_heads, head_dimension]
// Keys:    [new_tokens, kv_heads, head_dimension]
// Values:  [new_tokens, kv_heads, head_dimension]
//
// Queries and keys have already received RoPE where
// required by the model.
//
// Cache state changes only after successful attention.
[[nodiscard]]
Tensor causal_attention(
    const Tensor& queries,
    const Tensor& keys,
    const Tensor& values,
    KVCache& cache,
    const MemoryBudget& budget
);

} // namespace brainkoala::core
