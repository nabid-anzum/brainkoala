#pragma once

#include "brainkoala/core/attention.hpp"

#include <cstddef>

namespace brainkoala::core {

// Weight layout follows [output_features, input_features].
// Input and output use [tokens, features].
// This reference projection does not require a GPU.
[[nodiscard]]
Tensor linear(
    const Tensor& input,
    const Tensor& weight,
    const MemoryBudget& budget
);

struct DecoderConfig final {
    std::size_t hidden_size;
    std::size_t intermediate_size;
    std::size_t query_heads;
    std::size_t kv_heads;
    std::size_t head_dimension;
    double rms_epsilon;
    double rope_theta;
};

struct DecoderWeights final {
    Tensor attention_norm;
    Tensor query;
    Tensor key;
    Tensor value;
    Tensor attention_output;
    Tensor ffn_norm;
    Tensor gate;
    Tensor up;
    Tensor down;
};

// Owns immutable model weights.
// Independent sessions supply independent KV caches.
// A caller must serialize execution against each cache.
class DecoderLayer final {
public:
    DecoderLayer(
        DecoderConfig config,
        DecoderWeights&& weights
    );

    DecoderLayer(const DecoderLayer&) = delete;
    DecoderLayer& operator=(const DecoderLayer&) = delete;

    [[nodiscard]]
    Tensor forward(
        const Tensor& hidden,
        KVCache& cache,
        const MemoryBudget& budget
    ) const;

private:
    const DecoderConfig config_;
    const DecoderWeights weights_;
};

} // namespace brainkoala::core
