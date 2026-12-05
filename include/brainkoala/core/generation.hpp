#pragma once

#include "brainkoala/core/model.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace brainkoala::core {

struct SamplingConfig final {
    // Zero selects deterministic greedy sampling.
    double temperature = 0.0;

    // Zero disables top-k truncation.
    std::size_t top_k = 0;

    // Applied after top-k truncation.
    double top_p = 1.0;
};

void validate_sampling(
    const SamplingConfig& config,
    std::size_t vocabulary
);

// Explicit 64-bit state for reproducible sampling.
// Not a cryptographic random-number generator.
class Sampler final {
public:
    explicit Sampler(std::uint64_t state = 0) noexcept
        : state_(state) {}

    [[nodiscard]]
    std::uint64_t state() const noexcept {
        return state_;
    }

    [[nodiscard]]
    std::uint32_t select(
        std::span<const float> logits,
        const SamplingConfig& config,
        const MemoryBudget& budget
    );

private:
    std::uint64_t state_;
};

enum class GenerationState {
    awaiting_prompt,
    ready,
    eos,
    output_limit,
    context_limit,
    cancelled
};

[[nodiscard]]
std::string_view generation_state_name(
    GenerationState state
) noexcept;

struct GenerationOptions final {
    SamplingConfig sampling{};
    std::uint64_t seed = 0;
    std::size_t max_output_tokens = 1;
    std::optional<std::uint32_t> eos_token_id;
};

// One independent generation session.
//
// The complete model must outlive the session.
// Calls on one session must be serialized.
//
// A successful step commits one token to the KV
// caches, usage counters and sampling state together.
class GenerationSession final {
public:
    GenerationSession(
        const ModelPartition& model,
        std::size_t capacity,
        GenerationOptions options
    );

    GenerationSession(const GenerationSession&) = delete;
    GenerationSession& operator=(
        const GenerationSession&
    ) = delete;

    void start(std::span<const std::uint32_t> prompt);

    [[nodiscard]]
    std::optional<std::uint32_t> next();

    // Cancellation at a token boundary.
    // Does not interrupt an in-flight compute kernel.
    void cancel() noexcept;

    [[nodiscard]]
    GenerationState state() const noexcept {
        return state_;
    }

    [[nodiscard]]
    std::size_t input_tokens() const noexcept {
        return input_tokens_;
    }

    [[nodiscard]]
    std::size_t output_tokens() const noexcept {
        return output_tokens_;
    }

    [[nodiscard]]
    std::size_t position() const noexcept {
        return cache_.length();
    }

    [[nodiscard]]
    std::uint64_t sampler_state() const noexcept {
        return sampler_.state();
    }

private:
    const ModelPartition& model_;
    const GenerationOptions options_;

    Sampler sampler_;
    ModelPartition::Session cache_;

    std::optional<Tensor> next_logits_;

    GenerationState state_ =
        GenerationState::awaiting_prompt;

    std::size_t input_tokens_ = 0;
    std::size_t output_tokens_ = 0;
};

} // namespace brainkoala::core
