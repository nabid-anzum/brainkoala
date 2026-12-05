#include "brainkoala/core/generation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace brainkoala::core {

namespace {

std::size_t validate_generation(
    const ModelPartition& model,
    std::size_t capacity,
    const GenerationOptions& options
) {
    if (!model.is_first() || !model.is_last()) {
        throw std::invalid_argument(
            "Local generation requires a complete model"
        );
    }

    if (options.max_output_tokens == 0) {
        throw std::invalid_argument(
            "Maximum output tokens must be positive"
        );
    }

    const auto vocabulary =
        model.config().vocabulary_size;

    validate_sampling(options.sampling, vocabulary);

    if (options.eos_token_id &&
        static_cast<std::size_t>(
            *options.eos_token_id
        ) >= vocabulary) {
        throw std::invalid_argument(
            "EOS token outside vocabulary"
        );
    }

    if (capacity == 0 ||
        capacity > model.config().max_context) {
        throw std::invalid_argument(
            "Invalid generation context capacity"
        );
    }

    return capacity;
}

void check_logits(
    const Tensor& logits,
    std::size_t positions,
    std::size_t vocabulary
) {
    if (logits.shape().rank() != 2 ||
        logits.shape().dimension(0) != positions ||
        logits.shape().dimension(1) != vocabulary) {
        throw std::logic_error(
            "Unexpected generation logit shape"
        );
    }
}

} // namespace

std::string_view generation_state_name(
    GenerationState state
) noexcept {
    switch (state) {
        case GenerationState::awaiting_prompt:
            return "awaiting_prompt";
        case GenerationState::ready:
            return "ready";
        case GenerationState::eos:
            return "eos";
        case GenerationState::output_limit:
            return "output_limit";
        case GenerationState::context_limit:
            return "context_limit";
        case GenerationState::cancelled:
            return "cancelled";
    }

    return "unknown";
}

GenerationSession::GenerationSession(
    const ModelPartition& model,
    std::size_t capacity,
    GenerationOptions options
)
    : model_(model),
      options_(options),
      sampler_(options.seed),
      cache_(model.create_session(
          validate_generation(model, capacity, options)
      )) {}

void GenerationSession::start(
    std::span<const std::uint32_t> prompt
) {
    if (state_ != GenerationState::awaiting_prompt) {
        throw std::logic_error(
            "Generation session already started or stopped"
        );
    }

    if (prompt.empty()) {
        throw std::invalid_argument(
            "Prompt cannot be empty"
        );
    }

    if (prompt.size() > cache_.capacity()) {
        throw std::length_error(
            "Prompt exceeds session context capacity"
        );
    }

    const auto vocabulary =
        model_.config().vocabulary_size;

    try {
        const auto all =
            model_.forward_tokens(prompt, cache_);

        check_logits(all, prompt.size(), vocabulary);

        if (cache_.length() != prompt.size()) {
            throw std::logic_error(
                "Prompt cache position mismatch"
            );
        }

        if (prompt.size() < cache_.capacity()) {

            Tensor last(
                std::array<std::size_t, 2>{
                    1, vocabulary
                },
                model_.memory_budget()
            );

            const auto row = all.values().last(vocabulary);

            std::copy(
                row.begin(),
                row.end(),
                last.values().begin()
            );

            next_logits_.emplace(std::move(last));
            state_ = GenerationState::ready;

        } else {
            state_ = GenerationState::context_limit;
        }

        input_tokens_ = prompt.size();

    } catch (...) {
        cache_.rollback(0);
        throw;
    }
}

std::optional<std::uint32_t>
GenerationSession::next() {
    if (state_ == GenerationState::awaiting_prompt) {
        throw std::logic_error(
            "Start generation before requesting tokens"
        );
    }

    if (state_ != GenerationState::ready) {
        return std::nullopt;
    }

    if (!next_logits_) {
        throw std::logic_error(
            "Missing next-token logits"
        );
    }

    const auto prefix = cache_.length();

    // The candidate sampler is discarded if any
    // subsequent operation fails.
    auto candidate_sampler = sampler_;

    const auto token = candidate_sampler.select(
        next_logits_->values(),
        options_.sampling,
        model_.memory_budget()
    );

    const std::array<std::uint32_t, 1> input{token};

    try {
        auto logits =
            model_.forward_tokens(input, cache_);

        check_logits(
            logits, 1, model_.config().vocabulary_size
        );

        if (cache_.length() != prefix + 1) {
            throw std::logic_error(
                "Generated token cache position mismatch"
            );
        }

        const auto produced = output_tokens_ + 1;

        GenerationState next_state =
            GenerationState::ready;

        if (
            options_.eos_token_id &&
            token == *options_.eos_token_id
        ) {
            next_state = GenerationState::eos;

        } else if (
            produced >= options_.max_output_tokens
        ) {
            next_state = GenerationState::output_limit;

        } else if (
            cache_.length() >= cache_.capacity()
        ) {
            next_state = GenerationState::context_limit;
        }

        if (next_state == GenerationState::ready) {
            next_logits_.emplace(std::move(logits));
        } else {
            next_logits_.reset();
        }

        // Commit all generation state after successful
        // model execution and shape validation.
        sampler_ = candidate_sampler;
        output_tokens_ = produced;
        state_ = next_state;

        return token;

    } catch (...) {
        cache_.rollback(prefix);
        throw;
    }
}

void GenerationSession::cancel() noexcept {
    if (
        state_ == GenerationState::awaiting_prompt ||
        state_ == GenerationState::ready
    ) {
        next_logits_.reset();
        state_ = GenerationState::cancelled;
    }
}

} // namespace brainkoala::core
