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

struct Candidate final {
    double value;
    std::uint32_t id;
};

std::uint64_t random_word(
    std::uint64_t& state
) noexcept {
    // SplitMix64. Unsigned overflow is intentional.
    state += UINT64_C(0x9E3779B97F4A7C15);

    auto z = state;

    z = (z ^ (z >> 30))
        * UINT64_C(0xBF58476D1CE4E5B9);

    z = (z ^ (z >> 27))
        * UINT64_C(0x94D049BB133111EB);

    return z ^ (z >> 31);
}

double uniform01(std::uint64_t& state) noexcept {
    // Exactly 53 random bits, mapped to [0,1).
    return static_cast<double>(
        random_word(state) >> 11
    ) * 0x1.0p-53;
}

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

void validate_sampling(
    const SamplingConfig& config,
    std::size_t vocabulary
) {
    if (
        vocabulary == 0 ||
        !std::in_range<std::uint32_t>(vocabulary - 1) ||
        config.top_k > vocabulary ||
        !std::isfinite(config.temperature) ||
        config.temperature < 0.0 ||
        config.temperature > 100.0 ||
        (
            config.temperature > 0.0 &&
            config.temperature < 1e-6
        ) ||
        !std::isfinite(config.top_p) ||
        config.top_p <= 0.0 ||
        config.top_p > 1.0
    ) {
        throw std::invalid_argument(
            "Invalid sampling configuration"
        );
    }
}

std::uint32_t Sampler::select(
    std::span<const float> logits,
    const SamplingConfig& config,
    const MemoryBudget& budget
) {
    validate_sampling(config, logits.size());

    std::size_t best = 0;

    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::invalid_argument(
                "Nonfinite sampling logit"
            );
        }

        // Stable tie-breaking: lowest token ID.
        if (logits[i] > logits[best]) {
            best = i;
        }
    }

    if (config.temperature == 0.0) {
        return static_cast<std::uint32_t>(best);
    }

    const auto count = logits.size();

    if (count >
        std::numeric_limits<std::size_t>::max() /
            sizeof(Candidate)) {
        throw std::length_error(
            "Sampling workspace size overflow"
        );
    }

    const auto lease =
        budget.reserve(count * sizeof(Candidate));

    auto candidates =
        std::make_unique<Candidate[]>(count);

    for (std::size_t i = 0; i < count; ++i) {
        candidates[i] = {
            static_cast<double>(logits[i]),
            static_cast<std::uint32_t>(i)
        };
    }

    std::sort(
        candidates.get(),
        candidates.get() + count,
        [](const Candidate& a, const Candidate& b) {
            if (a.value != b.value) {
                return a.value > b.value;
            }

            return a.id < b.id;
        }
    );

    const auto k =
        config.top_k == 0 ? count : config.top_k;

    const double maximum = candidates[0].value;

    double total = 0.0;

    for (std::size_t i = 0; i < k; ++i) {
        candidates[i].value = std::exp(
            (candidates[i].value - maximum)
            / config.temperature
        );

        total += candidates[i].value;
    }

    // Retain the smallest sorted prefix whose
    // cumulative probability reaches top_p.
    const double threshold = config.top_p * total;

    std::size_t retained = 0;
    double retained_total = 0.0;

    do {
        retained_total += candidates[retained].value;
        ++retained;

    } while (
        retained < k &&
        retained_total < threshold
    );

    auto candidate_state = state_;

    const double target =
        uniform01(candidate_state) * retained_total;

    double cumulative = 0.0;
    std::uint32_t chosen = candidates[0].id;

    for (std::size_t i = 0; i < retained; ++i) {
        const double weight = candidates[i].value;

        if (weight <= 0.0) {
            continue;
        }

        chosen = candidates[i].id;
        cumulative += weight;

        if (target < cumulative) {
            break;
        }
    }

    // Advance random state only after selection succeeds.
    state_ = candidate_state;

    return chosen;
}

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
