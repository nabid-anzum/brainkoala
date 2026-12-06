#pragma once

#include "brainkoala/core/generation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace brainkoala::distributed::resident_generation {

namespace bc=brainkoala::core;

inline constexpr std::size_t vocabulary=49152;
inline constexpr std::size_t context_capacity=128;
inline constexpr std::size_t maximum_output=24;

inline void require(bool valid,const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

struct Commitment final {
    std::size_t index;
    std::size_t position;
    std::uint32_t token;
    std::uint64_t sampler_before;
    std::uint64_t sampler_after;
};

class Session final {

public:

    Session(
        const bc::MemoryBudget& budget,
        bc::SamplingConfig sampling,
        std::uint64_t seed,
        std::size_t output_limit,
        std::uint32_t eos
    )
        : budget_(budget),
          sampling_(sampling),
          sampler_(seed),
          output_limit_(output_limit),
          eos_(eos) {

        bc::validate_sampling(sampling_,vocabulary);

        require(
            output_limit_>0 &&
            output_limit_<=maximum_output &&
            eos_<vocabulary,
            "Invalid resident generation limits"
        );

        output_.reserve(output_limit_);
    }

    Session(const Session&)=delete;
    Session& operator=(const Session&)=delete;

    void prime(
        std::size_t input_count,
        bc::Tensor&& logits
    ) {

        require(
            state_==bc::GenerationState::awaiting_prompt &&
            input_count>0 &&
            input_count<context_capacity,
            "Invalid resident prefill state"
        );

        const auto count=logits.values().size();

        require(
            count>=vocabulary &&
            count%vocabulary==0 &&
            count/vocabulary<=8 &&
            count/vocabulary<=input_count,
            "Invalid resident prefill logits"
        );

        validate_logits(logits.values());

        logits_.emplace(std::move(logits));

        input_count_=input_count;
        position_=input_count;

        state_=bc::GenerationState::ready;
    }

    // Forward must finish or recover the entire remote
    // pipeline operation before returning its logits.
    // Unrecoverable remote failure requires the caller
    // to abort that remote execution session.
    template<class Forward>
    Commitment next(Forward&& forward) {

        require(
            ready() &&
            logits_.has_value() &&
            position_<context_capacity &&
            output_.size()<output_limit_,
            "Resident generation is not ready"
        );

        const auto before=sampler_.state();

        auto trial=sampler_;

        const auto token=trial.select(
            logits_->values().last(vocabulary),
            sampling_,
            budget_
        );

        const std::array<std::uint32_t,1> ids{token};

        auto next_logits=forward(
            std::span<const std::uint32_t>(ids)
        );

        require(
            next_logits.values().size()==vocabulary,
            "Invalid resident generation output"
        );

        validate_logits(next_logits.values());

        // Commit sampling state and output exactly once,
        // only after successful full-pipeline execution.
        const Commitment event{
            output_.size(),
            position_,
            token,
            before,
            trial.state()
        };

        output_.push_back(token);
        sampler_=trial;
        ++position_;

        if (token==eos_) {
            state_=bc::GenerationState::eos;
        } else if (output_.size()==output_limit_) {
            state_=bc::GenerationState::output_limit;
        } else if (position_==context_capacity) {
            state_=bc::GenerationState::context_limit;
        }

        if (ready()) {
            logits_.emplace(std::move(next_logits));
        } else {
            logits_.reset();
        }

        return event;
    }

    void cancel() noexcept {

        if (
            state_==bc::GenerationState::ready ||
            state_==bc::GenerationState::awaiting_prompt
        ) {
            state_=bc::GenerationState::cancelled;
            logits_.reset();
        }
    }

    bool ready() const noexcept {
        return state_==bc::GenerationState::ready;
    }

    std::string_view status() const noexcept {

        switch (state_) {
            case bc::GenerationState::awaiting_prompt:
                return "awaiting_prompt";
            case bc::GenerationState::ready:
                return "ready";
            case bc::GenerationState::eos:
                return "eos";
            case bc::GenerationState::output_limit:
                return "output_limit";
            case bc::GenerationState::context_limit:
                return "context_limit";
            case bc::GenerationState::cancelled:
                return "cancelled";
        }

        return "invalid";
    }

    std::span<const std::uint32_t> output() const noexcept {
        return output_;
    }

    std::size_t input_count() const noexcept {
        return input_count_;
    }

    std::size_t position() const noexcept {
        return position_;
    }

    std::uint64_t sampler_state() const noexcept {
        return sampler_.state();
    }

private:

    static void validate_logits(
        std::span<const float> values
    ) {

        require(
            std::all_of(
                values.begin(),values.end(),
                [](float value) {
                    return std::isfinite(value);
                }
            ),
            "Nonfinite resident generation logits"
        );
    }

    bc::MemoryBudget budget_;
    const bc::SamplingConfig sampling_;
    bc::Sampler sampler_;

    const std::size_t output_limit_;
    const std::uint32_t eos_;

    std::vector<std::uint32_t> output_;
    std::optional<bc::Tensor> logits_;

    std::size_t input_count_=0;
    std::size_t position_=0;

    bc::GenerationState state_=
        bc::GenerationState::awaiting_prompt;
};

} // namespace brainkoala::distributed::resident_generation
