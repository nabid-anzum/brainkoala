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

} // namespace brainkoala::core
