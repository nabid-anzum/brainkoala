#pragma once

#include <cstdint>

namespace brainkoala::accounting {

// Internal nonnegative integer credit amount.
// No monetary value or production conversion rate is defined.
class CreditAmount final {
public:
    explicit CreditAmount(std::int64_t units = 0);

    [[nodiscard]]
    std::int64_t units() const noexcept;

    [[nodiscard]]
    CreditAmount add(CreditAmount other) const;

    [[nodiscard]]
    CreditAmount subtract(CreditAmount other) const;

private:
    std::int64_t units_;
};

// Model token usage must remain distinct from credit units.
struct TokenUsage final {
    std::uint64_t input_tokens = 0;
    std::uint64_t output_tokens = 0;

    [[nodiscard]]
    std::uint64_t total() const;
};

} // namespace brainkoala::accounting
