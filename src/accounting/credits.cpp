#include "brainkoala/accounting/credits.hpp"

#include <limits>
#include <stdexcept>

namespace brainkoala::accounting {

CreditAmount::CreditAmount(std::int64_t units)
    : units_(units) {
    if (units < 0) {
        throw std::invalid_argument(
            "Credit amount cannot be negative"
        );
    }
}

std::int64_t CreditAmount::units() const noexcept {
    return units_;
}

CreditAmount CreditAmount::add(
    CreditAmount other
) const {
    if (other.units_ >
        std::numeric_limits<std::int64_t>::max() - units_) {
        throw std::overflow_error(
            "Credit amount overflow"
        );
    }

    return CreditAmount(units_ + other.units_);
}

CreditAmount CreditAmount::subtract(
    CreditAmount other
) const {
    if (other.units_ > units_) {
        throw std::underflow_error(
            "Insufficient credits"
        );
    }

    return CreditAmount(units_ - other.units_);
}

std::uint64_t TokenUsage::total() const {
    if (output_tokens >
        std::numeric_limits<std::uint64_t>::max()
        - input_tokens) {
        throw std::overflow_error(
            "Token count overflow"
        );
    }

    return input_tokens + output_tokens;
}

} // namespace brainkoala::accounting
