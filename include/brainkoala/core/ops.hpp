#pragma once

#include "brainkoala/core/tensor.hpp"

#include <cstdint>

namespace brainkoala::core::ops {

// All returned tensors use the supplied shared budget.

[[nodiscard]]
Tensor add(
    const Tensor& left,
    const Tensor& right,
    const MemoryBudget& budget
);

[[nodiscard]]
Tensor rms_norm(
    const Tensor& input,
    const Tensor& scale,
    double epsilon,
    const MemoryBudget& budget
);

[[nodiscard]]
Tensor silu(
    const Tensor& input,
    const MemoryBudget& budget
);

[[nodiscard]]
Tensor swiglu(
    const Tensor& gate,
    const Tensor& up,
    const MemoryBudget& budget
);

[[nodiscard]]
Tensor softmax_last(
    const Tensor& input,
    const MemoryBudget& budget
);

// Llama-style split-half rotary embedding.
// Input layout: [tokens, heads, head_dimension].
[[nodiscard]]
Tensor rope_llama(
    const Tensor& input,
    std::uint64_t position_start,
    double theta,
    const MemoryBudget& budget
);

} // namespace brainkoala::core::ops
