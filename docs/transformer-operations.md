# Transformer numerical operations

The independent portable CPU reference implementation
provides budget-aware FP32 tensor operations:

- Shape-checked elementwise addition.
- Last-dimension RMS normalization.
- Numerically stable SiLU.
- Elementwise SwiGLU gating.
- Last-dimension stable softmax.
- Llama-style split-half rotary embeddings.

Normalization uses configurable epsilon. Rotary
embedding uses configurable theta and start position.
Tensor dimensions are not fixed to a particular model.

Reference computations use double-precision
intermediate arithmetic where appropriate.

All output allocations use a supplied MemoryBudget.
Invalid shapes, nonfinite inputs, numerical overflow
and insufficient allocation budgets are rejected.

These operations do not yet constitute a complete
transformer layer or language model.

Masked attention, grouped-query attention, KV-cache
management, model weight parsing, tokenization and
full inference execution remain pending.

The softmax implementation currently accepts finite
inputs only. Attention masking requires an explicit
validated implementation.

The rotary embedding implementation does not yet
support every architecture or RoPE scaling variant.

Optimized SIMD and GPU implementations must be
validated against the portable reference operations.
