# Llama-compatible reference decoder layer

The independent C++ reference engine implements
a bias-free decoder layer with:

- Attention RMS normalization.
- Query, key and value projections.
- Split-half rotary positional embeddings.
- Causal grouped-query attention.
- Attention output projection.
- Residual addition.
- Feed-forward RMS normalization.
- SwiGLU gate, up and down projections.
- Final residual addition.

Model dimensions are configurable.

Projection weights use the layout:

    [output_features, input_features]

Hidden states use the layout:

    [tokens, hidden_size]

The layer owns its weights and exposes only const
execution. Callers must relinquish mutable aliases
to transferred weight storage.

Each session supplies its own compatible KV cache.
Cache mutation must be serialized within a session.

All tensor output allocations use an explicit
memory budget.

If an operation fails after attention has appended
its cache, the layer restores the previous cache
length before propagating the failure.

Tests include independently calculated scalar
reference outputs, incremental execution,
allocation failure and concurrent cache isolation.

The implementation supports the selected initial
Llama-compatible configuration family. It is not
a universal decoder for every transformer architecture.

The current implementation uses portable CPU
reference mathematics. Model loading, tokenizer,
multiple-layer execution, model-level transactions,
sampling and actual text generation remain pending.
