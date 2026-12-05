# Bounded token generation

BrainKoala provides independent C++ greedy and
probabilistic token selection.

## Sampling

Temperature zero selects greedy sampling.
Ties are resolved by the lowest vocabulary ID.

Positive temperature uses stable exponentiation
after subtracting the maximum logit.

The initial supported temperature range is
1e-6 through 100.

Top-k is applied before top-p nucleus truncation.

Top-p retains the smallest probability-ranked
prefix that reaches the requested probability mass.

The initial sampler uses a fully sorted reference
implementation and budgeted candidate storage.

SplitMix64 provides explicit 64-bit random state.
This is not a cryptographic random generator.

Sampling is reproducible with the same input,
configuration, state and numerical behavior.
Bitwise probabilistic reproducibility across
different hardware backends is not yet guaranteed.

## Generation state

A local GenerationSession requires a complete model
that outlives the session.

It owns independent KV caches and pending logits.

Input token counts and generated token counts
are recorded separately.

Every successful generation step executes and
commits the chosen token to the model cache.
This includes an EOS or final output-limit token.

The reference implementation performs the extra
final forward operation to maintain an unambiguous
committed cache position.

Failed execution leaves the prior token position,
output count and sampling state unchanged.

Explicit stop states include EOS, output limit,
context limit and cancellation.

Cancellation currently occurs between token
operations. Calls on one session must be serialized.

Session destruction releases owned caches.
Cancelling does not immediately destroy those caches.

## Scope

This component operates on token IDs.

Text tokenization, chat formatting, streaming
transport, distributed generation coordination
and durable session recovery remain pending.

The explicit sampler state and transactional
token boundary are foundations for later recovery.

Token counts are usage primitives, not settled credits.

The reference model comparison uses CPU PyTorch
and Transformers only as development tools.
They are not production BrainKoala dependencies.
