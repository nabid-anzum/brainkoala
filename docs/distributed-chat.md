# Private distributed native text generation

The initial private chat controller reuses the native
ByteLevelTokenizer, accepted Sampler, authenticated
transport and partition worker implementation.

The original sampler is compiled separately from local
GenerationSession execution. Its numerical behavior
is unchanged. This allows token selection without
linking the model forward path into the controller.

The controller accepts request ID, session ID, model
digest, assignment epoch and maximum output tokens.

Private input format on standard input:

    optional system message on first line
    user message on second line

An empty first line selects the model's default system
prompt. The interface is currently single-turn, with
no public API and no conversation persistence.

Input lines are bounded to 8192 bytes. The native
tokenizer rejects reserved chat control markers.
Prompt validation precedes opening TCP listeners.

The chat worker launch uses the existing arguments
plus a final CHAT profile selector.

Chat profile:

- Pinned SmolLM2-135M architecture.
- 128 context positions.
- Maximum 8 positions in each prefill frame.
- Maximum 24 generated tokens in the private CLI.
- Single scalar CPU thread per worker.
- Three statically assigned ten-layer partitions.
- Existing per-worker payload memory ceilings.
- 90-second assignment leases.

Chunked prefill and each sampled token run through
all three independently executing workers.

The controller commits an output token only after
the full pipeline has successfully executed it.

EOS and the final output-limit token are also
executed, matching local generation semantics.

This is not durable distributed transaction recovery.
A failed request is abandoned rather than resumed.

Greedy selection is the initial distributed policy.
The reusable sampler also supports other policies,
but those are not enabled in the private chat CLI.

Generation stops on EOS, output limit or context limit.

The controller reports input/output token counts,
logical data-frame traffic, pipeline batch counts and
accounted memory consumption.

TTFT is measured from the beginning of prefill until
the first generated token has completed the pipeline.
It excludes tokenization and worker registration.

Decode throughput excludes the first committed token.
TLS/TCP overhead is not included in logical traffic.
Tokenizer, TLS and process overhead are outside the
tensor/frame payload accounting.

The private acceptance runner publishes evidence only
after successful worker acknowledgements and closure.
It checks two original reference conversations, a
one-token output limit and two invalid prompts.

The controller does not load model weights or execute
neural layers. Test reference outputs are not mounted
in its execution environment.

Production worker enrollment, independent contributor
consent, durable chat history, streaming, failover,
resource accounting and concurrent user sessions
remain separate milestones.
