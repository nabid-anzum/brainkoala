# Prepared resident standby recovery

An explicitly reserved standby worker loads a compatible
immutable model partition before primary execution begins.

Active and standby allocations consume the same bounded
shared-domain resource pool. Promotion reuses the already
reserved capacity and produces a new reservation serial.

The controller must independently verify model compatibility,
authenticated connection identity, current consent and
the readiness of the resident replacement.

Per-session, per-stage replay journals retain bounded input
frames and SHA-256 digests of canonical output payloads.

Committed positions are advanced only after the complete
pipeline has returned successfully.

When a primary disconnects at a committed boundary, the
private supervisor verifies termination, retains the old
reservation until confirmed cleanup, and promotes the
prepared replacement.

Each affected session is reopened on the replacement.
Only the failed partition's inputs are replayed. Historical
output digests must match exactly. Healthy partition caches
are neither reset nor replayed.

Replay does not publish additional logical results.

This test supports one prepared replacement for one known
partition and at most two active sessions per worker.
It includes separate failure scenarios for all three
partition positions, but not simultaneous failures.

The controller remains a serialized private test driver.
Journals are volatile and bounded by the existing context
and payload budget. It does not yet recover mid-operation
partial pipeline progress or survive controller restart.

A fourth worker identity is accepted only in the private
resident-worker build. It is not public enrollment.

The tested worker processes share one VPS container.
Physical-device isolation, geographic latency, heterogeneous
backend numerical tolerance, signed model distribution,
remote process cleanup trust, durable token commitments,
credit settlement and production scheduling remain pending.

## In-flight operation recovery

The private controller retains every pending stage input
until the complete pipeline has succeeded.

A recoverable transport failure permits promotion of an
already loaded compatible spare after trusted termination
confirmation. All active session histories are replayed
on that replacement. Only the unfinished stage is retried.
Completed upstream stages retain their advanced caches.

If a complete output was received but its acknowledgement
was lost, the replacement output must have exactly the
same SHA-256 payload digest before proceeding.

Fault injection is compiled into a separate private
test-only worker executable. The normal resident worker
does not contain these failure hooks.

The private acceptance targets failures after validated
input receipt and after output transmission, before the
worker sends its acknowledgement.

This is serialized, single-replacement recovery with
volatile journals. Production remote cleanup proof,
controller crash recovery, durable exactly-once records,
streaming output and credit settlement remain separate
requirements.

## Native resident conversation generation

The reusable resident_generation.hpp component maintains
bounded output tokens, input usage, committed positions,
pending logits and an explicit per-session sampler state.

The controller samples using a trial copy of the RNG.
It commits the selected token and trial RNG state only
after successful completion of the full remote pipeline.

Native prompts are tokenized with the existing C++ BPE
tokenizer. Prefill is performed in bounded eight-position
chunks. Two sessions share resident immutable weights
but retain independent KV caches, replay histories and
generation state.

The private controller interleaves serialized token
operations. Token-boundary cancellation closes only the
selected remote session and retains its committed output.

Acceptance compares greedy generation with previously
verified reference conversations and seeded probabilistic
generation with a paired no-failure execution.

No reference outputs are available to the inference
controller during execution.

The test-only worker accepts a private fault position
setting. The ordinary worker excludes that hook.

This does not yet implement public browser sessions,
durable multi-turn history, simultaneous compute kernels,
durable output delivery, contribution credit settlement,
production remote cleanup proof or physical-device tests.
