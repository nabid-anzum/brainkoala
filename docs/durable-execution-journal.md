# Durable execution journal foundation

The execution journal is a portable, deterministic
controller-state reducer and a versioned binary record
format. It is not yet a durable filesystem store or
a deployed controller service.

## Identity and ordering

Every execution binds request ID, execution session ID,
and immutable model digest. These are distinct from
persistent account and conversation identities.

A globally ordered record sequence rejects duplicates
and gaps. Controller incarnation advances through an
explicit restart record. Old-incarnation records cannot
modify the current execution state.

A restart marks nonterminal executions as needing replay.
Terminal executions remain terminal.

## Generation commitment

Begin records retain the original prompt, deterministic
prefill chunk width, sampling parameters, initial sampler
state, EOS token and output limit.

Ready records establish a reconstructed execution boundary.
Subsequent reconstruction must match retained position,
sampler state and the last committed logits digest.

Commit records advance precisely one output token.
They retain its index, input position, sampler state before
and after sampling, and the next validated logits digest.

Greedy sampling cannot advance random-generator state.
For sampled generation, state continuity is enforced;
the caller remains responsible for validating actual
sampling and authenticated pipeline execution.

The digest is defined as SHA256 of the canonical
little-endian FP32 vocabulary logit row, excluding
transport headers. The digest producer and verification
against real replayed inference are integration work.

A replay target position is not proof that any worker
currently holds the corresponding KV cache.

## Bounds

This first version uses the existing private resident
limits of 128 context tokens and 24 output tokens.

There are at most 64 retained execution identities and
65536 ordered records. Exhaustion fails closed.

No automatic eviction, identity reuse, or journal
compaction is implemented.

The fixed 648-byte BKJ1 record uses explicit big-endian
integer encoding and IEEE-754 binary64 sampling fields.

Canonical decoding rejects invalid types, versions,
reserved fields and noncanonical payloads. Canonical
encoding alone is not protection against arbitrary
file corruption or malicious modification.

## Storage and integration boundary

The next storage layer must own the journal exclusively,
validate transitions before append, persist successful
writes before exposing commitments, verify integrity,
and recover safely after interrupted writes.

An ambiguous storage failure must prevent additional
commitments until recovery determines the actual durable
boundary.

Do not restore raw steady-clock deadlines across restart.

Worker ownership, connection epochs, reservation serials,
resource reconciliation, transport fencing and authenticated
cleanup proof require separate durable integration.

Disconnection or lease expiry is not sufficient proof
of released capacity.

The journal does not settle credits, deliver browser
messages, implement persistent conversations, authorize
worker commands, or prove model computation.

Unit tests exercise real record encoding and transition
logic with deterministic fixtures. They do not establish
physical inference recovery or actual crash durability.

All existing distributed inference paths are unchanged.
